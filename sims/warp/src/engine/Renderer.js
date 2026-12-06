/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Alcubierre Warp Drive Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: ADM Warp Drive geodesic ray-tracer (WARP_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../../../../shared/shaders/common.wgsl.js';
import { WARP_WGSL } from '../shaders/warp.wgsl.js';
import { WARP_METRIC_BAKE_WGSL } from '../shaders/warp_metric_bake.wgsl.js';
import { WARP_ENERGY_REDUCE_WGSL } from '../shaders/warp_energy_reduce.wgsl.js';
import { createCursorProbe } from '../../../../shared/engine/cursorProbe.js';
import {
  SharedPostPipeline,
  MAX_PROGRESSIVE_SAMPLES,
  MAX_FRAMES_IN_FLIGHT,
  halton,
  formatAdapterName,
  formatWgslMessages,
  requestDeviceWithOptionalFeatures,
} from '../../../../shared/engine/SharedPostPipeline.js';
import { createPassProfiler } from '../../../../shared/engine/gpuProfiler.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../../../../shared/assets/skyLoader.js';
import { createBlackbodyLUT, createBlueNoiseLUT } from '../../../../shared/assets/physicalLuts.js';

const VOLUME_SIZE = 128;
const METRIC_GRID_SIZE = 96;
const REDUCE_PARTIALS_COUNT = 216;
const MAX_DPR = 1.5;

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, -11.8];
  let right = camMatrices?.right;
  let up = camMatrices?.up;
  let forward = camMatrices?.forward;
  if ((!right || !up || !forward) && camMatrices?.basis) {
    const b = camMatrices.basis;
    right = right || [b[0], b[1], b[2]];
    up = up || [b[3], b[4], b[5]];
    forward = forward || [b[6], b[7], b[8]];
  }
  right = right || [1, 0, 0];
  up = up || [0, 1, 0];
  forward = forward || [0, 0, 1];
  const fovY = Number.isFinite(camMatrices?.fovY) ? camMatrices.fovY : (48 * Math.PI) / 180;
  const cameraMode = camMatrices?.cameraMode;
  const frameBlend = Number.isFinite(camMatrices?.frameBlend)
    ? camMatrices.frameBlend
    : ((cameraMode | 0) === 1 ? 1.0 : 0.0);
  return { pos, right, up, forward, fovY, cameraMode, frameBlend };
}

export class Renderer {
  constructor({ canvas, adapter, adapterInfo, device, context, canvasFormat, hdrFormat, onDeviceLost }) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.adapterInfo = adapterInfo;
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.onDeviceLost = onDeviceLost;

    this.errors = [];
    this.shaderStatus = {};
    this.volumeBaked = false;
    this.skyMapLoaded = false;
    this.skyDimensions = [2048, 1024];
    this.hdrFormat = hdrFormat || 'rgba16float';
    this.rendererName = formatAdapterName(adapterInfo);

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.maxDpr = MAX_DPR;
    this.resolutionScale = 1.0;

    this.frameIndex = 0;
    this.sampleCount = 0;

    this._hardReset = true;
    this._postDirty = true;
    this._wasProgressive = false;
    this._disposed = false;
    this._inFlight = 0;
    this._useQueueBackpressure = true;
    this._prevCamSig = null;

    this.warpBindGroup = null;
    this.post = null;
    this.cursorProbe = null;
    this._lastMetricSig = null;
    this._lastVolExtent = 7.5;
    this._lastSliceOverlay = -1;
    this._energyIntegral = null;
    this._reduceStaging = [];
    this._reduceWriteIdx = 0;

    // Locked 144 bytes = 9 vec4<f32> slots for WarpUniforms
    this._warpBufData = new ArrayBuffer(144);
    this._warpF32 = new Float32Array(this._warpBufData);
    this._bakeBufData = new Float32Array(8);
    this._volMetaData = new Float32Array(8);
  }

  static async create(canvas, options = {}) {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      const err = new Error('WebGPU (navigator.gpu) is unavailable in this browser. Launch via ./launch.sh or ./launch.sh --firefox.');
      err.code = 'NO_NAVIGATOR_GPU';
      throw err;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      const err = new Error('No WebGPU GPU adapter found. On Linux Wayland + NVIDIA laptops, run ./launch.sh.');
      err.code = 'NO_ADAPTER';
      throw err;
    }

    const rawInfo = adapter.info || {};
    const adapterInfo = {
      vendor: rawInfo.vendor || '',
      architecture: rawInfo.architecture || '',
      device: rawInfo.device || '',
      description: rawInfo.description || '',
      isFallbackAdapter: Boolean(rawInfo.isFallbackAdapter ?? adapter.isFallbackAdapter),
    };

    const device = await requestDeviceWithOptionalFeatures(adapter);
    const hdrFormat = device.features?.has('rg11b10ufloat-renderable')
      ? 'rg11b10ufloat'
      : 'rgba16float';
    const context = canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Could not acquire a WebGPU canvas context.');
    }

    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format: canvasFormat,
      alphaMode: 'opaque',
    });

    const renderer = new Renderer({
      canvas,
      adapter,
      adapterInfo,
      device,
      context,
      canvasFormat,
      hdrFormat,
      onDeviceLost: options.onDeviceLost,
    });

    device.addEventListener?.('uncapturederror', (event) => {
      const msg = `[Renderer] Uncaptured GPU error: ${event?.error?.message || String(event?.error)}`;
      console.error(msg);
      if (!renderer.errors.includes(msg)) {
        renderer.errors.push(msg);
      }
    });

    device.lost.then((info) => {
      if (renderer._disposed) return;
      const msg = `WebGPU device lost (${info?.reason || 'unknown'}): ${info?.message || 'GPU reset'}`;
      console.error('[Renderer]', msg);
      if (!renderer.errors.includes(msg)) {
        renderer.errors.push(msg);
      }
      renderer.onDeviceLost?.(info);
    });

    await renderer._initResourcesAndPipelines();
    return renderer;
  }

  async _compileModule(name, code, recordStatus = true) {
    const mod = this.device.createShaderModule({ label: `${name}-wgsl`, code });
    const info = await mod.getCompilationInfo();
    const errText = formatWgslMessages(name, info.messages);
    if (errText) {
      console.error(errText);
      this.errors.push(errText);
      if (recordStatus) {
        this.shaderStatus[name] = { ok: false, error: errText };
      }
      return null;
    }
    if (recordStatus) {
      this.shaderStatus[name] = { ok: true, error: null };
    }
    return mod;
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this.sLinearClamp = device.createSampler({
      label: 'linear-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.sVolumeRepeat = device.createSampler({
      label: 'volume-repeat',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });

    this.sSkyAniso = device.createSampler({
      label: 'sky-aniso',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      maxAnisotropy: 8,
    });

    device.pushErrorScope('validation');
    const [
      modNoise,
      modMipmap,
      modWarp,
      modMetricBake,
      modEnergyReduce,
    ] = await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
      this._compileModule('warp', WARP_WGSL, true),
      this._compileModule('warpMetricBake', WARP_METRIC_BAKE_WGSL, true),
      this._compileModule('warpEnergyReduce', WARP_ENERGY_REDUCE_WGSL, true),
    ]);

    this.cursorProbe = createCursorProbe(device);

    if (modNoise) {
      this.noiseBgl = device.createBindGroupLayout({
        label: 'noise-bake-bgl',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' },
          },
        ],
      });
      this.noisePipeline = device.createComputePipeline({
        label: 'noise-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.noiseBgl] }),
        compute: { module: modNoise, entryPoint: 'main' },
      });
    }

    if (modMipmap) {
      this.mipmapBgl = device.createBindGroupLayout({
        label: 'mipmap-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.mipmapPipeline = device.createRenderPipeline({
        label: 'mipmap-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.mipmapBgl] }),
        vertex: { module: modMipmap, entryPoint: 'vs_main' },
        fragment: {
          module: modMipmap,
          entryPoint: 'fs_main',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modWarp) {
      this.warpBgl = device.createBindGroupLayout({
        label: 'warp-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        ],
      });
      this.warpVolBgl = device.createBindGroupLayout({
        label: 'warp-vol-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.warpPipeline = device.createRenderPipeline({
        label: 'warp-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.warpBgl, this.warpVolBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modWarp, entryPoint: 'vs_main' },
        fragment: {
          module: modWarp,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modMetricBake) {
      this.warpBakeBgl = device.createBindGroupLayout({
        label: 'warp-bake-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          {
            binding: 1,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      this.warpBakePipeline = device.createComputePipeline({
        label: 'warp-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.warpBakeBgl] }),
        compute: { module: modMetricBake, entryPoint: 'cs_bake' },
      });
    }

    if (modEnergyReduce) {
      this.warpReduceBgl = device.createBindGroupLayout({
        label: 'warp-reduce-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const reduceLayout = device.createPipelineLayout({ bindGroupLayouts: [this.warpReduceBgl] });
      this.warpReduceTilesPipeline = device.createComputePipeline({
        label: 'warp-reduce-tiles-pipe',
        layout: reduceLayout,
        compute: { module: modEnergyReduce, entryPoint: 'cs_reduce_tiles' },
      });
      this.warpReduceFinalPipeline = device.createComputePipeline({
        label: 'warp-reduce-final-pipe',
        layout: reduceLayout,
        compute: { module: modEnergyReduce, entryPoint: 'cs_reduce_final' },
      });
    }

    this.profiler = createPassProfiler(device);
    this.post = new SharedPostPipeline({
      profiler: this.profiler,
      device,
      context: this.context,
      canvasFormat: this.canvasFormat,
      hdrFormat: this.hdrFormat,
      sLinearClamp: this.sLinearClamp,
      opticsProfile: 'default',
    });
    await this.post.init((name, code, record) => this._compileModule(name, code, record));

    const validationErr = await device.popErrorScope();
    if (validationErr) {
      const msg = `[Renderer] Pipeline creation validation error: ${validationErr.message}`;
      console.error(msg);
      this.errors.push(msg);
    }

    const makeUbo = (label, byteLength) =>
      device.createBuffer({
        label,
        size: byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.warpUniformBuf = makeUbo('warp-ubo', 144);
    this._bakeUbo = makeUbo('warp-bake-ubo', 32);
    this._volMetaBuf = makeUbo('warp-vol-meta-ubo', 32);

    this.shiftVolTex = device.createTexture({
      label: 'warp-shift-vol-3d',
      size: [METRIC_GRID_SIZE, METRIC_GRID_SIZE, METRIC_GRID_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shiftVolView = this.shiftVolTex.createView();

    this.energyVolTex = device.createTexture({
      label: 'warp-energy-vol-3d',
      size: [METRIC_GRID_SIZE, METRIC_GRID_SIZE, METRIC_GRID_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.energyVolView = this.energyVolTex.createView();

    this._reducePartialsBuf = device.createBuffer({
      label: 'warp-reduce-partials',
      size: REDUCE_PARTIALS_COUNT * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this._reduceResultBuf = device.createBuffer({
      label: 'warp-reduce-result',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this._reduceStaging = [0, 1].map((idx) => ({
      buf: device.createBuffer({
        label: `warp-reduce-staging-${idx}`,
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      mapping: false,
      pendingCopy: false,
    }));

    if (this.warpVolBgl) {
      this.warpVolBg = device.createBindGroup({
        label: 'warp-vol-bg',
        layout: this.warpVolBgl,
        entries: [
          { binding: 0, resource: { buffer: this._volMetaBuf } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
          { binding: 3, resource: this.sLinearClamp },
        ],
      });
    }
    if (this.warpBakeBgl) {
      this.warpBakeBg = device.createBindGroup({
        label: 'warp-bake-bg',
        layout: this.warpBakeBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bakeUbo } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
        ],
      });
    }
    if (this.warpReduceBgl) {
      this.warpReduceBg = device.createBindGroup({
        label: 'warp-reduce-bg',
        layout: this.warpReduceBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bakeUbo } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
          { binding: 3, resource: { buffer: this._reducePartialsBuf } },
          { binding: 4, resource: { buffer: this._reduceResultBuf } },
        ],
      });
    }

    const blackbodyRes = createBlackbodyLUT(device, 512);
    this.blackbodyTex = blackbodyRes.texture;
    this.blackbodyView = blackbodyRes.view;

    this.blueNoiseTex = createBlueNoiseLUT(device, 128);
    this.blueNoiseView = this.blueNoiseTex.createView();

    this.procSkyTex = createPlaceholderSkyTexture(device);
    this._procSkyBaked = false;
    this.procSkyView = this.procSkyTex.createView();
    this.skyTex = this.procSkyTex;
    this.skyView = this.procSkyView;

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    // Flush startup work and probe queue completion latency (Firefox Bug 1870699 100ms poll timer)
    await device.queue.onSubmittedWorkDone();
    const syncStart = performance.now();
    const probeEnc = device.createCommandEncoder({ label: 'sync-probe' });
    device.queue.submit([probeEnc.finish()]);
    await device.queue.onSubmittedWorkDone();
    this._useQueueBackpressure = performance.now() - syncStart < 20.0;

    this._rebuildWarpBindGroup();
    this.resize(1.0);
  }

  generateMipmaps(texture, width, height, mipLevelCount) {
    if (!this.mipmapPipeline || !texture || mipLevelCount <= 1) return;
    const device = this.device;
    const encoder = device.createCommandEncoder({ label: 'mipmap-gen' });

    for (let level = 1; level < mipLevelCount; level++) {
      const srcView = texture.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
      const dstView = texture.createView({ baseMipLevel: level, mipLevelCount: 1 });
      const bg = device.createBindGroup({
        layout: this.mipmapBgl,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: this.sLinearClamp },
        ],
      });

      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: dstView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.mipmapPipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }

    device.queue.submit([encoder.finish()]);
  }

  _bakeVolumeNoise() {
    const device = this.device;
    const tex = device.createTexture({
      label: 'volume-noise-3d',
      size: [VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE],
      dimension: '3d',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    if (!this.noisePipeline) return tex;

    const bg = device.createBindGroup({
      layout: this.noiseBgl,
      entries: [{ binding: 0, resource: tex.createView() }],
    });

    const encoder = device.createCommandEncoder({ label: 'bake-3d-noise' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.noisePipeline);
    pass.setBindGroup(0, bg);
    const wg = Math.ceil(VOLUME_SIZE / 4);
    pass.dispatchWorkgroups(wg, wg, wg);
    pass.end();

    device.queue.submit([encoder.finish()]);
    this.volumeBaked = true;
    return tex;
  }

  _rebuildWarpBindGroup() {
    if (!this.warpBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.warpBindGroup = this.device.createBindGroup({
      label: 'warp-bg',
      layout: this.warpBgl,
      entries: [
        { binding: 0, resource: { buffer: this.warpUniformBuf } },
        { binding: 1, resource: this.volumeNoiseView },
        { binding: 2, resource: this.sVolumeRepeat },
        { binding: 3, resource: this.skyView },
        { binding: 4, resource: this.procSkyView },
        { binding: 5, resource: this.sSkyAniso },
        { binding: 6, resource: this.blackbodyView },
        { binding: 7, resource: this.sLinearClamp },
        { binding: 8, resource: this.blueNoiseView },
      ],
    });
  }

  resize(resolutionScale = this.resolutionScale, maxDpr = this.maxDpr) {
    const scale = Math.max(0.25, Math.min(1.0, Number(resolutionScale) || 1.0));
    const dprCap = Math.max(0.5, Math.min(3.0, Number(maxDpr) || MAX_DPR));
    const dpr = Math.min(window.devicePixelRatio || 1, dprCap);
    const cssW = Math.max(1, this.canvas.clientWidth || window.innerWidth || 1280);
    const cssH = Math.max(1, this.canvas.clientHeight || window.innerHeight || 720);

    const nextW = Math.max(64, Math.round(cssW * dpr * scale));
    const nextH = Math.max(64, Math.round(cssH * dpr * scale));

    if (
      nextW === this.width &&
      nextH === this.height &&
      Math.abs(scale - this.resolutionScale) < 1e-4 &&
      Math.abs(dprCap - this.maxDpr) < 1e-4 &&
      this.post?.getSceneView()
    ) {
      return false;
    }

    this.width = nextW;
    this.height = nextH;
    this.dpr = dpr;
    this.maxDpr = dprCap;
    this.resolutionScale = scale;

    if (this.canvas.width !== nextW || this.canvas.height !== nextH) {
      this.canvas.width = nextW;
      this.canvas.height = nextH;
    }

    this.post.resize(nextW, nextH);
    this.resetAccumulation(true);
    return true;
  }

  setSkyTexture(skyResult) {
    if (!skyResult) return;

    const { texture, width, height, isRealMap } = skyResult;
    if (isRealMap && texture) {
      if (this.skyTex && this.skyTex !== this.procSkyTex && this.skyTex !== texture) {
        this.skyTex.destroy();
      }
      this.skyTex = texture;
      this.skyView = texture.createView();
      this.skyMapLoaded = true;
      this.skyDimensions = [width || 4096, height || 2048];
      this._rebuildWarpBindGroup();
      this.resetAccumulation(true);
    } else {
      if (texture && !this._procSkyBaked) {
        const oldPlaceholder = this.procSkyTex;
        this.procSkyTex = texture;
        this.procSkyView = texture.createView();
        if (!this.skyMapLoaded) {
          this.skyTex = texture;
          this.skyView = this.procSkyView;
        }
        this._procSkyBaked = true;
        this._rebuildWarpBindGroup();
        if (oldPlaceholder && oldPlaceholder !== texture && oldPlaceholder !== this.skyTex) {
          oldPlaceholder.destroy();
        }
        this.resetAccumulation(true);
      } else if (texture && texture !== this.procSkyTex && texture !== this.skyTex) {
        texture.destroy();
      }
      this.skyMapLoaded = false;
    }
  }

  _ensureProceduralSky() {
    if (this._procSkyBaked || this._disposed) return;
    const oldPlaceholder = this.procSkyTex;
    const baked = createProceduralSkyTexture(
      this.device,
      (t, w, h, m) => this.generateMipmaps(t, w, h, m),
      2048,
      1024
    );
    this.procSkyTex = baked;
    this.procSkyView = baked.createView();
    if (!this.skyMapLoaded && (!this.skyTex || this.skyTex === oldPlaceholder)) {
      this.skyTex = baked;
      this.skyView = this.procSkyView;
    }
    this._procSkyBaked = true;
    this._rebuildWarpBindGroup();
    if (oldPlaceholder && oldPlaceholder !== baked && oldPlaceholder !== this.skyTex) {
      oldPlaceholder.destroy();
    }
  }

  resetAccumulation(hard = false) {
    this.sampleCount = 0;
    this._postDirty = true;
    if (hard) {
      this._hardReset = true;
    }
  }

  markPostDirty() {
    this._postDirty = true;
  }

  setProfilerEnabled(enabled) {
    this.profiler?.setEnabled(enabled);
  }

  getProfilerMetrics() {
    return this.profiler ? this.profiler.getMetrics() : null;
  }

  setCursorProbeEnabled(enabled) {
    this.cursorProbe?.setEnabled(enabled);
  }

  setCursorProbeTarget(nx, ny, active = true) {
    this.cursorProbe?.setCursorNormalized(nx, ny, active);
  }

  getCursorProbeReading() {
    return this.cursorProbe?.getReading() || null;
  }

  getEnergyIntegral() {
    return this._energyIntegral;
  }

  _encodeMetricBakeIfNeeded(encoder, state) {
    if (!this.warpBakePipeline || !this.warpBakeBg) return;

    const metricType = Math.max(0, Math.min(3, Math.round(Number(state?.metricType ?? 0))));
    const R = Math.max(0.5, Number(state?.bubbleRadius ?? 3.0));
    const sigma = Math.max(0.3, Number(state?.wallThickness ?? 2.3));
    const v_s = Math.max(0.0, Number(state?.warpVelocity ?? 2.5));
    const sliceOn = Number(state?.energySliceOverlay) > 0.5 ? 1 : 0;

    const metricSig = [metricType, R, sigma, v_s];
    let metricChanged = !this._lastMetricSig;
    if (!metricChanged) {
      for (let i = 0; i < 4; i++) {
        if (Math.abs(metricSig[i] - this._lastMetricSig[i]) > 1e-5) {
          metricChanged = true;
          break;
        }
      }
    }

    const extent = Math.max(R * 1.9 + 4.0 / Math.max(sigma, 0.35), 6.6);
    if (metricChanged || sliceOn !== this._lastSliceOverlay) {
      this._volMetaData[0] = extent;
      this._volMetaData[1] = R;
      this._volMetaData[2] = sigma;
      this._volMetaData[3] = v_s;
      this._volMetaData[4] = sliceOn;
      this._volMetaData[5] = metricType;
      this._volMetaData[6] = METRIC_GRID_SIZE;
      this._volMetaData[7] = 0.0;
      this.device.queue.writeBuffer(this._volMetaBuf, 0, this._volMetaData);
      this._lastSliceOverlay = sliceOn;
      this._lastVolExtent = extent;
    }

    if (!metricChanged) return;
    this._lastMetricSig = metricSig;

    this._bakeBufData[0] = extent;
    this._bakeBufData[1] = R;
    this._bakeBufData[2] = sigma;
    this._bakeBufData[3] = v_s;
    this._bakeBufData[4] = METRIC_GRID_SIZE;
    this._bakeBufData[5] = metricType;
    this._bakeBufData[6] = 0.0;
    this._bakeBufData[7] = 0.0;
    this.device.queue.writeBuffer(this._bakeUbo, 0, this._bakeBufData);

    const bakePass = encoder.beginComputePass({ label: 'warp-metric-bake' });
    bakePass.setPipeline(this.warpBakePipeline);
    bakePass.setBindGroup(0, this.warpBakeBg);
    const wg = METRIC_GRID_SIZE / 4;
    bakePass.dispatchWorkgroups(wg, wg, wg);
    bakePass.end();

    if (this.warpReduceTilesPipeline && this.warpReduceFinalPipeline && this.warpReduceBg) {
      const redPass1 = encoder.beginComputePass({ label: 'warp-energy-reduce-tiles' });
      redPass1.setPipeline(this.warpReduceTilesPipeline);
      redPass1.setBindGroup(0, this.warpReduceBg);
      redPass1.dispatchWorkgroups(6, 6, 6);
      redPass1.end();

      const redPass2 = encoder.beginComputePass({ label: 'warp-energy-reduce-final' });
      redPass2.setPipeline(this.warpReduceFinalPipeline);
      redPass2.setBindGroup(0, this.warpReduceBg);
      redPass2.dispatchWorkgroups(1, 1, 1);
      redPass2.end();

      const slot = this._reduceStaging[this._reduceWriteIdx];
      if (slot && !slot.mapping) {
        encoder.copyBufferToBuffer(this._reduceResultBuf, 0, slot.buf, 0, 16);
        slot.pendingCopy = true;
        this._reduceWriteIdx = 1 - this._reduceWriteIdx;
      }
    }
  }

  getAllShadersCompiled() {
    const entries = Object.values(this.shaderStatus);
    return entries.length > 0 && entries.every((s) => s.ok);
  }

  _didCameraMove(camMatrices, cam) {
    const sig = [
      cam.pos[0], cam.pos[1], cam.pos[2],
      cam.right[0], cam.right[1], cam.right[2],
      cam.up[0], cam.up[1], cam.up[2],
      cam.forward[0], cam.forward[1], cam.forward[2],
      cam.fovY,
      cam.frameBlend,
    ];
    let sigChanged = false;
    if (!this._prevCamSig) {
      sigChanged = true;
      this._prevCamSig = sig;
    } else {
      for (let i = 0; i < sig.length; i++) {
        if (Math.abs(sig[i] - this._prevCamSig[i]) > 1e-6) {
          sigChanged = true;
          break;
        }
      }
      if (sigChanged) this._prevCamSig = sig;
    }
    return typeof camMatrices?.moved === 'boolean' ? (camMatrices.moved || sigChanged) : sigChanged;
  }

  _writeWarpUniforms(state, cam, simTime, jitterX, jitterY) {
    const f = this._warpF32;
    const camMode = cam.cameraMode !== undefined ? (cam.cameraMode | 0) : (state.cameraMode | 0);
    const skyRot = state.skyRotation || [0.35, 0.14];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = camMode;

    f[8] = cam.pos[0];
    f[9] = cam.pos[1];
    f[10] = cam.pos[2];
    f[11] = (state.metricType | 0);

    f[12] = cam.right[0];
    f[13] = cam.right[1];
    f[14] = cam.right[2];
    f[15] = Number.isFinite(state.warpVelocity) ? state.warpVelocity : 2.5;

    f[16] = cam.up[0];
    f[17] = cam.up[1];
    f[18] = cam.up[2];
    f[19] = Number.isFinite(state.bubbleRadius) ? state.bubbleRadius : 3.0;

    f[20] = cam.forward[0];
    f[21] = cam.forward[1];
    f[22] = cam.forward[2];
    f[23] = Number.isFinite(state.wallThickness) ? state.wallThickness : 2.3;

    f[24] = Number.isFinite(state.dopplerStrength) ? state.dopplerStrength : 1.0;
    f[25] = Number.isFinite(state.wallShimmer) ? state.wallShimmer : 1.25;
    f[26] = Number.isFinite(state.causticGlow) ? state.causticGlow : 1.35;
    f[27] = Number.isFinite(state.starStreaks) ? state.starStreaks : 1.25;

    f[28] = Number.isFinite(state.skyIntensity) ? state.skyIntensity : 1.05;
    f[29] = (state.skyMode | 0);
    f[30] = skyRot[0] || 0;
    f[31] = skyRot[1] || 0;

    f[32] = (state.quality | 0);
    f[33] = Number.isFinite(state.flowSpeed) ? state.flowSpeed : 1.15;
    f[34] = cam.frameBlend;
    f[35] = 0.0;

    this.device.queue.writeBuffer(this.warpUniformBuf, 0, this._warpBufData);
  }

  _encodeWarpAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._encodeMetricBakeIfNeeded(encoder, state);
    this._writeWarpUniforms(state, cam, simTime, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.warpPipeline && this.warpBindGroup && this.warpVolBg && this.cursorProbe && sceneView) {
      const ts = this.profiler?.timestampWritesFor('raymarch');
      const pass = encoder.beginRenderPass({
        ...(ts ? { timestampWrites: ts } : {}),
        colorAttachments: [
          {
            view: sceneView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.warpPipeline);
      pass.setBindGroup(0, this.warpBindGroup);
      pass.setBindGroup(1, this.warpVolBg);
      pass.setBindGroup(2, this.cursorProbe.bindGroup);
      pass.draw(3);
      pass.end();
    }

    if (!opts.disableProbe) {
      this.cursorProbe?.encodeReadback(encoder);
    }

    this.post.encodeTaa(encoder, this.width, this.height, blendFactor, isProgressive);
  }

  _submitFrame(commandBuffer) {
    this.device.queue.submit([commandBuffer]);
    this.profiler?.afterSubmit();
    this.cursorProbe?.afterSubmit();
    for (const slot of this._reduceStaging) {
      if (slot.pendingCopy && !slot.mapping) {
        slot.pendingCopy = false;
        slot.mapping = true;
        slot.buf.mapAsync(GPUMapMode.READ).then(
          () => {
            if (!this._disposed) {
              const arr = new Float32Array(slot.buf.getMappedRange());
              this._energyIntegral = {
                negEnergy: arr[0],
                posEnergy: arr[1],
                peakAbsT00: arr[2],
                peakHazard: arr[3],
              };
            }
            slot.buf.unmap();
            slot.mapping = false;
          },
          () => {
            slot.mapping = false;
          }
        );
      }
    }
    if (this._useQueueBackpressure) {
      this._inFlight++;
      this.device.queue.onSubmittedWorkDone().then(
        () => {
          this._inFlight = Math.max(0, this._inFlight - 1);
        },
        () => {
          this._inFlight = 0;
        }
      );
    }
  }

  render(state, camMatrices, simTime = 0, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;

    const opts = options || {};
    const targetScale = Number(opts.effectiveResolutionScale ?? state?.resolutionScale ?? this.resolutionScale) || 1.0;
    if (this.width === 0 || this.height === 0 || Math.abs(targetScale - this.resolutionScale) > 1e-4) {
      this.resize(targetScale);
    }

    if (
      this._useQueueBackpressure &&
      !opts.forceComposite &&
      !opts.ignoreBackpressure &&
      this._inFlight >= MAX_FRAMES_IN_FLIGHT
    ) {
      return false;
    }

    const cam = extractCamVectors(camMatrices);
    const camMoved = this._didCameraMove(camMatrices, cam);
    const isProgressive = Boolean(state.paused && !camMoved);

    if (isProgressive !== this._wasProgressive) {
      this.sampleCount = 0;
      this._wasProgressive = isProgressive;
      this._postDirty = true;
    }

    if (camMoved) {
      this._postDirty = true;
    }

    if (isProgressive) {
      if (this.sampleCount < MAX_PROGRESSIVE_SAMPLES) {
        this.frameIndex++;
        this.sampleCount++;

        const jitterX = this.sampleCount === 1 ? 0.0 : halton(this.sampleCount, 2) - 0.5;
        const jitterY = this.sampleCount === 1 ? 0.0 : halton(this.sampleCount, 3) - 0.5;
        const blendFactor = this._hardReset ? 1.0 : 1.0 / this.sampleCount;
        this._hardReset = false;

        this.profiler?.beginFrame();

        const encoder = this.device.createCommandEncoder({ label: 'frame-progressive' });
        this._encodeWarpAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, true);
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (this._postDirty || opts.forceComposite) {
        this.profiler?.beginFrame();
        const encoder = this.device.createCommandEncoder({ label: 'frame-regrade' });
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (this.cursorProbe?.hasActiveTarget() && this.cursorProbe?.isDirty()) {
        this.profiler?.beginFrame();
        const encoder = this.device.createCommandEncoder({ label: 'frame-probe' });
        this._encodeWarpAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        return false;
      }
      return false;
    }

    this.frameIndex++;
    let blendFactor;
    if (this._hardReset || this.sampleCount === 0) {
      blendFactor = 1.0;
      this.sampleCount = 1;
      this._hardReset = false;
    } else if (camMoved) {
      blendFactor = 0.28;
      this.sampleCount = 1;
    } else {
      blendFactor = 0.14;
      this.sampleCount = Math.min(16, this.sampleCount + 1);
    }

    const jitterIdx = (this.frameIndex % 16) + 1;
    const jitterX = blendFactor >= 0.999 ? 0.0 : halton(jitterIdx, 2) - 0.5;
    const jitterY = blendFactor >= 0.999 ? 0.0 : halton(jitterIdx, 3) - 0.5;

    this.profiler?.beginFrame();

    const encoder = this.device.createCommandEncoder({ label: 'frame-taa' });
    this._encodeWarpAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, false);
    this.post.encodeBloomAndAnamorphic(encoder, state);
    this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
    this.profiler?.endFrame(encoder);
    this._submitFrame(encoder.finish());
    this._postDirty = false;
    return true;
  }

  async capturePNG(state, camMatrices, simTime = 0) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state.resolutionScale);
    const cam = extractCamVectors(camMatrices);
    const w = this.width;
    const h = this.height;
    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;

    const offscreenTex = this.device.createTexture({
      label: 'capture-png-rt',
      size: [w, h, 1],
      format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const stagingBuf = this.device.createBuffer({
      label: 'capture-png-staging',
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'capture-png' });
      if (this.sampleCount === 0 || this._hardReset) {
        this.frameIndex++;
        this.sampleCount = 1;
        this._hardReset = false;
        this._encodeWarpAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
          disableProbe: true,
        });
      }
      this.post.encodeBloomAndAnamorphic(encoder, state);
      this.post.encodeComposite(
        encoder,
        state,
        this.width,
        this.height,
        simTime,
        this.frameIndex,
        offscreenTex.createView()
      );
      encoder.copyTextureToBuffer(
        { texture: offscreenTex },
        { buffer: stagingBuf, bytesPerRow, rowsPerImage: h },
        [w, h, 1]
      );
      this.device.queue.submit([encoder.finish()]);

      await stagingBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(stagingBuf.getMappedRange());
      const rgba = new Uint8ClampedArray(w * h * 4);
      const isBgra = this.canvasFormat.startsWith('bgra');

      for (let y = 0; y < h; y++) {
        const srcRow = y * bytesPerRow;
        const dstRow = y * w * 4;
        if (isBgra) {
          for (let x = 0; x < w; x++) {
            const si = srcRow + x * 4;
            const di = dstRow + x * 4;
            rgba[di + 0] = mapped[si + 2];
            rgba[di + 1] = mapped[si + 1];
            rgba[di + 2] = mapped[si + 0];
            rgba[di + 3] = 255;
          }
        } else {
          for (let x = 0; x < w; x++) {
            const si = srcRow + x * 4;
            const di = dstRow + x * 4;
            rgba[di + 0] = mapped[si + 0];
            rgba[di + 1] = mapped[si + 1];
            rgba[di + 2] = mapped[si + 2];
            rgba[di + 3] = 255;
          }
        }
      }
      stagingBuf.unmap();

      const outCanvas = document.createElement('canvas');
      outCanvas.width = w;
      outCanvas.height = h;
      const ctx2d = outCanvas.getContext('2d');
      ctx2d.putImageData(new ImageData(rgba, w, h), 0, 0);

      return await new Promise((resolve, reject) => {
        outCanvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error('Failed to encode offscreen readback frame to PNG.'));
        }, 'image/png');
      });
    } finally {
      stagingBuf.destroy();
      offscreenTex.destroy();
    }
  }

  dispose() {
    this._disposed = true;
    this.cursorProbe?.dispose();
    this.profiler?.dispose();
    this.post?.dispose();
    this.volumeNoiseTex?.destroy();
    this.shiftVolTex?.destroy();
    this.energyVolTex?.destroy();
    this.blackbodyTex?.destroy();
    this.blueNoiseTex?.destroy();
    if (this.skyTex && this.skyTex !== this.procSkyTex) {
      this.skyTex.destroy();
    }
    this.procSkyTex?.destroy();
    this.warpUniformBuf?.destroy();
    this._bakeUbo?.destroy();
    this._volMetaBuf?.destroy();
    this._reducePartialsBuf?.destroy();
    this._reduceResultBuf?.destroy();
    for (const slot of this._reduceStaging) {
      slot.buf?.destroy();
    }
    try {
      this.context?.unconfigure?.();
    } catch {
      // Ignore
    }
    try {
      this.device?.destroy?.();
    } catch {
      // Ignore
    }
  }
}
