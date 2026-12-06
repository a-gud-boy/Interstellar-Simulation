/**
 * Renderer.js — WebGPU rgba16float/rg11b10ufloat multi-pass HDR rendering pipeline
 * for Binary Black Hole Inspiral & Gravitational Wave Lensing Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Per-frame 256x256 rgba16float Compute Shader co-rotating tidal hydrodynamics (TIDAL_FIELD_COMPUTE_WGSL)
 *  - Pass 1: Brill-Lindquist + 1PN GM + Cartesian TT GW geodesic ray-tracer (BINARY_BH_WGSL)
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../../../../shared/shaders/common.wgsl.js';
import { TIDAL_FIELD_COMPUTE_WGSL } from '../shaders/tidal.wgsl.js';
import { BINARY_BH_WGSL } from '../shaders/binary.wgsl.js';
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
import { createCursorProbe } from '../../../../shared/engine/cursorProbe.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../../../../shared/assets/skyLoader.js';
import { createBlackbodyLUT, createBlueNoiseLUT } from '../../../../shared/assets/physicalLuts.js';
import { computeBinaryState } from './Physics.js';

const VOLUME_SIZE = 128;
const TIDAL_SIZE = 384;
const MAX_DPR = 1.5;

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
    this.tidalComputed = false;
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
    this.tidalReadIdx = 0;
    this.tidalWriteIdx = 1;
    this._tidalReset = true;
    this._lastTidalSig = null;
    this._tidalSigStore = new Float64Array(5);
    this._fallbackBinOpts = {
      out: { c1: [0, 0, 0], c2: [0, 0, 0], v1: [0, 0, 0], v2: [0, 0, 0] },
    };

    this._hardReset = true;
    this._postDirty = true;
    this._wasProgressive = false;
    this._disposed = false;
    this._inFlight = 0;
    this._useQueueBackpressure = true;

    this.tidalBindGroups = [null, null];
    this.binBindGroups = [null, null];
    this.cursorProbe = null;
    this.post = null;

    // 288 bytes = 18 vec4 slots for BinaryUniforms; 64 bytes = 4 vec4 slots for TidalUniforms
    this._binBufData = new ArrayBuffer(288);
    this._binF32 = new Float32Array(this._binBufData);
    this._binI32 = new Int32Array(this._binBufData);
    this._tidalF32 = new Float32Array(16);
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
      modTidal,
      modBinary,
    ] = await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
      this._compileModule('tidal', TIDAL_FIELD_COMPUTE_WGSL, true),
      this._compileModule('binary', BINARY_BH_WGSL, true),
    ]);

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

    if (modTidal) {
      this.tidalBgl = device.createBindGroupLayout({
        label: 'tidal-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
        ],
      });
      this.tidalInitPipeline = device.createComputePipeline({
        label: 'tidal-init-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.tidalBgl] }),
        compute: { module: modTidal, entryPoint: 'cs_init' },
      });
      this.tidalPipeline = device.createComputePipeline({
        label: 'tidal-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.tidalBgl] }),
        compute: { module: modTidal, entryPoint: 'main' },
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

    if (modBinary) {
      this.cursorProbe = createCursorProbe(device);
      this.binBgl = device.createBindGroupLayout({
        label: 'binary-bgl',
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
          { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        ],
      });
      this.binPipeline = device.createRenderPipeline({
        label: 'binary-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.binBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modBinary, entryPoint: 'vs_main' },
        fragment: {
          module: modBinary,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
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

    this.binUniformBuf = makeUbo('binary-ubo', 288);
    this.tidalUniformBuf = makeUbo('tidal-ubo', 64);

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

    this._createTidalTextures();

    await device.queue.onSubmittedWorkDone();
    const syncStart = performance.now();
    const probeEnc = device.createCommandEncoder({ label: 'sync-probe' });
    device.queue.submit([probeEnc.finish()]);
    await device.queue.onSubmittedWorkDone();
    this._useQueueBackpressure = performance.now() - syncStart < 20.0;

    this._rebuildBinaryBindGroups();
    this.resize(1.0);
  }

  _createTidalTextures() {
    const device = this.device;
    const makeTidalTex = (label) =>
      device.createTexture({
        label,
        size: [TIDAL_SIZE, TIDAL_SIZE, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });

    this.tidalTexA = makeTidalTex('tidal-field-a');
    this.tidalTexB = makeTidalTex('tidal-field-b');
    this.tidalViews = [this.tidalTexA.createView(), this.tidalTexB.createView()];

    if (this.tidalBgl) {
      this.tidalBindGroups = [
        device.createBindGroup({
          label: 'tidal-bg-0',
          layout: this.tidalBgl,
          entries: [
            { binding: 0, resource: { buffer: this.tidalUniformBuf } },
            { binding: 1, resource: this.tidalViews[0] },
            { binding: 2, resource: this.sLinearClamp },
            { binding: 3, resource: this.tidalViews[1] },
          ],
        }),
        device.createBindGroup({
          label: 'tidal-bg-1',
          layout: this.tidalBgl,
          entries: [
            { binding: 0, resource: { buffer: this.tidalUniformBuf } },
            { binding: 1, resource: this.tidalViews[1] },
            { binding: 2, resource: this.sLinearClamp },
            { binding: 3, resource: this.tidalViews[0] },
          ],
        }),
      ];
    }

    // Seed initial tidal hydrodynamics immediately on startup (cs_init + warm-up burst)
    if (this.tidalInitPipeline && this.tidalPipeline && this.tidalBindGroups[0]) {
      const defBin = computeBinaryState({ massRatio: 1.0, separation: 7.4 }, 0.0);
      const halfSz = Math.max(28.0 * 1.15, defBin.d * 3.8);
      this._writeTidalUniforms(
        { diskDensity: 1.15, bridgeIntensity: 1.25, diskOuterRadius: 28.0 },
        defBin,
        halfSz,
        0.0,
        0.028,
        false
      );
      const enc = device.createCommandEncoder({ label: 'init-tidal' });
      const wg = Math.ceil(TIDAL_SIZE / 8);
      {
        const pass = enc.beginComputePass();
        pass.setPipeline(this.tidalInitPipeline);
        pass.setBindGroup(0, this.tidalBindGroups[this.tidalReadIdx]);
        pass.dispatchWorkgroups(wg, wg, 1);
        pass.end();
        const tmp = this.tidalReadIdx;
        this.tidalReadIdx = this.tidalWriteIdx;
        this.tidalWriteIdx = tmp;
      }
      for (let step = 0; step < 28; step++) {
        const pass = enc.beginComputePass();
        pass.setPipeline(this.tidalPipeline);
        pass.setBindGroup(0, this.tidalBindGroups[this.tidalReadIdx]);
        pass.dispatchWorkgroups(wg, wg, 1);
        pass.end();
        const tmp = this.tidalReadIdx;
        this.tidalReadIdx = this.tidalWriteIdx;
        this.tidalWriteIdx = tmp;
      }
      device.queue.submit([enc.finish()]);
      this.tidalComputed = true;
    }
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

  _rebuildBinaryBindGroups() {
    if (!this.binBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView || !this.tidalViews?.[0]) {
      return;
    }
    for (let idx = 0; idx < 2; idx++) {
      this.binBindGroups[idx] = this.device.createBindGroup({
        label: `binary-bg-${idx}`,
        layout: this.binBgl,
        entries: [
          { binding: 0, resource: { buffer: this.binUniformBuf } },
          { binding: 1, resource: this.volumeNoiseView },
          { binding: 2, resource: this.sVolumeRepeat },
          { binding: 3, resource: this.skyView },
          { binding: 4, resource: this.procSkyView },
          { binding: 5, resource: this.sSkyAniso },
          { binding: 6, resource: this.blackbodyView },
          { binding: 7, resource: this.sLinearClamp },
          { binding: 8, resource: this.blueNoiseView },
          { binding: 9, resource: this.tidalViews[idx] },
        ],
      });
    }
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
      this._rebuildBinaryBindGroups();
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
        this._rebuildBinaryBindGroups();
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
    this._rebuildBinaryBindGroups();
    if (oldPlaceholder && oldPlaceholder !== baked && oldPlaceholder !== this.skyTex) {
      oldPlaceholder.destroy();
    }
  }

  resetTidalField() {
    this._tidalReset = true;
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

  setCursorProbeEnabled(enabled) {
    this.cursorProbe?.setEnabled(enabled);
  }

  setCursorProbeTarget(nx, ny, active = true) {
    this.cursorProbe?.setCursorNormalized(nx, ny, active);
  }

  getCursorProbeReading() {
    return this.cursorProbe?.getReading() || null;
  }

  setProfilerEnabled(enabled) {
    this.profiler?.setEnabled(enabled);
  }

  getProfilerMetrics() {
    return this.profiler ? this.profiler.getMetrics() : null;
  }

  getAllShadersCompiled() {
    const entries = Object.values(this.shaderStatus);
    return entries.length > 0 && entries.every((s) => s.ok);
  }

  _writeTidalUniforms(state, binState, fieldHalfSize, simTime, dtSec, forceReset) {
    const f = this._tidalF32;
    f[0] = binState.d;
    f[1] = binState.q;
    f[2] = binState.omega;
    f[3] = state.diskDensity;

    f[4] = state.bridgeIntensity;
    f[5] = state.diskOuterRadius;
    f[6] = fieldHalfSize;
    f[7] = simTime;

    f[8] = dtSec;
    f[9] = forceReset ? 1.0 : 0.0;
    f[10] = binState.rocheL1;
    f[11] = binState.rocheL2;

    f[12] = binState.rCavity;
    f[13] = binState.ringdownFactor || 0.0;
    f[14] = 0.0;
    f[15] = 0.0;

    this.device.queue.writeBuffer(this.tidalUniformBuf, 0, f);
  }

  _writeBinaryUniforms(state, camData, simTime, binState, fieldHalfSize, jitterX, jitterY) {
    const f = this._binF32;
    const i = this._binI32;
    const basis = camData.basis;
    const skyRot = state.skyRotation || [0.42, 0.22];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = camData.fovY;
    f[7] = binState.phaseRad;

    f[8] = camData.pos[0];
    f[9] = camData.pos[1];
    f[10] = camData.pos[2];
    f[11] = state.relativisticMode;

    f[12] = basis[0];
    f[13] = basis[1];
    f[14] = basis[2];
    f[15] = state.lensingStrength;

    f[16] = basis[3];
    f[17] = basis[4];
    f[18] = basis[5];
    f[19] = state.diskTemp;

    f[20] = basis[6];
    f[21] = basis[7];
    f[22] = basis[8];
    f[23] = state.diskDensity;

    f[24] = state.diskThickness;
    f[25] = state.diskOuterRadius;
    f[26] = state.turbulence;
    f[27] = state.bridgeIntensity;

    f[28] = state.gwAmplitude;
    f[29] = state.skyIntensity;
    f[30] = skyRot[0] || 0;
    f[31] = skyRot[1] || 0;

    i[32] = this.frameIndex | 0;
    i[33] = state.skyMode | 0;
    i[34] = state.quality | 0;
    i[35] = 0;

    f[36] = binState.m1;
    f[37] = binState.m2;
    f[38] = binState.d;
    f[39] = binState.eta;

    f[40] = binState.c1[0];
    f[41] = binState.c1[1];
    f[42] = binState.c1[2];
    f[43] = binState.omega;

    f[44] = binState.c2[0];
    f[45] = binState.c2[1];
    f[46] = binState.c2[2];
    f[47] = binState.gwWaveOmega;

    f[48] = binState.v1[0];
    f[49] = binState.v1[1];
    f[50] = binState.v1[2];
    f[51] = binState.rH1;

    f[52] = binState.v2[0];
    f[53] = binState.v2[1];
    f[54] = binState.v2[2];
    f[55] = binState.rH2;

    const rOuter = Math.max(state.diskOuterRadius, binState.rCavity + 4.0);
    const camR = Math.hypot(camData.pos[0], camData.pos[1], camData.pos[2]);
    const escapeR = Math.max(Math.max(rOuter * 1.85, camR * 1.65), 62.0);
    const clampVal = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const tanHalfFov = Math.tan(clampVal(camData.fovY, 0.1, 2.8) * 0.5);
    const maxDiskSlabY = (0.054 + 0.033 * rOuter * 1.30) * Math.max(state.diskThickness, 0.15) * 2.75;

    f[56] = fieldHalfSize;
    f[57] = escapeR;
    f[58] = tanHalfFov;
    f[59] = binState.rCavity;

    const flowCycle = 15.0;
    const tNorm0 = simTime / flowCycle;
    const phase0 = tNorm0 - Math.floor(tNorm0);
    const tNorm1 = tNorm0 + 0.5;
    const phase1 = tNorm1 - Math.floor(tNorm1);
    f[60] = 0.5 - 0.5 * Math.cos(Math.PI * 2.0 * phase0);
    f[61] = (phase0 - 0.5) * flowCycle;
    f[62] = (phase1 - 0.5) * flowCycle;
    f[63] = simTime * 0.038;

    f[64] = Math.cos(binState.phaseRad);
    f[65] = Math.sin(binState.phaseRad);
    f[66] = Math.cos(skyRot[0] || 0);
    f[67] = Math.sin(skyRot[0] || 0);

    f[68] = Math.cos(skyRot[1] || 0);
    f[69] = Math.sin(skyRot[1] || 0);
    f[70] = binState.ringdownFactor || 0.0;
    f[71] = maxDiskSlabY;

    this.device.queue.writeBuffer(this.binUniformBuf, 0, this._binBufData);
  }

  _encodeTidalIfNeeded(encoder, state, binState, fieldHalfSize, simTime, dtSec, isProgressive) {
    if (state.diskDensity <= 0.001 && state.bridgeIntensity <= 0.001) {
      this._tidalReset = true;
      this._lastTidalSig = null;
      return;
    }

    const q = binState.q;
    const dens = state.diskDensity;
    const bridge = state.bridgeIntensity;
    const outer = state.diskOuterRadius;
    const d = binState.d;

    let needReset = this._tidalReset || !this._lastTidalSig;
    if (!needReset) {
      const prev = this._lastTidalSig;
      if (
        Math.abs(q - prev[0]) > 1e-4 ||
        Math.abs(dens - prev[1]) > 1e-3 ||
        Math.abs(bridge - prev[2]) > 1e-3 ||
        Math.abs(outer - prev[3]) > 0.1 ||
        Math.abs(d - prev[4]) > 1.25
      ) {
        needReset = true;
      }
    }

    if (needReset || (!isProgressive && dtSec > 0.0)) {
      if (this.tidalPipeline && this.tidalBindGroups[this.tidalReadIdx]) {
        const wg = Math.ceil(TIDAL_SIZE / 8);
        if (needReset && this.tidalInitPipeline) {
          this._writeTidalUniforms(
            state,
            binState,
            fieldHalfSize,
            simTime,
            0.028,
            false
          );
          const initPass = encoder.beginComputePass();
          initPass.setPipeline(this.tidalInitPipeline);
          initPass.setBindGroup(0, this.tidalBindGroups[this.tidalReadIdx]);
          initPass.dispatchWorkgroups(wg, wg, 1);
          initPass.end();
          const tmp0 = this.tidalReadIdx;
          this.tidalReadIdx = this.tidalWriteIdx;
          this.tidalWriteIdx = tmp0;

          for (let sub = 0; sub < 28; sub++) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.tidalPipeline);
            pass.setBindGroup(0, this.tidalBindGroups[this.tidalReadIdx]);
            pass.dispatchWorkgroups(wg, wg, 1);
            pass.end();
            const tmp = this.tidalReadIdx;
            this.tidalReadIdx = this.tidalWriteIdx;
            this.tidalWriteIdx = tmp;
          }
        } else {
          const dtSub = Math.min(Math.max(dtSec, 0.004), 0.033) * 0.5;
          this._writeTidalUniforms(
            state,
            binState,
            fieldHalfSize,
            simTime,
            dtSub,
            false
          );
          for (let sub = 0; sub < 2; sub++) {
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.tidalPipeline);
            pass.setBindGroup(0, this.tidalBindGroups[this.tidalReadIdx]);
            pass.dispatchWorkgroups(wg, wg, 1);
            pass.end();
            const tmp = this.tidalReadIdx;
            this.tidalReadIdx = this.tidalWriteIdx;
            this.tidalWriteIdx = tmp;
          }
        }
        this.tidalComputed = true;
      }
      this._tidalReset = false;
      this._tidalSigStore[0] = q;
      this._tidalSigStore[1] = dens;
      this._tidalSigStore[2] = bridge;
      this._tidalSigStore[3] = outer;
      this._tidalSigStore[4] = d;
      this._lastTidalSig = this._tidalSigStore;
    }
  }

  _encodeBinaryAndTaa(encoder, state, camData, simTime, binState, fieldHalfSize, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._writeBinaryUniforms(state, camData, simTime, binState, fieldHalfSize, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const binBg = this.binBindGroups[this.tidalReadIdx];
    const sceneView = this.post.getSceneView();
    if (this.binPipeline && binBg && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.binPipeline);
      pass.setBindGroup(0, binBg);
      pass.setBindGroup(1, this.cursorProbe.bindGroup);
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

  render(state, camData, simTime, binState = null, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;

    const targetScale = Number(options?.effectiveResolutionScale ?? state?.resolutionScale ?? this.resolutionScale) || 1.0;
    if (this.width === 0 || this.height === 0 || Math.abs(targetScale - this.resolutionScale) > 1e-4) {
      this.resize(targetScale);
    }

    if (
      this._useQueueBackpressure &&
      !options.forceComposite &&
      !options.ignoreBackpressure &&
      this._inFlight >= MAX_FRAMES_IN_FLIGHT
    ) {
      return false;
    }

    const activeBin = binState || computeBinaryState(state, simTime * 0.25, this._fallbackBinOpts);
    const fieldHalfSize = Math.max(Math.max(state.diskOuterRadius, activeBin.rCavity + 4.0) * 1.15, activeBin.d * 3.8);
    const dtSec = Math.max(0.0, Math.min(0.05, Number(options.dt ?? 0.016)));

    const isProgressive = Boolean(state.paused && !camData.moved);

    if (isProgressive !== this._wasProgressive) {
      this.sampleCount = 0;
      this._wasProgressive = isProgressive;
      this._postDirty = true;
    }

    if (camData.moved) {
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
        this._encodeTidalIfNeeded(encoder, state, activeBin, fieldHalfSize, simTime, 0.0, true);
        this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, jitterX, jitterY, blendFactor, true);
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (this._postDirty || options.forceComposite) {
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
        this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, 0.0, 0.0, 0.0, true);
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
    } else if (camData.moved) {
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
    this._encodeTidalIfNeeded(encoder, state, activeBin, fieldHalfSize, simTime, dtSec, false);
    this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, jitterX, jitterY, blendFactor, false);
    this.post.encodeBloomAndAnamorphic(encoder, state);
    this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
    this.profiler?.endFrame(encoder);
    this._submitFrame(encoder.finish());
    this._postDirty = false;
    return true;
  }

  async capturePNG(state, camData, simTime, binState = null) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state.resolutionScale);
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

    const activeBin = binState || computeBinaryState(state, simTime * 0.25, this._fallbackBinOpts);
    const fieldHalfSize = Math.max(Math.max(state.diskOuterRadius, activeBin.rCavity + 4.0) * 1.15, activeBin.d * 3.8);

    try {
      const encoder = this.device.createCommandEncoder({ label: 'capture-png' });
      if (this.sampleCount === 0 || this._hardReset) {
        this.frameIndex++;
        this.sampleCount = 1;
        this._hardReset = false;
        this._encodeTidalIfNeeded(encoder, state, activeBin, fieldHalfSize, simTime, 0.0, true);
        this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, 0.0, 0.0, 1.0, Boolean(state.paused), {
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
    this.tidalTexA?.destroy();
    this.tidalTexB?.destroy();
    this.volumeNoiseTex?.destroy();
    this.blackbodyTex?.destroy();
    this.blueNoiseTex?.destroy();
    if (this.skyTex && this.skyTex !== this.procSkyTex) {
      this.skyTex.destroy();
    }
    this.procSkyTex?.destroy();
    this.binUniformBuf?.destroy();
    this.tidalUniformBuf?.destroy();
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
