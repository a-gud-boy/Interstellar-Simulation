/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Volumetric Multi-Scattering Supernova Remnant Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Volumetric multi-scattering nebula ray-tracer (SUPERNOVA_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../../../../shared/shaders/common.wgsl.js';
import { SUPERNOVA_WGSL } from '../shaders/supernova.wgsl.js';
import { SUPERNOVA_BAKE_WGSL } from '../shaders/supernova_bake.wgsl.js';
import {
  SharedPostPipeline,
  MAX_PROGRESSIVE_SAMPLES,
  halton,
  formatAdapterName,
  formatWgslMessages,
  requestDeviceWithOptionalFeatures,
} from '../../../../shared/engine/SharedPostPipeline.js';
import { createPassProfiler } from '../../../../shared/engine/gpuProfiler.js';
import { createCursorProbe } from '../../../../shared/engine/cursorProbe.js';
import { evalSedovTaylor, evalSupernovaCentralTempK } from './Physics.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../../../../shared/assets/skyLoader.js';
import { createBlackbodyLUT, createBlueNoiseLUT } from '../../../../shared/assets/physicalLuts.js';

const VOLUME_SIZE = 128;
const REMNANT_LUT_SIZE = 80;
const REMNANT_LUT_HALF_EXTENT_NORM = 1.50;
const MAX_DPR = 1.5;
const MAX_FRAMES_IN_FLIGHT = 3;

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, 10.6];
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
  forward = forward || [0, 0, -1];
  const fovY = Number.isFinite(camMatrices?.fovY) ? camMatrices.fovY : (48 * Math.PI) / 180;
  return { pos, right, up, forward, fovY };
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
    this.remnantLutBaked = false;
    this.remnantBakeCount = 0;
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

    this.supernovaBindGroup = null;
    this.supernovaExtraBindGroup = null;
    this.cursorProbe = null;
    this.post = null;

    // Locked 176 bytes = 11 vec4<f32> slots for SupernovaUniforms
    this._supernovaBufData = new ArrayBuffer(176);
    this._supernovaF32 = new Float32Array(this._supernovaBufData);

    // 64 bytes = 4 vec4<f32> slots for SupernovaBakeUniforms
    this._bakeBufData = new ArrayBuffer(64);
    this._bakeF32 = new Float32Array(this._bakeBufData);
    this._prevRemnantBakeSig = null;
  }

  static async create(canvas, options = {}) {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      const err = new Error('WebGPU (navigator.gpu) is unavailable in this browser.');
      err.code = 'NO_NAVIGATOR_GPU';
      throw err;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      const err = new Error('No WebGPU GPU adapter found.');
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
      addressModeW: 'clamp-to-edge',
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
      modSupernova,
      modSupernovaBake,
    ] = await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
      this._compileModule('supernova', SUPERNOVA_WGSL, true),
      this._compileModule('supernovaBake', SUPERNOVA_BAKE_WGSL, true),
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

    if (modSupernovaBake) {
      this.remnantBakeBgl = device.createBindGroupLayout({
        label: 'supernova-remnant-bake-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      this.remnantBakePipeline = device.createComputePipeline({
        label: 'supernova-remnant-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.remnantBakeBgl] }),
        compute: { module: modSupernovaBake, entryPoint: 'main' },
      });
    }

    this.supernovaExtraBgl = device.createBindGroupLayout({
      label: 'supernova-extra-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });

    if (modSupernova) {
      this.cursorProbe = createCursorProbe(device);
      this.supernovaBgl = device.createBindGroupLayout({
        label: 'supernova-bgl',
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
      this.supernovaPipeline = device.createRenderPipeline({
        label: 'supernova-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.supernovaBgl, this.supernovaExtraBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modSupernova, entryPoint: 'vs_main' },
        fragment: {
          module: modSupernova,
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

    this.supernovaUniformBuf = makeUbo('supernova-ubo', 176);
    this.remnantBakeUniformBuf = makeUbo('supernova-remnant-bake-ubo', 64);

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

    this.remnantLutTex = device.createTexture({
      label: 'supernova-remnant-lut-3d',
      size: [REMNANT_LUT_SIZE, REMNANT_LUT_SIZE, REMNANT_LUT_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.remnantLutView = this.remnantLutTex.createView();

    if (this.remnantBakeBgl) {
      this.remnantBakeBg = device.createBindGroup({
        label: 'supernova-remnant-bake-bg',
        layout: this.remnantBakeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.remnantBakeUniformBuf } },
          { binding: 1, resource: this.volumeNoiseView },
          { binding: 2, resource: this.sVolumeRepeat },
          { binding: 3, resource: this.remnantLutView },
        ],
      });
    }
    if (this.supernovaExtraBgl) {
      this.supernovaExtraBindGroup = device.createBindGroup({
        label: 'supernova-extra-bg',
        layout: this.supernovaExtraBgl,
        entries: [
          { binding: 0, resource: this.remnantLutView },
          { binding: 1, resource: this.sLinearClamp },
        ],
      });
    }

    await device.queue.onSubmittedWorkDone();
    const syncStart = performance.now();
    const probeEnc = device.createCommandEncoder({ label: 'sync-probe' });
    device.queue.submit([probeEnc.finish()]);
    await device.queue.onSubmittedWorkDone();
    this._useQueueBackpressure = performance.now() - syncStart < 20.0;

    this._rebuildSupernovaBindGroup();
    {
      const initEnc = device.createCommandEncoder({ label: 'init-remnant-lut-bake' });
      this._ensureRemnantLutBaked(initEnc, {
        shockAge: 0.002,
        rtTurbulence: 1.45,
        dustOpacity: 0.45,
        bokDensity: 0.35,
        shellThickness: 0.92,
        emissionGain: 1.15,
        bipolarPower: 0.45,
        curtainWeight: 0.0,
        filamentContrast: 1.45,
        expansionSpeed: 1.25,
      }, 0.0);
      device.queue.submit([initEnc.finish()]);
    }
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

  _rebuildSupernovaBindGroup() {
    if (!this.supernovaBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.supernovaBindGroup = this.device.createBindGroup({
      label: 'supernova-bg',
      layout: this.supernovaBgl,
      entries: [
        { binding: 0, resource: { buffer: this.supernovaUniformBuf } },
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
      this._rebuildSupernovaBindGroup();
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
        this._rebuildSupernovaBindGroup();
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
    this._rebuildSupernovaBindGroup();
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

  getDiagnostics() {
    return {
      shaderStatus: { ...this.shaderStatus },
      allShadersCompiled: this.getAllShadersCompiled(),
      volumeBaked: this.volumeBaked,
      remnantLutBaked: this.remnantLutBaked,
      remnantBakeCount: this.remnantBakeCount,
      skyMapLoaded: this.skyMapLoaded,
    };
  }

  _didCameraMove(camMatrices, cam) {
    let prev = this._prevCamSig;
    let sigChanged = false;
    if (!prev) {
      prev = new Float64Array(13);
      this._prevCamSig = prev;
      sigChanged = true;
    } else if (
      Math.abs(cam.pos[0] - prev[0]) > 1e-6 ||
      Math.abs(cam.pos[1] - prev[1]) > 1e-6 ||
      Math.abs(cam.pos[2] - prev[2]) > 1e-6 ||
      Math.abs(cam.right[0] - prev[3]) > 1e-6 ||
      Math.abs(cam.right[1] - prev[4]) > 1e-6 ||
      Math.abs(cam.right[2] - prev[5]) > 1e-6 ||
      Math.abs(cam.up[0] - prev[6]) > 1e-6 ||
      Math.abs(cam.up[1] - prev[7]) > 1e-6 ||
      Math.abs(cam.up[2] - prev[8]) > 1e-6 ||
      Math.abs(cam.forward[0] - prev[9]) > 1e-6 ||
      Math.abs(cam.forward[1] - prev[10]) > 1e-6 ||
      Math.abs(cam.forward[2] - prev[11]) > 1e-6 ||
      Math.abs(cam.fovY - prev[12]) > 1e-6
    ) {
      sigChanged = true;
    }
    if (sigChanged) {
      prev[0] = cam.pos[0]; prev[1] = cam.pos[1]; prev[2] = cam.pos[2];
      prev[3] = cam.right[0]; prev[4] = cam.right[1]; prev[5] = cam.right[2];
      prev[6] = cam.up[0]; prev[7] = cam.up[1]; prev[8] = cam.up[2];
      prev[9] = cam.forward[0]; prev[10] = cam.forward[1]; prev[11] = cam.forward[2];
      prev[12] = cam.fovY;
    }
    return typeof camMatrices?.moved === 'boolean' ? (camMatrices.moved || sigChanged) : sigChanged;
  }

  _writeSupernovaUniforms(state, cam, simTime, jitterX, jitterY, isProgressive) {
    const f = this._supernovaF32;
    const st = evalSedovTaylor(state.shockAge);
    const centralTempK = evalSupernovaCentralTempK(st.ageYears, state.starLuminosity);
    const skyRot = state.skyRotation || [0.42, 0.16];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = (state.paletteMode | 0);

    f[8] = cam.pos[0];
    f[9] = cam.pos[1];
    f[10] = cam.pos[2];
    f[11] = st.worldShockRadius;

    f[12] = cam.right[0];
    f[13] = cam.right[1];
    f[14] = cam.right[2];
    f[15] = st.shockAgeNorm;

    f[16] = cam.up[0];
    f[17] = cam.up[1];
    f[18] = cam.up[2];
    f[19] = Number.isFinite(state.rtTurbulence) ? state.rtTurbulence : 1.25;

    f[20] = cam.forward[0];
    f[21] = cam.forward[1];
    f[22] = cam.forward[2];
    f[23] = Number.isFinite(state.dustOpacity) ? state.dustOpacity : 0.72;

    f[24] = Number.isFinite(state.hgAnisotropy) ? state.hgAnisotropy : 0.58;
    f[25] = Number.isFinite(state.starLuminosity) ? state.starLuminosity : 1.40;
    f[26] = Number.isFinite(state.filamentContrast) ? state.filamentContrast : 1.15;
    f[27] = Number.isFinite(state.cavityGlow) ? state.cavityGlow : 1.25;

    f[28] = Number.isFinite(state.skyIntensity) ? state.skyIntensity : 0.95;
    f[29] = (state.skyMode | 0);
    f[30] = skyRot[0] || 0;
    f[31] = skyRot[1] || 0;

    f[32] = (state.quality | 0);
    f[33] = Number.isFinite(state.expansionSpeed) ? state.expansionSpeed : 1.00;
    f[34] = centralTempK;
    f[35] = isProgressive ? 1.0 : 0.0;

    f[36] = Number.isFinite(state.bokDensity) ? state.bokDensity : 0.35;
    f[37] = Number.isFinite(state.shellThickness) ? state.shellThickness : 0.95;
    f[38] = Number.isFinite(state.emissionGain) ? state.emissionGain : 1.20;
    f[39] = 0.0;

    f[40] = Number.isFinite(state.bipolarPower) ? state.bipolarPower : 0.95;
    f[41] = Number.isFinite(state.jetPower) ? state.jetPower : 1.60;
    f[42] = Number.isFinite(state.ringStrength) ? state.ringStrength : 1.35;
    f[43] = Number.isFinite(state.curtainWeight) ? state.curtainWeight : 0.0;

    this.device.queue.writeBuffer(this.supernovaUniformBuf, 0, this._supernovaBufData);
  }

  _ensureRemnantLutBaked(encoder, state, simTime) {
    if (!this.remnantBakePipeline || !this.remnantBakeBg) return;

    const st = evalSedovTaylor(state?.shockAge);
    const rShock = Math.max(st.worldShockRadius, 0.5);
    const shockAgeNorm = Math.max(0.0, Math.min(1.0, st.shockAgeNorm));
    const rtTurbulence = Number.isFinite(state?.rtTurbulence) ? Math.max(state.rtTurbulence, 0.0) : 1.25;
    const dustOpacity = Number.isFinite(state?.dustOpacity) ? Math.max(state.dustOpacity, 0.0) : 0.72;
    const bokDensity = Number.isFinite(state?.bokDensity) ? Math.max(state.bokDensity, 0.0) : 0.35;
    const shellThickness = Number.isFinite(state?.shellThickness) ? Math.max(0.3, Math.min(2.5, state.shellThickness)) : 0.95;
    const emissionGain = Number.isFinite(state?.emissionGain) ? Math.max(state.emissionGain, 0.0) : 1.20;
    const bipolarPower = Number.isFinite(state?.bipolarPower) ? Math.max(0.0, Math.min(2.5, state.bipolarPower)) : 0.95;
    const curtainWeight = Number.isFinite(state?.curtainWeight) ? Math.max(0.0, Math.min(1.0, state.curtainWeight)) : 0.0;
    const filamentContrast = Number.isFinite(state?.filamentContrast) ? Math.max(state.filamentContrast, 0.1) : 1.15;
    const expansionSpeed = Number.isFinite(state?.expansionSpeed) ? Math.max(state.expansionSpeed, 0.0) : 1.00;
    const adv = (Number.isFinite(simTime) ? simTime : 0.0) * expansionSpeed * 0.028;

    const sig = [
      shockAgeNorm,
      rShock,
      rtTurbulence,
      dustOpacity,
      bokDensity,
      shellThickness,
      emissionGain,
      bipolarPower,
      curtainWeight,
      filamentContrast,
      adv,
    ];

    let changed = !this._prevRemnantBakeSig;
    if (!changed) {
      for (let i = 0; i < 10; i++) {
        if (Math.abs(sig[i] - this._prevRemnantBakeSig[i]) > 1e-4) {
          changed = true;
          break;
        }
      }
      if (!changed && Math.abs(sig[10] - this._prevRemnantBakeSig[10]) > 0.006) {
        changed = true;
      }
    }
    if (!changed) return;
    this._prevRemnantBakeSig = sig;

    const bf = this._bakeF32;
    bf[0] = REMNANT_LUT_SIZE;
    bf[1] = rShock;
    bf[2] = shockAgeNorm;
    bf[3] = rtTurbulence;
    bf[4] = dustOpacity;
    bf[5] = bokDensity;
    bf[6] = shellThickness;
    bf[7] = emissionGain;
    bf[8] = bipolarPower;
    bf[9] = curtainWeight;
    bf[10] = filamentContrast;
    bf[11] = adv;
    bf[12] = REMNANT_LUT_HALF_EXTENT_NORM;
    bf[13] = 0.0;
    bf[14] = 0.0;
    bf[15] = 0.0;
    this.device.queue.writeBuffer(this.remnantBakeUniformBuf, 0, this._bakeBufData);

    const pass = encoder.beginComputePass({ label: 'supernova-remnant-bake-pass' });
    pass.setPipeline(this.remnantBakePipeline);
    pass.setBindGroup(0, this.remnantBakeBg);
    const wg = Math.ceil(REMNANT_LUT_SIZE / 4);
    pass.dispatchWorkgroups(wg, wg, wg);
    pass.end();

    this.remnantLutBaked = true;
    this.remnantBakeCount++;
  }

  _encodeSupernovaAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._ensureRemnantLutBaked(encoder, state, simTime);
    this._writeSupernovaUniforms(state, cam, simTime, jitterX, jitterY, isProgressive);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.supernovaPipeline && this.supernovaBindGroup && this.supernovaExtraBindGroup && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.supernovaPipeline);
      pass.setBindGroup(0, this.supernovaBindGroup);
      pass.setBindGroup(1, this.supernovaExtraBindGroup);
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
        this._encodeSupernovaAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, true);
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
        this._encodeSupernovaAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true);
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
    this._encodeSupernovaAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, false);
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
        this._encodeSupernovaAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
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
    this.blackbodyTex?.destroy();
    this.blueNoiseTex?.destroy();
    if (this.skyTex && this.skyTex !== this.procSkyTex) {
      this.skyTex.destroy();
    }
    this.procSkyTex?.destroy();
    this.remnantLutTex?.destroy();
    this.remnantBakeUniformBuf?.destroy();
    this.supernovaUniformBuf?.destroy();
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
