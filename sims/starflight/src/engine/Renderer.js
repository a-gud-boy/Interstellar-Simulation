/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Relativistic Starflight & Special Relativity Bridge Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Exact Special Relativity aberration, Doppler sky/CMB & Penrose-Terrell
 *            foreground ray-tracer (STARFLIGHT_WGSL) with Halton(2,3) sub-pixel jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../../../../shared/shaders/common.wgsl.js';
import { STARFLIGHT_WGSL } from '../shaders/starflight.wgsl.js';
import { STAR_CATALOG_WGSL } from '../shaders/star_catalog.wgsl.js';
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
import { computeStarflightTelemetry } from './Physics.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../../../../shared/assets/skyLoader.js';
import { createBlackbodyLUT, createBlueNoiseLUT } from '../../../../shared/assets/physicalLuts.js';

const VOLUME_SIZE = 128;
const MAX_DPR = 1.5;
const FLIGHT_PERIOD_Z = 34.0 * 16.0;

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, 0];
  let right = camMatrices?.right;
  let up = camMatrices?.up;
  let forward = camMatrices?.forward;
  if ((!right || !up || !forward) && camMatrices?.basis) {
    const b = camMatrices.basis;
    right = right || [b[0], b[1], b[2]];
    up = up || [b[3], b[4], b[5]];
    forward = forward || [b[6], b[7], b[8]];
  }
  right = right || [-1, 0, 0];
  up = up || [0, 1, 0];
  forward = forward || [0, 0, 1];
  const fovY = Number.isFinite(camMatrices?.fovY) ? camMatrices.fovY : (56 * Math.PI) / 180;
  return { pos, right, up, forward, fovY };
}

function fillPhysicsStateSignature(state, out) {
  const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : null;
  const flightMode = (Number(state?.flightMode ?? 0) | 0) === 1 ? 1 : 0;
  const rapidity = Number.isFinite(Number(state?.rapidity)) ? Number(state.rapidity) : 1.472219;
  out[0] = flightMode;
  out[1] = flightMode === 1 ? 0.0 : rapidity;
  out[2] = Number.isFinite(Number(state?.properAccelG)) ? Number(state.properAccelG) : 1.0;
  out[3] = Number(state?.flightDir ?? 1) >= 0 ? 1 : -1;
  out[4] = Number(state?.aberrationMode ?? 1) ? 1 : 0;
  out[5] = Number.isFinite(Number(state?.dopplerStrength)) ? Number(state.dopplerStrength) : 1.0;
  out[6] = Number.isFinite(Number(state?.cmbVisibility)) ? Number(state.cmbVisibility) : 0.75;
  out[7] = Number.isFinite(Number(state?.starDensity)) ? Number(state.starDensity) : 1.25;
  out[8] = Number.isFinite(Number(state?.uvIrGain)) ? Number(state.uvIrGain) : 1.20;
  out[9] = Number.isFinite(Number(state?.geometryVisibility)) ? Number(state.geometryVisibility) : 1.25;
  out[10] = Number.isFinite(Number(state?.dustDensity)) ? Number(state.dustDensity) : 1.15;
  out[11] = Number.isFinite(Number(state?.dustStreakScale)) ? Number(state.dustStreakScale) : 1.0;
  out[12] = Number.isFinite(Number(state?.beamingGain)) ? Number(state.beamingGain) : 1.0;
  out[13] = Number.isFinite(Number(state?.cmbTempScale)) ? Number(state.cmbTempScale) : 1.0;
  out[14] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.95;
  out[15] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;
  out[16] = skyRot && Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.65;
  out[17] = skyRot && Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.18;
  out[18] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
  out[19] = (Number(state?.catalogMode ?? 1) | 0) === 0 ? 0 : 1;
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
    this.catalogLoaded = false;
    this.catalogStarCount = 0;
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
    this._deviceLost = false;
    this._inFlight = 0;
    this._useQueueBackpressure = true;
    this._prevCamSig = null;
    this._prevStateSig = null;
    this._prevFlightPosZ = null;
    this._prevProperTimeYr = null;
    this.cursorProbe = null;

    this.starflightBindGroup = null;
    this.catalogExtraBindGroup = null;
    this.catalogCullBindGroup = null;
    this.catalogQuadBindGroup = null;
    this.catalogTex = null;
    this.catalogView = null;
    this.post = null;

    // Locked 176 bytes = 11 vec4<f32> slots for StarflightUniforms
    this._starflightBufData = new ArrayBuffer(176);
    this._starflightF32 = new Float32Array(this._starflightBufData);
    this._catalogResetDrawArgs = new Uint32Array([6, 0, 0, 0]);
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

    device.lost.then(
      (info) => {
        if (renderer._disposed) return;
        renderer._deviceLost = true;
        renderer._inFlight = 0;
        const msg = `WebGPU device lost (${info?.reason || 'unknown'}): ${info?.message || 'GPU reset'}`;
        console.error('[Renderer]', msg);
        if (!renderer.errors.includes(msg)) {
          renderer.errors.push(msg);
        }
        try {
          renderer.onDeviceLost?.(info);
        } catch {
          // Ignore callback error on device loss
        }
      },
      () => {
        renderer._deviceLost = true;
        renderer._inFlight = 0;
      }
    );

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
      modStarflight,
      modCatalog,
    ] = await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
      this._compileModule('starflight', STARFLIGHT_WGSL, true),
      this._compileModule('starCatalog', STAR_CATALOG_WGSL, true),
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

    if (modStarflight) {
      this.cursorProbe = createCursorProbe(device);
      this.starflightBgl = device.createBindGroupLayout({
        label: 'starflight-bgl',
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
      this.starflightExtraBgl = device.createBindGroupLayout({
        label: 'starflight-extra-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        ],
      });
      this.starflightPipeline = device.createRenderPipeline({
        label: 'starflight-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.starflightBgl, this.starflightExtraBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modStarflight, entryPoint: 'vs_main' },
        fragment: {
          module: modStarflight,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modCatalog) {
      this.catalogCullBgl = device.createBindGroupLayout({
        label: 'star-catalog-cull-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        ],
      });
      this.catalogCullPipeline = device.createComputePipeline({
        label: 'star-catalog-cull-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.catalogCullBgl] }),
        compute: { module: modCatalog, entryPoint: 'cs_transform_cull' },
      });

      this.catalogQuadBgl = device.createBindGroupLayout({
        label: 'star-catalog-quad-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
          { binding: 6, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        ],
      });
      this.catalogQuadPipeline = device.createRenderPipeline({
        label: 'star-catalog-quad-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.catalogQuadBgl] }),
        vertex: { module: modCatalog, entryPoint: 'vs_star' },
        fragment: {
          module: modCatalog,
          entryPoint: 'fs_star',
          targets: [{
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          }],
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
      opticsProfile: 'starflight',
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

    this.starflightUniformBuf = makeUbo('starflight-ubo', 176);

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

    await this._initStarCatalog();

    // Flush startup work and probe queue completion latency (Firefox Bug 1870699 100ms poll timer)
    await device.queue.onSubmittedWorkDone();
    const syncStart = performance.now();
    const probeEnc = device.createCommandEncoder({ label: 'sync-probe' });
    device.queue.submit([probeEnc.finish()]);
    await device.queue.onSubmittedWorkDone();
    this._useQueueBackpressure = performance.now() - syncStart < 20.0;

    this._rebuildStarflightBindGroup();
    this.resize(1.0);
  }

  generateMipmaps(texture, width, height, mipLevelCount) {
    if (this._disposed || this._deviceLost || !this.mipmapPipeline || !texture || mipLevelCount <= 1) {
      return;
    }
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

  _rebuildStarflightBindGroup() {
    if (!this.starflightBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.starflightBindGroup = this.device.createBindGroup({
      label: 'starflight-bg',
      layout: this.starflightBgl,
      entries: [
        { binding: 0, resource: { buffer: this.starflightUniformBuf } },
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

  async _initStarCatalog() {
    const device = this.device;
    let starCount = 1;
    let payloadBytes = new Uint8Array(16);
    try {
      const catUrl = new URL('../../assets/star_catalog.bin', import.meta.url);
      const resp = await fetch(catUrl);
      if (resp.ok) {
        const buf = await resp.arrayBuffer();
        if (buf.byteLength >= 32) {
          const dv = new DataView(buf);
          const magic = dv.getUint32(0, true);
          const version = dv.getUint32(4, true);
          const count = dv.getUint32(8, true);
          if (magic === 0x52415453 && version === 1 && count > 0 && buf.byteLength === 16 + count * 16) {
            starCount = count;
            payloadBytes = new Uint8Array(buf, 16);
            this.catalogLoaded = true;
            this.catalogStarCount = count;
          }
        }
      }
    } catch (err) {
      console.warn('[Starflight] Failed to load star_catalog.bin; falling back to procedural:', err);
    }

    const paddedByteLength = Math.max(16, Math.ceil(payloadBytes.byteLength / 4) * 4);
    this.catalogStarBuf = device.createBuffer({
      label: 'star-catalog-storage',
      size: paddedByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.catalogStarBuf, 0, payloadBytes);

    this.visibleStarBuf = device.createBuffer({
      label: 'star-visible-storage',
      size: Math.max(1, starCount) * 32,
      usage: GPUBufferUsage.STORAGE,
    });

    this.catalogDrawIndirectBuf = device.createBuffer({
      label: 'star-draw-indirect',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.catalogDrawIndirectBuf, 0, this._catalogResetDrawArgs);

    if (this.catalogCullBgl && this.blackbodyView) {
      this.catalogCullBindGroup = device.createBindGroup({
        label: 'star-catalog-cull-bg',
        layout: this.catalogCullBgl,
        entries: [
          { binding: 0, resource: { buffer: this.starflightUniformBuf } },
          { binding: 1, resource: { buffer: this.catalogStarBuf } },
          { binding: 2, resource: { buffer: this.visibleStarBuf } },
          { binding: 3, resource: { buffer: this.catalogDrawIndirectBuf } },
          { binding: 4, resource: this.blackbodyView },
          { binding: 5, resource: this.sLinearClamp },
        ],
      });
    }

    if (this.catalogQuadBgl) {
      this.catalogQuadBindGroup = device.createBindGroup({
        label: 'star-catalog-quad-bg',
        layout: this.catalogQuadBgl,
        entries: [
          { binding: 0, resource: { buffer: this.starflightUniformBuf } },
          { binding: 6, resource: { buffer: this.visibleStarBuf } },
        ],
      });
    }
  }

  _ensureCatalogTexture(w, h) {
    if (this.catalogTex && this.catalogTex.width === w && this.catalogTex.height === h) {
      return;
    }
    this.catalogTex?.destroy();
    this.catalogTex = this.device.createTexture({
      label: 'star-catalog-hdr',
      size: [w, h, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.catalogView = this.catalogTex.createView();
    if (this.starflightExtraBgl) {
      this.catalogExtraBindGroup = this.device.createBindGroup({
        label: 'starflight-extra-bg',
        layout: this.starflightExtraBgl,
        entries: [{ binding: 0, resource: this.catalogView }],
      });
    }
  }

  resize(resolutionScale = this.resolutionScale, maxDpr = this.maxDpr) {
    if (this._disposed || this._deviceLost) return false;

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
    this._ensureCatalogTexture(nextW, nextH);
    this.resetAccumulation(true);
    return true;
  }

  setSkyTexture(skyResult) {
    if (!skyResult || this._disposed || this._deviceLost) return;

    const { texture, width, height, isRealMap } = skyResult;
    if (isRealMap && texture) {
      if (this.skyTex && this.skyTex !== this.procSkyTex && this.skyTex !== texture) {
        this.skyTex.destroy();
      }
      this.skyTex = texture;
      this.skyView = texture.createView();
      this.skyMapLoaded = true;
      this.skyDimensions = [width || 4096, height || 2048];
      this._rebuildStarflightBindGroup();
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
        this._rebuildStarflightBindGroup();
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
    if (this._procSkyBaked || this._disposed || this._deviceLost) return;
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
    this._rebuildStarflightBindGroup();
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

  markReset(hard = true) {
    this.resetAccumulation(hard);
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
      rendererName: this.rendererName,
      adapterInfo: this.adapterInfo ? { ...this.adapterInfo } : null,
      canvasFormat: this.canvasFormat,
      hdrFormat: this.hdrFormat,
      volumeBaked: this.volumeBaked,
      catalogLoaded: this.catalogLoaded,
      catalogStarCount: this.catalogStarCount,
      skyMapLoaded: this.skyMapLoaded,
      skyDimensions: [...this.skyDimensions],
      resolution: [this.width, this.height],
      dpr: this.dpr,
      samples: this.sampleCount,
      frameIndex: this.frameIndex,
      errors: [...this.errors],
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

  _syncStateChangeTracking(state, opts) {
    let scratch = this._stateSigScratch;
    if (!scratch) {
      scratch = new Float64Array(20);
      this._stateSigScratch = scratch;
    }
    fillPhysicsStateSignature(state, scratch);
    let prev = this._prevStateSig;
    let paramsChanged = false;
    if (!prev) {
      prev = new Float64Array(20);
      prev.set(scratch);
      this._prevStateSig = prev;
    } else {
      for (let i = 0; i < 20; i++) {
        const a = scratch[i];
        const b = prev[i];
        const tol = 1e-6 * Math.max(1.0, Math.abs(a), Math.abs(b));
        if (!Number.isFinite(a) || Math.abs(a - b) > tol) {
          paramsChanged = true;
          break;
        }
      }
      if (paramsChanged) {
        prev.set(scratch);
      }
    }

    const flightPosZ = Number.isFinite(Number(state?.flightPosZ)) ? Number(state.flightPosZ) : 0.0;
    let flightPosZChanged = false;
    let flightPosZJump = false;
    if (this._prevFlightPosZ === null) {
      this._prevFlightPosZ = flightPosZ;
    } else {
      const diff = flightPosZ - this._prevFlightPosZ;
      if (Math.abs(diff) > 1e-6) {
        flightPosZChanged = true;
        const wrappedDelta = Math.abs(
          (((diff + FLIGHT_PERIOD_Z * 0.5) % FLIGHT_PERIOD_Z) + FLIGHT_PERIOD_Z) % FLIGHT_PERIOD_Z -
          FLIGHT_PERIOD_Z * 0.5
        );
        if (wrappedDelta > 5.0) {
          flightPosZJump = true;
        }
        this._prevFlightPosZ = flightPosZ;
      }
    }

    const properTimeYr = Number.isFinite(Number(state?.properTimeYr)) ? Number(state.properTimeYr) : 0.0;
    let properTimeChanged = false;
    let properTimeJump = false;
    if (this._prevProperTimeYr === null) {
      this._prevProperTimeYr = properTimeYr;
    } else {
      const dtTau = Math.abs(properTimeYr - this._prevProperTimeYr);
      if (dtTau > 1e-6) {
        properTimeChanged = true;
        if (dtTau > 0.2) {
          properTimeJump = true;
        }
        this._prevProperTimeYr = properTimeYr;
      }
    }

    const paused = Boolean(state?.paused);
    if (
      paramsChanged ||
      (flightPosZChanged && (paused || (flightPosZJump && !opts?.isMotion))) ||
      (properTimeChanged && (paused || (properTimeJump && !opts?.isMotion)))
    ) {
      this.resetAccumulation(true);
    }

    return { paramsChanged, flightPosZChanged, properTimeChanged };
  }

  _writeStarflightUniforms(state, cam, simTime, jitterX, jitterY, isProgressive, precomputedTel = null) {
    const f = this._starflightF32;
    const tel = precomputedTel || computeStarflightTelemetry(state);
    const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : [0.65, 0.18];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = Number.isFinite(simTime) ? simTime : 0.0;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = isProgressive ? 1.0 : 0.0;

    f[8] = cam.right[0];
    f[9] = cam.right[1];
    f[10] = cam.right[2];
    f[11] = Number.isFinite(tel?.beta) ? tel.beta : 0.0;

    f[12] = cam.up[0];
    f[13] = cam.up[1];
    f[14] = cam.up[2];
    f[15] = Number.isFinite(tel?.gamma) ? tel.gamma : 1.0;

    f[16] = cam.forward[0];
    f[17] = cam.forward[1];
    f[18] = cam.forward[2];
    f[19] = Number.isFinite(tel?.oneMinusBeta) ? tel.oneMinusBeta : 1.0;

    f[20] = Number.isFinite(tel?.flightDir)
      ? tel.flightDir
      : ((Number(state?.flightDir) || 1) >= 0 ? 1.0 : -1.0);
    f[21] = Number.isFinite(Number(state?.flightPosZ)) ? Number(state.flightPosZ) : 0.0;
    f[22] = Number.isFinite(tel?.effectiveRapidity) ? tel.effectiveRapidity : 0.0;
    f[23] = Number.isFinite(Number(state?.dopplerStrength)) ? Number(state.dopplerStrength) : 1.0;

    f[24] = Number.isFinite(Number(state?.cmbVisibility)) ? Number(state.cmbVisibility) : 0.75;
    f[25] = Number.isFinite(Number(state?.starDensity)) ? Number(state.starDensity) : 1.25;
    f[26] = Number.isFinite(Number(state?.uvIrGain)) ? Number(state.uvIrGain) : 1.20;
    f[27] = Number.isFinite(tel?.aberrationStrength)
      ? tel.aberrationStrength
      : ((Number(state?.aberrationMode ?? 1) ? 1.0 : 0.0));

    f[28] = Number.isFinite(Number(state?.geometryVisibility)) ? Number(state.geometryVisibility) : 1.25;
    f[29] = Number.isFinite(Number(state?.dustDensity)) ? Number(state.dustDensity) : 1.15;
    f[30] = Number.isFinite(Number(state?.dustStreakScale)) ? Number(state.dustStreakScale) : 1.0;
    f[31] = Number.isFinite(Number(state?.properAccelG)) ? Number(state.properAccelG) : 1.0;

    f[32] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.95;
    f[33] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;
    f[34] = Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.65;
    f[35] = Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.18;

    f[36] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
    f[37] = Number.isFinite(tel?.properTimeYr) ? tel.properTimeYr : (Number(state?.properTimeYr) || 0.0);
    f[38] = Number.isFinite(tel?.coordTimeYr) ? tel.coordTimeYr : 0.0;
    f[39] = Number.isFinite(tel?.visualPace) ? tel.visualPace : 1.6;

    const useCatalog = this.catalogLoaded && (Number(state?.catalogMode ?? 1) | 0) !== 0;
    const distLy = Number.isFinite(tel?.distanceLy) ? tel.distanceLy : 0.0;
    const tYr = Number.isFinite(tel?.properTimeYr) ? tel.properTimeYr : 0.0;
    const shipPosPc = tYr > 0.0
      ? (distLy / 3.26156) % 600.0
      : ((Math.max(0.0, simTime) * (Number(tel?.visualPace) || 1.6) * 0.045) % 600.0);

    f[40] = Number.isFinite(Number(state?.beamingGain)) ? Number(state.beamingGain) : 1.0;
    f[41] = Number.isFinite(Number(state?.cmbTempScale)) ? Number(state.cmbTempScale) : 1.0;
    f[42] = useCatalog ? 1.0 : 0.0;
    f[43] = shipPosPc;

    this.device.queue.writeBuffer(this.starflightUniformBuf, 0, this._starflightBufData);
    return useCatalog;
  }

  _encodeStarflightAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, precomputedTel = null, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._ensureCatalogTexture(this.width, this.height);
    const useCatalog = this._writeStarflightUniforms(state, cam, simTime, jitterX, jitterY, isProgressive, precomputedTel);

    if (
      useCatalog &&
      this.catalogCullPipeline &&
      this.catalogCullBindGroup &&
      this.catalogQuadPipeline &&
      this.catalogQuadBindGroup &&
      this.catalogView
    ) {
      this.device.queue.writeBuffer(this.catalogDrawIndirectBuf, 0, this._catalogResetDrawArgs);

      const cullPass = encoder.beginComputePass({ label: 'star-catalog-cull' });
      cullPass.setPipeline(this.catalogCullPipeline);
      cullPass.setBindGroup(0, this.catalogCullBindGroup);
      cullPass.dispatchWorkgroups(Math.ceil(this.catalogStarCount / 128), 1, 1);
      cullPass.end();

      const catRenderPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: this.catalogView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          },
        ],
      });
      catRenderPass.setPipeline(this.catalogQuadPipeline);
      catRenderPass.setBindGroup(0, this.catalogQuadBindGroup);
      catRenderPass.drawIndirect(this.catalogDrawIndirectBuf, 0);
      catRenderPass.end();
    }

    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.starflightPipeline && this.starflightBindGroup && this.catalogExtraBindGroup && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.starflightPipeline);
      pass.setBindGroup(0, this.starflightBindGroup);
      pass.setBindGroup(1, this.catalogExtraBindGroup);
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
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) return false;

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
    const { flightPosZChanged, properTimeChanged } = this._syncStateChangeTracking(state, opts);

    const motionFlag = typeof opts.isMotion === 'boolean' ? opts.isMotion : false;
    const isMotion = camMoved || motionFlag || (!state?.paused && (flightPosZChanged || properTimeChanged));
    const isProgressive = Boolean(state?.paused && !camMoved && !motionFlag);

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
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, true, opts.telemetry);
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
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true, opts.telemetry);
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
    } else if (isMotion) {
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
    this._encodeStarflightAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, false, opts.telemetry);
    this.post.encodeBloomAndAnamorphic(encoder, state);
    this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
    this.profiler?.endFrame(encoder);
    this._submitFrame(encoder.finish());
    this._postDirty = false;
    return true;
  }

  async capturePNG(state, camMatrices, simTime = 0) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state?.resolutionScale ?? this.resolutionScale);
    const cam = extractCamVectors(camMatrices);
    const camMoved = this._didCameraMove(camMatrices, cam);
    this._syncStateChangeTracking(state, { isMotion: false });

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
      if (this.sampleCount === 0 || this._hardReset || camMoved) {
        this.frameIndex++;
        this.sampleCount = 1;
        this._hardReset = false;
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state?.paused), null, {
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
    this.catalogTex?.destroy();
    this.catalogStarBuf?.destroy();
    this.visibleStarBuf?.destroy();
    this.catalogDrawIndirectBuf?.destroy();
    this.starflightUniformBuf?.destroy();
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
