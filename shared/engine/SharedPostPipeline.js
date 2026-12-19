/**
 * SharedPostPipeline.js — Shared WebGPU rgba16float/rg11b10ufloat HDR post pipeline:
 *  - Scene HDR target + ping-pong TAA history targets
 *  - HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Troy Sobotka AgX Filmic Tone Mapping + subtle CA, vignette, film grain & sRGB composite
 */

import { createPostShadersWGSL } from '../shaders/post.wgsl.js';
import { resolvePostOpticsProfile } from '../shaders/postConfig.js';

export const BLOOM_MIP_COUNT = 6;
export const MAX_PROGRESSIVE_SAMPLES = 128;
export const MAX_FRAMES_IN_FLIGHT = 2;

export const OPTIONAL_WEBGPU_FEATURES = Object.freeze([
  'rg11b10ufloat-renderable',
  'timestamp-query',
  'shader-f16',
]);

export function supportsShaderF16(deviceOrAdapter) {
  return Boolean(deviceOrAdapter?.features?.has?.('shader-f16'));
}

export function collectOptionalDeviceFeatures(adapter, { allowShaderF16 = true } = {}) {
  const requiredFeatures = [];
  if (adapter?.features?.has?.('rg11b10ufloat-renderable')) {
    requiredFeatures.push('rg11b10ufloat-renderable');
  }
  if (adapter?.features?.has?.('timestamp-query')) {
    requiredFeatures.push('timestamp-query');
  }
  if (allowShaderF16 && supportsShaderF16(adapter)) {
    requiredFeatures.push('shader-f16');
  }
  return requiredFeatures;
}

export async function requestDeviceWithOptionalFeatures(adapter, { allowShaderF16 = true } = {}) {
  const requiredFeatures = collectOptionalDeviceFeatures(adapter, { allowShaderF16 });
  const maxStorageBuf = Number(adapter?.limits?.maxStorageBufferBindingSize);
  const requiredLimits =
    Number.isFinite(maxStorageBuf) && maxStorageBuf > 0
      ? { maxStorageBufferBindingSize: maxStorageBuf }
      : undefined;

  const makeDesc = (features, limits) => {
    const desc = {};
    if (features.length > 0) desc.requiredFeatures = features;
    if (limits) desc.requiredLimits = limits;
    return Object.keys(desc).length > 0 ? desc : undefined;
  };

  try {
    return await adapter.requestDevice(makeDesc(requiredFeatures, requiredLimits));
  } catch (err) {
    if (allowShaderF16 && requiredFeatures.includes('shader-f16')) {
      console.warn(
        '[Renderer] adapter.requestDevice with shader-f16 failed; retrying in f32 mode:',
        err
      );
      const fallbackFeatures = requiredFeatures.filter((f) => f !== 'shader-f16');
      try {
        return await adapter.requestDevice(makeDesc(fallbackFeatures, requiredLimits));
      } catch (err2) {
        if (requiredLimits) {
          console.warn('[Renderer] Retrying requestDevice with default limits:', err2);
          return await adapter.requestDevice(makeDesc(fallbackFeatures, undefined));
        }
        throw err2;
      }
    }
    if (requiredLimits) {
      console.warn('[Renderer] requestDevice with raised limits failed; retrying defaults:', err);
      return await adapter.requestDevice(makeDesc(requiredFeatures, undefined));
    }
    throw err;
  }
}

export const AUTO_EXPOSURE_CONFIG = Object.freeze({
  minLogLum: -10.0,
  maxLogLum: 8.0,
  logLumRange: 18.0,
  invLogLumRange: 1.0 / 18.0,
  lowPercentile: 0.5,
  highPercentile: 0.96,
  keyValue: 0.18,
  speedBright: 3.0,
  speedDark: 1.1,
  minExposure: 0.15,
  maxExposure: 6.0,
  evBiasMin: -3.0,
  evBiasMax: 3.0,
});

export function halton(index, base) {
  let result = 0.0;
  let f = 1.0 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

export function formatAdapterName(info) {
  if (!info) return 'WebGPU (Hardware GPU)';
  const vendor = (info.vendor || '').trim();
  const arch = (info.architecture || '').trim();
  const desc = (info.description || '').trim();
  const dev = (info.device || '').trim();
  if (info.isFallbackAdapter) {
    return `WebGPU (Software Fallback${desc ? `: ${desc}` : ''})`;
  }
  if (desc) {
    if (vendor && !desc.toLowerCase().includes(vendor.toLowerCase())) {
      return `WebGPU (${vendor.toUpperCase()} ${desc})`;
    }
    return `WebGPU (${desc})`;
  }
  const parts = [vendor ? vendor.toUpperCase() : '', arch, dev].filter(Boolean);
  if (parts.length > 0) {
    return `WebGPU (${parts.join(' · ')})`;
  }
  return 'WebGPU (Hardware GPU)';
}

export function formatWgslMessages(name, messages) {
  const errs = messages.filter((m) => m.type === 'error');
  if (errs.length === 0) return null;
  return (
    `[Renderer] ${name} WGSL compile failed:\n` +
    errs.map((m) => `  line ${m.lineNum}:${m.linePos} — ${m.message}`).join('\n')
  );
}

export function computeTaaReprojection(
  outF32,
  width,
  height,
  blendFactor,
  isProgressive,
  curCam,
  prevCam
) {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const invW = 1.0 / w;
  const invH = 1.0 / h;
  const aspect = w / h;
  const progFlag = isProgressive ? 1.0 : 0.0;

  outF32[0] = invW;
  outF32[1] = invH;
  outF32[2] = blendFactor;
  outF32[3] = progFlag;

  outF32[4] = aspect;
  outF32[5] = 1.0;
  outF32[6] = 1.0;
  outF32[7] = 0.0;

  outF32[8] = 1.0;
  outF32[9] = 0.0;
  outF32[10] = 0.0;
  outF32[11] = 0.0;

  outF32[12] = 0.0;
  outF32[13] = 1.0;
  outF32[14] = 0.0;
  outF32[15] = 0.0;

  outF32[16] = 0.0;
  outF32[17] = 0.0;
  outF32[18] = 1.0;
  outF32[19] = 0.0;

  if (isProgressive || blendFactor >= 0.999 || !curCam?.valid || !prevCam?.valid) {
    return outF32;
  }

  const curFov = Math.min(2.8, Math.max(0.1, Number(curCam.fovY) || 0.78539816));
  const prevFov = Math.min(2.8, Math.max(0.1, Number(prevCam.fovY) || 0.78539816));
  const tanCur = Math.tan(curFov * 0.5);
  const tanPrev = Math.tan(prevFov * 0.5);
  if (!(tanCur > 1e-5) || !(tanPrev > 1e-5)) {
    return outF32;
  }

  const cb = curCam.basis;
  const pb = prevCam.basis;
  const cosFwd = pb[6] * cb[6] + pb[7] * cb[7] + pb[8] * cb[8];
  if (cosFwd < 0.25) {
    return outF32;
  }

  const m00 = pb[0] * cb[0] + pb[1] * cb[1] + pb[2] * cb[2];
  const m01 = pb[3] * cb[0] + pb[4] * cb[1] + pb[5] * cb[2];
  const m02 = pb[6] * cb[0] + pb[7] * cb[1] + pb[8] * cb[2];

  const m10 = pb[0] * cb[3] + pb[1] * cb[4] + pb[2] * cb[5];
  const m11 = pb[3] * cb[3] + pb[4] * cb[4] + pb[5] * cb[5];
  const m12 = pb[6] * cb[3] + pb[7] * cb[4] + pb[8] * cb[5];

  const m20 = pb[0] * cb[6] + pb[1] * cb[7] + pb[2] * cb[8];
  const m21 = pb[3] * cb[6] + pb[4] * cb[7] + pb[5] * cb[8];
  const m22 = pb[6] * cb[6] + pb[7] * cb[7] + pb[8] * cb[8];

  let dx = 0.0;
  let dy = 0.0;
  let dz = 0.0;
  if (curCam.hasPos && prevCam.hasPos && curCam.pos && prevCam.pos) {
    const cp = curCam.pos;
    const pp = prevCam.pos;
    const focusDist = -(cp[0] * cb[6] + cp[1] * cb[7] + cp[2] * cb[8]);
    const dpx = cp[0] - pp[0];
    const dpy = cp[1] - pp[1];
    const dpz = cp[2] - pp[2];
    const dpLen = Math.hypot(dpx, dpy, dpz);
    if (focusDist > 1e-3 && dpLen > focusDist * 2.0) {
      return outF32;
    }
    if (focusDist > 1e-3 && dpLen > 1e-6) {
      const invFocus = 1.0 / focusDist;
      dx = (pb[0] * dpx + pb[1] * dpy + pb[2] * dpz) * invFocus;
      dy = (pb[3] * dpx + pb[4] * dpy + pb[5] * dpz) * invFocus;
      dz = (pb[6] * dpx + pb[7] * dpy + pb[8] * dpz) * invFocus;
    }
  }

  outF32[5] = tanCur;
  outF32[6] = 1.0 / tanPrev;
  outF32[7] = 1.0;

  outF32[8] = m00;
  outF32[9] = m01;
  outF32[10] = m02;
  outF32[11] = dx;

  outF32[12] = m10;
  outF32[13] = m11;
  outF32[14] = m12;
  outF32[15] = dy;

  outF32[16] = m20;
  outF32[17] = m21;
  outF32[18] = m22;
  outF32[19] = dz;

  return outF32;
}

export class SharedPostPipeline {
  /**
   * @param {{
   *   device: GPUDevice,
   *   context: GPUCanvasContext,
   *   canvasFormat: string,
   *   hdrFormat: string,
   *   sLinearClamp: GPUSampler,
   *   opticsProfile?: string,
   * }} opts
   */
  constructor(opts) {
    this.device = opts.device;
    this.context = opts.context;
    this.canvasFormat = opts.canvasFormat;
    this.hdrFormat = opts.hdrFormat;
    this.sceneStorage = Boolean(opts.sceneStorage);
    this.sceneFormat = this.sceneStorage ? 'rgba16float' : this.hdrFormat;
    this.taaFormat = 'rgba16float';
    this.sLinearClamp = opts.sLinearClamp;
    this.opticsProfile = opts.opticsProfile || 'default';
    this.optics = resolvePostOpticsProfile(this.opticsProfile);
    this.profiler = opts.profiler || null;
    this.shaderF16 =
      opts.shaderF16 === undefined
        ? supportsShaderF16(this.device)
        : Boolean(opts.shaderF16) && supportsShaderF16(this.device);

    this.sceneRt = null;
    this.taaRts = [null, null];
    this.bloomDownRts = [];
    this.bloomUpRts = [];
    this.anaRtA = null;
    this.anaRtB = null;
    this.taaReadIdx = 0;
    this.taaWriteIdx = 1;

    this.taaBindGroups = [null, null];
    this.bloomPreBindGroups = [null, null];
    this.bloomDownBindGroups = [];
    this.bloomUpBindGroups = [];
    this.anaBindGroup0 = null;
    this.anaBindGroup1 = null;
    this.compBindGroups = [null, null];
    this.histogramBindGroups = [null, null];
    this.exposureBindGroup = null;

    this._taaF32 = new Float32Array(20);
    this._curCam = {
      valid: false,
      basis: new Float32Array(9),
      pos: new Float32Array(3),
      hasPos: false,
      fovY: Math.PI / 4,
    };
    this._prevCam = {
      valid: false,
      basis: new Float32Array(9),
      pos: new Float32Array(3),
      hasPos: false,
      fovY: Math.PI / 4,
    };
    this._bloomPreF32 = new Float32Array(8);
    this._bloomDownF32 = Array.from({ length: BLOOM_MIP_COUNT }, () => new Float32Array(4));
    this._bloomUpF32 = Array.from({ length: BLOOM_MIP_COUNT - 1 }, () => new Float32Array(4));
    this._anaF32_0 = new Float32Array(16);
    this._anaF32_1 = new Float32Array(16);
    this._compF32 = new Float32Array(12);
    this._histF32 = new Float32Array(4);
    this._expF32 = new Float32Array(12);
    this._prevAutoExposure = false;
    this._autoExposurePrimed = false;
    this._lastAdaptTimeMs = 0;

    this.cinemaAccumBgl = null;
    this.cinemaAccumPipeline = null;
    this.cinemaAccumUboAdd = null;
    this.cinemaAccumUboReset = null;
    this.cinemaAccumBuf = null;
    this.cinemaAccumWidth = 0;
    this.cinemaAccumHeight = 0;
    this.cinemaAccumBindGroups = null;
    this.cinemaAccumSamples = 0;
    this._cinemaIdleFrames = 0;
  }

  get cinemaAccumActive() {
    return Boolean(this.cinemaAccumBuf) && this.cinemaAccumSamples > 0;
  }

  /**
   * Compiles the 6 post WGSL modules, creates render pipelines + dedicated per-pass uniform buffers.
   * @param {(name: string, code: string, recordStatus?: boolean) => Promise<GPUShaderModule|null>} compileModule
   */
  async init(compileModule) {
    const device = this.device;
    const shaders = createPostShadersWGSL(this.opticsProfile, { shaderF16: this.shaderF16 });

    const compiled = await Promise.all([
      compileModule('taa', shaders.TAA_WGSL, true),
      compileModule('bloomPrefilter', shaders.BLOOM_PREFILTER_WGSL, true),
      compileModule('bloomDownsample', shaders.BLOOM_DOWNSAMPLE_WGSL, true),
      compileModule('bloomUpsample', shaders.BLOOM_UPSAMPLE_WGSL, true),
      compileModule('anamorphic', shaders.ANAMORPHIC_WGSL, true),
      compileModule('composite', shaders.COMPOSITE_WGSL, true),
      compileModule('histogram', shaders.HISTOGRAM_WGSL, true),
      compileModule('exposure', shaders.EXPOSURE_WGSL, true),
      compileModule('cinemaAccum', shaders.CINEMA_ACCUM_WGSL, true),
    ]);
    const [modTaa, , , , , modComp, modHist, modExp, modCinema] = compiled;
    let [, modBloomPre, modBloomDown, modBloomUp, modAna] = compiled;

    if (this.shaderF16 && (!modBloomPre || !modBloomDown || !modBloomUp || !modAna)) {
      console.warn('[SharedPostPipeline] shader-f16 post module compilation failed; falling back to f32.');
      this.shaderF16 = false;
      const fallbackShaders = createPostShadersWGSL(this.opticsProfile, { shaderF16: false });
      [modBloomPre, modBloomDown, modBloomUp, modAna] = await Promise.all([
        compileModule('bloomPrefilter', fallbackShaders.BLOOM_PREFILTER_WGSL, true),
        compileModule('bloomDownsample', fallbackShaders.BLOOM_DOWNSAMPLE_WGSL, true),
        compileModule('bloomUpsample', fallbackShaders.BLOOM_UPSAMPLE_WGSL, true),
        compileModule('anamorphic', fallbackShaders.ANAMORPHIC_WGSL, true),
      ]);
    }

    if (modTaa) {
      this.taaBgl = device.createBindGroupLayout({
        label: 'taa-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.taaPipeline = device.createRenderPipeline({
        label: 'taa-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.taaBgl] }),
        vertex: { module: modTaa, entryPoint: 'vs_main' },
        fragment: {
          module: modTaa,
          entryPoint: 'fs_main',
          targets: [{ format: this.taaFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    this.bloomSampledComputeBgl = device.createBindGroupLayout({
      label: 'bloom-sampled-compute-bgl',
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

    if (modBloomPre) {
      this.bloomPrePipeline = device.createComputePipeline({
        label: 'bloom-prefilter-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bloomSampledComputeBgl] }),
        compute: { module: modBloomPre, entryPoint: 'cs_main' },
      });
    }

    if (modBloomDown) {
      this.bloomDownPipeline = device.createComputePipeline({
        label: 'bloom-downsample-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bloomSampledComputeBgl] }),
        compute: { module: modBloomDown, entryPoint: 'cs_main' },
      });
    }

    if (modBloomUp) {
      this.bloomUpComputeBgl = device.createBindGroupLayout({
        label: 'bloom-upsample-compute-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          {
            binding: 4,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
        ],
      });
      this.bloomUpPipeline = device.createComputePipeline({
        label: 'bloom-upsample-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bloomUpComputeBgl] }),
        compute: { module: modBloomUp, entryPoint: 'cs_main' },
      });
    }

    if (modAna) {
      this.anaComputeBgl = device.createBindGroupLayout({
        label: 'anamorphic-compute-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
        ],
      });
      this.anaPipeline = device.createComputePipeline({
        label: 'anamorphic-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.anaComputeBgl] }),
        compute: { module: modAna, entryPoint: 'cs_main' },
      });
    }

    if (modHist) {
      this.histogramBgl = device.createBindGroupLayout({
        label: 'histogram-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.histogramPipeline = device.createComputePipeline({
        label: 'histogram-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.histogramBgl] }),
        compute: { module: modHist, entryPoint: 'cs_main' },
      });
    }

    if (modExp) {
      this.exposureBgl = device.createBindGroupLayout({
        label: 'exposure-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.exposurePipeline = device.createComputePipeline({
        label: 'exposure-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.exposureBgl] }),
        compute: { module: modExp, entryPoint: 'cs_main' },
      });
    }

    if (modCinema) {
      this.cinemaAccumBgl = device.createBindGroupLayout({
        label: 'cinema-accum-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
        ],
      });
      this.cinemaAccumPipeline = device.createComputePipeline({
        label: 'cinema-accum-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.cinemaAccumBgl] }),
        compute: { module: modCinema, entryPoint: 'cs_main' },
      });
    }

    if (modComp) {
      this.compBgl = device.createBindGroupLayout({
        label: 'composite-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        ],
      });
      this.compPipeline = device.createRenderPipeline({
        label: 'composite-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.compBgl] }),
        vertex: { module: modComp, entryPoint: 'vs_main' },
        fragment: {
          module: modComp,
          entryPoint: 'fs_main',
          targets: [{ format: this.canvasFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    const makeUbo = (label, byteLength) =>
      device.createBuffer({
        label,
        size: byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.taaUniformBuf = makeUbo('taa-ubo', 80);
    this.bloomPreUniformBuf = makeUbo('bloom-pre-ubo', 32);
    this.bloomDownUniformBufs = Array.from({ length: BLOOM_MIP_COUNT }, (_, i) =>
      makeUbo(`bloom-down-ubo-${i}`, 16)
    );
    this.bloomUpUniformBufs = Array.from({ length: BLOOM_MIP_COUNT - 1 }, (_, i) =>
      makeUbo(`bloom-up-ubo-${i}`, 16)
    );
    this.anaUniformBuf0 = makeUbo('ana-ubo-0', 64);
    this.anaUniformBuf1 = makeUbo('ana-ubo-1', 64);
    this.compUniformBuf = makeUbo('comp-ubo', 48);
    this.histogramUniformBuf = makeUbo('histogram-ubo', 16);
    this.exposureUniformBuf = makeUbo('exposure-ubo', 48);
    this.cinemaAccumUboAdd = makeUbo('cinema-accum-ubo-add', 16);
    this.cinemaAccumUboReset = makeUbo('cinema-accum-ubo-reset', 16);
    this.histogramBuf = device.createBuffer({
      label: 'post-histogram-buf',
      size: 256 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.exposureStateBuf = device.createBuffer({
      label: 'post-exposure-state-buf',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.exposureStateBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));

    if (this.exposureBgl) {
      this.exposureBindGroup = device.createBindGroup({
        label: 'exposure-bg',
        layout: this.exposureBgl,
        entries: [
          { binding: 0, resource: { buffer: this.exposureUniformBuf } },
          { binding: 1, resource: { buffer: this.histogramBuf } },
          { binding: 2, resource: { buffer: this.exposureStateBuf } },
        ],
      });
    }
  }

  createRenderTarget(label, width, height, format = this.hdrFormat, extraUsage = 0) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    const texture = this.device.createTexture({
      label,
      size: [w, h, 1],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | extraUsage,
    });
    return { texture, view: texture.createView(), width: w, height: h };
  }

  destroyRenderTarget(rt) {
    if (rt?.texture) {
      rt.texture.destroy();
    }
  }

  releaseCinemaAccum() {
    this.cinemaAccumBuf?.destroy();
    this.cinemaAccumBuf = null;
    this.cinemaAccumWidth = 0;
    this.cinemaAccumHeight = 0;
    this.cinemaAccumBindGroups = null;
    this.cinemaAccumSamples = 0;
    this._cinemaIdleFrames = 0;
  }

  _ensureCinemaAccum(width, height) {
    if (
      !this.cinemaAccumPipeline ||
      !this.cinemaAccumBgl ||
      !this.sceneRt ||
      !this.taaRts[0] ||
      !this.taaRts[1] ||
      !this.cinemaAccumUboAdd ||
      !this.cinemaAccumUboReset
    ) {
      return false;
    }

    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (this.cinemaAccumBuf && this.cinemaAccumWidth === w && this.cinemaAccumHeight === h && this.cinemaAccumBindGroups) {
      return true;
    }

    const byteSize = w * h * 16;
    const maxBinding = this.device.limits?.maxStorageBufferBindingSize || 134217728;
    const maxBuffer = this.device.limits?.maxBufferSize || 268435456;
    const maxBytes = Math.min(maxBinding, maxBuffer);
    if (byteSize <= 0 || byteSize > maxBytes) {
      this.releaseCinemaAccum();
      return false;
    }

    this.releaseCinemaAccum();
    this.cinemaAccumBuf = this.device.createBuffer({
      label: `cinema-accum-buf-${w}x${h}`,
      size: byteSize,
      usage: GPUBufferUsage.STORAGE,
    });
    this.cinemaAccumWidth = w;
    this.cinemaAccumHeight = h;

    this.device.queue.writeBuffer(this.cinemaAccumUboAdd, 0, new Uint32Array([w, h, 0, 0]));
    this.device.queue.writeBuffer(this.cinemaAccumUboReset, 0, new Uint32Array([w, h, 1, 0]));

    const makeBg = (writeIdx, reset) =>
      this.device.createBindGroup({
        label: `cinema-accum-bg-${writeIdx}-${reset ? 'reset' : 'add'}`,
        layout: this.cinemaAccumBgl,
        entries: [
          { binding: 0, resource: { buffer: reset ? this.cinemaAccumUboReset : this.cinemaAccumUboAdd } },
          { binding: 1, resource: this.sceneRt.view },
          { binding: 2, resource: { buffer: this.cinemaAccumBuf } },
          { binding: 3, resource: this.taaRts[writeIdx].view },
        ],
      });

    this.cinemaAccumBindGroups = [
      [makeBg(0, false), makeBg(0, true)],
      [makeBg(1, false), makeBg(1, true)],
    ];
    return true;
  }

  encodeCinemaAccum(encoder, width, height, reset = false) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (!this._ensureCinemaAccum(w, h)) return false;

    const effectiveReset = Boolean(reset) || this.cinemaAccumSamples === 0;
    const bg = this.cinemaAccumBindGroups[this.taaWriteIdx][effectiveReset ? 1 : 0];
    if (!bg) return false;

    const ts = this.profiler?.timestampWritesFor('taa');
    const pass = encoder.beginComputePass({
      label: 'cinema-accum',
      ...(ts ? { timestampWrites: ts } : {}),
    });
    pass.setPipeline(this.cinemaAccumPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16), 1);
    pass.end();

    this.cinemaAccumSamples = effectiveReset ? 1 : this.cinemaAccumSamples + 1;
    this._cinemaIdleFrames = 0;

    const tmp = this.taaReadIdx;
    this.taaReadIdx = this.taaWriteIdx;
    this.taaWriteIdx = tmp;
    return true;
  }

  destroyTargets() {
    this.releaseCinemaAccum();
    this.destroyRenderTarget(this.sceneRt);
    this.destroyRenderTarget(this.taaRts[0]);
    this.destroyRenderTarget(this.taaRts[1]);
    for (const rt of this.bloomDownRts) this.destroyRenderTarget(rt);
    for (const rt of this.bloomUpRts) this.destroyRenderTarget(rt);
    this.destroyRenderTarget(this.anaRtA);
    this.destroyRenderTarget(this.anaRtB);

    this.sceneRt = null;
    this.taaRts = [null, null];
    this.bloomDownRts = [];
    this.bloomUpRts = [];
    this.anaRtA = null;
    this.anaRtB = null;

    this.taaBindGroups = [null, null];
    this.bloomPreBindGroups = [null, null];
    this.bloomDownBindGroups = [];
    this.bloomUpBindGroups = [];
    this.anaBindGroup0 = null;
    this.anaBindGroup1 = null;
    this.compBindGroups = [null, null];
    this.histogramBindGroups = [null, null];
  }

  _rebuildBindGroups(width, height) {
    const device = this.device;
    if (
      !this.sceneRt ||
      !this.taaBgl ||
      !this.bloomSampledComputeBgl ||
      !this.bloomUpComputeBgl ||
      !this.anaComputeBgl ||
      !this.compBgl
    ) {
      return;
    }

    // Clear taaRts, bloomUpRts[0], anaRtB once on resize so skipping optional passes stays clean black
    const clearEnc = device.createCommandEncoder({ label: 'clear-rts' });
    for (const rt of [this.taaRts[0], this.taaRts[1], this.bloomUpRts[0], this.anaRtB]) {
      if (!rt) continue;
      const p = clearEnc.beginRenderPass({
        colorAttachments: [
          {
            view: rt.view,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      p.end();
    }
    device.queue.submit([clearEnc.finish()]);

    for (let readIdx = 0; readIdx < 2; readIdx++) {
      this.taaBindGroups[readIdx] = device.createBindGroup({
        label: `taa-bg-${readIdx}`,
        layout: this.taaBgl,
        entries: [
          { binding: 0, resource: { buffer: this.taaUniformBuf } },
          { binding: 1, resource: this.sceneRt.view },
          { binding: 2, resource: this.taaRts[readIdx].view },
          { binding: 3, resource: this.sLinearClamp },
        ],
      });

      this.bloomPreBindGroups[readIdx] = device.createBindGroup({
        label: `bloom-pre-bg-${readIdx}`,
        layout: this.bloomSampledComputeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.bloomPreUniformBuf } },
          { binding: 1, resource: this.taaRts[readIdx].view },
          { binding: 2, resource: this.sLinearClamp },
          { binding: 3, resource: this.bloomDownRts[0].view },
        ],
      });

      this.compBindGroups[readIdx] = device.createBindGroup({
        label: `comp-bg-${readIdx}`,
        layout: this.compBgl,
        entries: [
          { binding: 0, resource: { buffer: this.compUniformBuf } },
          { binding: 1, resource: this.taaRts[readIdx].view },
          { binding: 2, resource: this.bloomUpRts[0].view },
          { binding: 3, resource: this.anaRtB.view },
          { binding: 4, resource: this.sLinearClamp },
          { binding: 5, resource: { buffer: this.exposureStateBuf } },
        ],
      });

      if (this.histogramBgl) {
        this.histogramBindGroups[readIdx] = device.createBindGroup({
          label: `histogram-bg-${readIdx}`,
          layout: this.histogramBgl,
          entries: [
            { binding: 0, resource: { buffer: this.histogramUniformBuf } },
            { binding: 1, resource: this.taaRts[readIdx].view },
            { binding: 2, resource: { buffer: this.histogramBuf } },
          ],
        });
      }
    }

    this.bloomDownBindGroups = new Array(BLOOM_MIP_COUNT).fill(null);
    for (let i = 1; i < BLOOM_MIP_COUNT; i++) {
      this.bloomDownBindGroups[i] = device.createBindGroup({
        label: `bloom-down-bg-${i}`,
        layout: this.bloomSampledComputeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.bloomDownUniformBufs[i] } },
          { binding: 1, resource: this.bloomDownRts[i - 1].view },
          { binding: 2, resource: this.sLinearClamp },
          { binding: 3, resource: this.bloomDownRts[i].view },
        ],
      });
    }

    this.bloomUpBindGroups = new Array(BLOOM_MIP_COUNT - 1).fill(null);
    for (let i = BLOOM_MIP_COUNT - 2; i >= 0; i--) {
      const lowSrc = i === BLOOM_MIP_COUNT - 2 ? this.bloomDownRts[i + 1] : this.bloomUpRts[i + 1];
      const highSrc = this.bloomDownRts[i];
      this.bloomUpBindGroups[i] = device.createBindGroup({
        label: `bloom-up-bg-${i}`,
        layout: this.bloomUpComputeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.bloomUpUniformBufs[i] } },
          { binding: 1, resource: lowSrc.view },
          { binding: 2, resource: highSrc.view },
          { binding: 3, resource: this.sLinearClamp },
          { binding: 4, resource: this.bloomUpRts[i].view },
        ],
      });
    }

    this.anaBindGroup0 = device.createBindGroup({
      label: 'ana-bg-0',
      layout: this.anaComputeBgl,
      entries: [
        { binding: 0, resource: { buffer: this.anaUniformBuf0 } },
        { binding: 1, resource: this.bloomDownRts[1].view },
        { binding: 2, resource: this.anaRtA.view },
      ],
    });
    this.anaBindGroup1 = device.createBindGroup({
      label: 'ana-bg-1',
      layout: this.anaComputeBgl,
      entries: [
        { binding: 0, resource: { buffer: this.anaUniformBuf1 } },
        { binding: 1, resource: this.anaRtA.view },
        { binding: 2, resource: this.anaRtB.view },
      ],
    });

    // Write resolution-dependent static post uniforms once per resize across isolated pass UBOs
    const pre = this._bloomPreF32;
    pre[0] = 1.0 / width;
    pre[1] = 1.0 / height;
    pre[2] = this.optics.prefilterThreshold;
    pre[3] = this.optics.prefilterKnee;
    pre[4] = this.optics.prefilterClampMax;
    pre[5] = 0.0;
    pre[6] = 0.0;
    pre[7] = 0.0;
    device.queue.writeBuffer(this.bloomPreUniformBuf, 0, pre);

    for (let i = 1; i < BLOOM_MIP_COUNT; i++) {
      const src = this.bloomDownRts[i - 1];
      const f = this._bloomDownF32[i];
      f[0] = 1.0 / src.width;
      f[1] = 1.0 / src.height;
      f[2] = i === 1 ? 1.0 : 0.0;
      f[3] = 0.0;
      device.queue.writeBuffer(this.bloomDownUniformBufs[i], 0, f);
    }

    for (let i = BLOOM_MIP_COUNT - 2; i >= 0; i--) {
      const lowSrc = i === BLOOM_MIP_COUNT - 2 ? this.bloomDownRts[i + 1] : this.bloomUpRts[i + 1];
      const f = this._bloomUpF32[i];
      f[0] = 1.0 / lowSrc.width;
      f[1] = 1.0 / lowSrc.height;
      f[2] = this.optics.upsampleRadius;
      f[3] = this.optics.upsampleWeight;
      device.queue.writeBuffer(this.bloomUpUniformBufs[i], 0, f);
    }

    const src0 = this.bloomDownRts[1];
    const f0 = this._anaF32_0;
    f0[0] = 1.0 / src0.width;
    f0[1] = 1.0 / src0.height;
    f0[2] = this.optics.anaThreshold;
    f0[3] = this.optics.anaSpread0;
    f0[4] = 0.0;
    f0[5] = 0.0;
    f0[6] = 0.0;
    f0[7] = 0.0;
    f0[8] = this.optics.coreTint[0];
    f0[9] = this.optics.coreTint[1];
    f0[10] = this.optics.coreTint[2];
    f0[11] = this.optics.fringeStart;
    f0[12] = this.optics.outerTint[0];
    f0[13] = this.optics.outerTint[1];
    f0[14] = this.optics.outerTint[2];
    f0[15] = this.optics.fringeMix;
    device.queue.writeBuffer(this.anaUniformBuf0, 0, f0);

    const f1 = this._anaF32_1;
    f1[0] = 1.0 / this.anaRtA.width;
    f1[1] = 1.0 / this.anaRtA.height;
    f1[2] = 0.0;
    f1[3] = this.optics.anaSpread1;
    f1[4] = 1.0;
    f1[5] = 0.0;
    f1[6] = 0.0;
    f1[7] = 0.0;
    f1[8] = this.optics.coreTint[0];
    f1[9] = this.optics.coreTint[1];
    f1[10] = this.optics.coreTint[2];
    f1[11] = this.optics.fringeStart;
    f1[12] = this.optics.outerTint[0];
    f1[13] = this.optics.outerTint[1];
    f1[14] = this.optics.outerTint[2];
    f1[15] = this.optics.fringeMix;
    device.queue.writeBuffer(this.anaUniformBuf1, 0, f1);
  }

  setCameraFrame(camData) {
    const cur = this._curCam;
    if (!camData) {
      cur.valid = false;
      return;
    }

    const dstB = cur.basis;
    if (camData.basis && camData.basis.length >= 9) {
      for (let i = 0; i < 9; i++) {
        const v = Number(camData.basis[i]);
        if (!Number.isFinite(v)) {
          cur.valid = false;
          return;
        }
        dstB[i] = v;
      }
    } else if (
      camData.right?.length >= 3 &&
      camData.up?.length >= 3 &&
      camData.forward?.length >= 3
    ) {
      const axes = [camData.right, camData.up, camData.forward];
      for (let a = 0; a < 3; a++) {
        for (let c = 0; c < 3; c++) {
          const v = Number(axes[a][c]);
          if (!Number.isFinite(v)) {
            cur.valid = false;
            return;
          }
          dstB[a * 3 + c] = v;
        }
      }
    } else {
      cur.valid = false;
      return;
    }

    const fov = Number(camData.fovY);
    if (!Number.isFinite(fov)) {
      cur.valid = false;
      return;
    }
    cur.fovY = Math.min(2.8, Math.max(0.1, fov));

    cur.hasPos = false;
    if (camData.pos && camData.pos.length >= 3) {
      const px = Number(camData.pos[0]);
      const py = Number(camData.pos[1]);
      const pz = Number(camData.pos[2]);
      if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz)) {
        const len = Math.hypot(px, py, pz);
        if (len > 1e-4) {
          cur.pos[0] = px;
          cur.pos[1] = py;
          cur.pos[2] = pz;
          cur.hasPos = true;
        }
      }
    } else if (camData.n0 && camData.n0.length >= 3 && Number.isFinite(Number(camData.l))) {
      const l = Number(camData.l);
      const nx = Number(camData.n0[0]);
      const ny = Number(camData.n0[1]);
      const nz = Number(camData.n0[2]);
      if (
        Number.isFinite(nx) &&
        Number.isFinite(ny) &&
        Number.isFinite(nz) &&
        Math.abs(l) > 0.5
      ) {
        cur.pos[0] = nx * l;
        cur.pos[1] = ny * l;
        cur.pos[2] = nz * l;
        cur.hasPos = true;
      }
    }

    cur.valid = true;
  }

  resetReprojection() {
    this._prevCam.valid = false;
  }

  _commitCameraFrame() {
    const cur = this._curCam;
    if (!cur.valid) {
      this._prevCam.valid = false;
      return;
    }
    const prev = this._prevCam;
    prev.basis.set(cur.basis);
    prev.pos.set(cur.pos);
    prev.hasPos = cur.hasPos;
    prev.fovY = cur.fovY;
    prev.valid = true;
  }

  resize(nextW, nextH) {
    this.destroyTargets();
    this.resetReprojection();

    const sceneExtraUsage = this.sceneStorage ? GPUTextureUsage.STORAGE_BINDING : 0;
    this.sceneRt = this.createRenderTarget('scene-rt', nextW, nextH, this.sceneFormat, sceneExtraUsage);
    this.taaRts = [
      this.createRenderTarget('taa-rt-0', nextW, nextH, this.taaFormat, GPUTextureUsage.STORAGE_BINDING),
      this.createRenderTarget('taa-rt-1', nextW, nextH, this.taaFormat, GPUTextureUsage.STORAGE_BINDING),
    ];

    let mipW = Math.max(1, nextW >> 1);
    let mipH = Math.max(1, nextH >> 1);
    for (let i = 0; i < BLOOM_MIP_COUNT; i++) {
      this.bloomDownRts.push(
        this.createRenderTarget(
          `bloom-down-${i}`,
          mipW,
          mipH,
          this.taaFormat,
          GPUTextureUsage.STORAGE_BINDING
        )
      );
      if (i < BLOOM_MIP_COUNT - 1) {
        this.bloomUpRts.push(
          this.createRenderTarget(
            `bloom-up-${i}`,
            mipW,
            mipH,
            this.taaFormat,
            GPUTextureUsage.STORAGE_BINDING
          )
        );
      }
      mipW = Math.max(1, mipW >> 1);
      mipH = Math.max(1, mipH >> 1);
    }

    const anaW = Math.max(1, nextW >> 2);
    const anaH = Math.max(1, nextH >> 2);
    this.anaRtA = this.createRenderTarget(
      'ana-rt-a',
      anaW,
      anaH,
      this.taaFormat,
      GPUTextureUsage.STORAGE_BINDING
    );
    this.anaRtB = this.createRenderTarget(
      'ana-rt-b',
      anaW,
      anaH,
      this.taaFormat,
      GPUTextureUsage.STORAGE_BINDING
    );

    this._rebuildBindGroups(nextW, nextH);
  }

  getSceneView() {
    return this.sceneRt?.view || null;
  }

  encodeTaa(encoder, width, height, blendFactor, isProgressive) {
    if (!this.sceneRt) return;
    if (isProgressive) {
      if (this.encodeCinemaAccum(encoder, width, height, blendFactor >= 0.999)) {
        this._commitCameraFrame();
        return;
      }
    } else {
      this.cinemaAccumSamples = 0;
      if (this.cinemaAccumBuf) {
        this._cinemaIdleFrames++;
        if (this._cinemaIdleFrames >= 120) {
          this.releaseCinemaAccum();
        }
      }
    }

    computeTaaReprojection(
      this._taaF32,
      width,
      height,
      blendFactor,
      isProgressive,
      this._curCam,
      this._prevCam
    );
    this.device.queue.writeBuffer(this.taaUniformBuf, 0, this._taaF32);

    const outputRt = this.taaRts[this.taaWriteIdx];
    const taaBg = this.taaBindGroups[this.taaReadIdx];
    if (this.taaPipeline && taaBg && outputRt) {
      const ts = this.profiler?.timestampWritesFor('taa');
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: outputRt.view,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
        ...(ts ? { timestampWrites: ts } : {}),
      });
      pass.setPipeline(this.taaPipeline);
      pass.setBindGroup(0, taaBg);
      pass.draw(3);
      pass.end();

      const tmp = this.taaReadIdx;
      this.taaReadIdx = this.taaWriteIdx;
      this.taaWriteIdx = tmp;
    }

    this._commitCameraFrame();
  }

  setProfiler(profiler) {
    this.profiler = profiler || null;
  }

  encodeBloomAndAnamorphic(encoder, state) {
    const bloomIntensity = Number.isFinite(Number(state?.bloomIntensity))
      ? Number(state.bloomIntensity)
      : this.optics.defaultBloomIntensity;
    const anamorphicIntensity = Number.isFinite(Number(state?.anamorphicIntensity))
      ? Number(state.anamorphicIntensity)
      : this.optics.defaultAnamorphicIntensity;
    const needBloom = bloomIntensity > 0.001;
    const needAnamorphic = anamorphicIntensity > 0.001;
    if (!needBloom && !needAnamorphic) return;

    const ts = this.profiler?.timestampWritesFor('bloom');
    const pass = encoder.beginComputePass({
      label: 'bloom-and-anamorphic',
      ...(ts ? { timestampWrites: ts } : {}),
    });

    // 1. Bloom prefilter
    const preBg = this.bloomPreBindGroups[this.taaReadIdx];
    if (this.bloomPrePipeline && preBg && this.bloomDownRts[0]) {
      const dst = this.bloomDownRts[0];
      pass.setPipeline(this.bloomPrePipeline);
      pass.setBindGroup(0, preBg);
      pass.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
    }

    // 2. 6-Level Jimenez 13-tap Downsample Chain
    if (this.bloomDownPipeline) {
      const maxDownLevel = needBloom ? BLOOM_MIP_COUNT - 1 : 1;
      for (let i = 1; i <= maxDownLevel; i++) {
        const dst = this.bloomDownRts[i];
        const bg = this.bloomDownBindGroups[i];
        if (!bg || !dst) continue;

        pass.setPipeline(this.bloomDownPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
      }
    }

    // 3. 9-Tap Tent Filter Upsample Chain
    if (needBloom && this.bloomUpPipeline) {
      for (let i = BLOOM_MIP_COUNT - 2; i >= 0; i--) {
        const dst = this.bloomUpRts[i];
        const bg = this.bloomUpBindGroups[i];
        if (!bg || !dst) continue;

        pass.setPipeline(this.bloomUpPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
      }
    }

    // 4. 2-Pass Separable Horizontal Anamorphic Optical Streak
    if (
      needAnamorphic &&
      this.anaPipeline &&
      this.anaBindGroup0 &&
      this.anaBindGroup1 &&
      this.anaRtA &&
      this.anaRtB
    ) {
      pass.setPipeline(this.anaPipeline);
      pass.setBindGroup(0, this.anaBindGroup0);
      pass.dispatchWorkgroups(Math.ceil(this.anaRtA.width / 256), this.anaRtA.height, 1);

      pass.setBindGroup(0, this.anaBindGroup1);
      pass.dispatchWorkgroups(Math.ceil(this.anaRtB.width / 256), this.anaRtB.height, 1);
    }

    pass.end();
  }

  _encodeAutoExposure(encoder, width, height, dt, snap) {
    const histBg = this.histogramBindGroups[this.taaReadIdx];
    if (
      !this.histogramPipeline ||
      !this.exposurePipeline ||
      !histBg ||
      !this.exposureBindGroup ||
      !this.histogramBuf
    ) {
      return;
    }

    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);

    const hf = this._histF32;
    hf[0] = w;
    hf[1] = h;
    hf[2] = AUTO_EXPOSURE_CONFIG.minLogLum;
    hf[3] = AUTO_EXPOSURE_CONFIG.invLogLumRange;
    this.device.queue.writeBuffer(this.histogramUniformBuf, 0, hf);

    const ef = this._expF32;
    ef[0] = AUTO_EXPOSURE_CONFIG.minLogLum;
    ef[1] = AUTO_EXPOSURE_CONFIG.logLumRange;
    ef[2] = AUTO_EXPOSURE_CONFIG.lowPercentile;
    ef[3] = AUTO_EXPOSURE_CONFIG.highPercentile;
    ef[4] = AUTO_EXPOSURE_CONFIG.keyValue;
    ef[5] = dt;
    ef[6] = AUTO_EXPOSURE_CONFIG.speedBright;
    ef[7] = AUTO_EXPOSURE_CONFIG.speedDark;
    ef[8] = AUTO_EXPOSURE_CONFIG.minExposure;
    ef[9] = AUTO_EXPOSURE_CONFIG.maxExposure;
    ef[10] = snap ? 1.0 : 0.0;
    ef[11] = 0.0;
    this.device.queue.writeBuffer(this.exposureUniformBuf, 0, ef);

    // Note: histogramBuf is zero-initialized by WebGPU on creation and cleared by
    // post_exposure.wgsl (histogram[idx] = 0u) at the end of every adaptation step.
    const tsHist = this.profiler?.timestampWritesFor('composite');
    const histPass = encoder.beginComputePass({
      label: 'auto-exposure-histogram',
      ...(tsHist ? { timestampWrites: tsHist } : {}),
    });
    histPass.setPipeline(this.histogramPipeline);
    histPass.setBindGroup(0, histBg);
    histPass.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16), 1);
    histPass.end();

    const tsExp = this.profiler?.timestampWritesFor('composite');
    const expPass = encoder.beginComputePass({
      label: 'auto-exposure-adapt',
      ...(tsExp ? { timestampWrites: tsExp } : {}),
    });
    expPass.setPipeline(this.exposurePipeline);
    expPass.setBindGroup(0, this.exposureBindGroup);
    expPass.dispatchWorkgroups(1, 1, 1);
    expPass.end();
  }

  encodeComposite(encoder, state, width, height, simTime, frameIndex, targetView = null) {
    const compBg = this.compBindGroups[this.taaReadIdx];
    if (!this.compPipeline || !compBg) return;

    const exposure = Number.isFinite(Number(state?.exposure)) ? Number(state.exposure) : 1.05;
    const bloomIntensity = Number.isFinite(Number(state?.bloomIntensity))
      ? Number(state.bloomIntensity)
      : this.optics.defaultBloomIntensity;
    const anamorphicIntensity = Number.isFinite(Number(state?.anamorphicIntensity))
      ? Number(state.anamorphicIntensity)
      : this.optics.defaultAnamorphicIntensity;
    const autoExposure = Boolean(state?.autoExposure);
    const rawEvBias = Number(state?.exposureEvBias);
    const evBias = Number.isFinite(rawEvBias)
      ? Math.min(AUTO_EXPOSURE_CONFIG.evBiasMax, Math.max(AUTO_EXPOSURE_CONFIG.evBiasMin, rawEvBias))
      : 0.0;

    if (autoExposure) {
      const justEnabled = !this._prevAutoExposure;
      const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let dt = 1.0 / 60.0;
      if (this._lastAdaptTimeMs > 0 && nowMs >= this._lastAdaptTimeMs) {
        dt = Math.min(0.1, Math.max(0.0, (nowMs - this._lastAdaptTimeMs) * 0.001));
      }
      const taaRt = this.taaRts[this.taaReadIdx];
      const histW = taaRt?.width || width;
      const histH = taaRt?.height || height;
      if (targetView === null) {
        this._lastAdaptTimeMs = nowMs;
        this._encodeAutoExposure(encoder, histW, histH, dt, justEnabled || !this._autoExposurePrimed);
        this._autoExposurePrimed = true;
      } else if (!this._autoExposurePrimed) {
        this._encodeAutoExposure(encoder, histW, histH, 0.0, true);
        this._autoExposurePrimed = true;
      }
    } else {
      this._lastAdaptTimeMs = 0;
    }
    this._prevAutoExposure = autoExposure;

    const f = this._compF32;
    f[0] = width;
    f[1] = height;
    f[2] = exposure;
    f[3] = bloomIntensity;
    f[4] = anamorphicIntensity;
    f[5] = Number.isFinite(simTime) ? simTime : 0.0;
    f[6] = frameIndex & 255;
    f[7] = 0.0;
    f[8] = this.optics.bloomGain;
    f[9] = this.optics.anamorphicGain;
    f[10] = autoExposure ? 1.0 : 0.0;
    f[11] = autoExposure ? Math.pow(2.0, evBias) : 1.0;
    this.device.queue.writeBuffer(this.compUniformBuf, 0, f);

    const view = targetView || this.context.getCurrentTexture().createView();
    const ts = this.profiler?.timestampWritesFor('composite');
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
      ...(ts ? { timestampWrites: ts } : {}),
    });
    pass.setPipeline(this.compPipeline);
    pass.setBindGroup(0, compBg);
    pass.draw(3);
    pass.end();
  }

  dispose() {
    this.destroyTargets();
    this.taaUniformBuf?.destroy();
    this.bloomPreUniformBuf?.destroy();
    for (const b of this.bloomDownUniformBufs || []) b.destroy();
    for (const b of this.bloomUpUniformBufs || []) b.destroy();
    this.anaUniformBuf0?.destroy();
    this.anaUniformBuf1?.destroy();
    this.compUniformBuf?.destroy();
    this.histogramUniformBuf?.destroy();
    this.exposureUniformBuf?.destroy();
    this.cinemaAccumUboAdd?.destroy();
    this.cinemaAccumUboReset?.destroy();
    this.histogramBuf?.destroy();
    this.exposureStateBuf?.destroy();
  }
}
