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

import { STARFLIGHT_WGSL } from '../shaders/starflight.wgsl.js';
import { STAR_CATALOG_WGSL } from '../shaders/star_catalog.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { computeStarflightTelemetry } from './Physics.js';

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

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.catalogLoaded = false;
    this.catalogStarCount = 0;

    this._prevCamSig = null;
    this._prevStateSig = null;
    this._prevFlightPosZ = null;
    this._prevProperTimeYr = null;

    this.starflightBindGroup = null;
    this.catalogExtraBindGroup = null;
    this.catalogCullBindGroup = null;
    this.catalogQuadBindGroup = null;
    this.catalogTex = null;
    this.catalogView = null;

    // Locked 176 bytes = 11 vec4<f32> slots for StarflightUniforms
    this._starflightBufData = new ArrayBuffer(176);
    this._starflightF32 = new Float32Array(this._starflightBufData);
    this._catalogResetDrawArgs = new Uint32Array([6, 0, 0, 0]);
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modStarflight, modCatalog] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('starflight', STARFLIGHT_WGSL, true),
      this._compileModule('starCatalog', STAR_CATALOG_WGSL, true),
    ]);

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    this._initDiagnosticsEarly();

    if (modStarflight) {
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
      this.catalogFormat = this.hdrFormat === 'rg11b10ufloat' ? 'rg11b10ufloat' : 'rgba16float';
      this.catalogQuadPipeline = device.createRenderPipeline({
        label: 'star-catalog-quad-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.catalogQuadBgl] }),
        vertex: { module: modCatalog, entryPoint: 'vs_star' },
        fragment: {
          module: modCatalog,
          entryPoint: 'fs_star',
          targets: [{
            format: this.catalogFormat,
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'starflight' });
    await this._popPipelineErrorScope();

    this.starflightUniformBuf = device.createBuffer({
      label: 'starflight-ubo',
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._initCommonLutsAndDiagnostics();

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    await this._initStarCatalog();

    await this._calibrateQueueBackpressure();

    this._rebuildStarflightBindGroup();
    this.resize(1.0);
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
      format: this.catalogFormat || 'rgba16float',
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

  _onResize(nextW, nextH) {
    this._ensureCatalogTexture(nextW, nextH);
  }

  _onSkyTextureUpdated() {
    this._rebuildStarflightBindGroup();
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
      ? (distLy / 3.26156) % 12000.0
      : ((Math.max(0.0, simTime) * (Number(tel?.visualPace) || 1.6) * 0.045) % 12000.0);

    f[40] = Number.isFinite(Number(state?.beamingGain)) ? Number(state.beamingGain) : 1.0;
    f[41] = Number.isFinite(Number(state?.cmbTempScale)) ? Number(state.cmbTempScale) : 1.0;
    f[42] = useCatalog ? 1.0 : 0.0;
    f[43] = shipPosPc;

    this.device.queue.writeBuffer(this.starflightUniformBuf, 0, this._starflightBufData);
    return useCatalog;
  }

  _encodeStarflightAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, precomputedTel = null, opts = {}) {
    if ((state?.skyMode | 0) >= 1 && !this._procSkyBaked) {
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

  render(state, camMatrices, simTime = 0, options = {}) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) return false;

    const opts = options || {};
    let cam = null;

    return this._runStandardFrame({
      state,
      simTime,
      options: opts,
      prepare: () => {
        cam = extractCamVectors(camMatrices);
        const camMoved = this._didCameraMove(camMatrices, cam);
        const { flightPosZChanged, properTimeChanged } = this._syncStateChangeTracking(state, opts);
        const motionFlag = typeof opts.isMotion === 'boolean' ? opts.isMotion : false;
        return {
          camMoved,
          isMotion: camMoved || motionFlag || (!state?.paused && (flightPosZChanged || properTimeChanged)),
          isProgressive: Boolean(state?.paused && !camMoved && !motionFlag),
        };
      },
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, jx, jy, blend, isProg, opts.telemetry),
      encodeProbeOnly: (encoder) => {
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true, opts.telemetry);
        return false;
      },
    });
  }

  async capturePNG(state, camMatrices, simTime = 0) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state?.resolutionScale ?? this.resolutionScale);
    const cam = extractCamVectors(camMatrices);
    const camMoved = this._didCameraMove(camMatrices, cam);
    this._syncStateChangeTracking(state, { isMotion: false });

    return this._captureOffscreenPNG(
      state,
      simTime,
      (encoder) =>
        this._encodeStarflightAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state?.paused), null, {
          disableProbe: true,
        }),
      { forceRender: camMoved }
    );
  }

  _disposeSimResources() {
    this.catalogTex?.destroy();
    this.catalogStarBuf?.destroy();
    this.visibleStarBuf?.destroy();
    this.catalogDrawIndirectBuf?.destroy();
    this.starflightUniformBuf?.destroy();
  }
}
