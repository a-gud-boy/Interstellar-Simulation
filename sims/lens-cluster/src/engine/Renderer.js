/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Gravitational Lensing Observatory (sims/lens-cluster/):
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Analytical gravitational lensing + 3D cluster galaxies + ICM (LENS_CLUSTER_WGSL)
 *  - Pass 2..5: SharedPostPipeline (TAA 128x, Bloom, Anamorphic, AgX)
 */

import { LENS_CLUSTER_WGSL } from '../shaders/lens-cluster.wgsl.js';
import { LENS_FIELD_BAKE_WGSL } from '../shaders/lens_field_bake.wgsl.js';
import {
  LENS_CONSTANTS,
  packSubhalosBuffer,
  packSourceGalaxiesBuffer,
} from './Physics.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';

const FIELD_GRID_SIZE = LENS_CONSTANTS.FIELD_GRID_SIZE || 512;
const DEG2RAD = Math.PI / 180;
const STATE_SIG_LEN = 21;
const CAM_BAKE_MOTION_TOL = 0.012;
const CAM_BAKE_SETTLE_TOL = 1e-4;

function computeLensPlaneBasis(ro) {
  const rx = ro[0], ry = ro[1], rz = ro[2];
  const rLen = Math.max(Math.hypot(rx, ry, rz), 1e-4);
  const fx = rx / rLen, fy = ry / rLen, fz = rz / rLen;
  const rawLen = Math.hypot(fz, 0, -fx);
  const cRight = rawLen > 1e-4 ? [fz / rawLen, 0, -fx / rawLen] : [1, 0, 0];
  const cUp = [
    fy * cRight[2] - fz * cRight[1],
    fz * cRight[0] - fx * cRight[2],
    fx * cRight[1] - fy * cRight[0],
  ];
  return { cRight, cUp };
}

function computeCustomClumpsSig(clumps) {
  if (!Array.isArray(clumps) || clumps.length === 0) return 0.0;
  let acc = clumps.length * 131.0;
  const n = Math.min(clumps.length, LENS_CONSTANTS.MAX_CUSTOM_CLUMPS);
  for (let i = 0; i < n; i++) {
    const c = clumps[i];
    acc += (i + 1) * (
      (Number(c?.x) || 0) * 17.3 +
      (Number(c?.y) || 0) * 31.7 +
      (Number(c?.z) || 0) * 41.9 +
      (Number(c?.bFrac) || 0.28) * 53.1 +
      (Number(c?.coreFrac) || 0.10) * 67.3 +
      (Number(c?.ellip) || 0.14) * 79.7 +
      (Number(c?.angleRad) || 0) * 97.1 +
      (Number(c?.tempK) || 4400) * 0.0137
    );
  }
  return acc;
}

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, 16.5];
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
  const fovY = Number.isFinite(camMatrices?.fovY) ? camMatrices.fovY : (42 * Math.PI) / 180;
  return { pos, right, up, forward, fovY };
}

function fillPhysicsStateSignature(state, out, clumpSig) {
  const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : null;
  out[0] = Number.isFinite(Number(state?.lensModel)) ? (Number(state.lensModel) | 0) : 2;
  out[1] = Number.isFinite(Number(state?.einsteinRadius)) ? Number(state.einsteinRadius) : 2.85;
  out[2] = Number.isFinite(Number(state?.ellipticity)) ? Number(state.ellipticity) : 0.28;
  out[3] = Number.isFinite(Number(state?.extShear)) ? Number(state.extShear) : 0.06;
  out[4] = Number.isFinite(Number(state?.lensAngleDeg)) ? Number(state.lensAngleDeg) : -22.0;
  out[5] = Number.isFinite(Number(state?.shearAngleDeg)) ? Number(state.shearAngleDeg) : 34.0;
  out[6] = Number.isFinite(Number(state?.subhaloStrength)) ? Number(state.subhaloStrength) : 1.15;
  out[7] = Number.isFinite(Number(state?.sourceScale)) ? Number(state.sourceScale) : 0.68;
  out[8] = Number.isFinite(Number(state?.quasarCore)) ? Number(state.quasarCore) : 0.48;
  out[9] = Number(state?.showCaustics) ? 1 : 0;
  out[10] = Number(state?.showFermat) ? 1 : 0;
  out[11] = Number.isFinite(Number(state?.extraFieldGalaxies)) ? Number(state.extraFieldGalaxies) : 1.0;
  out[12] = Number.isFinite(Number(state?.clusterLight)) ? Number(state.clusterLight) : 1.25;
  out[13] = Number.isFinite(Number(state?.icmGlow)) ? Number(state.icmGlow) : 1.10;
  out[14] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.72;
  out[15] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;
  out[16] = skyRot && Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.48;
  out[17] = skyRot && Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.22;
  out[18] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
  out[19] = Number.isFinite(Number(state?.subhaloCount)) ? (Number(state.subhaloCount) | 0) : 64;
  out[20] = clumpSig;
}

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.lensFieldBaked = false;
    this.lensFieldBakeCount = 0;

    this._prevCamSig = null;
    this._prevStateSig = null;
    this._prevSourceX = null;
    this._prevSourceY = null;

    this.lensBindGroup = null;
    this.lensExtraBindGroup = null;

    // Locked 176 bytes = 11 vec4<f32> slots for LensClusterUniforms
    this._lensBufData = new ArrayBuffer(176);
    this._lensF32 = new Float32Array(this._lensBufData);

    // 80 bytes (5 vec4<f32>) for LensBakeUniforms + 32 bytes (2 vec4<f32>) for LensFieldMeta
    this._bakeBufData = new ArrayBuffer(80);
    this._bakeF32 = new Float32Array(this._bakeBufData);
    this._metaBufData = new ArrayBuffer(32);
    this._metaF32 = new Float32Array(this._metaBufData);

    this._subhaloF32 = new Float32Array(
      (LENS_CONSTANTS.MAX_CUSTOM_CLUMPS + LENS_CONSTANTS.MAX_SUBHALOS) * 8
    );
    this._sourceCatalog = packSourceGalaxiesBuffer();
    this._sourceGalaxyCount = 24;
    this._prevFieldBakeSig = null;
    this._prevSubhaloUploadCount = -1;
    this._prevSubhaloUploadClumpSig = NaN;
    this._causticsBaked = false;
    this._frameClumpSig = 0.0;
    this._lastCamMoved = false;
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modLens, modLensBake] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('lensCluster', LENS_CLUSTER_WGSL, true),
      this._compileModule('lensFieldBake', LENS_FIELD_BAKE_WGSL, true),
    ]);

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    this._initDiagnosticsEarly();

    if (modLensBake) {
      this.bakeFieldBgl = device.createBindGroupLayout({
        label: 'lens-bake-field-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba32float', viewDimension: '2d' },
          },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba32float', viewDimension: '2d' },
          },
        ],
      });
      this.bakeFieldPipeline = device.createComputePipeline({
        label: 'lens-bake-field-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.bakeFieldBgl] }),
        compute: { module: modLensBake, entryPoint: 'cs_bake_field' },
      });

      this.splatCausticsBgl = device.createBindGroupLayout({
        label: 'lens-splat-caustics-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.splatCausticsPipeline = device.createComputePipeline({
        label: 'lens-splat-caustics-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.splatCausticsBgl] }),
        compute: { module: modLensBake, entryPoint: 'cs_splat_caustics' },
      });

      this.resolveCausticsBgl = device.createBindGroupLayout({
        label: 'lens-resolve-caustics-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          {
            binding: 7,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
        ],
      });
      this.resolveCausticsPipeline = device.createComputePipeline({
        label: 'lens-resolve-caustics-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.resolveCausticsBgl] }),
        compute: { module: modLensBake, entryPoint: 'cs_resolve_caustics' },
      });
    }

    this.lensExtraBgl = device.createBindGroupLayout({
      label: 'lens-cluster-extra-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    if (modLens) {
      this.lensBgl = device.createBindGroupLayout({
        label: 'lens-cluster-bgl',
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
      this.lensPipeline = device.createRenderPipeline({
        label: 'lens-cluster-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.lensBgl, this.lensExtraBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modLens, entryPoint: 'vs_main' },
        fragment: {
          module: modLens,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'lensCluster' });
    await this._popPipelineErrorScope();

    this.lensUniformBuf = device.createBuffer({
      label: 'lens-cluster-ubo',
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.lensBakeUniformBuf = device.createBuffer({
      label: 'lens-bake-ubo',
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.lensFieldMetaBuf = device.createBuffer({
      label: 'lens-field-meta-ubo',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.subhaloStorageBuf = device.createBuffer({
      label: 'lens-subhalos-storage',
      size: this._subhaloF32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.sourceGalaxyStorageBuf = device.createBuffer({
      label: 'lens-source-galaxies-storage',
      size: this._sourceCatalog.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.sourceGalaxyStorageBuf, 0, this._sourceCatalog);

    this.causticAccumBuf = device.createBuffer({
      label: 'lens-caustic-accum',
      size: FIELD_GRID_SIZE * FIELD_GRID_SIZE * 2 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.fieldMapTex = device.createTexture({
      label: 'lens-field-map',
      size: [FIELD_GRID_SIZE, FIELD_GRID_SIZE, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.fieldMapView = this.fieldMapTex.createView();

    this.auxMapTex = device.createTexture({
      label: 'lens-aux-map',
      size: [FIELD_GRID_SIZE, FIELD_GRID_SIZE, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.auxMapView = this.auxMapTex.createView();

    this.causticMapTex = device.createTexture({
      label: 'lens-caustic-map',
      size: [FIELD_GRID_SIZE, FIELD_GRID_SIZE, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.causticMapView = this.causticMapTex.createView();

    if (this.bakeFieldBgl) {
      this.bakeFieldBg = device.createBindGroup({
        label: 'lens-bake-field-bg',
        layout: this.bakeFieldBgl,
        entries: [
          { binding: 0, resource: { buffer: this.lensBakeUniformBuf } },
          { binding: 1, resource: { buffer: this.subhaloStorageBuf } },
          { binding: 2, resource: this.fieldMapView },
          { binding: 3, resource: this.auxMapView },
        ],
      });
    }
    if (this.splatCausticsBgl) {
      this.splatCausticsBg = device.createBindGroup({
        label: 'lens-splat-caustics-bg',
        layout: this.splatCausticsBgl,
        entries: [
          { binding: 0, resource: { buffer: this.lensBakeUniformBuf } },
          { binding: 4, resource: this.fieldMapView },
          { binding: 5, resource: this.auxMapView },
          { binding: 6, resource: { buffer: this.causticAccumBuf } },
        ],
      });
    }
    if (this.resolveCausticsBgl) {
      this.resolveCausticsBg = device.createBindGroup({
        label: 'lens-resolve-caustics-bg',
        layout: this.resolveCausticsBgl,
        entries: [
          { binding: 0, resource: { buffer: this.lensBakeUniformBuf } },
          { binding: 6, resource: { buffer: this.causticAccumBuf } },
          { binding: 7, resource: this.causticMapView },
        ],
      });
    }
    if (this.lensExtraBgl) {
      this.lensExtraBindGroup = device.createBindGroup({
        label: 'lens-cluster-extra-bg',
        layout: this.lensExtraBgl,
        entries: [
          { binding: 0, resource: { buffer: this.lensFieldMetaBuf } },
          { binding: 1, resource: this.fieldMapView },
          { binding: 2, resource: this.auxMapView },
          { binding: 3, resource: this.causticMapView },
          { binding: 4, resource: { buffer: this.subhaloStorageBuf } },
          { binding: 5, resource: { buffer: this.sourceGalaxyStorageBuf } },
        ],
      });
    }

    this._initCommonLutsAndDiagnostics();

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    await this._calibrateQueueBackpressure();

    this._rebuildLensBindGroup();
    {
      const initEnc = device.createCommandEncoder({ label: 'init-lens-field-bake' });
      this._ensureLensFieldBaked(initEnc, {
        lensModel: 2,
        einsteinRadius: 2.55,
        ellipticity: 0.28,
        extShear: 0.06,
        lensAngleDeg: -22.0,
        shearAngleDeg: 34.0,
        subhaloStrength: 1.15,
        subhaloCount: 64,
        customClumps: [],
      }, { pos: [0, 0, 20.5] });
      device.queue.submit([initEnc.finish()]);
    }
    this.resize(1.0);
  }

  _rebuildLensBindGroup() {
    if (!this.lensBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.lensBindGroup = this.device.createBindGroup({
      label: 'lens-cluster-bg',
      layout: this.lensBgl,
      entries: [
        { binding: 0, resource: { buffer: this.lensUniformBuf } },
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

  _onSkyTextureUpdated() {
    this._rebuildLensBindGroup();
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
      lensFieldBaked: this.lensFieldBaked,
      lensFieldBakeCount: this.lensFieldBakeCount,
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
      scratch = new Float64Array(STATE_SIG_LEN);
      this._stateSigScratch = scratch;
    }
    const clumpSig = computeCustomClumpsSig(state?.customClumps);
    this._frameClumpSig = clumpSig;
    fillPhysicsStateSignature(state, scratch, clumpSig);
    let prev = this._prevStateSig;
    let paramsChanged = false;
    if (!prev) {
      prev = new Float64Array(STATE_SIG_LEN);
      prev.set(scratch);
      this._prevStateSig = prev;
    } else {
      for (let i = 0; i < STATE_SIG_LEN; i++) {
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

    const sx = Number.isFinite(Number(state?.sourceX)) ? Number(state.sourceX) : 0.46;
    const sy = Number.isFinite(Number(state?.sourceY)) ? Number(state.sourceY) : -0.30;
    let sourceChanged = false;
    let sourceJump = false;
    if (this._prevSourceX === null || this._prevSourceY === null) {
      this._prevSourceX = sx;
      this._prevSourceY = sy;
    } else {
      const dist = Math.hypot(sx - this._prevSourceX, sy - this._prevSourceY);
      if (dist > 1e-6) {
        sourceChanged = true;
        if (dist > 0.08) {
          sourceJump = true;
        }
        this._prevSourceX = sx;
        this._prevSourceY = sy;
      }
    }

    const paused = Boolean(state?.paused);
    if (paramsChanged || (sourceChanged && (paused || (sourceJump && !opts?.isMotion)))) {
      this.resetAccumulation(true);
    }

    return { paramsChanged, sourceChanged };
  }

  _writeLensUniforms(state, cam, simTime, jitterX, jitterY, isProgressive) {
    const f = this._lensF32;
    const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : [0.48, 0.22];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = Number.isFinite(simTime) ? simTime : 0.0;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = isProgressive ? 1.0 : 0.0;

    f[8] = cam.pos[0];
    f[9] = cam.pos[1];
    f[10] = cam.pos[2];
    f[11] = 0.0;

    f[12] = cam.right[0];
    f[13] = cam.right[1];
    f[14] = cam.right[2];
    f[15] = Number.isFinite(Number(state?.lensModel)) ? (Number(state.lensModel) | 0) : 2;

    f[16] = cam.up[0];
    f[17] = cam.up[1];
    f[18] = cam.up[2];
    f[19] = Number.isFinite(Number(state?.einsteinRadius)) ? Number(state.einsteinRadius) : 2.85;

    f[20] = cam.forward[0];
    f[21] = cam.forward[1];
    f[22] = cam.forward[2];
    f[23] = Number.isFinite(Number(state?.ellipticity)) ? Number(state.ellipticity) : 0.28;

    f[24] = Number.isFinite(Number(state?.extShear)) ? Number(state.extShear) : 0.06;
    f[25] = (Number.isFinite(Number(state?.lensAngleDeg)) ? Number(state.lensAngleDeg) : -22.0) * DEG2RAD;
    f[26] = (Number.isFinite(Number(state?.shearAngleDeg)) ? Number(state.shearAngleDeg) : 34.0) * DEG2RAD;
    f[27] = Number.isFinite(Number(state?.subhaloStrength)) ? Number(state.subhaloStrength) : 1.15;

    f[28] = Number.isFinite(Number(state?.sourceX)) ? Number(state.sourceX) : 0.46;
    f[29] = Number.isFinite(Number(state?.sourceY)) ? Number(state.sourceY) : -0.30;
    f[30] = Number.isFinite(Number(state?.sourceScale)) ? Number(state.sourceScale) : 0.68;
    f[31] = Number.isFinite(Number(state?.quasarCore)) ? Number(state.quasarCore) : 0.48;

    f[32] = Number(state?.showCaustics) ? 1.0 : 0.0;
    f[33] = Number(state?.showFermat) ? 1.0 : 0.0;
    f[34] = Number(state?.dragMode) ? 1.0 : 0.0;
    f[35] = Number.isFinite(Number(state?.extraFieldGalaxies)) ? Number(state.extraFieldGalaxies) : 1.0;

    f[36] = Number.isFinite(Number(state?.clusterLight)) ? Number(state.clusterLight) : 1.25;
    f[37] = Number.isFinite(Number(state?.icmGlow)) ? Number(state.icmGlow) : 1.10;
    f[38] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.72;
    f[39] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;

    f[40] = Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.48;
    f[41] = Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.22;
    f[42] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
    f[43] = 0.0;

    this.device.queue.writeBuffer(this.lensUniformBuf, 0, this._lensBufData);
  }

  _ensureLensFieldBaked(encoder, state, cam, isCamMoving = false) {
    if (
      !this.bakeFieldPipeline ||
      !this.splatCausticsPipeline ||
      !this.resolveCausticsPipeline
    ) {
      return;
    }

    const lensModel = Number.isFinite(Number(state?.lensModel)) ? (Number(state.lensModel) | 0) : 2;
    const thetaE = Math.max(Number.isFinite(Number(state?.einsteinRadius)) ? Number(state.einsteinRadius) : 2.55, 0.25);
    const ellip = Math.max(0.0, Math.min(0.72, Number.isFinite(Number(state?.ellipticity)) ? Number(state.ellipticity) : 0.28));
    const extShear = Math.max(0.0, Math.min(0.40, Number.isFinite(Number(state?.extShear)) ? Number(state.extShear) : 0.06));
    const lensAngleRad = (Number.isFinite(Number(state?.lensAngleDeg)) ? Number(state.lensAngleDeg) : -22.0) * DEG2RAD;
    const shearAngleRad = (Number.isFinite(Number(state?.shearAngleDeg)) ? Number(state.shearAngleDeg) : 34.0) * DEG2RAD;
    const subhaloStrength = Math.max(0.0, Math.min(3.0, Number.isFinite(Number(state?.subhaloStrength)) ? Number(state.subhaloStrength) : 1.15));
    const showCaustics = Boolean(Number(state?.showCaustics));
    const catalogCount = Math.max(
      0,
      Math.min(
        LENS_CONSTANTS.MAX_SUBHALOS,
        Number.isFinite(Number(state?.subhaloCount)) ? Math.round(Number(state.subhaloCount)) : 64
      )
    );
    const clumps = Array.isArray(state?.customClumps)
      ? state.customClumps.slice(0, LENS_CONSTANTS.MAX_CUSTOM_CLUMPS)
      : [];
    const customCount = clumps.length;
    const clumpSig = this._frameClumpSig !== undefined && this._prevStateSig
      ? this._frameClumpSig
      : computeCustomClumpsSig(clumps);

    const { cRight, cUp } = computeLensPlaneBasis(cam?.pos || [0, 0, 20.5]);
    const needsCamBasis =
      customCount > 0 || (lensModel === 2 && subhaloStrength > 1e-4 && catalogCount > 0);
    const fieldHalfExtent = Math.max(5.8 * thetaE, 10.0);

    if (
      catalogCount !== this._prevSubhaloUploadCount ||
      Math.abs(clumpSig - this._prevSubhaloUploadClumpSig) > 1e-6 ||
      Number.isNaN(this._prevSubhaloUploadClumpSig)
    ) {
      packSubhalosBuffer(catalogCount, clumps, this._subhaloF32);
      const activeFloats = (customCount + catalogCount) * 8;
      if (activeFloats > 0) {
        this.device.queue.writeBuffer(this.subhaloStorageBuf, 0, this._subhaloF32.subarray(0, activeFloats));
      }
      this._prevSubhaloUploadCount = catalogCount;
      this._prevSubhaloUploadClumpSig = clumpSig;
    }

    const sig = [
      lensModel,
      thetaE,
      ellip,
      extShear,
      lensAngleRad,
      shearAngleRad,
      subhaloStrength,
      catalogCount,
      clumpSig,
      needsCamBasis ? cRight[0] : 1.0,
      needsCamBasis ? cRight[1] : 0.0,
      needsCamBasis ? cRight[2] : 0.0,
      needsCamBasis ? cUp[0] : 0.0,
      needsCamBasis ? cUp[1] : 1.0,
      needsCamBasis ? cUp[2] : 0.0,
    ];

    let lensParamsChanged = !this._prevFieldBakeSig;
    let camBasisChanged = false;
    if (!lensParamsChanged) {
      for (let i = 0; i < 9; i++) {
        if (Math.abs(sig[i] - this._prevFieldBakeSig[i]) > 1e-5) {
          lensParamsChanged = true;
          break;
        }
      }
      if (!lensParamsChanged && needsCamBasis) {
        const camTol = isCamMoving ? CAM_BAKE_MOTION_TOL : CAM_BAKE_SETTLE_TOL;
        for (let i = 9; i < 15; i++) {
          if (Math.abs(sig[i] - this._prevFieldBakeSig[i]) > camTol) {
            camBasisChanged = true;
            break;
          }
        }
      }
    }

    const needFieldBake = lensParamsChanged || camBasisChanged;
    const needCaustics = showCaustics && (needFieldBake || !this._causticsBaked);

    if (!needFieldBake && !needCaustics) {
      return;
    }

    const wg = Math.ceil(FIELD_GRID_SIZE / 8);

    if (needFieldBake) {
      this._prevFieldBakeSig = sig;
      this._causticsBaked = false;

      const bf = this._bakeF32;
      bf[0] = FIELD_GRID_SIZE;
      bf[1] = fieldHalfExtent;
      bf[2] = lensModel;
      bf[3] = thetaE;
      bf[4] = ellip;
      bf[5] = extShear;
      bf[6] = lensAngleRad;
      bf[7] = shearAngleRad;
      bf[8] = subhaloStrength;
      bf[9] = customCount;
      bf[10] = catalogCount;
      bf[11] = 0.0;
      bf[12] = cRight[0];
      bf[13] = cRight[1];
      bf[14] = cRight[2];
      bf[15] = 0.0;
      bf[16] = cUp[0];
      bf[17] = cUp[1];
      bf[18] = cUp[2];
      bf[19] = 0.0;
      this.device.queue.writeBuffer(this.lensBakeUniformBuf, 0, this._bakeBufData);

      const mf = this._metaF32;
      mf[0] = fieldHalfExtent;
      mf[1] = FIELD_GRID_SIZE;
      mf[2] = customCount;
      mf[3] = Math.min(catalogCount, LENS_CONSTANTS.LUMINOUS_CATALOG_CAP);
      mf[4] = this._sourceGalaxyCount;
      mf[5] = catalogCount;
      mf[6] = subhaloStrength;
      mf[7] = 0.0;
      this.device.queue.writeBuffer(this.lensFieldMetaBuf, 0, this._metaBufData);

      const bakePass = encoder.beginComputePass({ label: 'lens-bake-field-pass' });
      bakePass.setPipeline(this.bakeFieldPipeline);
      bakePass.setBindGroup(0, this.bakeFieldBg);
      bakePass.dispatchWorkgroups(wg, wg, 1);
      bakePass.end();

      this.lensFieldBaked = true;
      this.lensFieldBakeCount++;
    }

    if (needCaustics) {
      encoder.clearBuffer(this.causticAccumBuf, 0, this.causticAccumBuf.size);

      const splatPass = encoder.beginComputePass({ label: 'lens-splat-caustics-pass' });
      splatPass.setPipeline(this.splatCausticsPipeline);
      splatPass.setBindGroup(0, this.splatCausticsBg);
      splatPass.dispatchWorkgroups(wg, wg, 1);
      splatPass.end();

      const resolvePass = encoder.beginComputePass({ label: 'lens-resolve-caustics-pass' });
      resolvePass.setPipeline(this.resolveCausticsPipeline);
      resolvePass.setBindGroup(0, this.resolveCausticsBg);
      resolvePass.dispatchWorkgroups(wg, wg, 1);
      resolvePass.end();

      this._causticsBaked = true;
    }
  }

  _encodeLensAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    if ((state?.skyMode | 0) === 1 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._ensureLensFieldBaked(encoder, state, cam, this._lastCamMoved);
    this._writeLensUniforms(state, cam, simTime, jitterX, jitterY, isProgressive);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.lensPipeline && this.lensBindGroup && this.lensExtraBindGroup && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.lensPipeline);
      pass.setBindGroup(0, this.lensBindGroup);
      pass.setBindGroup(1, this.lensExtraBindGroup);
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
        this._lastCamMoved = camMoved;
        const { sourceChanged } = this._syncStateChangeTracking(state, opts);
        const motionFlag = typeof opts.isMotion === 'boolean' ? opts.isMotion : false;
        return {
          camMoved,
          isMotion: camMoved || motionFlag || (!state?.paused && sourceChanged),
          isProgressive: Boolean(state?.paused && !camMoved && !motionFlag),
        };
      },
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodeLensAndTaa(encoder, state, cam, simTime, jx, jy, blend, isProg),
      encodeProbeOnly: (encoder) => {
        this._encodeLensAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true);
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
        this._encodeLensAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state?.paused), {
          disableProbe: true,
        }),
      { forceRender: camMoved }
    );
  }

  _disposeSimResources() {
    this.fieldMapTex?.destroy();
    this.auxMapTex?.destroy();
    this.causticMapTex?.destroy();
    this.causticAccumBuf?.destroy();
    this.subhaloStorageBuf?.destroy();
    this.sourceGalaxyStorageBuf?.destroy();
    this.lensBakeUniformBuf?.destroy();
    this.lensFieldMetaBuf?.destroy();
    this.lensUniformBuf?.destroy();
  }
}
