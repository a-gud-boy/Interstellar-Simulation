/**
 * Renderer.js — WebGPU rgba16float multi-pass HDR rendering pipeline for the
 * Relativistic Tidal Disruption Event (TDE) Observatory:
 *  - Startup 3D Compute Shader 128^3 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Outgoing Kerr-Schild TDE geodesic & tidal debris ray-tracer (TDE_WGSL)
 *  - Pass 2..5: Shared HDR TAA/128-sample accumulation, 6-level bloom, anamorphic flare & AgX
 */

import { TDE_WGSL } from '../shaders/tde.wgsl.js';
import { TDE_PARTICLES_WGSL } from '../shaders/tde_particles.wgsl.js';
import { TDE_SPLAT_WGSL } from '../shaders/tde_splat.wgsl.js';
import { computeTdeTelemetry, writeTdeFrameConstants } from './Physics.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';

const TDE_PARTICLE_COUNT = 65536;
const SPLAT_GRID_X = 128;
const SPLAT_GRID_Y = 48;
const SPLAT_GRID_Z = 128;
const SPLAT_TOTAL_VOXELS = SPLAT_GRID_X * SPLAT_GRID_Y * SPLAT_GRID_Z;

function rotateTiltVec(v, angleRad) {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.particlesSimulated = false;
    this.particleCount = TDE_PARTICLE_COUNT;

    this.tdeBindGroup = null;
    this.tdeExtraBindGroup = null;
    this._particlesReset = true;
    this._lastParticleSig = null;
    this._lastPhaseSeen = null;

    // CPU-side uniform scratch views (320 bytes = 20 vec4 slots for TdeUniforms; 96 bytes = 6 vec4 slots for TdeParticleUniforms)
    this._tdeBufData = new ArrayBuffer(320);
    this._tdeF32 = new Float32Array(this._tdeBufData);
    this._tdeI32 = new Int32Array(this._tdeBufData);
    this._tdeParticleF32 = new Float32Array(24);
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modTde, modParticles, modSplat] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('tde', TDE_WGSL, true),
      this._compileModule('tdeParticles', TDE_PARTICLES_WGSL, true),
      this._compileModule('tdeSplat', TDE_SPLAT_WGSL, true),
    ]);

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    this._initDiagnosticsEarly();

    if (modTde) {
      this.tdeBgl = device.createBindGroupLayout({
        label: 'tde-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          {
            binding: 1,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'float', viewDimension: '3d' },
          },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        ],
      });
      this.tdeExtraBgl = device.createBindGroupLayout({
        label: 'tde-extra-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.tdePipeline = device.createRenderPipeline({
        label: 'tde-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.tdeBgl, this.tdeExtraBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modTde, entryPoint: 'vs_main' },
        fragment: {
          module: modTde,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modParticles) {
      this.tdeParticlesBgl = device.createBindGroupLayout({
        label: 'tde-particles-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        ],
      });
      const partLayout = device.createPipelineLayout({ bindGroupLayouts: [this.tdeParticlesBgl] });
      this.tdeParticlesInitPipeline = device.createComputePipeline({
        label: 'tde-particles-init-pipe',
        layout: partLayout,
        compute: { module: modParticles, entryPoint: 'cs_init' },
      });
      this.tdeParticlesStepPipeline = device.createComputePipeline({
        label: 'tde-particles-step-pipe',
        layout: partLayout,
        compute: { module: modParticles, entryPoint: 'cs_step' },
      });
    }

    if (modSplat) {
      this.tdeSplatClearBgl = device.createBindGroupLayout({
        label: 'tde-splat-clear-bgl',
        entries: [
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.tdeSplatDepositBgl = device.createBindGroupLayout({
        label: 'tde-splat-deposit-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.tdeSplatResolveBgl = device.createBindGroupLayout({
        label: 'tde-splat-resolve-bgl',
        entries: [
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
          {
            binding: 4,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      this.tdeSplatClearPipeline = device.createComputePipeline({
        label: 'tde-splat-clear-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.tdeSplatClearBgl] }),
        compute: { module: modSplat, entryPoint: 'cs_clear_splat' },
      });
      this.tdeSplatDepositPipeline = device.createComputePipeline({
        label: 'tde-splat-deposit-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.tdeSplatDepositBgl] }),
        compute: { module: modSplat, entryPoint: 'cs_splat_particles' },
      });
      this.tdeSplatResolvePipeline = device.createComputePipeline({
        label: 'tde-splat-resolve-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.tdeSplatResolveBgl] }),
        compute: { module: modSplat, entryPoint: 'cs_resolve_voxels' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'tde' });
    await this._popPipelineErrorScope();

    this.tdeUniformBuf = device.createBuffer({
      label: 'tde-ubo',
      size: 320,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._initCommonLutsAndDiagnostics();

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    this._initTdeParticlesAndVoxels();

    await this._calibrateQueueBackpressure();

    this._rebuildTdeBindGroup();
    this.resize(1.0);
  }

  _rebuildTdeBindGroup() {
    if (!this.tdeBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) return;
    this.tdeBindGroup = this.device.createBindGroup({
      label: 'tde-bg',
      layout: this.tdeBgl,
      entries: [
        { binding: 0, resource: { buffer: this.tdeUniformBuf } },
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

  _initTdeParticlesAndVoxels() {
    const device = this.device;
    this.tdeParticleUniformBuf = device.createBuffer({
      label: 'tde-particle-ubo',
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.particleBuf = device.createBuffer({
      label: 'tde-particles-storage',
      size: TDE_PARTICLE_COUNT * 48,
      usage: GPUBufferUsage.STORAGE,
    });
    this.splatAccumBuf = device.createBuffer({
      label: 'tde-splat-accum-storage',
      size: SPLAT_TOTAL_VOXELS * 32,
      usage: GPUBufferUsage.STORAGE,
    });

    const makeDebrisTex = (label) =>
      device.createTexture({
        label,
        size: [SPLAT_GRID_X, SPLAT_GRID_Y, SPLAT_GRID_Z],
        dimension: '3d',
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });

    this.debrisDtTex = makeDebrisTex('tde-debris-dt-3d');
    this.debrisVelTex = makeDebrisTex('tde-debris-vel-3d');
    this.debrisDtView = this.debrisDtTex.createView();
    this.debrisVelView = this.debrisVelTex.createView();

    if (this.tdeExtraBgl) {
      this.tdeExtraBindGroup = device.createBindGroup({
        label: 'tde-extra-bg',
        layout: this.tdeExtraBgl,
        entries: [
          { binding: 0, resource: this.debrisDtView },
          { binding: 1, resource: this.debrisVelView },
          { binding: 2, resource: this.sLinearClamp },
        ],
      });
    }
    if (this.tdeParticlesBgl) {
      this.tdeParticlesBindGroup = device.createBindGroup({
        label: 'tde-particles-bg',
        layout: this.tdeParticlesBgl,
        entries: [
          { binding: 0, resource: { buffer: this.tdeParticleUniformBuf } },
          { binding: 1, resource: { buffer: this.particleBuf } },
          { binding: 2, resource: this.debrisDtView },
          { binding: 3, resource: this.debrisVelView },
          { binding: 4, resource: this.sLinearClamp },
        ],
      });
    }
    if (this.tdeSplatClearBgl) {
      this.tdeSplatClearBg = device.createBindGroup({
        label: 'tde-splat-clear-bg',
        layout: this.tdeSplatClearBgl,
        entries: [{ binding: 2, resource: { buffer: this.splatAccumBuf } }],
      });
    }
    if (this.tdeSplatDepositBgl) {
      this.tdeSplatDepositBg = device.createBindGroup({
        label: 'tde-splat-deposit-bg',
        layout: this.tdeSplatDepositBgl,
        entries: [
          { binding: 0, resource: { buffer: this.tdeParticleUniformBuf } },
          { binding: 1, resource: { buffer: this.particleBuf } },
          { binding: 2, resource: { buffer: this.splatAccumBuf } },
        ],
      });
    }
    if (this.tdeSplatResolveBgl) {
      this.tdeSplatResolveBg = device.createBindGroup({
        label: 'tde-splat-resolve-bg',
        layout: this.tdeSplatResolveBgl,
        entries: [
          { binding: 2, resource: { buffer: this.splatAccumBuf } },
          { binding: 3, resource: this.debrisDtView },
          { binding: 4, resource: this.debrisVelView },
        ],
      });
    }

    // Seed initial particles + 3D voxel splat immediately on startup
    if (this.tdeParticlesInitPipeline && this.tdeSplatResolvePipeline) {
      const initEnc = device.createCommandEncoder({ label: 'init-tde-particles' });
      this._encodeTdeParticlesAndSplat(initEnc, {
        spin: 0.78,
        bhMassM6: 3.2,
        starMassSolar: 1.0,
        beta: 1.85,
        tdePhase: 0.54,
        streamTiltDeg: 7.0,
        streamDensity: 1.35,
        shockIntensity: 1.45,
        diskTemp: 11200.0,
        flowSpeed: 1.15,
      }, 0.0, 0.016, false);
      device.queue.submit([initEnc.finish()]);
    }
  }

  _writeTdeParticleUniforms(state, simTime, dtSim) {
    const tel = computeTdeTelemetry(state);
    const f = this._tdeParticleF32;
    const coreWorld = rotateTiltVec(tel.corePosLocal, tel.streamTiltRad);
    const shockWorld = rotateTiltVec(tel.shockPosLocal, tel.streamTiltRad);

    f[0] = tel.spin;
    f[1] = tel.horizonR;
    f[2] = tel.rpVis;
    f[3] = tel.tdePhase;

    f[4] = tel.ecc;
    f[5] = tel.streamTiltRad;
    f[6] = dtSim;
    f[7] = Number.isFinite(Number(state?.flowSpeed)) ? Number(state.flowSpeed) : 1.15;

    f[8] = coreWorld[0];
    f[9] = coreWorld[1];
    f[10] = coreWorld[2];
    f[11] = tel.coreRadiusVis;

    f[12] = shockWorld[0];
    f[13] = shockWorld[1];
    f[14] = shockWorld[2];
    f[15] = Number.isFinite(Number(state?.diskTemp)) ? Number(state.diskTemp) : 11200.0;

    f[16] = 34.0;
    f[17] = 10.0;
    f[18] = TDE_PARTICLE_COUNT;
    f[19] = tel.beta;

    f[20] = tel.swallowedDirect ? 1.0 : 0.0;
    f[21] = Number.isFinite(Number(state?.streamDensity)) ? Number(state.streamDensity) : 1.35;
    f[22] = Number.isFinite(Number(state?.shockIntensity)) ? Number(state.shockIntensity) : 1.45;
    f[23] = simTime;

    this.device.queue.writeBuffer(this.tdeParticleUniformBuf, 0, f);
  }

  _encodeSplatSequence(encoder) {
    const wgClear = Math.ceil(SPLAT_TOTAL_VOXELS / 256);
    const wgPart = Math.ceil(TDE_PARTICLE_COUNT / 128);

    const pClr = encoder.beginComputePass({ label: 'tde-splat-clear' });
    pClr.setPipeline(this.tdeSplatClearPipeline);
    pClr.setBindGroup(0, this.tdeSplatClearBg);
    pClr.dispatchWorkgroups(wgClear, 1, 1);
    pClr.end();

    const pDep = encoder.beginComputePass({ label: 'tde-splat-deposit' });
    pDep.setPipeline(this.tdeSplatDepositPipeline);
    pDep.setBindGroup(0, this.tdeSplatDepositBg);
    pDep.dispatchWorkgroups(wgPart, 1, 1);
    pDep.end();

    const pRes = encoder.beginComputePass({ label: 'tde-splat-resolve' });
    pRes.setPipeline(this.tdeSplatResolvePipeline);
    pRes.setBindGroup(0, this.tdeSplatResolveBg);
    pRes.dispatchWorkgroups(SPLAT_GRID_X / 4, SPLAT_GRID_Y / 4, SPLAT_GRID_Z / 4);
    pRes.end();
  }

  _encodeTdeParticlesAndSplat(encoder, state, simTime, dtSec, isProgressive) {
    if (
      !this.tdeParticlesInitPipeline ||
      !this.tdeParticlesStepPipeline ||
      !this.tdeSplatClearPipeline ||
      !this.tdeSplatDepositPipeline ||
      !this.tdeSplatResolvePipeline
    ) {
      return;
    }

    const spin = Number(state?.spin ?? 0.78);
    const beta = Number(state?.beta ?? 1.85);
    const m6 = Number(state?.bhMassM6 ?? 3.2);
    const mStar = Number(state?.starMassSolar ?? 1.0);
    const tilt = Number(state?.streamTiltDeg ?? 7.0);
    const phase = Number(state?.tdePhase ?? 0.54);

    let needReset = this._particlesReset || !this._lastParticleSig;
    if (!needReset) {
      const p = this._lastParticleSig;
      const phaseJump = this._lastPhaseSeen !== null ? Math.abs(phase - this._lastPhaseSeen) > 0.05 : false;
      if (
        Math.abs(spin - p[0]) > 1e-3 ||
        Math.abs(beta - p[1]) > 1e-2 ||
        Math.abs(m6 - p[2]) > 5e-2 ||
        Math.abs(mStar - p[3]) > 5e-2 ||
        Math.abs(tilt - p[4]) > 0.25 ||
        Math.abs(phase - p[5]) > 0.14 ||
        phaseJump
      ) {
        needReset = true;
      }
    }
    this._lastPhaseSeen = phase;

    const wgPart = Math.ceil(TDE_PARTICLE_COUNT / 128);
    if (needReset) {
      this._writeTdeParticleUniforms(state, simTime, 0.045);

      const pInit = encoder.beginComputePass({ label: 'tde-particles-init' });
      pInit.setPipeline(this.tdeParticlesInitPipeline);
      pInit.setBindGroup(0, this.tdeParticlesBindGroup);
      pInit.dispatchWorkgroups(wgPart, 1, 1);
      pInit.end();

      // Seed voxel grid, run 6 Kerr steps, re-splat so velocity dispersion triggers shock heating, run 6 more steps, final splat
      this._encodeSplatSequence(encoder);
      for (let i = 0; i < 6; i++) {
        const pStep = encoder.beginComputePass({ label: 'tde-particles-warmup' });
        pStep.setPipeline(this.tdeParticlesStepPipeline);
        pStep.setBindGroup(0, this.tdeParticlesBindGroup);
        pStep.dispatchWorkgroups(wgPart, 1, 1);
        pStep.end();
      }
      this._encodeSplatSequence(encoder);
      for (let i = 0; i < 6; i++) {
        const pStep = encoder.beginComputePass({ label: 'tde-particles-warmup2' });
        pStep.setPipeline(this.tdeParticlesStepPipeline);
        pStep.setBindGroup(0, this.tdeParticlesBindGroup);
        pStep.dispatchWorkgroups(wgPart, 1, 1);
        pStep.end();
      }
      this._encodeSplatSequence(encoder);

      this._particlesReset = false;
      this._lastParticleSig = [spin, beta, m6, mStar, tilt, phase];
      this.particlesSimulated = true;
      return;
    }

    const flow = Number(state?.flowSpeed ?? 1.15);
    if (!isProgressive && dtSec > 0.0 && flow > 0.001) {
      const dtSub = Math.min(Math.max(dtSec, 0.004), 0.033) * 0.45 * 0.5;
      this._writeTdeParticleUniforms(state, simTime, dtSub);
      for (let sub = 0; sub < 2; sub++) {
        const pStep = encoder.beginComputePass({ label: 'tde-particles-step' });
        pStep.setPipeline(this.tdeParticlesStepPipeline);
        pStep.setBindGroup(0, this.tdeParticlesBindGroup);
        pStep.dispatchWorkgroups(wgPart, 1, 1);
        pStep.end();
      }
      this._encodeSplatSequence(encoder);
      this.particlesSimulated = true;
    }
  }

  _onSkyTextureUpdated() {
    this._rebuildTdeBindGroup();
  }

  _writeTdeUniforms(state, camData, simTime, jitterX, jitterY) {
    const f = this._tdeF32;
    const i = this._tdeI32;
    const basis = camData.basis;
    const skyRot = state.skyRotation || [0.38, 0.16];
    const tel = computeTdeTelemetry(state);

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = camData.fovY;
    f[7] = tel.spin;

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
    f[19] = tel.tdePhase;

    f[20] = basis[6];
    f[21] = basis[7];
    f[22] = basis[8];
    f[23] = tel.beta;

    f[24] = state.streamDensity;
    f[25] = state.shockIntensity;
    f[26] = state.diskDensity;
    f[27] = state.jetIntensity;

    f[28] = state.flowSpeed;
    f[29] = tel.precessRadVis;
    f[30] = tel.rpVis;
    f[31] = tel.streamTiltRad;

    f[32] = state.skyIntensity;
    f[33] = skyRot[0] || 0;
    f[34] = skyRot[1] || 0;
    f[35] = state.diskTemp;

    i[36] = this.frameIndex | 0;
    i[37] = state.skyMode | 0;
    i[38] = state.quality | 0;
    i[39] = tel.swallowedDirect ? 1 : 0;

    writeTdeFrameConstants(f, 40, state, camData);
    this.device.queue.writeBuffer(this.tdeUniformBuf, 0, this._tdeBufData);
  }

  _encodeTdeAndTaa(encoder, state, camData, simTime, jitterX, jitterY, blendFactor, isProgressive, dtSec = 0.016, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._encodeTdeParticlesAndSplat(encoder, state, simTime, dtSec, isProgressive);
    this._writeTdeUniforms(state, camData, simTime, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post?.getSceneView();
    if (this.tdePipeline && this.tdeBindGroup && this.tdeExtraBindGroup && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.tdePipeline);
      pass.setBindGroup(0, this.tdeBindGroup);
      pass.setBindGroup(1, this.tdeExtraBindGroup);
      pass.setBindGroup(2, this.cursorProbe.bindGroup);
      pass.draw(3);
      pass.end();
    }

    if (!opts.disableProbe) {
      this.cursorProbe?.encodeReadback(encoder);
    }

    this.post.encodeTaa(encoder, this.width, this.height, blendFactor, isProgressive);
  }

  render(state, camData, simTime, options = {}) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) return false;
    const dtSec = Math.max(0.0, Math.min(0.05, Number(options?.dt ?? 0.016)));
    return this._runStandardFrame({
      state,
      camMoved: Boolean(camData.moved),
      isMotion: Boolean(camData.moved),
      simTime,
      options,
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodeTdeAndTaa(encoder, state, camData, simTime, jx, jy, blend, isProg, isProg ? 0.016 : dtSec),
      encodeProbeOnly: (encoder) => {
        this._encodeTdeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 0.0, true);
        return false;
      },
    });
  }

  async capturePNG(state, camData, simTime) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state.resolutionScale);
    return this._captureOffscreenPNG(state, simTime, (encoder) =>
      this._encodeTdeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), 0.016, {
        disableProbe: true,
      })
    );
  }

  _disposeSimResources() {
    this.debrisDtTex?.destroy();
    this.debrisVelTex?.destroy();
    this.particleBuf?.destroy();
    this.splatAccumBuf?.destroy();
    this.tdeParticleUniformBuf?.destroy();
    this.tdeUniformBuf?.destroy();
  }
}
