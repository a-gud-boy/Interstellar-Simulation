/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Relativistic Magnetar & Millisecond Pulsar Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Kerr-Schild curved relativistic pulsar, magnetosphere & PWN ray-tracer (PULSAR_WGSL)
 *            with Halton(2,3) sub-pixel jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { PULSAR_WGSL } from '../shaders/pulsar.wgsl.js';
import { PULSAR_MAG_BAKE_WGSL } from '../shaders/pulsar_mag_bake.wgsl.js';
import { PULSAR_PWN_WGSL } from '../shaders/pulsar_pwn.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { computePulsarTelemetry } from './Physics.js';

const MAG_VOL_SIZE = 96;
const PWN_PARTICLE_COUNT = 32768;
const PWN_GRID_X = 96;
const PWN_GRID_Y = 32;
const PWN_GRID_Z = 96;

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, 10.5];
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

function fillPhysicsStateSignature(state, out) {
  const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : null;
  out[0] = Number(state?.lensingMode ?? 1) ? 1 : 0;
  out[1] = Number.isFinite(Number(state?.compactness)) ? Number(state.compactness) : 0.21;
  out[2] = Number.isFinite(Number(state?.spinPeriodMs)) ? Number(state.spinPeriodMs) : 33.0;
  out[3] = Number.isFinite(Number(state?.spinVisualSpeed)) ? Number(state.spinVisualSpeed) : 1.0;
  out[4] = Number.isFinite(Number(state?.obliquityDeg)) ? Number(state.obliquityDeg) : 45.0;
  out[5] = Number.isFinite(Number(state?.twistShear)) ? Number(state.twistShear) : 0.45;
  out[6] = Number.isFinite(Number(state?.plasmaDensity)) ? Number(state.plasmaDensity) : 1.15;
  out[7] = Number.isFinite(Number(state?.beamIntensity)) ? Number(state.beamIntensity) : 1.35;
  out[8] = Number.isFinite(Number(state?.pwnVisibility)) ? Number(state.pwnVisibility) : 1.10;
  out[9] = Number.isFinite(Number(state?.polarCapTempK)) ? Number(state.polarCapTempK) : 6.5e6;
  out[10] = Number.isFinite(Number(state?.crustTempK)) ? Number(state.crustTempK) : 1.4e6;
  out[11] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.90;
  out[12] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;
  out[13] = skyRot && Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.40;
  out[14] = skyRot && Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.14;
  out[15] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
  out[16] = Number.isFinite(Number(state?.beamConeHalfAngle)) ? Number(state.beamConeHalfAngle) : 0.30;
  out[17] = Number.isFinite(Number(state?.magnetarCrackGlow)) ? Number(state.magnetarCrackGlow) : 0.25;
  out[18] = Number.isFinite(Number(state?.pwnJetPower)) ? Number(state.pwnJetPower) : 1.15;
}

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this._prevCamSig = new Float64Array(13);
    this._currCamSig = new Float64Array(13);
    this._hasPrevCamSig = false;
    this._prevStateSig = new Float64Array(19);
    this._currStateSig = new Float64Array(19);
    this._hasPrevStateSig = false;
    this._prevSpinPhase = null;

    this.pulsarBindGroup = null;
    this.pulsarExtraBindGroup = null;
    this.magBakedReady = false;
    this.pwnReady = false;
    this._lastMagKey = '';
    this._pwnTime = 0;

    // Locked 176 bytes = 11 vec4<f32> slots for PulsarUniforms
    this._pulsarBufData = new ArrayBuffer(176);
    this._pulsarF32 = new Float32Array(this._pulsarBufData);
    this._magBakeF32 = new Float32Array(8);
    this._magMetaF32 = new Float32Array(4);
    this._pwnSimF32 = new Float32Array(8);
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modPulsar, modMagBake, modPwn] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('pulsar', PULSAR_WGSL, true),
      this._compileModule('pulsarMagBake', PULSAR_MAG_BAKE_WGSL, true),
      this._compileModule('pulsarPwn', PULSAR_PWN_WGSL, true),
    ]);

    this.sMagClamp = device.createSampler({
      label: 'pulsar-mag-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    this._initDiagnosticsEarly();

    if (modPulsar) {
      this.pulsarBgl = device.createBindGroupLayout({
        label: 'pulsar-bgl',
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
      this.pulsarExtraBgl = device.createBindGroupLayout({
        label: 'pulsar-extra-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.pulsarPipeline = device.createRenderPipeline({
        label: 'pulsar-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.pulsarBgl, this.pulsarExtraBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modPulsar, entryPoint: 'vs_main' },
        fragment: {
          module: modPulsar,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modMagBake) {
      this.magBakeBgl = device.createBindGroupLayout({
        label: 'pulsar-mag-bake-bgl',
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
      this.magBakePipe = device.createComputePipeline({
        label: 'pulsar-mag-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.magBakeBgl] }),
        compute: { module: modMagBake, entryPoint: 'cs_bake' },
      });
    }

    if (modPwn) {
      this.pwnBgl = device.createBindGroupLayout({
        label: 'pulsar-pwn-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          {
            binding: 3,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      const pwnLayout = device.createPipelineLayout({ bindGroupLayouts: [this.pwnBgl] });
      this.pwnInitPipe = device.createComputePipeline({
        label: 'pulsar-pwn-init',
        layout: pwnLayout,
        compute: { module: modPwn, entryPoint: 'cs_init_pwn' },
      });
      this.pwnStepPipe = device.createComputePipeline({
        label: 'pulsar-pwn-step',
        layout: pwnLayout,
        compute: { module: modPwn, entryPoint: 'cs_step_pwn' },
      });
      this.pwnClearPipe = device.createComputePipeline({
        label: 'pulsar-pwn-clear',
        layout: pwnLayout,
        compute: { module: modPwn, entryPoint: 'cs_clear_pwn' },
      });
      this.pwnSplatPipe = device.createComputePipeline({
        label: 'pulsar-pwn-splat',
        layout: pwnLayout,
        compute: { module: modPwn, entryPoint: 'cs_splat_pwn' },
      });
      this.pwnResolvePipe = device.createComputePipeline({
        label: 'pulsar-pwn-resolve',
        layout: pwnLayout,
        compute: { module: modPwn, entryPoint: 'cs_resolve_pwn' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'pulsar' });
    await this._popPipelineErrorScope();

    const makeUbo = (label, byteLength) =>
      device.createBuffer({
        label,
        size: byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.pulsarUniformBuf = makeUbo('pulsar-ubo', 176);
    this.magBakeUbo = makeUbo('pulsar-mag-bake-ubo', 32);
    this.magMetaUbo = makeUbo('pulsar-mag-meta-ubo', 16);
    this.pwnSimUbo = makeUbo('pulsar-pwn-sim-ubo', 32);

    this._initCommonLutsAndDiagnostics();

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    this._initPulsarComputeResources();

    await this._calibrateQueueBackpressure();

    this._rebuildPulsarBindGroup();
    this.resize(1.0);
  }

  _initPulsarComputeResources() {
    const device = this.device;
    this.magVolTex = device.createTexture({
      label: 'pulsar-mag-vol-3d',
      size: [MAG_VOL_SIZE, MAG_VOL_SIZE, MAG_VOL_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.magVolView = this.magVolTex.createView();

    this.pwnVolTex = device.createTexture({
      label: 'pulsar-pwn-vol-3d',
      size: [PWN_GRID_X, PWN_GRID_Y, PWN_GRID_Z],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.pwnVolView = this.pwnVolTex.createView();

    this.pwnParticlesBuf = device.createBuffer({
      label: 'pulsar-pwn-particles',
      size: PWN_PARTICLE_COUNT * 32,
      usage: GPUBufferUsage.STORAGE,
    });
    this.pwnSplatBuf = device.createBuffer({
      label: 'pulsar-pwn-splat',
      size: PWN_GRID_X * PWN_GRID_Y * PWN_GRID_Z * 8,
      usage: GPUBufferUsage.STORAGE,
    });

    if (this.magBakeBgl && this.volumeNoiseView) {
      this.magBakeBg = device.createBindGroup({
        label: 'pulsar-mag-bake-bg',
        layout: this.magBakeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.magBakeUbo } },
          { binding: 1, resource: this.volumeNoiseView },
          { binding: 2, resource: this.sVolumeRepeat },
          { binding: 3, resource: this.magVolView },
        ],
      });
    }

    if (this.pwnBgl) {
      this.pwnBg = device.createBindGroup({
        label: 'pulsar-pwn-bg',
        layout: this.pwnBgl,
        entries: [
          { binding: 0, resource: { buffer: this.pwnSimUbo } },
          { binding: 1, resource: { buffer: this.pwnParticlesBuf } },
          { binding: 2, resource: { buffer: this.pwnSplatBuf } },
          { binding: 3, resource: this.pwnVolView },
        ],
      });
    }

    if (this.pulsarExtraBgl) {
      this.pulsarExtraBindGroup = device.createBindGroup({
        label: 'pulsar-extra-bg',
        layout: this.pulsarExtraBgl,
        entries: [
          { binding: 0, resource: { buffer: this.magMetaUbo } },
          { binding: 1, resource: this.magVolView },
          { binding: 2, resource: this.pwnVolView },
          { binding: 3, resource: this.sMagClamp },
        ],
      });
    }

    if (this.pwnInitPipe && this.pwnStepPipe && this.pwnClearPipe && this.pwnSplatPipe && this.pwnResolvePipe && this.pwnBg) {
      this._pwnSimF32[0] = 0.0;
      this._pwnSimF32[1] = 0.025;
      this._pwnSimF32[2] = 1.0;
      this._pwnSimF32[3] = 1.1;
      this._pwnSimF32[4] = 1.15;
      this._pwnSimF32[5] = 7.6;
      this._pwnSimF32[6] = 0.0;
      this._pwnSimF32[7] = PWN_PARTICLE_COUNT;
      device.queue.writeBuffer(this.pwnSimUbo, 0, this._pwnSimF32);

      const enc = device.createCommandEncoder({ label: 'pulsar-pwn-bootstrap' });
      const wgP = Math.ceil(PWN_PARTICLE_COUNT / 128);
      const wgC = Math.ceil((PWN_GRID_X * PWN_GRID_Y * PWN_GRID_Z) / 128);

      const initPass = enc.beginComputePass();
      initPass.setPipeline(this.pwnInitPipe);
      initPass.setBindGroup(0, this.pwnBg);
      initPass.dispatchWorkgroups(wgP, 1, 1);
      initPass.end();

      for (let s = 0; s < 16; s++) {
        const st = enc.beginComputePass();
        st.setPipeline(this.pwnStepPipe);
        st.setBindGroup(0, this.pwnBg);
        st.dispatchWorkgroups(wgP, 1, 1);
        st.end();
      }

      const clr = enc.beginComputePass();
      clr.setPipeline(this.pwnClearPipe);
      clr.setBindGroup(0, this.pwnBg);
      clr.dispatchWorkgroups(wgC, 1, 1);
      clr.end();

      const spl = enc.beginComputePass();
      spl.setPipeline(this.pwnSplatPipe);
      spl.setBindGroup(0, this.pwnBg);
      spl.dispatchWorkgroups(wgP, 1, 1);
      spl.end();

      const res = enc.beginComputePass();
      res.setPipeline(this.pwnResolvePipe);
      res.setBindGroup(0, this.pwnBg);
      res.dispatchWorkgroups(Math.ceil(PWN_GRID_X / 4), Math.ceil(PWN_GRID_Y / 4), Math.ceil(PWN_GRID_Z / 4));
      res.end();

      device.queue.submit([enc.finish()]);
      this.pwnReady = true;
    }
  }

  _rebuildPulsarBindGroup() {
    if (!this.pulsarBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.pulsarBindGroup = this.device.createBindGroup({
      label: 'pulsar-bg',
      layout: this.pulsarBgl,
      entries: [
        { binding: 0, resource: { buffer: this.pulsarUniformBuf } },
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
    this._rebuildPulsarBindGroup();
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
      magBakedReady: this.magBakedReady,
      pwnReady: this.pwnReady,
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
    const sig = this._currCamSig;
    sig[0] = cam.pos[0];
    sig[1] = cam.pos[1];
    sig[2] = cam.pos[2];
    sig[3] = cam.right[0];
    sig[4] = cam.right[1];
    sig[5] = cam.right[2];
    sig[6] = cam.up[0];
    sig[7] = cam.up[1];
    sig[8] = cam.up[2];
    sig[9] = cam.forward[0];
    sig[10] = cam.forward[1];
    sig[11] = cam.forward[2];
    sig[12] = cam.fovY;

    let sigChanged = false;
    if (!this._hasPrevCamSig) {
      sigChanged = true;
      this._hasPrevCamSig = true;
      this._prevCamSig.set(sig);
    } else {
      for (let i = 0; i < sig.length; i++) {
        if (Math.abs(sig[i] - this._prevCamSig[i]) > 1e-6) {
          sigChanged = true;
          break;
        }
      }
      if (sigChanged) this._prevCamSig.set(sig);
    }
    return typeof camMatrices?.moved === 'boolean' ? (camMatrices.moved || sigChanged) : sigChanged;
  }

  _syncStateChangeTracking(state, opts) {
    const sig = this._currStateSig;
    fillPhysicsStateSignature(state, sig);
    let paramsChanged = false;
    if (!this._hasPrevStateSig) {
      this._hasPrevStateSig = true;
      this._prevStateSig.set(sig);
    } else {
      for (let i = 0; i < sig.length; i++) {
        const a = sig[i];
        const b = this._prevStateSig[i];
        const tol = 1e-6 * Math.max(1.0, Math.abs(a), Math.abs(b));
        if (!Number.isFinite(a) || Math.abs(a - b) > tol) {
          paramsChanged = true;
          break;
        }
      }
      if (paramsChanged) {
        this._prevStateSig.set(sig);
      }
    }

    const spinPhase = Number.isFinite(Number(state?.spinPhase)) ? Number(state.spinPhase) : 0.0;
    let spinPhaseChanged = false;
    let spinPhaseJump = false;
    if (this._prevSpinPhase === null) {
      this._prevSpinPhase = spinPhase;
    } else {
      const rawDelta = Math.abs(spinPhase - this._prevSpinPhase);
      if (rawDelta > 1e-6) {
        spinPhaseChanged = true;
        const wrappedDelta = Math.abs(
          Math.atan2(
            Math.sin(spinPhase - this._prevSpinPhase),
            Math.cos(spinPhase - this._prevSpinPhase)
          )
        );
        if (wrappedDelta > 0.6) {
          spinPhaseJump = true;
        }
        this._prevSpinPhase = spinPhase;
      }
    }

    const paused = Boolean(state?.paused);
    if (paramsChanged || (spinPhaseChanged && (paused || (spinPhaseJump && !opts?.isMotion)))) {
      this.resetAccumulation(true);
    }

    return { paramsChanged, spinPhaseChanged };
  }

  _writePulsarUniforms(state, cam, simTime, jitterX, jitterY, isProgressive, telemetry = null) {
    const f = this._pulsarF32;
    const tel = telemetry || computePulsarTelemetry(state);
    const skyRot = Array.isArray(state?.skyRotation) ? state.skyRotation : [0.40, 0.14];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = Number.isFinite(simTime) ? simTime : 0.0;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = Number.isFinite(tel?.lensingStrength)
      ? tel.lensingStrength
      : ((state?.lensingMode ?? 1) ? 1.0 : 0.0);

    f[8] = cam.pos[0];
    f[9] = cam.pos[1];
    f[10] = cam.pos[2];
    f[11] = Number.isFinite(tel?.compactness) ? tel.compactness : 0.21;

    f[12] = cam.right[0];
    f[13] = cam.right[1];
    f[14] = cam.right[2];
    f[15] = Number.isFinite(tel?.spinA) ? tel.spinA : 0.0;

    f[16] = cam.up[0];
    f[17] = cam.up[1];
    f[18] = cam.up[2];
    f[19] = Number.isFinite(tel?.betaEq) ? tel.betaEq : 0.0;

    f[20] = cam.forward[0];
    f[21] = cam.forward[1];
    f[22] = cam.forward[2];
    f[23] = Number.isFinite(Number(state?.spinPhase)) ? Number(state.spinPhase) : 0.0;

    f[24] = Number.isFinite(tel?.obliquityRad) ? tel.obliquityRad : (45 * Math.PI) / 180;
    f[25] = Number.isFinite(Number(state?.twistShear)) ? Number(state.twistShear) : 0.45;
    f[26] = Number.isFinite(tel?.rLightCylVis) ? tel.rLightCylVis : 7.6;
    f[27] = Number.isFinite(Number(state?.plasmaDensity)) ? Number(state.plasmaDensity) : 1.15;

    f[28] = Number.isFinite(Number(state?.beamIntensity)) ? Number(state.beamIntensity) : 1.35;
    f[29] = Number.isFinite(Number(state?.pwnVisibility)) ? Number(state.pwnVisibility) : 1.10;
    f[30] = Number.isFinite(Number(state?.polarCapTempK)) ? Number(state.polarCapTempK) : 6.5e6;
    f[31] = Number.isFinite(Number(state?.crustTempK)) ? Number(state.crustTempK) : 1.4e6;

    f[32] = Number.isFinite(Number(state?.skyIntensity)) ? Number(state.skyIntensity) : 0.90;
    f[33] = Number.isFinite(Number(state?.skyMode)) ? (Number(state.skyMode) | 0) : 0;
    f[34] = Number.isFinite(Number(skyRot[0])) ? Number(skyRot[0]) : 0.40;
    f[35] = Number.isFinite(Number(skyRot[1])) ? Number(skyRot[1]) : 0.14;

    f[36] = Number.isFinite(Number(state?.quality)) ? (Number(state.quality) | 0) : 1;
    f[37] = Number.isFinite(Number(state?.spinVisualSpeed)) ? Number(state.spinVisualSpeed) : 1.0;
    f[38] = isProgressive ? 1.0 : 0.0;
    f[39] = Number.isFinite(tel?.surfaceRedshiftZ) ? tel.surfaceRedshiftZ : 0.313;

    f[40] = Number.isFinite(Number(state?.beamConeHalfAngle)) ? Number(state.beamConeHalfAngle) : 0.30;
    f[41] = Number.isFinite(Number(state?.magnetarCrackGlow)) ? Number(state.magnetarCrackGlow) : 0.25;
    f[42] = Number.isFinite(Number(state?.pwnJetPower)) ? Number(state.pwnJetPower) : 1.15;
    f[43] = 0.0;

    this.device.queue.writeBuffer(this.pulsarUniformBuf, 0, this._pulsarBufData);
  }

  _encodeMagnetosphereAndPwn(encoder, state, simTime, telemetry = null, options = {}) {
    const tel = telemetry || computePulsarTelemetry(state);
    const obliquityRad = Number.isFinite(tel?.obliquityRad) ? tel.obliquityRad : (45 * Math.PI) / 180;
    const twistShear = Math.max(0, Number(state?.twistShear ?? 0.45));
    const rLightCylVis = Math.max(1.5, Number(tel?.rLightCylVis ?? 7.6));
    const plasmaDensity = Math.max(0, Number(state?.plasmaDensity ?? 1.15));
    const magHalf = Math.max(rLightCylVis * 1.45, 7.5);

    const magKey = `${obliquityRad.toFixed(4)}:${twistShear.toFixed(4)}:${rLightCylVis.toFixed(4)}:${plasmaDensity.toFixed(4)}`;
    if (this.magBakePipe && this.magBakeBg && (!this.magBakedReady || magKey !== this._lastMagKey)) {
      this._magBakeF32[0] = obliquityRad;
      this._magBakeF32[1] = twistShear;
      this._magBakeF32[2] = rLightCylVis;
      this._magBakeF32[3] = plasmaDensity;
      this._magBakeF32[4] = magHalf;
      this._magBakeF32[5] = 0.0;
      this._magBakeF32[6] = 0.0;
      this._magBakeF32[7] = 0.0;
      this.device.queue.writeBuffer(this.magBakeUbo, 0, this._magBakeF32);

      const bakePass = encoder.beginComputePass({ label: 'pulsar-mag-bake' });
      bakePass.setPipeline(this.magBakePipe);
      bakePass.setBindGroup(0, this.magBakeBg);
      const wgM = Math.ceil(MAG_VOL_SIZE / 4);
      bakePass.dispatchWorkgroups(wgM, wgM, wgM);
      bakePass.end();
      this._lastMagKey = magKey;
      this.magBakedReady = true;
    }

    const rawDt = Number(options?.dt);
    const frameDt = Number.isFinite(rawDt) ? Math.min(0.05, Math.max(0.001, rawDt)) : 0.018;
    const pwnHalfXZ = Math.max(9.5, rLightCylVis * 2.45);
    if (!state?.paused && this.pwnStepPipe && this.pwnClearPipe && this.pwnSplatPipe && this.pwnResolvePipe && this.pwnBg) {
      this._pwnSimF32[0] = Number.isFinite(simTime) ? simTime : 0.0;
      this._pwnSimF32[1] = frameDt;
      this._pwnSimF32[2] = Math.max(0.0, Number(state?.spinVisualSpeed ?? 1.0));
      this._pwnSimF32[3] = Math.max(0.0, Number(state?.pwnVisibility ?? 1.1));
      this._pwnSimF32[4] = Math.max(0.0, Number(state?.pwnJetPower ?? 1.15));
      this._pwnSimF32[5] = rLightCylVis;
      this._pwnSimF32[6] = 0.0;
      this._pwnSimF32[7] = PWN_PARTICLE_COUNT;
      this.device.queue.writeBuffer(this.pwnSimUbo, 0, this._pwnSimF32);

      const wgP = Math.ceil(PWN_PARTICLE_COUNT / 128);
      const wgC = Math.ceil((PWN_GRID_X * PWN_GRID_Y * PWN_GRID_Z) / 128);

      const st = encoder.beginComputePass({ label: 'pulsar-pwn-step' });
      st.setPipeline(this.pwnStepPipe);
      st.setBindGroup(0, this.pwnBg);
      st.dispatchWorkgroups(wgP, 1, 1);
      st.end();

      const clr = encoder.beginComputePass({ label: 'pulsar-pwn-clear' });
      clr.setPipeline(this.pwnClearPipe);
      clr.setBindGroup(0, this.pwnBg);
      clr.dispatchWorkgroups(wgC, 1, 1);
      clr.end();

      const spl = encoder.beginComputePass({ label: 'pulsar-pwn-splat' });
      spl.setPipeline(this.pwnSplatPipe);
      spl.setBindGroup(0, this.pwnBg);
      spl.dispatchWorkgroups(wgP, 1, 1);
      spl.end();

      const res = encoder.beginComputePass({ label: 'pulsar-pwn-resolve' });
      res.setPipeline(this.pwnResolvePipe);
      res.setBindGroup(0, this.pwnBg);
      res.dispatchWorkgroups(Math.ceil(PWN_GRID_X / 4), Math.ceil(PWN_GRID_Y / 4), Math.ceil(PWN_GRID_Z / 4));
      res.end();
    }

    this._magMetaF32[0] = magHalf;
    this._magMetaF32[1] = pwnHalfXZ;
    this._magMetaF32[2] = 2.4;
    this._magMetaF32[3] = this.magBakedReady && this.pwnReady ? 1.0 : 0.0;
    this.device.queue.writeBuffer(this.magMetaUbo, 0, this._magMetaF32);
  }

  _encodePulsarPassOnly(encoder, state, cam, simTime, jitterX, jitterY, isProgressive, telemetry = null, options = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._encodeMagnetosphereAndPwn(encoder, state, simTime, telemetry, options);
    this._writePulsarUniforms(state, cam, simTime, jitterX, jitterY, isProgressive, telemetry);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(options?.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.pulsarPipeline && this.pulsarBindGroup && this.pulsarExtraBindGroup && sceneView) {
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
      pass.setPipeline(this.pulsarPipeline);
      pass.setBindGroup(0, this.pulsarBindGroup);
      pass.setBindGroup(1, this.pulsarExtraBindGroup);
      if (this.cursorProbe?.bindGroup) {
        pass.setBindGroup(2, this.cursorProbe.bindGroup);
      }
      pass.draw(3);
      pass.end();
    }
  }

  _encodePulsarAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, telemetry = null, options = {}) {
    this._encodePulsarPassOnly(encoder, state, cam, simTime, jitterX, jitterY, isProgressive, telemetry, options);
    if (!options?.disableProbe) {
      this.cursorProbe?.encodeReadback(encoder);
    }
    this.post.encodeTaa(encoder, this.width, this.height, blendFactor, isProgressive);
  }

  render(state, camMatrices, simTime = 0, options = {}) {
    if (this._disposed || this._deviceLost || !this.getAllShadersCompiled()) return false;

    const opts = options || {};
    const telemetry = opts.telemetry || null;
    let cam = null;

    return this._runStandardFrame({
      state,
      simTime,
      options: opts,
      prepare: () => {
        cam = extractCamVectors(camMatrices);
        const camMoved = this._didCameraMove(camMatrices, cam);
        const { spinPhaseChanged } = this._syncStateChangeTracking(state, opts);
        const motionFlag = typeof opts.isMotion === 'boolean' ? opts.isMotion : false;
        return {
          camMoved,
          isMotion: camMoved || motionFlag || (!state?.paused && spinPhaseChanged),
          isProgressive: Boolean(state?.paused && !camMoved && !motionFlag),
        };
      },
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodePulsarAndTaa(encoder, state, cam, simTime, jx, jy, blend, isProg, telemetry, opts),
      encodeProbeOnly: (encoder) => {
        this._encodePulsarPassOnly(encoder, state, cam, simTime, 0.0, 0.0, true, telemetry);
        return true;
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
        this._encodePulsarAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state?.paused), null, {
          disableProbe: true,
        }),
      { forceRender: camMoved }
    );
  }

  _disposeSimResources() {
    this.magVolTex?.destroy();
    this.pwnVolTex?.destroy();
    this.pwnParticlesBuf?.destroy();
    this.pwnSplatBuf?.destroy();
    this.pulsarUniformBuf?.destroy();
    this.magBakeUbo?.destroy();
    this.magMetaUbo?.destroy();
    this.pwnSimUbo?.destroy();
  }
}
