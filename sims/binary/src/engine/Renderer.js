/**
 * Renderer.js — WebGPU rgba16float/rg11b10ufloat multi-pass HDR rendering pipeline
 * for Binary Black Hole Inspiral & Gravitational Wave Lensing Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Per-frame 384x384 rgba16float Compute Shader co-rotating tidal hydrodynamics (TIDAL_FIELD_COMPUTE_WGSL)
 *  - Pass 1: Brill-Lindquist + 1PN GM + Cartesian TT GW geodesic ray-tracer (BINARY_BH_WGSL)
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { TIDAL_FIELD_COMPUTE_WGSL } from '../shaders/tidal.wgsl.js';
import { BINARY_BH_WGSL } from '../shaders/binary.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { computeBinaryState } from './Physics.js';

const TIDAL_SIZE = 384;

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.tidalComputed = false;
    this.tidalReadIdx = 0;
    this.tidalWriteIdx = 1;
    this._tidalReset = true;
    this._lastTidalSig = null;
    this._tidalSigStore = new Float64Array(5);
    this._fallbackBinOpts = {
      out: { c1: [0, 0, 0], c2: [0, 0, 0], v1: [0, 0, 0], v2: [0, 0, 0] },
    };

    this.tidalBindGroups = [null, null];
    this.binBindGroups = [null, null];

    // 288 bytes = 18 vec4 slots for BinaryUniforms; 64 bytes = 4 vec4 slots for TidalUniforms
    this._binBufData = new ArrayBuffer(288);
    this._binF32 = new Float32Array(this._binBufData);
    this._binI32 = new Int32Array(this._binBufData);
    this._tidalF32 = new Float32Array(16);
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modTidal, modBinary] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('tidal', TIDAL_FIELD_COMPUTE_WGSL, true),
      this._compileModule('binary', BINARY_BH_WGSL, true),
    ]);

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });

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

    if (modBinary) {
      this._initDiagnosticsEarly();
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

    await this._initSharedPost({ opticsProfile: 'default' });
    await this._popPipelineErrorScope();

    const makeUbo = (label, byteLength) =>
      device.createBuffer({
        label,
        size: byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.binUniformBuf = makeUbo('binary-ubo', 288);
    this.tidalUniformBuf = makeUbo('tidal-ubo', 64);

    this._initCommonLutsAndDiagnostics();
    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    this._createTidalTextures();
    await this._calibrateQueueBackpressure();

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

  _onSkyTextureUpdated() {
    this._rebuildBinaryBindGroups();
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

  resetTidalField() {
    this._tidalReset = true;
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

  render(state, camData, simTime, binState = null, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;

    const activeBin =
      binState ||
      computeBinaryState(
        state,
        ((Number(state?.initialPhaseDeg) || 0) * Math.PI) / 180.0 + simTime * 0.25,
        this._fallbackBinOpts
      );
    this._lastBinState = activeBin;
    const fieldHalfSize = Math.max(Math.max(state.diskOuterRadius, activeBin.rCavity + 4.0) * 1.15, activeBin.d * 3.8);
    const dtSec = Math.max(0.0, Math.min(0.05, Number(options.dt ?? 0.016)));

    return this._runStandardFrame({
      state,
      camMoved: Boolean(camData.moved),
      isMotion: Boolean(camData.moved),
      simTime,
      options,
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) => {
        this._encodeTidalIfNeeded(encoder, state, activeBin, fieldHalfSize, simTime, isProg ? 0.0 : dtSec, isProg);
        this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, jx, jy, blend, isProg);
      },
      encodeProbeOnly: (encoder) => {
        this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, 0.0, 0.0, 0.0, true);
        return false;
      },
    });
  }

  async capturePNG(state, camData, simTime, binState = null) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state.resolutionScale);
    const activeBin =
      binState ||
      this._lastBinState ||
      computeBinaryState(
        state,
        ((Number(state?.initialPhaseDeg) || 0) * Math.PI) / 180.0 + simTime * 0.25,
        this._fallbackBinOpts
      );
    const fieldHalfSize = Math.max(Math.max(state.diskOuterRadius, activeBin.rCavity + 4.0) * 1.15, activeBin.d * 3.8);

    return this._captureOffscreenPNG(state, simTime, (encoder) => {
      this._encodeTidalIfNeeded(encoder, state, activeBin, fieldHalfSize, simTime, 0.0, true);
      this._encodeBinaryAndTaa(encoder, state, camData, simTime, activeBin, fieldHalfSize, 0.0, 0.0, 1.0, Boolean(state.paused), {
        disableProbe: true,
      });
    });
  }

  _disposeSimResources() {
    this.tidalTexA?.destroy();
    this.tidalTexB?.destroy();
    this.binUniformBuf?.destroy();
    this.tidalUniformBuf?.destroy();
  }
}
