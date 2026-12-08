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

import { SUPERNOVA_WGSL } from '../shaders/supernova.wgsl.js';
import { SUPERNOVA_BAKE_WGSL } from '../shaders/supernova_bake.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { evalSedovTaylor, evalSupernovaCentralTempK } from './Physics.js';

const REMNANT_LUT_SIZE = 80;
const REMNANT_LUT_HALF_EXTENT_NORM = 1.50;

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

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.remnantLutBaked = false;
    this.remnantBakeCount = 0;
    this._prevCamSig = null;

    this.supernovaBindGroup = null;
    this.supernovaExtraBindGroup = null;

    // Locked 176 bytes = 11 vec4<f32> slots for SupernovaUniforms
    this._supernovaBufData = new ArrayBuffer(176);
    this._supernovaF32 = new Float32Array(this._supernovaBufData);

    // 64 bytes = 4 vec4<f32> slots for SupernovaBakeUniforms
    this._bakeBufData = new ArrayBuffer(64);
    this._bakeF32 = new Float32Array(this._bakeBufData);
    this._prevRemnantBakeSig = null;
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modSupernova, modSupernovaBake] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('supernova', SUPERNOVA_WGSL, true),
      this._compileModule('supernovaBake', SUPERNOVA_BAKE_WGSL, true),
    ]);

    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });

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
      this._initDiagnosticsEarly();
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

    await this._initSharedPost({ opticsProfile: 'default' });
    await this._popPipelineErrorScope();

    const makeUbo = (label, byteLength) =>
      device.createBuffer({
        label,
        size: byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

    this.supernovaUniformBuf = makeUbo('supernova-ubo', 176);
    this.remnantBakeUniformBuf = makeUbo('supernova-remnant-bake-ubo', 64);

    this._initCommonLutsAndDiagnostics();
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

    await this._calibrateQueueBackpressure();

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

  _onSkyTextureUpdated() {
    this._rebuildSupernovaBindGroup();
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
    f[39] = Number.isFinite(st.expansionVelocityKms) ? st.expansionVelocityKms : 0.0;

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

  render(state, camMatrices, simTime = 0, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;
    const cam = extractCamVectors(camMatrices);
    const camMoved = this._didCameraMove(camMatrices, cam);
    return this._runStandardFrame({
      state,
      camMoved,
      isMotion: camMoved,
      simTime,
      options,
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodeSupernovaAndTaa(encoder, state, cam, simTime, jx, jy, blend, isProg),
      encodeProbeOnly: (encoder) => {
        this._encodeSupernovaAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true);
        return false;
      },
    });
  }

  async capturePNG(state, camMatrices, simTime = 0) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }
    this.resize(state.resolutionScale);
    const cam = extractCamVectors(camMatrices);
    return this._captureOffscreenPNG(state, simTime, (encoder) =>
      this._encodeSupernovaAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
        disableProbe: true,
      })
    );
  }

  _disposeSimResources() {
    this.remnantLutTex?.destroy();
    this.remnantBakeUniformBuf?.destroy();
    this.supernovaUniformBuf?.destroy();
  }
}
