/**
 * Renderer.js — WebGPU rgba16float multi-pass HDR rendering pipeline for Gargantua:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Relativistic Kerr geodesic ray-tracer (BLACKHOLE_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + subtle CA, vignette, film grain & sRGB composite
 */

import { BLACKHOLE_WGSL } from '../shaders/blackhole.wgsl.js';
import { BLACKHOLE_DISK_SIM_WGSL } from '../shaders/blackhole_disk_sim.wgsl.js';
import { writeBlackholeFrameConstants, computeKerrHorizon, computeKerrISCO } from './Physics.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { createAdaptiveTilePass, ADAPTIVE_TILE_SIZE } from '../../../../shared/engine/adaptiveTilePass.js';

const MRI_RAD_SIZE = 96;
const MRI_VERT_SIZE = 24;
const MRI_PHI_SIZE = 96;

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.bhBindGroup = null;
    this.bhGroup2BindGroups = [null, null];
    this.mriReadIdx = 0;
    this.mriReady = false;
    this._mriNeedsInit = true;
    this._mriSimTime = 0;
    this._lastMriSpin = null;
    this._lastMriOuter = null;

    // CPU-side uniform scratch views (304 bytes = 19 vec4 slots for BlackholeUniforms)
    this._bhBufData = new ArrayBuffer(304);
    this._bhF32 = new Float32Array(this._bhBufData);
    this._bhI32 = new Int32Array(this._bhBufData);
    this._diskSimF32 = new Float32Array(12);
  }

  /**
   * Asynchronously initializes WebGPU adapter/device, compiles all WGSL shaders & pipelines,
   * bakes the 128^3 3D volumetric noise texture on GPU compute, and prepares HDR render targets.
   * @param {HTMLCanvasElement} canvas
   * @param {{ onDeviceLost?: (info: GPUDeviceLostInfo) => void }} [options]
   * @returns {Promise<Renderer>}
   */
  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    // 1. Samplers
    this._initCommonSamplers();
    this.sDiskWrap = device.createSampler({
      label: 'mri-disk-wrap',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'repeat',
    });

    // 2. Compile & validate all WGSL shader modules
    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modBlackhole, modDiskSim] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('blackhole', BLACKHOLE_WGSL, true),
      this._compileModule('blackholeDiskSim', BLACKHOLE_DISK_SIM_WGSL, true),
    ]);

    // 3. Common noise/mipmap + explicit Bind Group Layouts & Pipelines
    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    if (!this.noisePipeline) {
      this.volumeBaked = false;
    }
    this._initDiagnosticsEarly();

    if (modBlackhole) {
      this.bhBgl = device.createBindGroupLayout({
        label: 'blackhole-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        ],
      });
      this.bhGroup2Bgl = device.createBindGroupLayout({
        label: 'blackhole-group2-bgl',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            texture: { sampleType: 'float', viewDimension: '3d' },
          },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        ],
      });
      const bhPipeLayout = device.createPipelineLayout({
        bindGroupLayouts: [this.bhBgl, this.cursorProbe.bindGroupLayout, this.bhGroup2Bgl],
      });
      this.bhPrimaryPipe = device.createComputePipeline({
        label: 'blackhole-primary-pipe',
        layout: bhPipeLayout,
        compute: { module: modBlackhole, entryPoint: 'cs_primary' },
      });
      this.bhRefinePipe = device.createComputePipeline({
        label: 'blackhole-refine-pipe',
        layout: bhPipeLayout,
        compute: { module: modBlackhole, entryPoint: 'cs_refine' },
      });
    }

    if (modDiskSim) {
      this.diskSimBgl = device.createBindGroupLayout({
        label: 'bh-disk-sim-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          {
            binding: 5,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      const simLayout = device.createPipelineLayout({ bindGroupLayouts: [this.diskSimBgl] });
      this.diskInitPipe = device.createComputePipeline({
        label: 'bh-disk-init-pipe',
        layout: simLayout,
        compute: { module: modDiskSim, entryPoint: 'cs_init' },
      });
      this.diskStepPipe = device.createComputePipeline({
        label: 'bh-disk-step-pipe',
        layout: simLayout,
        compute: { module: modDiskSim, entryPoint: 'cs_step' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'default', sceneStorage: true });

    this.adaptiveTiles = createAdaptiveTilePass(device);
    await this.adaptiveTiles.init((name, code, record) => this._compileModule(name, code, record));

    await this._popPipelineErrorScope();

    // 4. Physics & MRI Disk Simulation Uniform Buffers
    this.bhUniformBuf = device.createBuffer({
      label: 'bh-ubo',
      size: 304,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.diskSimUbo = device.createBuffer({
      label: 'bh-disk-sim-ubo',
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 5. Static Physical LUTs + Procedural Sky + 3D Compute Volume Bake + MRI Disk 3D Ping-Pong
    this._initCommonLutsAndDiagnostics();
    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    this._initMriDiskTextures();
    this._bootstrapMriDisk();

    await this._calibrateQueueBackpressure();

    this._rebuildBlackholeBindGroup();
    this.resize(1.0);
  }

  _rebuildBlackholeBindGroup() {
    if (!this.bhBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) return;
    this.bhBindGroup = this.device.createBindGroup({
      label: 'blackhole-bg',
      layout: this.bhBgl,
      entries: [
        { binding: 0, resource: { buffer: this.bhUniformBuf } },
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

  _onResize() {
    this._rebuildBlackholeGroup2BindGroups();
  }

  _onSkyTextureUpdated() {
    this._rebuildBlackholeBindGroup();
  }

  _initMriDiskTextures() {
    const device = this.device;
    const makeMriTex = (label) =>
      device.createTexture({
        label,
        size: [MRI_RAD_SIZE, MRI_VERT_SIZE, MRI_PHI_SIZE],
        dimension: '3d',
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });

    this.mriDiskTex = [makeMriTex('mri-disk-a'), makeMriTex('mri-disk-b')];
    this.mriDiskViews = [this.mriDiskTex[0].createView(), this.mriDiskTex[1].createView()];

    if (this.diskSimBgl && this.volumeNoiseView) {
      this.diskSimBgs = [0, 1].map((readIdx) =>
        device.createBindGroup({
          label: `bh-disk-sim-bg-${readIdx}`,
          layout: this.diskSimBgl,
          entries: [
            { binding: 0, resource: { buffer: this.diskSimUbo } },
            { binding: 1, resource: this.mriDiskViews[readIdx] },
            { binding: 2, resource: this.sDiskWrap },
            { binding: 3, resource: this.volumeNoiseView },
            { binding: 4, resource: this.sVolumeRepeat },
            { binding: 5, resource: this.mriDiskViews[readIdx ^ 1] },
          ],
        })
      );
    }
  }

  _writeMriSimUniforms(spin, rOuter, turbulence, orbitSpeed, diskDensity, dt, simTime, resetFlag) {
    const f = this._diskSimF32;
    const a = Math.max(0.0, Math.min(0.998, Number.isFinite(Number(spin)) ? Number(spin) : 0.998));
    const rPlus = computeKerrHorizon(a);
    const rIsco = computeKerrISCO(a);
    f[0] = a;
    f[1] = rPlus;
    f[2] = rIsco;
    f[3] = Math.max(rPlus + 4.0, Number(rOuter) || 19.5);
    f[4] = Number(turbulence) || 1.1;
    f[5] = Number(orbitSpeed) || 0.9;
    f[6] = dt;
    f[7] = simTime;
    f[8] = Number(diskDensity) || 1.15;
    f[9] = resetFlag ? 1.0 : 0.0;
    f[10] = 0.0;
    f[11] = 0.0;
    this.device.queue.writeBuffer(this.diskSimUbo, 0, f);
  }

  _bootstrapMriDisk() {
    if (!this.diskInitPipe || !this.diskSimBgs) return;
    this._writeMriSimUniforms(0.998, 19.5, 1.1, 0.9, 1.15, 0.016, 0.0, true);
    const encoder = this.device.createCommandEncoder({ label: 'bh-mri-init' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.diskInitPipe);
    pass.setBindGroup(0, this.diskSimBgs[0]);
    pass.dispatchWorkgroups(Math.ceil(MRI_RAD_SIZE / 4), Math.ceil(MRI_VERT_SIZE / 4), Math.ceil(MRI_PHI_SIZE / 4));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.mriReadIdx = 1;
    this.mriReady = true;
    this._mriNeedsInit = false;
    this._lastMriSpin = 0.998;
    this._lastMriOuter = 19.5;
  }

  _rebuildBlackholeGroup2BindGroups() {
    const sceneView = this.post?.getSceneView();
    const worklistBuf = this.adaptiveTiles?.tileWorklistBuffer;
    if (!this.bhGroup2Bgl || !sceneView || !worklistBuf || !this.mriDiskViews) {
      this.bhGroup2BindGroups = [null, null];
      return;
    }
    this.bhGroup2BindGroups = [0, 1].map((idx) =>
      this.device.createBindGroup({
        label: `bh-group2-bg-${idx}`,
        layout: this.bhGroup2Bgl,
        entries: [
          { binding: 0, resource: sceneView },
          { binding: 1, resource: { buffer: worklistBuf } },
          { binding: 2, resource: this.mriDiskViews[idx] },
          { binding: 3, resource: this.sDiskWrap },
        ],
      })
    );
  }

  getDiagnostics() {
    return {
      computeRaymarch: true,
      mriDiskReady: this.mriReady,
      sceneFormat: this.post?.sceneFormat || 'rgba16float',
      adaptiveTiles: this.adaptiveTiles?.getMetrics() || null,
    };
  }

  async readAdaptiveTileStats() {
    if (!this.adaptiveTiles) return null;
    return await this.adaptiveTiles.readFlaggedTileCount();
  }

  _writeBlackholeUniforms(state, camData, simTime, jitterX, jitterY) {
    const f = this._bhF32;
    const i = this._bhI32;
    const basis = camData.basis;
    const skyRot = state.skyRotation || [0.45, 0.24];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = camData.fovY;
    f[7] = state.spin;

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
    f[27] = state.orbitSpeed;

    f[28] = state.jetIntensity;
    f[29] = state.skyIntensity;
    f[30] = skyRot[0] || 0;
    f[31] = skyRot[1] || 0;

    i[32] = this.frameIndex | 0;
    i[33] = state.skyMode | 0;
    i[34] = state.quality | 0;
    i[35] = Number(state.polarizationMode ?? 0) | 0;

    // Precompute frame-invariant ZAMO tetrad, Kerr constants & disk flow offsets once per frame on CPU
    writeBlackholeFrameConstants(f, 36, state, camData, simTime);

    this.device.queue.writeBuffer(this.bhUniformBuf, 0, this._bhBufData);
  }

  _stepMriDiskIfNeeded(encoder, state, simTime, options = {}) {
    if (!this.diskInitPipe || !this.diskStepPipe || !this.diskSimBgs || options?.disableMriStep) return;
    const diskDensity = Number(state?.diskDensity ?? 1.15);
    if (diskDensity <= 0.001) return;
    const spin = Number(state?.spin ?? 0.998);
    const rOuter = Number(state?.diskOuterRadius ?? 19.5);
    const paramChanged =
      this._mriNeedsInit ||
      this._lastMriSpin === null ||
      Math.abs(spin - this._lastMriSpin) > 0.02 ||
      Math.abs(rOuter - this._lastMriOuter) > 0.25;

    const rawDt = Number(options?.dt);
    const frameDt = Number.isFinite(rawDt) ? Math.min(0.05, Math.max(0.001, rawDt)) : 0.016;
    if (paramChanged) {
      this._writeMriSimUniforms(spin, rOuter, state?.turbulence, state?.orbitSpeed, diskDensity, frameDt, simTime, true);
      const tsMri = this.profiler?.computeTimestampWritesFor?.('raymarch');
      const pass = encoder.beginComputePass({
        label: 'bh-mri-reinit',
        ...(tsMri ? { timestampWrites: tsMri } : {}),
      });
      pass.setPipeline(this.diskInitPipe);
      pass.setBindGroup(0, this.diskSimBgs[this.mriReadIdx]);
      pass.dispatchWorkgroups(Math.ceil(MRI_RAD_SIZE / 4), Math.ceil(MRI_VERT_SIZE / 4), Math.ceil(MRI_PHI_SIZE / 4));
      pass.end();
      this.mriReadIdx ^= 1;
      this._mriNeedsInit = false;
      this._lastMriSpin = spin;
      this._lastMriOuter = rOuter;
      return;
    }

    if (!state?.paused) {
      this._writeMriSimUniforms(spin, rOuter, state?.turbulence, state?.orbitSpeed, diskDensity, frameDt, simTime, false);
      const tsMri = this.profiler?.computeTimestampWritesFor?.('raymarch');
      const pass = encoder.beginComputePass({
        label: 'bh-mri-step',
        ...(tsMri ? { timestampWrites: tsMri } : {}),
      });
      pass.setPipeline(this.diskStepPipe);
      pass.setBindGroup(0, this.diskSimBgs[this.mriReadIdx]);
      pass.dispatchWorkgroups(Math.ceil(MRI_RAD_SIZE / 4), Math.ceil(MRI_VERT_SIZE / 4), Math.ceil(MRI_PHI_SIZE / 4));
      pass.end();
      this.mriReadIdx ^= 1;
    }
  }

  _encodeBlackholePassOnly(encoder, state, camData, simTime, jitterX, jitterY, options = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._stepMriDiskIfNeeded(encoder, state, simTime, options);
    this._writeBlackholeUniforms(state, camData, simTime, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(options?.disableProbe),
    });

    const sceneView = this.post?.getSceneView();
    const g2Bg = this.bhGroup2BindGroups?.[this.mriReadIdx];
    if (this.bhPrimaryPipe && this.bhRefinePipe && this.bhBindGroup && g2Bg && sceneView) {
      // During 128-sample paused progressive accumulation, Halton(2,3) temporal supersampling
      // already antialiases every pixel, so skip redundant 4x cs_refine spatial supersampling.
      // In live mode, keep 4x RGSS tightly focused on razor-thin photon-ring / shadow edges.
      const runRefine = !options?.isProgressive && !options?.probeOnly;
      if (runRefine) {
        if ((state?.quality | 0) >= 2) {
          this.adaptiveTiles?.setThresholds(0.42, 0.64, 0.28);
        } else {
          this.adaptiveTiles?.setThresholds(0.88, 0.84, 0.72);
        }
      }

      const wgX = Math.max(1, Math.ceil(this.width / ADAPTIVE_TILE_SIZE));
      const wgY = Math.max(1, Math.ceil(this.height / ADAPTIVE_TILE_SIZE));

      const tsPrim = this.profiler?.computeTimestampWritesFor?.('raymarch');
      const primPass = encoder.beginComputePass({
        label: 'blackhole-primary',
        ...(tsPrim ? { timestampWrites: tsPrim } : {}),
      });
      primPass.setPipeline(this.bhPrimaryPipe);
      primPass.setBindGroup(0, this.bhBindGroup);
      primPass.setBindGroup(1, this.cursorProbe.bindGroup);
      primPass.setBindGroup(2, g2Bg);
      primPass.dispatchWorkgroups(wgX, wgY, 1);
      primPass.end();

      if (runRefine) {
        const tsClassify = this.profiler?.computeTimestampWritesFor?.('raymarch');
        this.adaptiveTiles?.encodeClassify(encoder, tsClassify ? { timestampWrites: tsClassify } : {});

        if (this.adaptiveTiles?.dispatchArgsBuffer) {
          const tsRef = this.profiler?.computeTimestampWritesFor?.('raymarch');
          const refPass = encoder.beginComputePass({
            label: 'blackhole-refine',
            ...(tsRef ? { timestampWrites: tsRef } : {}),
          });
          refPass.setPipeline(this.bhRefinePipe);
          refPass.setBindGroup(0, this.bhBindGroup);
          refPass.setBindGroup(1, this.cursorProbe.bindGroup);
          refPass.setBindGroup(2, g2Bg);
          refPass.dispatchWorkgroupsIndirect(this.adaptiveTiles.dispatchArgsBuffer, 0);
          refPass.end();
        }
      }
    }
  }

  _encodeBlackholeAndTaa(encoder, state, camData, simTime, jitterX, jitterY, blendFactor, isProgressive, options = {}) {
    this._encodeBlackholePassOnly(encoder, state, camData, simTime, jitterX, jitterY, {
      ...options,
      isProgressive,
    });
    if (!options?.disableProbe) {
      this.cursorProbe?.encodeReadback(encoder);
    }
    this.post.encodeTaa(encoder, this.width, this.height, blendFactor, isProgressive);
  }

  render(state, camData, simTime, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;
    return this._runStandardFrame({
      state,
      camMoved: Boolean(camData.moved),
      isMotion: Boolean(camData.moved),
      simTime,
      options,
      encodeSceneAndTaa: (encoder, jx, jy, blend, isProg) =>
        this._encodeBlackholeAndTaa(encoder, state, camData, simTime, jx, jy, blend, isProg, options),
      encodeProbeOnly: (encoder) => {
        this._encodeBlackholePassOnly(encoder, state, camData, simTime, 0.0, 0.0, {
          probeOnly: true,
          disableMriStep: true,
        });
        return true;
      },
    });
  }

  async capturePNG(state, camData, simTime) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }
    this.resize(state.resolutionScale);
    return this._captureOffscreenPNG(state, simTime, (encoder) =>
      this._encodeBlackholeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
        disableProbe: true,
      })
    );
  }

  _disposeSimResources() {
    this.mriDiskTex?.[0]?.destroy();
    this.mriDiskTex?.[1]?.destroy();
    this.bhUniformBuf?.destroy();
    this.diskSimUbo?.destroy();
  }
}
