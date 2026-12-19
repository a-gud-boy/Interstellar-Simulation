/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR pipeline for the Wormhole Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Morris-Thorne / Ellis wormhole geodesic ray-tracer (WORMHOLE_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + subtle CA, vignette, film grain & sRGB composite
 */

import { WORMHOLE_WGSL } from '../shaders/wormhole.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';
import { createAdaptiveTilePass } from '../../../../shared/engine/adaptiveTilePass.js';
import {
  createPlaceholderSkyTexture,
  createProceduralSkyTextureA,
  createExoticNebulaTextureB,
} from '../../../../shared/assets/skyLoader.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function evalWormholeR(l, metricType, rho, a, M) {
  if (metricType === 1) {
    return Math.sqrt(rho * rho + l * l);
  }
  const absL = Math.abs(l);
  if (absL <= a) {
    return rho;
  }
  const x = (2.0 * (absL - a)) / (Math.PI * Math.max(M, 1e-6));
  return rho + M * (x * Math.atan(x) - 0.5 * Math.log(1.0 + x * x));
}

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this.whBindGroup = null;
    this.whOutBindGroup = null;

    // CPU-side uniform scratch views (192 bytes = 12 vec4 slots for WormholeUniforms)
    this._whBufData = new ArrayBuffer(192);
    this._whF32 = new Float32Array(this._whBufData);
    this._whI32 = new Int32Array(this._whBufData);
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

    // 2. Compile & validate all WGSL shader modules (single NOISE_BAKE_COMPUTE_WGSL compile via base helper)
    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modWormhole] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('wormhole', WORMHOLE_WGSL, true),
    ]);

    // 3. Explicit Bind Group Layouts & Pipelines
    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });
    if (modWormhole) {
      this._initDiagnosticsEarly();
      // Exact bindings 0..7 contract matching WORMHOLE_WGSL compute passes + group(1) output/worklist + group(2) cursorProbe
      this.whBgl = device.createBindGroupLayout({
        label: 'wormhole-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        ],
      });
      this.whOutBgl = device.createBindGroupLayout({
        label: 'wormhole-out-bgl',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
          },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        ],
      });
      const whPipeLayout = device.createPipelineLayout({
        label: 'wormhole-pipe-layout',
        bindGroupLayouts: [this.whBgl, this.whOutBgl, this.cursorProbe.bindGroupLayout],
      });
      this.whPrimaryPipeline = device.createComputePipeline({
        label: 'wormhole-primary-pipe',
        layout: whPipeLayout,
        compute: { module: modWormhole, entryPoint: 'cs_primary' },
      });
      this.whRefinePipeline = device.createComputePipeline({
        label: 'wormhole-refine-pipe',
        layout: whPipeLayout,
        compute: { module: modWormhole, entryPoint: 'cs_refine' },
      });
    }

    await this._initSharedPost({ opticsProfile: 'default', sceneStorage: true });

    this.adaptiveTiles = createAdaptiveTilePass(device);
    await this.adaptiveTiles.init((name, code, record) => this._compileModule(name, code, record));

    await this._popPipelineErrorScope();

    // 4. Physics Uniform Buffer
    this.whUniformBuf = device.createBuffer({
      label: 'wh-ubo',
      size: 192,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 5. Blue-Noise LUT + Universe A Procedural Sky + Universe B Exotic Nebula + 3D Volume Bake
    this._initCommonLutsAndDiagnostics({
      includeBlackbody: false,
      includeBlueNoise: true,
      includePlaceholderSky: false,
    });

    const mipGen = (t, w, h, m) => this.generateMipmaps(t, w, h, m);

    this.procSkyTexA = createPlaceholderSkyTexture(device, 'proc-sky-a-placeholder');
    this._procSkyBakedA = false;
    this.procSkyViewA = this.procSkyTexA.createView();
    this.skyTexA = this.procSkyTexA;
    this.skyViewA = this.procSkyViewA;

    const skyBRes = createExoticNebulaTextureB(device, mipGen, 2048, 1024);
    this.skyTexB = skyBRes?.texture || skyBRes;
    this.skyViewB = skyBRes?.view || this.skyTexB.createView();

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    await this._calibrateQueueBackpressure();

    this._rebuildWormholeBindGroup();
    this.resize(1.0);
  }

  _rebuildWormholeBindGroup() {
    if (!this.whBgl || !this.volumeNoiseView || !this.skyViewA || !this.procSkyViewA || !this.skyViewB) {
      return;
    }
    this.whBindGroup = this.device.createBindGroup({
      label: 'wormhole-bg',
      layout: this.whBgl,
      entries: [
        { binding: 0, resource: { buffer: this.whUniformBuf } },
        { binding: 1, resource: this.volumeNoiseView },
        { binding: 2, resource: this.sVolumeRepeat },
        { binding: 3, resource: this.skyViewA },
        { binding: 4, resource: this.procSkyViewA },
        { binding: 5, resource: this.skyViewB },
        { binding: 6, resource: this.sSkyAniso },
        { binding: 7, resource: this.blueNoiseView },
      ],
    });
  }

  _rebuildWormholeOutputBindGroup() {
    const sceneView = this.post?.getSceneView();
    const worklistBuf = this.adaptiveTiles?.tileWorklistBuffer;
    if (!this.whOutBgl || !sceneView || !worklistBuf) {
      this.whOutBindGroup = null;
      return;
    }
    this.whOutBindGroup = this.device.createBindGroup({
      label: 'wormhole-out-bg',
      layout: this.whOutBgl,
      entries: [
        { binding: 0, resource: sceneView },
        { binding: 1, resource: { buffer: worklistBuf } },
      ],
    });
  }

  _onResize() {
    this._rebuildWormholeOutputBindGroup();
  }

  /**
   * Swap in asynchronously loaded 4K real astronomical sky map for Universe A.
   */
  setSkyTexture(skyResult) {
    if (!skyResult) return;

    const { texture, width, height, isRealMap } = skyResult;
    if (isRealMap && texture) {
      if (this.skyTexA && this.skyTexA !== this.procSkyTexA && this.skyTexA !== texture) {
        this.skyTexA.destroy();
      }
      this.skyTexA = texture;
      this.skyViewA = texture.createView();
      this.skyMapLoaded = true;
      this.skyDimensions = [width || 4096, height || 2048];
      this._rebuildWormholeBindGroup();
      this.resetAccumulation(true);
    } else {
      if (texture && !this._procSkyBakedA) {
        const oldPlaceholder = this.procSkyTexA;
        this.procSkyTexA = texture;
        this.procSkyViewA = texture.createView();
        if (!this.skyMapLoaded) {
          this.skyTexA = texture;
          this.skyViewA = this.procSkyViewA;
        }
        this._procSkyBakedA = true;
        this._rebuildWormholeBindGroup();
        if (oldPlaceholder && oldPlaceholder !== texture && oldPlaceholder !== this.skyTexA) {
          oldPlaceholder.destroy();
        }
        this.resetAccumulation(true);
      } else if (texture && texture !== this.procSkyTexA && texture !== this.skyTexA) {
        texture.destroy();
      }
      this.skyMapLoaded = false;
    }
  }

  getDiagnostics() {
    return {
      computeRaymarch: true,
      sceneFormat: this.post?.sceneFormat || 'rgba16float',
      adaptiveTiles: this.adaptiveTiles?.getMetrics() || null,
    };
  }

  async readAdaptiveTileStats() {
    if (!this.adaptiveTiles) return null;
    return await this.adaptiveTiles.readFlaggedTileCount();
  }

  _writeWormholeUniforms(state, camData, simTime, jitterX, jitterY) {
    const f = this._whF32;
    const i = this._whI32;
    const basis = camData.basis;
    const n0 = camData.n0;
    const camL = Number.isFinite(camData.l) ? camData.l : 0.0;

    const metricType = (state.metricType | 0) === 1 ? 1 : 0;
    const rho = Math.max(
      0.25,
      Number.isFinite(Number(state.throatRadius)) ? Number(state.throatRadius) : 2.0
    );
    const throatLen = Math.max(
      0.0,
      Number.isFinite(Number(state.throatLength)) ? Number(state.throatLength) : 0.25
    );
    const lensingW = Math.max(
      0.05,
      Number.isFinite(Number(state.lensingWidth)) ? Number(state.lensingWidth) : 0.32
    );

    const rotA = state.skyRotationA || [0.4, 0.2];
    const rotB = state.skyRotationB || [1.1, -0.15];
    const rotAx = rotA[0] ?? 0.4;
    const rotAy = rotA[1] ?? 0.2;
    const rotBx = rotB[0] ?? 1.1;
    const rotBy = rotB[1] ?? -0.15;

    const tanHalfFov = Math.tan(clamp(camData.fovY, 0.1, 2.8) * 0.5);
    const camR = evalWormholeR(camL, metricType, rho, throatLen, lensingW);
    const escapeL = Math.max(Math.abs(camL) + 18.0, throatLen + 16.0 * Math.max(lensingW, 0.35) + 12.0, 6.0 * rho);

    // 1. resolution_time_frame
    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    // 2. jitter_fov_camL
    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = camData.fovY;
    f[7] = camL;

    // 3. camN0_tanHalfFov
    f[8] = n0[0];
    f[9] = n0[1];
    f[10] = n0[2];
    f[11] = tanHalfFov;

    // 4. camRight_rho
    f[12] = basis[0];
    f[13] = basis[1];
    f[14] = basis[2];
    f[15] = rho;

    // 5. camUp_throatLen
    f[16] = basis[3];
    f[17] = basis[4];
    f[18] = basis[5];
    f[19] = throatLen;

    // 6. camForward_lensingW
    f[20] = basis[6];
    f[21] = basis[7];
    f[22] = basis[8];
    f[23] = lensingW;

    // 7. matter_skyParams
    f[24] = state.throatGlow ?? 0.22;
    f[25] = state.dustDensity ?? 0.35;
    f[26] = state.swirlSpeed ?? 0.85;
    f[27] = state.skyIntensityA ?? 1.0;

    // 8. skyB_rotA_rotBx
    f[28] = state.skyIntensityB ?? 1.15;
    f[29] = rotAx;
    f[30] = rotAy;
    f[31] = rotBx;

    // 9. rotBy_camR_escapeL_pad
    f[32] = rotBy;
    f[33] = camR;
    f[34] = escapeL;
    f[35] = 0.0;

    // 10. modes (vec4i)
    i[36] = this.frameIndex | 0;
    i[37] = metricType;
    i[38] = state.quality | 0;
    i[39] = state.planetVisible | 0;

    // 11. skyTrigA
    f[40] = Math.cos(rotAx);
    f[41] = Math.sin(rotAx);
    f[42] = Math.cos(rotAy);
    f[43] = Math.sin(rotAy);

    // 12. skyTrigB
    f[44] = Math.cos(rotBx);
    f[45] = Math.sin(rotBx);
    f[46] = Math.cos(rotBy);
    f[47] = Math.sin(rotBy);

    this.device.queue.writeBuffer(this.whUniformBuf, 0, this._whBufData);
  }

  _encodeWormholeAndTaa(encoder, state, camData, simTime, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    this._writeWormholeUniforms(state, camData, simTime, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const w = Math.max(1, this.width | 0);
    const h = Math.max(1, this.height | 0);
    if (
      this.whPrimaryPipeline &&
      this.whRefinePipeline &&
      this.whBindGroup &&
      this.whOutBindGroup &&
      this.cursorProbe &&
      this.adaptiveTiles?.dispatchArgsBuffer
    ) {
      const wgX = Math.ceil(w / 8);
      const wgY = Math.ceil(h / 8);

      // Focus live 4x RGSS tile refinement tightly on portal-rim/Einstein-ring discontinuities;
      // skip cs_refine during 128x paused progressive accumulation (Halton AA already supersamples)
      // and during probe-only cursor updates.
      const runRefine = !isProgressive && !opts.probeOnly;
      if (runRefine) {
        if ((state?.quality | 0) >= 2) {
          this.adaptiveTiles.setThresholds(0.42, 0.64, 0.28);
        } else {
          this.adaptiveTiles.setThresholds(0.72, 0.84, 0.50);
        }
      }

      const tsPrimary = this.profiler?.timestampWritesFor('raymarch');
      const primaryPass = encoder.beginComputePass({
        label: 'wormhole-primary',
        ...(tsPrimary ? { timestampWrites: tsPrimary } : {}),
      });
      primaryPass.setPipeline(this.whPrimaryPipeline);
      primaryPass.setBindGroup(0, this.whBindGroup);
      primaryPass.setBindGroup(1, this.whOutBindGroup);
      primaryPass.setBindGroup(2, this.cursorProbe.bindGroup);
      primaryPass.dispatchWorkgroups(wgX, wgY, 1);
      primaryPass.end();

      if (runRefine) {
        const tsClassify = this.profiler?.timestampWritesFor('raymarch');
        this.adaptiveTiles.encodeClassify(encoder, { timestampWrites: tsClassify });

        const tsRefine = this.profiler?.timestampWritesFor('raymarch');
        const refinePass = encoder.beginComputePass({
          label: 'wormhole-refine',
          ...(tsRefine ? { timestampWrites: tsRefine } : {}),
        });
        refinePass.setPipeline(this.whRefinePipeline);
        refinePass.setBindGroup(0, this.whBindGroup);
        refinePass.setBindGroup(1, this.whOutBindGroup);
        refinePass.setBindGroup(2, this.cursorProbe.bindGroup);
        refinePass.dispatchWorkgroupsIndirect(this.adaptiveTiles.dispatchArgsBuffer, 0);
        refinePass.end();
      }

      if (!opts.disableProbe) {
        this.cursorProbe.encodeReadback(encoder);
      }
    }

    if (!opts.probeOnly) {
      this.post.encodeTaa(encoder, this.width, this.height, blendFactor, isProgressive);
    }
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
        this._encodeWormholeAndTaa(encoder, state, camData, simTime, jx, jy, blend, isProg),
      encodeProbeOnly: (encoder) => {
        this._encodeWormholeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 0.0, true, { probeOnly: true });
        return false;
      },
    });
  }

  async capturePNG(state, camData, simTime) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }
    this.resize(state.resolutionScale);
    return this._captureOffscreenPNG(state, simTime, (encoder) =>
      this._encodeWormholeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
        disableProbe: true,
      })
    );
  }

  _disposeSimResources() {
    if (this.skyTexA && this.skyTexA !== this.procSkyTexA) {
      this.skyTexA.destroy();
    }
    this.procSkyTexA?.destroy();
    this.skyTexB?.destroy();
    this.whUniformBuf?.destroy();
  }
}
