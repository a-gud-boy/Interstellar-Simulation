/**
 * Renderer.js — WebGPU rg11b10ufloat/rgba16float multi-pass HDR rendering pipeline
 * for Alcubierre Warp Drive Simulator:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: ADM Warp Drive geodesic ray-tracer (WARP_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + CA, vignette, film grain & sRGB composite
 */

import { WARP_WGSL } from '../shaders/warp.wgsl.js';
import { WARP_METRIC_BAKE_WGSL } from '../shaders/warp_metric_bake.wgsl.js';
import { WARP_ENERGY_REDUCE_WGSL } from '../shaders/warp_energy_reduce.wgsl.js';
import { BaseWebGPURenderer } from '../../../../shared/engine/BaseWebGPURenderer.js';

const METRIC_GRID_SIZE = 96;
const REDUCE_PARTIALS_COUNT = 216;

function extractCamVectors(camMatrices) {
  const pos = camMatrices?.pos || [0, 0, -11.8];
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
  forward = forward || [0, 0, 1];
  const fovY = Number.isFinite(camMatrices?.fovY) ? camMatrices.fovY : (48 * Math.PI) / 180;
  const cameraMode = camMatrices?.cameraMode;
  const frameBlend = Number.isFinite(camMatrices?.frameBlend)
    ? camMatrices.frameBlend
    : ((cameraMode | 0) === 1 ? 1.0 : 0.0);
  return { pos, right, up, forward, fovY, cameraMode, frameBlend };
}

export class Renderer extends BaseWebGPURenderer {
  constructor(ctx) {
    super(ctx);

    this._prevCamSig = null;

    this.warpBindGroup = null;
    this._lastMetricSig = null;
    this._lastVolExtent = 7.5;
    this._lastSliceOverlay = -1;
    this._energyIntegral = null;
    this._reduceStaging = [];
    this._reduceWriteIdx = 0;
    this._pendingReduceDirty = false;

    // Locked 144 bytes = 9 vec4<f32> slots for WarpUniforms
    this._warpBufData = new ArrayBuffer(144);
    this._warpF32 = new Float32Array(this._warpBufData);
    this._bakeBufData = new Float32Array(8);
    this._volMetaData = new Float32Array(8);
  }

  static async create(canvas, options = {}) {
    return BaseWebGPURenderer.bootstrapWebGPU(canvas, Renderer, options);
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    this._initCommonSamplers();

    device.pushErrorScope('validation');
    const [[modNoise, modMipmap], modWarp, modMetricBake, modEnergyReduce] = await Promise.all([
      this._compileBaseCommonShaders(),
      this._compileModule('warp', WARP_WGSL, true),
      this._compileModule('warpMetricBake', WARP_METRIC_BAKE_WGSL, true),
      this._compileModule('warpEnergyReduce', WARP_ENERGY_REDUCE_WGSL, true),
    ]);

    this._initDiagnosticsEarly();
    this._initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake: true });

    if (modWarp) {
      this.warpBgl = device.createBindGroupLayout({
        label: 'warp-bgl',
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
      this.warpVolBgl = device.createBindGroupLayout({
        label: 'warp-vol-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.warpPipeline = device.createRenderPipeline({
        label: 'warp-pipe',
        layout: device.createPipelineLayout({
          bindGroupLayouts: [this.warpBgl, this.warpVolBgl, this.cursorProbe.bindGroupLayout],
        }),
        vertex: { module: modWarp, entryPoint: 'vs_main' },
        fragment: {
          module: modWarp,
          entryPoint: 'fs_main',
          targets: [{ format: this.hdrFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    if (modMetricBake) {
      this.warpBakeBgl = device.createBindGroupLayout({
        label: 'warp-bake-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          {
            binding: 1,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' },
          },
        ],
      });
      this.warpBakePipeline = device.createComputePipeline({
        label: 'warp-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.warpBakeBgl] }),
        compute: { module: modMetricBake, entryPoint: 'cs_bake' },
      });
    }

    if (modEnergyReduce) {
      this.warpReduceBgl = device.createBindGroupLayout({
        label: 'warp-reduce-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '3d' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const reduceLayout = device.createPipelineLayout({ bindGroupLayouts: [this.warpReduceBgl] });
      this.warpReduceTilesPipeline = device.createComputePipeline({
        label: 'warp-reduce-tiles-pipe',
        layout: reduceLayout,
        compute: { module: modEnergyReduce, entryPoint: 'cs_reduce_tiles' },
      });
      this.warpReduceFinalPipeline = device.createComputePipeline({
        label: 'warp-reduce-final-pipe',
        layout: reduceLayout,
        compute: { module: modEnergyReduce, entryPoint: 'cs_reduce_final' },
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

    this.warpUniformBuf = makeUbo('warp-ubo', 144);
    this._bakeUbo = makeUbo('warp-bake-ubo', 32);
    this._volMetaBuf = makeUbo('warp-vol-meta-ubo', 32);

    this.shiftVolTex = device.createTexture({
      label: 'warp-shift-vol-3d',
      size: [METRIC_GRID_SIZE, METRIC_GRID_SIZE, METRIC_GRID_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shiftVolView = this.shiftVolTex.createView();

    this.energyVolTex = device.createTexture({
      label: 'warp-energy-vol-3d',
      size: [METRIC_GRID_SIZE, METRIC_GRID_SIZE, METRIC_GRID_SIZE],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.energyVolView = this.energyVolTex.createView();

    this._reducePartialsBuf = device.createBuffer({
      label: 'warp-reduce-partials',
      size: REDUCE_PARTIALS_COUNT * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this._reduceResultBuf = device.createBuffer({
      label: 'warp-reduce-result',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this._reduceStaging = [0, 1].map((idx) => ({
      buf: device.createBuffer({
        label: `warp-reduce-staging-${idx}`,
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      mapping: false,
      pendingCopy: false,
    }));

    if (this.warpVolBgl) {
      this.warpVolBg = device.createBindGroup({
        label: 'warp-vol-bg',
        layout: this.warpVolBgl,
        entries: [
          { binding: 0, resource: { buffer: this._volMetaBuf } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
          { binding: 3, resource: this.sLinearClamp },
        ],
      });
    }
    if (this.warpBakeBgl) {
      this.warpBakeBg = device.createBindGroup({
        label: 'warp-bake-bg',
        layout: this.warpBakeBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bakeUbo } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
        ],
      });
    }
    if (this.warpReduceBgl) {
      this.warpReduceBg = device.createBindGroup({
        label: 'warp-reduce-bg',
        layout: this.warpReduceBgl,
        entries: [
          { binding: 0, resource: { buffer: this._bakeUbo } },
          { binding: 1, resource: this.shiftVolView },
          { binding: 2, resource: this.energyVolView },
          { binding: 3, resource: { buffer: this._reducePartialsBuf } },
          { binding: 4, resource: { buffer: this._reduceResultBuf } },
        ],
      });
    }

    this._initCommonLutsAndDiagnostics();
    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    await this._calibrateQueueBackpressure();

    this._rebuildWarpBindGroup();
    this.resize(1.0);
  }

  _rebuildWarpBindGroup() {
    if (!this.warpBgl || !this.volumeNoiseView || !this.skyView || !this.procSkyView) {
      return;
    }
    this.warpBindGroup = this.device.createBindGroup({
      label: 'warp-bg',
      layout: this.warpBgl,
      entries: [
        { binding: 0, resource: { buffer: this.warpUniformBuf } },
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
    this._rebuildWarpBindGroup();
  }

  getEnergyIntegral() {
    return this._energyIntegral;
  }

  _encodeMetricBakeIfNeeded(encoder, state) {
    if (!this.warpBakePipeline || !this.warpBakeBg) return;

    const metricType = Math.max(0, Math.min(3, Math.round(Number(state?.metricType ?? 0))));
    const R = Math.max(0.5, Number(state?.bubbleRadius ?? 3.0));
    const sigma = Math.max(0.3, Number(state?.wallThickness ?? 2.3));
    const v_s = Math.max(0.0, Number(state?.warpVelocity ?? 2.5));
    const sliceOn = Number(state?.energySliceOverlay) > 0.5 ? 1 : 0;

    const metricSig = [metricType, R, sigma, v_s];
    let metricChanged = !this._lastMetricSig;
    if (!metricChanged) {
      for (let i = 0; i < 4; i++) {
        if (Math.abs(metricSig[i] - this._lastMetricSig[i]) > 1e-5) {
          metricChanged = true;
          break;
        }
      }
    }

    const extent = Math.max(R * 1.9 + 4.0 / Math.max(sigma, 0.35), 6.6);
    if (metricChanged || sliceOn !== this._lastSliceOverlay) {
      this._volMetaData[0] = extent;
      this._volMetaData[1] = R;
      this._volMetaData[2] = sigma;
      this._volMetaData[3] = v_s;
      this._volMetaData[4] = sliceOn;
      this._volMetaData[5] = metricType;
      this._volMetaData[6] = METRIC_GRID_SIZE;
      this._volMetaData[7] = 0.0;
      this.device.queue.writeBuffer(this._volMetaBuf, 0, this._volMetaData);
      this._lastSliceOverlay = sliceOn;
      this._lastVolExtent = extent;
    }

    if (metricChanged) {
      this._lastMetricSig = metricSig;

      this._bakeBufData[0] = extent;
      this._bakeBufData[1] = R;
      this._bakeBufData[2] = sigma;
      this._bakeBufData[3] = v_s;
      this._bakeBufData[4] = METRIC_GRID_SIZE;
      this._bakeBufData[5] = metricType;
      this._bakeBufData[6] = 0.0;
      this._bakeBufData[7] = 0.0;
      this.device.queue.writeBuffer(this._bakeUbo, 0, this._bakeBufData);

      const bakePass = encoder.beginComputePass({ label: 'warp-metric-bake-and-reduce' });
      bakePass.setPipeline(this.warpBakePipeline);
      bakePass.setBindGroup(0, this.warpBakeBg);
      const wg = METRIC_GRID_SIZE / 4;
      bakePass.dispatchWorkgroups(wg, wg, wg);

      if (this.warpReduceTilesPipeline && this.warpReduceFinalPipeline && this.warpReduceBg) {
        bakePass.setPipeline(this.warpReduceTilesPipeline);
        bakePass.setBindGroup(0, this.warpReduceBg);
        bakePass.dispatchWorkgroups(6, 6, 6);

        bakePass.setPipeline(this.warpReduceFinalPipeline);
        bakePass.setBindGroup(0, this.warpReduceBg);
        bakePass.dispatchWorkgroups(1, 1, 1);
        this._pendingReduceDirty = true;
      }
      bakePass.end();
    }

    if (this._pendingReduceDirty && this._reduceStaging.length > 0) {
      let chosenIdx = -1;
      for (let i = 0; i < this._reduceStaging.length; i++) {
        const idx = (this._reduceWriteIdx + i) % this._reduceStaging.length;
        const cand = this._reduceStaging[idx];
        if (cand && !cand.mapping && !cand.pendingCopy) {
          chosenIdx = idx;
          break;
        }
      }
      if (chosenIdx >= 0) {
        const slot = this._reduceStaging[chosenIdx];
        encoder.copyBufferToBuffer(this._reduceResultBuf, 0, slot.buf, 0, 16);
        slot.pendingCopy = true;
        this._reduceWriteIdx = (chosenIdx + 1) % this._reduceStaging.length;
        this._pendingReduceDirty = false;
      }
    }
  }

  getAllShadersCompiled() {
    const entries = Object.values(this.shaderStatus);
    return entries.length > 0 && entries.every((s) => s.ok);
  }

  _didCameraMove(camMatrices, cam) {
    const sig = [
      cam.pos[0], cam.pos[1], cam.pos[2],
      cam.right[0], cam.right[1], cam.right[2],
      cam.up[0], cam.up[1], cam.up[2],
      cam.forward[0], cam.forward[1], cam.forward[2],
      cam.fovY,
      cam.frameBlend,
    ];
    let sigChanged = false;
    if (!this._prevCamSig) {
      sigChanged = true;
      this._prevCamSig = sig;
    } else {
      for (let i = 0; i < sig.length; i++) {
        if (Math.abs(sig[i] - this._prevCamSig[i]) > 1e-6) {
          sigChanged = true;
          break;
        }
      }
      if (sigChanged) this._prevCamSig = sig;
    }
    return typeof camMatrices?.moved === 'boolean' ? (camMatrices.moved || sigChanged) : sigChanged;
  }

  _writeWarpUniforms(state, cam, simTime, jitterX, jitterY) {
    const f = this._warpF32;
    const camMode = cam.cameraMode !== undefined ? (cam.cameraMode | 0) : (state.cameraMode | 0);
    const skyRot = state.skyRotation || [0.35, 0.14];

    f[0] = this.width;
    f[1] = this.height;
    f[2] = simTime;
    f[3] = this.frameIndex;

    f[4] = jitterX;
    f[5] = jitterY;
    f[6] = cam.fovY;
    f[7] = camMode;

    f[8] = cam.pos[0];
    f[9] = cam.pos[1];
    f[10] = cam.pos[2];
    f[11] = (state.metricType | 0);

    f[12] = cam.right[0];
    f[13] = cam.right[1];
    f[14] = cam.right[2];
    f[15] = Number.isFinite(state.warpVelocity) ? state.warpVelocity : 2.5;

    f[16] = cam.up[0];
    f[17] = cam.up[1];
    f[18] = cam.up[2];
    f[19] = Number.isFinite(state.bubbleRadius) ? state.bubbleRadius : 3.0;

    f[20] = cam.forward[0];
    f[21] = cam.forward[1];
    f[22] = cam.forward[2];
    f[23] = Number.isFinite(state.wallThickness) ? state.wallThickness : 2.3;

    f[24] = Number.isFinite(state.dopplerStrength) ? state.dopplerStrength : 1.0;
    f[25] = Number.isFinite(state.wallShimmer) ? state.wallShimmer : 1.25;
    f[26] = Number.isFinite(state.causticGlow) ? state.causticGlow : 1.35;
    f[27] = Number.isFinite(state.starStreaks) ? state.starStreaks : 1.25;

    f[28] = Number.isFinite(state.skyIntensity) ? state.skyIntensity : 1.05;
    f[29] = (state.skyMode | 0);
    f[30] = skyRot[0] || 0;
    f[31] = skyRot[1] || 0;

    f[32] = (state.quality | 0);
    f[33] = Number.isFinite(state.flowSpeed) ? state.flowSpeed : 1.15;
    f[34] = cam.frameBlend;
    f[35] = 0.0;

    this.device.queue.writeBuffer(this.warpUniformBuf, 0, this._warpBufData);
  }

  _encodeWarpAndTaa(encoder, state, cam, simTime, jitterX, jitterY, blendFactor, isProgressive, opts = {}) {
    if ((state?.skyMode | 0) === 2 && !this._procSkyBaked) {
      this._ensureProceduralSky();
    }
    this._encodeMetricBakeIfNeeded(encoder, state);
    this._writeWarpUniforms(state, cam, simTime, jitterX, jitterY);
    this.cursorProbe?.prepareFrame(this.width, this.height, this.frameIndex, {
      forceDisable: Boolean(opts.disableProbe),
    });

    const sceneView = this.post.getSceneView();
    if (this.warpPipeline && this.warpBindGroup && this.warpVolBg && this.cursorProbe && sceneView) {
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
      pass.setPipeline(this.warpPipeline);
      pass.setBindGroup(0, this.warpBindGroup);
      pass.setBindGroup(1, this.warpVolBg);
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
    super._submitFrame(commandBuffer);
    for (const slot of this._reduceStaging) {
      if (slot.pendingCopy && !slot.mapping) {
        slot.pendingCopy = false;
        slot.mapping = true;
        slot.buf.mapAsync(GPUMapMode.READ).then(
          () => {
            if (!this._disposed) {
              const arr = new Float32Array(slot.buf.getMappedRange());
              this._energyIntegral = {
                negEnergy: arr[0],
                posEnergy: arr[1],
                peakAbsT00: arr[2],
                peakHazard: arr[3],
              };
            }
            slot.buf.unmap();
            slot.mapping = false;
          },
          () => {
            slot.mapping = false;
          }
        );
      }
    }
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
        this._encodeWarpAndTaa(encoder, state, cam, simTime, jx, jy, blend, isProg),
      encodeProbeOnly: (encoder) => {
        this._encodeWarpAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 0.0, true);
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
      this._encodeWarpAndTaa(encoder, state, cam, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
        disableProbe: true,
      })
    );
  }

  _disposeSimResources() {
    this.shiftVolTex?.destroy();
    this.energyVolTex?.destroy();
    this.warpUniformBuf?.destroy();
    this._bakeUbo?.destroy();
    this._volMetaBuf?.destroy();
    this._reducePartialsBuf?.destroy();
    this._reduceResultBuf?.destroy();
    for (const slot of this._reduceStaging) {
      slot.buf?.destroy();
    }
  }
}
