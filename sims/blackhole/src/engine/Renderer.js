/**
 * Renderer.js — WebGPU rgba16float multi-pass HDR rendering pipeline for Gargantua:
 *  - Startup 3D Compute Shader 128x128x128 volume noise baker (NOISE_BAKE_COMPUTE_WGSL)
 *  - Pass 1: Relativistic Kerr geodesic ray-tracer (BLACKHOLE_WGSL) with Halton(2,3) jitter
 *  - Pass 2: HDR YCoCg variance-clipped TAA + 128-sample unbiased progressive accumulation
 *  - Pass 3: Karis prefilter + 6-level Jimenez 13-tap downsample / 9-tap tent upsample HDR bloom
 *  - Pass 4: 2-pass separable 70mm Panavision horizontal anamorphic optical flare
 *  - Pass 5: Troy Sobotka AgX Filmic Tone Mapping + subtle CA, vignette, film grain & sRGB composite
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../../../../shared/shaders/common.wgsl.js';
import { BLACKHOLE_WGSL } from '../shaders/blackhole.wgsl.js';
import { BLACKHOLE_DISK_SIM_WGSL } from '../shaders/blackhole_disk_sim.wgsl.js';
import { writeBlackholeFrameConstants, computeKerrHorizon, computeKerrISCO } from './Physics.js';
import {
  SharedPostPipeline,
  MAX_PROGRESSIVE_SAMPLES,
  MAX_FRAMES_IN_FLIGHT,
  halton,
  formatAdapterName,
  formatWgslMessages,
  requestDeviceWithOptionalFeatures,
} from '../../../../shared/engine/SharedPostPipeline.js';
import { createAdaptiveTilePass, ADAPTIVE_TILE_SIZE } from '../../../../shared/engine/adaptiveTilePass.js';
import { createPassProfiler } from '../../../../shared/engine/gpuProfiler.js';
import { createCursorProbe } from '../../../../shared/engine/cursorProbe.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../../../../shared/assets/skyLoader.js';
import { createBlackbodyLUT, createBlueNoiseLUT } from '../../../../shared/assets/physicalLuts.js';

const VOLUME_SIZE = 128;
const MRI_RAD_SIZE = 96;
const MRI_VERT_SIZE = 24;
const MRI_PHI_SIZE = 96;
const MAX_DPR = 1.5;

export class Renderer {
  constructor({ canvas, adapter, adapterInfo, device, context, canvasFormat, hdrFormat, onDeviceLost }) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.adapterInfo = adapterInfo;
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.onDeviceLost = onDeviceLost;

    this.errors = [];
    this.shaderStatus = {};
    this.volumeBaked = false;
    this.skyMapLoaded = false;
    this.skyDimensions = [2048, 1024];
    this.hdrFormat = hdrFormat || 'rgba16float';
    this.rendererName = formatAdapterName(adapterInfo);

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.maxDpr = MAX_DPR;
    this.resolutionScale = 1.0;

    this.frameIndex = 0;
    this.sampleCount = 0;
    this._hardReset = true;
    this._postDirty = true;
    this._wasProgressive = false;
    this._disposed = false;
    this._inFlight = 0;
    this._useQueueBackpressure = true;

    this.bhBindGroup = null;
    this.bhGroup2BindGroups = [null, null];
    this.mriReadIdx = 0;
    this.mriReady = false;
    this._mriNeedsInit = true;
    this._mriSimTime = 0;
    this._lastMriSpin = null;
    this._lastMriOuter = null;
    this.post = null;
    this.adaptiveTiles = null;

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
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      const err = new Error('WebGPU (navigator.gpu) is unavailable in this browser. Launch via ./launch.sh or ./launch.sh --firefox.');
      err.code = 'NO_NAVIGATOR_GPU';
      throw err;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      const err = new Error('No WebGPU GPU adapter found. On Linux Wayland + NVIDIA laptops, run ./launch.sh.');
      err.code = 'NO_ADAPTER';
      throw err;
    }

    const rawInfo = adapter.info || {};
    const adapterInfo = {
      vendor: rawInfo.vendor || '',
      architecture: rawInfo.architecture || '',
      device: rawInfo.device || '',
      description: rawInfo.description || '',
      isFallbackAdapter: Boolean(rawInfo.isFallbackAdapter ?? adapter.isFallbackAdapter),
    };

    const device = await requestDeviceWithOptionalFeatures(adapter);
    const hdrFormat = device.features?.has('rg11b10ufloat-renderable')
      ? 'rg11b10ufloat'
      : 'rgba16float';
    const context = canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Could not acquire a WebGPU canvas context.');
    }

    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
      device,
      format: canvasFormat,
      alphaMode: 'opaque',
    });

    const renderer = new Renderer({
      canvas,
      adapter,
      adapterInfo,
      device,
      context,
      canvasFormat,
      hdrFormat,
      onDeviceLost: options.onDeviceLost,
    });

    device.addEventListener?.('uncapturederror', (event) => {
      const msg = `[Renderer] Uncaptured GPU error: ${event?.error?.message || String(event?.error)}`;
      console.error(msg);
      if (!renderer.errors.includes(msg)) {
        renderer.errors.push(msg);
      }
    });

    device.lost.then((info) => {
      if (renderer._disposed) return;
      const msg = `WebGPU device lost (${info?.reason || 'unknown'}): ${info?.message || 'GPU reset'}`;
      console.error('[Renderer]', msg);
      if (!renderer.errors.includes(msg)) {
        renderer.errors.push(msg);
      }
      renderer.onDeviceLost?.(info);
    });

    await renderer._initResourcesAndPipelines();
    return renderer;
  }

  async _compileModule(name, code, recordStatus = true) {
    const mod = this.device.createShaderModule({ label: `${name}-wgsl`, code });
    const info = await mod.getCompilationInfo();
    const errText = formatWgslMessages(name, info.messages);
    if (errText) {
      console.error(errText);
      this.errors.push(errText);
      if (recordStatus) {
        this.shaderStatus[name] = { ok: false, error: errText };
      }
      return null;
    }
    if (recordStatus) {
      this.shaderStatus[name] = { ok: true, error: null };
    }
    return mod;
  }

  async _initResourcesAndPipelines() {
    const device = this.device;

    // 1. Samplers
    this.sLinearClamp = device.createSampler({
      label: 'linear-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.sVolumeRepeat = device.createSampler({
      label: 'volume-repeat',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });

    this.sSkyAniso = device.createSampler({
      label: 'sky-aniso',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      maxAnisotropy: 8,
    });

    // 2. Compile & validate all WGSL shader modules
    device.pushErrorScope('validation');
    const [modNoise, modMipmap, modBlackhole, modDiskSim] = await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
      this._compileModule('blackhole', BLACKHOLE_WGSL, true),
      this._compileModule('blackholeDiskSim', BLACKHOLE_DISK_SIM_WGSL, true),
    ]);

    this.sDiskWrap = device.createSampler({
      label: 'mri-disk-wrap',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'repeat',
    });

    // 3. Explicit Bind Group Layouts & Pipelines
    if (modNoise) {
      this.noiseBgl = device.createBindGroupLayout({
        label: 'noise-bake-bgl',
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '3d' },
          },
        ],
      });
      this.noisePipeline = device.createComputePipeline({
        label: 'noise-bake-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.noiseBgl] }),
        compute: { module: modNoise, entryPoint: 'main' },
      });
    }

    if (modMipmap) {
      this.mipmapBgl = device.createBindGroupLayout({
        label: 'mipmap-bgl',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        ],
      });
      this.mipmapPipeline = device.createRenderPipeline({
        label: 'mipmap-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.mipmapBgl] }),
        vertex: { module: modMipmap, entryPoint: 'vs_main' },
        fragment: {
          module: modMipmap,
          entryPoint: 'fs_main',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }

    this.cursorProbe = createCursorProbe(device);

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

    this.profiler = createPassProfiler(device);
    this.post = new SharedPostPipeline({
      profiler: this.profiler,
      device,
      context: this.context,
      canvasFormat: this.canvasFormat,
      hdrFormat: this.hdrFormat,
      sceneStorage: true,
      sLinearClamp: this.sLinearClamp,
      opticsProfile: 'default',
    });
    await this.post.init((name, code, record) => this._compileModule(name, code, record));

    this.adaptiveTiles = createAdaptiveTilePass(device);
    await this.adaptiveTiles.init((name, code, record) => this._compileModule(name, code, record));

    const validationErr = await device.popErrorScope();
    if (validationErr) {
      const msg = `[Renderer] Pipeline creation validation error: ${validationErr.message}`;
      console.error(msg);
      this.errors.push(msg);
    }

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
    const blackbodyRes = createBlackbodyLUT(device, 512);
    this.blackbodyTex = blackbodyRes.texture;
    this.blackbodyView = blackbodyRes.view;

    this.blueNoiseTex = createBlueNoiseLUT(device, 128);
    this.blueNoiseView = this.blueNoiseTex.createView();

    this.procSkyTex = createPlaceholderSkyTexture(device);
    this._procSkyBaked = false;
    this.procSkyView = this.procSkyTex.createView();
    this.skyTex = this.procSkyTex;
    this.skyView = this.procSkyView;

    this.volumeNoiseTex = this._bakeVolumeNoise();
    this.volumeNoiseView = this.volumeNoiseTex.createView();

    this._initMriDiskTextures();
    this._bootstrapMriDisk();

    // Flush startup compute/mipmap work, then benchmark empty onSubmittedWorkDone() latency.
    // Firefox wgpu polls queue completion on a 100ms timer (Bug 1870699); disable per-frame gating there.
    await device.queue.onSubmittedWorkDone();
    const syncStart = performance.now();
    const probeEnc = device.createCommandEncoder({ label: 'sync-probe' });
    device.queue.submit([probeEnc.finish()]);
    await device.queue.onSubmittedWorkDone();
    this._useQueueBackpressure = performance.now() - syncStart < 20.0;

    this._rebuildBlackholeBindGroup();
    this.resize(1.0);
  }

  /**
   * Generates all mip levels 1..(mipLevelCount-1) for a 2D rgba8unorm texture via GPU render passes.
   */
  generateMipmaps(texture, width, height, mipLevelCount) {
    if (!this.mipmapPipeline || !texture || mipLevelCount <= 1) return;
    const device = this.device;
    const encoder = device.createCommandEncoder({ label: 'mipmap-gen' });

    for (let level = 1; level < mipLevelCount; level++) {
      const srcView = texture.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
      const dstView = texture.createView({ baseMipLevel: level, mipLevelCount: 1 });
      const bg = device.createBindGroup({
        layout: this.mipmapBgl,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: this.sLinearClamp },
        ],
      });

      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: dstView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.mipmapPipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }

    device.queue.submit([encoder.finish()]);
  }

  _bakeVolumeNoise() {
    const device = this.device;
    const tex = device.createTexture({
      label: 'volume-noise-3d',
      size: [VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE],
      dimension: '3d',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    if (!this.noisePipeline) return tex;

    const bg = device.createBindGroup({
      layout: this.noiseBgl,
      entries: [{ binding: 0, resource: tex.createView() }],
    });

    const encoder = device.createCommandEncoder({ label: 'bake-3d-noise' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.noisePipeline);
    pass.setBindGroup(0, bg);
    const wg = Math.ceil(VOLUME_SIZE / 4);
    pass.dispatchWorkgroups(wg, wg, wg);
    pass.end();

    device.queue.submit([encoder.finish()]);
    this.volumeBaked = true;
    return tex;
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

  resize(resolutionScale = this.resolutionScale, maxDpr = this.maxDpr) {
    const scale = Math.max(0.25, Math.min(1.0, Number(resolutionScale) || 1.0));
    const dprCap = Math.max(0.5, Math.min(3.0, Number(maxDpr) || MAX_DPR));
    const dpr = Math.min(window.devicePixelRatio || 1, dprCap);
    const cssW = Math.max(1, this.canvas.clientWidth || window.innerWidth || 1280);
    const cssH = Math.max(1, this.canvas.clientHeight || window.innerHeight || 720);

    const nextW = Math.max(64, Math.round(cssW * dpr * scale));
    const nextH = Math.max(64, Math.round(cssH * dpr * scale));

    if (
      nextW === this.width &&
      nextH === this.height &&
      Math.abs(scale - this.resolutionScale) < 1e-4 &&
      Math.abs(dprCap - this.maxDpr) < 1e-4 &&
      this.post?.getSceneView()
    ) {
      return false;
    }

    this.width = nextW;
    this.height = nextH;
    this.dpr = dpr;
    this.maxDpr = dprCap;
    this.resolutionScale = scale;

    if (this.canvas.width !== nextW || this.canvas.height !== nextH) {
      this.canvas.width = nextW;
      this.canvas.height = nextH;
    }

    this.post?.resize(nextW, nextH);
    this.adaptiveTiles?.resize(nextW, nextH, this.post?.getSceneView());
    this._rebuildBlackholeGroup2BindGroups();
    this.resetAccumulation(true);
    return true;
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

  /**
   * Swap in asynchronously loaded 4K real astronomical sky map.
   */
  setSkyTexture(skyResult) {
    if (!skyResult) return;

    const { texture, width, height, isRealMap } = skyResult;
    if (isRealMap && texture) {
      if (this.skyTex && this.skyTex !== this.procSkyTex && this.skyTex !== texture) {
        this.skyTex.destroy();
      }
      this.skyTex = texture;
      this.skyView = texture.createView();
      this.skyMapLoaded = true;
      this.skyDimensions = [width || 4096, height || 2048];
      this._rebuildBlackholeBindGroup();
      this.resetAccumulation(true);
    } else {
      if (texture && !this._procSkyBaked) {
        const oldPlaceholder = this.procSkyTex;
        this.procSkyTex = texture;
        this.procSkyView = texture.createView();
        if (!this.skyMapLoaded) {
          this.skyTex = texture;
          this.skyView = this.procSkyView;
        }
        this._procSkyBaked = true;
        this._rebuildBlackholeBindGroup();
        if (oldPlaceholder && oldPlaceholder !== texture && oldPlaceholder !== this.skyTex) {
          oldPlaceholder.destroy();
        }
        this.resetAccumulation(true);
      } else if (texture && texture !== this.procSkyTex && texture !== this.skyTex) {
        texture.destroy();
      }
      this.skyMapLoaded = false;
    }
  }

  _ensureProceduralSky() {
    if (this._procSkyBaked || this._disposed) return;
    const oldPlaceholder = this.procSkyTex;
    const baked = createProceduralSkyTexture(
      this.device,
      (t, w, h, m) => this.generateMipmaps(t, w, h, m),
      2048,
      1024
    );
    this.procSkyTex = baked;
    this.procSkyView = baked.createView();
    if (!this.skyMapLoaded && (!this.skyTex || this.skyTex === oldPlaceholder)) {
      this.skyTex = baked;
      this.skyView = this.procSkyView;
    }
    this._procSkyBaked = true;
    this._rebuildBlackholeBindGroup();
    if (oldPlaceholder && oldPlaceholder !== baked && oldPlaceholder !== this.skyTex) {
      oldPlaceholder.destroy();
    }
  }

  resetAccumulation(hard = false) {
    this.sampleCount = 0;
    this._postDirty = true;
    if (hard) {
      this._hardReset = true;
    }
  }

  markPostDirty() {
    this._postDirty = true;
  }

  setProfilerEnabled(enabled) {
    this.profiler?.setEnabled(enabled);
  }

  getProfilerMetrics() {
    return this.profiler ? this.profiler.getMetrics() : null;
  }

  setCursorProbeEnabled(enabled) {
    this.cursorProbe?.setEnabled(enabled);
  }

  setCursorProbeTarget(nx, ny, active = true) {
    this.cursorProbe?.setCursorNormalized(nx, ny, active);
  }

  getCursorProbeReading() {
    return this.cursorProbe ? this.cursorProbe.getReading() : null;
  }

  getAllShadersCompiled() {
    const entries = Object.values(this.shaderStatus);
    return entries.length > 0 && entries.every((s) => s.ok);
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
    const spin = Number(state?.spin ?? 0.998);
    const rOuter = Number(state?.diskOuterRadius ?? 19.5);
    const paramChanged =
      this._mriNeedsInit ||
      this._lastMriSpin === null ||
      Math.abs(spin - this._lastMriSpin) > 0.02 ||
      Math.abs(rOuter - this._lastMriOuter) > 0.25;

    if (paramChanged) {
      this._writeMriSimUniforms(spin, rOuter, state?.turbulence, state?.orbitSpeed, state?.diskDensity, 0.016, simTime, true);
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
      this._writeMriSimUniforms(spin, rOuter, state?.turbulence, state?.orbitSpeed, state?.diskDensity, 0.016, simTime, false);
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
      // Real-time TAA already supersamples smooth regions; focus 4x RGSS tile refinement tightly
      // on razor-thin photon-ring / shadow silhouette edges (~3-6% of tiles), and expand to full
      // high-sensitivity coverage when paused (128x cinema still) or on Cinema quality.
      const fullRefine = Boolean(options?.isProgressive) || (state?.quality | 0) >= 2;
      if (fullRefine) {
        this.adaptiveTiles?.setThresholds(0.14, 0.30, 0.075);
      } else {
        this.adaptiveTiles?.setThresholds(0.72, 0.96, 0.50);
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

  _submitFrame(commandBuffer) {
    this.device.queue.submit([commandBuffer]);
    this.profiler?.afterSubmit();
    this.cursorProbe?.afterSubmit();
    if (this._useQueueBackpressure) {
      this._inFlight++;
      this.device.queue.onSubmittedWorkDone().then(
        () => {
          this._inFlight = Math.max(0, this._inFlight - 1);
        },
        () => {
          this._inFlight = 0;
        }
      );
    }
  }

  /**
   * Executes one full simulation & HDR post-processing frame into the WebGPU canvas.
   * Returns true if GPU work was submitted on this tick, false if skipped (backpressure/converged).
   */
  render(state, camData, simTime, options = {}) {
    if (this._disposed || !this.getAllShadersCompiled()) return false;

    const targetScale = Number(options?.effectiveResolutionScale ?? state?.resolutionScale ?? this.resolutionScale) || 1.0;
    if (this.width === 0 || this.height === 0 || Math.abs(targetScale - this.resolutionScale) > 1e-4) {
      this.resize(targetScale);
    }

    // Prevent unthrottled rAF loops on Chrome Dawn without hitting Firefox 100ms polling cap
    if (
      this._useQueueBackpressure &&
      !options.forceComposite &&
      !options.ignoreBackpressure &&
      this._inFlight >= MAX_FRAMES_IN_FLIGHT
    ) {
      return false;
    }

    const isProgressive = Boolean(state.paused && !camData.moved);

    if (isProgressive !== this._wasProgressive) {
      this.sampleCount = 0;
      this._wasProgressive = isProgressive;
      this._postDirty = true;
    }

    if (camData.moved) {
      this._postDirty = true;
    }

    if (isProgressive) {
      if (this.sampleCount < MAX_PROGRESSIVE_SAMPLES) {
        this.frameIndex++;
        this.sampleCount++;

        const jitterX = this.sampleCount === 1 ? 0.0 : halton(this.sampleCount, 2) - 0.5;
        const jitterY = this.sampleCount === 1 ? 0.0 : halton(this.sampleCount, 3) - 0.5;
        const blendFactor = this._hardReset ? 1.0 : 1.0 / this.sampleCount;
        this._hardReset = false;

        this.profiler?.beginFrame();

        const encoder = this.device.createCommandEncoder({ label: 'frame-progressive' });
        this._encodeBlackholeAndTaa(encoder, state, camData, simTime, jitterX, jitterY, blendFactor, true);
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (this._postDirty || options.forceComposite) {
        this.profiler?.beginFrame();
        const encoder = this.device.createCommandEncoder({ label: 'frame-regrade' });
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (
        this.cursorProbe?.enabled &&
        this.cursorProbe.hasActiveTarget() &&
        this.cursorProbe.isDirty()
      ) {
        const encoder = this.device.createCommandEncoder({ label: 'frame-cursor-probe' });
        this._encodeBlackholePassOnly(encoder, state, camData, simTime, 0.0, 0.0);
        this.cursorProbe.encodeReadback(encoder);
        this._submitFrame(encoder.finish());
        return true;
      }
      return false;
    }

    // Real-time TAA mode
    this.frameIndex++;
    let blendFactor;
    if (this._hardReset || this.sampleCount === 0) {
      blendFactor = 1.0;
      this.sampleCount = 1;
      this._hardReset = false;
    } else if (camData.moved) {
      blendFactor = 0.28;
      this.sampleCount = 1;
    } else {
      blendFactor = 0.14;
      this.sampleCount = Math.min(16, this.sampleCount + 1);
    }

    const jitterIdx = (this.frameIndex % 16) + 1;
    const jitterX = blendFactor >= 0.999 ? 0.0 : halton(jitterIdx, 2) - 0.5;
    const jitterY = blendFactor >= 0.999 ? 0.0 : halton(jitterIdx, 3) - 0.5;

    this.profiler?.beginFrame();

    const encoder = this.device.createCommandEncoder({ label: 'frame-taa' });
    this._encodeBlackholeAndTaa(encoder, state, camData, simTime, jitterX, jitterY, blendFactor, false);
    this.post.encodeBloomAndAnamorphic(encoder, state);
    this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
    this.profiler?.endFrame(encoder);
    this._submitFrame(encoder.finish());
    this._postDirty = false;
    return true;
  }

  /**
   * Renders the current frame into an offscreen COPY_SRC target, reads back via GPU staging buffer,
   * and encodes a PNG Blob (works reliably across both Chrome Dawn and Firefox wgpu).
   * @returns {Promise<Blob>}
   */
  async capturePNG(state, camData, simTime) {
    if (this._disposed || !this.getAllShadersCompiled()) {
      throw new Error('WebGPU renderer is unavailable.');
    }

    this.resize(state.resolutionScale);
    const w = this.width;
    const h = this.height;
    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;

    const offscreenTex = this.device.createTexture({
      label: 'capture-png-rt',
      size: [w, h, 1],
      format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const stagingBuf = this.device.createBuffer({
      label: 'capture-png-staging',
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'capture-png' });
      if (this.sampleCount === 0 || this._hardReset) {
        this.frameIndex++;
        this.sampleCount = 1;
        this._hardReset = false;
        this._encodeBlackholeAndTaa(encoder, state, camData, simTime, 0.0, 0.0, 1.0, Boolean(state.paused), {
          disableProbe: true,
        });
      }
      this.post.encodeBloomAndAnamorphic(encoder, state);
      this.post.encodeComposite(encoder, state, w, h, simTime, this.frameIndex, offscreenTex.createView());
      encoder.copyTextureToBuffer(
        { texture: offscreenTex },
        { buffer: stagingBuf, bytesPerRow, rowsPerImage: h },
        [w, h, 1]
      );
      this.device.queue.submit([encoder.finish()]);

      await stagingBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(stagingBuf.getMappedRange());
      const rgba = new Uint8ClampedArray(w * h * 4);
      const isBgra = this.canvasFormat.startsWith('bgra');

      for (let y = 0; y < h; y++) {
        const srcRow = y * bytesPerRow;
        const dstRow = y * w * 4;
        if (isBgra) {
          for (let x = 0; x < w; x++) {
            const si = srcRow + x * 4;
            const di = dstRow + x * 4;
            rgba[di + 0] = mapped[si + 2];
            rgba[di + 1] = mapped[si + 1];
            rgba[di + 2] = mapped[si + 0];
            rgba[di + 3] = 255;
          }
        } else {
          for (let x = 0; x < w; x++) {
            const si = srcRow + x * 4;
            const di = dstRow + x * 4;
            rgba[di + 0] = mapped[si + 0];
            rgba[di + 1] = mapped[si + 1];
            rgba[di + 2] = mapped[si + 2];
            rgba[di + 3] = 255;
          }
        }
      }
      stagingBuf.unmap();

      const outCanvas = document.createElement('canvas');
      outCanvas.width = w;
      outCanvas.height = h;
      const ctx2d = outCanvas.getContext('2d');
      ctx2d.putImageData(new ImageData(rgba, w, h), 0, 0);

      return await new Promise((resolve, reject) => {
        outCanvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error('Failed to encode offscreen readback frame to PNG.'));
        }, 'image/png');
      });
    } finally {
      stagingBuf.destroy();
      offscreenTex.destroy();
    }
  }

  dispose() {
    this._disposed = true;
    this.cursorProbe?.dispose();
    this.adaptiveTiles?.dispose();
    this.profiler?.dispose();
    this.post?.dispose();
    this.volumeNoiseTex?.destroy();
    this.mriDiskTex?.[0]?.destroy();
    this.mriDiskTex?.[1]?.destroy();
    this.blackbodyTex?.destroy();
    this.blueNoiseTex?.destroy();
    if (this.skyTex && this.skyTex !== this.procSkyTex) {
      this.skyTex.destroy();
    }
    this.procSkyTex?.destroy();
    this.bhUniformBuf?.destroy();
    this.diskSimUbo?.destroy();
    try {
      this.context?.unconfigure?.();
    } catch {
      // Ignore context unconfigure errors on teardown
    }
    try {
      this.device?.destroy?.();
    } catch {
      // Ignore device destroy errors on teardown
    }
  }
}
