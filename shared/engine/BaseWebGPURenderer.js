/**
 * BaseWebGPURenderer.js — Shared WebGPU lifecycle, device bootstrap, mipmap/volume-noise
 * synthesis, adaptive resize, progressive/TAA frame loop, offscreen PNG capture,
 * GPU profiler & cursor-probe plumbing shared by all 9 Interstellar simulators.
 */

import { MIPMAP_WGSL, NOISE_BAKE_COMPUTE_WGSL } from '../shaders/common.wgsl.js';
import {
  SharedPostPipeline,
  MAX_PROGRESSIVE_SAMPLES,
  MAX_FRAMES_IN_FLIGHT,
  halton,
  formatAdapterName,
  formatWgslMessages,
  requestDeviceWithOptionalFeatures,
} from './SharedPostPipeline.js';
import { createPassProfiler } from './gpuProfiler.js';
import { createCursorProbe } from './cursorProbe.js';
import {
  createProceduralSkyTexture,
  createPlaceholderSkyTexture,
} from '../assets/skyLoader.js';
import {
  createBlackbodyLUT,
  createBlueNoiseLUT,
} from '../assets/physicalLuts.js';

export const DEFAULT_MAX_DPR = 1.5;
const MAX_DPR = DEFAULT_MAX_DPR;
export const DEFAULT_VOLUME_SIZE = 128;

export class BaseWebGPURenderer {
  constructor({
    canvas,
    adapter,
    adapterInfo,
    device,
    context,
    canvasFormat,
    hdrFormat,
    onDeviceLost,
    maxDpr = MAX_DPR,
  }) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.adapterInfo = adapterInfo;
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.hdrFormat = hdrFormat || 'rgba16float';
    this.onDeviceLost = onDeviceLost;

    this.errors = [];
    this.shaderStatus = {};
    this.volumeBaked = false;
    this.skyMapLoaded = false;
    this.skyDimensions = [2048, 1024];
    this.rendererName = formatAdapterName(adapterInfo);

    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.maxDpr = maxDpr;
    this.resolutionScale = 1.0;

    this.frameIndex = 0;
    this.sampleCount = 0;
    this._hardReset = true;
    this._postDirty = true;
    this._wasProgressive = false;
    this._disposed = false;
    this._deviceLost = false;
    this._inFlight = 0;
    this._useQueueBackpressure = true;

    this.post = null;
    this.profiler = null;
    this.cursorProbe = null;
    this.adaptiveTiles = null;

    this.sLinearClamp = null;
    this.sVolumeRepeat = null;
    this.sSkyAniso = null;

    this.mipmapBgl = null;
    this.mipmapPipeline = null;
    this.noiseBgl = null;
    this.noisePipeline = null;

    this.volumeNoiseTex = null;
    this.volumeNoiseView = null;
    this.blackbodyTex = null;
    this.blackbodyView = null;
    this.blueNoiseTex = null;
    this.blueNoiseView = null;
    this.procSkyTex = null;
    this.procSkyView = null;
    this.skyTex = null;
    this.skyView = null;
    this._procSkyBaked = false;
  }

  /**
   * Acquires WebGPU adapter/device with optional features (including shader-f16),
   * configures the canvas context, attaches error handlers, constructs Subclass, and
   * invokes `await renderer._initResourcesAndPipelines()`.
   */
  static async bootstrapWebGPU(canvas, Subclass, options = {}) {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      const err = new Error(
        'WebGPU (navigator.gpu) is unavailable in this browser. Launch via ./launch.sh or ./launch.sh --firefox.'
      );
      err.code = 'NO_NAVIGATOR_GPU';
      throw err;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      const err = new Error(
        'No WebGPU GPU adapter found. On Linux Wayland + NVIDIA laptops, run ./launch.sh.'
      );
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

    const renderer = new Subclass({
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
      renderer._deviceLost = true;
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

  _initCommonSamplers({ volumeAddressMode = 'repeat', skyMaxAnisotropy = 8 } = {}) {
    const device = this.device;
    this.sLinearClamp = device.createSampler({
      label: 'linear-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    this.sVolumeRepeat = device.createSampler({
      label: volumeAddressMode === 'repeat' ? 'volume-repeat' : 'volume-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: volumeAddressMode,
      addressModeV: volumeAddressMode,
      addressModeW: volumeAddressMode,
    });
    this.sSkyAniso = device.createSampler({
      label: 'sky-aniso',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      maxAnisotropy: skyMaxAnisotropy,
    });
  }

  _initMipmapAndNoisePipelines(modMipmap, modNoise, { skipNoiseBake = false } = {}) {
    const device = this.device;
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

    if (!skipNoiseBake && modNoise) {
      this.volumeNoiseTex = this._bakeVolumeNoise();
      this.volumeNoiseView = this.volumeNoiseTex.createView();
    }
  }

  _initDiagnosticsEarly() {
    this.profiler = this.profiler || createPassProfiler(this.device);
    this.cursorProbe = this.cursorProbe || createCursorProbe(this.device);
  }

  _initCommonLutsAndDiagnostics({ includeBlackbody = true, includeBlueNoise = true, includePlaceholderSky = true } = {}) {
    if (includeBlackbody) {
      const blackbodyRes = createBlackbodyLUT(this.device, 512);
      this.blackbodyTex = blackbodyRes.texture;
      this.blackbodyView = blackbodyRes.view;
    }
    if (includeBlueNoise) {
      this.blueNoiseTex = createBlueNoiseLUT(this.device, 128);
      this.blueNoiseView = this.blueNoiseTex.createView();
    }
    if (includePlaceholderSky) {
      this.procSkyTex = createPlaceholderSkyTexture(this.device);
      this.procSkyView = this.procSkyTex.createView();
      this.skyTex = this.procSkyTex;
      this.skyView = this.procSkyView;
      this._procSkyBaked = false;
    }
    this._initDiagnosticsEarly();
  }

  async _initSharedPost({ opticsProfile = 'default', sceneStorage = false } = {}) {
    this.post = new SharedPostPipeline({
      profiler: this.profiler,
      device: this.device,
      context: this.context,
      canvasFormat: this.canvasFormat,
      hdrFormat: this.hdrFormat,
      sceneStorage,
      sLinearClamp: this.sLinearClamp,
      opticsProfile,
    });
    await this.post.init((name, code, record) => this._compileModule(name, code, record));
  }

  async _popPipelineErrorScope() {
    const validationErr = await this.device.popErrorScope();
    if (validationErr) {
      const msg = `[Renderer] Pipeline creation validation error: ${validationErr.message}`;
      console.error(msg);
      this.errors.push(msg);
    }
    return validationErr;
  }

  async _calibrateQueueBackpressure() {
    // Default optimistically and run the sync-probe non-blockingly so Frame 1
    // is never stalled behind the initial 3D noise bake submission.
    this._useQueueBackpressure = true;
    const dev = this.device;
    if (!dev?.queue?.onSubmittedWorkDone || this._disposed || this._deviceLost) return;
    void (async () => {
      try {
        await dev.queue.onSubmittedWorkDone();
        if (this._disposed || this._deviceLost) return;
        const syncStart = performance.now();
        const probeEnc = dev.createCommandEncoder({ label: 'sync-probe' });
        dev.queue.submit([probeEnc.finish()]);
        await dev.queue.onSubmittedWorkDone();
        if (!this._disposed && !this._deviceLost) {
          this._useQueueBackpressure = performance.now() - syncStart < 20.0;
        }
      } catch {
        // Keep safe default if device shuts down mid-probe
      }
    })();
  }

  async _compileBaseCommonShaders() {
    return await Promise.all([
      this._compileModule('noiseBake', NOISE_BAKE_COMPUTE_WGSL, true),
      this._compileModule('mipmap', MIPMAP_WGSL, false),
    ]);
  }

  generateMipmaps(texture, width, height, mipLevelCount) {
    if (this._disposed || this._deviceLost || !this.mipmapPipeline || !texture || mipLevelCount <= 1) return;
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

  _bakeVolumeNoise(volumeSize = DEFAULT_VOLUME_SIZE) {
    const device = this.device;
    const tex = device.createTexture({
      label: 'volume-noise-3d',
      size: [volumeSize, volumeSize, volumeSize],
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
    pass.dispatchWorkgroups(
      Math.ceil(volumeSize / 8),
      Math.ceil(volumeSize / 8),
      Math.ceil(volumeSize / 4)
    );
    pass.end();

    device.queue.submit([encoder.finish()]);
    this.volumeBaked = true;
    return tex;
  }

  resize(resolutionScale = this.resolutionScale, maxDpr = this.maxDpr) {
    if (this._disposed || this._deviceLost) return false;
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
    this._onResize?.(nextW, nextH);
    this.resetAccumulation(true);
    return true;
  }

  setSkyTexture(skyResult) {
    if (!skyResult || this._disposed || this._deviceLost) return;

    const { texture, width, height, isRealMap } = skyResult;
    if (isRealMap && texture) {
      if (this.skyTex && this.skyTex !== this.procSkyTex && this.skyTex !== texture) {
        this.skyTex.destroy();
      }
      this.skyTex = texture;
      this.skyView = texture.createView();
      this.skyMapLoaded = true;
      this.skyDimensions = [width || 4096, height || 2048];
      this._onSkyTextureUpdated?.();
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
        this._onSkyTextureUpdated?.();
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
    if (this._procSkyBaked || this._disposed || this._deviceLost) return;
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
    this._onSkyTextureUpdated?.();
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

  markReset(hard = true) {
    this.resetAccumulation(hard);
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

  _runStandardFrame({
    state,
    camMoved,
    isMotion = camMoved,
    simTime = 0,
    options = {},
    prepare = null,
    encodeSceneAndTaa,
    encodeProbeOnly = null,
    resetOnMotion = false,
  }) {
    if (this._disposed || this._deviceLost) return false;
    const opts = options || {};
    const targetScale = Number(opts.effectiveResolutionScale ?? state?.resolutionScale ?? this.resolutionScale) || 1.0;
    if (this.width === 0 || this.height === 0 || Math.abs(targetScale - this.resolutionScale) > 1e-4) {
      this.resize(targetScale);
    }

    if (
      this._useQueueBackpressure &&
      !opts.forceComposite &&
      !opts.ignoreBackpressure &&
      this._inFlight >= MAX_FRAMES_IN_FLIGHT
    ) {
      return false;
    }

    let resolvedCamMoved = camMoved;
    let resolvedMotion = isMotion;
    let resolvedProgressive;
    if (typeof prepare === 'function') {
      const prep = prepare();
      if (prep === false) return false;
      if (prep && typeof prep === 'object') {
        if ('camMoved' in prep) resolvedCamMoved = prep.camMoved;
        if ('isMotion' in prep) resolvedMotion = prep.isMotion;
        if ('isProgressive' in prep) resolvedProgressive = prep.isProgressive;
      }
    }

    const motionFlag = typeof opts.isMotion === 'boolean' ? opts.isMotion : false;
    const effectiveMotion = Boolean(resolvedMotion || motionFlag);
    const isProgressive =
      typeof resolvedProgressive === 'boolean'
        ? resolvedProgressive
        : Boolean(state?.paused && !resolvedCamMoved && !motionFlag);

    if (isProgressive !== this._wasProgressive) {
      this.sampleCount = 0;
      this._wasProgressive = isProgressive;
      this._postDirty = true;
    }

    if (resolvedCamMoved || (resetOnMotion && effectiveMotion)) {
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
        encodeSceneAndTaa(encoder, jitterX, jitterY, blendFactor, true);
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (this._postDirty || opts.forceComposite) {
        this.profiler?.beginFrame();
        const encoder = this.device.createCommandEncoder({ label: 'frame-regrade' });
        this.post.encodeBloomAndAnamorphic(encoder, state);
        this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
        this.profiler?.endFrame(encoder);
        this._submitFrame(encoder.finish());
        this._postDirty = false;
        return true;
      } else if (
        encodeProbeOnly &&
        this.cursorProbe?.enabled &&
        this.cursorProbe.hasActiveTarget() &&
        this.cursorProbe.isDirty()
      ) {
        const encoder = this.device.createCommandEncoder({ label: 'frame-cursor-probe' });
        const shouldSubmit = encodeProbeOnly(encoder);
        if (shouldSubmit !== false) {
          this.cursorProbe.encodeReadback(encoder);
        }
        this._submitFrame(encoder.finish());
        return true;
      }
      return false;
    }

    this.frameIndex++;
    let blendFactor;
    if (this._hardReset || this.sampleCount === 0) {
      blendFactor = 1.0;
      this.sampleCount = 1;
      this._hardReset = false;
    } else if (effectiveMotion) {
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
    encodeSceneAndTaa(encoder, jitterX, jitterY, blendFactor, false);
    this.post.encodeBloomAndAnamorphic(encoder, state);
    this.post.encodeComposite(encoder, state, this.width, this.height, simTime, this.frameIndex);
    this.profiler?.endFrame(encoder);
    this._submitFrame(encoder.finish());
    this._postDirty = false;
    return true;
  }

  async _captureOffscreenPNG(state, simTime, encodeSceneFn, { forceRender = false } = {}) {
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
      if (forceRender || this.sampleCount === 0 || this._hardReset) {
        this.frameIndex++;
        this.sampleCount = 1;
        this._hardReset = false;
        encodeSceneFn(encoder);
      }
      this.post.encodeBloomAndAnamorphic(encoder, state);
      this.post.encodeComposite(
        encoder,
        state,
        w,
        h,
        simTime,
        this.frameIndex,
        offscreenTex.createView()
      );
      encoder.copyTextureToBuffer(
        { texture: offscreenTex },
        { buffer: stagingBuf, bytesPerRow, rowsPerImage: h },
        [w, h, 1]
      );
      this.device.queue.submit([encoder.finish()]);

      await stagingBuf.mapAsync(GPUMapMode.READ);
      const mappedRange = stagingBuf.getMappedRange();
      const rgba = new Uint8ClampedArray(w * h * 4);
      const isBgra = this.canvasFormat.startsWith('bgra');
      const isLittleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

      if (isLittleEndian && (bytesPerRow & 3) === 0) {
        const src32 = new Uint32Array(mappedRange);
        const dst32 = new Uint32Array(rgba.buffer);
        const srcStride32 = bytesPerRow >>> 2;
        for (let y = 0; y < h; y++) {
          const srcRow = y * srcStride32;
          const dstRow = y * w;
          if (isBgra) {
            for (let x = 0; x < w; x++) {
              const p = src32[srcRow + x];
              dst32[dstRow + x] =
                ((p & 0x00ff0000) >>> 16) |
                (p & 0x0000ff00) |
                ((p & 0x000000ff) << 16) |
                0xff000000;
            }
          } else {
            for (let x = 0; x < w; x++) {
              dst32[dstRow + x] = (src32[srcRow + x] & 0x00ffffff) | 0xff000000;
            }
          }
        }
      } else {
        const mapped = new Uint8Array(mappedRange);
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
    this.blackbodyTex?.destroy();
    this.blueNoiseTex?.destroy();
    if (this.skyTex && this.skyTex !== this.procSkyTex) {
      this.skyTex.destroy();
    }
    this.procSkyTex?.destroy();
    this._disposeSimResources?.();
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

export { SharedPostPipeline, MAX_PROGRESSIVE_SAMPLES, MAX_FRAMES_IN_FLIGHT, halton };
