/**
 * SimAppShell.js — Unified WebGPU application shell shared by all 9
 * Interstellar Simulation `src/main.js` entrypoints:
 *  - WebGPU renderer initialization & rich diagnostic fallback UI
 *  - 750ms sliding-window FPS smoother, 85ms telemetry timer, ResizeObserver
 *  - Standard keyboard shortcuts (1-6, Space, H, O, P, R, I, V, L, G, ?) + custom hooks
 *  - PNG capture + programmatic inspection API
 */

import { loadSkyTexture } from '../assets/skyLoader.js';
import { mountSimSwitcher } from '../ui/simSwitcher.js';
import { initLiquidGlass } from '../ui/liquidGlass.js';
import { createPhysicsTour } from '../ui/physicsTour.js';
import { createGpuProfilerOverlay } from '../ui/gpuProfilerOverlay.js';
import { createCursorProbeOverlay } from '../ui/cursorProbeOverlay.js';
import { createHelpMenu } from '../ui/helpMenu.js';
import { MAX_PROGRESSIVE_SAMPLES } from './SharedPostPipeline.js';
import { createSonificationEngine } from './sonification.js';
import { registerObservatorySw } from './pwaRegister.js';
import { buildShareableUrl, parseUrlState } from './urlState.js';
import {
  DPR_CAP_OPTIONS,
  GRAPHICS_PROFILES,
  clampDprCap,
  inferQualityProfile,
  loadGraphicsPrefs,
  saveGraphicsPrefs,
} from './graphicsProfile.js';
import {
  RECORDER_DURATIONS,
  RECORDER_FPS_OPTIONS,
  RECORDER_FORMATS,
  RECORDER_MODES,
  createCinemaRecorder,
} from './cinemaRecorder.js';

const DEFAULT_POST_ONLY_KEYS = new Set([
  'exposure',
  'autoExposure',
  'exposureEvBias',
  'bloomIntensity',
  'anamorphicIntensity',
]);
const TELEMETRY_INTERVAL_MS = 85;
const FPS_RING_SIZE = 128;

export function buildWebGPUErrorDiagnostic(err, { isDeviceLost = false, lostReason = '' } = {}) {
  const rawDetail = String(err?.message || err || '').trim();
  const explicitCode = err?.code || '';

  if (isDeviceLost) {
    return {
      code: 'DEVICE_LOST',
      title: 'WebGPU Device Lost',
      summary: `The GPU device was interrupted (${lostReason || 'unknown reason'}). Reload to re-initialize the simulation.`,
      hints: [
        'Reload the page to acquire a fresh WebGPU device.',
        'On Linux Wayland + NVIDIA laptops, launch via ./launch.sh (uses X11 Chrome Vulkan or Firefox WebGPU readback).',
        'If GPU resets persist, try the Native Rust Desktop app (./launch.sh --desktop) for direct Vulkan/Metal/DX12 rendering.',
      ],
      detail: rawDetail || `device.lost (${lostReason || 'unknown'})`,
    };
  }

  if (explicitCode === 'NO_ADAPTER' || (!explicitCode && /adapter/i.test(rawDetail))) {
    return {
      code: 'NO_ADAPTER',
      title: 'No Compatible WebGPU Adapter',
      summary:
        'Your browser exposes WebGPU, but no compatible hardware GPU adapter could be acquired.',
      hints: [
        'Ensure hardware acceleration is enabled in browser settings and GPU/Vulkan drivers are installed.',
        'On Linux NVIDIA/AMD systems, launch via ./launch.sh to configure Vulkan ICD & PRIME offload.',
        'Alternatively, run the Native Rust Desktop app (./launch.sh --desktop) for direct hardware access.',
      ],
      detail: rawDetail || 'navigator.gpu.requestAdapter() returned null.',
    };
  }

  if (
    explicitCode === 'NO_NAVIGATOR_GPU' ||
    (!explicitCode && (typeof navigator === 'undefined' || !navigator.gpu))
  ) {
    return {
      code: 'NO_NAVIGATOR_GPU',
      title: 'WebGPU Required',
      summary:
        'This relativistic ray-tracer requires WebGPU, which is not enabled or supported in this browser.',
      hints: [
        'Open in a WebGPU-capable browser: Chrome 113+, Edge 113+, Safari 26+, or Firefox with WebGPU enabled.',
        'On Linux Chrome, launch via ./launch.sh or enable chrome://flags/#enable-unsafe-webgpu with Vulkan drivers.',
        'Or run the Native Rust Desktop app (./launch.sh --desktop) for direct Vulkan/Metal/DX12 rendering without browser limits.',
      ],
      detail: rawDetail || 'navigator.gpu is unavailable in this browser context.',
    };
  }

  return {
    code: explicitCode || 'INIT_FAILED',
    title: 'WebGPU Initialization Failed',
    summary:
      'WebGPU failed while creating the GPU device or compiling WGSL ray-tracing shaders.',
    hints: [
      'Reload the page or verify your GPU drivers are up to date.',
      'On Linux laptops, launch via ./launch.sh to ensure proper NVIDIA/Vulkan driver flags.',
      'You can also run the Native Rust Desktop app (./launch.sh --desktop) with identical WGSL shaders.',
    ],
    detail: rawDetail || 'Unknown WebGPU initialization error.',
  };
}

export function renderWebGPUErrorOverlay(errorNoticeEl, err) {
  if (!errorNoticeEl) return;
  if (!err) {
    errorNoticeEl.hidden = true;
    errorNoticeEl.removeAttribute('data-error-code');
    return;
  }

  const diag =
    typeof err === 'object' && err !== null && 'title' in err && 'summary' in err
      ? err
      : {
          code: 'INIT_FAILED',
          title: 'WebGPU Unavailable',
          summary: String(err),
          hints: [],
          detail: '',
        };

  errorNoticeEl.setAttribute('data-error-code', String(diag.code || 'INIT_FAILED'));

  const titleEl = errorNoticeEl.querySelector('#webgpu-error-title, .error-title');
  const msgEl = errorNoticeEl.querySelector('#webgpu-error-message, .error-body');
  const hintsEl = errorNoticeEl.querySelector('#webgpu-error-hints');
  const detailsWrap = errorNoticeEl.querySelector('#webgpu-error-details');
  const detailText = errorNoticeEl.querySelector('#webgpu-error-detail-text');
  const retryBtn = errorNoticeEl.querySelector('#webgpu-error-retry');

  if (titleEl) titleEl.textContent = diag.title || 'WebGPU Required';
  if (msgEl) msgEl.textContent = diag.summary || '';

  if (hintsEl) {
    hintsEl.textContent = '';
    const hints = Array.isArray(diag.hints) ? diag.hints : [];
    if (hints.length > 0) {
      for (const h of hints) {
        const li = document.createElement('li');
        li.textContent = h;
        hintsEl.appendChild(li);
      }
      hintsEl.hidden = false;
    } else {
      hintsEl.hidden = true;
    }
  }

  if (detailsWrap && detailText) {
    if (diag.detail) {
      detailText.textContent = diag.detail;
      detailsWrap.hidden = false;
    } else {
      detailText.textContent = '';
      detailsWrap.hidden = true;
    }
  }

  if (retryBtn && !retryBtn.dataset.boundReload) {
    retryBtn.dataset.boundReload = '1';
    retryBtn.addEventListener('click', () => window.location.reload());
  }

  errorNoticeEl.hidden = false;
}

export function isEditableTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable === true
  );
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function getCameraMatricesCompat(cam) {
  if (!cam) return null;
  if (typeof cam.getCameraMatrices === 'function') return cam.getCameraMatrices();
  if (typeof cam.getMatrices === 'function') return cam.getMatrices();
  return null;
}

function setCameraCanvasCompat(cam, nextCanvas) {
  if (!cam) return;
  if (typeof cam.setCanvas === 'function') {
    cam.setCanvas(nextCanvas);
    return;
  }
  cam.detachEvents?.();
  cam.canvas = nextCanvas;
  cam.attachEvents?.(nextCanvas);
}

export function applyCameraPoseCompat(cam, camPatch, duration = 0) {
  if (!cam || !camPatch) return;
  if (!duration || duration <= 0) {
    if (typeof cam.setImmediate === 'function') cam.setImmediate(camPatch);
    else if (typeof cam.setState === 'function') cam.setState(camPatch);
    else if (typeof cam.applyPreset === 'function') cam.applyPreset(camPatch, 0);
    else if (typeof cam.flyTo === 'function') cam.flyTo(camPatch, 0);
    return;
  }
  if (typeof cam.flyTo === 'function') cam.flyTo(camPatch, duration);
  else if (typeof cam.applyPreset === 'function') cam.applyPreset(camPatch, duration);
  else if (typeof cam.setState === 'function') cam.setState(camPatch);
}

export function resetRendererAccumulationCompat(targetRenderer, hard = true) {
  if (!targetRenderer) return;
  if (hard) {
    targetRenderer.post?.resetReprojection?.();
  }
  if (typeof targetRenderer.resetAccumulation === 'function') {
    targetRenderer.resetAccumulation(hard);
  } else if (typeof targetRenderer.markReset === 'function') {
    targetRenderer.markReset(hard);
  }
}

function defaultDisposeOrphanedSky(result) {
  if (!result?.texture) return;
  try {
    result.texture.destroy?.();
  } catch {
    // Ignore cleanup errors on disposed device
  }
}

/**
 * Bootstraps a simulator with unified WebGPU rendering, switcher, loop, and API.
 */
export async function createSimApp(config) {
  const {
    simId,
    logPrefix = `[${simId}]`,
    canvasId,
    screenshotPrefix = simId,
    presets,
    getPresetById,
    createInitialState,
    createHUD,
    Renderer,
    createCamera,
    buildTelemetry,
    postOnlyKeys = DEFAULT_POST_ONLY_KEYS,
    loadingMessage = 'Initializing WebGPU & baking 3D volume…',
    presetFlightSec = 1.2,
    initState = null,
    attachSky = null,
    onParamChange = null,
    onPresetBeforeParams = null,
    onPresetSelect = null,
    renderFrame = null,
    onTick = null,
    updateCamera = null,
    onExtraAction = null,
    onKeyDown = null,
    setStateCustom = null,
    getStateExtra = null,
    getDiagnosticsExtra = null,
    extraApi = null,
    onReady = null,
    sonification = null,
  } = config;

  const canvas = document.getElementById(canvasId);
  if (!canvas) {
    console.error(`${logPrefix} Missing <canvas id="${canvasId}"> element.`);
    return null;
  }

  const baseDefaults = createInitialState();
  const state = createInitialState();
  if (typeof initState === 'function') initState(state);
  if (!('autoExposure' in baseDefaults)) baseDefaults.autoExposure = false;
  if (!('exposureEvBias' in baseDefaults)) baseDefaults.exposureEvBias = 0.0;
  if (!('autoExposure' in state)) state.autoExposure = false;
  if (!('exposureEvBias' in state)) state.exposureEvBias = 0.0;
  const effectivePostOnlyKeys = new Set([...postOnlyKeys, 'autoExposure', 'exposureEvBias']);

  const urlState =
    typeof window !== 'undefined'
      ? parseUrlState(window.location?.search, window.location?.hash)
      : { hasState: false, presetId: null, tour: null, camera: null, params: null };
  const graphicsPrefs = loadGraphicsPrefs();

  initLiquidGlass();

  const simSwitcher = mountSimSwitcher({
    currentSimId: simId,
  });
  registerObservatorySw();

  const initialPreset =
    (urlState.presetId && getPresetById(urlState.presetId)) ||
    getPresetById(state.presetId) ||
    presets[0];

  if (graphicsPrefs.hasStoredPrefs) {
    if (graphicsPrefs.resolutionScale !== null && 'resolutionScale' in state) {
      state.resolutionScale = graphicsPrefs.resolutionScale;
    }
    if (graphicsPrefs.quality !== null && 'quality' in state) {
      state.quality = graphicsPrefs.quality;
    }
  }

  let renderer = null;
  let camera = null;
  let hud = null;
  let resizeObserver = null;

  let simTime = 0;
  let fpsSmoothed = 0;
  let fpsInitialized = false;
  const fpsRing = new Float64Array(FPS_RING_SIZE);
  let fpsHead = 0;
  let fpsCount = 0;
  let lastFrameTime = performance.now();
  let lastSubmitTime = 0;
  let lastTelemetryPush = 0;
  let skyLoadPromise = Promise.resolve(null);
  let contextLost = false;
  let rendererGeneration = 0;
  let dprCap = clampDprCap(graphicsPrefs.dprCap, 1.5);
  let interactiveDragScale = Boolean(graphicsPrefs.interactiveDragScale);
  let reducedGlass = Boolean(graphicsPrefs.reducedGlass);
  let qualityProfile =
    graphicsPrefs.profileId ||
    inferQualityProfile({
      quality: state.quality ?? 1,
      resolutionScale: state.resolutionScale ?? 1.0,
      dprCap,
    });
  let isPointerDragging = false;
  let perfDragCheckbox = null;
  let perfGlassCheckbox = null;
  let syncAutoExposureUi = null;
  let profileControlBinding = null;
  let dprControlBinding = null;
  let tourBtn = null;
  let drawerTourBtn = null;
  let recBtn = null;
  let drawerRecBtn = null;
  let recStatusEl = null;
  let recPillEl = null;
  let recPillTextEl = null;
  let audioBtn = null;
  let drawerAudioBtn = null;
  let audioStatusEl = null;
  let cinemaBtn = null;
  let drawerCinemaBtn = null;
  let cinemaPillEl = null;
  let cinemaPillTextEl = null;
  let toastEl = null;
  let toastTimer = null;
  const cinemaCapture = {
    active: false,
    finalizing: false,
    targetSamples: MAX_PROGRESSIVE_SAMPLES,
    collectedSamples: 0,
    download: true,
    prevPaused: false,
    prevAutoOrbit: false,
    resolve: null,
  };
  const frameRenderOpts = { dt: 0, effectiveResolutionScale: 1.0 };
  const runtimeErrors = [];

  if (typeof document !== 'undefined') {
    document.body?.classList.toggle('reduced-glass', reducedGlass);
  }

  function showToast(msg, durationMs = 2800) {
    if (typeof document === 'undefined') return;
    if (!toastEl) {
      toastEl = document.createElement('div');
      toastEl.id = 'obs-toast';
      toastEl.className = 'obs-toast glass-surface';
      toastEl.setAttribute('role', 'status');
      toastEl.setAttribute('aria-live', 'polite');
      toastEl.hidden = true;
      document.getElementById('hud-chrome')?.appendChild(toastEl) || document.body?.appendChild(toastEl);
    }
    toastEl.textContent = String(msg);
    toastEl.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      if (toastEl) toastEl.hidden = true;
    }, durationMs);
  }

  function persistGraphics({ profileOverride = null } = {}) {
    qualityProfile =
      profileOverride ||
      inferQualityProfile({
        quality: state.quality ?? 1,
        resolutionScale: state.resolutionScale ?? 1.0,
        dprCap,
      });
    saveGraphicsPrefs({
      profileId: qualityProfile,
      quality: typeof state.quality === 'number' ? state.quality : null,
      resolutionScale: typeof state.resolutionScale === 'number' ? state.resolutionScale : null,
      dprCap,
      interactiveDragScale,
      reducedGlass,
    });
    profileControlBinding?.set(qualityProfile);
    dprControlBinding?.set(dprCap);
  }

  function setInteractiveDragScale(enabled, { persist = true, syncUi = true } = {}) {
    interactiveDragScale = Boolean(enabled);
    if (persist) persistGraphics();
    if (syncUi && perfDragCheckbox) perfDragCheckbox.checked = interactiveDragScale;
    if (!interactiveDragScale && renderer) {
      renderer.resize(state.resolutionScale, dprCap);
    }
    return interactiveDragScale;
  }

  function setReducedGlass(enabled, { persist = true, syncUi = true } = {}) {
    reducedGlass = Boolean(enabled);
    if (typeof document !== 'undefined') {
      document.body?.classList.toggle('reduced-glass', reducedGlass);
    }
    if (persist) persistGraphics();
    if (syncUi && perfGlassCheckbox) perfGlassCheckbox.checked = reducedGlass;
    return reducedGlass;
  }

  function setDprCap(nextCap, { persist = true } = {}) {
    dprCap = clampDprCap(nextCap, 1.5);
    if (renderer) {
      renderer.resize(state.resolutionScale, dprCap);
      if (state.paused && camera) {
        ctx.renderImmediate({ dt: 0, isMotion: false });
      }
      ctx.pushTelemetry();
    }
    if (persist) persistGraphics();
    else dprControlBinding?.set(dprCap);
    return dprCap;
  }

  function setQualityProfile(profileId, { persist = true } = {}) {
    const profile = GRAPHICS_PROFILES[String(profileId || '').toLowerCase()];
    if (!profile) return null;
    dprCap = profile.dprCap;
    setInteractiveDragScale(profile.interactiveDragScale, { persist: false, syncUi: true });
    setReducedGlass(profile.reducedGlass, { persist: false, syncUi: true });
    if ('quality' in state) {
      state.quality = profile.quality;
      hud?.syncState({ quality: state.quality });
    }
    if ('resolutionScale' in state) {
      state.resolutionScale = profile.resolutionScale;
      hud?.syncState({ resolutionScale: state.resolutionScale });
    }
    if (renderer) {
      renderer.resize(state.resolutionScale, dprCap);
      resetRendererAccumulationCompat(renderer, true);
      if (state.paused && camera) {
        ctx.renderImmediate({ dt: 0, isMotion: false });
      }
      ctx.pushTelemetry();
    }
    if (persist) persistGraphics({ profileOverride: profile.id });
    else {
      qualityProfile = profile.id;
      profileControlBinding?.set(profile.id);
      dprControlBinding?.set(dprCap);
    }
    showToast(`Graphics profile: ${profile.label}`);
    return profile.id;
  }

  if (typeof window !== 'undefined') {
    window.addEventListener(
      'pointerdown',
      (ev) => {
        if (ev.target === canvas) {
          isPointerDragging = true;
        }
      },
      { passive: true }
    );
    const endPointerDrag = () => {
      if (isPointerDragging) {
        isPointerDragging = false;
      }
    };
    window.addEventListener('pointerup', endPointerDrag, { passive: true });
    window.addEventListener('pointercancel', endPointerDrag, { passive: true });
    window.addEventListener('blur', endPointerDrag, { passive: true });
  }

  window.addEventListener('error', (ev) => {
    runtimeErrors.push(String(ev?.message || ev?.error || 'Window error'));
  });
  window.addEventListener('unhandledrejection', (ev) => {
    runtimeErrors.push(String(ev?.reason?.message || ev?.reason || 'Unhandled rejection'));
  });

  const ctx = {
    get state() { return state; },
    get camera() { return camera; },
    get renderer() { return renderer; },
    get hud() { return hud; },
    get canvas() { return canvas; },
    get simTime() { return simTime; },
    set simTime(v) { simTime = v; },
    get fpsSmoothed() { return fpsSmoothed; },
    get rendererGeneration() { return rendererGeneration; },
    get runtimeErrors() { return runtimeErrors; },
    buildTelemetry: () =>
      buildTelemetry({ state, camera, renderer, fpsSmoothed, simTime }),
    pushTelemetry: () => {
      hud?.updateTelemetry(ctx.buildTelemetry(), state);
    },
    renderImmediate: (options = {}) => {
      if (!renderer || !camera) return;
      const camData = getCameraMatricesCompat(camera);
      renderer.post?.setCameraFrame?.(camData);
      const effScale = Number(options.effectiveResolutionScale ?? state.resolutionScale) || 1.0;
      const merged = { forceComposite: true, effectiveResolutionScale: effScale, ...options };
      if (typeof renderFrame === 'function') {
        renderFrame(renderer, state, camData, simTime, merged, ctx);
      } else {
        renderer.render(state, camData, simTime, merged);
      }
    },
    handleAction: (actionName, payload) => handleAction(actionName, payload),
  };

  function resetFpsTracker() {
    fpsHead = 0;
    fpsCount = 0;
    fpsSmoothed = 0;
    fpsInitialized = false;
    lastSubmitTime = 0;
  }

  function defaultAttachSky(targetRenderer, generation) {
    hud.setSkyStatus('Procedural Sky');
    const loader = loadSkyTexture(
      targetRenderer.device,
      (tex, w, h, m) => targetRenderer.generateMipmaps(tex, w, h, m)
    );

    return loader
      .then((result) => {
        if (generation !== rendererGeneration || targetRenderer._disposed) {
          defaultDisposeOrphanedSky(result);
          return null;
        }
        targetRenderer.setSkyTexture(result);
        hud.setSkyStatus(result?.isRealMap ? '4K Milky Way' : 'Procedural Sky');
        if (state.paused && camera && !targetRenderer._disposed) {
          ctx.renderImmediate({ dt: 0, isMotion: false });
        }
        return result;
      })
      .catch((err) => {
        if (generation === rendererGeneration && !targetRenderer._disposed) {
          console.warn(`${logPrefix} Async sky texture load failed:`, err);
          hud.setSkyStatus('Procedural Sky');
        }
        return null;
      });
  }

  async function initRenderer() {
    const gen = ++rendererGeneration;
    hud.setError?.(null);
    hud.setLoading?.(true, loadingMessage);

    try {
      if (typeof navigator === 'undefined' || !navigator.gpu) {
        const missingErr = new Error('WebGPU is not supported or enabled in this browser.');
        missingErr.code = 'NO_NAVIGATOR_GPU';
        throw missingErr;
      }

      const gpuRenderer = await Renderer.create(canvas, {
        onDeviceLost: (info) => {
          if (gen !== rendererGeneration || gpuRenderer._disposed) return;
          contextLost = true;
          canvas.style.visibility = 'hidden';
          hud.setError?.(
            buildWebGPUErrorDiagnostic(info?.message || 'WebGPU device lost', {
              isDeviceLost: true,
              lostReason: info?.reason || 'unknown',
            })
          );
        },
      });

      if (!gpuRenderer.getAllShadersCompiled()) {
        const errSummary =
          gpuRenderer.errors.join('\n') || 'One or more WebGPU WGSL shaders failed to compile.';
        gpuRenderer.dispose();
        const compileErr = new Error(errSummary);
        compileErr.code = 'INIT_FAILED';
        throw compileErr;
      }

      renderer = gpuRenderer;
      contextLost = false;
      resetFpsTracker();

      if (!camera) {
        camera = createCamera(canvas, initialPreset.camera, ctx);
      } else {
        setCameraCanvasCompat(camera, canvas);
      }

      renderer.resize(state.resolutionScale, dprCap);
      renderer.setProfilerEnabled?.(profilerOpen);
      const hasProbe = typeof renderer.setCursorProbeEnabled === 'function';
      if (perfProbeRow) perfProbeRow.hidden = !hasProbe;
      if (hasProbe) {
        renderer.setCursorProbeEnabled(cursorProbeOpen);
      } else if (cursorProbeOpen) {
        cursorProbeOpen = false;
        cursorProbeOverlay.setVisible(false);
      }
      ctx.renderImmediate({ dt: 0, isMotion: false });
      skyLoadPromise =
        typeof attachSky === 'function'
          ? attachSky(renderer, gen, ctx)
          : defaultAttachSky(renderer, gen);

      hud.setError?.(null);
      hud.setLoading?.(false);
      ctx.pushTelemetry();
      return { ok: true };
    } catch (err) {
      const diag = buildWebGPUErrorDiagnostic(err);
      runtimeErrors.push(diag.detail || diag.summary);
      canvas.style.visibility = 'hidden';
      hud.setLoading?.(false);
      hud.setError?.(diag);
      console.error(`${logPrefix} WebGPU initialization failed:`, err);
      return { ok: false, error: diag };
    }
  }

  function applyParamChange(key, value, { syncUi = false } = {}) {
    if (key === 'interactiveDragScale') {
      setInteractiveDragScale(value, { persist: true, syncUi });
      return;
    }
    if (key === 'reducedGlass') {
      setReducedGlass(value, { persist: true, syncUi });
      return;
    }
    if (key === 'dprCap') {
      setDprCap(value, { persist: true });
      return;
    }
    if (key === 'qualityProfile') {
      setQualityProfile(value, { persist: true });
      return;
    }

    if (typeof onParamChange === 'function') {
      const handled = onParamChange(key, value, { syncUi }, ctx);
      if (handled === true) {
        if (key === 'resolutionScale') {
          renderer?.resize(state.resolutionScale, dprCap);
          persistGraphics();
        } else if (key === 'quality') {
          persistGraphics();
        }
        return;
      }
    }

    if (!(key in state) && key !== 'skyRotation' && key !== 'skyRotationA' && key !== 'skyRotationB') {
      return;
    }

    if (
      (key === 'skyRotation' || key === 'skyRotationA' || key === 'skyRotationB') &&
      Array.isArray(value)
    ) {
      state[key] = [Number(value[0]) || 0, Number(value[1]) || 0];
    } else if (typeof state[key] === 'boolean') {
      state[key] = Boolean(value);
    } else if (typeof state[key] === 'number') {
      const num = Number(value);
      if (!Number.isFinite(num)) return;
      state[key] = key === 'exposureEvBias' ? Math.min(3.0, Math.max(-3.0, num)) : num;
    } else {
      state[key] = value;
    }

    if (renderer) {
      if (key === 'resolutionScale') {
        if (cinemaCapture.active) cancelCinemaCapture('Cinema Capture cancelled (resolution changed)');
        renderer.resize(state.resolutionScale, dprCap);
      } else if (effectivePostOnlyKeys.has(key)) {
        renderer.markPostDirty?.();
      } else if (key !== 'paused' && key !== 'autoOrbit') {
        if (cinemaCapture.active) cancelCinemaCapture('Cinema Capture cancelled (parameter changed)');
        resetRendererAccumulationCompat(renderer, true);
      }
    }

    if (key === 'resolutionScale' || key === 'quality') {
      persistGraphics();
    }

    if (syncUi && hud) {
      hud.syncState({ [key]: state[key] });
    }
    if (key === 'autoExposure' || key === 'exposureEvBias') {
      syncAutoExposureUi?.();
    }
  }

  function selectPreset(presetId, { instant = false, preserveDisplayPrefs = false } = {}) {
    const preset = getPresetById(presetId);
    if (!preset) return false;

    if (cinemaCapture.active) {
      cancelCinemaCapture(null);
    }

    const prevQuality = state.quality;
    const prevResScale = state.resolutionScale;
    state.presetId = preset.id;
    onPresetBeforeParams?.(preset, { instant }, ctx);

    for (const [k, v] of Object.entries(preset.params)) {
      if (
        (k === 'skyRotation' || k === 'skyRotationA' || k === 'skyRotationB') &&
        Array.isArray(v)
      ) {
        state[k] = [...v];
      } else {
        state[k] = v;
      }
    }

    if (preserveDisplayPrefs) {
      if (typeof prevQuality === 'number') state.quality = prevQuality;
      if (typeof prevResScale === 'number') state.resolutionScale = prevResScale;
    }

    if (typeof preset.camera?.autoOrbit === 'boolean') {
      state.autoOrbit = preset.camera.autoOrbit;
    }

    const handledCam = onPresetSelect?.(preset, { instant }, ctx);
    if (handledCam !== true && camera) {
      applyCameraPoseCompat(camera, preset.camera, instant ? 0 : presetFlightSec);
    }

    renderer?.resize(state.resolutionScale, dprCap);
    resetRendererAccumulationCompat(renderer, true);
    physicsTour.setPreset(preset.id);
    helpMenu?.syncPreset(preset.id);

    if (hud) {
      hud.syncState(state);
      hud.setActivePreset(preset.id);
    }
    syncAutoExposureUi?.();

    if (instant && renderer && camera) {
      ctx.renderImmediate({ dt: 0, isMotion: false });
      ctx.pushTelemetry();
    }

    return true;
  }

  async function handleScreenshot() {
    if (!renderer || !camera) return;
    try {
      const blob = await renderer.capturePNG(state, getCameraMatricesCompat(camera), simTime);
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      downloadBlob(blob, `${screenshotPrefix}-${state.presetId}-${stamp}.png`);
    } catch (err) {
      console.error(`${logPrefix} Screenshot failed:`, err);
      runtimeErrors.push(String(err?.message || err));
    }
  }

  function syncCinemaCaptureUi() {
    const active = cinemaCapture.active;
    const count = cinemaCapture.collectedSamples;
    const target = cinemaCapture.targetSamples;
    if (cinemaBtn) {
      cinemaBtn.classList.toggle('is-capturing', active);
      cinemaBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (drawerCinemaBtn) {
      drawerCinemaBtn.classList.toggle('is-active', active);
      drawerCinemaBtn.textContent = active
        ? cinemaCapture.finalizing
          ? `Encoding PNG (${target}/${target})…`
          : `Cancel Cinema Capture (${count}/${target})`
        : `Cinema Capture ${MAX_PROGRESSIVE_SAMPLES}× PNG (Shift+P)`;
    }
    if (cinemaPillEl && cinemaPillTextEl) {
      cinemaPillEl.hidden = !active;
      if (active) {
        cinemaPillTextEl.textContent = cinemaCapture.finalizing
          ? `CINEMA ${target}/${target} · Encoding PNG…`
          : `CINEMA ${count}/${target} · rgba32float`;
      }
    }
  }

  function cancelCinemaCapture(reason = 'Cinema Capture cancelled') {
    if (!cinemaCapture.active) return false;
    const resolve = cinemaCapture.resolve;
    const prevPaused = cinemaCapture.prevPaused;
    const prevAutoOrbit = cinemaCapture.prevAutoOrbit;
    cinemaCapture.active = false;
    cinemaCapture.finalizing = false;
    cinemaCapture.collectedSamples = 0;
    cinemaCapture.resolve = null;

    state.paused = prevPaused;
    state.autoOrbit = prevAutoOrbit;
    hud?.syncState({ paused: state.paused, autoOrbit: state.autoOrbit });
    if (!state.paused) {
      renderer?.post?.releaseCinemaAccum?.();
    }
    syncCinemaCaptureUi();
    if (reason) showToast(reason);
    resolve?.(null);
    return true;
  }

  async function finalizeCinemaCapture() {
    if (!cinemaCapture.active) return;
    const resolve = cinemaCapture.resolve;
    const prevPaused = cinemaCapture.prevPaused;
    const prevAutoOrbit = cinemaCapture.prevAutoOrbit;
    const targetSamples = cinemaCapture.targetSamples;
    const shouldDownload = cinemaCapture.download;
    const losslessF32 = Boolean(renderer?.post?.cinemaAccumActive);

    let result = null;
    try {
      const blob = await renderer.capturePNG(state, getCameraMatricesCompat(camera), simTime);
      if (shouldDownload && blob) {
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
        downloadBlob(blob, `${screenshotPrefix}-${state.presetId}-cinema-${targetSamples}spp-${stamp}.png`);
      }
      result = {
        blob,
        samples: targetSamples,
        width: renderer?.width || 0,
        height: renderer?.height || 0,
        losslessF32,
      };
      showToast(
        `Cinema Capture saved (${targetSamples}× ${losslessF32 ? 'rgba32float' : 'TAA'} PNG)`
      );
    } catch (err) {
      console.error(`${logPrefix} Cinema Capture failed:`, err);
      runtimeErrors.push(String(err?.message || err));
      showToast(`Cinema Capture failed: ${err?.message || err}`);
    } finally {
      cinemaCapture.active = false;
      cinemaCapture.finalizing = false;
      cinemaCapture.collectedSamples = 0;
      cinemaCapture.resolve = null;
      state.paused = prevPaused;
      state.autoOrbit = prevAutoOrbit;
      hud?.syncState({ paused: state.paused, autoOrbit: state.autoOrbit });
      if (!state.paused) {
        renderer?.post?.releaseCinemaAccum?.();
      }
      syncCinemaCaptureUi();
      resolve?.(result);
    }
  }

  function startCinemaCapture({ samples = MAX_PROGRESSIVE_SAMPLES, download = true } = {}) {
    if (cinemaRecorder.isRecording()) {
      showToast('Stop Cinema Recorder before Cinema Capture');
      return Promise.resolve(null);
    }
    if (!renderer || !camera || contextLost) {
      return Promise.resolve(null);
    }
    if (cinemaCapture.active) {
      if (!cinemaCapture.finalizing) {
        cancelCinemaCapture('Cinema Capture cancelled');
      }
      return Promise.resolve(null);
    }

    const parsedSamples = Math.round(Number(samples) || MAX_PROGRESSIVE_SAMPLES);
    const targetSamples = Math.max(1, Math.min(MAX_PROGRESSIVE_SAMPLES, parsedSamples));
    cinemaCapture.active = true;
    cinemaCapture.finalizing = false;
    cinemaCapture.targetSamples = targetSamples;
    cinemaCapture.collectedSamples = 0;
    cinemaCapture.download = Boolean(download);
    cinemaCapture.prevPaused = Boolean(state.paused);
    cinemaCapture.prevAutoOrbit = Boolean(state.autoOrbit);

    state.paused = true;
    state.autoOrbit = false;
    hud?.syncState({ paused: true, autoOrbit: false });
    resetRendererAccumulationCompat(renderer, true);
    renderer.post?.releaseCinemaAccum?.();
    syncCinemaCaptureUi();

    return new Promise((resolve) => {
      cinemaCapture.resolve = resolve;
    });
  }

  let physicsTour = null;
  let helpMenu = null;
  let profilerOpen = false;
  let perfProfilerCheckbox = null;
  const profilerOverlay = createGpuProfilerOverlay(document.body);
  profilerOverlay.onClose(() => {
    profilerOpen = false;
    if (perfProfilerCheckbox) perfProfilerCheckbox.checked = false;
    renderer?.setProfilerEnabled?.(false);
  });

  function toggleProfiler(forceVisible) {
    profilerOpen = typeof forceVisible === 'boolean' ? forceVisible : !profilerOpen;
    if (perfProfilerCheckbox) perfProfilerCheckbox.checked = profilerOpen;
    profilerOverlay.setVisible(profilerOpen);
    renderer?.setProfilerEnabled?.(profilerOpen);
    if (profilerOpen && renderer?.getProfilerMetrics) {
      profilerOverlay.update(renderer.getProfilerMetrics());
    }
    return profilerOpen;
  }

  let cursorProbeOpen = false;
  let perfProbeCheckbox = null;
  let perfProbeRow = null;
  const cursorProbeOverlay = createCursorProbeOverlay(document.body, { simId });
  cursorProbeOverlay.onClose(() => {
    cursorProbeOpen = false;
    if (perfProbeCheckbox) perfProbeCheckbox.checked = false;
    renderer?.setCursorProbeEnabled?.(false);
  });

  function toggleCursorProbe(forceVisible) {
    const supported = typeof renderer?.setCursorProbeEnabled === 'function';
    const next = typeof forceVisible === 'boolean' ? forceVisible : !cursorProbeOpen;
    cursorProbeOpen = supported ? next : false;
    if (perfProbeCheckbox) perfProbeCheckbox.checked = cursorProbeOpen;
    cursorProbeOverlay.setVisible(cursorProbeOpen);
    if (supported) {
      renderer.setCursorProbeEnabled(cursorProbeOpen);
      if (cursorProbeOpen && renderer.getCursorProbeReading) {
        cursorProbeOverlay.update(renderer.getCursorProbeReading());
      }
    }
    return cursorProbeOpen;
  }

  const audioEngine = sonification
    ? createSonificationEngine({
        simId,
        onStateChange: (audioState) => syncAudioUi(audioState),
      })
    : null;

  function syncAudioUi(audioState) {
    const active = Boolean(audioState?.enabled);
    if (audioBtn) {
      audioBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (drawerAudioBtn) {
      drawerAudioBtn.classList.toggle('is-active', active);
      drawerAudioBtn.textContent = active ? 'Mute Audio (M)' : 'Enable Audio (M)';
    }
    if (audioStatusEl) {
      audioStatusEl.textContent = active
        ? audioState.readout || `${sonification?.label || 'Sonification'} active`
        : `${sonification?.label || 'Sonification'} muted`;
    }
  }

  function syncTourUi(isOpen) {
    if (tourBtn) tourBtn.setAttribute('aria-pressed', isOpen ? 'true' : 'false');
    if (drawerTourBtn) {
      drawerTourBtn.classList.toggle('is-active', isOpen);
      drawerTourBtn.textContent = isOpen ? 'Hide Physics Tour (I)' : 'Physics Tour (I)';
    }
  }

  function syncRecorderUi(recState) {
    const isRec = Boolean(recState?.active);
    if (recBtn) {
      recBtn.classList.toggle('is-recording', isRec);
      recBtn.setAttribute('aria-pressed', isRec ? 'true' : 'false');
    }
    if (drawerRecBtn) {
      drawerRecBtn.classList.toggle('is-recording', isRec);
      drawerRecBtn.textContent = isRec ? 'Stop Recording (V)' : 'Start Recording (V)';
    }
    if (recStatusEl) {
      recStatusEl.textContent = isRec
        ? recState.format === 'frames'
          ? `Rendering frame ${recState.frameIndex}/${recState.totalFrames}…`
          : `Recording ${recState.elapsedSec.toFixed(1)}s / ${recState.durationSec}s (${recState.mode})…`
        : `${recState.evolutionLabel} ready`;
    }
    if (recPillEl && recPillTextEl) {
      recPillEl.hidden = !isRec;
      if (isRec) {
        recPillTextEl.textContent =
          recState.format === 'frames'
            ? `REC PNG ${recState.frameIndex}/${recState.totalFrames}`
            : `REC ${recState.elapsedSec.toFixed(1)}s / ${recState.durationSec}s`;
      }
    }
  }

  function getShareUrl(opts = {}) {
    if (typeof window === 'undefined') return '';
    const activePreset = getPresetById(state.presetId);
    const baseParams = activePreset ? { ...baseDefaults, ...activePreset.params } : baseDefaults;
    return buildShareableUrl(window.location.href, {
      presetId: state.presetId || null,
      cameraState: camera ? camera.getState() : null,
      state,
      baseParams,
      tourOpen: Boolean(opts.includeTour ?? physicsTour?.isOpen?.()),
    });
  }

  async function copyShareUrl() {
    const shareUrl = getShareUrl();
    if (!shareUrl) return '';
    try {
      window.history?.replaceState?.(null, '', shareUrl);
    } catch {
      // Ignore history API limits
    }
    try {
      await navigator.clipboard?.writeText?.(shareUrl);
      showToast('Shareable state URL copied to clipboard');
    } catch {
      showToast('URL updated in address bar');
    }
    return shareUrl;
  }

  const cinemaRecorder = createCinemaRecorder({
    simId,
    screenshotPrefix,
    getCanvas: () => canvas,
    getState: () => state,
    getCamera: () => camera,
    getRenderer: () => renderer,
    getSimTime: () => simTime,
    setSimTime: (v) => {
      simTime = v;
    },
    stepSimulation: (dt) => {
      if (typeof onTick === 'function') {
        onTick(dt, ctx);
      } else if (!state.paused) {
        simTime += dt;
      }
      if (typeof updateCamera === 'function') {
        updateCamera(camera, dt, state, ctx);
      } else {
        camera?.update(dt, { paused: state.paused, autoOrbit: state.autoOrbit });
      }
    },
    renderImmediate: (opts) => ctx.renderImmediate(opts),
    handleAction: (name, p) => handleAction(name, p),
    applyParamChange: (k, v, o) => applyParamChange(k, v, o),
    downloadBlob,
    onStateChange: syncRecorderUi,
    onToast: (msg) => showToast(msg),
  });

  function handleAction(actionName, payload) {
    if (typeof onExtraAction === 'function') {
      const handled = onExtraAction(actionName, payload, ctx);
      if (handled === true) return;
    }

    switch (actionName) {
      case 'togglePause':
        state.paused = !state.paused;
        hud?.syncState({ paused: state.paused });
        break;

      case 'toggleAutoOrbit':
        state.autoOrbit = !state.autoOrbit;
        hud?.syncState({ autoOrbit: state.autoOrbit });
        break;

      case 'resetCamera': {
        if (cinemaCapture.active) cancelCinemaCapture(null);
        const active = getPresetById(state.presetId) || presets[0];
        applyCameraPoseCompat(camera, active.camera, 1.0);
        break;
      }

      case 'screenshot':
        handleScreenshot();
        break;

      case 'cinemaCapture':
        void startCinemaCapture(payload && typeof payload === 'object' ? payload : {});
        break;

      case 'toggleHud': {
        const hudVisible = hud?.toggleHud();
        if (typeof hudVisible === 'boolean') {
          const isHidden = !hudVisible;
          profilerOverlay.setHudHidden(isHidden);
          cursorProbeOverlay.setHudHidden(isHidden);
          if (isHidden) {
            helpMenu?.close({ returnFocus: false });
          }
        }
        break;
      }

      case 'toggleHelp':
        helpMenu?.toggle(typeof payload === 'boolean' ? payload : undefined);
        break;

      case 'toggleControls': {
        const drawer = document.getElementById('controls-drawer');
        if (drawer?.classList.contains('is-open')) {
          document.getElementById('controls-close')?.click();
        } else {
          document.getElementById('controls-toggle')?.click();
        }
        break;
      }

      case 'toggleProfiler':
        toggleProfiler(typeof payload === 'boolean' ? payload : undefined);
        break;

      case 'toggleCursorProbe':
        toggleCursorProbe(typeof payload === 'boolean' ? payload : undefined);
        break;

      case 'togglePhysicsTour':
        physicsTour?.toggle(typeof payload === 'boolean' ? payload : undefined);
        break;

      case 'stepPhysicsTour':
        physicsTour?.step(Number(payload) || 1);
        break;

      case 'toggleRecording':
        if (cinemaRecorder.isRecording()) {
          cinemaRecorder.stop();
        } else {
          void cinemaRecorder.start(payload && typeof payload === 'object' ? payload : {});
        }
        break;

      case 'copyShareUrl':
        void copyShareUrl();
        break;

      case 'toggleAudio':
        if (audioEngine) {
          const nextAudio = audioEngine.toggle(
            typeof payload === 'boolean' ? payload : undefined
          );
          if (nextAudio) {
            const audioPayload = sonification?.getFramePayload?.(ctx) || { state };
            audioEngine.update(audioPayload);
          }
          showToast(
            nextAudio
              ? `${sonification?.label || 'Sonification'} enabled`
              : `${sonification?.label || 'Sonification'} muted`
          );
        }
        break;

      default:
        break;
    }
  }

  hud = createHUD({
    state,
    presets,
    onParamChange: (key, value) => applyParamChange(key, value, { syncUi: false }),
    onPresetSelect: (presetId) => selectPreset(presetId, { instant: false }),
    onAction: handleAction,
  });

  physicsTour = createPhysicsTour({
    simId,
    getPresetId: () => state.presetId || initialPreset.id,
    getTelemetrySummary: () => {
      const t = ctx.buildTelemetry?.();
      if (!t) return '';
      const fpsStr = Number.isFinite(t.fps) ? `${Math.round(t.fps)} FPS` : '';
      return ['WebGPU', fpsStr].filter(Boolean).join(' · ');
    },
    onOpenChange: (isOpen) => {
      if (isOpen && typeof window !== 'undefined' && window.innerWidth <= 1280) {
        const drawer = document.getElementById('controls-drawer');
        if (drawer?.classList.contains('is-open')) {
          document.getElementById('controls-close')?.click();
        }
      }
      syncTourUi(isOpen);
    },
  });

  helpMenu = createHelpMenu({
    simId,
    presets,
    getActivePresetId: () => state.presetId || initialPreset.id,
    hasAudio: Boolean(audioEngine),
    audioLabel: sonification?.label || '',
    onSelectPreset: (presetId) => selectPreset(presetId, { instant: false }),
    onAction: handleAction,
    onOpenChange: (isOpen) => {
      if (isOpen) {
        const drawer = document.getElementById('controls-drawer');
        if (drawer?.classList.contains('is-open')) {
          document.getElementById('controls-close')?.click();
        }
        simSwitcher.close?.();
        const hudChromeEl = document.getElementById('hud-chrome');
        if (hudChromeEl?.classList.contains('is-hud-hidden')) {
          const hudVisible = hud?.toggleHud(true);
          if (typeof hudVisible === 'boolean') {
            profilerOverlay.setHudHidden(!hudVisible);
            cursorProbeOverlay.setHudHidden(!hudVisible);
          }
        }
      }
    },
  });

  if (typeof document !== 'undefined') {
    document.getElementById('controls-toggle')?.addEventListener('click', () => {
      if (helpMenu?.isOpen()) helpMenu.close({ returnFocus: false });
      if (typeof window !== 'undefined' && window.innerWidth <= 1280 && physicsTour?.isOpen()) {
        physicsTour.setOpen(false);
      }
    });
    simSwitcher.trigger?.addEventListener('click', () => {
      if (simSwitcher.isOpen() && helpMenu?.isOpen()) {
        helpMenu.close({ returnFocus: false });
      }
    });
  }

  if (typeof document !== 'undefined') {
    const makeDrawerSegmented = (parent, id, labelText, options, initialVal, onSelect) => {
      const row = document.createElement('div');
      row.className = 'control-row';
      const labelId = `${id}-label`;
      const lbl = document.createElement('span');
      lbl.id = labelId;
      lbl.className = 'control-label';
      lbl.textContent = labelText;
      const group = document.createElement('div');
      group.id = id;
      group.className = 'segmented-group';
      group.style.setProperty('--seg-cols', String(options.length));
      group.setAttribute('role', 'radiogroup');
      group.setAttribute('aria-labelledby', labelId);

      const buttons = [];
      const matches = (a, b) =>
        typeof a === 'number' ? Math.abs(a - Number(b)) < 1e-4 : String(a) === String(b);

      const syncVal = (val) => {
        for (const entry of buttons) {
          entry.btn.setAttribute('aria-checked', matches(entry.value, val) ? 'true' : 'false');
        }
      };

      for (const opt of options) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.id = `${id}-${opt.value}`;
        btn.className = 'segmented-btn';
        btn.setAttribute('role', 'radio');
        btn.setAttribute('aria-checked', 'false');
        btn.textContent = opt.label;
        btn.addEventListener('click', () => {
          syncVal(opt.value);
          onSelect(opt.value);
        });
        buttons.push({ btn, value: opt.value });
        group.appendChild(btn);
      }

      syncVal(initialVal);
      row.append(lbl, group);
      parent.appendChild(row);
      return { set: syncVal };
    };

    const hudChromeEl = document.getElementById('hud-chrome');
    if (hudChromeEl && !document.getElementById('rec-indicator')) {
      recPillEl = document.createElement('div');
      recPillEl.id = 'rec-indicator';
      recPillEl.className = 'rec-indicator glass-surface';
      recPillEl.hidden = true;
      const dot = document.createElement('span');
      dot.className = 'rec-dot';
      dot.setAttribute('aria-hidden', 'true');
      recPillTextEl = document.createElement('span');
      recPillTextEl.className = 'tabular';
      recPillTextEl.textContent = 'REC';
      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'rec-stop-btn';
      stopBtn.textContent = 'Stop';
      stopBtn.addEventListener('click', () => cinemaRecorder.stop());
      recPillEl.append(dot, recPillTextEl, stopBtn);
      hudChromeEl.appendChild(recPillEl);
    }

    if (hudChromeEl && !document.getElementById('cinema-capture-indicator')) {
      cinemaPillEl = document.createElement('div');
      cinemaPillEl.id = 'cinema-capture-indicator';
      cinemaPillEl.className = 'cinema-capture-indicator glass-surface';
      cinemaPillEl.hidden = true;
      const dot = document.createElement('span');
      dot.className = 'cinema-capture-dot';
      dot.setAttribute('aria-hidden', 'true');
      cinemaPillTextEl = document.createElement('span');
      cinemaPillTextEl.className = 'tabular';
      cinemaPillTextEl.textContent = `CINEMA 0/${MAX_PROGRESSIVE_SAMPLES} · rgba32float`;
      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'cinema-capture-cancel-btn';
      cancelBtn.textContent = 'Cancel';
      cancelBtn.addEventListener('click', () => cancelCinemaCapture('Cinema Capture cancelled'));
      cinemaPillEl.append(dot, cinemaPillTextEl, cancelBtn);
      hudChromeEl.appendChild(cinemaPillEl);
    }

    const transportStrip = document.querySelector('.transport-strip');
    const screenshotBtn = document.getElementById('btn-screenshot');
    if (transportStrip && !document.getElementById('btn-physics-tour')) {
      const makeDockIconBtn = (id, label, tooltipText, svgPathMarkup, actionName) => {
        const wrap = document.createElement('div');
        wrap.className = 'tooltip-wrap';
        const btn = document.createElement('button');
        btn.id = id;
        btn.type = 'button';
        btn.className = 'transport-btn is-icon-only';
        btn.setAttribute('aria-label', tooltipText);
        btn.setAttribute('aria-pressed', 'false');
        btn.innerHTML = `<svg class="icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">${svgPathMarkup}</svg>`;
        btn.addEventListener('click', () => handleAction(actionName));
        const tip = document.createElement('span');
        tip.role = 'tooltip';
        tip.className = 'action-tooltip';
        tip.textContent = tooltipText;
        wrap.append(btn, tip);
        return { wrap, btn };
      };

      const tourDock = makeDockIconBtn(
        'btn-physics-tour',
        'Tour',
        'Interactive Physics Tour (I)',
        '<circle cx="10" cy="10" r="7.2" /><circle cx="10" cy="6.6" r="0.9" fill="currentColor" stroke="none" /><path d="M10 9.4v4.4" stroke-linecap="round" />',
        'togglePhysicsTour'
      );
      tourBtn = tourDock.btn;

      const recDock = makeDockIconBtn(
        'btn-cinema-record',
        'Rec',
        'Cinema Recorder WebM / PNG Zip (V)',
        '<rect x="3" y="5.5" width="9.8" height="9" rx="1.8" /><path d="M12.8 8.4l4.2-2.2v7.6l-4.2-2.2z" stroke-linejoin="round" />',
        'toggleRecording'
      );
      recBtn = recDock.btn;

      const cinemaDock = makeDockIconBtn(
        'btn-cinema-capture',
        'Cinema',
        `Cinema Capture ${MAX_PROGRESSIVE_SAMPLES}× rgba32float PNG (Shift+P)`,
        '<rect x="2.8" y="4.2" width="14.4" height="11.6" rx="2" /><circle cx="10" cy="10" r="2.7" /><path d="M5.4 6.6h.8M13.8 6.6h.8" stroke-linecap="round" />',
        'cinemaCapture'
      );
      cinemaBtn = cinemaDock.btn;

      const shareDock = makeDockIconBtn(
        'btn-share-link',
        'Share',
        'Copy Shareable URL State (L)',
        '<path d="M8.5 11.5l3-3" stroke-linecap="round" /><path d="M7.2 8.2L5.6 9.8a3.2 3.2 0 1 0 4.5 4.5l1.6-1.6M12.8 11.8l1.6-1.6a3.2 3.2 0 0 0-4.5-4.5L8.3 7.3" stroke-linecap="round" />',
        'copyShareUrl'
      );

      let audioDock = null;
      if (audioEngine) {
        audioDock = makeDockIconBtn(
          'btn-audio-sonify',
          'Audio',
          `${sonification?.label || 'Audio Sonification'} (M)`,
          '<path d="M3.5 8.2h2.8l3.9-3.2v10l-3.9-3.2H3.5z" stroke-linejoin="round" /><path d="M13.2 7.3a3.8 3.8 0 0 1 0 5.4M15.4 5.2a6.8 6.8 0 0 1 0 9.6" stroke-linecap="round" />',
          'toggleAudio'
        );
        audioBtn = audioDock.btn;
      }

      const hideBtn = document.getElementById('btn-hide-hud');
      if (hideBtn && hideBtn.parentElement === transportStrip) {
        if (audioDock) transportStrip.insertBefore(audioDock.wrap, hideBtn);
        transportStrip.insertBefore(tourDock.wrap, hideBtn);
        transportStrip.insertBefore(cinemaDock.wrap, hideBtn);
        transportStrip.insertBefore(recDock.wrap, hideBtn);
        transportStrip.insertBefore(shareDock.wrap, hideBtn);
      } else if (screenshotBtn && screenshotBtn.nextSibling) {
        if (audioDock) transportStrip.insertBefore(audioDock.wrap, screenshotBtn.nextSibling);
        transportStrip.insertBefore(cinemaDock.wrap, screenshotBtn.nextSibling);
        transportStrip.insertBefore(tourDock.wrap, cinemaDock.wrap.nextSibling);
        transportStrip.insertBefore(recDock.wrap, tourDock.wrap.nextSibling);
        transportStrip.insertBefore(shareDock.wrap, recDock.wrap.nextSibling);
      } else {
        if (audioDock) transportStrip.appendChild(audioDock.wrap);
        transportStrip.append(cinemaDock.wrap, tourDock.wrap, recDock.wrap, shareDock.wrap);
      }
    }

    const exposureInputEl = document.getElementById('ctrl-exposure');
    const exposureRowEl = exposureInputEl?.closest?.('.control-row') || null;
    if (exposureRowEl && !document.getElementById('ctrl-auto-exposure')) {
      const autoRow = document.createElement('label');
      autoRow.id = 'row-auto-exposure';
      autoRow.className = 'control-label-row';
      autoRow.style.cursor = 'pointer';
      autoRow.htmlFor = 'ctrl-auto-exposure';
      const autoSpan = document.createElement('span');
      autoSpan.className = 'control-label';
      autoSpan.textContent = 'Auto Exposure';
      const autoCheckbox = document.createElement('input');
      autoCheckbox.type = 'checkbox';
      autoCheckbox.id = 'ctrl-auto-exposure';
      autoCheckbox.checked = Boolean(state.autoExposure);
      autoCheckbox.style.accentColor = 'var(--accent)';
      autoCheckbox.style.cursor = 'pointer';
      autoCheckbox.addEventListener('change', () => {
        applyParamChange('autoExposure', autoCheckbox.checked, { syncUi: false });
      });
      autoRow.append(autoSpan, autoCheckbox);

      const evRow = document.createElement('div');
      evRow.id = 'row-exposure-ev-bias';
      evRow.className = 'control-row';
      const evLabelRow = document.createElement('div');
      evLabelRow.className = 'control-label-row';
      const evLabel = document.createElement('label');
      evLabel.className = 'control-label';
      evLabel.htmlFor = 'ctrl-exposure-ev-bias';
      evLabel.textContent = 'Auto EV Bias';
      const evOut = document.createElement('output');
      evOut.className = 'control-value tabular';
      evOut.htmlFor = 'ctrl-exposure-ev-bias';
      const evSlider = document.createElement('input');
      evSlider.type = 'range';
      evSlider.id = 'ctrl-exposure-ev-bias';
      evSlider.className = 'hud-slider';
      evSlider.min = '-3';
      evSlider.max = '3';
      evSlider.step = '0.05';
      evLabelRow.append(evLabel, evOut);
      evRow.append(evLabelRow, evSlider);

      const formatEv = (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)} EV`;
      syncAutoExposureUi = () => {
        const autoOn = Boolean(state.autoExposure);
        const evVal = Number.isFinite(Number(state.exposureEvBias))
          ? Math.min(3.0, Math.max(-3.0, Number(state.exposureEvBias)))
          : 0.0;
        autoCheckbox.checked = autoOn;
        evSlider.value = String(evVal);
        evSlider.style.setProperty('--attr-min', '-3');
        evSlider.style.setProperty('--attr-max', '3');
        evSlider.style.setProperty('--control-value', String(evVal));
        evSlider.setAttribute('aria-valuetext', formatEv(evVal));
        evOut.textContent = formatEv(evVal);
        exposureRowEl.style.opacity = autoOn ? '0.52' : '';
        evRow.style.opacity = autoOn ? '' : '0.52';
      };

      evSlider.addEventListener('input', () => {
        const v = Number(evSlider.value);
        applyParamChange('exposureEvBias', v, { syncUi: false });
      });

      exposureRowEl.after(autoRow, evRow);
      syncAutoExposureUi();
    }

    const sectionsEl = document.getElementById('controls-sections');
    if (sectionsEl && !document.getElementById('section-performance')) {
      const details = document.createElement('details');
      details.className = 'control-section';
      details.id = 'section-performance';
      const summary = document.createElement('summary');
      summary.textContent = 'Display & Performance';
      const body = document.createElement('div');
      body.className = 'section-body';

      profileControlBinding = makeDrawerSegmented(
        body,
        'ctrl-quality-profile',
        'Quality Profile',
        Object.values(GRAPHICS_PROFILES).map((p) => ({ value: p.id, label: p.label })),
        qualityProfile,
        (v) => setQualityProfile(v, { persist: true })
      );

      dprControlBinding = makeDrawerSegmented(
        body,
        'ctrl-dpr-cap',
        'DPR Cap',
        DPR_CAP_OPTIONS.map((v) => ({ value: v, label: `${v.toFixed(1)}×` })),
        dprCap,
        (v) => setDprCap(v, { persist: true })
      );

      const makeToggleRow = (id, labelText, initialChecked, onChange) => {
        const row = document.createElement('label');
        row.className = 'control-label-row';
        row.style.cursor = 'pointer';
        row.htmlFor = id;
        const span = document.createElement('span');
        span.className = 'control-label';
        span.textContent = labelText;
        const input = document.createElement('input');
        input.type = 'checkbox';
        input.id = id;
        input.checked = initialChecked;
        input.style.accentColor = 'var(--accent)';
        input.style.cursor = 'pointer';
        input.addEventListener('change', () => onChange(input.checked));
        row.appendChild(span);
        row.appendChild(input);
        body.appendChild(row);
        return input;
      };

      perfDragCheckbox = makeToggleRow(
        'ctrl-drag-scale',
        '0.75× Scale While Dragging',
        interactiveDragScale,
        (v) => setInteractiveDragScale(v, { persist: true, syncUi: false })
      );
      perfGlassCheckbox = makeToggleRow(
        'ctrl-reduced-glass',
        'Reduced Glass (No Blur)',
        reducedGlass,
        (v) => setReducedGlass(v, { persist: true, syncUi: false })
      );
      perfProfilerCheckbox = makeToggleRow(
        'ctrl-gpu-profiler',
        'GPU Pass Profiler (G)',
        profilerOpen,
        (v) => toggleProfiler(v)
      );
      perfProbeCheckbox = makeToggleRow(
        'ctrl-cursor-probe',
        'Cursor Probe (X)',
        cursorProbeOpen,
        (v) => toggleCursorProbe(v)
      );
      perfProbeRow = perfProbeCheckbox.closest('.control-label-row');
      if (perfProbeRow) perfProbeRow.hidden = true;

      const actionRow = document.createElement('div');
      actionRow.className = 'drawer-action-row';
      const shareBtn = document.createElement('button');
      shareBtn.type = 'button';
      shareBtn.id = 'btn-drawer-share';
      shareBtn.className = 'drawer-action-btn';
      shareBtn.textContent = 'Copy URL (L)';
      shareBtn.addEventListener('click', () => handleAction('copyShareUrl'));

      drawerTourBtn = document.createElement('button');
      drawerTourBtn.type = 'button';
      drawerTourBtn.id = 'btn-drawer-tour';
      drawerTourBtn.className = 'drawer-action-btn';
      drawerTourBtn.textContent = 'Physics Tour (I)';
      drawerTourBtn.addEventListener('click', () => handleAction('togglePhysicsTour'));

      actionRow.append(shareBtn, drawerTourBtn);
      body.appendChild(actionRow);

      details.appendChild(summary);
      details.appendChild(body);
      sectionsEl.appendChild(details);
    }

    if (sectionsEl && !document.getElementById('section-cinema-recorder')) {
      const recDetails = document.createElement('details');
      recDetails.className = 'control-section';
      recDetails.id = 'section-cinema-recorder';
      const recSummary = document.createElement('summary');
      recSummary.textContent = 'Cinema Recorder';
      const recBody = document.createElement('div');
      recBody.className = 'section-body';

      const initialRec = cinemaRecorder.getState();
      makeDrawerSegmented(
        recBody,
        'ctrl-rec-mode',
        'Shot Mode',
        RECORDER_MODES.map((m) => ({ value: m.id, label: m.label })),
        initialRec.mode,
        (v) => cinemaRecorder.configure({ mode: v })
      );
      makeDrawerSegmented(
        recBody,
        'ctrl-rec-format',
        'Export Format',
        RECORDER_FORMATS.map((f) => ({ value: f.id, label: f.label })),
        initialRec.format,
        (v) => cinemaRecorder.configure({ format: v })
      );
      makeDrawerSegmented(
        recBody,
        'ctrl-rec-duration',
        'Duration',
        RECORDER_DURATIONS.map((d) => ({ value: d, label: `${d}s` })),
        initialRec.durationSec,
        (v) => cinemaRecorder.configure({ durationSec: v })
      );
      makeDrawerSegmented(
        recBody,
        'ctrl-rec-fps',
        'Frame Rate',
        RECORDER_FPS_OPTIONS.map((f) => ({ value: f, label: `${f} fps` })),
        initialRec.fps,
        (v) => cinemaRecorder.configure({ fps: v })
      );

      const recActRow = document.createElement('div');
      recActRow.className = 'drawer-action-row';
      drawerCinemaBtn = document.createElement('button');
      drawerCinemaBtn.type = 'button';
      drawerCinemaBtn.id = 'btn-drawer-cinema-capture';
      drawerCinemaBtn.className = 'drawer-action-btn is-full';
      drawerCinemaBtn.textContent = `Cinema Capture ${MAX_PROGRESSIVE_SAMPLES}× PNG (Shift+P)`;
      drawerCinemaBtn.addEventListener('click', () => handleAction('cinemaCapture'));
      drawerRecBtn = document.createElement('button');
      drawerRecBtn.type = 'button';
      drawerRecBtn.id = 'btn-drawer-record';
      drawerRecBtn.className = 'drawer-action-btn is-full';
      drawerRecBtn.textContent = 'Start Recording (V)';
      drawerRecBtn.addEventListener('click', () => handleAction('toggleRecording'));
      recActRow.append(drawerCinemaBtn, drawerRecBtn);
      recBody.appendChild(recActRow);

      recStatusEl = document.createElement('p');
      recStatusEl.id = 'rec-status-note';
      recStatusEl.className = 'control-status-note tabular';
      recStatusEl.textContent = `${initialRec.evolutionLabel} ready`;
      recBody.appendChild(recStatusEl);

      recDetails.append(recSummary, recBody);
      sectionsEl.appendChild(recDetails);
    }

    if (audioEngine && sectionsEl && !document.getElementById('section-sonification')) {
      const audDetails = document.createElement('details');
      audDetails.className = 'control-section';
      audDetails.id = 'section-sonification';
      const audSummary = document.createElement('summary');
      audSummary.textContent = sonification?.label || 'Audio Sonification';
      const audBody = document.createElement('div');
      audBody.className = 'section-body';

      const audActRow = document.createElement('div');
      audActRow.className = 'drawer-action-row';
      drawerAudioBtn = document.createElement('button');
      drawerAudioBtn.type = 'button';
      drawerAudioBtn.id = 'btn-drawer-audio';
      drawerAudioBtn.className = 'drawer-action-btn is-full';
      drawerAudioBtn.textContent = 'Enable Audio (M)';
      drawerAudioBtn.addEventListener('click', () => handleAction('toggleAudio'));
      audActRow.appendChild(drawerAudioBtn);
      audBody.appendChild(audActRow);

      const volRow = document.createElement('div');
      volRow.className = 'control-row';
      const volLabelRow = document.createElement('div');
      volLabelRow.className = 'control-label-row';
      const volLabel = document.createElement('label');
      volLabel.className = 'control-label';
      volLabel.htmlFor = 'ctrl-audio-volume';
      volLabel.textContent = 'Audio Volume';
      const volOut = document.createElement('output');
      volOut.className = 'control-value tabular';
      volOut.htmlFor = 'ctrl-audio-volume';
      const volSlider = document.createElement('input');
      volSlider.type = 'range';
      volSlider.id = 'ctrl-audio-volume';
      volSlider.className = 'hud-slider';
      volSlider.min = '0';
      volSlider.max = '1';
      volSlider.step = '0.01';
      const initVol = audioEngine.getState().volume;
      volSlider.value = String(initVol);
      const syncVolRange = (val) => {
        const pct = `${Math.round(Number(val) * 100)}%`;
        volSlider.style.setProperty('--attr-min', '0');
        volSlider.style.setProperty('--attr-max', '1');
        volSlider.style.setProperty('--control-value', String(val));
        volOut.textContent = pct;
      };
      syncVolRange(initVol);
      volSlider.addEventListener('input', () => {
        const v = audioEngine.setVolume(Number(volSlider.value));
        syncVolRange(v);
      });
      volLabelRow.append(volLabel, volOut);
      volRow.append(volLabelRow, volSlider);
      audBody.appendChild(volRow);

      audioStatusEl = document.createElement('p');
      audioStatusEl.id = 'audio-status-note';
      audioStatusEl.className = 'control-status-note tabular';
      audioStatusEl.textContent = `${sonification?.label || 'Sonification'} muted`;
      audBody.appendChild(audioStatusEl);

      audDetails.append(audSummary, audBody);
      sectionsEl.appendChild(audDetails);
    }
  }

  hud.setActivePreset(initialPreset.id);
  hud.setSkyStatus('Procedural Sky');

  const onResize = () => {
    renderer?.resize(state.resolutionScale, dprCap);
  };
  window.addEventListener('resize', onResize);
  if (typeof ResizeObserver === 'function') {
    resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(canvas);
  }

  const initResult = await initRenderer();
  if (!initResult.ok) {
    return null;
  }

  if (typeof canvas.addEventListener === 'function') {
    canvas.addEventListener(
      'pointermove',
      (ev) => {
        if (!cursorProbeOpen || !renderer || contextLost) return;
        const rect = canvas.getBoundingClientRect();
        if (!rect || rect.width <= 0 || rect.height <= 0) return;
        const nx = (ev.clientX - rect.left) / rect.width;
        const ny = (ev.clientY - rect.top) / rect.height;
        renderer.setCursorProbeTarget?.(nx, ny, true);
        cursorProbeOverlay.setReticle(ev.clientX, ev.clientY, true);
      },
      { passive: true }
    );
    canvas.addEventListener(
      'pointerleave',
      () => {
        if (!cursorProbeOpen || !renderer) return;
        renderer.setCursorProbeTarget?.(0.5, 0.5, false);
        cursorProbeOverlay.setReticle(0, 0, false);
      },
      { passive: true }
    );
  }

  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isEditableTarget(e.target)) return;

    if (e.key === '?' || e.code === 'F1') {
      e.preventDefault();
      handleAction('toggleHelp');
      return;
    }

    if (e.key === 'Escape' && cinemaCapture.active && !cinemaCapture.finalizing) {
      e.preventDefault();
      e.stopPropagation();
      cancelCinemaCapture('Cinema Capture cancelled');
      return;
    }

    if (e.key === 'Escape' && helpMenu?.isOpen()) {
      e.preventDefault();
      e.stopPropagation();
      helpMenu.close({ returnFocus: true });
      return;
    }

    if (e.key >= '1' && e.key <= '6') {
      const idx = Number(e.key) - 1;
      if (presets[idx]) {
        e.preventDefault();
        selectPreset(presets[idx].id, { instant: false });
      }
      return;
    }

    if (typeof onKeyDown === 'function' && onKeyDown(e, ctx, handleAction) === true) {
      return;
    }

    switch (e.code) {
      case 'KeyC':
        e.preventDefault();
        handleAction('toggleControls');
        break;
      case 'Space':
        e.preventDefault();
        handleAction('togglePause');
        break;
      case 'KeyH':
        e.preventDefault();
        handleAction('toggleHud');
        break;
      case 'KeyO':
        e.preventDefault();
        handleAction('toggleAutoOrbit');
        break;
      case 'KeyP':
        e.preventDefault();
        if (e.shiftKey) {
          handleAction('cinemaCapture');
        } else {
          handleAction('screenshot');
        }
        break;
      case 'KeyR':
        e.preventDefault();
        handleAction('resetCamera');
        break;
      case 'KeyI':
        e.preventDefault();
        handleAction('togglePhysicsTour');
        break;
      case 'KeyV':
        e.preventDefault();
        handleAction('toggleRecording');
        break;
      case 'KeyL':
        e.preventDefault();
        handleAction('copyShareUrl');
        break;
      case 'KeyM':
        if (audioEngine) {
          e.preventDefault();
          handleAction('toggleAudio');
        }
        break;
      case 'KeyG':
        e.preventDefault();
        handleAction('toggleProfiler');
        break;
      case 'KeyX':
        if (typeof renderer?.setCursorProbeEnabled === 'function') {
          e.preventDefault();
          handleAction('toggleCursorProbe');
        }
        break;
      case 'BracketLeft':
        if (physicsTour?.isOpen()) {
          e.preventDefault();
          handleAction('stepPhysicsTour', -1);
        }
        break;
      case 'BracketRight':
        if (physicsTour?.isOpen()) {
          e.preventDefault();
          handleAction('stepPhysicsTour', 1);
        }
        break;
      default:
        break;
    }
  });

  const api = {
    presets,

    getState() {
      const out = {
        ...state,
        dprCap,
        qualityProfile,
        interactiveDragScale,
        reducedGlass,
        physicsTourOpen: Boolean(physicsTour?.isOpen()),
        helpOpen: Boolean(helpMenu?.isOpen()),
        cursorProbeOpen,
        recording: cinemaRecorder.isRecording(),
        camera: camera ? camera.getState() : null,
      };
      if (Array.isArray(state.skyRotation)) out.skyRotation = [...state.skyRotation];
      if (Array.isArray(state.skyRotationA)) out.skyRotationA = [...state.skyRotationA];
      if (Array.isArray(state.skyRotationB)) out.skyRotationB = [...state.skyRotationB];
      if (typeof getStateExtra === 'function') {
        Object.assign(out, getStateExtra(ctx));
      }
      return out;
    },

    setInteractiveDragScale(enabled) {
      return setInteractiveDragScale(enabled, { persist: true, syncUi: true });
    },

    setReducedGlass(enabled) {
      return setReducedGlass(enabled, { persist: true, syncUi: true });
    },

    getGraphicsPrefs() {
      return {
        profileId: qualityProfile,
        quality: state.quality ?? null,
        resolutionScale: state.resolutionScale ?? null,
        dprCap,
        interactiveDragScale,
        reducedGlass,
      };
    },

    setQualityProfile(profileId) {
      return setQualityProfile(profileId, { persist: true });
    },

    setDprCap(nextCap) {
      return setDprCap(nextCap, { persist: true });
    },

    getShareUrl(opts) {
      return getShareUrl(opts);
    },

    copyShareUrl() {
      return copyShareUrl();
    },

    togglePhysicsTour(visible) {
      return physicsTour.toggle(visible);
    },

    toggleHelp(visible) {
      return helpMenu.toggle(visible);
    },

    getHelpState() {
      return helpMenu.getState();
    },

    stepPhysicsTour(delta = 1) {
      physicsTour.step(delta);
      return physicsTour.getState();
    },

    getPhysicsTourState() {
      return physicsTour.getState();
    },

    startRecording(opts) {
      return cinemaRecorder.start(opts);
    },

    stopRecording() {
      return cinemaRecorder.stop();
    },

    getRecordingState() {
      return cinemaRecorder.getState();
    },

    toggleAudio(enabled) {
      return audioEngine ? audioEngine.toggle(enabled) : false;
    },

    setAudioVolume(v) {
      return audioEngine ? audioEngine.setVolume(v) : 0;
    },

    getAudioState() {
      return audioEngine ? audioEngine.getState() : { supported: false, enabled: false, volume: 0 };
    },

    async captureRawPngDataUrl(timeOverride = null) {
      if (!renderer || !camera) return null;
      if (timeOverride !== null) {
        resetRendererAccumulationCompat(renderer, true);
        if (typeof renderer.frameIndex === 'number') {
          renderer.frameIndex = 0;
        }
      }
      const camMatrices = camera.getCameraMatrices ? camera.getCameraMatrices() : camera.getMatrices?.();
      const tVal = timeOverride === null ? ctx.simTime : Number(timeOverride) || 0;
      const blob = await renderer.capturePNG(state, camMatrices, tVal);
      if (!blob) return null;
      return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error('Failed to encode raw PNG DataURL.'));
        reader.readAsDataURL(blob);
      });
    },

    setState(patch = {}) {
      if (!patch || typeof patch !== 'object') return api.getState();
      let cameraUpdated = false;
      if (typeof setStateCustom === 'function') {
        cameraUpdated = Boolean(setStateCustom(patch, { applyParamChange, camera }, ctx));
      } else {
        for (const [k, v] of Object.entries(patch)) {
          if (k === 'camera' && v && typeof v === 'object') {
            applyCameraPoseCompat(camera, v, 0);
            cameraUpdated = true;
          } else {
            applyParamChange(k, v, { syncUi: true });
          }
        }
      }
      if (renderer && camera) {
        if (cameraUpdated) {
          resetRendererAccumulationCompat(renderer, true);
        }
        ctx.renderImmediate({ dt: 0, isMotion: false });
        ctx.pushTelemetry();
      }
      return api.getState();
    },

    selectPreset(id, instant = true) {
      return selectPreset(id, { instant: Boolean(instant) });
    },

    setCamera(camPatch = {}) {
      applyCameraPoseCompat(camera, camPatch, 0);
      if (renderer && camera) {
        resetRendererAccumulationCompat(renderer, true);
        ctx.renderImmediate({ dt: 0, isMotion: false });
        ctx.pushTelemetry();
      }
      return camera ? camera.getState() : null;
    },

    toggleHud(visible) {
      const hudVisible = hud.toggleHud(visible);
      if (typeof hudVisible === 'boolean') {
        const isHidden = !hudVisible;
        profilerOverlay.setHudHidden(isHidden);
        cursorProbeOverlay.setHudHidden(isHidden);
        if (isHidden) {
          helpMenu?.close({ returnFocus: false });
        }
      }
      return hudVisible;
    },

    toggleProfiler(visible) {
      return toggleProfiler(visible);
    },

    getProfilerMetrics() {
      return renderer?.getProfilerMetrics ? renderer.getProfilerMetrics() : null;
    },

    toggleCursorProbe(visible) {
      return toggleCursorProbe(visible);
    },

    setCursorProbeTarget(nx, ny, active = true) {
      renderer?.setCursorProbeTarget?.(nx, ny, active);
    },

    getCursorProbeReading() {
      return renderer?.getCursorProbeReading ? renderer.getCursorProbeReading() : null;
    },

    renderNow() {
      if (!renderer || !camera) return;
      ctx.renderImmediate({ dt: 0, isMotion: false });
      ctx.pushTelemetry();
    },

    capturePNG() {
      if (!renderer || !camera) {
        return Promise.reject(new Error('Renderer is currently unavailable.'));
      }
      return renderer.capturePNG(state, getCameraMatricesCompat(camera), simTime);
    },

    captureCinemaPNG(opts = {}) {
      return startCinemaCapture(opts);
    },

    cancelCinemaCapture() {
      return cancelCinemaCapture('Cinema Capture cancelled');
    },

    getCinemaCaptureState() {
      return {
        active: cinemaCapture.active,
        finalizing: cinemaCapture.finalizing,
        collectedSamples: cinemaCapture.collectedSamples,
        targetSamples: cinemaCapture.targetSamples,
        losslessF32: Boolean(renderer?.post?.cinemaAccumActive),
      };
    },

    waitForSky() {
      return skyLoadPromise;
    },

    getTelemetry() {
      return ctx.buildTelemetry();
    },

    getDiagnostics() {
      const base = {
        webgpuSupported: typeof navigator !== 'undefined' && Boolean(navigator.gpu),
        shaderStatus: renderer ? { ...renderer.shaderStatus } : {},
        allShadersCompiled: renderer ? renderer.getAllShadersCompiled() : false,
        gpuRenderer: renderer ? renderer.rendererName : 'Unavailable',
        adapterInfo: renderer?.adapterInfo ? { ...renderer.adapterInfo } : null,
        canvasFormat: renderer?.canvasFormat || 'default',
        hdrFormat: renderer ? renderer.hdrFormat : 'Unavailable',
        shaderF16: Boolean(renderer?.post?.shaderF16),
        shaderF16Supported: Boolean(
          renderer?.adapter?.features?.has?.('shader-f16') ?? renderer?.post?.shaderF16
        ),
        volumeBaked: renderer ? Boolean(renderer.volumeBaked) : false,
        skyMapLoaded: renderer ? Boolean(renderer.skyMapLoaded) : false,
        skyDimensions: renderer?.skyDimensions ? [...renderer.skyDimensions] : [0, 0],
        resolution: renderer ? [renderer.width, renderer.height] : [0, 0],
        dpr: renderer ? renderer.dpr : 1,
        dprCap,
        qualityProfile,
        fps: Math.round(fpsSmoothed * 10) / 10,
        samples: renderer ? renderer.sampleCount : 0,
        paused: state.paused,
        activePreset: state.presetId,
        interactiveDragScale,
        reducedGlass,
        physicsTourOpen: Boolean(physicsTour?.isOpen()),
        helpOpen: Boolean(helpMenu?.isOpen()),
        recording: cinemaRecorder.isRecording(),
        cinemaCapture: api.getCinemaCaptureState(),
        cursorProbeOpen,
        profiler: renderer?.getProfilerMetrics ? renderer.getProfilerMetrics() : { enabled: profilerOpen },
        ...(audioEngine ? { audio: audioEngine.getState() } : {}),
        runtimeErrors: [...runtimeErrors],
        errors: [...runtimeErrors, ...(renderer?.errors || [])],
        ...(typeof renderer?.getDiagnostics === 'function' && renderer.getDiagnostics() && typeof renderer.getDiagnostics() === 'object'
          ? { rendererDiag: renderer.getDiagnostics() }
          : {}),
      };
      if (typeof getDiagnosticsExtra === 'function') {
        Object.assign(base, getDiagnosticsExtra(ctx));
      }
      return base;
    },
  };

  if (typeof extraApi === 'function') {
    Object.assign(api, extraApi(ctx, { api, applyParamChange, selectPreset, handleAction }));
  }

  // Apply deep-linked URL state (?preset=, ?tour=, #s=<base64url>) after renderer + extraApi boot
  if (urlState.hasState) {
    if (urlState.presetId && getPresetById(urlState.presetId)) {
      selectPreset(urlState.presetId, {
        instant: true,
        preserveDisplayPrefs: graphicsPrefs.hasStoredPrefs,
      });
    }
    if (urlState.params) {
      api.setState(urlState.params);
    }
    if (urlState.camera) {
      api.setCamera(urlState.camera);
    }
    if (urlState.tour === true) {
      physicsTour.setOpen(true);
    }
  }

  onReady?.({ api, ctx, handleAction, applyParamChange, selectPreset });

  function frame(now) {
    const rawDt = (now - lastFrameTime) * 0.001;
    lastFrameTime = now;

    if (!renderer || !camera || contextLost) {
      requestAnimationFrame(frame);
      return;
    }

    const capturingCinema = cinemaCapture.active;
    const dt = capturingCinema ? 0 : Math.min(Math.max(rawDt, 0), 0.05);
    let tickMeta = null;
    if (!capturingCinema) {
      if (typeof onTick === 'function') {
        tickMeta = onTick(dt, ctx) || null;
      } else if (!state.paused) {
        simTime += dt;
      }
    }

    if (typeof updateCamera === 'function') {
      updateCamera(camera, dt, state, ctx);
    } else {
      camera.update(dt, { paused: state.paused, autoOrbit: state.autoOrbit });
    }
    if (!capturingCinema) {
      cinemaRecorder.tick(dt);
    }
    const camData = getCameraMatricesCompat(camera);
    renderer.post?.setCameraFrame?.(camData);
    const isDraggingCanvas =
      isPointerDragging ||
      Boolean(camera && ((camera._pointers && camera._pointers.size > 0) || camera._dragMode));
    if (
      capturingCinema &&
      !cinemaCapture.finalizing &&
      (camData?.moved || isDraggingCanvas || Boolean(camera?._keys && camera._keys.size > 0))
    ) {
      cancelCinemaCapture('Cinema Capture cancelled (camera moved)');
    }
    if (audioEngine) {
      const audioPayload = sonification?.getFramePayload?.(ctx, camData) || { state, camData };
      audioEngine.update(audioPayload);
      if (audioStatusEl && audioEngine.getState().enabled) {
        audioStatusEl.textContent = audioEngine.getState().readout;
      }
    }
    const baseScale = Number(state.resolutionScale) || 1.0;
    const effectiveResolutionScale =
      interactiveDragScale &&
      isDraggingCanvas &&
      !cinemaRecorder.isRecording() &&
      !cinemaCapture.active
        ? Math.max(0.25, baseScale * 0.75)
        : baseScale;

    let renderOpts;
    if (tickMeta) {
      renderOpts = { dt, effectiveResolutionScale, ...tickMeta };
    } else {
      frameRenderOpts.dt = dt;
      frameRenderOpts.effectiveResolutionScale = effectiveResolutionScale;
      renderOpts = frameRenderOpts;
    }

    const submitted = Boolean(
      typeof renderFrame === 'function'
        ? renderFrame(renderer, state, camData, simTime, renderOpts, ctx)
        : renderer.render(state, camData, simTime, renderOpts)
    );

    if (cinemaCapture.active && !cinemaCapture.finalizing) {
      cinemaCapture.collectedSamples = Math.min(
        cinemaCapture.targetSamples,
        Number(renderer.sampleCount) || 0
      );
      syncCinemaCaptureUi();
      if (cinemaCapture.collectedSamples >= cinemaCapture.targetSamples) {
        cinemaCapture.finalizing = true;
        syncCinemaCaptureUi();
        void finalizeCinemaCapture();
      }
    }

    if (submitted) {
      lastSubmitTime = now;
      if (fpsCount === FPS_RING_SIZE) {
        fpsHead = (fpsHead + 1) % FPS_RING_SIZE;
        fpsCount--;
      }
      fpsRing[(fpsHead + fpsCount) % FPS_RING_SIZE] = now;
      fpsCount++;
      const cutoff = now - 750;
      while (fpsCount > 2 && fpsRing[fpsHead] < cutoff) {
        fpsHead = (fpsHead + 1) % FPS_RING_SIZE;
        fpsCount--;
      }
      if (fpsCount >= 2) {
        const spanSec = (now - fpsRing[fpsHead]) / 1000;
        if (spanSec >= 0.15) {
          const measuredFps = (fpsCount - 1) / spanSec;
          fpsSmoothed = fpsInitialized ? fpsSmoothed * 0.7 + measuredFps * 0.3 : measuredFps;
          fpsInitialized = true;
        }
      }
    } else if (lastSubmitTime > 0 && now - lastSubmitTime > 1000) {
      if (state.paused && renderer.sampleCount >= 128) {
        fpsSmoothed = 0;
        fpsInitialized = false;
        fpsHead = 0;
        fpsCount = 0;
      } else if (fpsCount >= 1) {
        const spanSec = Math.max((now - fpsRing[fpsHead]) / 1000, 1.0);
        const liveRate = fpsCount / spanSec;
        fpsSmoothed = fpsSmoothed * 0.7 + liveRate * 0.3;
      }
    }

    if (now - lastTelemetryPush >= TELEMETRY_INTERVAL_MS) {
      lastTelemetryPush = now;
      ctx.pushTelemetry();
      if (profilerOpen && renderer?.getProfilerMetrics) {
        profilerOverlay.update(renderer.getProfilerMetrics());
      }
      if (cursorProbeOpen && renderer?.getCursorProbeReading) {
        cursorProbeOverlay.update(renderer.getCursorProbeReading());
      }
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);

  return { api, ctx, applyParamChange, selectPreset, handleAction };
}
