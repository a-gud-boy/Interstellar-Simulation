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
import { loadGraphicsPrefs } from './graphicsProfile.js';
import {
  RECORDER_DURATIONS,
  RECORDER_FPS_OPTIONS,
  RECORDER_FORMATS,
  RECORDER_MODES,
  createCinemaRecorder,
} from './cinemaRecorder.js';
import {
  buildWebGPUErrorDiagnostic,
  renderWebGPUErrorOverlay,
  createFpsTracker,
  buildShellDiagnostics,
} from './shell/diagnostics.js';
import {
  createDrawerSegmented,
  createGraphicsPrefsController,
} from './shell/graphicsPrefs.js';
import { createCinemaCaptureController } from './shell/cinemaCapture.js';
import { isEditableTarget, bindShellInputHandlers } from './shell/inputWiring.js';

export { buildWebGPUErrorDiagnostic, renderWebGPUErrorOverlay, isEditableTarget };

const DEFAULT_POST_ONLY_KEYS = new Set([
  'exposure',
  'autoExposure',
  'exposureEvBias',
  'bloomIntensity',
  'anamorphicIntensity',
]);
const TELEMETRY_INTERVAL_MS = 85;
const FPS_RING_SIZE = 128;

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
  const fpsTracker = createFpsTracker(FPS_RING_SIZE);
  let lastFrameTime = performance.now();
  let lastTelemetryPush = 0;
  let skyLoadPromise = Promise.resolve(null);
  let contextLost = false;
  let rendererGeneration = 0;
  let syncAutoExposureUi = null;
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
  let toastEl = null;
  let toastTimer = null;
  const frameRenderOpts = { dt: 0, effectiveResolutionScale: 1.0 };
  const runtimeErrors = [];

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

  if (typeof window !== 'undefined') {
    window.addEventListener('error', (ev) => {
      runtimeErrors.push(String(ev?.message || ev?.error || 'Window error'));
    });
    window.addEventListener('unhandledrejection', (ev) => {
      runtimeErrors.push(String(ev?.reason?.message || ev?.reason || 'Unhandled rejection'));
    });
  }

  const ctx = {
    get state() { return state; },
    get camera() { return camera; },
    get renderer() { return renderer; },
    get hud() { return hud; },
    get canvas() { return canvas; },
    get simTime() { return simTime; },
    set simTime(v) { simTime = v; },
    get fpsSmoothed() { return fpsTracker.getFps(); },
    get rendererGeneration() { return rendererGeneration; },
    get runtimeErrors() { return runtimeErrors; },
    buildTelemetry: () =>
      buildTelemetry({ state, camera, renderer, fpsSmoothed: fpsTracker.getFps(), simTime }),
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

  const graphicsCtrl = createGraphicsPrefsController({
    canvas,
    state,
    graphicsPrefs,
    getRenderer: () => renderer,
    getCamera: () => camera,
    getHud: () => hud,
    ctx,
    showToast,
    resetRendererAccumulationCompat,
  });

  function resetFpsTracker() {
    fpsTracker.reset();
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

      renderer.resize(state.resolutionScale, graphicsCtrl.getDprCap());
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
      graphicsCtrl.setInteractiveDragScale(value, { persist: true, syncUi });
      return;
    }
    if (key === 'reducedGlass') {
      graphicsCtrl.setReducedGlass(value, { persist: true, syncUi });
      return;
    }
    if (key === 'dprCap') {
      graphicsCtrl.setDprCap(value, { persist: true });
      return;
    }
    if (key === 'qualityProfile') {
      graphicsCtrl.setQualityProfile(value, { persist: true });
      return;
    }

    if (typeof onParamChange === 'function') {
      const handled = onParamChange(key, value, { syncUi }, ctx);
      if (handled === true) {
        if (key === 'resolutionScale') {
          renderer?.resize(state.resolutionScale, graphicsCtrl.getDprCap());
          graphicsCtrl.persistGraphics();
        } else if (key === 'quality') {
          graphicsCtrl.persistGraphics();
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
        if (cinemaCtrl.isActive()) {
          cinemaCtrl.cancelCinemaCapture('Cinema Capture cancelled (resolution changed)');
        }
        renderer.resize(state.resolutionScale, graphicsCtrl.getDprCap());
      } else if (effectivePostOnlyKeys.has(key)) {
        renderer.markPostDirty?.();
      } else if (key !== 'paused' && key !== 'autoOrbit') {
        if (cinemaCtrl.isActive()) {
          cinemaCtrl.cancelCinemaCapture('Cinema Capture cancelled (parameter changed)');
        }
        resetRendererAccumulationCompat(renderer, true);
      }
    }

    if (key === 'resolutionScale' || key === 'quality') {
      graphicsCtrl.persistGraphics();
    }

    if (syncUi && hud) {
      hud.syncState({ [key]: state[key] });
    }
    if (key === 'autoExposure' || key === 'exposureEvBias') {
      syncAutoExposureUi?.();
    }
  }

  function selectPreset(presetId, rawOptions = {}) {
    const opts = typeof rawOptions === 'boolean' ? { instant: rawOptions } : (rawOptions || {});
    const { instant = false, preserveDisplayPrefs = false, render = true } = opts;
    const preset = getPresetById(presetId);
    if (!preset) return false;

    if (cinemaCtrl.isActive()) {
      cinemaCtrl.cancelCinemaCapture(null);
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

    renderer?.resize(state.resolutionScale, graphicsCtrl.getDprCap());
    resetRendererAccumulationCompat(renderer, true);
    physicsTour.setPreset(preset.id);
    helpMenu?.syncPreset(preset.id);

    if (hud) {
      hud.syncState(state);
      hud.setActivePreset(preset.id);
    }
    syncAutoExposureUi?.();

    if (render && instant && renderer && camera) {
      ctx.renderImmediate({ dt: 0, isMotion: false });
      ctx.pushTelemetry();
    }

    return true;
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

  const cinemaCtrl = createCinemaCaptureController({
    state,
    screenshotPrefix,
    logPrefix,
    getRenderer: () => renderer,
    getCamera: () => camera,
    getHud: () => hud,
    getSimTime: () => simTime,
    getContextLost: () => contextLost,
    cinemaRecorder,
    runtimeErrors,
    showToast,
    downloadBlob,
    getCameraMatricesCompat,
    resetRendererAccumulationCompat,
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
        if (cinemaCtrl.isActive()) cinemaCtrl.cancelCinemaCapture(null);
        const active = getPresetById(state.presetId) || presets[0];
        applyCameraPoseCompat(camera, active.camera, 1.0);
        break;
      }

      case 'screenshot':
        void cinemaCtrl.handleScreenshot();
        break;

      case 'cinemaCapture':
        void cinemaCtrl.startCinemaCapture(payload && typeof payload === 'object' ? payload : {});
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

    cinemaCtrl.mountIndicator(hudChromeEl);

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
      cinemaCtrl.setDockButton(cinemaDock.btn);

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
    const perfRefs = graphicsCtrl.mountPerformanceSection(sectionsEl, {
      profilerOpen,
      cursorProbeOpen,
      onToggleProfiler: toggleProfiler,
      onToggleCursorProbe: toggleCursorProbe,
      handleAction,
    });
    if (perfRefs.perfProfilerCheckbox) perfProfilerCheckbox = perfRefs.perfProfilerCheckbox;
    if (perfRefs.perfProbeCheckbox) perfProbeCheckbox = perfRefs.perfProbeCheckbox;
    if (perfRefs.perfProbeRow) perfProbeRow = perfRefs.perfProbeRow;
    if (perfRefs.drawerTourBtn) drawerTourBtn = perfRefs.drawerTourBtn;

    if (sectionsEl && !document.getElementById('section-cinema-recorder')) {
      const recDetails = document.createElement('details');
      recDetails.className = 'control-section';
      recDetails.id = 'section-cinema-recorder';
      const recSummary = document.createElement('summary');
      recSummary.textContent = 'Cinema Recorder';
      const recBody = document.createElement('div');
      recBody.className = 'section-body';

      const initialRec = cinemaRecorder.getState();
      createDrawerSegmented(
        recBody,
        'ctrl-rec-mode',
        'Shot Mode',
        RECORDER_MODES.map((m) => ({ value: m.id, label: m.label })),
        initialRec.mode,
        (v) => cinemaRecorder.configure({ mode: v })
      );
      createDrawerSegmented(
        recBody,
        'ctrl-rec-format',
        'Export Format',
        RECORDER_FORMATS.map((f) => ({ value: f.id, label: f.label })),
        initialRec.format,
        (v) => cinemaRecorder.configure({ format: v })
      );
      createDrawerSegmented(
        recBody,
        'ctrl-rec-duration',
        'Duration',
        RECORDER_DURATIONS.map((d) => ({ value: d, label: `${d}s` })),
        initialRec.durationSec,
        (v) => cinemaRecorder.configure({ durationSec: v })
      );
      createDrawerSegmented(
        recBody,
        'ctrl-rec-fps',
        'Frame Rate',
        RECORDER_FPS_OPTIONS.map((f) => ({ value: f, label: `${f} fps` })),
        initialRec.fps,
        (v) => cinemaRecorder.configure({ fps: v })
      );

      const recActRow = document.createElement('div');
      recActRow.className = 'drawer-action-row';
      const drawerCinemaBtn = document.createElement('button');
      drawerCinemaBtn.type = 'button';
      drawerCinemaBtn.id = 'btn-drawer-cinema-capture';
      drawerCinemaBtn.className = 'drawer-action-btn is-full';
      drawerCinemaBtn.textContent = `Cinema Capture ${MAX_PROGRESSIVE_SAMPLES}× PNG (Shift+P)`;
      drawerCinemaBtn.addEventListener('click', () => handleAction('cinemaCapture'));
      cinemaCtrl.setDrawerButton(drawerCinemaBtn);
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
    renderer?.resize(state.resolutionScale, graphicsCtrl.getDprCap());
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

  bindShellInputHandlers({
    canvas,
    getRenderer: () => renderer,
    getContextLost: () => contextLost,
    isCursorProbeOpen: () => cursorProbeOpen,
    cursorProbeOverlay,
    getCinemaCapture: () => cinemaCtrl,
    getHelpMenu: () => helpMenu,
    getPhysicsTour: () => physicsTour,
    getAudioEngine: () => audioEngine,
    presets,
    selectPreset,
    onKeyDown,
    ctx,
    handleAction,
  });

  const api = {
    presets,

    getState() {
      const out = {
        ...state,
        dprCap: graphicsCtrl.getDprCap(),
        qualityProfile: graphicsCtrl.getQualityProfile(),
        interactiveDragScale: graphicsCtrl.getInteractiveDragScale(),
        reducedGlass: graphicsCtrl.getReducedGlass(),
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
      return graphicsCtrl.setInteractiveDragScale(enabled, { persist: true, syncUi: true });
    },

    setReducedGlass(enabled) {
      return graphicsCtrl.setReducedGlass(enabled, { persist: true, syncUi: true });
    },

    getGraphicsPrefs() {
      return graphicsCtrl.getPrefs();
    },

    setQualityProfile(profileId) {
      return graphicsCtrl.setQualityProfile(profileId, { persist: true });
    },

    setDprCap(nextCap) {
      return graphicsCtrl.setDprCap(nextCap, { persist: true });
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

    setState(patch = {}, opts = {}) {
      if (!patch || typeof patch !== 'object') return api.getState();
      const render = opts?.render !== false;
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
        if (render) {
          ctx.renderImmediate({ dt: 0, isMotion: false });
          ctx.pushTelemetry();
        }
      }
      return api.getState();
    },

    selectPreset(id, instant = true) {
      return selectPreset(id, { instant: Boolean(instant) });
    },

    setCamera(camPatch = {}, opts = {}) {
      const render = opts?.render !== false;
      applyCameraPoseCompat(camera, camPatch, 0);
      if (renderer && camera) {
        resetRendererAccumulationCompat(renderer, true);
        if (render) {
          ctx.renderImmediate({ dt: 0, isMotion: false });
          ctx.pushTelemetry();
        }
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
      return cinemaCtrl.startCinemaCapture(opts);
    },

    cancelCinemaCapture() {
      return cinemaCtrl.cancelCinemaCapture('Cinema Capture cancelled');
    },

    getCinemaCaptureState() {
      return cinemaCtrl.getState();
    },

    waitForSky() {
      return skyLoadPromise;
    },

    getTelemetry() {
      return ctx.buildTelemetry();
    },

    getDiagnostics() {
      return buildShellDiagnostics({
        renderer,
        state,
        ctx,
        dprCap: graphicsCtrl.getDprCap(),
        qualityProfile: graphicsCtrl.getQualityProfile(),
        fpsSmoothed: fpsTracker.getFps(),
        interactiveDragScale: graphicsCtrl.getInteractiveDragScale(),
        reducedGlass: graphicsCtrl.getReducedGlass(),
        physicsTour,
        helpMenu,
        cinemaRecorder,
        cinemaCaptureState: api.getCinemaCaptureState(),
        cursorProbeOpen,
        profilerOpen,
        audioEngine,
        runtimeErrors,
        getDiagnosticsExtra,
      });
    },
  };

  if (typeof extraApi === 'function') {
    Object.assign(api, extraApi(ctx, { api, applyParamChange, selectPreset, handleAction }));
  }

  // Apply deep-linked URL state (?preset=, ?tour=, #s=<base64url>) after renderer + extraApi boot
  // Batched so startup triggers at most 1 full raymarch frame instead of 3–4 back-to-back.
  if (urlState.hasState) {
    let needsDeepLinkRender = false;
    if (urlState.presetId && getPresetById(urlState.presetId)) {
      selectPreset(urlState.presetId, {
        instant: true,
        preserveDisplayPrefs: graphicsPrefs.hasStoredPrefs,
        render: false,
      });
      needsDeepLinkRender = true;
    }
    if (urlState.params) {
      api.setState(urlState.params, { render: false });
      needsDeepLinkRender = true;
    }
    if (urlState.camera) {
      api.setCamera(urlState.camera, { render: false });
      needsDeepLinkRender = true;
    }
    if (needsDeepLinkRender && renderer && camera) {
      resetRendererAccumulationCompat(renderer, true);
      ctx.renderImmediate({ dt: 0, isMotion: false });
      ctx.pushTelemetry();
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

    const capturingCinema = cinemaCtrl.isActive();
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
      graphicsCtrl.isPointerDragging() ||
      Boolean(camera && ((camera._pointers && camera._pointers.size > 0) || camera._dragMode));
    if (
      capturingCinema &&
      !cinemaCtrl.isFinalizing() &&
      (camData?.moved || isDraggingCanvas || Boolean(camera?._keys && camera._keys.size > 0))
    ) {
      cinemaCtrl.cancelCinemaCapture('Cinema Capture cancelled (camera moved)');
    }
    if (audioEngine && audioEngine.getState().enabled) {
      const audioPayload = sonification?.getFramePayload?.(ctx, camData) || { state, camData };
      audioEngine.update(audioPayload);
    }
    const baseScale = Number(state.resolutionScale) || 1.0;
    const effectiveResolutionScale =
      graphicsCtrl.getInteractiveDragScale() &&
      isDraggingCanvas &&
      !cinemaRecorder.isRecording() &&
      !cinemaCtrl.isActive()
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

    cinemaCtrl.onFrameStep(renderer);
    fpsTracker.recordFrame(now, submitted, state.paused, renderer.sampleCount);

    if (now - lastTelemetryPush >= TELEMETRY_INTERVAL_MS) {
      lastTelemetryPush = now;
      ctx.pushTelemetry();
      if (audioStatusEl && audioEngine) {
        const audioState = audioEngine.getState();
        if (audioState.enabled) {
          audioStatusEl.textContent = audioState.readout;
        }
      }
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
