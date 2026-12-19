/**
 * cinemaCapture.js — Standard PNG screenshot and 128-sample rgba32float
 * lossless Cinema Capture controller for SimAppShell.
 */

import { MAX_PROGRESSIVE_SAMPLES } from '../SharedPostPipeline.js';

export function createCinemaCaptureController({
  state,
  screenshotPrefix,
  logPrefix,
  getRenderer,
  getCamera,
  getHud,
  getSimTime,
  getContextLost,
  cinemaRecorder,
  runtimeErrors,
  showToast,
  downloadBlob,
  getCameraMatricesCompat,
  resetRendererAccumulationCompat,
}) {
  let cinemaBtn = null;
  let drawerCinemaBtn = null;
  let cinemaPillEl = null;
  let cinemaPillTextEl = null;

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
  let lastUiCount = -1;
  let lastUiFinalizing = false;

  async function handleScreenshot() {
    const renderer = getRenderer();
    const camera = getCamera();
    if (!renderer || !camera) return;
    try {
      const blob = await renderer.capturePNG(state, getCameraMatricesCompat(camera), getSimTime());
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
    lastUiCount = active ? count : -1;
    lastUiFinalizing = active ? cinemaCapture.finalizing : false;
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
    getHud()?.syncState({ paused: state.paused, autoOrbit: state.autoOrbit });
    if (!state.paused) {
      getRenderer()?.post?.releaseCinemaAccum?.();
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
    const renderer = getRenderer();
    const camera = getCamera();
    const losslessF32 = Boolean(renderer?.post?.cinemaAccumActive);

    let result = null;
    try {
      const blob = await renderer.capturePNG(state, getCameraMatricesCompat(camera), getSimTime());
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
      getHud()?.syncState({ paused: state.paused, autoOrbit: state.autoOrbit });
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
    const renderer = getRenderer();
    const camera = getCamera();
    if (!renderer || !camera || getContextLost()) {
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
    getHud()?.syncState({ paused: true, autoOrbit: false });
    resetRendererAccumulationCompat(renderer, true);
    renderer.post?.releaseCinemaAccum?.();
    syncCinemaCaptureUi();

    return new Promise((resolve) => {
      cinemaCapture.resolve = resolve;
    });
  }

  function mountIndicator(hudChromeEl) {
    if (!hudChromeEl || document.getElementById('cinema-capture-indicator')) return;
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

  return {
    handleScreenshot,
    syncCinemaCaptureUi,
    cancelCinemaCapture,
    finalizeCinemaCapture,
    startCinemaCapture,
    mountIndicator,
    setDockButton(btn) {
      cinemaBtn = btn;
    },
    setDrawerButton(btn) {
      drawerCinemaBtn = btn;
    },
    onFrameStep(renderer) {
      if (cinemaCapture.active && !cinemaCapture.finalizing) {
        const nextCount = Math.min(
          cinemaCapture.targetSamples,
          Number(renderer.sampleCount) || 0
        );
        cinemaCapture.collectedSamples = nextCount;
        if (nextCount >= cinemaCapture.targetSamples) {
          cinemaCapture.finalizing = true;
          syncCinemaCaptureUi();
          void finalizeCinemaCapture();
        } else if (nextCount !== lastUiCount || lastUiFinalizing) {
          syncCinemaCaptureUi();
        }
      }
    },
    isActive: () => cinemaCapture.active,
    isFinalizing: () => cinemaCapture.finalizing,
    getState: () => ({
      active: cinemaCapture.active,
      finalizing: cinemaCapture.finalizing,
      collectedSamples: cinemaCapture.collectedSamples,
      targetSamples: cinemaCapture.targetSamples,
      losslessF32: Boolean(getRenderer()?.post?.cinemaAccumActive),
    }),
  };
}
