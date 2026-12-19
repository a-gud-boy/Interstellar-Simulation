/**
 * inputWiring.js — Unified cursor probe pointer wiring and keyboard shortcuts
 * (1-6 presets, Space, H, O, P/Shift+P, R, I, V, L, M, G, X, [/], ?/F1, Escape).
 */

import { createCanvasRectCache } from '../BaseCamera.js';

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

export function bindShellInputHandlers({
  canvas,
  getRenderer,
  getContextLost,
  isCursorProbeOpen,
  cursorProbeOverlay,
  getCinemaCapture,
  getHelpMenu,
  getPhysicsTour,
  getAudioEngine,
  presets,
  selectPreset,
  onKeyDown,
  ctx,
  handleAction,
}) {
  if (typeof canvas?.addEventListener === 'function') {
    const getCanvasRect = createCanvasRectCache(() => canvas);
    canvas.addEventListener(
      'pointermove',
      (ev) => {
        const renderer = getRenderer();
        if (!isCursorProbeOpen() || !renderer || getContextLost()) return;
        const rect = getCanvasRect();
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
        const renderer = getRenderer();
        if (!isCursorProbeOpen() || !renderer) return;
        renderer.setCursorProbeTarget?.(0.5, 0.5, false);
        cursorProbeOverlay.setReticle(0, 0, false);
      },
      { passive: true }
    );
  }

  if (typeof window === 'undefined') return;

  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isEditableTarget(e.target)) return;

    if (e.key === '?' || e.code === 'F1') {
      e.preventDefault();
      handleAction('toggleHelp');
      return;
    }

    const cinemaCtrl = getCinemaCapture();
    if (e.key === 'Escape' && cinemaCtrl.isActive() && !cinemaCtrl.isFinalizing()) {
      e.preventDefault();
      e.stopPropagation();
      cinemaCtrl.cancelCinemaCapture('Cinema Capture cancelled');
      return;
    }

    const helpMenu = getHelpMenu();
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

    const physicsTour = getPhysicsTour();
    const audioEngine = getAudioEngine();
    const renderer = getRenderer();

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
}
