/**
 * controlsHudBuilder.js — Shared zero-dependency Observatory HUD DOM builder,
 * range/select/segmented/action control binder, drawer focus management,
 * preset dock wiring, transport sync, and telemetry text cache helpers
 * shared across all 9 Interstellar Simulation ControlsHUD.js modules.
 */

import { renderWebGPUErrorOverlay } from '../engine/SimAppShell.js';

/**
 * Updates range slider CSS custom properties, aria-valuetext, and output text.
 * Accepts either a plain format function or a control spec with optional `fromSlider`.
 */
export function syncRangeVisuals(input, valueEl, specOrFormat) {
  const sliderNumeric = Number(input.value);
  const isFn = typeof specOrFormat === 'function';
  const physicalVal = !isFn && specOrFormat.fromSlider
    ? specOrFormat.fromSlider(sliderNumeric)
    : sliderNumeric;
  const format = isFn ? specOrFormat : specOrFormat.format;
  const formatted = format(physicalVal);
  input.style.setProperty('--attr-min', input.min || '0');
  input.style.setProperty('--attr-max', input.max || '1');
  input.style.setProperty('--control-value', String(sliderNumeric));
  input.setAttribute('aria-valuetext', formatted);
  valueEl.textContent = formatted;
  return physicalVal;
}

/**
 * Derives a compact preset pill label from a preset definition.
 */
export function compactPresetLabel(preset, fallbackId, { labelMap = null, stripParens = true } = {}) {
  if (preset.shortName) return preset.shortName;
  if (preset.label) return preset.label;
  const raw = preset.name || fallbackId;
  const cleaned = stripParens ? raw.replace(/\s*\([^)]*\)\s*/g, ' ').trim() : raw;
  if (stripParens && cleaned.length <= 14) return cleaned;
  if (labelMap && labelMap[fallbackId]) return labelMap[fallbackId];
  return cleaned.split(/\s+/).slice(0, 2).join(' ');
}

/**
 * Writes `el.textContent` only when the formatted string changes.
 */
export function setTextIfChanged(el, cache, key, nextText) {
  if (!el || cache[key] === nextText) return;
  cache[key] = nextText;
  el.textContent = nextText;
}

/**
 * Formats FPS and sample accumulation counters for the compact telemetry bar.
 */
export function formatFrameTelemetry(fps, samples, maxSamples = 128) {
  const fpsStr = Number.isFinite(fps) ? `${Math.round(fps)}` : '--';
  const smpStr = Number.isFinite(samples) ? `${samples}/${maxSamples}` : '--';
  return `${fpsStr} · ${smpStr}`;
}

/**
 * Queries a map of element keys to DOM IDs (or fallback ID arrays).
 */
export function queryElementsById(idMap) {
  const out = {};
  for (const [key, spec] of Object.entries(idMap)) {
    if (Array.isArray(spec)) {
      let el = null;
      for (const id of spec) {
        el = document.getElementById(id);
        if (el) break;
      }
      out[key] = el;
    } else {
      out[key] = document.getElementById(spec);
    }
  }
  return out;
}

function attachDraggingListeners(input, draggingKeys, key) {
  const markStart = () => draggingKeys.add(key);
  const markEnd = () => draggingKeys.delete(key);
  input.addEventListener('pointerdown', markStart);
  input.addEventListener('pointerup', markEnd);
  input.addEventListener('pointercancel', markEnd);
  input.addEventListener('mousedown', markStart);
  input.addEventListener('mouseup', markEnd);
  input.addEventListener('touchstart', markStart, { passive: true });
  input.addEventListener('touchend', markEnd);
  input.addEventListener('change', markEnd);
  input.addEventListener('blur', markEnd);
}

function matchesOptionValue(optVal, targetVal) {
  if (typeof optVal === 'number') {
    return Math.abs(optVal - Number(targetVal)) < 1e-4;
  }
  return String(optVal) === String(targetVal);
}

function buildControlRow(spec, { state, controlBindings, draggingKeys, onParamChange, onAction }) {
  const row = document.createElement('div');
  row.className = 'control-row';
  const controlId = `ctrl-${spec.key}`;

  if (spec.type === 'range') {
    const labelRow = document.createElement('div');
    labelRow.className = 'control-label-row';

    const label = document.createElement('label');
    label.className = 'control-label';
    label.htmlFor = controlId;
    label.textContent = spec.label;

    const valueEl = document.createElement('output');
    valueEl.className = 'control-value tabular';
    valueEl.htmlFor = controlId;

    labelRow.append(label, valueEl);
    row.appendChild(labelRow);

    const input = document.createElement('input');
    input.type = 'range';
    input.id = controlId;
    input.className = 'hud-slider';
    input.min = String(spec.min);
    input.max = String(spec.max);
    input.step = String(spec.step);

    const initialPhysical = state[spec.key] ?? spec.min;
    const initialSlider = spec.toSlider ? spec.toSlider(initialPhysical) : initialPhysical;
    input.value = String(initialSlider);
    syncRangeVisuals(input, valueEl, spec);

    attachDraggingListeners(input, draggingKeys, spec.key);

    input.addEventListener('input', () => {
      const nextVal = syncRangeVisuals(input, valueEl, spec);
      onParamChange(spec.key, nextVal);
    });

    row.appendChild(input);

    if (spec.hints) {
      const hintsRow = document.createElement('div');
      hintsRow.className = 'control-scale-hints';
      const leftHint = document.createElement('span');
      leftHint.textContent = spec.hints[0];
      const rightHint = document.createElement('span');
      rightHint.textContent = spec.hints[1];
      hintsRow.append(leftHint, rightHint);
      row.appendChild(hintsRow);
    }

    controlBindings.set(spec.key, {
      type: 'range',
      input,
      get() {
        const raw = Number(input.value);
        return spec.fromSlider ? spec.fromSlider(raw) : raw;
      },
      set(val) {
        if (val === undefined || val === null || draggingKeys.has(spec.key)) return;
        const sliderVal = spec.toSlider ? spec.toSlider(val) : val;
        input.value = String(sliderVal);
        syncRangeVisuals(input, valueEl, spec);
      },
    });
  } else if (spec.type === 'select') {
    const label = document.createElement('label');
    label.className = 'control-label';
    label.htmlFor = controlId;
    label.textContent = spec.label;
    row.appendChild(label);

    const select = document.createElement('select');
    select.id = controlId;
    select.className = 'hud-select';

    for (const opt of spec.options) {
      const optionEl = document.createElement('option');
      optionEl.value = String(opt.value);
      optionEl.textContent = opt.label;
      select.appendChild(optionEl);
    }

    if (state[spec.key] !== undefined) {
      select.value = String(state[spec.key]);
    }

    select.addEventListener('change', () => {
      onParamChange(spec.key, Number(select.value));
    });

    row.appendChild(select);
    controlBindings.set(spec.key, {
      type: 'select',
      set(val) {
        if (val === undefined || val === null) return;
        select.value = String(val);
      },
    });
  } else if (spec.type === 'segmented') {
    const labelId = `${controlId}-label`;
    const label = document.createElement('span');
    label.id = labelId;
    label.className = 'control-label';
    label.textContent = spec.label;
    row.appendChild(label);

    const group = document.createElement('div');
    group.id = controlId;
    group.className = 'segmented-group';
    group.style.setProperty('--seg-cols', String(spec.options.length));
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-labelledby', labelId);

    const buttons = [];

    const selectSegment = (val, emit) => {
      let matchedEntry = null;
      for (const entry of buttons) {
        const active = matchesOptionValue(entry.value, val);
        entry.btn.setAttribute('aria-checked', active ? 'true' : 'false');
        if (active) matchedEntry = entry;
      }
      if (emit && matchedEntry && !matchedEntry.btn.disabled) {
        onParamChange(spec.key, matchedEntry.value);
      }
    };

    spec.options.forEach((opt, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = `${controlId}-${opt.value}`;
      btn.dataset.value = String(opt.value);
      btn.className = 'segmented-btn';
      btn.setAttribute('role', 'radio');
      btn.setAttribute('aria-checked', 'false');
      btn.textContent = opt.label;

      btn.addEventListener('click', () => {
        if (!btn.disabled) {
          selectSegment(opt.value, true);
        }
      });
      btn.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
          e.preventDefault();
          const next = buttons[(idx + 1) % buttons.length];
          next.btn.focus();
          if (!next.btn.disabled) selectSegment(next.value, true);
        } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
          e.preventDefault();
          const prev = buttons[(idx - 1 + buttons.length) % buttons.length];
          prev.btn.focus();
          if (!prev.btn.disabled) selectSegment(prev.value, true);
        }
      });

      buttons.push({ btn, value: opt.value });
      group.appendChild(btn);
    });

    selectSegment(state[spec.key] ?? spec.options[0].value, false);
    row.appendChild(group);

    let statusEl = null;
    if (spec.statusNoteId) {
      statusEl = document.createElement('p');
      statusEl.id = spec.statusNoteId;
      statusEl.className = 'control-status-note';
      statusEl.setAttribute('role', 'status');
      statusEl.setAttribute('aria-live', 'polite');
      statusEl.hidden = true;
      row.appendChild(statusEl);
    }

    controlBindings.set(spec.key, {
      type: 'segmented',
      group,
      statusEl,
      set(val) {
        if (val === undefined || val === null) return;
        selectSegment(val, false);
      },
      setDisabled(disabled) {
        const dis = Boolean(disabled);
        group.setAttribute('aria-busy', dis ? 'true' : 'false');
        for (const entry of buttons) {
          entry.btn.disabled = dis;
        }
      },
      setOptionDisabled(val, disabled) {
        for (const entry of buttons) {
          if (matchesOptionValue(entry.value, val)) {
            entry.btn.disabled = Boolean(disabled);
          }
        }
      },
    });
  } else if (spec.type === 'action') {
    const labelRow = document.createElement('div');
    labelRow.className = 'control-label-row';

    const label = document.createElement('span');
    label.className = 'control-label';
    label.textContent = spec.label;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = controlId;
    btn.className = 'segmented-btn';
    btn.style.padding = '4px 12px';
    btn.style.flex = '0 0 auto';
    btn.textContent = spec.buttonLabel || spec.label;
    btn.addEventListener('click', () => onAction(spec.action || spec.key));

    labelRow.append(label, btn);
    row.appendChild(labelRow);
  }

  return row;
}

/**
 * Creates a complete Observatory ControlsHUD instance with shared drawer focus handling,
 * control section generation, preset dock sync, transport button wiring, HUD visibility
 * toggle, loading/error states, and telemetry text caching.
 */
export function createControlsHUD({
  sections = [],
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
  labelMap = null,
  stripParens = true,
  extraButtons = [],
  onSyncTransport = null,
  onDrawerOpen = null,
  onSkyStatus = null,
  onUpdateTelemetry = null,
} = {}) {
  const hudChrome = document.getElementById('hud-chrome');
  const controlsToggle = document.getElementById('controls-toggle');
  const controlsClose = document.getElementById('controls-close');
  const controlsDrawer = document.getElementById('controls-drawer');
  const controlsSections = document.getElementById('controls-sections');
  const presetList = document.getElementById('preset-list');

  const presetBadge = document.getElementById('hud-preset-badge');
  const skyBadge = document.getElementById('hud-sky-badge');
  const drawerRendererName = document.getElementById('drawer-renderer-name');

  const btnPlayPause = document.getElementById('btn-play-pause');
  const labelPlayPause = document.getElementById('label-play-pause');
  const btnAutoOrbit = document.getElementById('btn-auto-orbit');
  const btnResetCamera =
    document.getElementById('btn-reset-cam') || document.getElementById('btn-reset-camera');
  const btnScreenshot =
    document.getElementById('btn-capture-png') || document.getElementById('btn-screenshot');
  const btnHideHud = document.getElementById('btn-hide-hud');
  const btnHideUi = document.getElementById('btn-hide-ui');
  const btnRestoreHud = document.getElementById('btn-restore-hud');

  const loadingIndicator = document.getElementById('loading-indicator');
  const loadingMessage = document.getElementById('loading-message');
  const errorNotice = document.getElementById('webgpu-error');

  const controlBindings = new Map();
  const draggingKeys = new Set();
  const presetButtons = new Map();
  const presetMeta = new Map();
  const textCache = Object.create(null);

  let drawerOpen = false;
  let hudVisible = true;
  let lastHideTrigger = btnHideUi || btnHideHud;

  const setText = (el, key, nextText) => setTextIfChanged(el, textCache, key, nextText);

  const ctx = {
    state,
    controlBindings,
    draggingKeys,
    textCache,
    setText,
    drawerRendererName,
    skyBadge,
    isDrawerOpen: () => drawerOpen,
    syncTransportState,
    setFrameText: (el, fps, samples) => {
      if (Number.isFinite(fps) || Number.isFinite(samples)) {
        setText(el, 'frame', formatFrameTelemetry(fps, samples));
      }
    },
    setRendererText: (rendererName) => {
      if (rendererName) {
        setText(drawerRendererName, 'rendererName', String(rendererName));
      }
    },
  };

  function setDrawerOpen(open, { returnFocus = false } = {}) {
    drawerOpen = Boolean(open);
    controlsDrawer.classList.toggle('is-open', drawerOpen);
    controlsDrawer.setAttribute('aria-hidden', drawerOpen ? 'false' : 'true');
    controlsDrawer.inert = !drawerOpen;
    controlsToggle.setAttribute('aria-expanded', drawerOpen ? 'true' : 'false');

    if (drawerOpen) {
      if (onDrawerOpen) onDrawerOpen(ctx);
      controlsClose.focus({ preventScroll: true });
    } else if (returnFocus && hudVisible) {
      controlsToggle.focus({ preventScroll: true });
    }
  }

  function buildControls() {
    controlsSections.textContent = '';

    for (const section of sections) {
      const details = document.createElement('details');
      details.className = 'control-section';
      details.open = Boolean(section.open);

      const summary = document.createElement('summary');
      const titleSpan = document.createElement('span');
      titleSpan.textContent = section.title;
      summary.appendChild(titleSpan);
      details.appendChild(summary);

      const body = document.createElement('div');
      body.className = 'section-body';

      for (const spec of section.controls) {
        body.appendChild(
          buildControlRow(spec, { state, controlBindings, draggingKeys, onParamChange, onAction })
        );
      }

      details.appendChild(body);
      controlsSections.appendChild(details);
    }
  }

  function buildPresets() {
    presetList.textContent = '';
    presetButtons.clear();
    presetMeta.clear();

    presets.forEach((preset, index) => {
      const id = preset.id ?? String(index);
      const fullName = preset.name || preset.label || id;
      const displayName = compactPresetLabel(preset, id, { labelMap, stripParens });
      presetMeta.set(id, fullName);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-btn';
      btn.dataset.presetId = id;
      btn.setAttribute('aria-pressed', 'false');
      if (displayName !== fullName) {
        btn.setAttribute('aria-label', `${fullName} (Preset ${index + 1})`);
      }

      const keycap = document.createElement('kbd');
      keycap.className = 'keycap';
      keycap.textContent = String(preset.hotkey || index + 1);

      const text = document.createElement('span');
      text.textContent = displayName;

      btn.append(keycap, text);
      btn.addEventListener('click', () => onPresetSelect(id));

      presetButtons.set(id, btn);
      presetList.appendChild(btn);
    });
  }

  function syncTransportState(targetState) {
    if (!targetState) return;

    if ('paused' in targetState && btnPlayPause && labelPlayPause) {
      const isPaused = Boolean(targetState.paused);
      btnPlayPause.setAttribute('aria-pressed', isPaused ? 'true' : 'false');
      labelPlayPause.textContent = isPaused ? 'Resume' : 'Pause';
    }

    if ('autoOrbit' in targetState && btnAutoOrbit) {
      btnAutoOrbit.setAttribute('aria-pressed', Boolean(targetState.autoOrbit) ? 'true' : 'false');
    }

    if (onSyncTransport) {
      onSyncTransport(targetState, ctx);
    }
  }

  function syncState(newState) {
    if (!newState || typeof newState !== 'object') return;
    for (const [key, binding] of controlBindings.entries()) {
      if (key in newState && !draggingKeys.has(key)) {
        binding.set(newState[key]);
      }
    }
    syncTransportState(newState);
  }

  function setActivePreset(presetId) {
    for (const [id, btn] of presetButtons.entries()) {
      const active = id === presetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    const label = presetMeta.get(presetId) || presetId || 'Custom';
    setText(presetBadge, 'presetBadge', label);
  }

  function setSkyStatus(text) {
    if (!text) return;
    if (onSkyStatus) {
      onSkyStatus(String(text), ctx);
    } else {
      setText(skyBadge, 'skyBadge', String(text));
    }
  }

  function updateTelemetry(...args) {
    if (onUpdateTelemetry) {
      onUpdateTelemetry(ctx, ...args);
    }
  }

  function toggleHud(visible) {
    const next = typeof visible === 'boolean' ? visible : !hudVisible;
    const focusWasInsideChrome = hudChrome.contains(document.activeElement);
    const focusWasOnRestore = document.activeElement === btnRestoreHud;
    hudVisible = next;

    hudChrome.classList.toggle('is-hud-hidden', !hudVisible);
    hudChrome.inert = !hudVisible;
    btnRestoreHud.hidden = hudVisible;

    if (!hudVisible && drawerOpen) {
      setDrawerOpen(false);
    }

    if (!hudVisible && focusWasInsideChrome) {
      btnRestoreHud.focus({ preventScroll: true });
    } else if (hudVisible && focusWasOnRestore) {
      (lastHideTrigger || btnHideUi || btnHideHud)?.focus({ preventScroll: true });
    }

    return hudVisible;
  }

  function setLoading(isLoading, message) {
    loadingIndicator.hidden = !Boolean(isLoading);
    if (message) {
      setText(loadingMessage, 'loading', String(message));
    }
  }

  function setError(error) {
    renderWebGPUErrorOverlay(errorNotice, error);
  }

  // Wire drawer open/close
  controlsToggle.addEventListener('click', () => {
    setDrawerOpen(!drawerOpen, { returnFocus: drawerOpen });
  });
  controlsClose.addEventListener('click', () => {
    setDrawerOpen(false, { returnFocus: true });
  });
  controlsDrawer.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && drawerOpen) {
      e.stopPropagation();
      setDrawerOpen(false, { returnFocus: true });
    }
  });

  // Wire transport actions
  btnPlayPause?.addEventListener('click', () => onAction('togglePause'));
  btnAutoOrbit?.addEventListener('click', () => onAction('toggleAutoOrbit'));
  btnResetCamera?.addEventListener('click', () => onAction('resetCamera'));
  btnScreenshot?.addEventListener('click', () => onAction('screenshot'));
  for (const extra of extraButtons) {
    const el = typeof extra.el === 'string' ? document.getElementById(extra.el) : extra.el;
    if (el) {
      el.addEventListener('click', () => onAction(extra.action));
    }
  }
  if (btnHideHud) {
    btnHideHud.addEventListener('click', () => {
      lastHideTrigger = btnHideHud;
      onAction('toggleHud');
    });
  }
  if (btnHideUi) {
    btnHideUi.addEventListener('click', () => {
      lastHideTrigger = btnHideUi;
      onAction('toggleHud');
    });
  }
  btnRestoreHud.addEventListener('click', () => onAction('toggleHud'));

  // Initialize UI
  buildControls();
  buildPresets();
  syncState(state);
  setDrawerOpen(false);
  if (presets.length > 0) {
    setActivePreset(state.presetId || presets[0].id);
  }

  return {
    syncState,
    updateTelemetry,
    setActivePreset,
    setSkyStatus,
    toggleHud,
    setLoading,
    setError,
  };
}
