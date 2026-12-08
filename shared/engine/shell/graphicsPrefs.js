/**
 * graphicsPrefs.js — Quality profile, DPR cap, reduced-glass, interactive drag-scale,
 * and Performance drawer control builders for SimAppShell.
 */

import {
  DPR_CAP_OPTIONS,
  GRAPHICS_PROFILES,
  clampDprCap,
  inferQualityProfile,
  saveGraphicsPrefs,
} from '../graphicsProfile.js';

export function createDrawerSegmented(parent, id, labelText, options, initialVal, onSelect) {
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
}

export function createGraphicsPrefsController({
  canvas,
  state,
  graphicsPrefs,
  getRenderer,
  getCamera,
  getHud,
  ctx,
  showToast,
  resetRendererAccumulationCompat,
}) {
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
  let profileControlBinding = null;
  let dprControlBinding = null;

  if (typeof document !== 'undefined') {
    document.body?.classList.toggle('reduced-glass', reducedGlass);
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
    const renderer = getRenderer();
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
    const renderer = getRenderer();
    if (renderer) {
      renderer.resize(state.resolutionScale, dprCap);
      if (state.paused && getCamera()) {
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
    const hud = getHud();
    if ('quality' in state) {
      state.quality = profile.quality;
      hud?.syncState({ quality: state.quality });
    }
    if ('resolutionScale' in state) {
      state.resolutionScale = profile.resolutionScale;
      hud?.syncState({ resolutionScale: state.resolutionScale });
    }
    const renderer = getRenderer();
    if (renderer) {
      renderer.resize(state.resolutionScale, dprCap);
      resetRendererAccumulationCompat(renderer, true);
      if (state.paused && getCamera()) {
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

  function mountPerformanceSection(
    sectionsEl,
    { profilerOpen, cursorProbeOpen, onToggleProfiler, onToggleCursorProbe, handleAction }
  ) {
    if (!sectionsEl || document.getElementById('section-performance')) {
      return { perfProfilerCheckbox: null, perfProbeCheckbox: null, perfProbeRow: null, drawerTourBtn: null };
    }
    const details = document.createElement('details');
    details.className = 'control-section';
    details.id = 'section-performance';
    const summary = document.createElement('summary');
    summary.textContent = 'Display & Performance';
    const body = document.createElement('div');
    body.className = 'section-body';

    profileControlBinding = createDrawerSegmented(
      body,
      'ctrl-quality-profile',
      'Quality Profile',
      Object.values(GRAPHICS_PROFILES).map((p) => ({ value: p.id, label: p.label })),
      qualityProfile,
      (v) => setQualityProfile(v, { persist: true })
    );

    dprControlBinding = createDrawerSegmented(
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
    const perfProfilerCheckbox = makeToggleRow(
      'ctrl-gpu-profiler',
      'GPU Pass Profiler (G)',
      profilerOpen,
      (v) => onToggleProfiler(v)
    );
    const perfProbeCheckbox = makeToggleRow(
      'ctrl-cursor-probe',
      'Cursor Probe (X)',
      cursorProbeOpen,
      (v) => onToggleCursorProbe(v)
    );
    const perfProbeRow = perfProbeCheckbox.closest('.control-label-row');
    if (perfProbeRow) perfProbeRow.hidden = true;

    const actionRow = document.createElement('div');
    actionRow.className = 'drawer-action-row';
    const shareBtn = document.createElement('button');
    shareBtn.type = 'button';
    shareBtn.id = 'btn-drawer-share';
    shareBtn.className = 'drawer-action-btn';
    shareBtn.textContent = 'Copy URL (L)';
    shareBtn.addEventListener('click', () => handleAction('copyShareUrl'));

    const drawerTourBtn = document.createElement('button');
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
    return { perfProfilerCheckbox, perfProbeCheckbox, perfProbeRow, drawerTourBtn };
  }

  return {
    persistGraphics,
    setInteractiveDragScale,
    setReducedGlass,
    setDprCap,
    setQualityProfile,
    mountPerformanceSection,
    getDprCap: () => dprCap,
    getQualityProfile: () => qualityProfile,
    getInteractiveDragScale: () => interactiveDragScale,
    getReducedGlass: () => reducedGlass,
    isPointerDragging: () => isPointerDragging,
    getPrefs: () => ({
      profileId: qualityProfile,
      quality: state.quality ?? null,
      resolutionScale: state.resolutionScale ?? null,
      dprCap,
      interactiveDragScale,
      reducedGlass,
    }),
  };
}
