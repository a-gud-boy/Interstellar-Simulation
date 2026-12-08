/**
 * cursorProbeOverlay.js — Glassmorphic Scientific Cursor Probe readout card
 * + canvas crosshair reticle (`X` hotkey).
 */

/**
 * Formats a raw 64-byte CursorProbe reading into display cells per simulator.
 * Pure function safe in Node.js and browser environments.
 * @param {string} simId
 * @param {object | null | undefined} reading
 */
export function formatCursorProbeReading(simId, reading) {
  if (!reading || !reading.valid) {
    return {
      region: 'HOVER CANVAS',
      cells: [
        { label: 'Redshift g', value: '—' },
        { label: 'Impact b', value: '—' },
        { label: 'Plasma T', value: '—' },
        { label: 'Optical τ', value: '—' },
      ],
      footer: 'Move pointer over spacetime view',
    };
  }

  const m0 = reading.metrics0 || [0, 0, 0, 0];
  const m1 = reading.metrics1 || [0, 0, 0, 0];
  const wh = reading.worldHit || [0, 0, 0, 0];

  if (simId === 'blackhole' || !simId) {
    const g = Number(m0[0]) || 0;
    const b = Number(m0[1]) || 0;
    const tLocal = Number(m0[2]) || 0;
    const tau = Number(m0[3]) || 0;
    const rMin = Number(m1[0]) || 0;
    const deflectionDeg = Number(m1[1]) || 0;
    const rHit = Number(m1[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);

    const region =
      hitCode === 1
        ? 'ACCRETION DISK'
        : hitCode === 2
          ? 'EVENT HORIZON'
          : hitCode === 3
            ? 'POLAR JET'
            : 'LENSED SKY';

    const cells = [
      {
        label: 'Redshift g',
        value: hitCode === 2 ? '0.000 (∞)' : g.toFixed(3),
      },
      {
        label: 'Impact b',
        value: `${b.toFixed(2)} M`,
      },
      {
        label: 'Plasma T',
        value: tLocal > 50 ? `${Math.round(tLocal).toLocaleString('en-US')} K` : '—',
      },
      {
        label: 'Optical τ',
        value: tau > 1e-4 ? tau.toFixed(3) : '0.000',
      },
    ];

    const footerParts = [`r_min ${rMin.toFixed(2)} M`, `Δθ ${deflectionDeg.toFixed(1)}°`];
    if (hitCode === 1 && rHit > 0.1) {
      footerParts.push(`r_hit ${rHit.toFixed(2)} M`);
    }

    return {
      region,
      cells,
      footer: footerParts.join(' · '),
    };
  }

  if (simId === 'wormhole') {
    const minAbsL = Number(m0[0]) || 0;
    const b = Number(m0[1]) || 0;
    const winding = Number(m0[2]) || 0;
    const onA = (Number(m0[3]) || 0) > 0.5;
    const hitCode = Math.round(Number(wh[3]) || 1);
    const region = hitCode === 3 ? 'THROAT RING' : hitCode === 2 ? 'UNIVERSE B' : 'UNIVERSE A';
    return {
      region,
      cells: [
        { label: 'Min |l|', value: `${minAbsL.toFixed(2)} M` },
        { label: 'Impact b', value: `${b.toFixed(2)} M` },
        { label: 'Winding', value: `${winding.toFixed(2)} rev` },
        { label: 'Side', value: onA ? 'Univ A' : 'Univ B' },
      ],
      footer: `Δθ ${(Number(m1[1]) || 0).toFixed(1)}° · l_cam ${(Number(m1[2]) || 0).toFixed(2)} M`,
    };
  }

  if (simId === 'binary') {
    const g = Number(m0[0]) || 0;
    const rMin = Number(m0[1]) || 0;
    const tidalK = Number(m0[2]) || 0;
    const flux = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region = hitCode === 2 ? 'EVENT HORIZON' : hitCode === 1 ? 'CIRCUMBINARY DISK' : 'LENSED SKY';
    return {
      region,
      cells: [
        { label: 'Redshift g', value: hitCode === 2 ? '0.000 (∞)' : g.toFixed(3) },
        { label: 'Min r', value: `${rMin.toFixed(2)} M` },
        { label: 'Tidal K', value: tidalK >= 100 ? tidalK.toExponential(1) : tidalK.toFixed(3) },
        { label: 'Flux', value: flux.toFixed(2) },
      ],
      footer: `Sep ${(Number(m1[0]) || 0).toFixed(2)} M · Δθ ${(Number(m1[1]) || 0).toFixed(1)}° · τ ${(Number(m1[2]) || 0).toFixed(2)}`,
    };
  }

  if (simId === 'warp') {
    const t00 = Number(m0[0]) || 0;
    const theta = Number(m0[1]) || 0;
    const gEff = Number(m0[2]) || 0;
    const betaMag = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region =
      hitCode === 3
        ? 'T₀₀ SLICE'
        : hitCode === 2
          ? 'CAUSAL HORIZON'
          : hitCode === 1
            ? 'EXOTIC WALL'
            : 'FLAT / LENSED SKY';
    const t00Str = Math.abs(t00) < 1e-5 ? '0.000' : t00.toExponential(2);
    return {
      region,
      cells: [
        { label: 'Energy T₀₀', value: t00Str },
        { label: 'York θ', value: theta.toFixed(3) },
        { label: 'Doppler g', value: hitCode === 2 ? '0.000 (H)' : `${gEff.toFixed(3)}×` },
        { label: 'Shift |β|', value: `${betaMag.toFixed(2)} c` },
      ],
      footer: `r_eff ${(Number(m1[0]) || 0).toFixed(2)} M · Δθ ${(Number(m1[1]) || 0).toFixed(1)}°`,
    };
  }

  if (simId === 'supernova') {
    const tau = Number(m0[0]) || 0;
    const tempK = Number(m0[1]) || 0;
    const shockV = Number(m0[2]) || 0;
    const dens = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region = hitCode === 2 ? 'PULSAR CORE' : hitCode === 1 ? 'EJECTA FILAMENTS' : 'DEEP SKY';
    const ageYr = Number(m1[2]) || 0;
    const ageLabel =
      ageYr < 0.01
        ? `${(ageYr * 8765.81).toFixed(1)} hr`
        : ageYr < 1.0
          ? `${(ageYr * 365.25).toFixed(1)} d`
          : ageYr >= 1000
            ? `${(ageYr / 1000).toFixed(2)} kyr`
            : `${Math.round(ageYr)} yr`;
    return {
      region,
      cells: [
        { label: 'Optical τ', value: tau > 1e-4 ? tau.toFixed(3) : '0.000' },
        { label: 'Plasma T', value: tempK > 50 ? `${Math.round(tempK).toLocaleString('en-US')} K` : '—' },
        { label: 'Shock v', value: `${Math.round(shockV)} km/s` },
        { label: 'Density σ', value: dens.toFixed(3) },
      ],
      footer: `r ${(Number(m1[0]) || 0).toFixed(2)} · Age ${ageLabel}`,
    };
  }

  if (simId === 'pulsar') {
    const g = Number(m0[0]) || 0;
    const lShell = Number(m0[1]) || 0;
    const tempK = Number(m0[2]) || 0;
    const flux = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region =
      hitCode === 1
        ? 'NEUTRON CRUST'
        : hitCode === 2
          ? 'MAGNETOSPHERE'
          : hitCode === 3
            ? 'PWN / BEAM'
            : 'LENSED SKY';
    return {
      region,
      cells: [
        { label: 'Redshift g', value: g.toFixed(3) },
        { label: 'Dipole L / b', value: `${lShell.toFixed(2)} R*` },
        { label: 'Plasma T', value: tempK > 50 ? `${Math.round(tempK).toLocaleString('en-US')} K` : '—' },
        { label: 'Flux', value: flux.toFixed(2) },
      ],
      footer: `r_min ${(Number(m1[0]) || 0).toFixed(2)} R* · Δθ ${(Number(m1[1]) || 0).toFixed(1)}°`,
    };
  }

  if (simId === 'starflight') {
    const dFactor = Number(m0[0]) || 1;
    const aberDeg = Number(m0[1]) || 0;
    const beta = Number(m0[2]) || 0;
    const gamma = Number(m0[3]) || 1;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region =
      hitCode === 3
        ? 'CORRIDOR'
        : hitCode === 1
          ? 'BOW BLUESHIFT'
          : hitCode === 2
            ? 'AFT REDSHIFT'
            : 'NEUTRAL FIELD';
    return {
      region,
      cells: [
        { label: 'Doppler D', value: `${dFactor.toFixed(3)}×` },
        { label: 'Aberration', value: `${aberDeg.toFixed(1)}°` },
        { label: 'Speed β', value: `${beta.toFixed(4)} c` },
        { label: 'Lorentz γ', value: gamma.toFixed(2) },
      ],
      footer: `θ_ship ${(Number(m1[2]) || 0).toFixed(1)}° → θ_rest ${(Number(m1[3]) || 0).toFixed(1)}°`,
    };
  }

  if (simId === 'lens-cluster') {
    const kappa = Number(m0[0]) || 0;
    const gammaS = Number(m0[1]) || 0;
    const muMag = Number(m0[2]) || 1;
    const alphaMag = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region = hitCode === 1 ? 'EINSTEIN ARC' : hitCode === 2 ? 'CLUSTER HALO' : 'BACKGROUND SKY';
    return {
      region,
      cells: [
        { label: 'Conv. κ', value: kappa.toFixed(3) },
        { label: 'Shear γ', value: gammaS.toFixed(3) },
        { label: 'Mag. |μ|', value: `${muMag.toFixed(2)}×` },
        { label: 'Defl. |α|', value: `${alphaMag.toFixed(2)}"` },
      ],
      footer: `β (${(Number(m1[0]) || 0).toFixed(2)}, ${(Number(m1[1]) || 0).toFixed(2)}) · θ_E ${(Number(m1[2]) || 0).toFixed(2)}"`,
    };
  }

  if (simId === 'tde') {
    const g = Number(m0[0]) || 0;
    const tempK = Number(m0[1]) || 0;
    const dens = Number(m0[2]) || 0;
    const tau = Number(m0[3]) || 0;
    const hitCode = Math.round(Number(wh[3]) || 0);
    const region =
      hitCode === 3
        ? 'STELLAR CORE'
        : hitCode === 2
          ? 'EVENT HORIZON'
          : hitCode === 1
            ? 'DEBRIS STREAM'
            : 'LENSED SKY';
    return {
      region,
      cells: [
        { label: 'Redshift g', value: hitCode === 2 ? '0.000 (∞)' : g.toFixed(3) },
        { label: 'Stream T', value: tempK > 50 ? `${Math.round(tempK).toLocaleString('en-US')} K` : '—' },
        { label: 'Density', value: dens.toFixed(3) },
        { label: 'Optical τ', value: tau > 1e-4 ? tau.toFixed(3) : '0.000' },
      ],
      footer: `r_min ${(Number(m1[0]) || 0).toFixed(2)} M · Δθ ${(Number(m1[1]) || 0).toFixed(1)}°`,
    };
  }

  return {
    region: 'PROBE READY',
    cells: [
      { label: 'M0.x', value: (Number(m0[0]) || 0).toFixed(3) },
      { label: 'M0.y', value: (Number(m0[1]) || 0).toFixed(3) },
      { label: 'M0.z', value: (Number(m0[2]) || 0).toFixed(3) },
      { label: 'M0.w', value: (Number(m0[3]) || 0).toFixed(3) },
    ],
    footer: `px (${Math.round(reading.pixelX || 0)}, ${Math.round(reading.pixelY || 0)})`,
  };
}

/**
 * Creates and mounts the floating Cursor Probe overlay card + crosshair reticle.
 * @param {HTMLElement} mountEl
 * @param {{ simId?: string }} [opts]
 */
export function createCursorProbeOverlay(mountEl, { simId = 'blackhole' } = {}) {
  const host = mountEl || document.body;

  const root = document.createElement('aside');
  root.id = 'cursor-probe-overlay';
  root.className = 'cursor-probe-overlay';
  root.setAttribute('aria-label', 'Scientific Cursor Probe');
  root.setAttribute('aria-hidden', 'true');
  root.hidden = true;

  root.innerHTML = `
    <div class="cp-header">
      <div class="cp-title-wrap">
        <span class="cp-eyebrow">Cursor probe</span>
        <span class="cp-badge" id="cp-region-badge">HOVER CANVAS</span>
      </div>
      <button type="button" class="cp-close" id="cp-close-btn" aria-label="Close Cursor Probe" title="Close (X)">×</button>
    </div>
    <div class="cp-grid">
      <div class="cp-cell"><span class="cp-label" id="cp-lbl-0">Redshift g</span><span class="cp-val" id="cp-val-0">—</span></div>
      <div class="cp-cell"><span class="cp-label" id="cp-lbl-1">Impact b</span><span class="cp-val" id="cp-val-1">—</span></div>
      <div class="cp-cell"><span class="cp-label" id="cp-lbl-2">Plasma T</span><span class="cp-val" id="cp-val-2">—</span></div>
      <div class="cp-cell"><span class="cp-label" id="cp-lbl-3">Optical τ</span><span class="cp-val" id="cp-val-3">—</span></div>
    </div>
    <div class="cp-foot">
      <span id="cp-foot-summary">Move pointer over spacetime view</span>
      <span>Hot-key: X</span>
    </div>
  `;

  const reticle = document.createElement('div');
  reticle.id = 'cursor-probe-reticle';
  reticle.className = 'cursor-probe-reticle';
  reticle.hidden = true;
  reticle.setAttribute('aria-hidden', 'true');

  host.appendChild(root);
  host.appendChild(reticle);

  const badgeEl = root.querySelector('#cp-region-badge');
  const footSummaryEl = root.querySelector('#cp-foot-summary');
  const closeBtn = root.querySelector('#cp-close-btn');
  const cellEls = [0, 1, 2, 3].map((idx) => ({
    label: root.querySelector(`#cp-lbl-${idx}`),
    value: root.querySelector(`#cp-val-${idx}`),
  }));

  let visible = false;
  let hudHidden = false;
  let onCloseCallback = null;
  let reticleActive = false;
  let reticleX = 0;
  let reticleY = 0;

  function applyVisibility() {
    const show = visible && !hudHidden;
    root.hidden = !show;
    root.classList.toggle('is-open', show);
    root.setAttribute('aria-hidden', show ? 'false' : 'true');
    reticle.hidden = !(show && reticleActive);
  }

  closeBtn?.addEventListener('click', () => {
    setVisible(false);
    onCloseCallback?.(false);
  });

  function setVisible(next) {
    visible = Boolean(next);
    if (!visible) {
      reticleActive = false;
    }
    applyVisibility();
    return visible;
  }

  function setHudHidden(hidden) {
    hudHidden = Boolean(hidden);
    applyVisibility();
  }

  function onClose(cb) {
    onCloseCallback = cb;
  }

  function setReticle(clientX, clientY, active) {
    reticleActive = Boolean(active);
    if (reticleActive && Number.isFinite(clientX) && Number.isFinite(clientY)) {
      reticleX = clientX;
      reticleY = clientY;
      reticle.style.transform = `translate3d(${reticleX.toFixed(1)}px, ${reticleY.toFixed(1)}px, 0)`;
    }
    applyVisibility();
  }

  function update(reading) {
    if (!visible) return;
    const formatted = formatCursorProbeReading(simId, reading);
    if (badgeEl && badgeEl.textContent !== formatted.region) {
      badgeEl.textContent = formatted.region;
    }
    for (let i = 0; i < 4; i++) {
      const cell = formatted.cells[i];
      const slot = cellEls[i];
      if (!cell || !slot) continue;
      if (slot.label && slot.label.textContent !== cell.label) {
        slot.label.textContent = cell.label;
      }
      if (slot.value && slot.value.textContent !== cell.value) {
        slot.value.textContent = cell.value;
      }
    }
    if (footSummaryEl && footSummaryEl.textContent !== formatted.footer) {
      footSummaryEl.textContent = formatted.footer;
    }
  }

  function destroy() {
    root.remove();
    reticle.remove();
  }

  return {
    isVisible: () => visible,
    setVisible,
    setHudHidden,
    onClose,
    setReticle,
    update,
    destroy,
  };
}
