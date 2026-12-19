/**
 * ControlsHUD.js — Observatory HUD, compact special-relativistic telemetry bar,
 * preset/transport dock, and collapsible SR Flight & Spectral Optics drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

function formatRapidityValue(eta) {
  const safeEta = Math.max(0, Math.min(7.65, Number(eta) || 0));
  const beta = Math.tanh(safeEta);
  const gamma = Math.cosh(safeEta);
  let betaStr;
  if (beta >= 0.999999) betaStr = beta.toFixed(7);
  else if (beta >= 0.9999) betaStr = beta.toFixed(6);
  else if (beta >= 0.99) betaStr = beta.toFixed(5);
  else betaStr = beta.toFixed(4);
  const gammaStr = gamma >= 100 ? gamma.toFixed(1) : gamma.toFixed(2);
  return `${betaStr}c (γ ${gammaStr})`;
}

const CONTROL_SECTIONS = [
  {
    id: 'flight',
    title: 'Relativistic Flight',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'flightMode',
        label: 'Flight Mode',
        options: [
          { value: 0, label: 'Manual v/c' },
          { value: 1, label: '1g Accel' },
        ],
      },
      {
        type: 'range',
        key: 'rapidity',
        label: 'Rapidity / Velocity (η · v/c)',
        min: 0.0,
        max: 7.65,
        step: 0.01,
        hints: ['0.00c (Rest)', '0.9999996c (γ 1050)'],
        format: formatRapidityValue,
      },
      {
        type: 'range',
        key: 'properAccelG',
        label: 'Proper Acceleration',
        min: 0.1,
        max: 5.0,
        step: 0.1,
        hints: ['0.1 g', '5.0 g'],
        format: (v) => `${v.toFixed(1)} g`,
      },
      {
        type: 'segmented',
        key: 'flightDir',
        label: 'Thrust Direction',
        options: [
          { value: 1, label: 'Forward' },
          { value: -1, label: 'Reverse' },
        ],
      },
      {
        type: 'segmented',
        key: 'aberrationMode',
        label: 'Lorentz Aberration',
        options: [
          { value: 1, label: 'Exact SR' },
          { value: 0, label: 'Rest Frame' },
        ],
      },
    ],
  },
  {
    id: 'spectral',
    title: 'Spectral Sky & Foreground',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'cmbVisibility',
        label: 'CMB Shell Gain',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'segmented',
        key: 'catalogMode',
        label: 'Starfield Source',
        options: [
          { value: 1, label: 'Real Catalog' },
          { value: 0, label: 'Procedural' },
        ],
      },
      {
        type: 'range',
        key: 'starDensity',
        label: 'Starfield Density',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'uvIrGain',
        label: 'UV / IR Star Shift Gain',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'geometryVisibility',
        label: 'Terrell Beacons & Rings',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'dustDensity',
        label: 'Hydrogen Dust Streaks',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
    ],
  },
  {
    id: 'optics',
    title: 'Optics, Sky & Quality',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'exposure',
        label: 'Exposure',
        min: 0.3,
        max: 3.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'bloomIntensity',
        label: 'HDR Bloom',
        min: 0.0,
        max: 1.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'anamorphicIntensity',
        label: 'Anamorphic Streak',
        min: 0.0,
        max: 1.2,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'skyIntensity',
        label: 'Sky Brightness',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'select',
        key: 'skyMode',
        label: 'Background Sky Source',
        options: [
          { value: 0, label: '4K Milky Way' },
          { value: 1, label: 'Procedural' },
        ],
      },
      {
        type: 'segmented',
        key: 'quality',
        label: 'Ray-Trace Quality',
        options: [
          { value: 0, label: 'Performance' },
          { value: 1, label: 'Balanced' },
          { value: 2, label: 'Cinema' },
        ],
      },
      {
        type: 'segmented',
        key: 'resolutionScale',
        label: 'Render Resolution',
        options: [
          { value: 0.5, label: '0.5×' },
          { value: 0.75, label: '0.75×' },
          { value: 1.0, label: '1.0×' },
        ],
      },
    ],
  },
];

function formatBetaText(beta) {
  if (!Number.isFinite(beta)) return '--';
  if (beta >= 0.999999) return `${beta.toFixed(7)}c`;
  if (beta >= 0.9999) return `${beta.toFixed(6)}c`;
  if (beta >= 0.99) return `${beta.toFixed(5)}c`;
  return `${beta.toFixed(4)}c`;
}

function formatGammaText(gamma) {
  if (!Number.isFinite(gamma)) return '--';
  if (gamma >= 100) return gamma.toFixed(1);
  if (gamma >= 10) return gamma.toFixed(2);
  return gamma.toFixed(3);
}

function formatDopplerFactor(d) {
  if (!Number.isFinite(d)) return '--';
  if (d >= 100) return `${Math.round(d)}×`;
  if (d >= 10) return `${d.toFixed(1)}×`;
  if (d >= 0.1) return `${d.toFixed(2)}×`;
  if (d >= 0.01) return `${d.toFixed(3)}×`;
  return `${d.toExponential(1)}×`;
}

function formatCmbTemp(tempK) {
  if (!Number.isFinite(tempK)) return '--';
  return tempK >= 100 ? `${Math.round(tempK)} K` : `${tempK.toFixed(1)} K`;
}

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telBeta: 'tel-beta',
    telGamma: 'tel-gamma',
    telDoppler: 'tel-doppler',
    telTime: 'tel-time',
    telCmbTemp: 'tel-cmb-temp',
    telFrame: 'tel-frame',
    drawerPhysicsMeta: 'drawer-physics-meta',
    btnFlipView: 'btn-flip-view',
  });

  let latestRapidity = Number.isFinite(state.rapidity) ? state.rapidity : undefined;
  let lastFlipPressed = null;

  const syncFlipButton = (isAft) => {
    if (!els.btnFlipView) return;
    const nextFlip = isAft ? 'true' : 'false';
    if (nextFlip !== lastFlipPressed) {
      lastFlipPressed = nextFlip;
      els.btnFlipView.setAttribute('aria-pressed', nextFlip);
    }
  };

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    extraButtons: [{ el: els.btnFlipView, action: 'flipView' }],
    onDrawerOpen(ctx) {
      if (Number.isFinite(latestRapidity) && !ctx.draggingKeys.has('rapidity')) {
        const rapBinding = ctx.controlBindings.get('rapidity');
        if (rapBinding && Math.abs(rapBinding.get() - latestRapidity) > 5e-4) {
          rapBinding.set(latestRapidity);
        }
      }
    },
    onSyncTransport(targetState) {
      if ('isAft' in targetState) {
        syncFlipButton(targetState.isAft);
      }
    },
    onUpdateTelemetry(ctx, tel = {}, stateArg = null, diagArg = null) {
      const flightMode = Number(tel?.flightMode ?? stateArg?.flightMode ?? 0);
      const aberrationMode = Number(
        tel?.aberrationMode ?? stateArg?.aberrationMode ?? ((tel?.aberrationStrength ?? 1) > 0.5 ? 1 : 0)
      );
      const rapidity = Number.isFinite(tel?.rapidity)
        ? tel.rapidity
        : Number.isFinite(stateArg?.rapidity) ? stateArg.rapidity : undefined;

      const beta = Number.isFinite(tel?.trueBeta)
        ? tel.trueBeta
        : Number.isFinite(tel?.beta)
          ? tel.beta
          : Number.isFinite(rapidity) ? Math.tanh(rapidity) : undefined;
      const gamma = Number.isFinite(tel?.trueGamma)
        ? tel.trueGamma
        : Number.isFinite(tel?.gamma)
          ? tel.gamma
          : Number.isFinite(rapidity) ? Math.cosh(rapidity) : undefined;
      const dopplerFwd = Number.isFinite(tel?.trueDopplerFwd)
        ? tel.trueDopplerFwd
        : Number.isFinite(tel?.dopplerFwd)
          ? tel.dopplerFwd
          : Number.isFinite(rapidity) ? Math.exp(rapidity) : undefined;
      const dopplerAft = Number.isFinite(tel?.trueDopplerAft)
        ? tel.trueDopplerAft
        : Number.isFinite(tel?.dopplerAft)
          ? tel.dopplerAft
          : Number.isFinite(rapidity) ? Math.exp(-rapidity) : undefined;

      const properTimeYr = tel?.properTimeYr ?? stateArg?.properTimeYr;
      const coordTimeYr = tel?.coordTimeYr;
      const cmbPeakTempK = Number.isFinite(tel?.cmbPeakTempK)
        ? tel.cmbPeakTempK
        : Number.isFinite(dopplerFwd) ? 2.7255 * dopplerFwd : undefined;

      const fps = diagArg?.fps ?? tel?.fps;
      const samples = diagArg?.samples ?? tel?.samples;
      const rendererName = diagArg?.gpuRenderer ?? tel?.rendererName;

      if (Number.isFinite(beta)) {
        ctx.setText(els.telBeta, 'beta', formatBetaText(beta));
      }

      if (Number.isFinite(gamma)) {
        ctx.setText(els.telGamma, 'gamma', formatGammaText(gamma));
      }

      if (Number.isFinite(dopplerFwd) && Number.isFinite(dopplerAft)) {
        ctx.setText(
          els.telDoppler,
          'doppler',
          `${formatDopplerFactor(dopplerFwd)} / ${formatDopplerFactor(dopplerAft)}`
        );
      }

      if (flightMode === 1 && Number.isFinite(properTimeYr) && Number.isFinite(coordTimeYr)) {
        ctx.setText(els.telTime, 'time', `${properTimeYr.toFixed(2)} / ${coordTimeYr.toFixed(2)} yr`);
      } else if (Number.isFinite(gamma)) {
        const rateStr = gamma >= 100 ? gamma.toFixed(1) : gamma.toFixed(2);
        ctx.setText(els.telTime, 'time', `${rateStr}×`);
      }

      if (Number.isFinite(cmbPeakTempK)) {
        ctx.setText(els.telCmbTemp, 'cmbTemp', formatCmbTemp(cmbPeakTempK));
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(rapidity) || Number.isFinite(gamma)) {
        const srLabel = aberrationMode === 0 ? 'Rest Frame' : 'Exact SR';
        const etaStr = Number.isFinite(rapidity) ? rapidity.toFixed(2) : '--';
        const gammaStr = Number.isFinite(gamma) ? formatGammaText(gamma) : '--';
        const phaseStr = flightMode === 1 && tel?.phase ? ` · ${tel.phase}` : '';
        ctx.setText(els.drawerPhysicsMeta, 'physicsMeta', `${srLabel} · η ${etaStr} · γ ${gammaStr}${phaseStr}`);
      }

      ctx.setRendererText(rendererName);

      if (Number.isFinite(rapidity)) {
        latestRapidity = rapidity;
      }

      // Keep #ctrl-rapidity visually synced during 1g Accel without fighting manual slider drag
      if (ctx.isDrawerOpen() && flightMode === 1 && Number.isFinite(rapidity) && !ctx.draggingKeys.has('rapidity')) {
        const rapBinding = ctx.controlBindings.get('rapidity');
        if (rapBinding && document.activeElement !== rapBinding.input) {
          if (Math.abs(rapBinding.get() - rapidity) > 5e-4) {
            rapBinding.set(rapidity);
          }
        }
      }

      if (typeof tel?.isAft === 'boolean') {
        syncFlipButton(tel.isAft);
      }
    },
  });
}
