/**
 * ControlsHUD.js — Observatory HUD, compact supernova blast-wave telemetry bar,
 * preset/transport dock (including Detonate & Evolve), and Astrophysics & Optics drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';
import {
  ageToNorm,
  normToAge,
  formatShockAge,
  formatShockRadius,
} from '../engine/Physics.js';

const CONTROL_SECTIONS = [
  {
    id: 'blast',
    title: 'Blast Wave & Ionization',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'paletteMode',
        label: 'Emission Palette',
        options: [
          { value: 0, label: 'Hubble SHO' },
          { value: 1, label: 'True Color' },
          { value: 2, label: 'Chandra / JWST' },
        ],
      },
      {
        type: 'range',
        key: 'shockAge',
        label: 'Shock Expansion Age',
        min: 0.0,
        max: 1.0,
        step: 0.002,
        scale: 'log',
        toSlider: ageToNorm,
        fromSlider: normToAge,
        hints: ['4.4 hr (Breakout)', '18 kyr (Veil)'],
        format: formatShockAge,
      },
      {
        type: 'range',
        key: 'bipolarPower',
        label: 'Bipolar Asymmetry',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'jetPower',
        label: 'Relativistic Jets',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'rtTurbulence',
        label: 'Rayleigh–Taylor Turbulence',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'expansionSpeed',
        label: 'Blast Flow Speed',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
    ],
  },
  {
    id: 'scatter',
    title: 'Dust & Multi-Scattering',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'dustOpacity',
        label: 'Dust Absorption Opacity',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'hgAnisotropy',
        label: 'Forward Scattering (g_HG)',
        min: -0.95,
        max: 0.95,
        step: 0.02,
        hints: ['Backscatter', 'Forward Peak'],
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'starLuminosity',
        label: 'Central Star Luminosity',
        min: 0.1,
        max: 3.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'range',
        key: 'bokDensity',
        label: 'Dark Bok Globules',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'cavityGlow',
        label: 'Pulsar Wind Cavity',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'shellThickness',
        label: 'Shell Thickness',
        min: 0.4,
        max: 2.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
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
          { value: 0, label: 'Hybrid 4K + Micro-Stars' },
          { value: 1, label: '4K NASA/ESO Map' },
          { value: 2, label: 'Procedural Deep Field' },
        ],
      },
      {
        type: 'segmented',
        key: 'quality',
        label: 'Ray-Trace Quality',
        options: [
          { value: 0, label: 'Medium' },
          { value: 1, label: 'High' },
          { value: 2, label: 'Ultra Cinema' },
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

function formatKelvin(tempK) {
  if (!Number.isFinite(tempK) || tempK <= 0) return '--';
  if (tempK >= 100000) return `${Math.round(tempK / 1000)}k K`;
  if (tempK >= 10000) return `${(tempK / 1000).toFixed(1)}k K`;
  return `${Math.round(tempK)} K`;
}

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telShockRadius: 'tel-shock-radius',
    telVelocity: 'tel-velocity',
    telOpticalDepth: 'tel-optical-depth',
    telCentralTemp: 'tel-central-temp',
    telRegime: 'tel-regime',
    telFrame: 'tel-frame',
    drawerPhysicsMeta: 'drawer-physics-meta',
    btnDetonate: 'btn-detonate',
    labelDetonate: 'label-detonate',
  });

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    extraButtons: [{ el: els.btnDetonate, action: 'toggleDetonate' }],
    onSyncTransport(targetState) {
      if ('evolving' in targetState && els.btnDetonate && els.labelDetonate) {
        const isEvolving = Boolean(targetState.evolving);
        els.btnDetonate.setAttribute('aria-pressed', isEvolving ? 'true' : 'false');
        els.labelDetonate.textContent = isEvolving ? 'Stop' : 'Detonate';
      }
    },
    onUpdateTelemetry(ctx, {
      fps,
      samples,
      shockRadiusLy,
      expansionVelocityKms,
      opticalDepth,
      centralTempK,
      regimeLabel,
      paletteLabel,
      rendererName,
    } = {}) {
      if (Number.isFinite(shockRadiusLy)) {
        ctx.setText(els.telShockRadius, 'shockRadius', formatShockRadius(shockRadiusLy));
      }

      if (Number.isFinite(expansionVelocityKms)) {
        ctx.setText(
          els.telVelocity,
          'velocity',
          `${Math.round(expansionVelocityKms).toLocaleString('en-US')} km/s`
        );
      }

      if (Number.isFinite(opticalDepth)) {
        ctx.setText(els.telOpticalDepth, 'opticalDepth', opticalDepth.toFixed(2));
      }

      if (Number.isFinite(centralTempK)) {
        ctx.setText(els.telCentralTemp, 'centralTemp', formatKelvin(centralTempK));
      }

      if (regimeLabel) {
        ctx.setText(els.telRegime, 'regime', String(regimeLabel));
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (regimeLabel || Number.isFinite(opticalDepth)) {
        const pal = paletteLabel || 'True Color';
        const tauStr = Number.isFinite(opticalDepth) ? opticalDepth.toFixed(2) : '--';
        ctx.setText(els.drawerPhysicsMeta, 'physicsMeta', `${pal} · τ ${tauStr}`);
      }

      ctx.setRendererText(rendererName);
    },
  });
}
