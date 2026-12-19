/**
 * ControlsHUD.js — Observatory HUD, compact TDE telemetry bar, preset/transport dock,
 * and collapsible Tidal Stream & Kerr Shock controls drawer for sims/tde/.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';
import { renderMathText } from '../../../../shared/ui/mathFormat.js';

const CONTROL_SECTIONS = [
  {
    id: 'encounter',
    title: 'SMBH & Tidal Encounter',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'spin',
        label: 'Kerr Spin (a/M)',
        min: 0.0,
        max: 0.998,
        step: 0.002,
        format: (v) => v.toFixed(3),
      },
      {
        type: 'range',
        key: 'bhMassM6',
        label: 'SMBH Mass (10⁶ M☉)',
        min: 0.2,
        max: 120.0,
        step: 0.2,
        hints: ['0.2×10⁶M☉', '120×10⁶M☉'],
        format: (v) => `${v.toFixed(1)}×10⁶M☉`,
      },
      {
        type: 'range',
        key: 'beta',
        label: 'Penetration (β = rₜ/rₚ)',
        min: 0.4,
        max: 6.5,
        step: 0.05,
        hints: ['Grazing 0.4', 'Deep 6.5'],
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'starMassSolar',
        label: 'Star Mass (M★)',
        min: 0.2,
        max: 10.0,
        step: 0.1,
        format: (v) => `${v.toFixed(1)} M☉`,
      },
      {
        type: 'range',
        key: 'tdePhase',
        label: 'Disruption Stage (τ)',
        min: 0.02,
        max: 1.0,
        step: 0.01,
        hints: ['Tidal Rip', 'Circularized'],
        format: (v) => `${Math.round(v * 100)}%`,
      },
      {
        type: 'range',
        key: 'streamTiltDeg',
        label: 'Orbital Inclination Tilt',
        min: -35.0,
        max: 35.0,
        step: 0.5,
        format: (v) => `${v.toFixed(1)}°`,
      },
      {
        type: 'range',
        key: 'lensingStrength',
        label: 'Gravitational Lensing',
        min: 0.0,
        max: 1.0,
        step: 0.01,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'relativisticMode',
        label: 'Doppler Beaming',
        min: 0.0,
        max: 1.0,
        step: 0.01,
        hints: ['Cinematic', 'Physical Exact'],
        format: (v) => `${Math.round(v * 100)}%`,
      },
    ],
  },
  {
    id: 'stream',
    title: 'Debris Stream, Shock & Jet',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'streamDensity',
        label: 'Tidal Stream Density',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'shockIntensity',
        label: 'Self-Intersection Shock',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'diskDensity',
        label: 'Circularized Disk Density',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'diskTemp',
        label: 'Disk Peak Temperature',
        min: 4000,
        max: 24000,
        step: 200,
        format: (v) => `${Math.round(v).toLocaleString('en-US')} K`,
      },
      {
        type: 'range',
        key: 'jetIntensity',
        label: 'Relativistic Jet Power',
        min: 0.0,
        max: 1.8,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'flowSpeed',
        label: 'Stream Fallback Flow',
        min: 0.0,
        max: 3.0,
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

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telTidalRadius: 'tel-tidal-radius',
    telPericenter: 'tel-pericenter',
    telPrecession: 'tel-precession',
    telFallback: 'tel-fallback',
    telHills: 'tel-hills',
    telFrame: 'tel-frame',
    drawerPhysicsMeta: 'drawer-physics-meta',
    btnDisrupt: 'btn-disrupt',
  });

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    stripParens: false,
    extraButtons: [{ el: els.btnDisrupt, action: 'disruptEvolve' }],
    onSyncTransport(targetState) {
      if ('sweeping' in targetState && els.btnDisrupt) {
        els.btnDisrupt.setAttribute('aria-pressed', targetState.sweeping ? 'true' : 'false');
      }
    },
    onUpdateTelemetry(ctx, tel = {}) {
      if (Number.isFinite(tel.rTidalRg) && Number.isFinite(tel.beta)) {
        ctx.setText(els.telTidalRadius, 'tidal', `${tel.rTidalRg.toFixed(1)} (${tel.beta.toFixed(2)})`);
      }
      if (Number.isFinite(tel.rPeriRg)) {
        const nextPeri = `${tel.rPeriRg.toFixed(1)} r_g`;
        if (els.telPericenter && ctx.textCache.peri !== nextPeri) {
          ctx.textCache.peri = nextPeri;
          renderMathText(els.telPericenter, nextPeri);
        }
      }
      if (Number.isFinite(tel.precessDeg)) {
        ctx.setText(els.telPrecession, 'precess', `${tel.precessDeg.toFixed(1)}°`);
      }
      if (Number.isFinite(tel.eddingtonRatio)) {
        const val = tel.eddingtonRatio >= 100
          ? `${Math.round(tel.eddingtonRatio)}×`
          : `${tel.eddingtonRatio.toFixed(1)}×`;
        ctx.setText(els.telFallback, 'fallback', val);
      }
      if (Number.isFinite(tel.hillsMassM6)) {
        const tag = tel.swallowedDirect ? 'SWALLOW' : `${tel.hillsMassM6.toFixed(0)} M₆`;
        ctx.setText(els.telHills, 'hills', tag);
      }
      ctx.setFrameText(els.telFrame, tel.fps, tel.samples);
      if (Number.isFinite(tel.horizonR) && Number.isFinite(tel.fallbackTimeDays)) {
        ctx.setText(
          els.drawerPhysicsMeta,
          'physicsMeta',
          `r+ ${tel.horizonR.toFixed(2)} M · t_fb ${tel.fallbackTimeDays.toFixed(0)} d`
        );
      }
      ctx.setRendererText(tel.rendererName);
    },
  });
}
