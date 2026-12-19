/**
 * ControlsHUD.js — Observatory HUD, compact binary telemetry bar, preset/transport dock,
 * and collapsible Binary Physics & Optics drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'spacetime',
    title: 'Binary Spacetime & GW',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'massRatio',
        label: 'Mass Ratio (q = m₂/m₁)',
        min: 0.05,
        max: 1.0,
        step: 0.01,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'separation',
        label: 'Orbital Separation (d/M)',
        min: 2.2,
        max: 16.0,
        step: 0.1,
        format: (v) => `${v.toFixed(1)} M`,
      },
      {
        type: 'range',
        key: 'orbitalInclination',
        label: 'Orbital Inclination',
        min: 5.0,
        max: 90.0,
        step: 0.5,
        hints: ['Face-On 5°', 'Edge-On 90°'],
        format: (v) => `${v.toFixed(1)}°`,
      },
      {
        type: 'range',
        key: 'gwAmplitude',
        label: 'GW Strain Exaggeration',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'segmented',
        key: 'inspiralMode',
        label: '2.5PN Inspiral Evolution',
        options: [
          { value: 0, label: 'Orbital Lock' },
          { value: 1, label: '2.5PN Inspiral' },
        ],
      },
      {
        type: 'range',
        key: 'timeWarp',
        label: 'Time-Warp Speed',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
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
        label: 'Relativistic Beaming',
        min: 0.0,
        max: 1.0,
        step: 0.01,
        hints: ['Cinematic', 'Physical Exact'],
        format: (v) => `${Math.round(v * 100)}% Physical`,
      },
    ],
  },
  {
    id: 'accretion',
    title: 'Circumbinary Disk & Bridges',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'diskTemp',
        label: 'Inner Temperature',
        min: 2500,
        max: 18000,
        step: 100,
        format: (v) => `${Math.round(v).toLocaleString('en-US')} K`,
      },
      {
        type: 'range',
        key: 'diskDensity',
        label: 'Circumbinary Density',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'bridgeIntensity',
        label: 'Tidal Bridges & Mini-Disks',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'diskThickness',
        label: 'Disk Scale Height',
        min: 0.25,
        max: 2.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'range',
        key: 'diskOuterRadius',
        label: 'Outer Radius',
        min: 14,
        max: 46,
        step: 0.5,
        format: (v) => `${v.toFixed(1)} M`,
      },
      {
        type: 'range',
        key: 'turbulence',
        label: 'Filament Turbulence',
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
    telSeparation: 'tel-separation',
    telGwFreq: 'tel-gw-freq',
    telChirpPhase: 'tel-chirp-phase',
    telVelocity: 'tel-velocity',
    telMassRatio: 'tel-mass-ratio',
    telFrame: 'tel-frame',
    drawerMetricMeta: 'drawer-metric-meta',
  });

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    onUpdateTelemetry(ctx, {
      fps,
      samples,
      separationM,
      fGwHz,
      chirpPhaseRad,
      orbitalVelocityC,
      massRatio,
      m1,
      m2,
      rCavity,
      rendererName,
    } = {}) {
      if (Number.isFinite(separationM)) {
        ctx.setText(els.telSeparation, 'separation', `${separationM.toFixed(2)} M`);
      }

      if (Number.isFinite(fGwHz)) {
        ctx.setText(els.telGwFreq, 'gwFreq', `${fGwHz.toFixed(1)} Hz`);
      }

      if (Number.isFinite(chirpPhaseRad)) {
        const deg = (((chirpPhaseRad * 180) / Math.PI) % 360 + 360) % 360;
        ctx.setText(els.telChirpPhase, 'chirpPhase', `${deg.toFixed(0)}°`);
      }

      if (Number.isFinite(orbitalVelocityC)) {
        ctx.setText(els.telVelocity, 'velocity', `${orbitalVelocityC.toFixed(3)} c`);
      }

      if (Number.isFinite(massRatio)) {
        ctx.setText(els.telMassRatio, 'massRatio', `${massRatio.toFixed(2)}`);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(m1) && Number.isFinite(m2) && Number.isFinite(rCavity)) {
        ctx.setText(
          els.drawerMetricMeta,
          'metricMeta',
          `m1 ${m1.toFixed(2)} · m2 ${m2.toFixed(2)} · rcav ${rCavity.toFixed(1)} M`
        );
      }

      ctx.setRendererText(rendererName);
    },
  });
}
