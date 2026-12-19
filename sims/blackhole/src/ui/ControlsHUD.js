/**
 * ControlsHUD.js — Observatory HUD, compact telemetry bar, preset/transport dock,
 * and collapsible Physics & Optics drawer for Gargantua.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'spacetime',
    title: 'Spacetime Physics',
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
        key: 'relativisticMode',
        label: 'Relativistic Mode',
        min: 0.0,
        max: 1.0,
        step: 0.01,
        hints: ['Cinematic', 'Physical Exact'],
        format: (v) => `${Math.round(v * 100)}% Physical`,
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
    ],
  },
  {
    id: 'accretion',
    title: 'Accretion Disk & Corona',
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
        label: 'Plasma Density',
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
        min: 10,
        max: 40,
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
      {
        type: 'range',
        key: 'orbitSpeed',
        label: 'Keplerian Orbit Speed',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'range',
        key: 'jetIntensity',
        label: 'Relativistic Polar Jets',
        min: 0.0,
        max: 1.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'select',
        key: 'polarizationMode',
        label: 'Synchrotron Polarization (EHT)',
        options: [
          { value: 0, label: 'Off (Thermal Continuum)' },
          { value: 1, label: 'B-Field Ticks Overlay' },
          { value: 2, label: 'Stokes EVPA + B-Ticks' },
        ],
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

const PRESET_LABEL_MAP = {
  gargantua: 'Gargantua',
  relativistic: 'Relativistic',
  schwarzschild: 'Schwarzschild',
  millers: "Miller's",
  m87: 'EHT M87*',
  quasar: 'Quasar',
};

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telDistance: 'tel-distance',
    telSpin: 'tel-spin',
    telIsco: 'tel-isco',
    telDilation: 'tel-dilation',
    telVelocity: 'tel-velocity',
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
    labelMap: PRESET_LABEL_MAP,
    onUpdateTelemetry(ctx, {
      fps,
      samples,
      rOverM,
      rOverRs,
      iscoR,
      horizonR,
      timeDilation,
      orbitalVelocityC,
      shadowAngularDeg,
      rendererName,
    } = {}) {
      if (Number.isFinite(rOverM)) {
        const rsText = Number.isFinite(rOverRs) ? ` (${rOverRs.toFixed(2)})` : '';
        ctx.setText(els.telDistance, 'distance', `${rOverM.toFixed(2)} M${rsText}`);
      }

      const spinBinding = ctx.controlBindings.get('spin');
      if (spinBinding?.input) {
        ctx.setText(els.telSpin, 'spin', Number(spinBinding.input.value).toFixed(3));
      }

      if (Number.isFinite(iscoR)) {
        ctx.setText(els.telIsco, 'isco', `${iscoR.toFixed(2)} M`);
      }

      if (Number.isFinite(timeDilation)) {
        ctx.setText(els.telDilation, 'dilation', `${timeDilation.toFixed(3)}×`);
      }

      if (Number.isFinite(orbitalVelocityC)) {
        ctx.setText(els.telVelocity, 'velocity', `${orbitalVelocityC.toFixed(3)} c`);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(horizonR) || Number.isFinite(shadowAngularDeg)) {
        const rp = Number.isFinite(horizonR) ? `${horizonR.toFixed(2)} M` : '--';
        const sh = Number.isFinite(shadowAngularDeg) ? `${shadowAngularDeg.toFixed(1)}°` : '--';
        ctx.setText(els.drawerMetricMeta, 'metricMeta', `r+ ${rp} · θsh ${sh}`);
      }

      ctx.setRendererText(rendererName);
    },
  });
}
