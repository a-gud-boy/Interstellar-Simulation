/**
 * ControlsHUD.js — Observatory HUD, compact wormhole telemetry bar, preset/transport dock,
 * and collapsible Physics & Optics drawer for the Morris–Thorne Wormhole Simulator.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'spacetime',
    title: 'Wormhole Metric & Throat',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'metricType',
        label: 'Spacetime Metric',
        options: [
          { value: 0, label: 'Interstellar' },
          { value: 1, label: 'Ellis' },
        ],
      },
      {
        type: 'range',
        key: 'throatRadius',
        label: 'Throat Radius (ρ)',
        min: 0.8,
        max: 4.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)} M`,
      },
      {
        type: 'range',
        key: 'throatLength',
        label: 'Throat Length (a)',
        min: 0.0,
        max: 6.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)} M`,
      },
      {
        type: 'range',
        key: 'lensingWidth',
        label: 'Lensing Width (M)',
        min: 0.05,
        max: 3.0,
        step: 0.05,
        format: (v) => `${v.toFixed(2)} M`,
      },
    ],
  },
  {
    id: 'matter',
    title: 'Throat Matter & Dual Universes',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'throatGlow',
        label: 'Refractive Throat Glow',
        min: 0.0,
        max: 1.5,
        step: 0.02,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'dustDensity',
        label: 'Portal Dust Density',
        min: 0.0,
        max: 1.8,
        step: 0.02,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'swirlSpeed',
        label: 'Vortex Swirl Speed',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'range',
        key: 'skyIntensityA',
        label: 'Universe A Brightness',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'skyIntensityB',
        label: 'Universe B Brightness',
        min: 0.0,
        max: 3.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'segmented',
        key: 'planetVisible',
        label: 'Cosmic Landmarks',
        options: [
          { value: 1, label: 'Visible' },
          { value: 0, label: 'Hidden' },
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

function shortRegionLabel(region) {
  if (region === 'Universe A') return 'Univ A';
  if (region === 'Universe B') return 'Univ B';
  if (region === 'Throat') return 'Throat';
  return region || 'Univ A';
}

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    regionBadge: 'hud-region-badge',
    telDistance: 'tel-distance',
    telThroat: 'tel-throat',
    telCircumference: 'tel-circumference',
    telSlope: 'tel-slope',
    telAngle: 'tel-angle',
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
    extraButtons: [{ el: 'btn-traverse', action: 'traverse' }],
    onUpdateTelemetry(ctx, {
      fps,
      samples,
      l,
      rOfL,
      drdl,
      region,
      throatRadius,
      apparentThroatDeg,
      rendererName,
    } = {}) {
      if (Number.isFinite(l)) {
        const sign = l > 0.004 ? '+' : '';
        ctx.setText(els.telDistance, 'distance', `${sign}${l.toFixed(2)} M (${shortRegionLabel(region)})`);
      }

      if (region) {
        ctx.setText(els.regionBadge, 'regionBadge', String(region));
      }

      if (Number.isFinite(throatRadius)) {
        ctx.setText(els.telThroat, 'throat', `${throatRadius.toFixed(2)} M`);
      }

      if (Number.isFinite(rOfL)) {
        ctx.setText(els.telCircumference, 'circumference', `${rOfL.toFixed(2)} M`);
      }

      if (Number.isFinite(drdl)) {
        const sign = drdl > 0.0004 ? '+' : '';
        ctx.setText(els.telSlope, 'slope', `${sign}${drdl.toFixed(3)}`);
      }

      if (Number.isFinite(apparentThroatDeg)) {
        ctx.setText(els.telAngle, 'angle', `${apparentThroatDeg.toFixed(1)}°`);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(throatRadius) || Number.isFinite(apparentThroatDeg)) {
        const rho = Number.isFinite(throatRadius) ? `${throatRadius.toFixed(2)} M` : '--';
        const ang = Number.isFinite(apparentThroatDeg) ? `${apparentThroatDeg.toFixed(1)}°` : '--';
        ctx.setText(els.drawerMetricMeta, 'metricMeta', `ρ ${rho} · θportal ${ang}`);
      }

      ctx.setRendererText(rendererName);
    },
  });
}
