/**
 * ControlsHUD.js — Observatory HUD, compact relativistic pulsar telemetry bar,
 * preset/transport dock, and collapsible Magnetosphere & GR Optics drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'spacetime',
    title: 'Spacetime & Spin',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'lensingMode',
        label: 'Spacetime Curvature',
        options: [
          { value: 1, label: 'GR Curved' },
          { value: 0, label: 'Flat Space' },
        ],
      },
      {
        type: 'range',
        key: 'compactness',
        label: 'Compactness (M/R)',
        min: 0.12,
        max: 0.30,
        step: 0.005,
        hints: ['0.12 (17.2 km)', '0.30 (6.9 km)'],
        format: (v) => v.toFixed(3),
      },
      {
        type: 'range',
        key: 'spinPeriodMs',
        label: 'Spin Period (P)',
        min: 1.4,
        max: 500.0,
        step: 0.1,
        hints: ['1.4 ms (MSP)', '500 ms (Magnetar)'],
        format: (v) => (v < 10 ? `${v.toFixed(2)} ms` : `${v.toFixed(1)} ms`),
      },
      {
        type: 'range',
        key: 'spinVisualSpeed',
        label: 'Spin Visual Speed',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
    ],
  },
  {
    id: 'magnetosphere',
    title: 'Magnetosphere & PWN',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'obliquityDeg',
        label: 'Magnetic Obliquity (α)',
        min: 0,
        max: 90,
        step: 1,
        hints: ['0° Aligned', '90° Orthogonal'],
        format: (v) => `${Math.round(v)}°`,
      },
      {
        type: 'range',
        key: 'twistShear',
        label: 'Magnetospheric Twist',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'beamIntensity',
        label: 'Lighthouse Beam Gain',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'plasmaDensity',
        label: 'Pair-Plasma Density',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'pwnVisibility',
        label: 'PWN Torus & Jets',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'magnetarCrackGlow',
        label: 'Magnetar Shear Arcs',
        min: 0.0,
        max: 2.5,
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

function formatLightCylinder(rLightCylKm, rLightCylNorm) {
  if (!Number.isFinite(rLightCylKm)) return '--';
  const kmStr = rLightCylKm >= 10000
    ? `${(rLightCylKm / 1000).toFixed(1)}k km`
    : `${Math.round(rLightCylKm)} km`;
  if (!Number.isFinite(rLightCylNorm)) return kmStr;
  const normStr = rLightCylNorm >= 100
    ? `${Math.round(rLightCylNorm)} R*`
    : `${rLightCylNorm.toFixed(1)} R*`;
  return `${kmStr} / ${normStr}`;
}

function formatSpinFreq(freqHz) {
  if (!Number.isFinite(freqHz)) return '--';
  return freqHz >= 10 ? `${freqHz.toFixed(1)} Hz` : `${freqHz.toFixed(2)} Hz`;
}

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telRedshift: 'tel-redshift',
    telVisibleFrac: 'tel-visible-frac',
    telLightCyl: 'tel-light-cyl',
    telSpinFreq: 'tel-spin-freq',
    telCompactness: 'tel-compactness',
    telFrame: 'tel-frame',
    drawerPhysicsMeta: 'drawer-physics-meta',
  });

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    onUpdateTelemetry(ctx, tel = {}, stateArg = null, diagArg = null) {
      const surfaceRedshiftZ = tel?.surfaceRedshiftZ;
      const visibleSurfaceFraction = tel?.visibleSurfaceFraction;
      const rLightCylKm = tel?.rLightCylKm;
      const rLightCylNorm = tel?.rLightCylNorm;
      const spinFreqHz = tel?.spinFreqHz;
      const compactness = tel?.compactness;
      const stellarRadiusKm = tel?.stellarRadiusKm;
      const lensingStrength = tel?.lensingStrength;

      const fps = diagArg?.fps ?? tel?.fps;
      const samples = diagArg?.samples ?? tel?.samples;
      const rendererName = diagArg?.gpuRenderer ?? tel?.rendererName;
      const lensingMode =
        stateArg?.lensingMode ?? (Number.isFinite(lensingStrength) ? (lensingStrength > 0.5 ? 1 : 0) : 1);

      if (Number.isFinite(surfaceRedshiftZ)) {
        ctx.setText(els.telRedshift, 'redshift', surfaceRedshiftZ.toFixed(3));
      }

      if (Number.isFinite(visibleSurfaceFraction)) {
        ctx.setText(els.telVisibleFrac, 'visibleFrac', `${(visibleSurfaceFraction * 100).toFixed(1)}%`);
      }

      if (Number.isFinite(rLightCylKm)) {
        ctx.setText(els.telLightCyl, 'lightCyl', formatLightCylinder(rLightCylKm, rLightCylNorm));
      }

      if (Number.isFinite(spinFreqHz)) {
        ctx.setText(els.telSpinFreq, 'spinFreq', formatSpinFreq(spinFreqHz));
      }

      if (Number.isFinite(compactness)) {
        const radStr = Number.isFinite(stellarRadiusKm) ? ` · ${stellarRadiusKm.toFixed(1)} km` : '';
        ctx.setText(els.telCompactness, 'compactness', `${compactness.toFixed(3)}${radStr}`);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(compactness) || Number.isFinite(surfaceRedshiftZ)) {
        const curvLabel = lensingMode === 0 ? 'Flat Space' : 'GR Curved';
        const mrStr = Number.isFinite(compactness) ? compactness.toFixed(3) : '--';
        const zStr = Number.isFinite(surfaceRedshiftZ) ? surfaceRedshiftZ.toFixed(3) : '--';
        ctx.setText(els.drawerPhysicsMeta, 'physicsMeta', `${curvLabel} · M/R ${mrStr} · z ${zStr}`);
      }

      ctx.setRendererText(rendererName);
    },
  });
}
