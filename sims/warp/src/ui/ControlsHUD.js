/**
 * ControlsHUD.js — Observatory HUD, compact warp spacetime telemetry bar,
 * preset/transport dock, and collapsible Warp Physics & Optics drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'metric',
    title: 'Warp Metric & Velocity',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'metricType',
        label: 'Spacetime Metric',
        options: [
          { value: 0, label: 'Alcubierre' },
          { value: 1, label: 'Natário' },
          { value: 2, label: 'Lentz' },
          { value: 3, label: 'Twin' },
        ],
      },
      {
        type: 'segmented',
        key: 'cameraMode',
        label: 'Observer Frame',
        options: [
          { value: 0, label: 'External Chase' },
          { value: 1, label: 'Inside Bridge' },
        ],
      },
      {
        type: 'range',
        key: 'warpVelocity',
        label: 'Warp Velocity (v_s/c)',
        min: 0.0,
        max: 5.0,
        step: 0.05,
        hints: ['Subluminal', '5.0c FTL'],
        format: (v) => `${v.toFixed(2)} c`,
      },
      {
        type: 'range',
        key: 'bubbleRadius',
        label: 'Bubble Radius (R)',
        min: 1.5,
        max: 6.0,
        step: 0.1,
        format: (v) => `${v.toFixed(1)} M`,
      },
      {
        type: 'range',
        key: 'wallThickness',
        label: 'Wall Sharpness (σ)',
        min: 0.8,
        max: 6.5,
        step: 0.1,
        format: (v) => v.toFixed(1),
      },
      {
        type: 'range',
        key: 'dopplerStrength',
        label: 'Relativistic Doppler',
        min: 0.0,
        max: 1.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
    ],
  },
  {
    id: 'exotic',
    title: 'Exotic Wall & Starfield',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'wallShimmer',
        label: 'Exotic Wall Shimmer',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'causticGlow',
        label: 'Bow Caustic Glow',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'starStreaks',
        label: 'Interstellar Dust Streaks',
        min: 0.0,
        max: 2.0,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'flowSpeed',
        label: 'Plasma Flow Speed',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'segmented',
        key: 'energySliceOverlay',
        label: '3D T₀₀ Slice',
        options: [
          { value: 0, label: 'Off' },
          { value: 1, label: 'Equatorial T₀₀' },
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

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    telWarpSpeed: 'tel-warp-speed',
    telYork: 'tel-york',
    telDoppler: 'tel-doppler',
    telHorizon: 'tel-horizon',
    telCamMode: 'tel-cam-mode',
    telFrame: 'tel-frame',
    drawerMetricMeta: 'drawer-metric-meta',
    btnToggleView: 'btn-toggle-view',
  });

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    extraButtons: [{ el: els.btnToggleView, action: 'toggleCameraMode' }],
    onSyncTransport(targetState) {
      if ('cameraMode' in targetState && els.btnToggleView) {
        const isBridge = Number(targetState.cameraMode) === 1;
        els.btnToggleView.setAttribute('aria-pressed', isBridge ? 'true' : 'false');
      }
    },
    onUpdateTelemetry(ctx, {
      fps,
      samples,
      warpVelocity,
      peakYork,
      gForward,
      gAft,
      hasHorizon,
      horizonAngleDeg,
      peakEnergyDensity,
      energyIntegral,
      metricLabel,
      cameraMode,
      rendererName,
    } = {}) {
      if (Number.isFinite(warpVelocity)) {
        ctx.setText(els.telWarpSpeed, 'warpSpeed', `${warpVelocity.toFixed(2)} c`);
      }

      if (Number.isFinite(peakYork)) {
        const yorkStr = Math.abs(peakYork) < 1e-4 ? '0.00' : `±${Math.abs(peakYork).toFixed(2)}`;
        ctx.setText(els.telYork, 'york', yorkStr);
      }

      if (Number.isFinite(gForward) && Number.isFinite(gAft)) {
        const aftClamped = Math.max(0, gAft);
        ctx.setText(els.telDoppler, 'doppler', `${gForward.toFixed(2)} / ${aftClamped.toFixed(2)}`);
      }

      if (typeof hasHorizon === 'boolean') {
        const horizonStr =
          hasHorizon && Number.isFinite(horizonAngleDeg) ? `${horizonAngleDeg.toFixed(1)}°` : 'None';
        ctx.setText(els.telHorizon, 'horizon', horizonStr);
      }

      if (cameraMode !== undefined && cameraMode !== null) {
        const modeStr = Number(cameraMode) === 1 ? 'Inside Bridge' : 'External Chase';
        ctx.setText(els.telCamMode, 'camMode', modeStr);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (metricLabel || Number.isFinite(peakEnergyDensity)) {
        const label = metricLabel || 'Alcubierre';
        const t00Str = Number.isFinite(peakEnergyDensity)
          ? Math.abs(peakEnergyDensity) < 1e-12
            ? '0.00e+0'
            : peakEnergyDensity.toExponential(2)
          : '--';
        const intStr =
          Number.isFinite(energyIntegral?.negEnergy) && Math.abs(energyIntegral.negEnergy) > 1e-4
            ? ` · ∫T₀₀⁻ ${energyIntegral.negEnergy.toFixed(1)}`
            : '';
        const hazStr =
          Number.isFinite(energyIntegral?.peakHazard) && energyIntegral.peakHazard > 1e-3
            ? ` · Blueshift ${energyIntegral.peakHazard.toFixed(2)}`
            : '';
        ctx.setText(els.drawerMetricMeta, 'metricMeta', `${label} · T00 ${t00Str}${intStr}${hazStr}`);
      }

      ctx.setRendererText(rendererName);
    },
  });
}
