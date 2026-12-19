/**
 * ControlsHUD.js — Observatory HUD, lensing telemetry bar, preset/transport dock,
 * and collapsible Lens Potential & Deep-Field Controls drawer.
 */

import { createControlsHUD, queryElementsById } from '../../../../shared/ui/controlsHudBuilder.js';

const CONTROL_SECTIONS = [
  {
    id: 'lens',
    title: 'Gravitational Lens Potential',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'lensModel',
        label: 'Mass Model',
        options: [
          { value: 0, label: 'Point Mass' },
          { value: 1, label: 'SIE Ellip' },
          { value: 2, label: 'NFW Cluster' },
        ],
      },
      {
        type: 'range',
        key: 'einsteinRadius',
        label: 'Einstein Radius θ_E',
        min: 0.4,
        max: 5.0,
        step: 0.05,
        hints: ['0.4″ (Micro)', '5.0″ (Massive)'],
        format: (v) => `${v.toFixed(2)}″`,
      },
      {
        type: 'range',
        key: 'ellipticity',
        label: 'Halo Ellipticity (e)',
        min: 0.0,
        max: 0.68,
        step: 0.01,
        hints: ['0.00 (Circular)', '0.68 (Quad)'],
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'extShear',
        label: 'External Shear (γ_ext)',
        min: 0.0,
        max: 0.30,
        step: 0.01,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'lensAngleDeg',
        label: 'Lens Orientation',
        min: -90,
        max: 90,
        step: 1,
        format: (v) => `${Math.round(v)}°`,
      },
      {
        type: 'range',
        key: 'subhaloStrength',
        label: 'Cluster Subhalos',
        min: 0.0,
        max: 2.2,
        step: 0.05,
        format: (v) => `${v.toFixed(2)}×`,
      },
      {
        type: 'segmented',
        key: 'subhaloCount',
        label: 'Subhalo Catalog Size',
        options: [
          { value: 6, label: '6' },
          { value: 32, label: '32' },
          { value: 64, label: '64' },
          { value: 128, label: '128' },
          { value: 256, label: '256' },
        ],
      },
      {
        type: 'action',
        key: 'clearClumps',
        action: 'clearClumps',
        label: 'Interactive Mass Clumps (M)',
        buttonLabel: 'Clear Clumps',
      },
    ],
  },
  {
    id: 'source',
    title: 'Source Plane & Caustic Overlays',
    open: true,
    controls: [
      {
        type: 'segmented',
        key: 'dragMode',
        label: 'Pointer Mode (T / M)',
        options: [
          { value: 0, label: 'Orbit View' },
          { value: 1, label: 'Drag Source' },
          { value: 2, label: 'Place Mass' },
        ],
      },
      {
        type: 'range',
        key: 'sourceX',
        label: 'Source Offset X (β_x)',
        min: -3.2,
        max: 3.2,
        step: 0.01,
        format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}″`,
      },
      {
        type: 'range',
        key: 'sourceY',
        label: 'Source Offset Y (β_y)',
        min: -3.2,
        max: 3.2,
        step: 0.01,
        format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}″`,
      },
      {
        type: 'range',
        key: 'sourceScale',
        label: 'Source Galaxy Size',
        min: 0.15,
        max: 1.4,
        step: 0.02,
        format: (v) => `${v.toFixed(2)}″`,
      },
      {
        type: 'range',
        key: 'quasarCore',
        label: 'Quasar Core Luminosity',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'segmented',
        key: 'showCaustics',
        label: 'Critical Curves & Caustics',
        options: [
          { value: 0, label: 'Off' },
          { value: 1, label: 'Show Curves' },
        ],
      },
      {
        type: 'segmented',
        key: 'showFermat',
        label: 'Fermat Time Contours',
        options: [
          { value: 0, label: 'Off' },
          { value: 1, label: 'Show τ(θ)' },
        ],
      },
    ],
  },
  {
    id: 'optics',
    title: 'Cluster Light, Optics & Quality',
    open: true,
    controls: [
      {
        type: 'range',
        key: 'clusterLight',
        label: 'Cluster Galaxies Light',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
      {
        type: 'range',
        key: 'icmGlow',
        label: 'X-Ray ICM Gas Glow',
        min: 0.0,
        max: 2.5,
        step: 0.05,
        format: (v) => v.toFixed(2),
      },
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
        label: 'Deep Sky Brightness',
        min: 0.0,
        max: 2.5,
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
        label: 'ICM Volume Quality',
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

export function createHUD({
  state = {},
  presets = [],
  onParamChange = () => {},
  onPresetSelect = () => {},
  onAction = () => {},
} = {}) {
  const els = queryElementsById({
    modeBadge: 'hud-mode-badge',
    telMag: 'tel-mag',
    telImages: 'tel-images',
    telEinstein: 'tel-einstein',
    telMass: 'tel-mass',
    telDelay: 'tel-delay',
    telFrame: 'tel-frame',
    drawerPhysicsMeta: 'drawer-physics-meta',
    btnDragMode: 'btn-drag-mode',
    labelDragMode: 'label-drag-mode',
  });

  let skyStatusLabel = 'Procedural Sky';

  return createControlsHUD({
    sections: CONTROL_SECTIONS,
    state,
    presets,
    onParamChange,
    onPresetSelect,
    onAction,
    extraButtons: [{ el: els.btnDragMode, action: 'toggleDragMode' }],
    onSyncTransport(targetState, ctx) {
      if ('dragMode' in targetState && els.btnDragMode) {
        const dm = Number(targetState.dragMode) | 0;
        const isDragSource = dm === 1;
        const isPlaceMass = dm === 2;
        els.btnDragMode.setAttribute('aria-pressed', dm !== 0 ? 'true' : 'false');
        if (els.labelDragMode) {
          els.labelDragMode.textContent = isPlaceMass ? 'Place Mass' : isDragSource ? 'Dragging' : 'Drag Src';
        }
        ctx.setText(
          els.modeBadge,
          'modeBadge',
          isPlaceMass ? 'Place Mass (M)' : isDragSource ? 'Drag Source (β)' : skyStatusLabel
        );
      }
    },
    onSkyStatus(text, ctx) {
      skyStatusLabel = text;
      if (!state.dragMode) {
        ctx.setText(els.modeBadge, 'modeBadge', skyStatusLabel);
      }
    },
    onUpdateTelemetry(ctx, tel = {}, stateArg = null, diagArg = null) {
      const muTot = tel?.totalMagnification;
      const mult = tel?.multiplicityLabel;
      const einsteinR = tel?.einsteinRadiusArcsec ?? stateArg?.einsteinRadius;
      const mass1e12 = tel?.enclosedMass1e12Msun;
      const delayDays = tel?.timeDelayDays;
      const modelLabel = tel?.lensModelLabel || 'NFW Cluster';

      const fps = diagArg?.fps ?? tel?.fps;
      const samples = diagArg?.samples ?? tel?.samples;
      const rendererName = diagArg?.gpuRenderer ?? tel?.rendererName;

      if (Number.isFinite(muTot)) {
        const magStr = muTot >= 100 ? `${Math.round(muTot)}×` : `${muTot.toFixed(1)}×`;
        ctx.setText(els.telMag, 'mag', magStr);
      }

      if (typeof mult === 'string' && mult.length > 0) {
        ctx.setText(els.telImages, 'images', mult);
      }

      if (Number.isFinite(einsteinR)) {
        ctx.setText(els.telEinstein, 'einstein', `${einsteinR.toFixed(2)}″`);
      }

      if (Number.isFinite(mass1e12)) {
        const massStr = mass1e12 >= 10 ? `${mass1e12.toFixed(1)}` : `${mass1e12.toFixed(2)}`;
        ctx.setText(els.telMass, 'mass', massStr);
      }

      if (Number.isFinite(delayDays)) {
        ctx.setText(els.telDelay, 'delay', `${delayDays.toFixed(1)} d`);
      }

      ctx.setFrameText(els.telFrame, fps, samples);

      if (Number.isFinite(einsteinR)) {
        ctx.setText(
          els.drawerPhysicsMeta,
          'physicsMeta',
          `${modelLabel} · θE ${einsteinR.toFixed(2)}″ · z 0.39→1.45`
        );
      }

      ctx.setRendererText(rendererName);

      if (stateArg) {
        ctx.syncTransportState(stateArg);
      }
    },
  });
}
