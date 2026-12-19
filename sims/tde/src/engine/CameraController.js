/**
 * CameraController.js — Critically-damped spherical orbit camera for Tidal Disruption Event (sims/tde/).
 */

import {
  SphericalOrbitCamera,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';

export class CameraController extends SphericalOrbitCamera {
  constructor(canvas, initialCamera = {}, callbacks = {}) {
    super(canvas, initialCamera, callbacks, {
      minRadius: 3.2,
      maxRadius: 68.0,
      defaults: {
        radius: 26.5,
        elevationDeg: 28.0,
        azimuthDeg: 24.0,
        rollDeg: -4.0,
        fovDeg: 46.0,
      },
      autoOrbitSpeed: 0.042,
      autoBreathAmp: 0.010,
      autoBreathFreq: 0.22,
      rectCache: createCanvasRectCache(() => this.canvas),
    });
  }
}
