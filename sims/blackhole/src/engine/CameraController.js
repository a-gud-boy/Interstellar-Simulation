/**
 * CameraController.js — Critically-damped spherical orbit camera,
 * multi-input controller (mouse/touch/wheel/keyboard), smooth cubic preset flights,
 * and exact Kerr spacetime relativistic telemetry.
 */

import { computeKerrTelemetry } from './Physics.js';
import {
  SphericalOrbitCamera,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';
export { computeKerrTelemetry };

export class CameraController extends SphericalOrbitCamera {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} initialCamera
   * @param {{ onResetRequest?: () => void, onUserInteract?: () => void }} [callbacks]
   */
  constructor(canvas, initialCamera = {}, callbacks = {}) {
    super(canvas, initialCamera, callbacks, {
      minRadius: 2.8,
      maxRadius: 70.0,
      defaults: {
        radius: 25.0,
        elevationDeg: 7.5,
        azimuthDeg: 0.0,
        rollDeg: -6.0,
        fovDeg: 46.0,
      },
      autoOrbitSpeed: 0.045,
      autoBreathAmp: 0.010,
      autoBreathFreq: 0.22,
      rectCache: createCanvasRectCache(() => this.canvas),
    });
  }

  getRelativisticTelemetry(spin) {
    return computeKerrTelemetry(spin, this.radius, this.elevation);
  }
}
