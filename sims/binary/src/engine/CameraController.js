/**
 * CameraController.js — Critically-damped spherical orbit camera for Binary Black Hole,
 * multi-input controller (mouse/touch/wheel/keyboard), smooth cubic preset flights,
 * and bidirectional astronomical orbital inclination synchronization.
 */

import {
  DEG2RAD,
  RAD2DEG,
  clamp,
  SphericalOrbitCamera,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';

export class CameraController extends SphericalOrbitCamera {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} initialCamera
   * @param {{ onResetRequest?: () => void, onUserInteract?: () => void, onInclinationChange?: (inclDeg: number) => void }} [callbacks]
   */
  constructor(canvas, initialCamera = {}, callbacks = {}) {
    super(canvas, initialCamera, callbacks, {
      minRadius: 5.0,
      maxRadius: 95.0,
      defaults: {
        radius: 36.0,
        elevationDeg: 16.0,
        azimuthDeg: 0.0,
        rollDeg: -4.0,
        fovDeg: 46.0,
      },
      autoOrbitSpeed: 0.042,
      autoBreathAmp: 0.009,
      autoBreathFreq: 0.22,
      rectCache: createCanvasRectCache(() => this.canvas),
    });
    this.onInclinationChange = callbacks.onInclinationChange || null;
    this._lastReportedIncl = Math.round(this.getInclinationDeg() * 10) / 10;
  }

  getInclinationDeg() {
    return clamp(90.0 - Math.abs(this.elevation * RAD2DEG), 5.0, 90.0);
  }

  setInclinationDeg(inclDeg, immediate = false) {
    const safeIncl = clamp(Number(inclDeg) || 74.0, 5.0, 90.0);
    const sign = this.elevation < -1e-4 ? -1.0 : 1.0;
    const targetEl = clamp(
      sign * (90.0 - safeIncl) * DEG2RAD,
      this._cfg.minElevation,
      this._cfg.maxElevation
    );

    this._cancelFlight();
    this._autoBaseElevation = targetEl;
    this._lastReportedIncl = Math.round(safeIncl * 10) / 10;

    if (immediate) {
      this.elevation = this.targetElevation = targetEl;
      this.velElevation = 0;
      this._recomputeBasis();
      this._moved = true;
    } else {
      this.targetElevation = targetEl;
    }
  }

  getState() {
    return {
      ...super.getState(),
      inclinationDeg: this.getInclinationDeg(),
    };
  }

  setImmediate(camPatch = {}) {
    if (typeof camPatch.inclinationDeg === 'number' && camPatch.elevationDeg === undefined) {
      const sign = this.elevation < -1e-4 ? -1.0 : 1.0;
      camPatch = {
        ...camPatch,
        elevationDeg: sign * (90.0 - clamp(camPatch.inclinationDeg, 5.0, 90.0)),
      };
    }
    this.flyTo(camPatch, 0);
  }

  update(dt, opts = { paused: false, autoOrbit: true }) {
    const moved = super.update(dt, opts);
    const curIncl = Math.round(this.getInclinationDeg() * 10) / 10;
    if (
      this.onInclinationChange &&
      (this._pointers.size > 0 || this._keys.size > 0 || Math.abs(this.velElevation) > 1e-4) &&
      Math.abs(curIncl - this._lastReportedIncl) >= 0.2
    ) {
      this._lastReportedIncl = curIncl;
      this.onInclinationChange(curIncl);
    }
    return moved;
  }
}
