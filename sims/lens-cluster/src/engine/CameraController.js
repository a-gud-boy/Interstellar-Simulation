/**
 * CameraController.js — Critically-damped spherical orbit camera + interactive
 * source-plane dragging hook for Gravitational Lensing Observatory (sims/lens-cluster/).
 */

import {
  SphericalOrbitCamera,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';

export class LensClusterCamera extends SphericalOrbitCamera {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} initialCamera
   * @param {{
   *   onResetRequest?: () => void,
   *   onUserInteract?: () => void,
   *   getDragMode?: () => number,
   *   onSourceDrag?: (dsx: number, dsy: number) => void,
   *   onMassPlace?: (x: number, y: number, z: number) => void,
   * }} [callbacks]
   */
  constructor(canvas, initialCamera = {}, callbacks = {}) {
    super(canvas, initialCamera, callbacks, {
      minRadius: 5.0,
      maxRadius: 36.0,
      minElevationDeg: -82.0,
      maxElevationDeg: 82.0,
      minFovDeg: 20.0,
      maxFovDeg: 75.0,
      defaults: {
        radius: 16.5,
        elevationDeg: 8.5,
        azimuthDeg: -10.0,
        rollDeg: -3.0,
        fovDeg: 42.0,
      },
      autoOrbitSpeed: 0.04,
      autoBreathAmp: 0.012,
      autoBreathFreq: 0.25,
      dragAzScale: 2.8,
      dragElScale: 2.2,
      wheelScale: 0.0011,
      keyOrbitRate: 0.95,
      keyElevRate: 0.95 * 0.75,
      keyZoomRate: 0.85,
      keyRollRate: 1.05,
      maxDt: 0.1,
      defaultAutoOrbit: false,
      rectCache: createCanvasRectCache(() => this.canvas),
    });
    this.getDragMode = callbacks.getDragMode || null;
    this.onSourceDrag = callbacks.onSourceDrag || null;
    this.onMassPlace = callbacks.onMassPlace || null;
    this._initialCam = { ...initialCamera };
  }

  _onPointerDownSingle(e, rect) {
    if (e.button === 2) return 'roll';
    const dm = Number(this.getDragMode?.()) | 0;
    if (!e.shiftKey && dm === 2 && this.onMassPlace) {
      const w = Math.max(rect.width || 1280, 1);
      const h = Math.max(rect.height || 720, 1);
      const px = Number.isFinite(e.offsetX) ? e.offsetX : w * 0.5;
      const py = Number.isFinite(e.offsetY) ? e.offsetY : h * 0.5;
      const ndcX = (px / w) * 2.0 - 1.0;
      const ndcY = 1.0 - (py / h) * 2.0;
      const aspect = w / h;
      const tanHalfFov = Math.tan(0.5 * this.fov);
      const b = this._basis;
      const rdx = b[6] + b[0] * ndcX * aspect * tanHalfFov + b[3] * ndcY * tanHalfFov;
      const rdy = b[7] + b[1] * ndcX * aspect * tanHalfFov + b[4] * ndcY * tanHalfFov;
      const rdz = b[8] + b[2] * ndcX * aspect * tanHalfFov + b[5] * ndcY * tanHalfFov;
      const rdLen = Math.max(Math.hypot(rdx, rdy, rdz), 1e-6);
      const rd0 = rdx / rdLen;
      const rd1 = rdy / rdLen;
      const rd2 = rdz / rdLen;
      const ro = this._pos;
      const tImpact = -(ro[0] * rd0 + ro[1] * rd1 + ro[2] * rd2);
      this.onMassPlace(
        ro[0] + rd0 * tImpact,
        ro[1] + rd1 * tImpact,
        ro[2] + rd2 * tImpact
      );
      return 'place';
    }
    return dm === 1 || e.shiftKey ? 'source' : 'orbit';
  }

  _onPointerMoveCustom(dx, dy, dragMode, _e, rect) {
    if (dragMode === 'source' && this.onSourceDrag) {
      const h = Math.max(rect.height || 720, 320);
      const arcsecPerPixel = (2.0 * this.radius * Math.tan(0.5 * this.fov)) / h;
      const cosR = Math.cos(this.roll);
      const sinR = Math.sin(this.roll);
      const vx = dx * arcsecPerPixel;
      const vy = -dy * arcsecPerPixel;
      this.onSourceDrag(vx * cosR - vy * sinR, vx * sinR + vy * cosR);
      return true;
    }
    if (dragMode === 'place') {
      return true;
    }
    return false;
  }
}

export { LensClusterCamera as CameraController };
