/**
 * WormholeCamera.js — Critically-damped Morris-Thorne wormhole camera controller,
 * multi-input navigation (left-drag orbit, right-drag/Q/E roll, shift/middle-drag
 * look yaw/pitch, wheel/pinch/W/S smooth through-throat proper-distance l motion),
 * smooth cubic flights & zero-flip l=0 traversal, and exact wormhole telemetry.
 */

import { computeWormholeTelemetry } from './Physics.js';
import {
  DEG2RAD,
  RAD2DEG,
  clamp,
  wrapAngleDelta,
  easeOutCubic,
  easeInOutCubic,
  stepCriticallyDamped,
  applyLocalLookTriadInto,
  bindCameraInput,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';
export { computeWormholeTelemetry };

const MIN_L = -35.0;
const MAX_L = 35.0;
const MIN_ELEVATION = -85.0 * DEG2RAD;
const MAX_ELEVATION = 85.0 * DEG2RAD;
const MIN_LOOK_PITCH = -85.0 * DEG2RAD;
const MAX_LOOK_PITCH = 85.0 * DEG2RAD;
const MIN_ROLL = -90.0 * DEG2RAD;
const MAX_ROLL = 90.0 * DEG2RAD;
const MIN_FOV = 22.0 * DEG2RAD;
const MAX_FOV = 85.0 * DEG2RAD;

const SPRING_OMEGA = 13.5;
const AUTO_ORBIT_SPEED = 0.045;
const AUTO_BREATH_AMP = 0.010;
const AUTO_BREATH_FREQ = 0.22;
const INTERACTION_COOLDOWN = 2.4;

export class WormholeCamera {
  /**
   * @param {HTMLCanvasElement | null} canvas
   * @param {object} initialCam
   * @param {{ onResetRequest?: () => void, onUserInteract?: () => void }} [callbacks]
   */
  constructor(canvas, initialCam = {}, callbacks = {}) {
    this.canvas = canvas || null;
    this.onResetRequest = callbacks.onResetRequest || null;
    this.onUserInteract = callbacks.onUserInteract || null;

    const l0 = clamp(initialCam.l ?? 10.5, MIN_L, MAX_L);
    const el0 = clamp((initialCam.elevationDeg ?? 6.0) * DEG2RAD, MIN_ELEVATION, MAX_ELEVATION);
    const az0 = (initialCam.azimuthDeg ?? 0.0) * DEG2RAD;
    const yaw0 = (initialCam.lookYawDeg ?? 0.0) * DEG2RAD;
    const pitch0 = clamp((initialCam.lookPitchDeg ?? 0.0) * DEG2RAD, MIN_LOOK_PITCH, MAX_LOOK_PITCH);
    const roll0 = clamp((initialCam.rollDeg ?? -4.0) * DEG2RAD, MIN_ROLL, MAX_ROLL);
    const fov0 = clamp((initialCam.fovDeg ?? 48.0) * DEG2RAD, MIN_FOV, MAX_FOV);

    this.l = l0;
    this.elevation = el0;
    this.azimuth = az0;
    this.lookYaw = yaw0;
    this.lookPitch = pitch0;
    this.roll = roll0;
    this.fov = fov0;

    this.targetL = l0;
    this.targetElevation = el0;
    this.targetAzimuth = az0;
    this.targetLookYaw = yaw0;
    this.targetLookPitch = pitch0;
    this.targetRoll = roll0;
    this.targetFov = fov0;

    this.velL = 0;
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velLookYaw = 0;
    this.velLookPitch = 0;
    this.velRoll = 0;
    this.velFov = 0;

    this._flight = null;
    this._autoOrbitTime = 0;
    this._autoBaseElevation = el0;
    this._interactionCooldown = 0;

    this._n0 = [0, 0, 1];
    this._r0 = [1, 0, 0];
    this._u0 = [0, 1, 0];
    this._f0 = [0, 0, -1];
    this._basis = new Float32Array(9);
    this._moved = true;
    this._hasPrevSignature = false;
    this._prevSignature = new Float64Array(14);
    this._rectCache = createCanvasRectCache(() => this.canvas);

    this._input = bindCameraInput(this, {
      allowMiddleButton: true,
      preventMiddleClick: true,
      getDragMode: (e) => (e.button === 2 ? 'roll' : e.button === 1 || e.shiftKey ? 'look' : 'orbit'),
      onPinch: (ratio) => {
        const stepMag = 2.5 + Math.abs(this.targetL);
        const sign = this._forwardMoveSign();
        this.targetL = clamp(this.targetL + (-sign) * Math.log(ratio) * stepMag, MIN_L, MAX_L);
      },
      onPointerMove: (dx, dy, dragMode, e, rect) => {
        const scale = 1.0 / Math.max(Math.min(rect.width, rect.height), 320);
        if (dragMode === 'roll') {
          this.targetRoll = clamp(this.targetRoll + dx * scale * 2.2, MIN_ROLL, MAX_ROLL);
        } else if (dragMode === 'look' || (dragMode === 'orbit' && e.shiftKey)) {
          this.targetLookYaw += dx * scale * 2.6;
          this.targetLookPitch = clamp(
            this.targetLookPitch - dy * scale * 2.2,
            MIN_LOOK_PITCH,
            MAX_LOOK_PITCH
          );
        } else {
          this.targetAzimuth -= dx * scale * 3.1;
          this.targetElevation = clamp(
            this.targetElevation + dy * scale * 2.4,
            MIN_ELEVATION,
            MAX_ELEVATION
          );
        }
      },
      onWheel: (delta) => {
        const speed = 0.0022 * (2.5 + Math.abs(this.targetL));
        const sign = this._forwardMoveSign();
        this.targetL = clamp(this.targetL + (-sign) * delta * speed, MIN_L, MAX_L);
      },
    });

    this._recomputeBasis();
    this._input.attach(this.canvas);
  }

  getState() {
    return {
      l: this.l,
      elevationDeg: this.elevation * RAD2DEG,
      azimuthDeg: this.azimuth * RAD2DEG,
      lookYawDeg: this.lookYaw * RAD2DEG,
      lookPitchDeg: this.lookPitch * RAD2DEG,
      rollDeg: this.roll * RAD2DEG,
      fovDeg: this.fov * RAD2DEG,
    };
  }

  flyTo(camPreset = {}, duration = 1.2, easeMode = 'outCubic') {
    const destL = clamp(camPreset.l ?? this.l, MIN_L, MAX_L);
    const destEl = clamp(
      (camPreset.elevationDeg ?? this.elevation * RAD2DEG) * DEG2RAD,
      MIN_ELEVATION,
      MAX_ELEVATION
    );
    const destAzRaw = (camPreset.azimuthDeg ?? this.azimuth * RAD2DEG) * DEG2RAD;
    const destAz = this.azimuth + wrapAngleDelta(destAzRaw - this.azimuth);
    const destYawRaw = (camPreset.lookYawDeg ?? this.lookYaw * RAD2DEG) * DEG2RAD;
    const destYaw = this.lookYaw + wrapAngleDelta(destYawRaw - this.lookYaw);
    const destPitch = clamp(
      (camPreset.lookPitchDeg ?? this.lookPitch * RAD2DEG) * DEG2RAD,
      MIN_LOOK_PITCH,
      MAX_LOOK_PITCH
    );
    const destRoll = clamp(
      (camPreset.rollDeg ?? this.roll * RAD2DEG) * DEG2RAD,
      MIN_ROLL,
      MAX_ROLL
    );
    const destFov = clamp(
      (camPreset.fovDeg ?? this.fov * RAD2DEG) * DEG2RAD,
      MIN_FOV,
      MAX_FOV
    );

    this.velL = 0;
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velLookYaw = 0;
    this.velLookPitch = 0;
    this.velRoll = 0;
    this.velFov = 0;
    this._interactionCooldown = 0;

    if (!duration || duration <= 0) {
      this._flight = null;
      this.l = this.targetL = destL;
      this.elevation = this.targetElevation = destEl;
      this.azimuth = this.targetAzimuth = destAzRaw;
      this.lookYaw = this.targetLookYaw = destYawRaw;
      this.lookPitch = this.targetLookPitch = destPitch;
      this.roll = this.targetRoll = destRoll;
      this.fov = this.targetFov = destFov;
      this._autoBaseElevation = destEl;
      this._autoOrbitTime = 0;
      this._recomputeBasis();
      this._moved = true;
      return;
    }

    this._flight = {
      elapsed: 0,
      duration,
      easeMode,
      startL: this.l,
      startElevation: this.elevation,
      startAzimuth: this.azimuth,
      startLookYaw: this.lookYaw,
      startLookPitch: this.lookPitch,
      startRoll: this.roll,
      startFov: this.fov,
      endL: destL,
      endElevation: destEl,
      endAzimuth: destAz,
      endLookYaw: destYaw,
      endLookPitch: destPitch,
      endRoll: destRoll,
      endFov: destFov,
    };
  }

  traverse(duration = 3.2) {
    const startL = this.l;
    let targetL;
    if (Math.abs(startL) < 0.5) {
      targetL = Math.cos(this.lookYaw) >= 0 ? -10.5 : 10.5;
    } else {
      const mag = Math.max(Math.abs(startL), 2.0);
      targetL = startL > 0 ? -mag : mag;
    }
    this.flyTo({ l: clamp(targetL, MIN_L, MAX_L) }, duration, 'inOutCubic');
    return targetL;
  }

  setImmediate(camPatch = {}) {
    this.flyTo(camPatch, 0);
  }

  _cancelFlight() {
    if (this._flight) {
      this._flight = null;
      this.targetL = this.l;
      this.targetElevation = this.elevation;
      this.targetAzimuth = this.azimuth;
      this.targetLookYaw = this.lookYaw;
      this.targetLookPitch = this.lookPitch;
      this.targetRoll = this.roll;
      this.targetFov = this.fov;
    }
  }

  _markUserInteraction() {
    this._cancelFlight();
    this._interactionCooldown = INTERACTION_COOLDOWN;
    this._autoBaseElevation = this.targetElevation;
    this._autoOrbitTime = 0;
    if (this.onUserInteract) this.onUserInteract();
  }

  _forwardMoveSign() {
    return Math.cos(this.targetLookYaw) >= 0 ? -1.0 : 1.0;
  }

  setCanvas(newCanvas) {
    this._input.setCanvas(newCanvas);
  }

  update(dt, { paused = false, autoOrbit = true } = {}) {
    const clampedDt = clamp(dt, 0, 0.05);

    if (this._keys.size > 0) {
      const orbitRate = 0.85 * clampedDt;
      const elevRate = 0.65 * clampedDt;
      const moveRate = (3.4 + 0.55 * Math.abs(this.targetL)) * clampedDt;
      const rollRate = 0.75 * clampedDt;
      const sign = this._forwardMoveSign();

      if (this._keys.has('KeyA') || this._keys.has('ArrowLeft')) this.targetAzimuth -= orbitRate;
      if (this._keys.has('KeyD') || this._keys.has('ArrowRight')) this.targetAzimuth += orbitRate;
      if (this._keys.has('ArrowUp')) {
        this.targetElevation = clamp(this.targetElevation + elevRate, MIN_ELEVATION, MAX_ELEVATION);
      }
      if (this._keys.has('ArrowDown')) {
        this.targetElevation = clamp(this.targetElevation - elevRate, MIN_ELEVATION, MAX_ELEVATION);
      }
      if (this._keys.has('KeyW')) this.targetL = clamp(this.targetL + sign * moveRate, MIN_L, MAX_L);
      if (this._keys.has('KeyS')) this.targetL = clamp(this.targetL - sign * moveRate, MIN_L, MAX_L);
      if (this._keys.has('KeyQ')) this.targetRoll = clamp(this.targetRoll - rollRate, MIN_ROLL, MAX_ROLL);
      if (this._keys.has('KeyE')) this.targetRoll = clamp(this.targetRoll + rollRate, MIN_ROLL, MAX_ROLL);
      this._interactionCooldown = INTERACTION_COOLDOWN;
      this._autoBaseElevation = this.targetElevation;
    }

    if (this._flight) {
      const f = this._flight;
      f.elapsed += clampedDt;
      const t = clamp(f.elapsed / f.duration, 0, 1);
      const e = f.easeMode === 'inOutCubic' ? easeInOutCubic(t) : easeOutCubic(t);

      this.l = this.targetL = f.startL + (f.endL - f.startL) * e;
      this.elevation = this.targetElevation = f.startElevation + (f.endElevation - f.startElevation) * e;
      this.azimuth = this.targetAzimuth = f.startAzimuth + (f.endAzimuth - f.startAzimuth) * e;
      this.lookYaw = this.targetLookYaw = f.startLookYaw + (f.endLookYaw - f.startLookYaw) * e;
      this.lookPitch = this.targetLookPitch = f.startLookPitch + (f.endLookPitch - f.startLookPitch) * e;
      this.roll = this.targetRoll = f.startRoll + (f.endRoll - f.startRoll) * e;
      this.fov = this.targetFov = f.startFov + (f.endFov - f.startFov) * e;

      if (t >= 1) {
        this._autoBaseElevation = this.elevation;
        this._autoOrbitTime = 0;
        this._flight = null;
      }
    } else {
      const interacting = this._pointers.size > 0 || this._keys.size > 0;
      if (this._interactionCooldown > 0 && !interacting) {
        this._interactionCooldown = Math.max(0, this._interactionCooldown - clampedDt);
      }

      if (autoOrbit && !paused && !interacting && this._interactionCooldown <= 0) {
        this._autoOrbitTime += clampedDt;
        const ramp = clamp(this._autoOrbitTime / 1.5, 0, 1);
        this.targetAzimuth += AUTO_ORBIT_SPEED * ramp * clampedDt;
        this.targetElevation = clamp(
          this._autoBaseElevation + Math.sin(this._autoOrbitTime * AUTO_BREATH_FREQ) * AUTO_BREATH_AMP * ramp,
          MIN_ELEVATION,
          MAX_ELEVATION
        );
      }

      if (clampedDt > 0) {
        [this.l, this.velL] = stepCriticallyDamped(this.l, this.velL, this.targetL, SPRING_OMEGA, clampedDt);
        [this.elevation, this.velElevation] = stepCriticallyDamped(this.elevation, this.velElevation, this.targetElevation, SPRING_OMEGA, clampedDt);
        [this.azimuth, this.velAzimuth] = stepCriticallyDamped(this.azimuth, this.velAzimuth, this.targetAzimuth, SPRING_OMEGA, clampedDt);
        [this.lookYaw, this.velLookYaw] = stepCriticallyDamped(this.lookYaw, this.velLookYaw, this.targetLookYaw, SPRING_OMEGA, clampedDt);
        [this.lookPitch, this.velLookPitch] = stepCriticallyDamped(this.lookPitch, this.velLookPitch, this.targetLookPitch, SPRING_OMEGA, clampedDt);
        [this.roll, this.velRoll] = stepCriticallyDamped(this.roll, this.velRoll, this.targetRoll, SPRING_OMEGA, clampedDt);
        [this.fov, this.velFov] = stepCriticallyDamped(this.fov, this.velFov, this.targetFov, SPRING_OMEGA, clampedDt);
      }
    }

    this._recomputeBasis();
  }

  _recomputeBasis() {
    const cosEl = Math.cos(this.elevation);
    const sinEl = Math.sin(this.elevation);
    const cosAz = Math.cos(this.azimuth);
    const sinAz = Math.sin(this.azimuth);

    const nx = cosEl * sinAz;
    const ny = sinEl;
    const nz = cosEl * cosAz;
    this._n0[0] = nx; this._n0[1] = ny; this._n0[2] = nz;
    this._f0[0] = -nx; this._f0[1] = -ny; this._f0[2] = -nz;

    let r0x = nz;
    let r0z = -nx;
    const r0Len = Math.hypot(r0x, r0z);
    if (r0Len < 1e-6) {
      r0x = cosAz;
      r0z = -sinAz;
    } else {
      r0x /= r0Len;
      r0z /= r0Len;
    }
    this._r0[0] = r0x; this._r0[1] = 0.0; this._r0[2] = r0z;

    let u0x = -r0z * (-ny);
    let u0y = r0z * (-nx) - r0x * (-nz);
    let u0z = r0x * (-ny);
    const u0Len = Math.hypot(u0x, u0y, u0z) || 1.0;
    this._u0[0] = u0x / u0Len;
    this._u0[1] = u0y / u0Len;
    this._u0[2] = u0z / u0Len;

    const b = this._basis;
    applyLocalLookTriadInto(b, this._r0, this._u0, this._f0, this.lookYaw, this.lookPitch, this.roll);

    const prev = this._prevSignature;
    const moved =
      !this._hasPrevSignature ||
      Math.abs(this.l - prev[0]) > 1e-6 ||
      Math.abs(nx - prev[1]) > 1e-6 || Math.abs(ny - prev[2]) > 1e-6 || Math.abs(nz - prev[3]) > 1e-6 ||
      Math.abs(b[0] - prev[4]) > 1e-6 || Math.abs(b[1] - prev[5]) > 1e-6 || Math.abs(b[2] - prev[6]) > 1e-6 ||
      Math.abs(b[3] - prev[7]) > 1e-6 || Math.abs(b[4] - prev[8]) > 1e-6 || Math.abs(b[5] - prev[9]) > 1e-6 ||
      Math.abs(b[6] - prev[10]) > 1e-6 || Math.abs(b[7] - prev[11]) > 1e-6 || Math.abs(b[8] - prev[12]) > 1e-6 ||
      Math.abs(this.fov - prev[13]) > 1e-6;
    this._hasPrevSignature = true;
    this._moved = moved;
    if (moved) {
      prev[0] = this.l; prev[1] = nx; prev[2] = ny; prev[3] = nz;
      prev[4] = b[0]; prev[5] = b[1]; prev[6] = b[2];
      prev[7] = b[3]; prev[8] = b[4]; prev[9] = b[5];
      prev[10] = b[6]; prev[11] = b[7]; prev[12] = b[8];
      prev[13] = this.fov;
    }
  }

  getCameraMatrices() {
    return {
      l: this.l,
      n0: [this._n0[0], this._n0[1], this._n0[2]],
      basis: this._basis,
      fovY: this.fov,
      moved: this._moved,
    };
  }

  getWormholeTelemetry(state) {
    return computeWormholeTelemetry(state, this.l);
  }

  dispose() {
    this._input.dispose();
  }
}

export { WormholeCamera as CameraController };
