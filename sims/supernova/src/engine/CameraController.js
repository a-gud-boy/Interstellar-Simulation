/**
 * SupernovaCamera.js — Origin-safe orbital + deep interior parallax fly-through camera
 * controller for the Volumetric Supernova Remnant Simulator:
 *  - Pole-free trigonometric right-handed basis (cross(right, forward) === up) computed
 *    without ever dividing by length(pos), ensuring NaN-free behavior even at r = 0.
 *  - Linear distance in [0, 32] + 3D pivot in [-24, 24]: holding W/S zooms down to r = 0,
 *    passes smoothly straight through the central pulsar cavity (0, 0, 0), and exits out
 *    the far filament shell without clipping or gimbal flip.
 */

import {
  DEG2RAD,
  RAD2DEG,
  clamp,
  wrapAngleDelta,
  easeOutCubic,
  stepCriticallyDamped,
  applyLocalLookTriad,
  normalizeUpdateOptions,
  packBasisToF32,
  bindCameraInput,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';

const MIN_DISTANCE = 0.0;
const MAX_DISTANCE = 32.0;
const MAX_PIVOT_RADIUS = 24.0;
const MIN_ELEVATION = -85.0 * DEG2RAD;
const MAX_ELEVATION = 85.0 * DEG2RAD;
const MIN_LOOK_PITCH = -85.0 * DEG2RAD;
const MAX_LOOK_PITCH = 85.0 * DEG2RAD;
const MIN_ROLL = -90.0 * DEG2RAD;
const MAX_ROLL = 90.0 * DEG2RAD;
const MIN_FOV = 24.0 * DEG2RAD;
const MAX_FOV = 90.0 * DEG2RAD;

const SPRING_OMEGA = 13.5;
const AUTO_ORBIT_SPEED = 0.042;
const AUTO_BREATH_AMP = 0.010;
const AUTO_BREATH_FREQ = 0.20;
const INTERACTION_COOLDOWN = 2.4;

function clampPivot(p) {
  const x = Number.isFinite(p[0]) ? p[0] : 0.0;
  const y = Number.isFinite(p[1]) ? p[1] : 0.0;
  const z = Number.isFinite(p[2]) ? p[2] : 0.0;
  const len = Math.hypot(x, y, z);
  if (len > MAX_PIVOT_RADIUS) {
    const s = MAX_PIVOT_RADIUS / len;
    return [x * s, y * s, z * s];
  }
  return [x, y, z];
}

export class SupernovaCamera {
  /**
   * @param {HTMLCanvasElement | null} canvas
   * @param {object} [initialCam]
   * @param {{ onResetRequest?: () => void, onUserInteract?: () => void }} [callbacks]
   */
  constructor(canvas, initialCam = {}, callbacks = {}) {
    this.canvas = canvas || null;
    this.onResetRequest = callbacks.onResetRequest || null;
    this.onUserInteract = callbacks.onUserInteract || null;

    const d0 = clamp(initialCam.distance ?? initialCam.radius ?? 10.6, MIN_DISTANCE, MAX_DISTANCE);
    const p0 = clampPivot(initialCam.pivot || [0.0, 0.0, 0.0]);
    const el0 = clamp((initialCam.elevationDeg ?? 14.0) * DEG2RAD, MIN_ELEVATION, MAX_ELEVATION);
    const az0 = (initialCam.azimuthDeg ?? 28.0) * DEG2RAD;
    const roll0 = clamp((initialCam.rollDeg ?? -3.0) * DEG2RAD, MIN_ROLL, MAX_ROLL);
    const fov0 = clamp((initialCam.fovDeg ?? 48.0) * DEG2RAD, MIN_FOV, MAX_FOV);
    const yaw0 = (initialCam.lookYawDeg ?? 0.0) * DEG2RAD;
    const pitch0 = clamp((initialCam.lookPitchDeg ?? 0.0) * DEG2RAD, MIN_LOOK_PITCH, MAX_LOOK_PITCH);

    this.distance = this.targetDistance = d0;
    this.pivot = [...p0];
    this.targetPivot = [...p0];
    this.elevation = this.targetElevation = el0;
    this.azimuth = this.targetAzimuth = az0;
    this.roll = this.targetRoll = roll0;
    this.fov = this.targetFov = fov0;
    this.lookYaw = this.targetLookYaw = yaw0;
    this.lookPitch = this.targetLookPitch = pitch0;

    this.velDistance = 0;
    this.velPivot = [0, 0, 0];
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velRoll = 0;
    this.velFov = 0;
    this.velLookYaw = 0;
    this.velLookPitch = 0;

    this._flight = null;
    this._autoOrbitTime = 0;
    this._autoBaseElevation = el0;
    this._interactionCooldown = 0;

    this._pos = [0, 0, d0];
    this._basis = new Float32Array(9);
    this._moved = true;
    this._hasPrevSignature = false;
    this._prevSignature = new Float64Array(13);
    this._rectCache = createCanvasRectCache(() => this.canvas);

    this._input = bindCameraInput(this, {
      allowMiddleButton: true,
      preventMiddleClick: true,
      getDragMode: (e) =>
        e.button === 2 ? 'roll' : e.button === 1 || e.shiftKey || this.distance < 0.35 ? 'look' : 'orbit',
      getSingleReleaseMode: () => (this.distance < 0.35 ? 'look' : 'orbit'),
      onPinch: (_ratio, deltaPx) => {
        this.flyStep(-deltaPx * 0.024);
      },
      onPointerMove: (dx, dy, dragMode, e, rect) => {
        const scale = 1.0 / Math.max(Math.min(rect.width, rect.height), 320);
        if (dragMode === 'roll') {
          this.targetRoll = clamp(this.targetRoll + dx * scale * 2.2, MIN_ROLL, MAX_ROLL);
        } else if (dragMode === 'look' || e.shiftKey) {
          this.targetLookYaw += dx * scale * 2.5;
          this.targetLookPitch = clamp(
            this.targetLookPitch - dy * scale * 2.1,
            MIN_LOOK_PITCH,
            MAX_LOOK_PITCH
          );
        } else {
          this.targetAzimuth += dx * scale * 3.0;
          this.targetElevation = clamp(
            this.targetElevation + dy * scale * 2.3,
            MIN_ELEVATION,
            MAX_ELEVATION
          );
        }
      },
      onWheel: (delta) => {
        this.flyStep(-delta * 0.0042 * (0.45 + 0.14 * this.targetDistance));
      },
    });

    this._recomputeBasis();
    this._input.attach(this.canvas);
  }

  get radius() {
    return Math.hypot(this._pos[0], this._pos[1], this._pos[2]);
  }

  getState() {
    return {
      distance: this.distance,
      radius: this.radius,
      pivot: [...this.pivot],
      pos: [...this._pos],
      azimuthDeg: this.azimuth * RAD2DEG,
      elevationDeg: this.elevation * RAD2DEG,
      rollDeg: this.roll * RAD2DEG,
      fovDeg: this.fov * RAD2DEG,
      lookYawDeg: this.lookYaw * RAD2DEG,
      lookPitchDeg: this.lookPitch * RAD2DEG,
    };
  }

  flyStep(stepDist) {
    if (!Number.isFinite(stepDist) || Math.abs(stepDist) < 1e-9) return;
    const pose = this._computePoseFrom(
      this.targetDistance,
      this.targetPivot,
      this.targetAzimuth,
      this.targetElevation,
      this.targetRoll,
      this.targetLookYaw,
      this.targetLookPitch
    );
    const fwd = pose.forward;
    const straightAhead = Math.hypot(this.targetLookYaw, this.targetLookPitch) < 0.05;

    if (stepDist > 0) {
      let rem = stepDist;
      if (straightAhead && this.targetDistance > 0.0) {
        const pull = Math.min(this.targetDistance, rem);
        this.targetDistance -= pull;
        rem -= pull;
      }
      if (rem > 0.0) {
        this.targetPivot = clampPivot([
          this.targetPivot[0] + fwd[0] * rem,
          this.targetPivot[1] + fwd[1] * rem,
          this.targetPivot[2] + fwd[2] * rem,
        ]);
      }
    } else {
      const back = -stepDist;
      if (straightAhead && this.targetDistance > 0.05) {
        this.targetDistance = clamp(this.targetDistance + back, MIN_DISTANCE, MAX_DISTANCE);
      } else {
        this.targetPivot = clampPivot([
          this.targetPivot[0] - fwd[0] * back,
          this.targetPivot[1] - fwd[1] * back,
          this.targetPivot[2] - fwd[2] * back,
        ]);
      }
    }
  }

  flyTo(camPatch = {}, duration = 1.0) {
    const patch = camPatch || {};
    const hasExplicitPos = Array.isArray(patch.pos) && patch.pos.length === 3;
    const destPivot = hasExplicitPos
      ? clampPivot(patch.pos)
      : Array.isArray(patch.pivot) && patch.pivot.length === 3
        ? clampPivot(patch.pivot)
        : [...this.pivot];
    const destDist = hasExplicitPos
      ? 0.0
      : clamp(patch.distance ?? patch.radius ?? this.distance, MIN_DISTANCE, MAX_DISTANCE);

    const destEl = clamp((patch.elevationDeg ?? this.elevation * RAD2DEG) * DEG2RAD, MIN_ELEVATION, MAX_ELEVATION);
    const destAzRaw = (patch.azimuthDeg ?? this.azimuth * RAD2DEG) * DEG2RAD;
    const destAz = this.azimuth + wrapAngleDelta(destAzRaw - this.azimuth);
    const destRoll = clamp((patch.rollDeg ?? this.roll * RAD2DEG) * DEG2RAD, MIN_ROLL, MAX_ROLL);
    const destFov = clamp((patch.fovDeg ?? this.fov * RAD2DEG) * DEG2RAD, MIN_FOV, MAX_FOV);
    const destYawRaw = (patch.lookYawDeg ?? this.lookYaw * RAD2DEG) * DEG2RAD;
    const destYaw = this.lookYaw + wrapAngleDelta(destYawRaw - this.lookYaw);
    const destPitch = clamp((patch.lookPitchDeg ?? this.lookPitch * RAD2DEG) * DEG2RAD, MIN_LOOK_PITCH, MAX_LOOK_PITCH);

    this.velDistance = 0;
    this.velPivot = [0, 0, 0];
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velRoll = 0;
    this.velFov = 0;
    this.velLookYaw = 0;
    this.velLookPitch = 0;
    this._interactionCooldown = 0;

    if (!duration || duration <= 0) {
      this._flight = null;
      this.distance = this.targetDistance = destDist;
      this.pivot = [...destPivot];
      this.targetPivot = [...destPivot];
      this.elevation = this.targetElevation = destEl;
      this.azimuth = this.targetAzimuth = destAzRaw;
      this.roll = this.targetRoll = destRoll;
      this.fov = this.targetFov = destFov;
      this.lookYaw = this.targetLookYaw = destYawRaw;
      this.lookPitch = this.targetLookPitch = destPitch;
      this._autoBaseElevation = destEl;
      this._autoOrbitTime = 0;
      this._recomputeBasis();
      this._moved = true;
    } else {
      this._flight = {
        elapsed: 0,
        duration,
        startDistance: this.distance,
        startPivot: [...this.pivot],
        startElevation: this.elevation,
        startAzimuth: this.azimuth,
        startRoll: this.roll,
        startFov: this.fov,
        startLookYaw: this.lookYaw,
        startLookPitch: this.lookPitch,
        endDistance: destDist,
        endPivot: [...destPivot],
        endElevation: destEl,
        endAzimuth: destAz,
        endRoll: destRoll,
        endFov: destFov,
        endLookYaw: destYaw,
        endLookPitch: destPitch,
      };
    }
  }

  setImmediate(patch = {}) {
    this.flyTo(patch, 0);
  }

  _cancelFlight() {
    if (this._flight) {
      this._flight = null;
      this.targetDistance = this.distance;
      this.targetPivot = [...this.pivot];
      this.targetElevation = this.elevation;
      this.targetAzimuth = this.azimuth;
      this.targetRoll = this.roll;
      this.targetFov = this.fov;
      this.targetLookYaw = this.lookYaw;
      this.targetLookPitch = this.lookPitch;
    }
  }

  _markUserInteraction() {
    this._cancelFlight();
    this._interactionCooldown = INTERACTION_COOLDOWN;
    this._autoBaseElevation = this.targetElevation;
    this._autoOrbitTime = 0;
    if (this.onUserInteract) this.onUserInteract();
  }

  setCanvas(newCanvas) {
    this._input.setCanvas(newCanvas);
  }

  update(dt, autoOrbitOrOpts = true) {
    const { clampedDt, autoOrbit, paused } = normalizeUpdateOptions(dt, autoOrbitOrOpts, {
      defaultAuto: true,
    });

    if (this._keys.size > 0) {
      const orbitRate = 0.85 * clampedDt;
      const elevRate = 0.65 * clampedDt;
      const rollRate = 0.75 * clampedDt;
      const flySpeed = (2.8 + 0.35 * this.distance) * clampedDt;

      if (this._keys.has('KeyA') || this._keys.has('ArrowLeft')) this.targetAzimuth += orbitRate;
      if (this._keys.has('KeyD') || this._keys.has('ArrowRight')) this.targetAzimuth -= orbitRate;
      if (this._keys.has('ArrowUp')) this.targetElevation = clamp(this.targetElevation + elevRate, MIN_ELEVATION, MAX_ELEVATION);
      if (this._keys.has('ArrowDown')) this.targetElevation = clamp(this.targetElevation - elevRate, MIN_ELEVATION, MAX_ELEVATION);
      if (this._keys.has('KeyW')) this.flyStep(flySpeed);
      if (this._keys.has('KeyS')) this.flyStep(-flySpeed);
      if (this._keys.has('KeyQ')) this.targetRoll = clamp(this.targetRoll - rollRate, MIN_ROLL, MAX_ROLL);
      if (this._keys.has('KeyE')) this.targetRoll = clamp(this.targetRoll + rollRate, MIN_ROLL, MAX_ROLL);

      this._interactionCooldown = INTERACTION_COOLDOWN;
      this._autoBaseElevation = this.targetElevation;
    }

    if (this._flight) {
      const f = this._flight;
      f.elapsed += clampedDt;
      const t = clamp(f.elapsed / f.duration, 0, 1);
      const e = easeOutCubic(t);

      this.distance = this.targetDistance = f.startDistance + (f.endDistance - f.startDistance) * e;
      this.pivot = [
        f.startPivot[0] + (f.endPivot[0] - f.startPivot[0]) * e,
        f.startPivot[1] + (f.endPivot[1] - f.startPivot[1]) * e,
        f.startPivot[2] + (f.endPivot[2] - f.startPivot[2]) * e,
      ];
      this.targetPivot = [...this.pivot];
      this.elevation = this.targetElevation = f.startElevation + (f.endElevation - f.startElevation) * e;
      this.azimuth = this.targetAzimuth = f.startAzimuth + (f.endAzimuth - f.startAzimuth) * e;
      this.roll = this.targetRoll = f.startRoll + (f.endRoll - f.startRoll) * e;
      this.fov = this.targetFov = f.startFov + (f.endFov - f.startFov) * e;
      this.lookYaw = this.targetLookYaw = f.startLookYaw + (f.endLookYaw - f.startLookYaw) * e;
      this.lookPitch = this.targetLookPitch = f.startLookPitch + (f.endLookPitch - f.startLookPitch) * e;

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
        [this.distance, this.velDistance] = stepCriticallyDamped(this.distance, this.velDistance, this.targetDistance, SPRING_OMEGA, clampedDt);
        for (let i = 0; i < 3; i++) {
          [this.pivot[i], this.velPivot[i]] = stepCriticallyDamped(this.pivot[i], this.velPivot[i], this.targetPivot[i], SPRING_OMEGA, clampedDt);
        }
        [this.elevation, this.velElevation] = stepCriticallyDamped(this.elevation, this.velElevation, this.targetElevation, SPRING_OMEGA, clampedDt);
        [this.azimuth, this.velAzimuth] = stepCriticallyDamped(this.azimuth, this.velAzimuth, this.targetAzimuth, SPRING_OMEGA, clampedDt);
        [this.roll, this.velRoll] = stepCriticallyDamped(this.roll, this.velRoll, this.targetRoll, SPRING_OMEGA, clampedDt);
        [this.fov, this.velFov] = stepCriticallyDamped(this.fov, this.velFov, this.targetFov, SPRING_OMEGA, clampedDt);
        [this.lookYaw, this.velLookYaw] = stepCriticallyDamped(this.lookYaw, this.velLookYaw, this.targetLookYaw, SPRING_OMEGA, clampedDt);
        [this.lookPitch, this.velLookPitch] = stepCriticallyDamped(this.lookPitch, this.velLookPitch, this.targetLookPitch, SPRING_OMEGA, clampedDt);
      }
    }

    this._recomputeBasis();
  }

  _computePoseFrom(distance, pivot, azimuth, elevation, roll, lookYaw, lookPitch) {
    const cosEl = Math.cos(elevation);
    const sinEl = Math.sin(elevation);
    const cosAz = Math.cos(azimuth);
    const sinAz = Math.sin(azimuth);
    const f0 = [cosEl * sinAz, -sinEl, -cosEl * cosAz];
    const r0 = [cosAz, 0.0, sinAz];
    const u0 = [sinEl * sinAz, cosEl, -sinEl * cosAz];
    const pos = [pivot[0] - f0[0] * distance, pivot[1] - f0[1] * distance, pivot[2] - f0[2] * distance];
    return { pos, ...applyLocalLookTriad(r0, u0, f0, lookYaw, lookPitch, roll) };
  }

  _recomputeBasis() {
    const pose = this._computePoseFrom(
      this.distance, this.pivot, this.azimuth, this.elevation, this.roll, this.lookYaw, this.lookPitch
    );
    const p = this._pos;
    p[0] = pose.pos[0]; p[1] = pose.pos[1]; p[2] = pose.pos[2];
    const b = packBasisToF32(this._basis, pose.right, pose.up, pose.forward);

    const prev = this._prevSignature;
    const moved =
      !this._hasPrevSignature ||
      Math.abs(p[0] - prev[0]) > 1e-6 || Math.abs(p[1] - prev[1]) > 1e-6 || Math.abs(p[2] - prev[2]) > 1e-6 ||
      Math.abs(b[0] - prev[3]) > 1e-6 || Math.abs(b[1] - prev[4]) > 1e-6 || Math.abs(b[2] - prev[5]) > 1e-6 ||
      Math.abs(b[3] - prev[6]) > 1e-6 || Math.abs(b[4] - prev[7]) > 1e-6 || Math.abs(b[5] - prev[8]) > 1e-6 ||
      Math.abs(b[6] - prev[9]) > 1e-6 || Math.abs(b[7] - prev[10]) > 1e-6 || Math.abs(b[8] - prev[11]) > 1e-6 ||
      Math.abs(this.fov - prev[12]) > 1e-6;
    this._hasPrevSignature = true;
    this._moved = moved;
    if (moved) {
      prev[0] = p[0]; prev[1] = p[1]; prev[2] = p[2];
      prev[3] = b[0]; prev[4] = b[1]; prev[5] = b[2];
      prev[6] = b[3]; prev[7] = b[4]; prev[8] = b[5];
      prev[9] = b[6]; prev[10] = b[7]; prev[11] = b[8];
      prev[12] = this.fov;
    }
  }

  getCameraMatrices() {
    const b = this._basis;
    return {
      pos: [this._pos[0], this._pos[1], this._pos[2]],
      right: [b[0], b[1], b[2]],
      up: [b[3], b[4], b[5]],
      forward: [b[6], b[7], b[8]],
      basis: b,
      fovY: this.fov,
      moved: this._moved,
    };
  }

  dispose() {
    this._input.dispose();
  }
}
