/**
 * PulsarCamera.js — Crust-safe spherical orbital + local-look camera controller
 * for the Magnetar & Millisecond Pulsar Simulator:
 *  - Safe inner distance clamp distance >= 2.2 R_* (max 36.0 R_*) keeping the camera
 *    cleanly outside the neutron star crust and spanning magnetosphere to PWN scales.
 *  - Pole-free, division-free right-handed orthonormal basis where cross(right, forward) === up
 *    strictly across all azimuths, elevations, rolls, and look offsets.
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

const MIN_DISTANCE = 2.2;
const MAX_DISTANCE = 36.0;
const MAX_PIVOT_RADIUS = 0.5;
const MIN_ELEVATION = -85.0 * DEG2RAD;
const MAX_ELEVATION = 85.0 * DEG2RAD;
const MIN_LOOK_PITCH = -85.0 * DEG2RAD;
const MAX_LOOK_PITCH = 85.0 * DEG2RAD;
const MIN_ROLL = -90.0 * DEG2RAD;
const MAX_ROLL = 90.0 * DEG2RAD;
const MIN_FOV = 22.0 * DEG2RAD;
const MAX_FOV = 85.0 * DEG2RAD;

const SPRING_OMEGA = 13.5;
const AUTO_ORBIT_SPEED = 0.042;
const AUTO_BREATH_AMP = 0.010;
const AUTO_BREATH_FREQ = 0.20;
const INTERACTION_COOLDOWN = 2.4;

function clampPivot(p) {
  if (!Array.isArray(p) || p.length < 3) return [0.0, 0.0, 0.0];
  const x = Number.isFinite(Number(p[0])) ? Number(p[0]) : 0.0;
  const y = Number.isFinite(Number(p[1])) ? Number(p[1]) : 0.0;
  const z = Number.isFinite(Number(p[2])) ? Number(p[2]) : 0.0;
  const len = Math.hypot(x, y, z);
  if (len > MAX_PIVOT_RADIUS) {
    const s = MAX_PIVOT_RADIUS / len;
    return [x * s, y * s, z * s];
  }
  return [x, y, z];
}

function normalizeCamPatch(cam = {}) {
  const src = cam && typeof cam.camera === 'object' && cam.camera !== null ? cam.camera : cam;
  return src && typeof src === 'object' ? src : {};
}

export class PulsarCamera {
  /**
   * @param {HTMLCanvasElement | null} canvas
   * @param {object} [initialCam]
   * @param {{ onResetRequest?: () => void, onUserInteract?: () => void }} [callbacks]
   */
  constructor(canvas, initialCam = {}, callbacks = {}) {
    this.canvas = canvas || null;
    this.onResetRequest = callbacks.onResetRequest || null;
    this.onUserInteract = callbacks.onUserInteract || null;

    const init = normalizeCamPatch(initialCam);
    this._initialCam = {
      distance: clamp(init.distance ?? init.radius ?? 10.5, MIN_DISTANCE, MAX_DISTANCE),
      pivot: clampPivot(init.pivot),
      azimuthDeg: Number.isFinite(Number(init.azimuthDeg)) ? Number(init.azimuthDeg) : 28.0,
      elevationDeg: Number.isFinite(Number(init.elevationDeg)) ? Number(init.elevationDeg) : 18.0,
      rollDeg: Number.isFinite(Number(init.rollDeg)) ? Number(init.rollDeg) : -2.0,
      fovDeg: Number.isFinite(Number(init.fovDeg)) ? Number(init.fovDeg) : 48.0,
      lookYawDeg: Number.isFinite(Number(init.lookYawDeg)) ? Number(init.lookYawDeg) : 0.0,
      lookPitchDeg: Number.isFinite(Number(init.lookPitchDeg)) ? Number(init.lookPitchDeg) : 0.0,
    };

    const d0 = this._initialCam.distance;
    const p0 = [...this._initialCam.pivot];
    const el0 = clamp(this._initialCam.elevationDeg * DEG2RAD, MIN_ELEVATION, MAX_ELEVATION);
    const az0 = this._initialCam.azimuthDeg * DEG2RAD;
    const roll0 = clamp(this._initialCam.rollDeg * DEG2RAD, MIN_ROLL, MAX_ROLL);
    const fov0 = clamp(this._initialCam.fovDeg * DEG2RAD, MIN_FOV, MAX_FOV);
    const yaw0 = this._initialCam.lookYawDeg * DEG2RAD;
    const pitch0 = clamp(this._initialCam.lookPitchDeg * DEG2RAD, MIN_LOOK_PITCH, MAX_LOOK_PITCH);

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
      getDragMode: (e) => (e.button === 2 ? 'roll' : e.button === 1 || e.shiftKey ? 'look' : 'orbit'),
      onPinch: (ratio) => {
        this.targetDistance = clamp(this.targetDistance * ratio, MIN_DISTANCE, MAX_DISTANCE);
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
        this.targetDistance = clamp(
          this.targetDistance * Math.exp(delta * 0.00115),
          MIN_DISTANCE,
          MAX_DISTANCE
        );
      },
      onDblClick: () => {
        if (this.onResetRequest) this.onResetRequest();
        else this.reset(0.9);
      },
    });

    this._recomputeBasis();
    this.attachEvents(this.canvas);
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

  setState(patch = {}) {
    this.flyTo(patch, 0);
    return this.getState();
  }

  setImmediate(patch = {}) {
    return this.setState(patch);
  }

  applyPreset(cam = {}, duration = 1.0) {
    this.flyTo(normalizeCamPatch(cam), duration);
  }

  reset(durationOrCam = 0) {
    if (typeof durationOrCam === 'object' && durationOrCam !== null) {
      this.flyTo(normalizeCamPatch(durationOrCam), 0);
      return this.getState();
    }
    const dur = Number.isFinite(Number(durationOrCam)) ? Number(durationOrCam) : 0;
    this.flyTo(this._initialCam, dur);
    return this.getState();
  }

  flyTo(camPatch = {}, duration = 1.0) {
    const patch = normalizeCamPatch(camPatch);
    const destPivot = Array.isArray(patch.pivot) && patch.pivot.length >= 3
      ? clampPivot(patch.pivot)
      : [...this.pivot];
    const destDist = clamp(patch.distance ?? patch.radius ?? this.distance, MIN_DISTANCE, MAX_DISTANCE);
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

  _ensureHandlers() {
    // Handlers are initialized eagerly by bindCameraInput in the constructor.
  }

  attachEvents(targetCanvas = this.canvas) {
    this._input.attach(targetCanvas);
  }

  detachEvents() {
    this._input.detach();
  }

  setCanvas(newCanvas) {
    this._input.setCanvas(newCanvas);
  }

  hasMotion() {
    if (this._moved || this._flight !== null || this._pointers.size > 0 || this._keys.size > 0) {
      return true;
    }
    return (
      Math.max(
        Math.abs(this.velDistance),
        Math.abs(this.velElevation),
        Math.abs(this.velAzimuth),
        Math.abs(this.velRoll),
        Math.abs(this.velFov),
        Math.abs(this.velLookYaw),
        Math.abs(this.velLookPitch),
        Math.abs(this.velPivot[0]),
        Math.abs(this.velPivot[1]),
        Math.abs(this.velPivot[2])
      ) > 1e-5
    );
  }

  update(dt, autoOrbitOrOpts = true) {
    const { clampedDt, autoOrbit, paused } = normalizeUpdateOptions(dt, autoOrbitOrOpts, {
      defaultAuto: true,
    });

    if (this._keys.size > 0) {
      const orbitRate = 0.85 * clampedDt;
      const elevRate = 0.65 * clampedDt;
      const rollRate = 0.75 * clampedDt;
      const zoomFactor = Math.exp(0.75 * clampedDt);

      if (this._keys.has('KeyA') || this._keys.has('ArrowLeft')) this.targetAzimuth += orbitRate;
      if (this._keys.has('KeyD') || this._keys.has('ArrowRight')) this.targetAzimuth -= orbitRate;
      if (this._keys.has('ArrowUp')) this.targetElevation = clamp(this.targetElevation + elevRate, MIN_ELEVATION, MAX_ELEVATION);
      if (this._keys.has('ArrowDown')) this.targetElevation = clamp(this.targetElevation - elevRate, MIN_ELEVATION, MAX_ELEVATION);
      if (this._keys.has('KeyW')) this.targetDistance = clamp(this.targetDistance / zoomFactor, MIN_DISTANCE, MAX_DISTANCE);
      if (this._keys.has('KeyS')) this.targetDistance = clamp(this.targetDistance * zoomFactor, MIN_DISTANCE, MAX_DISTANCE);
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

      this.distance = this.targetDistance = clamp(f.startDistance + (f.endDistance - f.startDistance) * e, MIN_DISTANCE, MAX_DISTANCE);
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
        this.distance = clamp(this.distance, MIN_DISTANCE, MAX_DISTANCE);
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
    const safeDist = clamp(distance, MIN_DISTANCE, MAX_DISTANCE);
    const cosEl = Math.cos(elevation);
    const sinEl = Math.sin(elevation);
    const cosAz = Math.cos(azimuth);
    const sinAz = Math.sin(azimuth);
    const f0 = [cosEl * sinAz, -sinEl, -cosEl * cosAz];
    const r0 = [cosAz, 0.0, sinAz];
    const u0 = [sinEl * sinAz, cosEl, -sinEl * cosAz];
    const pos = [pivot[0] - f0[0] * safeDist, pivot[1] - f0[1] * safeDist, pivot[2] - f0[2] * safeDist];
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

  getMatrices() {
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

  getCameraMatrices() {
    return this.getMatrices();
  }

  dispose() {
    this._input.dispose();
  }
}

export { PulsarCamera as CameraController };
