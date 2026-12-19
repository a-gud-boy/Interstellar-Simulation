/**
 * StarflightCamera.js — Panoramic bridge observatory camera controller for the
 * Relativistic Starflight Simulator:
 *  - Fixed at ship bridge origin [0, 0, 0], looking forward along +Z (0 deg) or
 *    aft along -Z (180 deg) across full 360 deg yaw, pitch in [-85, 85] deg,
 *    roll in [-90, 90] deg, and deep-cone telephoto zoom fov in [8, 95] deg.
 *  - Pole-free, division-free right-handed orthonormal basis where
 *    cross(right, forward) === up strictly at all angles.
 */

import {
  DEG2RAD,
  RAD2DEG,
  clamp,
  wrapAngleDelta,
  easeOutCubic,
  stepCriticallyDamped,
  applyLocalLookTriadInto,
  normalizeUpdateOptions,
  bindCameraInput,
  createCanvasRectCache,
} from '../../../../shared/engine/BaseCamera.js';

const MIN_LOOK_PITCH = -85.0 * DEG2RAD;
const MAX_LOOK_PITCH = 85.0 * DEG2RAD;
const MIN_ROLL = -90.0 * DEG2RAD;
const MAX_ROLL = 90.0 * DEG2RAD;
const MIN_FOV = 8.0 * DEG2RAD;
const MAX_FOV = 95.0 * DEG2RAD;

const SPRING_OMEGA = 13.5;
const AUTO_PAN_YAW_AMP = 18.0 * DEG2RAD;
const AUTO_PAN_PITCH_AMP = 5.0 * DEG2RAD;
const AUTO_PAN_YAW_FREQ = 0.24;
const AUTO_PAN_PITCH_FREQ = 0.37;
const INTERACTION_COOLDOWN = 2.4;

const BRIDGE_R0 = [-1.0, 0.0, 0.0];
const BRIDGE_U0 = [0.0, 1.0, 0.0];
const BRIDGE_F0 = [0.0, 0.0, 1.0];

function normalizeCamPatch(cam = {}) {
  const src = cam && typeof cam.camera === 'object' && cam.camera !== null ? cam.camera : cam;
  return src && typeof src === 'object' ? src : {};
}

export class StarflightCamera {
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
      lookYawDeg: Number.isFinite(Number(init.lookYawDeg)) ? Number(init.lookYawDeg) : 0.0,
      lookPitchDeg: clamp(
        Number.isFinite(Number(init.lookPitchDeg)) ? Number(init.lookPitchDeg) : 2.0,
        -85.0,
        85.0
      ),
      rollDeg: clamp(
        Number.isFinite(Number(init.rollDeg)) ? Number(init.rollDeg) : 0.0,
        -90.0,
        90.0
      ),
      fovDeg: clamp(
        Number.isFinite(Number(init.fovDeg)) ? Number(init.fovDeg) : 56.0,
        8.0,
        95.0
      ),
    };

    const yaw0 = this._initialCam.lookYawDeg * DEG2RAD;
    const pitch0 = clamp(this._initialCam.lookPitchDeg * DEG2RAD, MIN_LOOK_PITCH, MAX_LOOK_PITCH);
    const roll0 = clamp(this._initialCam.rollDeg * DEG2RAD, MIN_ROLL, MAX_ROLL);
    const fov0 = clamp(this._initialCam.fovDeg * DEG2RAD, MIN_FOV, MAX_FOV);

    this.lookYaw = this.targetLookYaw = yaw0;
    this.lookPitch = this.targetLookPitch = pitch0;
    this.roll = this.targetRoll = roll0;
    this.fov = this.targetFov = fov0;

    this.velLookYaw = 0.0;
    this.velLookPitch = 0.0;
    this.velRoll = 0.0;
    this.velFov = 0.0;

    this._flight = null;
    this._autoPanTime = 0.0;
    this._autoBaseYaw = yaw0;
    this._autoBasePitch = pitch0;
    this._interactionCooldown = 0.0;

    this._pos = [0.0, 0.0, 0.0];
    this._basis = new Float32Array(9);
    this._moved = true;
    this._hasPrevSignature = false;
    this._prevSignature = new Float64Array(10);
    this._rectCache = createCanvasRectCache(() => this.canvas);

    this._input = bindCameraInput(this, {
      allowMiddleButton: true,
      preventMiddleClick: true,
      getDragMode: (e) => (e.button === 2 ? 'roll' : 'look'),
      getSingleReleaseMode: () => 'look',
      onPinch: (ratio) => {
        this.targetFov = clamp(this.targetFov * ratio, MIN_FOV, MAX_FOV);
      },
      onPointerMove: (dx, dy, dragMode, _e, rect) => {
        const scale = 1.0 / Math.max(Math.min(rect.width, rect.height), 320);
        if (dragMode === 'roll') {
          this.targetRoll = clamp(this.targetRoll + dx * scale * 2.2, MIN_ROLL, MAX_ROLL);
        } else {
          const fovGain = clamp(this.fov / (55.0 * DEG2RAD), 0.25, 1.4);
          this.targetLookYaw += dx * scale * 2.4 * fovGain;
          this.targetLookPitch = clamp(
            this.targetLookPitch - dy * scale * 2.1 * fovGain,
            MIN_LOOK_PITCH,
            MAX_LOOK_PITCH
          );
        }
      },
      onWheel: (delta) => {
        this.targetFov = clamp(this.targetFov * Math.exp(delta * 0.00115), MIN_FOV, MAX_FOV);
      },
      onDblClick: () => {
        if (this.onResetRequest) this.onResetRequest();
        else this.reset(0.9);
      },
    });

    this._recomputeBasis();
    this.attachEvents(this.canvas);
  }

  getState() {
    return {
      pos: [0.0, 0.0, 0.0],
      lookYawDeg: this.lookYaw * RAD2DEG,
      lookPitchDeg: this.lookPitch * RAD2DEG,
      rollDeg: this.roll * RAD2DEG,
      fovDeg: this.fov * RAD2DEG,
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

  reset(durationOrCam = 0.9) {
    if (typeof durationOrCam === 'object' && durationOrCam !== null) {
      this.flyTo(normalizeCamPatch(durationOrCam), 0);
      return this.getState();
    }
    const dur = Number.isFinite(Number(durationOrCam)) ? Number(durationOrCam) : 0.9;
    this.flyTo(this._initialCam, dur);
    return this.getState();
  }

  flyTo(camPatch = {}, duration = 1.0) {
    const patch = normalizeCamPatch(camPatch);
    const hasYaw = patch.lookYawDeg !== undefined && Number.isFinite(Number(patch.lookYawDeg));
    const destYawRaw = hasYaw ? Number(patch.lookYawDeg) * DEG2RAD : this.lookYaw;
    let deltaYaw = hasYaw ? wrapAngleDelta(destYawRaw - this.lookYaw) : 0.0;
    if (hasYaw && Math.abs(Math.abs(deltaYaw) - Math.PI) < 1e-6) {
      deltaYaw = destYawRaw >= this.lookYaw ? Math.PI : -Math.PI;
    }
    const destYaw = hasYaw ? this.lookYaw + deltaYaw : this.lookYaw;

    const destPitch = clamp(
      (patch.lookPitchDeg !== undefined ? Number(patch.lookPitchDeg) : this.lookPitch * RAD2DEG) * DEG2RAD,
      MIN_LOOK_PITCH,
      MAX_LOOK_PITCH
    );
    const destRoll = clamp(
      (patch.rollDeg !== undefined ? Number(patch.rollDeg) : this.roll * RAD2DEG) * DEG2RAD,
      MIN_ROLL,
      MAX_ROLL
    );
    const destFov = clamp(
      (patch.fovDeg !== undefined ? Number(patch.fovDeg) : this.fov * RAD2DEG) * DEG2RAD,
      MIN_FOV,
      MAX_FOV
    );

    this.velLookYaw = 0.0;
    this.velLookPitch = 0.0;
    this.velRoll = 0.0;
    this.velFov = 0.0;
    this._interactionCooldown = 0.0;

    if (!duration || duration <= 0.0) {
      this._flight = null;
      const immediateYaw = hasYaw ? destYawRaw : this.lookYaw;
      this.lookYaw = this.targetLookYaw = immediateYaw;
      this.lookPitch = this.targetLookPitch = destPitch;
      this.roll = this.targetRoll = destRoll;
      this.fov = this.targetFov = destFov;
      this._autoBaseYaw = immediateYaw;
      this._autoBasePitch = destPitch;
      this._autoPanTime = 0.0;
      this._recomputeBasis();
      this._moved = true;
    } else {
      this._flight = {
        elapsed: 0.0,
        duration,
        startLookYaw: this.lookYaw,
        startLookPitch: this.lookPitch,
        startRoll: this.roll,
        startFov: this.fov,
        endLookYaw: destYaw,
        endLookPitch: destPitch,
        endRoll: destRoll,
        endFov: destFov,
      };
    }
  }

  flipAftForward(duration = 0.9) {
    const baseYaw = this._flight ? this._flight.endLookYaw : this.lookYaw;
    const wrapped = wrapAngleDelta(baseYaw);
    const absYaw = Math.abs(wrapped);
    const nearForward = absYaw <= 30.0 * DEG2RAD;
    const nearAft = Math.abs(absYaw - Math.PI) <= 30.0 * DEG2RAD;

    let destYaw;
    if (nearForward) {
      destYaw = baseYaw + (baseYaw <= Math.PI * 0.5 ? Math.PI : -Math.PI);
    } else if (nearAft) {
      destYaw = baseYaw + (baseYaw >= 0.0 ? -Math.PI : Math.PI);
    } else {
      const targetWrapped = absYaw <= Math.PI * 0.5 ? Math.PI : 0.0;
      destYaw = baseYaw + wrapAngleDelta(targetWrapped - wrapped);
    }

    this.velLookYaw = 0.0;
    this._interactionCooldown = 0.0;

    if (!duration || duration <= 0.0) {
      this._flight = null;
      this.lookYaw = this.targetLookYaw = destYaw;
      this._autoBaseYaw = destYaw;
      this._autoPanTime = 0.0;
      this._recomputeBasis();
      this._moved = true;
    } else {
      this.velLookPitch = 0.0;
      this.velRoll = 0.0;
      this.velFov = 0.0;
      this._flight = {
        elapsed: 0.0,
        duration,
        startLookYaw: this.lookYaw,
        startLookPitch: this.lookPitch,
        startRoll: this.roll,
        startFov: this.fov,
        endLookYaw: destYaw,
        endLookPitch: this.targetLookPitch,
        endRoll: this.targetRoll,
        endFov: this.targetFov,
      };
    }

    return this.getState();
  }

  _cancelFlight() {
    if (this._flight) {
      this._flight = null;
      this.targetLookYaw = this.lookYaw;
      this.targetLookPitch = this.lookPitch;
      this.targetRoll = this.roll;
      this.targetFov = this.fov;
    }
  }

  _markUserInteraction() {
    this._cancelFlight();
    this._interactionCooldown = INTERACTION_COOLDOWN;
    this._autoBaseYaw = this.targetLookYaw;
    this._autoBasePitch = this.targetLookPitch;
    this._autoPanTime = 0.0;
    if (this.onUserInteract) this.onUserInteract();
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
        Math.abs(this.velLookYaw),
        Math.abs(this.velLookPitch),
        Math.abs(this.velRoll),
        Math.abs(this.velFov)
      ) > 1e-5
    );
  }

  update(dt, autoPanOrOpts = false) {
    const { clampedDt, autoOrbit: autoPan, paused } = normalizeUpdateOptions(dt, autoPanOrOpts, {
      defaultAuto: false,
    });

    if (this._keys.size > 0) {
      const fovGain = clamp(this.fov / (55.0 * DEG2RAD), 0.25, 1.4);
      const lookRate = 1.05 * fovGain * clampedDt;
      const rollRate = 0.75 * clampedDt;
      const zoomFactor = Math.exp(0.75 * clampedDt);

      if (this._keys.has('KeyA') || this._keys.has('ArrowLeft')) this.targetLookYaw -= lookRate;
      if (this._keys.has('KeyD') || this._keys.has('ArrowRight')) this.targetLookYaw += lookRate;
      if (this._keys.has('ArrowUp')) {
        this.targetLookPitch = clamp(this.targetLookPitch + lookRate, MIN_LOOK_PITCH, MAX_LOOK_PITCH);
      }
      if (this._keys.has('ArrowDown')) {
        this.targetLookPitch = clamp(this.targetLookPitch - lookRate, MIN_LOOK_PITCH, MAX_LOOK_PITCH);
      }
      if (this._keys.has('KeyW')) this.targetFov = clamp(this.targetFov / zoomFactor, MIN_FOV, MAX_FOV);
      if (this._keys.has('KeyS')) this.targetFov = clamp(this.targetFov * zoomFactor, MIN_FOV, MAX_FOV);
      if (this._keys.has('KeyQ')) this.targetRoll = clamp(this.targetRoll - rollRate, MIN_ROLL, MAX_ROLL);
      if (this._keys.has('KeyE')) this.targetRoll = clamp(this.targetRoll + rollRate, MIN_ROLL, MAX_ROLL);

      this._interactionCooldown = INTERACTION_COOLDOWN;
      this._autoBaseYaw = this.targetLookYaw;
      this._autoBasePitch = this.targetLookPitch;
    }

    if (this._flight) {
      const f = this._flight;
      f.elapsed += clampedDt;
      const t = clamp(f.elapsed / f.duration, 0.0, 1.0);
      const e = easeOutCubic(t);

      this.lookYaw = this.targetLookYaw = f.startLookYaw + (f.endLookYaw - f.startLookYaw) * e;
      this.lookPitch = this.targetLookPitch = clamp(
        f.startLookPitch + (f.endLookPitch - f.startLookPitch) * e,
        MIN_LOOK_PITCH,
        MAX_LOOK_PITCH
      );
      this.roll = this.targetRoll = clamp(f.startRoll + (f.endRoll - f.startRoll) * e, MIN_ROLL, MAX_ROLL);
      this.fov = this.targetFov = clamp(f.startFov + (f.endFov - f.startFov) * e, MIN_FOV, MAX_FOV);

      if (t >= 1.0) {
        this._autoBaseYaw = this.lookYaw;
        this._autoBasePitch = this.lookPitch;
        this._autoPanTime = 0.0;
        this._flight = null;
      }
    } else {
      const interacting = this._pointers.size > 0 || this._keys.size > 0;
      if (this._interactionCooldown > 0.0 && !interacting) {
        this._interactionCooldown = Math.max(0.0, this._interactionCooldown - clampedDt);
      }

      if (autoPan && !paused && !interacting && this._interactionCooldown <= 0.0) {
        this._autoPanTime += clampedDt;
        const ramp = clamp(this._autoPanTime / 1.5, 0.0, 1.0);
        this.targetLookYaw =
          this._autoBaseYaw + Math.sin(this._autoPanTime * AUTO_PAN_YAW_FREQ) * AUTO_PAN_YAW_AMP * ramp;
        this.targetLookPitch = clamp(
          this._autoBasePitch +
            Math.sin(this._autoPanTime * AUTO_PAN_PITCH_FREQ) * AUTO_PAN_PITCH_AMP * ramp,
          MIN_LOOK_PITCH,
          MAX_LOOK_PITCH
        );
      }

      if (clampedDt > 0.0) {
        [this.lookYaw, this.velLookYaw] = stepCriticallyDamped(this.lookYaw, this.velLookYaw, this.targetLookYaw, SPRING_OMEGA, clampedDt);
        [this.lookPitch, this.velLookPitch] = stepCriticallyDamped(this.lookPitch, this.velLookPitch, this.targetLookPitch, SPRING_OMEGA, clampedDt);
        this.lookPitch = clamp(this.lookPitch, MIN_LOOK_PITCH, MAX_LOOK_PITCH);
        [this.roll, this.velRoll] = stepCriticallyDamped(this.roll, this.velRoll, this.targetRoll, SPRING_OMEGA, clampedDt);
        this.roll = clamp(this.roll, MIN_ROLL, MAX_ROLL);
        [this.fov, this.velFov] = stepCriticallyDamped(this.fov, this.velFov, this.targetFov, SPRING_OMEGA, clampedDt);
        this.fov = clamp(this.fov, MIN_FOV, MAX_FOV);
      }
    }

    this._recomputeBasis();
  }

  _recomputeBasis() {
    const b = this._basis;
    applyLocalLookTriadInto(b, BRIDGE_R0, BRIDGE_U0, BRIDGE_F0, this.lookYaw, this.lookPitch, this.roll);

    const prev = this._prevSignature;
    const moved =
      !this._hasPrevSignature ||
      Math.abs(b[0] - prev[0]) > 1e-6 || Math.abs(b[1] - prev[1]) > 1e-6 || Math.abs(b[2] - prev[2]) > 1e-6 ||
      Math.abs(b[3] - prev[3]) > 1e-6 || Math.abs(b[4] - prev[4]) > 1e-6 || Math.abs(b[5] - prev[5]) > 1e-6 ||
      Math.abs(b[6] - prev[6]) > 1e-6 || Math.abs(b[7] - prev[7]) > 1e-6 || Math.abs(b[8] - prev[8]) > 1e-6 ||
      Math.abs(this.fov - prev[9]) > 1e-6;
    this._hasPrevSignature = true;
    this._moved = moved;
    if (moved) {
      prev[0] = b[0]; prev[1] = b[1]; prev[2] = b[2];
      prev[3] = b[3]; prev[4] = b[4]; prev[5] = b[5];
      prev[6] = b[6]; prev[7] = b[7]; prev[8] = b[8];
      prev[9] = this.fov;
    }
  }

  getMatrices() {
    const b = this._basis;
    return {
      pos: [0.0, 0.0, 0.0],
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

export { StarflightCamera as CameraController };
