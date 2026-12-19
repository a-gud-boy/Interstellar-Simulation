/**
 * BaseCamera.js — Shared critically damped spring integrators, spherical/local-look
 * orthonormal basis math, cubic flight easing, and input normalization helpers
 * shared across all 9 Interstellar Simulation camera controllers.
 */

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const DEFAULT_SPRING_OMEGA = 13.5;
export const DEFAULT_INTERACTION_COOLDOWN = 2.4;

export function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

export function wrapAngleDelta(delta) {
  let d = (delta + Math.PI) % (2 * Math.PI);
  if (d < 0) d += 2 * Math.PI;
  return d - Math.PI;
}

export function easeOutCubic(t) {
  const u = 1.0 - clamp(t, 0, 1);
  return 1.0 - u * u * u;
}

export function easeInOutCubic(t) {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4.0 * x * x * x : 1.0 - Math.pow(-2.0 * x + 2.0, 3) * 0.5;
}

export function stepCriticallyDamped(current, velocity, target, omega, dt) {
  const diff = current - target;
  const exp = Math.exp(-omega * dt);
  const next = target + (diff + (velocity + omega * diff) * dt) * exp;
  const nextVel = (velocity - omega * (velocity + omega * diff) * dt) * exp;
  if (Math.abs(next - target) < 1e-6 && Math.abs(nextVel) < 1e-6) {
    return [target, 0.0];
  }
  return [next, nextVel];
}

export function isEditableElement(el) {
  if (!el) return false;
  const tag = el.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    el.isContentEditable === true
  );
}

export function normalizeWheelDelta(e) {
  const modeScale = e.deltaMode === 1 ? 18 : e.deltaMode === 2 ? 120 : 1;
  return clamp(e.deltaY * modeScale, -240, 240);
}

/**
 * Applies local lookYaw, lookPitch, and roll around an orthonormal triad (r0, u0, f0),
 * preserving exact right-handedness cross(right, forward) === up without divisions.
 */
/**
 * Zero-allocation critically damped spring step writing [next, nextVel] into `outPair`.
 */
export function stepCriticallyDampedInto(outPair, current, velocity, target, omega, dt) {
  const delta = current - target;
  const temp = (velocity + omega * delta) * dt;
  const exp = Math.exp(-omega * dt);
  outPair[0] = target + (delta + temp) * exp;
  outPair[1] = (velocity - omega * temp) * exp;
  return outPair;
}

/**
 * Zero-allocation local look triad writing column-major mat3 [right, up, forward] into Float32Array(9).
 */
export function applyLocalLookTriadInto(outBasisF32, r0, u0, f0, lookYaw, lookPitch, roll) {
  const cosY = Math.cos(lookYaw);
  const sinY = Math.sin(lookYaw);

  const fYx = cosY * f0[0] + sinY * r0[0];
  const fYy = cosY * f0[1] + sinY * r0[1];
  const fYz = cosY * f0[2] + sinY * r0[2];

  const rYx = cosY * r0[0] - sinY * f0[0];
  const rYy = cosY * r0[1] - sinY * f0[1];
  const rYz = cosY * r0[2] - sinY * f0[2];

  const cosP = Math.cos(lookPitch);
  const sinP = Math.sin(lookPitch);

  const fx = cosP * fYx + sinP * u0[0];
  const fy = cosP * fYy + sinP * u0[1];
  const fz = cosP * fYz + sinP * u0[2];

  const uPx = -sinP * fYx + cosP * u0[0];
  const uPy = -sinP * fYy + cosP * u0[1];
  const uPz = -sinP * fYz + cosP * u0[2];

  const cosR = Math.cos(roll);
  const sinR = Math.sin(roll);

  outBasisF32[0] = cosR * rYx + sinR * uPx;
  outBasisF32[1] = cosR * rYy + sinR * uPy;
  outBasisF32[2] = cosR * rYz + sinR * uPz;
  outBasisF32[3] = -sinR * rYx + cosR * uPx;
  outBasisF32[4] = -sinR * rYy + cosR * uPy;
  outBasisF32[5] = -sinR * rYz + cosR * uPz;
  outBasisF32[6] = fx;
  outBasisF32[7] = fy;
  outBasisF32[8] = fz;
  return outBasisF32;
}

/**
 * Applies local yaw/pitch/roll around an orthonormal camera triad [r0, u0, f0].
 */
export function applyLocalLookTriad(r0, u0, f0, lookYaw, lookPitch, roll) {
  const m = applyLocalLookTriadInto(new Float32Array(9), r0, u0, f0, lookYaw, lookPitch, roll);
  return {
    right: [m[0], m[1], m[2]],
    up: [m[3], m[4], m[5]],
    forward: [m[6], m[7], m[8]],
  };
}

/**
 * Zero-allocation orbital triad writer: fills `outPos3` and column-major `outBasisF32` (9 floats).
 */
export function computeSphericalOrbitBasisInto(outPos3, outBasisF32, azimuth, elevation, roll) {
  const cosEl = Math.cos(elevation);
  const sinEl = Math.sin(elevation);
  const cosAz = Math.cos(azimuth);
  const sinAz = Math.sin(azimuth);

  const uxDir = cosEl * sinAz;
  const uyDir = sinEl;
  const uzDir = cosEl * cosAz;

  const fx = -uxDir;
  const fy = -uyDir;
  const fz = -uzDir;

  let r0x = -fz;
  const r0y = 0.0;
  let r0z = fx;
  const r0Len = Math.hypot(r0x, r0z);
  if (r0Len < 1e-6) {
    r0x = cosAz;
    r0z = -sinAz;
  } else {
    r0x /= r0Len;
    r0z /= r0Len;
  }

  let u0x = r0y * fz - r0z * fy;
  let u0y = r0z * fx - r0x * fz;
  let u0z = r0x * fy - r0y * fx;
  const u0Len = Math.hypot(u0x, u0y, u0z) || 1.0;
  u0x /= u0Len;
  u0y /= u0Len;
  u0z /= u0Len;

  const cosR = Math.cos(roll);
  const sinR = Math.sin(roll);

  outPos3[0] = uxDir;
  outPos3[1] = uyDir;
  outPos3[2] = uzDir;
  outBasisF32[0] = cosR * r0x + sinR * u0x;
  outBasisF32[1] = cosR * r0y + sinR * u0y;
  outBasisF32[2] = cosR * r0z + sinR * u0z;
  outBasisF32[3] = -sinR * r0x + cosR * u0x;
  outBasisF32[4] = -sinR * r0y + cosR * u0y;
  outBasisF32[5] = -sinR * r0z + cosR * u0z;
  outBasisF32[6] = fx;
  outBasisF32[7] = fy;
  outBasisF32[8] = fz;
  return outBasisF32;
}

/**
 * Computes pole-free right-handed orbital triad looking toward the origin at (azimuth, elevation)
 * with Dutch roll applied around forward. Column-major mat3: [right, up, forward].
 */
export function computeSphericalOrbitBasis(azimuth, elevation, roll) {
  const pos = [0, 0, 0];
  const m = computeSphericalOrbitBasisInto(pos, new Float32Array(9), azimuth, elevation, roll);
  return {
    posUnit: pos,
    right: [m[0], m[1], m[2]],
    up: [m[3], m[4], m[5]],
    forward: [m[6], m[7], m[8]],
  };
}

/**
 * Caches canvas CSS dimensions across pointer moves and invalidates on ResizeObserver / window resize
 * to prevent forced synchronous DOM layout reflows inside input handlers.
 */
export function createCanvasRectCache(getCanvas) {
  const cachedRect = { width: 1280, height: 720 };
  let dirty = true;
  let observer = null;
  let observedCanvas = null;

  const invalidate = () => {
    dirty = true;
  };

  const attachObserver = (canvas) => {
    if (observedCanvas === canvas) return;
    if (observer && observedCanvas) {
      try {
        observer.unobserve(observedCanvas);
      } catch (_) {}
    }
    observedCanvas = canvas || null;
    if (canvas && typeof ResizeObserver !== 'undefined') {
      if (!observer) {
        observer = new ResizeObserver(invalidate);
      }
      observer.observe(canvas);
    }
  };

  if (typeof window !== 'undefined') {
    window.addEventListener('resize', invalidate, { passive: true });
  }

  const measure = () => {
    const canvas = typeof getCanvas === 'function' ? getCanvas() : getCanvas;
    attachObserver(canvas);
    if (canvas) {
      const cw = canvas.clientWidth;
      const ch = canvas.clientHeight;
      if (cw > 0 && ch > 0) {
        cachedRect.width = cw;
        cachedRect.height = ch;
      } else {
        const r = canvas.getBoundingClientRect();
        cachedRect.width = r.width || 1280;
        cachedRect.height = r.height || 720;
      }
    } else if (typeof window !== 'undefined') {
      cachedRect.width = window.innerWidth || 1280;
      cachedRect.height = window.innerHeight || 720;
    } else {
      cachedRect.width = 1280;
      cachedRect.height = 720;
    }
    dirty = false;
  };

  return {
    getRect() {
      const canvas = typeof getCanvas === 'function' ? getCanvas() : getCanvas;
      if (canvas !== observedCanvas || dirty || cachedRect.width <= 0 || cachedRect.height <= 0) {
        measure();
      }
      return cachedRect;
    },
    invalidate,
    dispose() {
      if (observer) {
        observer.disconnect();
        observer = null;
      }
      observedCanvas = null;
      if (typeof window !== 'undefined') {
        window.removeEventListener('resize', invalidate);
      }
      dirty = true;
    },
  };
}

export const CAMERA_NAV_KEYS = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'KeyQ',
  'KeyE',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
]);

/**
 * Normalizes `update(dt, autoOrbit)` or `update(dt, { paused, autoOrbit, autoPan })` arguments.
 */
export function normalizeUpdateOptions(dt, autoOrbitOrOpts = true, { maxDt = 0.05, defaultAuto = true } = {}) {
  const clampedDt = clamp(Number.isFinite(dt) ? dt : 0, 0, maxDt);
  let autoOrbit = defaultAuto;
  let paused = false;
  if (typeof autoOrbitOrOpts === 'object' && autoOrbitOrOpts !== null) {
    paused = Boolean(autoOrbitOrOpts.paused);
    if (autoOrbitOrOpts.autoPan !== undefined) {
      autoOrbit = Boolean(autoOrbitOrOpts.autoPan);
    } else if (autoOrbitOrOpts.autoOrbit !== undefined) {
      autoOrbit = Boolean(autoOrbitOrOpts.autoOrbit);
    }
  } else if (typeof autoOrbitOrOpts === 'boolean') {
    autoOrbit = autoOrbitOrOpts;
  }
  return { clampedDt, autoOrbit, paused };
}

/**
 * Zero-allocation Float64Array signature comparator returning true if any value differs by > `eps`.
 */
export function checkSignatureMoved(prevSig, nextValues, hasPrev, eps = 1e-6) {
  let moved = !hasPrev;
  if (!moved) {
    for (let i = 0; i < nextValues.length; i++) {
      if (Math.abs(nextValues[i] - prevSig[i]) > eps) {
        moved = true;
        break;
      }
    }
  }
  if (moved) {
    for (let i = 0; i < nextValues.length; i++) {
      prevSig[i] = nextValues[i];
    }
  }
  return moved;
}

/**
 * Packs right, up, and forward vec3 axes into a column-major Float32Array(9) basis.
 */
export function packBasisToF32(outBasis, right, up, forward) {
  outBasis[0] = right[0];
  outBasis[1] = right[1];
  outBasis[2] = right[2];
  outBasis[3] = up[0];
  outBasis[4] = up[1];
  outBasis[5] = up[2];
  outBasis[6] = forward[0];
  outBasis[7] = forward[1];
  outBasis[8] = forward[2];
  return outBasis;
}

/**
 * Shared pointer, two-finger pinch, wheel, keyboard (WASD/QE/Arrows), dblclick, and blur
 * input controller with safe canvas rebinding and full `dispose()` cleanup.
 */
export function bindCameraInput(cam, options = {}) {
  const {
    allowMiddleButton = false,
    preventMiddleClick = false,
    getDragMode = (e) => (e.button === 2 || e.shiftKey ? 'roll' : 'orbit'),
    getSingleReleaseMode = () => 'orbit',
    onPointerDownSingle = null,
    onPointerMove = null,
    onPinch = null,
    onWheel = null,
    onDblClick = null,
    onInteract = () => cam._markUserInteraction?.(),
    rectCache = null,
  } = options;

  cam._pointers = cam._pointers || new Map();
  cam._pinchPrevDist = null;
  cam._dragMode = null;
  cam._keys = cam._keys || new Set();
  cam._windowBound = false;
  cam._canvasBoundTo = null;
  if (rectCache && !cam._rectCache) {
    cam._rectCache = rectCache;
  }

  const getPinchDistance = () => {
    const pts = Array.from(cam._pointers.values());
    if (pts.length < 2) return null;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  };

  const clearInput = () => {
    cam._keys.clear();
    cam._pointers.clear();
    cam._dragMode = null;
    cam._pinchPrevDist = null;
  };

  const onContextMenu = (e) => {
    e.preventDefault();
  };

  const onAuxClick = (e) => {
    if (e.button === 1) {
      e.preventDefault();
    }
  };

  const onPointerDown = (e) => {
    const okButton =
      e.button === 0 || e.button === 2 || (allowMiddleButton && e.button === 1);
    if (!okButton && e.pointerType === 'mouse') return;
    if (preventMiddleClick && e.button === 1) {
      e.preventDefault();
    }
    cam.canvas?.setPointerCapture?.(e.pointerId);
    cam._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });

    if (cam._pointers.size === 1) {
      const rect = cam._rectCache?.getRect?.() || { width: 1280, height: 720 };
      const customMode = onPointerDownSingle ? onPointerDownSingle(e, rect) : null;
      cam._dragMode = customMode || getDragMode(e);
    } else if (cam._pointers.size === 2) {
      cam._dragMode = 'pinch';
      cam._pinchPrevDist = getPinchDistance();
    }
    onInteract();
  };

  const handlePointerMove = (e) => {
    const prev = cam._pointers.get(e.pointerId);
    if (!prev) return;

    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;

    if (cam._pointers.size >= 2) {
      const dist = getPinchDistance();
      if (cam._pinchPrevDist && dist > 1) {
        if (onPinch) {
          onPinch(cam._pinchPrevDist / dist, cam._pinchPrevDist - dist);
        }
        onInteract();
      }
      cam._pinchPrevDist = dist;
      return;
    }

    const rect = cam._rectCache?.getRect?.() || { width: 1280, height: 720 };
    const handled = onPointerMove ? onPointerMove(dx, dy, cam._dragMode, e, rect) : false;
    if (handled !== false) {
      onInteract();
    }
  };

  const onPointerUp = (e) => {
    cam._pointers.delete(e.pointerId);
    try {
      cam.canvas?.releasePointerCapture?.(e.pointerId);
    } catch {
      // Ignore if capture was already released
    }
    if (cam._pointers.size === 0) {
      cam._dragMode = null;
      cam._pinchPrevDist = null;
    } else if (cam._pointers.size === 1) {
      cam._dragMode = getSingleReleaseMode();
      cam._pinchPrevDist = null;
    }
  };

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = normalizeWheelDelta(e);
    if (onWheel) {
      onWheel(delta, e);
    }
    onInteract();
  };

  const handleDblClick = (e) => {
    e.preventDefault();
    if (onDblClick) {
      onDblClick(e);
    } else if (cam.onResetRequest) {
      cam.onResetRequest();
    }
  };

  const onKeyDown = (e) => {
    const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
    if (e.ctrlKey || e.metaKey || e.altKey || isEditableElement(activeEl)) return;
    if (CAMERA_NAV_KEYS.has(e.code)) {
      cam._keys.add(e.code);
      onInteract();
    }
  };

  const onKeyUp = (e) => {
    cam._keys.delete(e.code);
  };

  cam._onPointerMove = handlePointerMove;
  cam._onPointerDown = onPointerDown;
  cam._onPointerUp = onPointerUp;
  cam._onWheel = handleWheel;
  cam._onDblClick = handleDblClick;
  cam._onKeyDown = onKeyDown;
  cam._onKeyUp = onKeyUp;
  cam._onBlur = clearInput;
  cam._onContextMenu = onContextMenu;
  if (preventMiddleClick) cam._onAuxClick = onAuxClick;

  const bindCanvas = (targetCanvas) => {
    if (!targetCanvas || cam._canvasBoundTo === targetCanvas) return;
    targetCanvas.addEventListener('contextmenu', onContextMenu);
    if (preventMiddleClick) targetCanvas.addEventListener('auxclick', onAuxClick);
    targetCanvas.addEventListener('pointerdown', onPointerDown);
    targetCanvas.addEventListener('wheel', handleWheel, { passive: false });
    targetCanvas.addEventListener('dblclick', handleDblClick);
    cam._canvasBoundTo = targetCanvas;
  };

  const unbindCanvas = (targetCanvas) => {
    if (!targetCanvas || cam._canvasBoundTo !== targetCanvas) return;
    targetCanvas.removeEventListener('contextmenu', onContextMenu);
    if (preventMiddleClick) targetCanvas.removeEventListener('auxclick', onAuxClick);
    targetCanvas.removeEventListener('pointerdown', onPointerDown);
    targetCanvas.removeEventListener('wheel', handleWheel);
    targetCanvas.removeEventListener('dblclick', handleDblClick);
    cam._canvasBoundTo = null;
  };

  const attach = (targetCanvas = cam.canvas) => {
    if (!cam._windowBound && typeof window !== 'undefined') {
      window.addEventListener('pointermove', handlePointerMove);
      window.addEventListener('pointerup', onPointerUp);
      window.addEventListener('pointercancel', onPointerUp);
      window.addEventListener('keydown', onKeyDown);
      window.addEventListener('keyup', onKeyUp);
      window.addEventListener('blur', clearInput);
      cam._windowBound = true;
    }
    if (targetCanvas) {
      if (cam._canvasBoundTo && cam._canvasBoundTo !== targetCanvas) {
        unbindCanvas(cam._canvasBoundTo);
      }
      cam.canvas = targetCanvas;
      bindCanvas(targetCanvas);
    }
  };

  const detach = () => {
    if (cam._canvasBoundTo) {
      unbindCanvas(cam._canvasBoundTo);
    }
    if (cam._windowBound && typeof window !== 'undefined') {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerUp);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', clearInput);
      cam._windowBound = false;
    }
    clearInput();
  };

  const setCanvas = (newCanvas) => {
    if (cam._canvasBoundTo && cam._canvasBoundTo !== newCanvas) {
      unbindCanvas(cam._canvasBoundTo);
    }
    cam._pointers.clear();
    cam._dragMode = null;
    cam._pinchPrevDist = null;
    cam.canvas = newCanvas || null;
    if (cam.canvas) {
      attach(cam.canvas);
    }
    cam._rectCache?.invalidate();
    cam._moved = true;
  };

  const dispose = () => {
    cam._rectCache?.dispose?.();
    detach();
  };

  return { attach, detach, setCanvas, clearInput, getPinchDistance, dispose };
}

/**
 * Reusable critically-damped spherical orbit camera base class used by
 * blackhole, binary, tde, and lens-cluster controllers.
 */
export class SphericalOrbitCamera {
  constructor(canvas, initialCamera = {}, callbacks = {}, config = {}) {
    const {
      minRadius = 2.8,
      maxRadius = 70.0,
      minElevationDeg = -85.0,
      maxElevationDeg = 85.0,
      minRollDeg = -90.0,
      maxRollDeg = 90.0,
      minFovDeg = 22.0,
      maxFovDeg = 85.0,
      defaults = {},
      springOmega = DEFAULT_SPRING_OMEGA,
      autoOrbitSpeed = 0.042,
      autoBreathAmp = 0.010,
      autoBreathFreq = 0.22,
      interactionCooldown = DEFAULT_INTERACTION_COOLDOWN,
      dragAzScale = 3.1,
      dragElScale = 2.4,
      dragRollScale = 2.2,
      wheelScale = 0.00115,
      keyOrbitRate = 0.85,
      keyElevRate = 0.65,
      keyZoomRate = 0.72,
      keyRollRate = 0.75,
      maxDt = 0.05,
      defaultAutoOrbit = true,
      rectCache = null,
      autoAttach = true,
      inputOptions = {},
    } = config;

    this._cfg = {
      minRadius,
      maxRadius,
      minLogRadius: Math.log(minRadius),
      maxLogRadius: Math.log(maxRadius),
      minElevation: minElevationDeg * DEG2RAD,
      maxElevation: maxElevationDeg * DEG2RAD,
      minRoll: minRollDeg * DEG2RAD,
      maxRoll: maxRollDeg * DEG2RAD,
      minFov: minFovDeg * DEG2RAD,
      maxFov: maxFovDeg * DEG2RAD,
      springOmega,
      autoOrbitSpeed,
      autoBreathAmp,
      autoBreathFreq,
      interactionCooldown,
      dragAzScale,
      dragElScale,
      dragRollScale,
      wheelScale,
      keyOrbitRate,
      keyElevRate,
      keyZoomRate,
      keyRollRate,
      maxDt,
      defaultAutoOrbit,
    };

    this.canvas = canvas;
    this.onResetRequest = callbacks.onResetRequest || null;
    this.onUserInteract = callbacks.onUserInteract || null;

    const c = this._cfg;
    const r0 = clamp(initialCamera.radius ?? defaults.radius ?? 25.0, c.minRadius, c.maxRadius);
    const el0 = clamp(
      (initialCamera.elevationDeg ?? defaults.elevationDeg ?? 10.0) * DEG2RAD,
      c.minElevation,
      c.maxElevation
    );
    const az0 = (initialCamera.azimuthDeg ?? defaults.azimuthDeg ?? 0.0) * DEG2RAD;
    const roll0 = clamp(
      (initialCamera.rollDeg ?? defaults.rollDeg ?? -4.0) * DEG2RAD,
      c.minRoll,
      c.maxRoll
    );
    const fov0 = clamp(
      (initialCamera.fovDeg ?? defaults.fovDeg ?? 46.0) * DEG2RAD,
      c.minFov,
      c.maxFov
    );

    this.logRadius = Math.log(r0);
    this.elevation = el0;
    this.azimuth = az0;
    this.roll = roll0;
    this.fov = fov0;

    this.targetLogRadius = this.logRadius;
    this.targetElevation = el0;
    this.targetAzimuth = az0;
    this.targetRoll = roll0;
    this.targetFov = fov0;

    this.velLogRadius = 0;
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velRoll = 0;
    this.velFov = 0;

    this._flight = null;
    this._autoOrbitTime = 0;
    this._autoBaseElevation = el0;
    this._interactionCooldown = 0;

    this._pos = [0, 0, r0];
    this._posUnit = [0, 0, 1];
    this._basis = new Float32Array(9);
    this._moved = true;
    this._hasPrevSignature = false;
    this._prevSignature = new Float64Array(10);
    this._rectCache = rectCache || createCanvasRectCache(() => this.canvas);

    this._input = bindCameraInput(this, {
      getDragMode: (e) =>
        this._getDragMode ? this._getDragMode(e) : (e.button === 2 || e.shiftKey ? 'roll' : 'orbit'),
      onPointerDownSingle: (e, rect) =>
        this._onPointerDownSingle ? this._onPointerDownSingle(e, rect) : null,
      onPinch: (ratio) => {
        this.targetLogRadius = clamp(
          this.targetLogRadius + Math.log(ratio),
          c.minLogRadius,
          c.maxLogRadius
        );
      },
      onPointerMove: (dx, dy, dragMode, e, rect) => {
        if (this._onPointerMoveCustom && this._onPointerMoveCustom(dx, dy, dragMode, e, rect)) {
          return;
        }
        const scale = 1.0 / Math.max(Math.min(rect.width, rect.height), 320);
        if (dragMode === 'roll' || (dragMode === 'orbit' && e.shiftKey)) {
          this.targetRoll = clamp(this.targetRoll + dx * scale * c.dragRollScale, c.minRoll, c.maxRoll);
        } else {
          this.targetAzimuth -= dx * scale * c.dragAzScale;
          this.targetElevation = clamp(
            this.targetElevation + dy * scale * c.dragElScale,
            c.minElevation,
            c.maxElevation
          );
        }
      },
      onWheel: (delta) => {
        this.targetLogRadius = clamp(
          this.targetLogRadius + delta * c.wheelScale,
          c.minLogRadius,
          c.maxLogRadius
        );
      },
      ...inputOptions,
    });

    this._recomputeBasis();
    if (autoAttach) {
      this._input.attach(this.canvas);
    }
  }

  get radius() {
    return Math.exp(this.logRadius);
  }

  getState() {
    return {
      radius: this.radius,
      elevationDeg: this.elevation * RAD2DEG,
      azimuthDeg: this.azimuth * RAD2DEG,
      rollDeg: this.roll * RAD2DEG,
      fovDeg: this.fov * RAD2DEG,
    };
  }

  setState(patch = {}) {
    this.flyTo(patch, 0);
    return this.getState();
  }

  setImmediate(camPatch = {}) {
    this.flyTo(camPatch, 0);
  }

  applyPreset(camPreset = {}, duration = 1.0) {
    this.flyTo(camPreset, duration);
  }

  flyTo(camPreset = {}, duration = 1.2) {
    const c = this._cfg;
    const destRadius = clamp(camPreset.radius ?? this.radius, c.minRadius, c.maxRadius);
    const destLogRadius = Math.log(destRadius);
    const destEl = clamp(
      (camPreset.elevationDeg ?? this.elevation * RAD2DEG) * DEG2RAD,
      c.minElevation,
      c.maxElevation
    );
    const destAzRaw = (camPreset.azimuthDeg ?? this.azimuth * RAD2DEG) * DEG2RAD;
    const destAz = this.azimuth + wrapAngleDelta(destAzRaw - this.azimuth);
    const destRoll = clamp(
      (camPreset.rollDeg ?? this.roll * RAD2DEG) * DEG2RAD,
      c.minRoll,
      c.maxRoll
    );
    const destFov = clamp(
      (camPreset.fovDeg ?? this.fov * RAD2DEG) * DEG2RAD,
      c.minFov,
      c.maxFov
    );

    if (!duration || duration <= 0) {
      this._flight = null;
      this.logRadius = this.targetLogRadius = destLogRadius;
      this.elevation = this.targetElevation = destEl;
      this.azimuth = this.targetAzimuth = destAzRaw;
      this.roll = this.targetRoll = destRoll;
      this.fov = this.targetFov = destFov;
      this.velLogRadius = 0;
      this.velElevation = 0;
      this.velAzimuth = 0;
      this.velRoll = 0;
      this.velFov = 0;
      this._autoBaseElevation = destEl;
      this._autoOrbitTime = 0;
      this._interactionCooldown = 0;
      this._recomputeBasis();
      this._moved = true;
      return;
    }

    this._flight = {
      elapsed: 0,
      duration,
      startLogRadius: this.logRadius,
      startElevation: this.elevation,
      startAzimuth: this.azimuth,
      startRoll: this.roll,
      startFov: this.fov,
      endLogRadius: destLogRadius,
      endElevation: destEl,
      endAzimuth: destAz,
      endRoll: destRoll,
      endFov: destFov,
    };
    this.velLogRadius = 0;
    this.velElevation = 0;
    this.velAzimuth = 0;
    this.velRoll = 0;
    this.velFov = 0;
    this._interactionCooldown = 0;
  }

  _cancelFlight() {
    if (this._flight) {
      this._flight = null;
      this.targetLogRadius = this.logRadius;
      this.targetElevation = this.elevation;
      this.targetAzimuth = this.azimuth;
      this.targetRoll = this.roll;
      this.targetFov = this.fov;
    }
  }

  _markUserInteraction() {
    this._cancelFlight();
    this._interactionCooldown = this._cfg.interactionCooldown;
    this._autoBaseElevation = this.targetElevation;
    this._autoOrbitTime = 0;
    if (this.onUserInteract) {
      this.onUserInteract();
    }
  }

  setCanvas(newCanvas) {
    this._input.setCanvas(newCanvas);
  }

  hasMotion() {
    return (
      Boolean(this._flight) ||
      this._keys.size > 0 ||
      this._pointers.size > 0 ||
      Math.abs(this.velLogRadius) > 1e-5 ||
      Math.abs(this.velElevation) > 1e-5 ||
      Math.abs(this.velAzimuth) > 1e-5 ||
      Math.abs(this.velRoll) > 1e-5 ||
      Math.abs(this.velFov) > 1e-5
    );
  }

  update(dt, autoOrbitOrOpts = undefined) {
    const c = this._cfg;
    const opts = autoOrbitOrOpts === undefined ? { autoOrbit: c.defaultAutoOrbit } : autoOrbitOrOpts;
    const { clampedDt, autoOrbit, paused } = normalizeUpdateOptions(dt, opts, {
      maxDt: c.maxDt,
      defaultAuto: c.defaultAutoOrbit,
    });

    if (this._keys.size > 0) {
      const orbitRate = c.keyOrbitRate * clampedDt;
      const elevRate = c.keyElevRate * clampedDt;
      const zoomRate = c.keyZoomRate * clampedDt;
      const rollRate = c.keyRollRate * clampedDt;

      if (this._keys.has('KeyA') || this._keys.has('ArrowLeft')) this.targetAzimuth -= orbitRate;
      if (this._keys.has('KeyD') || this._keys.has('ArrowRight')) this.targetAzimuth += orbitRate;
      if (this._keys.has('ArrowUp')) {
        this.targetElevation = clamp(this.targetElevation + elevRate, c.minElevation, c.maxElevation);
      }
      if (this._keys.has('ArrowDown')) {
        this.targetElevation = clamp(this.targetElevation - elevRate, c.minElevation, c.maxElevation);
      }
      if (this._keys.has('KeyW')) {
        this.targetLogRadius = clamp(this.targetLogRadius - zoomRate, c.minLogRadius, c.maxLogRadius);
      }
      if (this._keys.has('KeyS')) {
        this.targetLogRadius = clamp(this.targetLogRadius + zoomRate, c.minLogRadius, c.maxLogRadius);
      }
      if (this._keys.has('KeyQ')) {
        this.targetRoll = clamp(this.targetRoll - rollRate, c.minRoll, c.maxRoll);
      }
      if (this._keys.has('KeyE')) {
        this.targetRoll = clamp(this.targetRoll + rollRate, c.minRoll, c.maxRoll);
      }
      this._interactionCooldown = c.interactionCooldown;
      this._autoBaseElevation = this.targetElevation;
    }

    if (this._flight) {
      const f = this._flight;
      f.elapsed += clampedDt;
      const t = clamp(f.elapsed / Math.max(f.duration, 1e-4), 0, 1);
      const e = easeOutCubic(t);
      this.logRadius = this.targetLogRadius = f.startLogRadius + (f.endLogRadius - f.startLogRadius) * e;
      this.elevation = this.targetElevation = f.startElevation + (f.endElevation - f.startElevation) * e;
      this.azimuth = this.targetAzimuth = f.startAzimuth + (f.endAzimuth - f.startAzimuth) * e;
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
        this.targetAzimuth += c.autoOrbitSpeed * ramp * clampedDt;
        this.targetElevation = clamp(
          this._autoBaseElevation +
            Math.sin(this._autoOrbitTime * c.autoBreathFreq) * c.autoBreathAmp * ramp,
          c.minElevation,
          c.maxElevation
        );
      }
      if (clampedDt > 0) {
        [this.logRadius, this.velLogRadius] = stepCriticallyDamped(this.logRadius, this.velLogRadius, this.targetLogRadius, c.springOmega, clampedDt);
        [this.elevation, this.velElevation] = stepCriticallyDamped(this.elevation, this.velElevation, this.targetElevation, c.springOmega, clampedDt);
        [this.azimuth, this.velAzimuth] = stepCriticallyDamped(this.azimuth, this.velAzimuth, this.targetAzimuth, c.springOmega, clampedDt);
        [this.roll, this.velRoll] = stepCriticallyDamped(this.roll, this.velRoll, this.targetRoll, c.springOmega, clampedDt);
        [this.fov, this.velFov] = stepCriticallyDamped(this.fov, this.velFov, this.targetFov, c.springOmega, clampedDt);
      }
    }

    this._recomputeBasis();
    return this._moved;
  }

  _recomputeBasis() {
    const r = Math.exp(this.logRadius);
    const b = this._basis;
    computeSphericalOrbitBasisInto(this._posUnit, b, this.azimuth, this.elevation, this.roll);
    const px = r * this._posUnit[0];
    const py = r * this._posUnit[1];
    const pz = r * this._posUnit[2];
    this._pos[0] = px;
    this._pos[1] = py;
    this._pos[2] = pz;

    const prev = this._prevSignature;
    const moved =
      !this._hasPrevSignature ||
      Math.abs(px - prev[0]) > 1e-6 ||
      Math.abs(py - prev[1]) > 1e-6 ||
      Math.abs(pz - prev[2]) > 1e-6 ||
      Math.abs(b[0] - prev[3]) > 1e-6 ||
      Math.abs(b[1] - prev[4]) > 1e-6 ||
      Math.abs(b[2] - prev[5]) > 1e-6 ||
      Math.abs(b[3] - prev[6]) > 1e-6 ||
      Math.abs(b[4] - prev[7]) > 1e-6 ||
      Math.abs(b[5] - prev[8]) > 1e-6 ||
      Math.abs(this.fov - prev[9]) > 1e-6;
    this._hasPrevSignature = true;
    this._moved = moved;
    if (moved) {
      prev[0] = px; prev[1] = py; prev[2] = pz;
      prev[3] = b[0]; prev[4] = b[1]; prev[5] = b[2];
      prev[6] = b[3]; prev[7] = b[4]; prev[8] = b[5];
      prev[9] = this.fov;
    }
  }

  getCameraMatrices() {
    return {
      pos: [this._pos[0], this._pos[1], this._pos[2]],
      basis: this._basis,
      fovY: this.fov,
      moved: this._moved,
    };
  }

  getMatrices() {
    const b = this._basis;
    const moved = this._moved;
    this._moved = false;
    return {
      pos: [...this._pos],
      right: [b[0], b[1], b[2]],
      up: [b[3], b[4], b[5]],
      forward: [b[6], b[7], b[8]],
      basis: this._basis,
      fovY: this.fov,
      moved,
    };
  }

  dispose() {
    this._input.dispose();
  }
}
