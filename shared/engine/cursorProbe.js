/**
 * cursorProbe.js — Reusable 64-byte WebGPU Scientific Cursor Probe with
 * non-stalling 2-slot MAP_READ staging ring (modeled on gpuProfiler.js).
 *
 * Canonical @group(1) contract for probe-enabled simulators:
 *   @group(1) @binding(0) var<uniform> uProbeReq: vec4f; // xy=pixel, z=enabled(0/1), w=frameIndex
 *   @group(1) @binding(1) var<storage, read_write> uProbeOut: CursorProbeData; // 64 bytes
 */

export const CURSOR_PROBE_BYTES = 64;
export const CURSOR_PROBE_REQ_BYTES = 16;

const RING_LEN = 2;

function createEmptyReading() {
  return {
    enabled: false,
    active: false,
    valid: false,
    pixelX: 0,
    pixelY: 0,
    metrics0: [0, 0, 0, 0],
    metrics1: [0, 0, 0, 0],
    worldHit: [0, 0, 0, 0],
    frameIndex: 0,
  };
}

/**
 * Creates a WebGPU CursorProbe controller (or safe headless stub when `device` is null).
 * @param {GPUDevice | null} device
 */
export function createCursorProbe(device) {
  let enabled = false;
  let active = false;
  let nx = 0.5;
  let ny = 0.5;
  let lastPx = -1;
  let lastPy = -1;
  let dirty = false;
  let disposed = false;
  let activeSlot = null;

  const latest = createEmptyReading();
  const reqF32 = new Float32Array(4);
  let lastReqEnabled = false;
  let lastReqZeroed = true;

  let reqBuf = null;
  let outBuf = null;
  let bindGroupLayout = null;
  let bindGroup = null;
  const ring = [];

  if (device) {
    reqBuf = device.createBuffer({
      label: 'cursor-probe-req',
      size: CURSOR_PROBE_REQ_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    outBuf = device.createBuffer({
      label: 'cursor-probe-out',
      size: CURSOR_PROBE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(reqBuf, 0, reqF32);
    device.queue.writeBuffer(outBuf, 0, new Float32Array(16));

    bindGroupLayout = device.createBindGroupLayout({
      label: 'cursor-probe-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
      ],
    });
    bindGroup = device.createBindGroup({
      label: 'cursor-probe-bg',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: reqBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });

    for (let i = 0; i < RING_LEN; i++) {
      ring.push({
        buffer: device.createBuffer({
          label: `cursor-probe-stage-${i}`,
          size: CURSOR_PROBE_BYTES,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
        inFlight: false,
      });
    }
  }

  return {
    get bindGroupLayout() {
      return bindGroupLayout;
    },
    get bindGroup() {
      return bindGroup;
    },
    get enabled() {
      return enabled;
    },
    setEnabled(next) {
      const nextBool = Boolean(next);
      if (enabled === nextBool) return enabled;
      enabled = nextBool;
      latest.enabled = enabled;
      if (enabled) {
        dirty = true;
      } else {
        active = false;
        latest.active = false;
        dirty = false;
      }
      return enabled;
    },
    setCursorNormalized(nextNx, nextNy, isActive = true) {
      const clampedX = Number.isFinite(nextNx) ? Math.min(1, Math.max(0, nextNx)) : 0.5;
      const clampedY = Number.isFinite(nextNy) ? Math.min(1, Math.max(0, nextNy)) : 0.5;
      const nextActive = Boolean(isActive);
      const changed =
        Math.abs(clampedX - nx) > 1e-5 ||
        Math.abs(clampedY - ny) > 1e-5 ||
        (nextActive && !active);
      nx = clampedX;
      ny = clampedY;
      active = nextActive;
      latest.active = active;
      if (enabled && active && changed) {
        dirty = true;
      }
    },
    isDirty() {
      return dirty;
    },
    hasActiveTarget() {
      return enabled && active;
    },
    prepareFrame(width, height, frameIndex = 0, { forceDisable = false } = {}) {
      if (disposed || !device || !reqBuf) return;
      const w = Math.max(1, width | 0);
      const h = Math.max(1, height | 0);
      const px = Math.min(Math.max(0, Math.floor(nx * w)), w - 1);
      const py = Math.min(Math.max(0, Math.floor(ny * h)), h - 1);
      if (px !== lastPx || py !== lastPy) {
        lastPx = px;
        lastPy = py;
        if (enabled && active) {
          dirty = true;
        }
      }
      const isActive = enabled && active && !forceDisable;
      if (!isActive && lastReqZeroed && !lastReqEnabled) {
        return;
      }
      reqF32[0] = px;
      reqF32[1] = py;
      reqF32[2] = isActive ? 1.0 : 0.0;
      reqF32[3] = Number(frameIndex) || 0;
      lastReqEnabled = isActive;
      lastReqZeroed = !isActive;
      device.queue.writeBuffer(reqBuf, 0, reqF32);
    },
    encodeReadback(encoder) {
      activeSlot = null;
      if (disposed || !enabled || !active || !outBuf || !encoder) return;
      const slot = ring.find((s) => !s.inFlight);
      if (!slot) return;
      encoder.copyBufferToBuffer(outBuf, 0, slot.buffer, 0, CURSOR_PROBE_BYTES);
      slot.inFlight = true;
      activeSlot = slot;
      dirty = false;
    },
    afterSubmit() {
      const slot = activeSlot;
      activeSlot = null;
      if (!slot || disposed) return;
      slot.buffer
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (disposed) {
            try {
              slot.buffer.unmap();
            } catch {
              // Ignore unmap on disposed device
            }
            slot.inFlight = false;
            return;
          }
          try {
            const view = new Float32Array(slot.buffer.getMappedRange());
            latest.enabled = enabled;
            latest.active = active;
            latest.metrics0[0] = view[0];
            latest.metrics0[1] = view[1];
            latest.metrics0[2] = view[2];
            latest.metrics0[3] = view[3];
            latest.metrics1[0] = view[4];
            latest.metrics1[1] = view[5];
            latest.metrics1[2] = view[6];
            latest.metrics1[3] = view[7];
            latest.worldHit[0] = view[8];
            latest.worldHit[1] = view[9];
            latest.worldHit[2] = view[10];
            latest.worldHit[3] = view[11];
            latest.pixelX = view[12];
            latest.pixelY = view[13];
            latest.valid = view[14] > 0.5;
            latest.frameIndex = view[15];
          } finally {
            try {
              slot.buffer.unmap();
            } catch {
              // Ignore unmap error
            }
            slot.inFlight = false;
          }
        })
        .catch(() => {
          slot.inFlight = false;
        });
    },
    getReading() {
      return {
        enabled,
        active,
        valid: latest.valid,
        pixelX: latest.pixelX,
        pixelY: latest.pixelY,
        metrics0: [...latest.metrics0],
        metrics1: [...latest.metrics1],
        worldHit: [...latest.worldHit],
        frameIndex: latest.frameIndex,
      };
    },
    dispose() {
      disposed = true;
      activeSlot = null;
      try {
        reqBuf?.destroy?.();
      } catch {
        // Ignore teardown errors
      }
      try {
        outBuf?.destroy?.();
      } catch {
        // Ignore teardown errors
      }
      for (const slot of ring) {
        try {
          slot.buffer.destroy();
        } catch {
          // Ignore teardown errors
        }
      }
    },
  };
}
