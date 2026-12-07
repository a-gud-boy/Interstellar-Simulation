/**
 * gpuProfiler.js — Live non-stalling WebGPU Pass Profiler (`timestamp-query`)
 * with graceful CPU frame-time fallback when hardware timestamp queries are absent.
 */

const PASS_KEYS = ['raymarch', 'taa', 'bloom', 'composite'];
const HISTORY_LEN = 60;

function createRollingHistory() {
  return {
    raymarch: 0,
    taa: 0,
    bloom: 0,
    composite: 0,
    total: 0,
    cpuMs: 0,
    history: new Float32Array(HISTORY_LEN),
    historyCount: 0,
    historyCursor: 0,
  };
}

function pushSample(metrics, { raymarch = 0, taa = 0, bloom = 0, composite = 0, cpuMs = 0 }) {
  const total = raymarch + taa + bloom + composite;
  const alpha = metrics.historyCount === 0 ? 1.0 : 0.18;
  metrics.raymarch += (raymarch - metrics.raymarch) * alpha;
  metrics.taa += (taa - metrics.taa) * alpha;
  metrics.bloom += (bloom - metrics.bloom) * alpha;
  metrics.composite += (composite - metrics.composite) * alpha;
  metrics.total += (total - metrics.total) * alpha;
  metrics.cpuMs += (cpuMs - metrics.cpuMs) * alpha;

  const val = metrics.hardwareSupported ? total : cpuMs;
  metrics.history[metrics.historyCursor] = val;
  metrics.historyCursor = (metrics.historyCursor + 1) % HISTORY_LEN;
  if (metrics.historyCount < HISTORY_LEN) metrics.historyCount++;
}

export function extractOrderedHistory(metrics) {
  const n = metrics.historyCount || 0;
  const out = new Array(n);
  const start = n < HISTORY_LEN ? 0 : metrics.historyCursor;
  for (let i = 0; i < n; i++) {
    out[i] = metrics.history[(start + i) % HISTORY_LEN];
  }
  return out;
}

/**
 * Non-blocking WebGPU GPU pass profiler using `timestamp-query` and a 3-slot MAP_READ ring.
 */
export function createPassProfiler(device) {
  const MAX_SLOTS = 64; // Up to 32 render passes (begin+end) per frame
  const RING_LEN = 3;
  const hardwareSupported = Boolean(device?.features?.has?.('timestamp-query'));

  const state = {
    backend: 'webgpu',
    enabled: false,
    disposed: false,
    hardwareSupported,
    ...createRollingHistory(),
    querySet: null,
    resolveBuffer: null,
    ring: [],
    passRecords: [],
    nextQueryIdx: 0,
    cpuStartMs: 0,
    activeSlot: null,
  };

  if (hardwareSupported) {
    state.querySet = device.createQuerySet({
      label: 'gpu-profiler-qs',
      type: 'timestamp',
      count: MAX_SLOTS,
    });
    state.resolveBuffer = device.createBuffer({
      label: 'gpu-profiler-resolve',
      size: MAX_SLOTS * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    for (let i = 0; i < RING_LEN; i++) {
      state.ring.push({
        buffer: device.createBuffer({
          label: `gpu-profiler-stage-${i}`,
          size: MAX_SLOTS * 8,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
        inFlight: false,
        passes: [],
        cpuMs: 0,
      });
    }
  }

  return {
    backend: 'webgpu',
    get enabled() {
      return state.enabled;
    },
    get hardwareSupported() {
      return state.hardwareSupported;
    },
    setEnabled(next) {
      state.enabled = Boolean(next);
    },
    beginFrame() {
      if (state.disposed) return;
      state.cpuStartMs = performance.now();
      state.passRecords = [];
      state.nextQueryIdx = 0;
      state.activeSlot = null;
    },
    timestampWritesFor(category) {
      if (!state.enabled || state.disposed || !hardwareSupported || !state.querySet) {
        return undefined;
      }
      if (state.nextQueryIdx + 2 > MAX_SLOTS) {
        return undefined;
      }
      const beginIdx = state.nextQueryIdx;
      const endIdx = state.nextQueryIdx + 1;
      state.nextQueryIdx += 2;
      const cat = PASS_KEYS.includes(category) ? category : 'raymarch';
      state.passRecords.push({ category: cat, beginIdx, endIdx });
      return {
        querySet: state.querySet,
        beginningOfPassWriteIndex: beginIdx,
        endOfPassWriteIndex: endIdx,
      };
    },
    computeTimestampWritesFor(category) {
      return this.timestampWritesFor(category);
    },
    endFrame(encoder) {
      if (!state.enabled || state.disposed) return;
      const frameCpu = Math.max(0, performance.now() - state.cpuStartMs);
      if (!hardwareSupported || !encoder || state.passRecords.length === 0) {
        pushSample(state, { cpuMs: frameCpu });
        return;
      }
      const slot = state.ring.find((s) => !s.inFlight);
      if (!slot) {
        // Staging ring saturated: skip copy rather than blocking
        return;
      }
      const count = state.nextQueryIdx;
      encoder.resolveQuerySet(state.querySet, 0, count, state.resolveBuffer, 0);
      encoder.copyBufferToBuffer(state.resolveBuffer, 0, slot.buffer, 0, count * 8);
      slot.passes = state.passRecords.slice();
      slot.cpuMs = frameCpu;
      slot.inFlight = true;
      state.activeSlot = slot;
    },
    afterSubmit() {
      const slot = state.activeSlot;
      state.activeSlot = null;
      if (!slot || state.disposed) return;
      const passes = slot.passes;
      const cpuMs = slot.cpuMs;
      slot.buffer
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (state.disposed) {
            try {
              slot.buffer.unmap();
            } catch {
              // Ignore unmap on disposed device
            }
            slot.inFlight = false;
            return;
          }
          try {
            const view = new BigUint64Array(slot.buffer.getMappedRange());
            const sums = { raymarch: 0, taa: 0, bloom: 0, composite: 0 };
            for (const p of passes) {
              const t0 = view[p.beginIdx];
              const t1 = view[p.endIdx];
              if (t1 >= t0) {
                const ms = Number(t1 - t0) * 1e-6;
                if (ms < 500.0 && p.category in sums) {
                  sums[p.category] += ms;
                }
              }
            }
            pushSample(state, { ...sums, cpuMs });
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
    getMetrics() {
      return {
        backend: 'webgpu',
        enabled: state.enabled,
        hardwareSupported: state.hardwareSupported,
        raymarchMs: Number(state.raymarch.toFixed(3)),
        taaMs: Number(state.taa.toFixed(3)),
        bloomMs: Number(state.bloom.toFixed(3)),
        compositeMs: Number(state.composite.toFixed(3)),
        totalMs: Number((state.hardwareSupported ? state.total : state.cpuMs).toFixed(3)),
        cpuMs: Number(state.cpuMs.toFixed(3)),
        history: extractOrderedHistory(state),
      };
    },
    dispose() {
      state.disposed = true;
      state.activeSlot = null;
      try {
        state.querySet?.destroy?.();
      } catch {
        // Ignore teardown errors
      }
      try {
        state.resolveBuffer?.destroy?.();
      } catch {
        // Ignore teardown errors
      }
      for (const slot of state.ring) {
        try {
          slot.buffer.destroy();
        } catch {
          // Ignore teardown errors
        }
      }
    },
  };
}
