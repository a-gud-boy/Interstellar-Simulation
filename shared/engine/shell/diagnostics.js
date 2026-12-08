/**
 * diagnostics.js — WebGPU failure diagnostics, O(1) ring-buffer FPS tracker,
 * and structured diagnostics snapshot builder for SimAppShell.
 */

export function buildWebGPUErrorDiagnostic(err, { isDeviceLost = false, lostReason = '' } = {}) {
  const rawDetail = String(err?.message || err || '').trim();
  const explicitCode = err?.code || '';

  if (isDeviceLost) {
    return {
      code: 'DEVICE_LOST',
      title: 'WebGPU Device Lost',
      summary: `The GPU device was interrupted (${lostReason || 'unknown reason'}). Reload to re-initialize the simulation.`,
      hints: [
        'Reload the page to acquire a fresh WebGPU device.',
        'On Linux Wayland + NVIDIA laptops, launch via ./launch.sh (uses X11 Chrome Vulkan or Firefox WebGPU readback).',
        'If GPU resets persist, try the Native Rust Desktop app (./launch.sh --desktop) for direct Vulkan/Metal/DX12 rendering.',
      ],
      detail: rawDetail || `device.lost (${lostReason || 'unknown'})`,
    };
  }

  if (explicitCode === 'NO_ADAPTER' || (!explicitCode && /adapter/i.test(rawDetail))) {
    return {
      code: 'NO_ADAPTER',
      title: 'No Compatible WebGPU Adapter',
      summary:
        'Your browser exposes WebGPU, but no compatible hardware GPU adapter could be acquired.',
      hints: [
        'Ensure hardware acceleration is enabled in browser settings and GPU/Vulkan drivers are installed.',
        'On Linux NVIDIA/AMD systems, launch via ./launch.sh to configure Vulkan ICD & PRIME offload.',
        'Alternatively, run the Native Rust Desktop app (./launch.sh --desktop) for direct hardware access.',
      ],
      detail: rawDetail || 'navigator.gpu.requestAdapter() returned null.',
    };
  }

  if (
    explicitCode === 'NO_NAVIGATOR_GPU' ||
    (!explicitCode && (typeof navigator === 'undefined' || !navigator.gpu))
  ) {
    return {
      code: 'NO_NAVIGATOR_GPU',
      title: 'WebGPU Required',
      summary:
        'This relativistic ray-tracer requires WebGPU, which is not enabled or supported in this browser.',
      hints: [
        'Open in a WebGPU-capable browser: Chrome 113+, Edge 113+, Safari 26+, or Firefox with WebGPU enabled.',
        'On Linux Chrome, launch via ./launch.sh or enable chrome://flags/#enable-unsafe-webgpu with Vulkan drivers.',
        'Or run the Native Rust Desktop app (./launch.sh --desktop) for direct Vulkan/Metal/DX12 rendering without browser limits.',
      ],
      detail: rawDetail || 'navigator.gpu is unavailable in this browser context.',
    };
  }

  return {
    code: explicitCode || 'INIT_FAILED',
    title: 'WebGPU Initialization Failed',
    summary:
      'WebGPU failed while creating the GPU device or compiling WGSL ray-tracing shaders.',
    hints: [
      'Reload the page or verify your GPU drivers are up to date.',
      'On Linux laptops, launch via ./launch.sh to ensure proper NVIDIA/Vulkan driver flags.',
      'You can also run the Native Rust Desktop app (./launch.sh --desktop) with identical WGSL shaders.',
    ],
    detail: rawDetail || 'Unknown WebGPU initialization error.',
  };
}

export function renderWebGPUErrorOverlay(errorNoticeEl, err) {
  if (!errorNoticeEl) return;
  if (!err) {
    errorNoticeEl.hidden = true;
    errorNoticeEl.removeAttribute('data-error-code');
    return;
  }

  const diag =
    typeof err === 'object' && err !== null && 'title' in err && 'summary' in err
      ? err
      : {
          code: 'INIT_FAILED',
          title: 'WebGPU Unavailable',
          summary: String(err),
          hints: [],
          detail: '',
        };

  errorNoticeEl.setAttribute('data-error-code', String(diag.code || 'INIT_FAILED'));

  const titleEl = errorNoticeEl.querySelector('#webgpu-error-title, .error-title');
  const msgEl = errorNoticeEl.querySelector('#webgpu-error-message, .error-body');
  const hintsEl = errorNoticeEl.querySelector('#webgpu-error-hints');
  const detailsWrap = errorNoticeEl.querySelector('#webgpu-error-details');
  const detailText = errorNoticeEl.querySelector('#webgpu-error-detail-text');
  const retryBtn = errorNoticeEl.querySelector('#webgpu-error-retry');

  if (titleEl) titleEl.textContent = diag.title || 'WebGPU Required';
  if (msgEl) msgEl.textContent = diag.summary || '';

  if (hintsEl) {
    hintsEl.textContent = '';
    const hints = Array.isArray(diag.hints) ? diag.hints : [];
    if (hints.length > 0) {
      for (const h of hints) {
        const li = document.createElement('li');
        li.textContent = h;
        hintsEl.appendChild(li);
      }
      hintsEl.hidden = false;
    } else {
      hintsEl.hidden = true;
    }
  }

  if (detailsWrap && detailText) {
    if (diag.detail) {
      detailText.textContent = diag.detail;
      detailsWrap.hidden = false;
    } else {
      detailText.textContent = '';
      detailsWrap.hidden = true;
    }
  }

  if (retryBtn && !retryBtn.dataset.boundReload) {
    retryBtn.dataset.boundReload = '1';
    retryBtn.addEventListener('click', () => window.location.reload());
  }

  errorNoticeEl.hidden = false;
}

export function createFpsTracker(ringSize = 128) {
  const fpsRing = new Float64Array(ringSize);
  let fpsHead = 0;
  let fpsCount = 0;
  let fpsSmoothed = 0;
  let fpsInitialized = false;
  let lastSubmitTime = 0;

  return {
    reset() {
      fpsHead = 0;
      fpsCount = 0;
      fpsSmoothed = 0;
      fpsInitialized = false;
      lastSubmitTime = 0;
    },
    recordFrame(now, submitted, paused, sampleCount) {
      if (submitted) {
        lastSubmitTime = now;
        if (fpsCount === ringSize) {
          fpsHead = (fpsHead + 1) % ringSize;
          fpsCount--;
        }
        fpsRing[(fpsHead + fpsCount) % ringSize] = now;
        fpsCount++;
        const cutoff = now - 750;
        while (fpsCount > 2 && fpsRing[fpsHead] < cutoff) {
          fpsHead = (fpsHead + 1) % ringSize;
          fpsCount--;
        }
        if (fpsCount >= 2) {
          const spanSec = (now - fpsRing[fpsHead]) / 1000;
          if (spanSec >= 0.15) {
            const measuredFps = (fpsCount - 1) / spanSec;
            fpsSmoothed = fpsInitialized ? fpsSmoothed * 0.7 + measuredFps * 0.3 : measuredFps;
            fpsInitialized = true;
          }
        }
      } else if (lastSubmitTime > 0 && now - lastSubmitTime > 1000) {
        if (paused && sampleCount >= 128) {
          fpsSmoothed = 0;
          fpsInitialized = false;
          fpsHead = 0;
          fpsCount = 0;
        } else if (fpsCount >= 1) {
          const spanSec = Math.max((now - fpsRing[fpsHead]) / 1000, 1.0);
          const liveRate = fpsCount / spanSec;
          fpsSmoothed = fpsSmoothed * 0.7 + liveRate * 0.3;
        }
      }
      return fpsSmoothed;
    },
    getFps() {
      return fpsSmoothed;
    },
  };
}

export function buildShellDiagnostics({
  renderer,
  state,
  ctx,
  dprCap,
  qualityProfile,
  fpsSmoothed,
  interactiveDragScale,
  reducedGlass,
  physicsTour,
  helpMenu,
  cinemaRecorder,
  cinemaCaptureState,
  cursorProbeOpen,
  profilerOpen,
  audioEngine,
  runtimeErrors,
  getDiagnosticsExtra,
}) {
  const base = {
    webgpuSupported: typeof navigator !== 'undefined' && Boolean(navigator.gpu),
    shaderStatus: renderer ? { ...renderer.shaderStatus } : {},
    allShadersCompiled: renderer ? renderer.getAllShadersCompiled() : false,
    gpuRenderer: renderer ? renderer.rendererName : 'Unavailable',
    adapterInfo: renderer?.adapterInfo ? { ...renderer.adapterInfo } : null,
    canvasFormat: renderer?.canvasFormat || 'default',
    hdrFormat: renderer ? renderer.hdrFormat : 'Unavailable',
    shaderF16: Boolean(renderer?.post?.shaderF16),
    shaderF16Supported: Boolean(
      renderer?.adapter?.features?.has?.('shader-f16') ?? renderer?.post?.shaderF16
    ),
    volumeBaked: renderer ? Boolean(renderer.volumeBaked) : false,
    skyMapLoaded: renderer ? Boolean(renderer.skyMapLoaded) : false,
    skyDimensions: renderer?.skyDimensions ? [...renderer.skyDimensions] : [0, 0],
    resolution: renderer ? [renderer.width, renderer.height] : [0, 0],
    dpr: renderer ? renderer.dpr : 1,
    dprCap,
    qualityProfile,
    fps: Math.round(fpsSmoothed * 10) / 10,
    samples: renderer ? renderer.sampleCount : 0,
    paused: state.paused,
    activePreset: state.presetId,
    interactiveDragScale,
    reducedGlass,
    physicsTourOpen: Boolean(physicsTour?.isOpen()),
    helpOpen: Boolean(helpMenu?.isOpen()),
    recording: cinemaRecorder.isRecording(),
    cinemaCapture: cinemaCaptureState,
    cursorProbeOpen,
    profiler: renderer?.getProfilerMetrics ? renderer.getProfilerMetrics() : { enabled: profilerOpen },
    ...(audioEngine ? { audio: audioEngine.getState() } : {}),
    runtimeErrors: [...runtimeErrors],
    errors: [...runtimeErrors, ...(renderer?.errors || [])],
    ...(typeof renderer?.getDiagnostics === 'function' &&
    renderer.getDiagnostics() &&
    typeof renderer.getDiagnostics() === 'object'
      ? { rendererDiag: renderer.getDiagnostics() }
      : {}),
  };
  if (typeof getDiagnosticsExtra === 'function') {
    Object.assign(base, getDiagnosticsExtra(ctx));
  }
  return base;
}
