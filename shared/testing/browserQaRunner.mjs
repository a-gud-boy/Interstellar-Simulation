/**
 * browserQaRunner.mjs — Shared Headed X11 Chrome NVIDIA WebGPU QA runner
 * for all 9 `sims/<id>/tests/browser_qa.mjs` test suites.
 *
 * Encapsulates static repo-root server startup, Chrome CDP launch & cleanup,
 * console/exception/network error capture, frame/sample polling, screenshot
 * capture & pixel analysis, HUD/drawer/switcher checks, Space accumulation,
 * standard assertions, and `qa_report.json` writing.
 */

import fs from 'node:fs';
import path from 'node:path';
import { startStaticServer } from './staticServer.mjs';
import { sleep, angleDiffDeg, launchChromeCDP } from './chromeCdp.mjs';

const VIEWPORT_W = 1440;
const VIEWPORT_H = 810;

const DEFAULT_GPU_PATTERN = /nvidia|blackwell|rtx|geforce/i;

function buildAnalyzeScript(base64, mode) {
  const thumbW = mode === 'lens-cluster' || mode === 'tde' ? 96 : 16;
  const thumbH = mode === 'lens-cluster' || mode === 'tde' ? 54 : 9;
  const useCanvasDownsample = mode === 'lens-cluster' || mode === 'tde';

  return `(async () => {
    const img = new Image();
    img.src = "data:image/png;base64,${base64}";
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const { data, width, height } = ctx.getImageData(0, 0, c.width, c.height);

    const cx = width * 0.5;
    const cy = height * 0.5;
    const mode = ${JSON.stringify(mode)};

    let sumLuma = 0, sumLuma2 = 0, maxLuma = 0;
    let nonBlackPixels = 0, centerSumLuma = 0, centerCount = 0;
    let brightPixels = 0, pureBlackCenter = 0;
    let leftR = 0, leftG = 0, leftB = 0, leftCount = 0;
    let rightR = 0, rightG = 0, rightB = 0, rightCount = 0;
    let shadowSumX = 0, shadowCount = 0, shadowMinX = width, shadowMaxX = 0;
    let cenR = 0, cenG = 0, cenB = 0, cenCount = 0, cenGoldTeal = 0;
    let outR = 0, outG = 0, outB = 0, outCount = 0;
    let darkCorePixels = 0, leftDark = 0, rightDark = 0, diskBrightPixels = 0;
    let centerBrightPixels = 0, cyanPixels = 0, warmPixels = 0;
    let tealPixels = 0, goldWarmPixels = 0, cyanBluePixels = 0, warmRedPixels = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    let sceneSumR = 0, sceneSumG = 0, sceneSumB = 0, sceneCount = 0;
    let sceneCyanBluePixels = 0, sceneWarmRedPixels = 0;
    let warmGoldPixels = 0, magentaArcPixels = 0;

    for (let y = 0; y < height; y++) {
      const inSceneBand = y >= 150 && y <= height - 130;
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sumLuma += luma;
        sumLuma2 += luma * luma;
        if (luma > maxLuma) maxLuma = luma;
        if (luma > 10) nonBlackPixels++;

        const dx = (x - cx) / height;
        const dy = (y - cy) / height;
        const dist2 = dx * dx + dy * dy;

        if (mode === 'blackhole') {
          if (luma > 235) brightPixels++;
          if (Math.abs(dy) < 0.14 && Math.abs(dx) > 0.04 && Math.abs(dx) < 0.42) {
            if (dx < 0) { leftR += r; leftG += g; leftB += b; leftCount++; }
            else { rightR += r; rightG += g; rightB += b; rightCount++; }
          }
          if (Math.abs(dx) < 0.26 && Math.abs(dy) < 0.26 && luma < 16) {
            shadowSumX += x; shadowCount++;
            if (x < shadowMinX) shadowMinX = x;
            if (x > shadowMaxX) shadowMaxX = x;
          }
          if (Math.abs(dx) < 0.04 && Math.abs(dy) < 0.04 && luma < 8) pureBlackCenter++;
        } else if (mode === 'wormhole') {
          const distNorm = Math.hypot(x - cx, y - cy) / height;
          if (distNorm < 0.11) {
            cenR += r; cenG += g; cenB += b; cenCount++;
            if ((r > b + 12 && r > 35) || (g > r + 8 && b > r + 5 && g > 30)) cenGoldTeal++;
          } else if (distNorm > 0.33 && distNorm < 0.47) {
            outR += r; outG += g; outB += b; outCount++;
          }
        } else if (mode === 'binary') {
          if (Math.abs(dx) < 0.30 && Math.abs(dy) < 0.24) {
            if (luma < 14) {
              darkCorePixels++;
              if (dx < -0.015) leftDark++;
              else if (dx > 0.015) rightDark++;
            }
            if (luma > 90) diskBrightPixels++;
          }
        } else if (mode === 'warp') {
          if (b > r + 14 && g > r + 8 && luma > 25) cyanPixels++;
          if (r > b + 20 && luma > 25) warmPixels++;
          if (dist2 < 0.16 * 0.16) {
            centerCount++; centerSumLuma += luma;
            if (luma < 14) darkCorePixels++;
            if (luma > 65) centerBrightPixels++;
          }
        } else if (mode === 'supernova') {
          if (g > r + 10 && b > r + 10 && luma > 25) tealPixels++;
          if (r > b + 20 && luma > 25) goldWarmPixels++;
          if (dist2 < 0.16 * 0.16) { centerCount++; centerSumLuma += luma; }
        } else if (mode === 'pulsar') {
          if (b > r + 15 && luma > 25) cyanBluePixels++;
          if (r > b + 20 && luma > 25) goldWarmPixels++;
          if (dist2 < 0.16 * 0.16) { centerCount++; centerSumLuma += luma; }
        } else if (mode === 'starflight') {
          sumR += r; sumG += g; sumB += b;
          if (b > r + 15 && luma > 25) cyanBluePixels++;
          if (r > b + 20 && luma > 25) warmRedPixels++;
          if (inSceneBand) {
            sceneCount++; sceneSumR += r; sceneSumG += g; sceneSumB += b;
            if (b > r + 12 && luma > 16) sceneCyanBluePixels++;
            if (r > b + 12 && luma > 12) sceneWarmRedPixels++;
          }
          if (dist2 < 0.16 * 0.16) { centerCount++; centerSumLuma += luma; }
        } else if (mode === 'lens-cluster') {
          if (r > b + 20 && luma > 25) warmGoldPixels++;
          if (b > r + 15 && luma > 22) cyanBluePixels++;
          if (r > g + 12 && b > g + 8 && luma > 20) magentaArcPixels++;
          if (dist2 < 0.16 * 0.16) { centerCount++; centerSumLuma += luma; }
        }
      }
    }

    const total = Math.max(width * height, 1);
    const mean = sumLuma / total;
    const variance = Math.max(sumLuma2 / total - mean * mean, 0);
    const std = Math.sqrt(variance);

    const out = {
      width,
      height,
      meanLuma: +mean.toFixed(2),
      maxLuma: +maxLuma.toFixed(1),
    };

    if (mode === 'blackhole') {
      const lR = leftR / Math.max(1, leftCount);
      const lG = leftG / Math.max(1, leftCount);
      const lB = leftB / Math.max(1, leftCount);
      const rR = rightR / Math.max(1, rightCount);
      const rG = rightG / Math.max(1, rightCount);
      const rB = rightB / Math.max(1, rightCount);
      return {
        ...out,
        clippedRatio: +(brightPixels / total).toFixed(4),
        pureBlackCenter,
        leftBand: {
          luma: +(0.2126 * lR + 0.7152 * lG + 0.0722 * lB).toFixed(2),
          rgb: [+lR.toFixed(1), +lG.toFixed(1), +lB.toFixed(1)],
          blueOverRed: +(lB / Math.max(1, lR)).toFixed(3),
        },
        rightBand: {
          luma: +(0.2126 * rR + 0.7152 * rG + 0.0722 * rB).toFixed(2),
          rgb: [+rR.toFixed(1), +rG.toFixed(1), +rB.toFixed(1)],
          blueOverRed: +(rB / Math.max(1, rR)).toFixed(3),
        },
        shadowCore: {
          pixelCount: shadowCount,
          centroidOffsetXNorm: shadowCount > 50 ? +((shadowSumX / shadowCount - cx) / height).toFixed(4) : null,
          leftEdgeNorm: shadowCount > 50 ? +((shadowMinX - cx) / height).toFixed(4) : null,
          rightEdgeNorm: shadowCount > 50 ? +((shadowMaxX - cx) / height).toFixed(4) : null,
        },
      };
    }

    if (mode === 'wormhole') {
      const cR = cenR / Math.max(1, cenCount);
      const cG = cenG / Math.max(1, cenCount);
      const cB = cenB / Math.max(1, cenCount);
      const oR = outR / Math.max(1, outCount);
      const oG = outG / Math.max(1, outCount);
      const oB = outB / Math.max(1, outCount);
      return {
        ...out,
        portalCenter: {
          meanLuma: +(0.2126 * cR + 0.7152 * cG + 0.0722 * cB).toFixed(2),
          rgb: [+cR.toFixed(1), +cG.toFixed(1), +cB.toFixed(1)],
          goldTealRatio: +(cenGoldTeal / Math.max(1, cenCount)).toFixed(3),
        },
        outerField: {
          meanLuma: +(0.2126 * oR + 0.7152 * oG + 0.0722 * oB).toFixed(2),
          rgb: [+oR.toFixed(1), +oG.toFixed(1), +oB.toFixed(1)],
        },
        rgbDistanceCenterVsOuter: +Math.hypot(cR - oR, cG - oG, cB - oB).toFixed(2),
      };
    }

    if (mode === 'binary') {
      return { ...out, darkCorePixels, leftDark, rightDark, diskBrightPixels };
    }

    const thumb = [];
    if (${useCanvasDownsample}) {
      const tc = document.createElement("canvas");
      tc.width = ${thumbW};
      tc.height = ${thumbH};
      const tctx = tc.getContext("2d");
      tctx.drawImage(c, 0, 0, ${thumbW}, ${thumbH});
      const td = tctx.getImageData(0, 0, ${thumbW}, ${thumbH}).data;
      for (let i = 0; i < td.length; i += 4) thumb.push(td[i], td[i + 1], td[i + 2]);
    } else {
      for (let gy = 0; gy < ${thumbH}; gy++) {
        for (let gx = 0; gx < ${thumbW}; gx++) {
          const sx = Math.floor(((gx + 0.5) / ${thumbW}) * width);
          const sy = Math.floor(((gy + 0.5) / ${thumbH}) * height);
          const idx = (sy * width + sx) * 4;
          thumb.push(data[idx], data[idx + 1], data[idx + 2]);
        }
      }
    }

    if (mode === 'warp') {
      return {
        ...out,
        centerMeanLuma: +(centerSumLuma / Math.max(centerCount, 1)).toFixed(2),
        darkCorePixels,
        centerBrightPixels,
        cyanPixels,
        warmPixels,
        thumb,
      };
    }
    if (mode === 'supernova') {
      return {
        ...out,
        stdLuma: +std.toFixed(2),
        centerMeanLuma: +(centerSumLuma / Math.max(centerCount, 1)).toFixed(2),
        nonBlackPixels,
        tealPixels,
        goldWarmPixels,
        thumb,
      };
    }
    if (mode === 'pulsar') {
      return {
        ...out,
        stdLuma: +std.toFixed(2),
        centerMeanLuma: +(centerSumLuma / Math.max(centerCount, 1)).toFixed(2),
        nonBlackPixels,
        cyanBluePixels,
        goldWarmPixels,
        thumb,
      };
    }
    if (mode === 'starflight') {
      return {
        ...out,
        stdLuma: +std.toFixed(2),
        centerMeanLuma: +(centerSumLuma / Math.max(centerCount, 1)).toFixed(2),
        meanR: +(sumR / total).toFixed(2),
        meanG: +(sumG / total).toFixed(2),
        meanB: +(sumB / total).toFixed(2),
        redOverBlue: +(sumR / Math.max(sumB, 1)).toFixed(3),
        sceneRedOverBlue: +(sceneSumR / Math.max(sceneSumB, 1)).toFixed(3),
        sceneMeanR: +(sceneSumR / Math.max(sceneCount, 1)).toFixed(2),
        sceneMeanB: +(sceneSumB / Math.max(sceneCount, 1)).toFixed(2),
        nonBlackPixels,
        cyanBluePixels,
        warmRedPixels,
        sceneCyanBluePixels,
        sceneWarmRedPixels,
        thumb,
      };
    }
    if (mode === 'lens-cluster') {
      return {
        ...out,
        stdLuma: +std.toFixed(2),
        nonBlackRatio: Number((nonBlackPixels / total).toFixed(4)),
        centerMeanLuma: Number((centerSumLuma / Math.max(centerCount, 1)).toFixed(2)),
        warmGoldPixels,
        cyanBluePixels,
        magentaArcPixels,
        thumb,
      };
    }
    // 'tde' and default
    return {
      ...out,
      stdLuma: Number(std.toFixed(2)),
      thumb,
    };
  })()`;
}

export function imageMeanAbsDiff(statsA, statsB) {
  const a = Array.isArray(statsA) ? statsA : statsA?.thumb || [];
  const b = Array.isArray(statsB) ? statsB : statsB?.thumb || [];
  const n = Math.min(a.length, b.length);
  if (!n || (Array.isArray(statsA) && a.length !== b.length)) return 255;
  let diff = 0;
  for (let i = 0; i < n; i++) diff += Math.abs(a[i] - b[i]);
  return Number((diff / n).toFixed(2));
}

export async function runSimBrowserQA({
  shotDir,
  simId,
  debugHandle,
  preferredPort,
  profilePrefix,
  banner,
  analyzeMode = simId,
  gpuPattern = DEFAULT_GPU_PATTERN,
  ignoreCanceledRequests = true,
  logErrorsOnThrow = false,
  run,
}) {
  fs.mkdirSync(shotDir, { recursive: true });

  const { server, port, getSkyRequestCount } = await startStaticServer({ preferredPort });
  const debugPort = (simId === 'blackhole' ? 9450 : 9550) + Math.floor(Math.random() * 400);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: VIEWPORT_W,
    viewportH: VIEWPORT_H,
    profilePrefix,
  });

  const consoleErrors = [];
  const consoleWarnings = [];
  const exceptions = [];
  const failedRequests = [];
  let qaFail = 0;

  try {
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Network.enable');

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: VIEWPORT_W,
      height: VIEWPORT_H,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Runtime.consoleAPICalled', (p) => {
      const text = (p.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
      if (p.type === 'error') consoleErrors.push(text);
      else if (p.type === 'warning') consoleWarnings.push(text);
    });
    cdp.on('Runtime.exceptionThrown', (p) => {
      const ex = p.exceptionDetails;
      exceptions.push(ex?.exception?.description || ex?.text || JSON.stringify(ex));
    });
    cdp.on('Log.entryAdded', (p) => {
      if (p.entry?.level === 'error') consoleErrors.push(`[Log] ${p.entry.text}`);
    });
    cdp.on('Network.responseReceived', (p) => {
      if (p.response?.status >= 400) {
        failedRequests.push(`${p.response.status} ${p.response.url}`);
      }
    });
    cdp.on('Network.loadingFailed', (p) => {
      if (ignoreCanceledRequests && p.canceled) return;
      failedRequests.push(`FAILED: ${p.errorText}`);
    });

    const evalJS = async (expression, awaitPromise = false) => {
      const res = await cdp.send('Runtime.evaluate', {
        expression,
        returnByValue: true,
        awaitPromise,
      });
      if (res.exceptionDetails) {
        throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
      }
      return res.result?.value;
    };

    const waitFrames = async (count = 15) => {
      await evalJS(
        `new Promise(resolve => {
          let n = 0;
          function tick() { if (++n >= ${count}) resolve(); else requestAnimationFrame(tick); }
          requestAnimationFrame(tick);
        })`,
        true
      );
    };

    const waitForReady = async (
      globalVar = debugHandle,
      expectedPath = `/sims/${simId}/`,
      {
        maxMs = 20000,
        pollMs = 120,
        requireVolume = true,
        requireTidal = false,
        minSamples = 0,
        returnEnvelope = false,
        throwOnTimeout = false,
      } = {}
    ) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        try {
          const res = await evalJS(`(() => {
            const api = window[${JSON.stringify(globalVar)}];
            const d = api?.getDiagnostics?.();
            return {
              urlOk: ${expectedPath ? `window.location.href.includes(${JSON.stringify(expectedPath)})` : 'true'},
              path: window.location.pathname,
              href: window.location.href,
              d: d || null,
            };
          })()`);
          if (
            res?.urlOk &&
            res?.d &&
            res.d.allShadersCompiled === true &&
            res.d.skyMapLoaded === true &&
            (!requireVolume || res.d.volumeBaked === true) &&
            (!requireTidal || res.d.tidalComputed === true) &&
            (res.d.samples ?? 0) >= minSamples
          ) {
            return returnEnvelope ? { urlOk: res.urlOk, href: res.href, diag: res.d, d: res.d } : res.d;
          }
        } catch {
          // Execution context resets briefly during cross-page navigation
        }
        await sleep(pollMs);
      }
      if (throwOnTimeout) {
        throw new Error(`Timed out waiting for ${globalVar} WebGPU ready at ${expectedPath}`);
      }
      const fallback = await evalJS(`(() => ({
        urlOk: ${expectedPath ? `window.location.href.includes(${JSON.stringify(expectedPath)})` : 'true'},
        path: window.location.pathname,
        href: window.location.href,
        d: window[${JSON.stringify(globalVar)}]?.getDiagnostics?.() || null,
      }))()`).catch(() => null);
      return returnEnvelope
        ? (fallback ? { urlOk: fallback.urlOk, href: fallback.href, diag: fallback.d, d: fallback.d } : null)
        : (fallback?.d || null);
    };

    const waitForSamples = async (targetSamples = 20, maxMs = 6000, globalVar = debugHandle, pollMs = 120) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const d = await evalJS(`window[${JSON.stringify(globalVar)}]?.getDiagnostics?.()`);
        if (d && (d.samples ?? 0) >= targetSamples) return d;
        await sleep(pollMs);
      }
      return await evalJS(`window[${JSON.stringify(globalVar)}]?.getDiagnostics?.()`);
    };

    const captureShot = async (filename) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const outPath = path.join(shotDir, filename);
      fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
      return { outPath, base64: data };
    };

    const analyzePng = async (base64, mode = analyzeMode) => {
      return await evalJS(buildAnalyzeScript(base64, mode), true);
    };

    const capturePngSize = async (globalVar = debugHandle, useDataUrl = false) => {
      if (useDataUrl) {
        return await evalJS(`(async () => {
          const dataUrl = await window[${JSON.stringify(globalVar)}].captureRawPngDataUrl();
          return dataUrl ? Math.floor((dataUrl.split(',')[1] || '').length * 0.75) : 0;
        })()`, true);
      }
      return await evalJS(`(async () => {
        const b = await window[${JSON.stringify(globalVar)}].capturePNG();
        return b ? b.size : 0;
      })()`, true);
    };

    const captureCanvasPng = async (filename, globalVar = debugHandle) => {
      const b64 = await evalJS(`(async () => {
        const b = await window[${JSON.stringify(globalVar)}].capturePNG();
        const reader = new FileReader();
        return await new Promise((resolve, reject) => {
          reader.onload = () => resolve(String(reader.result).split(',')[1]);
          reader.onerror = reject;
          reader.readAsDataURL(b);
        });
      })()`, true);
      const outPath = path.join(shotDir, filename);
      fs.writeFileSync(outPath, Buffer.from(b64, 'base64'));
      return outPath;
    };

    const pressKey = async (key, code, keyCode, { upDelayMs = 0, afterDelayMs = 220 } = {}) => {
      const payload = {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      };
      if (key.length === 1) payload.text = key;
      await cdp.send('Input.dispatchKeyEvent', payload);
      if (upDelayMs > 0) await sleep(upDelayMs);
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
      await sleep(afterDelayMs);
    };

    const holdKey = async (key, code, keyCode, holdMs) => {
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
        text: key,
      });
      await sleep(holdMs);
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
    };

    const checkDrawerClosedInitially = async (requireInert = true) => {
      return await evalJS(`(() => {
        const d = document.getElementById('controls-drawer');
        return !!d && !d.classList.contains('is-open') && d.getAttribute('aria-hidden') === 'true'${requireInert ? ' && d.inert === true' : ''};
      })()`);
    };

    const checkBackendToggleAbsent = async ({ drawerShotName = null, openMs = 350, closeMs = 300 } = {}) => {
      await evalJS(`document.getElementById('controls-toggle')?.click()`);
      await sleep(openMs);
      const absent = await evalJS(`document.getElementById('ctrl-backend') === null`);
      if (drawerShotName) {
        await captureShot(drawerShotName);
        console.log(`Captured ${drawerShotName}`);
      }
      await evalJS(`document.getElementById('controls-close')?.click()`);
      await sleep(closeMs);
      return absent;
    };

    const measureLiveFps = async ({ mode = 'telemetry', frames = 24, sleepMs = 1200, enableAutoOrbit = false } = {}) => {
      if (mode === 'raf') {
        return await evalJS(`(() => new Promise(r => {
          let n = 0; const t0 = performance.now();
          function f() { if (++n >= ${frames}) r(Number((n * 1000 / Math.max(performance.now() - t0, 1)).toFixed(1))); else requestAnimationFrame(f); }
          requestAnimationFrame(f);
        }))()`, true);
      }
      if (enableAutoOrbit) {
        await evalJS(`window[${JSON.stringify(debugHandle)}].setState({ paused: false, autoOrbit: true })`);
        await sleep(sleepMs);
      }
      return await evalJS(`window[${JSON.stringify(debugHandle)}].getTelemetry().fps`);
    };

    const capturePreset = async (
      presetId,
      filename,
      {
        targetSamples = 20,
        maxMs = 6000,
        preFrames = 6,
        postFrames = 4,
        extraState = {},
        includeTelemetry = false,
        logFn = null,
      } = {}
    ) => {
      const stateJson = JSON.stringify({ paused: true, autoOrbit: false, ...extraState });
      await evalJS(`(() => {
        const api = window[${JSON.stringify(debugHandle)}];
        if (typeof api.selectPreset === 'function') api.selectPreset(${JSON.stringify(presetId)}, true);
        else api.applyPreset(${JSON.stringify(presetId)}, true);
        api.setState(${stateJson});
      })()`);
      if (preFrames > 0) await waitFrames(preFrames);
      const d = targetSamples > 0 ? await waitForSamples(targetSamples, maxMs) : null;
      if (postFrames > 0) await waitFrames(postFrames);
      const tel = includeTelemetry
        ? await evalJS(`window[${JSON.stringify(debugHandle)}].getTelemetry()`)
        : undefined;
      const shot = await captureShot(filename);
      const stats = await analyzePng(shot.base64);
      if (logFn) logFn({ filename, d, tel, stats });
      const res = { file: shot.outPath, samples: d?.samples, stats };
      if (includeTelemetry) res.tel = tel;
      return res;
    };

    const testHudLayout = async ({ filterQuery, useEscKey = true } = {}) => {
      const closedState = await evalJS(`(() => {
        const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
        const trigger = document.getElementById('sim-switch-trigger');
        const popover = document.getElementById('sim-switch-popover');
        const ctrlBtn = document.getElementById('controls-toggle');
        const hideBtn = document.getElementById('btn-hide-ui');
        const header = document.querySelector('.hud-top-left');
        const navRect = nav?.getBoundingClientRect();
        const hdrRect = header?.getBoundingClientRect();
        const ctrlRect = ctrlBtn?.getBoundingClientRect();
        const hideRect = hideBtn?.getBoundingClientRect();
        const overlaps = (a, b, pad = 2) => Boolean(a && b && a.left < b.right + pad && b.left < a.right + pad && a.top < b.bottom + pad && b.top < a.bottom + pad);
        return {
          hasTrigger: Boolean(trigger),
          hasPopover: Boolean(popover),
          initiallyClosed: trigger?.getAttribute('aria-expanded') === 'false' && popover?.getAttribute('aria-hidden') === 'true',
          navHeight: Math.round(navRect?.height ?? 0),
          navWidth: Math.round(navRect?.width ?? 0),
          hdrNavOverlap: overlaps(hdrRect, navRect, 4),
          ctrlOverlap: overlaps(navRect, ctrlRect, 1) || overlaps(navRect, hideRect, 1) || overlaps(hdrRect, ctrlRect, 2),
        };
      })()`);

      await evalJS(`document.getElementById('sim-switch-trigger')?.click()`);
      await sleep(220);

      const openState = await evalJS(`(() => {
        const trigger = document.getElementById('sim-switch-trigger');
        const popover = document.getElementById('sim-switch-popover');
        const search = document.getElementById('sim-switch-search');
        const groups = Array.from(popover?.querySelectorAll('.sim-switch-group') || []);
        const items = Array.from(popover?.querySelectorAll('a[data-sim-href]') || []);
        const rects = items.map((a) => {
          const r = a.getBoundingClientRect();
          return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
        });
        let overlap = false;
        for (let i = 1; i < rects.length; i++) {
          if (rects[i].top < rects[i - 1].bottom - 1) overlap = true;
        }
        let filteredCount = -1;
        if (search) {
          search.value = ${JSON.stringify(filterQuery)};
          search.dispatchEvent(new Event('input', { bubbles: true }));
          filteredCount = items.filter((a) => !a.classList.contains('is-filtered-out')).length;
          search.value = '';
          search.dispatchEvent(new Event('input', { bubbles: true }));
        }
        return {
          opened: trigger?.getAttribute('aria-expanded') === 'true' && popover?.getAttribute('aria-hidden') === 'false',
          groupCount: groups.length,
          pillCount: items.length,
          overlap,
          filteredCount,
        };
      })()`);

      if (useEscKey) {
        await pressKey('Escape', 'Escape', 27);
      } else {
        await evalJS(`document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', code: 'Escape', bubbles: true }))`);
        await sleep(160);
      }
      const closedAfterEsc = await evalJS(`(() => {
        const trigger = document.getElementById('sim-switch-trigger');
        const popover = document.getElementById('sim-switch-popover');
        return trigger?.getAttribute('aria-expanded') === 'false' && popover?.getAttribute('aria-hidden') === 'true';
      })()`);

      return { ...closedState, ...openState, closedAfterEsc };
    };

    const testHotkeyH = async ({ blurFirst = false, postFrames = 4 } = {}) => {
      if (blurFirst) await evalJS(`document.activeElement?.blur?.()`);
      await pressKey('h', 'KeyH', 72);
      const hidden = await evalJS(`!!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
      await pressKey('h', 'KeyH', 72);
      const restored = await evalJS(`!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
      if (postFrames > 0) await waitFrames(postFrames);
      return { hidden, restored };
    };

    const testSpaceAccumulation = async ({
      presetId = null,
      preState = { paused: false, autoOrbit: true },
      targetSamples = 128,
      maxMs = 12000,
      shotName = null,
      preFrames = 10,
      pollMs = 120,
    } = {}) => {
      if (presetId) {
        await evalJS(`(() => {
          document.activeElement?.blur?.();
          const api = window[${JSON.stringify(debugHandle)}];
          if (typeof api.selectPreset === 'function') api.selectPreset(${JSON.stringify(presetId)}, true);
          else api.applyPreset(${JSON.stringify(presetId)}, true);
          api.setState(${JSON.stringify(preState)});
        })()`);
      }
      if (preFrames > 0) await waitFrames(preFrames);
      await pressKey(' ', 'Space', 32);
      const pausedAfterSpace = await evalJS(`window[${JSON.stringify(debugHandle)}].getState().paused === true`);
      const diag = await waitForSamples(targetSamples, maxMs, debugHandle, pollMs);
      const samplesReached = diag?.samples ?? 0;
      const stats = shotName ? await analyzePng((await captureShot(shotName)).base64) : undefined;
      await pressKey(' ', 'Space', 32);
      const resumedAfterSpace = await evalJS(`window[${JSON.stringify(debugHandle)}].getState().paused === false`);
      return { pausedAfterSpace, samplesReached, resumedAfterSpace, stats };
    };

    const verifySwitcherLinks = async (currentId) => {
      return await evalJS(`(() => {
        const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
        const cur = nav?.querySelector('[aria-current="page"]');
        const links = Array.from(nav?.querySelectorAll('a[data-sim-href]') || []);
        const hrefBySim = {};
        for (const a of links) {
          const m = String(a.getAttribute('data-sim-href') || '').match(/sims\\/([^/]+)/);
          if (m) hrefBySim[m[1]] = a.getAttribute('href');
        }
        return {
          hasNav: Boolean(nav),
          count: links.length,
          noTabRole: nav?.getAttribute('role') !== 'tab' && links.every((a) => a.getAttribute('role') !== 'tab'),
          currentId: cur?.id || null,
          noBackendParams: links.every((a) => !String(a.getAttribute('href') || '').includes('backend=')),
          targetHrefsClean: links
            .filter((a) => a.id !== ${JSON.stringify(currentId)})
            .every((a) => /^\\.\\.\\/\\.\\.\\/sims\\/[^?]+\\/$/.test(a.getAttribute('href') || '')),
          hrefBySim,
        };
      })()`);
    };

    const clickSimLink = async (substr) => {
      await evalJS(`document.querySelector('nav[aria-label="Simulation switcher"] a[data-sim-href*="${substr}"]')?.click()`);
    };

    const check = (cond, msg, detail = '') => {
      if (cond) console.log(`  [PASS] ${msg}${detail ? ` — ${detail}` : ''}`);
      else {
        qaFail++;
        console.error(`  [FAIL] ${msg}${detail ? ` — ${detail}` : ''}`);
      }
    };

    const runCommonAssertions = ({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      requireVolume = true,
      requireTidal = false,
      checkDiagErrors = false,
      gpuLabel = 'WebGPU running on hardware NVIDIA GPU (not SwiftShader)',
      skyRequests = null,
      liveFps = null,
      pngBytes = null,
      pngMinBytes = 50000,
    }) => {
      console.log(`\n${banner}`);
      check(consoleErrors.length === 0, 'Zero JS console errors', consoleErrors.join(' | '));
      check(exceptions.length === 0, 'Zero uncaught runtime exceptions', exceptions.join(' | '));
      check(failedRequests.length === 0, 'Zero failed HTTP/network requests', failedRequests.join(' | '));
      check(diagWebGPU?.allShadersCompiled === true, 'WebGPU WGSL shaders compiled cleanly');
      if (requireVolume) check(diagWebGPU?.volumeBaked === true, 'WebGPU baked 128^3 3D volume via compute shader');
      if (requireTidal) check(diagWebGPU?.tidalComputed === true, 'WebGPU computed 384x384 rgba16float tidal field');
      check(diagWebGPU?.skyMapLoaded === true, 'WebGPU uploaded 4K Milky Way sky');
      if (skyRequests !== null) check(skyRequests === 1, '4K Milky Way sky fetched once', `skyRequests=${skyRequests}`);
      if (checkDiagErrors) {
        check(!diagWebGPU?.errors || diagWebGPU.errors.length === 0, 'WebGPU diagnostics report zero renderer errors', (diagWebGPU?.errors || []).join(' | '));
      }
      check(
        diagWebGPU?.adapterInfo?.isFallbackAdapter === false && gpuPattern.test(String(diagWebGPU?.gpuRenderer || '')),
        gpuLabel,
        diagWebGPU?.gpuRenderer
      );
      if (drawerClosedInitially !== undefined) check(drawerClosedInitially === true, 'Controls drawer starts collapsed');
      if (backendToggleAbsent !== undefined) check(backendToggleAbsent === true, 'Controls drawer omits legacy backend switcher (#ctrl-backend === null)');
      if (liveFps !== null) check(liveFps >= 20, 'WebGPU runs smoothly (>= 20 FPS)', `fps=${liveFps}`);
      if (pngBytes !== null) check(pngBytes > pngMinBytes, `capturePNG() produces valid PNG Blob (>${Math.round(pngMinBytes / 1000)}KB) on WebGPU`, `bytes=${pngBytes}`);
    };

    const writeReport = (report) => {
      const outPath = path.join(shotDir, 'qa_report.json');
      fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
      return outPath;
    };

    const finishReport = () => {
      console.log(`\nQA REPORT WRITTEN: ${path.join(shotDir, 'qa_report.json')}`);
      process.exitCode = qaFail > 0 ? 1 : 0;
    };

    const ctx = {
      cdp,
      port,
      baseUrl: `http://127.0.0.1:${port}/sims/${simId}/`,
      shotDir,
      evalJS,
      sleep,
      angleDiffDeg,
      waitFrames,
      waitForReady,
      waitForSamples,
      captureShot,
      analyzePng,
      capturePngSize,
      captureCanvasPng,
      pressKey,
      holdKey,
      imageMeanAbsDiff,
      checkDrawerClosedInitially,
      checkBackendToggleAbsent,
      measureLiveFps,
      capturePreset,
      testHudLayout,
      testHotkeyH,
      testSpaceAccumulation,
      verifySwitcherLinks,
      clickSimLink,
      getSkyRequestCount,
      getErrors: () => ({ consoleErrors, consoleWarnings, exceptions, failedRequests }),
      check,
      runCommonAssertions,
      writeReport,
      finishReport,
    };

    await run(ctx);
  } catch (err) {
    if (logErrorsOnThrow) {
      console.error('QA RUN FAILED:', err);
      console.error('Console Errors:', consoleErrors);
      console.error('Exceptions:', exceptions);
      console.error('Failed Requests:', failedRequests);
    }
    throw err;
  } finally {
    await cdp.close();
    server.close();
  }
}

export function launchSimBrowserQA(config) {
  runSimBrowserQA(config).catch((err) => {
    console.error('FATAL QA ERROR:', err);
    process.exit(1);
  });
}
