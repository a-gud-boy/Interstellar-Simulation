#!/usr/bin/env node
/**
 * Wormhole Simulator (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Switcher Suite
 *
 * Serves the repository root so BOTH /sims/wormhole/ and /sims/blackhole/ resolve cleanly.
 * Launches headed X11 GPU-accelerated Google Chrome in dark mode with WebGPU enabled on NVIDIA RTX 5060:
 *  1. Verifies default /sims/wormhole/ boot initializes WebGPU on hardware NVIDIA Blackwell,
 *     compiles all WGSL shaders, bakes 128^3 3D volume, loads 4K Milky Way, drawer collapsed
 *  2. Opens Controls drawer -> verifies legacy backend toggle (#ctrl-backend) is absent,
 *     verifies live slider input, camera pose API, hotkey H, and valid capturePNG() (>50KB)
 *  3. Verifies bi-universal portal rendering (portal center Universe B golden-amber/teal nebula vs outer
 *     field Universe A Milky Way), captures all 6 presets (interstellar, ellis, tunnel, crossing, universe_b, einstein)
 *     plus zoomed-out l=30.04 M verification frame
 *  4. Verifies Traverse (T) smoothly flies camera across l=0 from Universe A (l>0) into Universe B (l<0)
 *  5. E2E Cross-Sim Switcher test: /sims/blackhole/ -> #sim-switch-wormhole -> /sims/wormhole/
 *     -> #sim-switch-blackhole -> /sims/blackhole/ with clean hrefs (no ?backend=) and zero errors
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startStaticServer } from '../../../shared/testing/staticServer.mjs';
import { sleep, launchChromeCDP } from '../../../shared/testing/chromeCdp.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

const VIEWPORT_W = 1440;
const VIEWPORT_H = 810;

async function main() {
  fs.mkdirSync(SHOT_DIR, { recursive: true });

  const { server, port, getSkyRequestCount } = await startStaticServer({ preferredPort: 8789 });
  const debugPort = 9550 + Math.floor(Math.random() * 400);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: VIEWPORT_W,
    viewportH: VIEWPORT_H,
    profilePrefix: 'wormhole-webgpu-qa-',
  });

  const consoleErrors = [];
  const consoleWarnings = [];
  const exceptions = [];
  const failedRequests = [];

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
      if (p.response.status >= 400) {
        failedRequests.push(`${p.response.status} ${p.response.url}`);
      }
    });
    cdp.on('Network.loadingFailed', (p) => {
      if (p.canceled) return;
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

    const waitForReady = async (apiGlobal = '__WORMHOLE__', urlPart = '', maxMs = 30000) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        try {
          const res = await evalJS(`(() => {
            const urlOk = ${urlPart ? `window.location.href.includes(${JSON.stringify(urlPart)})` : 'true'};
            const d = window[${JSON.stringify(apiGlobal)}]?.getDiagnostics?.();
            return { urlOk, href: window.location.href, diag: d || null };
          })()`);
          if (
            res?.urlOk &&
            res?.diag &&
            res.diag.allShadersCompiled === true &&
            res.diag.volumeBaked === true &&
            res.diag.skyMapLoaded === true
          ) {
            return res;
          }
        } catch {
          // Execution context resets briefly during cross-page navigation
        }
        await sleep(140);
      }
      return await evalJS(`(() => ({
        urlOk: ${urlPart ? `window.location.href.includes(${JSON.stringify(urlPart)})` : 'true'},
        href: window.location.href,
        diag: window[${JSON.stringify(apiGlobal)}]?.getDiagnostics?.() || null,
      }))()`).catch(() => null);
    };

    const waitForSamples = async (targetSamples = 20, apiGlobal = '__WORMHOLE__', maxMs = 4500) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const d = await evalJS(`window[${JSON.stringify(apiGlobal)}]?.getDiagnostics?.()`);
        if (d && (d.samples ?? 0) >= targetSamples) return d;
        await sleep(120);
      }
      return await evalJS(`window[${JSON.stringify(apiGlobal)}]?.getDiagnostics?.()`);
    };

    const captureShot = async (filename) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const outPath = path.join(SHOT_DIR, filename);
      fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
      return { outPath, base64: data };
    };

    const analyzePortalPng = async (base64) => {
      return await evalJS(
        `(async () => {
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
          let sumLuma = 0, maxLuma = 0;
          let cenR = 0, cenG = 0, cenB = 0, cenCount = 0, cenGoldTeal = 0;
          let outR = 0, outG = 0, outB = 0, outCount = 0;

          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const i = (y * width + x) * 4;
              const r = data[i], g = data[i + 1], b = data[i + 2];
              const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
              sumLuma += luma;
              if (luma > maxLuma) maxLuma = luma;

              const distNorm = Math.hypot(x - cx, y - cy) / height;
              if (distNorm < 0.11) {
                cenR += r; cenG += g; cenB += b; cenCount++;
                // Golden-amber (R>G>=B) or Teal (G>R && B>R) emission signature
                if ((r > b + 12 && r > 35) || (g > r + 8 && b > r + 5 && g > 30)) {
                  cenGoldTeal++;
                }
              } else if (distNorm > 0.33 && distNorm < 0.47) {
                outR += r; outG += g; outB += b; outCount++;
              }
            }
          }

          const total = width * height;
          const cR = cenR / Math.max(1, cenCount);
          const cG = cenG / Math.max(1, cenCount);
          const cB = cenB / Math.max(1, cenCount);
          const oR = outR / Math.max(1, outCount);
          const oG = outG / Math.max(1, outCount);
          const oB = outB / Math.max(1, outCount);
          const cLuma = 0.2126 * cR + 0.7152 * cG + 0.0722 * cB;
          const oLuma = 0.2126 * oR + 0.7152 * oG + 0.0722 * oB;
          const rgbDist = Math.hypot(cR - oR, cG - oG, cB - oB);

          return {
            width,
            height,
            meanLuma: +(sumLuma / total).toFixed(2),
            maxLuma: +maxLuma.toFixed(1),
            portalCenter: {
              meanLuma: +cLuma.toFixed(2),
              rgb: [+cR.toFixed(1), +cG.toFixed(1), +cB.toFixed(1)],
              goldTealRatio: +(cenGoldTeal / Math.max(1, cenCount)).toFixed(3),
            },
            outerField: {
              meanLuma: +oLuma.toFixed(2),
              rgb: [+oR.toFixed(1), +oG.toFixed(1), +oB.toFixed(1)],
            },
            rgbDistanceCenterVsOuter: +rgbDist.toFixed(2),
          };
        })()`,
        true
      );
    };

    const pressKey = async (key, code, keyCode) => {
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyDown', key, code,
        windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode, text: key,
      });
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp', key, code,
        windowsVirtualKeyCode: keyCode, nativeVirtualKeyCode: keyCode,
      });
      await sleep(220);
    };

    // =========================================================================
    // 1. Default /sims/wormhole/ boot (WebGPU, NVIDIA Blackwell, drawer collapsed)
    // =========================================================================
    const baseUrl = `http://127.0.0.1:${port}/sims/wormhole/`;
    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const initRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/');
    const diagWebGPU = initRes?.diag;
    await waitForSamples(16, '__WORMHOLE__', 4500);
    await waitFrames(15);
    const skyRequestCountInit = getSkyRequestCount();
    const adaptiveStatsWebGPU = await evalJS(`window.__WORMHOLE__.readAdaptiveTileStats()`, true);
    const pngBytesWebGPU = await evalJS(`(async () => {
      const b = await window.__WORMHOLE__.capturePNG();
      return b ? b.size : 0;
    })()`, true);

    const drawerClosedInitially = await evalJS(`(() => {
      const drawer = document.getElementById('controls-drawer');
      return !!drawer && drawer.getAttribute('aria-hidden') === 'true' && drawer.inert === true && !drawer.classList.contains('is-open');
    })()`);

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePortalPng(s1.base64);
    console.log('Captured 01_webgpu_default_hud.png');

    // =========================================================================
    // 2. Open Controls drawer, verify WebGPU-only UI, slider, camera & hotkey H
    // =========================================================================
    console.log('2. Opening Controls drawer & verifying WebGPU-only UI, slider, camera & hotkey H...');
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');

    const sliderTest = await evalJS(`(() => {
      const inputs = Array.from(document.querySelectorAll('input[type="range"]'));
      const target = document.getElementById('ctrl-throatGlow') || inputs[0];
      if (!target) return { ok: false, count: inputs.length };
      const key = target.id.replace(/^ctrl-/, '');
      const before = JSON.parse(JSON.stringify(window.__WORMHOLE__.getState()));
      const origVal = target.value;
      const nextVal = String(Math.min(Number(target.max || 1), Math.max(Number(target.min || 0), Number(origVal) + 0.15)));
      target.value = nextVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = JSON.parse(JSON.stringify(window.__WORMHOLE__.getState()));
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: before[key] !== after[key], key, sliderCount: inputs.length };
    })()`);

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(300);

    // Non-default camera pose API verification
    const targetCamera = {
      l: 11.5,
      elevationDeg: 11.0,
      azimuthDeg: 28.0,
      lookYawDeg: 2.0,
      lookPitchDeg: -1.5,
      rollDeg: -3.5,
    };
    await evalJS(`window.__WORMHOLE__.setState({
      paused: true,
      autoOrbit: false,
      camera: ${JSON.stringify(targetCamera)}
    })`);
    await waitFrames(4);
    const camApplied = await evalJS(`window.__WORMHOLE__.getState().camera`);

    await pressKey('h', 'KeyH', 72);
    const hudHiddenAfterH = await evalJS(`!!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await pressKey('h', 'KeyH', 72);
    await waitFrames(4);

    // =========================================================================
    // 3. Bi-universal portal rendering & capture all 6 presets on WebGPU
    // =========================================================================
    console.log('3. Capturing all 6 presets + zoomed-out 30M frame on WebGPU...');
    const capturePreset = async (presetId, filename, targetSamples = 20) => {
      await evalJS(`
        window.__WORMHOLE__.selectPreset('${presetId}', true);
        window.__WORMHOLE__.setState({ paused: true, autoOrbit: false });
      `);
      await waitFrames(6);
      const d = await waitForSamples(targetSamples, '__WORMHOLE__', 4500);
      await waitFrames(4);
      const shot = await captureShot(filename);
      const stats = await analyzePortalPng(shot.base64);
      console.log(
        `Captured ${filename} (samples=${d?.samples}, centerRGB=[${stats.portalCenter.rgb}], outerRGB=[${stats.outerField.rgb}], rgbDist=${stats.rgbDistanceCenterVsOuter})`
      );
      return { file: shot.outPath, samples: d?.samples, stats };
    };

    const shots = {};
    shots.interstellar = await capturePreset('interstellar', '03_interstellar_webgpu.png', 20);
    shots.ellis = await capturePreset('ellis', '04_ellis_webgpu.png', 20);
    shots.tunnel = await capturePreset('tunnel', '05_tunnel_webgpu.png', 20);
    shots.crossing = await capturePreset('crossing', '06_crossing_webgpu.png', 20);
    shots.universe_b = await capturePreset('universe_b', '07_universe_b_webgpu.png', 20);
    shots.einstein = await capturePreset('einstein', '08_einstein_webgpu.png', 20);

    // Zoomed-out l=30.04 M verification shot on WebGPU (matches user screenshot angle)
    await evalJS(`
      window.__WORMHOLE__.selectPreset('interstellar', true);
      window.__WORMHOLE__.setState({
        paused: true,
        autoOrbit: false,
        camera: { l: 30.04, elevationDeg: 6.0, azimuthDeg: 0.0, lookYawDeg: 0.0, lookPitchDeg: 0.0, rollDeg: -4.0, fovDeg: 48.0 }
      });
    `);
    await waitFrames(6);
    await waitForSamples(20, '__WORMHOLE__', 4500);
    await waitFrames(4);
    await captureShot('09_zoomed_out_30M_webgpu.png');
    console.log('Captured 09_zoomed_out_30M_webgpu.png');

    // =========================================================================
    // 4. Test Traverse (T) flies across l=0 from Universe A (l>0) -> Universe B (l<0)
    // =========================================================================
    console.log('4. Testing Traverse (T) flight across throat l=0...');
    await evalJS(`
      window.__WORMHOLE__.selectPreset('interstellar', true);
      window.__WORMHOLE__.setState({ paused: false, autoOrbit: false });
    `);
    await waitFrames(4);
    const traverseStart = await evalJS(`({
      cam: window.__WORMHOLE__.getState().camera,
      tel: window.__WORMHOLE__.getTelemetry(),
    })`);

    await pressKey('t', 'KeyT', 84);
    const lTrace = [];
    for (let i = 0; i < 60; i++) {
      await sleep(160);
      const cur = await evalJS(`window.__WORMHOLE__.getState().camera.l`);
      lTrace.push(+cur.toFixed(3));
      if (i > 12 && cur < -8.0 && Math.abs(cur - lTrace[lTrace.length - 2]) < 0.02) {
        break;
      }
    }
    const traverseEnd = await evalJS(`({
      cam: window.__WORMHOLE__.getState().camera,
      tel: window.__WORMHOLE__.getTelemetry(),
    })`);
    await waitFrames(6);
    await captureShot('10_after_traverse_univB.png');
    console.log(`Traverse (T): l ${traverseStart.cam.l.toFixed(2)} -> ${traverseEnd.cam.l.toFixed(2)} (${traverseEnd.tel.region})`);

    // =========================================================================
    // 5. E2E Cross-Sim Switcher: /sims/blackhole/ <-> /sims/wormhole/ (clean URLs)
    // =========================================================================
    console.log('5. Running E2E Cross-Sim Switcher test (clean URLs, WebGPU)...');
    const bhUrl = `http://127.0.0.1:${port}/sims/blackhole/`;
    await cdp.send('Page.navigate', { url: bhUrl });
    const bhInitRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/');
    await waitFrames(12);

    const bhSwitcherCheck = await evalJS(`(() => {
      const link = document.getElementById('sim-switch-wormhole');
      const nav = link?.closest('nav');
      return {
        exists: Boolean(link),
        inNav: Boolean(nav && nav.getAttribute('aria-label') === 'Simulation switcher'),
        noTabRole: link?.getAttribute('role') !== 'tab' && nav?.getAttribute('role') !== 'tab',
        hrefAttr: link?.getAttribute('href') || '',
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const whFromSwitchRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/');
    await waitFrames(15);
    const whSwitcherCheck = await evalJS(`(() => {
      const link = document.getElementById('sim-switch-blackhole');
      const nav = link?.closest('nav');
      return {
        exists: Boolean(link),
        inNav: Boolean(nav && nav.getAttribute('aria-label') === 'Simulation switcher'),
        noTabRole: link?.getAttribute('role') !== 'tab' && nav?.getAttribute('role') !== 'tab',
        hrefAttr: link?.getAttribute('href') || '',
        search: window.location.search,
      };
    })()`);
    await captureShot('11_e2e_wormhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const bhBackRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/');
    await waitFrames(15);
    await captureShot('12_e2e_blackhole_back_via_switcher.png');

    const report = {
      diagWebGPU,
      adaptiveStatsWebGPU,
      skyRequestCountInit,
      drawerClosedInitially,
      backendToggleAbsent,
      cameraCheck: { target: targetCamera, applied: camApplied },
      pngBytesWebGPU,
      statsWebGPUInit,
      shots,
      traverse: { traverseStart, traverseEnd, lTrace },
      sliderTest,
      hudHiddenAfterH,
      e2eSwitcher: {
        bhInitDiag: bhInitRes?.diag,
        bhSwitcherCheck,
        whFromSwitchHref: whFromSwitchRes?.href,
        whFromSwitchDiag: whFromSwitchRes?.diag,
        whSwitcherCheck,
        bhBackHref: bhBackRes?.href,
        bhBackDiag: bhBackRes?.diag,
      },
      errors: { consoleErrors, consoleWarnings, exceptions, failedRequests },
    };

    fs.writeFileSync(path.join(SHOT_DIR, 'qa_report.json'), JSON.stringify(report, null, 2));

    console.log('\n=== AUTOMATED WORMHOLE WEBGPU CHROME QA ASSERTIONS ===');
    let qaFail = 0;
    const check = (cond, msg, detail = '') => {
      if (cond) console.log(`  [PASS] ${msg}${detail ? ` — ${detail}` : ''}`);
      else { qaFail++; console.error(`  [FAIL] ${msg}${detail ? ` — ${detail}` : ''}`); }
    };

    check(consoleErrors.length === 0, 'Zero JS console errors', consoleErrors.join(' | '));
    check(exceptions.length === 0, 'Zero uncaught runtime exceptions', exceptions.join(' | '));
    check(failedRequests.length === 0, 'Zero failed HTTP/network requests', failedRequests.join(' | '));

    check(diagWebGPU?.allShadersCompiled === true, 'WebGPU WGSL shaders compiled cleanly');
    check(diagWebGPU?.volumeBaked === true, 'WebGPU baked 128^3 3D volume via compute shader');
    check(diagWebGPU?.skyMapLoaded === true, 'WebGPU uploaded 4K Milky Way sky');
    check(
      !diagWebGPU?.errors || diagWebGPU.errors.length === 0,
      'WebGPU diagnostics report zero renderer errors',
      (diagWebGPU?.errors || []).join(' | ')
    );
    check(
      diagWebGPU?.rendererDiag?.computeRaymarch === true &&
        diagWebGPU?.rendererDiag?.sceneFormat === 'rgba16float' &&
        (adaptiveStatsWebGPU?.flaggedTiles ?? 0) > 0 &&
        (adaptiveStatsWebGPU?.flaggedTiles ?? 0) < (adaptiveStatsWebGPU?.totalTiles ?? 0),
      'Adaptive compute ray-march + dispatchWorkgroupsIndirect flagged selective tiles on rgba16float sceneRt',
      adaptiveStatsWebGPU
        ? `flagged=${adaptiveStatsWebGPU.flaggedTiles}/${adaptiveStatsWebGPU.totalTiles} (${(adaptiveStatsWebGPU.ratio * 100).toFixed(1)}%)`
        : 'no stats'
    );
    check(
      diagWebGPU?.adapterInfo?.isFallbackAdapter === false && /nvidia|blackwell/i.test(String(diagWebGPU?.gpuRenderer || '')),
      'WebGPU running on hardware NVIDIA Blackwell (not SwiftShader)',
      diagWebGPU?.gpuRenderer
    );
    check(drawerClosedInitially === true, 'Controls drawer starts collapsed');
    check(backendToggleAbsent === true, 'Controls drawer omits legacy backend switcher (#ctrl-backend === null)');

    const camAppliedOk =
      Math.abs((camApplied?.l ?? 999) - targetCamera.l) < 0.15 &&
      Math.abs((camApplied?.elevationDeg ?? 999) - targetCamera.elevationDeg) < 0.5 &&
      Math.abs((camApplied?.azimuthDeg ?? 999) - targetCamera.azimuthDeg) < 0.5 &&
      Math.abs((camApplied?.rollDeg ?? 999) - targetCamera.rollDeg) < 0.5;
    check(camAppliedOk, 'Camera pose updates cleanly via setState()');

    check(
      statsWebGPUInit.meanLuma > 5 && statsWebGPUInit.maxLuma > 60,
      'Default WebGPU frame renders non-blank wormhole image',
      `meanLuma=${statsWebGPUInit.meanLuma}, maxLuma=${statsWebGPUInit.maxLuma}`
    );

    // Bi-universal portal rendering verification
    const interStats = shots.interstellar.stats;
    const ellisStats = shots.ellis.stats;
    const univBStats = shots.universe_b.stats;
    check(
      interStats.portalCenter.meanLuma > 6 &&
        interStats.outerField.meanLuma > 2 &&
        interStats.rgbDistanceCenterVsOuter > 15 &&
        interStats.portalCenter.goldTealRatio > 0.2,
      'Bi-universal portal (Interstellar): portal center shows golden-teal Universe B vs outer Universe A Milky Way',
      `centerRGB=[${interStats.portalCenter.rgb}], outerRGB=[${interStats.outerField.rgb}], dist=${interStats.rgbDistanceCenterVsOuter}, goldTeal=${interStats.portalCenter.goldTealRatio}`
    );
    check(
      ellisStats.portalCenter.meanLuma > 6 &&
        ellisStats.rgbDistanceCenterVsOuter > 15 &&
        univBStats.outerField.meanLuma > 5 &&
        Math.hypot(
          interStats.outerField.rgb[0] - univBStats.outerField.rgb[0],
          interStats.outerField.rgb[1] - univBStats.outerField.rgb[1],
          interStats.outerField.rgb[2] - univBStats.outerField.rgb[2]
        ) > 15,
      'Universe B preset swaps outer/portal hemispheres cleanly (Ellis & Universe B verified)',
      `ellisDist=${ellisStats.rgbDistanceCenterVsOuter}, univBOuterRGB=[${univBStats.outerField.rgb}]`
    );

    const allPresetsNonBlank = Object.entries(shots).every(
      ([, s]) => s.stats.meanLuma > 4 && s.stats.maxLuma > 60
    );
    check(allPresetsNonBlank, 'All 6 wormhole presets render crisp non-blank WebGPU frames');

    // Traverse (T) verification
    const crossedZero =
      traverseStart.cam.l > 5.0 &&
      traverseEnd.cam.l < -5.0 &&
      traverseEnd.tel?.region === 'Universe B' &&
      lTrace.some((v) => v > 0) &&
      lTrace.some((v) => v < 0) &&
      lTrace.every((v) => Number.isFinite(v));
    check(
      crossedZero,
      'Traverse (T) smoothly flies across l=0 from Universe A (l>0) into Universe B (l<0)',
      `l: ${traverseStart.cam.l.toFixed(2)} -> ${traverseEnd.cam.l.toFixed(2)} (${traverseEnd.tel?.region})`
    );

    check(sliderTest?.ok === true, 'Live slider input updates wormhole simulator state cleanly');
    check(hudHiddenAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      pngBytesWebGPU > 50000,
      'capturePNG() produces valid PNG Blob (>50KB) on WebGPU',
      `bytes=${pngBytesWebGPU}`
    );

    // E2E Cross-Sim Switcher assertions (clean hrefs, no ?backend=)
    check(
      bhSwitcherCheck?.exists &&
        bhSwitcherCheck?.inNav &&
        bhSwitcherCheck?.noTabRole &&
        bhSwitcherCheck?.hrefAttr === '../../sims/wormhole/' &&
        !bhSwitcherCheck?.hrefAttr.includes('?backend='),
      'blackhole-sim #sim-switch-wormhole points cleanly to ../../sims/wormhole/ (no ?backend=)',
      bhSwitcherCheck?.hrefAttr
    );
    check(
      whFromSwitchRes?.href?.includes('/sims/wormhole/') &&
        !whFromSwitchRes?.href?.includes('?backend=') &&
        whFromSwitchRes?.diag?.allShadersCompiled === true &&
        whFromSwitchRes?.diag?.volumeBaked === true &&
        whFromSwitchRes?.diag?.skyMapLoaded === true &&
        (whFromSwitchRes?.diag?.errors || []).length === 0,
      'Clicking switcher from blackhole-sim navigates cleanly to /sims/wormhole/ running WebGPU',
      whFromSwitchRes?.href
    );
    check(
      whSwitcherCheck?.exists &&
        whSwitcherCheck?.inNav &&
        whSwitcherCheck?.noTabRole &&
        whSwitcherCheck?.hrefAttr === '../../sims/blackhole/' &&
        !whSwitcherCheck?.hrefAttr.includes('?backend=') &&
        whSwitcherCheck?.search === '',
      'wormhole-sim #sim-switch-blackhole points cleanly to ../../sims/blackhole/ (no ?backend=)',
      whSwitcherCheck?.hrefAttr
    );
    check(
      bhBackRes?.href?.includes('/sims/blackhole/') &&
        !bhBackRes?.href?.includes('?backend=') &&
        bhBackRes?.diag?.allShadersCompiled === true &&
        bhBackRes?.diag?.volumeBaked === true &&
        bhBackRes?.diag?.skyMapLoaded === true &&
        (bhBackRes?.diag?.errors || []).length === 0,
      'Clicking switcher back from wormhole-sim returns cleanly to /sims/blackhole/ running WebGPU',
      bhBackRes?.href
    );

    console.log(`\nQA REPORT WRITTEN: ${path.join(SHOT_DIR, 'qa_report.json')}`);
    process.exitCode = qaFail > 0 ? 1 : 0;
  } finally {
    await cdp.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('FATAL QA ERROR:', err);
  process.exit(1);
});
