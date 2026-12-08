#!/usr/bin/env node
/**
 * Binary BH (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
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

  const { server, port, getSkyRequestCount } = await startStaticServer({ preferredPort: 8783 });
  const debugPort = 9550 + Math.floor(Math.random() * 400);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: VIEWPORT_W,
    viewportH: VIEWPORT_H,
    profilePrefix: 'binary-bh-webgpu-qa-',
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

    const waitForReady = async (
      globalVar = '__BINARY_BH__',
      expectedPath = '/sims/binary/',
      { requireTidal = globalVar === '__BINARY_BH__', maxMs = 20000 } = {}
    ) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        try {
          const res = await evalJS(`(() => {
            const api = window[${JSON.stringify(globalVar)}];
            const d = api?.getDiagnostics?.();
            return { path: window.location.pathname, href: window.location.href, d };
          })()`);
          if (
            res?.path?.includes(expectedPath) &&
            res?.d &&
            res.d.allShadersCompiled === true &&
            res.d.volumeBaked === true &&
            res.d.skyMapLoaded === true &&
            (!requireTidal || res.d.tidalComputed === true)
          ) {
            return res;
          }
        } catch {
          // Execution context resets briefly during cross-page navigation
        }
        await sleep(120);
      }
      return await evalJS(`(() => ({
        path: window.location.pathname,
        href: window.location.href,
        d: window[${JSON.stringify(globalVar)}]?.getDiagnostics?.() || null,
      }))()`).catch(() => null);
    };

    const waitForSamples = async (targetSamples = 20, maxMs = 5000) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const d = await evalJS(`window.__BINARY_BH__?.getDiagnostics?.()`);
        if (d && (d.samples ?? 0) >= targetSamples) return d;
        await sleep(120);
      }
      return await evalJS(`window.__BINARY_BH__?.getDiagnostics?.()`);
    };

    const captureShot = async (filename) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const outPath = path.join(SHOT_DIR, filename);
      fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
      return { outPath, base64: data };
    };

    const analyzePng = async (base64) => {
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
          let sumLuma = 0, maxLuma = 0, darkCorePixels = 0;
          let leftDark = 0, rightDark = 0, diskBrightPixels = 0;

          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const i = (y * width + x) * 4;
              const r = data[i], g = data[i + 1], b = data[i + 2];
              const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
              sumLuma += luma;
              if (luma > maxLuma) maxLuma = luma;

              const dx = (x - cx) / height;
              const dy = (y - cy) / height;
              if (Math.abs(dx) < 0.30 && Math.abs(dy) < 0.24) {
                if (luma < 14) {
                  darkCorePixels++;
                  if (dx < -0.015) leftDark++;
                  else if (dx > 0.015) rightDark++;
                }
                if (luma > 90) diskBrightPixels++;
              }
            }
          }

          return {
            width,
            height,
            meanLuma: +(sumLuma / (width * height)).toFixed(2),
            maxLuma: +maxLuma.toFixed(1),
            darkCorePixels,
            leftDark,
            rightDark,
            diskBrightPixels,
          };
        })()`,
        true
      );
    };

    // 1. Default /sims/binary/ boot on WebGPU
    const baseUrl = `http://127.0.0.1:${port}/sims/binary/`;
    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const initRes = await waitForReady('__BINARY_BH__', '/sims/binary/', { requireTidal: true });
    const diagWebGPU = initRes?.d;
    await waitFrames(30);
    await evalJS(`window.__BINARY_BH__.setState({ paused: false, autoOrbit: true })`);
    await sleep(1200);
    const liveFpsWebGPU = await evalJS(`window.__BINARY_BH__.getTelemetry().fps`);
    const skyRequestCountInit = getSkyRequestCount();
    const pngBytesWebGPU = await evalJS(`(async () => {
      const b = await window.__BINARY_BH__.capturePNG();
      return b ? b.size : 0;
    })()`, true);

    const drawerClosedInitially = await evalJS(`(() => {
      const drawer = document.getElementById('controls-drawer');
      return !!drawer && drawer.getAttribute('aria-hidden') === 'true' && drawer.inert === true && !drawer.classList.contains('is-open');
    })()`);

    const s1 = await captureShot('01_webgpu_default_hud.png');
    const statsWebGPUInit = await analyzePng(s1.base64);
    console.log('Captured 01_webgpu_default_hud.png', { liveFpsWebGPU, ...statsWebGPUInit });

    // 2. Open Controls drawer, verify WebGPU-only UI, slider, camera & hotkey H
    console.log('2. Opening Controls drawer & verifying WebGPU-only UI, slider, camera & hotkey H...');
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');
    console.log('Captured 02_controls_drawer_webgpu.png');

    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-massRatio');
      if (!target) return { ok: false };
      const before = JSON.parse(JSON.stringify(window.__BINARY_BH__.getState()));
      const origVal = target.value;
      target.value = '0.45';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = JSON.parse(JSON.stringify(window.__BINARY_BH__.getState()));
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: Math.abs(before.massRatio - after.massRatio) > 0.1 };
    })()`);

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(300);

    // Non-default camera pose API verification
    const targetCamera = { radius: 28.0, elevationDeg: 18.0, azimuthDeg: 28.0, rollDeg: -2.0 };
    await evalJS(`window.__BINARY_BH__.setState({
      paused: true,
      autoOrbit: false,
      camera: ${JSON.stringify(targetCamera)}
    })`);
    await waitFrames(4);
    const camApplied = await evalJS(`window.__BINARY_BH__.getState().camera`);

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
    await pressKey('h', 'KeyH', 72);
    const hudHiddenAfterH = await evalJS(`!!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await pressKey('h', 'KeyH', 72);
    await waitFrames(4);

    // 3. Capture all 6 presets on WebGPU
    console.log('3. Capturing all 6 presets on WebGPU...');
    const capturePreset = async (presetId, filename, targetSamples = 20) => {
      await evalJS(`
        window.__BINARY_BH__.selectPreset('${presetId}', true);
        window.__BINARY_BH__.setState({ paused: true, autoOrbit: false });
      `);
      await waitFrames(6);
      const d = await waitForSamples(targetSamples, 5000);
      await waitFrames(4);
      const shot = await captureShot(filename);
      const stats = await analyzePng(shot.base64);
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, darkCore=${stats.darkCorePixels}, diskBright=${stats.diskBrightPixels})`);
      return { file: shot.outPath, samples: d?.samples, stats };
    };

    const shots = {};
    shots.equal_mass = await capturePreset('equal_mass', '03_equal_mass_webgpu.png', 20);
    shots.emri = await capturePreset('emri', '04_emri_webgpu.png', 20);
    shots.eyebrows = await capturePreset('eyebrows', '05_eyebrows_webgpu.png', 20);
    shots.tidal_bridges = await capturePreset('tidal_bridges', '06_tidal_bridges_webgpu.png', 20);
    shots.pre_merger = await capturePreset('pre_merger', '07_pre_merger_webgpu.png', 20);
    shots.vacuum = await capturePreset('vacuum', '08_vacuum_webgpu.png', 20);

    // 4. E2E Cross-Sim Switcher (clean hrefs, no ?backend=)
    console.log('4. Testing 3-sim switcher E2E (clean URLs, WebGPU)...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const bh = document.getElementById('sim-switch-blackhole');
      const wh = document.getElementById('sim-switch-wormhole');
      return {
        hasNav: Boolean(nav),
        noTabRole: nav?.getAttribute('role') !== 'tab' && bh?.getAttribute('role') !== 'tab',
        currentId: cur?.id,
        bhHref: bh?.getAttribute('href'),
        whHref: wh?.getAttribute('href'),
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const blackholeSwitchRes = await waitForReady('__GARGANTUA__', '/sims/blackhole/', { requireTidal: false });
    await waitFrames(12);
    await captureShot('09_e2e_blackhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-binary')?.click()`);
    const binaryBackRes = await waitForReady('__BINARY_BH__', '/sims/binary/', { requireTidal: true });
    await waitFrames(10);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const wormholeSwitchRes = await waitForReady('__WORMHOLE__', '/sims/wormhole/', { requireTidal: false });
    await waitFrames(12);
    await captureShot('10_e2e_wormhole_via_switcher.png');

    const report = {
      diagWebGPU,
      liveFpsWebGPU,
      skyRequestCountInit,
      drawerClosedInitially,
      backendToggleAbsent,
      cameraCheck: { target: targetCamera, applied: camApplied },
      pngBytesWebGPU,
      statsWebGPUInit,
      shots,
      sliderTest,
      hudHiddenAfterH,
      switcherCheck,
      e2eSwitcher: {
        blackholeSwitchHref: blackholeSwitchRes?.href,
        diagBlackholeSwitch: blackholeSwitchRes?.d,
        binaryBackHref: binaryBackRes?.href,
        diagBinaryBack: binaryBackRes?.d,
        wormholeSwitchHref: wormholeSwitchRes?.href,
        diagWormholeSwitch: wormholeSwitchRes?.d,
      },
      errors: { consoleErrors, consoleWarnings, exceptions, failedRequests },
    };

    fs.writeFileSync(path.join(SHOT_DIR, 'qa_report.json'), JSON.stringify(report, null, 2));

    console.log('\n=== AUTOMATED BINARY BH WEBGPU CHROME QA ASSERTIONS ===');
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
    check(diagWebGPU?.tidalComputed === true, 'WebGPU computed 384x384 rgba16float tidal field');
    check(diagWebGPU?.skyMapLoaded === true, 'WebGPU uploaded 4K Milky Way sky');
    check(
      !diagWebGPU?.errors || diagWebGPU.errors.length === 0,
      'WebGPU diagnostics report zero renderer errors',
      (diagWebGPU?.errors || []).join(' | ')
    );
    check(
      diagWebGPU?.adapterInfo?.isFallbackAdapter === false && /nvidia|blackwell/i.test(String(diagWebGPU?.gpuRenderer || '')),
      'WebGPU running on hardware NVIDIA Blackwell (not SwiftShader)',
      diagWebGPU?.gpuRenderer
    );
    check(drawerClosedInitially === true, 'Controls drawer starts collapsed');
    check(backendToggleAbsent === true, 'Controls drawer omits legacy backend switcher (#ctrl-backend === null)');

    const camAppliedOk =
      Math.abs((camApplied?.radius ?? 999) - targetCamera.radius) < 0.1 &&
      Math.abs((camApplied?.elevationDeg ?? 999) - targetCamera.elevationDeg) < 0.5 &&
      Math.abs((camApplied?.azimuthDeg ?? 999) - targetCamera.azimuthDeg) < 0.5 &&
      Math.abs((camApplied?.rollDeg ?? 999) - targetCamera.rollDeg) < 0.5;
    check(camAppliedOk, 'Camera pose updates cleanly via setState()');
    check(liveFpsWebGPU >= 20, 'WebGPU High quality runs smoothly (>= 20 FPS)', `fps=${liveFpsWebGPU}`);
    check(
      statsWebGPUInit.meanLuma > 5 && statsWebGPUInit.darkCorePixels > 100,
      'Default WebGPU frame renders non-blank binary black hole image',
      `meanLuma=${statsWebGPUInit.meanLuma}, darkCore=${statsWebGPUInit.darkCorePixels}`
    );

    check(
      shots.equal_mass.stats.darkCorePixels > 200 && shots.equal_mass.stats.leftDark > 40 && shots.equal_mass.stats.rightDark > 40,
      'Equal-Mass preset renders twin dark BH horizon shadows',
      `leftDark=${shots.equal_mass.stats.leftDark}, rightDark=${shots.equal_mass.stats.rightDark}`
    );
    check(
      shots.tidal_bridges.stats.diskBrightPixels > 8000 && shots.tidal_bridges.stats.meanLuma > shots.vacuum.stats.meanLuma,
      'Tidal Gas Bridges preset renders luminous circumbinary disk, bridges & mini-disks',
      `diskBright=${shots.tidal_bridges.stats.diskBrightPixels}, tidalMean=${shots.tidal_bridges.stats.meanLuma} vs vacMean=${shots.vacuum.stats.meanLuma}`
    );
    check(
      shots.vacuum.stats.darkCorePixels > 250 && shots.vacuum.stats.meanLuma > 4.0,
      'Pure Vacuum Binary preset renders twin vacuum horizon shadows against Milky Way',
      `darkCore=${shots.vacuum.stats.darkCorePixels}, meanLuma=${shots.vacuum.stats.meanLuma}`
    );

    check(sliderTest?.ok === true, 'Live slider input updates simulator state cleanly');
    check(hudHiddenAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      pngBytesWebGPU > 50000,
      'capturePNG() produces valid PNG Blob (>50KB) on WebGPU',
      `bytes=${pngBytesWebGPU}`
    );
    check(
      switcherCheck?.hasNav &&
        switcherCheck?.noTabRole &&
        switcherCheck?.currentId === 'sim-switch-binary' &&
        switcherCheck?.bhHref === '../../sims/blackhole/' &&
        switcherCheck?.whHref === '../../sims/wormhole/' &&
        !switcherCheck?.bhHref?.includes('?backend=') &&
        !switcherCheck?.whHref?.includes('?backend='),
      '3-simulator navbar switcher uses aria-current="page" and clean relative hrefs (no ?backend=)',
      `bhHref=${switcherCheck?.bhHref}, whHref=${switcherCheck?.whHref}`
    );
    check(
      blackholeSwitchRes?.href?.includes('/sims/blackhole/') &&
        !blackholeSwitchRes?.href?.includes('?backend=') &&
        blackholeSwitchRes?.d?.allShadersCompiled === true &&
        blackholeSwitchRes?.d?.volumeBaked === true &&
        blackholeSwitchRes?.d?.skyMapLoaded === true &&
        (blackholeSwitchRes?.d?.errors || []).length === 0 &&
        binaryBackRes?.href?.includes('/sims/binary/') &&
        !binaryBackRes?.href?.includes('?backend=') &&
        binaryBackRes?.d?.allShadersCompiled === true &&
        binaryBackRes?.d?.tidalComputed === true &&
        binaryBackRes?.d?.skyMapLoaded === true &&
        (binaryBackRes?.d?.errors || []).length === 0 &&
        wormholeSwitchRes?.href?.includes('/sims/wormhole/') &&
        !wormholeSwitchRes?.href?.includes('?backend=') &&
        wormholeSwitchRes?.d?.allShadersCompiled === true &&
        wormholeSwitchRes?.d?.volumeBaked === true &&
        wormholeSwitchRes?.d?.skyMapLoaded === true &&
        (wormholeSwitchRes?.d?.errors || []).length === 0,
      'E2E 3-simulator switcher boots cleanly on WebGPU across Binary BH <-> Black Hole <-> Wormhole'
    );

    console.log(`\nQA REPORT WRITTEN: ${path.join(SHOT_DIR, 'qa_report.json')}`);
    process.exitCode = qaFail > 0 ? 1 : 0;
  } catch (err) {
    console.error('QA RUN FAILED:', err);
    console.error('Console Errors:', consoleErrors);
    console.error('Exceptions:', exceptions);
    console.error('Failed Requests:', failedRequests);
    throw err;
  } finally {
    await cdp.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('FATAL QA ERROR:', err);
  process.exit(1);
});
