#!/usr/bin/env node
/**
 * Supernova Remnant (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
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

  const { server, port } = await startStaticServer({ preferredPort: 8785 });
  const debugPort = 9550 + Math.floor(Math.random() * 400);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: VIEWPORT_W,
    viewportH: VIEWPORT_H,
    profilePrefix: 'supernova-qa-',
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
      globalVar = '__SUPERNOVA__',
      expectedPath = '/sims/supernova/',
      maxMs = 15000
    ) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const res = await evalJS(`(() => {
          const api = window['${globalVar}'];
          const d = api?.getDiagnostics?.();
          return { path: window.location.pathname, d };
        })()`);
        if (
          res?.path?.includes(expectedPath) &&
          res?.d &&
          res.d.allShadersCompiled === true &&
          res.d.volumeBaked === true &&
          res.d.skyMapLoaded === true
        ) {
          return res.d;
        }
        await sleep(120);
      }
      return await evalJS(`window['${globalVar}']?.getDiagnostics?.()`);
    };

    const waitForSamples = async (targetSamples = 20, maxMs = 6000) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const d = await evalJS(`window.__SUPERNOVA__?.getDiagnostics?.()`);
        if (d && (d.samples ?? 0) >= targetSamples) return d;
        await sleep(120);
      }
      return await evalJS(`window.__SUPERNOVA__?.getDiagnostics?.()`);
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
          let sumLuma = 0, sumLuma2 = 0, maxLuma = 0;
          let nonBlackPixels = 0, centerSumLuma = 0, centerCount = 0;
          let tealPixels = 0, goldWarmPixels = 0;
          const thumb = [];

          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const i = (y * width + x) * 4;
              const r = data[i], g = data[i + 1], b = data[i + 2];
              const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
              sumLuma += luma;
              sumLuma2 += luma * luma;
              if (luma > maxLuma) maxLuma = luma;
              if (luma > 10) nonBlackPixels++;

              if (g > r + 10 && b > r + 10 && luma > 25) tealPixels++;
              if (r > b + 20 && luma > 25) goldWarmPixels++;

              const dx = (x - cx) / height;
              const dy = (y - cy) / height;
              if (dx * dx + dy * dy < 0.16 * 0.16) {
                centerCount++;
                centerSumLuma += luma;
              }
            }
          }

          const total = Math.max(width * height, 1);
          const mean = sumLuma / total;
          const variance = Math.max(sumLuma2 / total - mean * mean, 0);

          // Downsampled 16x9 fingerprint for fast image diffing
          for (let gy = 0; gy < 9; gy++) {
            for (let gx = 0; gx < 16; gx++) {
              const sx = Math.floor(((gx + 0.5) / 16) * width);
              const sy = Math.floor(((gy + 0.5) / 9) * height);
              const idx = (sy * width + sx) * 4;
              thumb.push(data[idx], data[idx + 1], data[idx + 2]);
            }
          }

          return {
            width,
            height,
            meanLuma: +mean.toFixed(2),
            stdLuma: +Math.sqrt(variance).toFixed(2),
            maxLuma: +maxLuma.toFixed(1),
            centerMeanLuma: +(centerSumLuma / Math.max(centerCount, 1)).toFixed(2),
            nonBlackPixels,
            tealPixels,
            goldWarmPixels,
            thumb,
          };
        })()`,
        true
      );
    };

    const imageMeanAbsDiff = (statsA, statsB) => {
      const a = statsA?.thumb || [];
      const b = statsB?.thumb || [];
      const n = Math.min(a.length, b.length);
      if (!n) return 0;
      let diff = 0;
      for (let i = 0; i < n; i++) diff += Math.abs(a[i] - b[i]);
      return +(diff / n).toFixed(2);
    };

    const pressKey = async (key, code, keyCode) => {
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
        text: key,
      });
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
      await sleep(220);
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

    const baseUrl = `http://127.0.0.1:${port}/sims/supernova/`;
    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady();
    await waitFrames(30);

    const drawerClosedInitially = await evalJS(`(() => {
      const drawer = document.getElementById('controls-drawer');
      return !!drawer && drawer.getAttribute('aria-hidden') === 'true' && drawer.inert === true && !drawer.classList.contains('is-open');
    })()`);

    const s1 = await captureShot('01_default_hud_webgpu.png');
    const statsInit = await analyzePng(s1.base64);
    console.log('Captured 01_default_hud_webgpu.png', {
      meanLuma: statsInit.meanLuma,
      tealPixels: statsInit.tealPixels,
      goldWarmPixels: statsInit.goldWarmPixels,
    });

    // Open Controls drawer and confirm no backend toggle exists
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(350);
    const backendToggleAbsent = await evalJS(`document.getElementById('ctrl-backend') === null`);
    await captureShot('02_controls_drawer_webgpu.png');
    console.log('Captured 02_controls_drawer_webgpu.png', { backendToggleAbsent });

    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(300);

    // Measure live WebGPU FPS
    await evalJS(`window.__SUPERNOVA__.setState({ paused: false, autoOrbit: true })`);
    await sleep(1200);
    const liveFpsWebGPU = await evalJS(`window.__SUPERNOVA__.getTelemetry().fps`);

    const pngBytesWebGPU = await evalJS(`(async () => {
      const b = await window.__SUPERNOVA__.capturePNG();
      return b ? b.size : 0;
    })()`, true);

    const capturePreset = async (presetId, filename, targetSamples = 20) => {
      await evalJS(`
        window.__SUPERNOVA__.selectPreset('${presetId}', true);
        window.__SUPERNOVA__.setState({ paused: true, autoOrbit: false });
      `);
      await waitFrames(6);
      const d = await waitForSamples(targetSamples, 6000);
      await waitFrames(4);
      const tel = await evalJS(`window.__SUPERNOVA__.getTelemetry()`);
      const shot = await captureShot(filename);
      const stats = await analyzePng(shot.base64);
      console.log(
        `Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, std=${stats.stdLuma}, Rsh=${tel?.shockRadiusLy?.toFixed?.(2)}, tau=${tel?.opticalDepth?.toFixed?.(2)})`
      );
      return { file: shot.outPath, samples: d?.samples, tel, stats };
    };

    const shots = {};
    shots.breakout = await capturePreset('breakout', '03_breakout_webgpu.png', 20);
    shots.sn1987a = await capturePreset('sn1987a', '04_sn1987a_webgpu.png', 20);
    shots.crab = await capturePreset('crab', '05_crab_webgpu.png', 20);
    shots.veil = await capturePreset('veil', '06_veil_webgpu.png', 20);
    shots.hubble_sho = await capturePreset('hubble_sho', '07_hubble_sho_webgpu.png', 20);
    shots.pulsar_cathedral = await capturePreset('pulsar_cathedral', '08_pulsar_cathedral_webgpu.png', 20);

    // 3. Test 3 spectral palettes: Hubble SHO (0), True Color (1), Chandra/JWST (2)
    console.log('3. Testing 3 emission palettes (SHO / True Color / Chandra-JWST) via Controls drawer...');
    await evalJS(`
      window.__SUPERNOVA__.selectPreset('crab', true);
      window.__SUPERNOVA__.setState({ paused: true, autoOrbit: false });
      document.getElementById('controls-toggle')?.click();
    `);
    await sleep(300);
    await evalJS(`document.getElementById('ctrl-paletteMode-0')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const shoUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      shoChecked: document.getElementById('ctrl-paletteMode-0')?.getAttribute('aria-checked'),
      trueChecked: document.getElementById('ctrl-paletteMode-1')?.getAttribute('aria-checked'),
      chandraChecked: document.getElementById('ctrl-paletteMode-2')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    const shoDiag = await waitForSamples(20, 6000);
    await waitFrames(4);
    const s9 = await captureShot('09_palette_hubble_sho_webgpu.png');
    const statsPaletteSHO = await analyzePng(s9.base64);
    const paletteDiff = imageMeanAbsDiff(shots.crab.stats, statsPaletteSHO);

    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(250);
    await evalJS(`document.getElementById('ctrl-paletteMode-2')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const chandraUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      chandraChecked: document.getElementById('ctrl-paletteMode-2')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const s9b = await captureShot('09b_palette_chandra_jwst_webgpu.png');
    const statsPaletteChandra = await analyzePng(s9b.base64);
    const chandraDiff = imageMeanAbsDiff(shots.crab.stats, statsPaletteChandra);
    console.log(
      `Captured palette shots (samples=${shoDiag?.samples}, shoDiff=${paletteDiff}, chandraDiff=${chandraDiff})`
    );

    // Toggle back to True Color Broadband
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(250);
    await evalJS(`document.getElementById('ctrl-paletteMode-1')?.click()`);
    await sleep(120);
    await waitFrames(4);
    const trueColorUiCheck = await evalJS(`({
      paletteMode: window.__SUPERNOVA__.getState().paletteMode,
      shoChecked: document.getElementById('ctrl-paletteMode-0')?.getAttribute('aria-checked'),
      trueChecked: document.getElementById('ctrl-paletteMode-1')?.getAttribute('aria-checked'),
      drawerMeta: document.getElementById('drawer-physics-meta')?.textContent?.trim(),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);

    // 4. Test interior W/S fly-through (origin-safe r -> 0 crossing, non-black & NaN-free)
    console.log('4. Testing interior W/S fly-through through the remnant shell...');
    await evalJS(`
      document.activeElement?.blur?.();
      window.__SUPERNOVA__.selectPreset('pulsar_cathedral', true);
      window.__SUPERNOVA__.setState({
        paused: false,
        autoOrbit: false,
        camera: { distance: 3.0, pivot: [0, 0, 0], azimuthDeg: 0, elevationDeg: 0, rollDeg: 0, lookYawDeg: 0, lookPitchDeg: 0 }
      });
    `);
    await waitFrames(6);
    const camBeforeFly = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const shotFlyBefore = await cdp.send('Page.captureScreenshot', { format: 'png' });
    const statsFlyBefore = await analyzePng(shotFlyBefore.data);

    await holdKey('w', 'KeyW', 87, 1600);
    await waitFrames(8);
    const camAfterW = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const telAfterW = await evalJS(`window.__SUPERNOVA__.getTelemetry()`);
    await evalJS(`window.__SUPERNOVA__.setState({ paused: true, autoOrbit: false })`);
    await waitForSamples(12, 4000);
    await waitFrames(4);
    const s10 = await captureShot('10_interior_flythrough_w_webgpu.png');
    const statsFlyW = await analyzePng(s10.base64);
    const flyDiffW = imageMeanAbsDiff(statsFlyBefore, statsFlyW);
    console.log(
      `Captured 10_interior_flythrough_w_webgpu.png (posZ: ${camBeforeFly.pos[2].toFixed(2)} -> ${camAfterW.pos[2].toFixed(2)}, meanLuma=${statsFlyW.meanLuma}, std=${statsFlyW.stdLuma}, diff=${flyDiffW})`
    );

    await evalJS(`window.__SUPERNOVA__.setState({ paused: false, autoOrbit: false })`);
    await waitFrames(4);
    await holdKey('s', 'KeyS', 83, 1000);
    await waitFrames(8);
    const camAfterS = await evalJS(`window.__SUPERNOVA__.getState().camera`);
    const telAfterS = await evalJS(`window.__SUPERNOVA__.getTelemetry()`);
    const shotFlyS = await cdp.send('Page.captureScreenshot', { format: 'png' });
    const statsFlyS = await analyzePng(shotFlyS.data);

    // 5. Test live log slider (#ctrl-shockAge), Detonate/Evolve, and H HUD toggle
    console.log('5. Testing live slider (#ctrl-shockAge), Detonate/Evolve, and H HUD toggle...');
    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-shockAge');
      if (!target) return { ok: false };
      const before = window.__SUPERNOVA__.getState().shockAge;
      const origVal = target.value;
      target.value = '0.92';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = window.__SUPERNOVA__.getState().shockAge;
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: after > 1000 && Math.abs(before - after) > 200, before, after };
    })()`);

    await evalJS(`window.__SUPERNOVA__.detonate()`);
    const ageAtDetonateStart = await evalJS(`window.__SUPERNOVA__.getState().shockAge`);
    await sleep(900);
    const evolveStateMid = await evalJS(`({
      evolving: window.__SUPERNOVA__.getState().evolving,
      shockAge: window.__SUPERNOVA__.getState().shockAge,
    })`);
    await evalJS(`window.__SUPERNOVA__.stopEvolution()`);

    await evalJS(`document.activeElement?.blur?.()`);
    await pressKey('h', 'KeyH', 72);
    const hudHiddenAfterH = await evalJS(`!!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await pressKey('h', 'KeyH', 72);
    const hudRestoredAfterH = await evalJS(`!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await waitFrames(4);

    // 6. 5-Simulator Switcher E2E
    console.log('6. Testing 5-sim switcher E2E...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const bh = document.getElementById('sim-switch-blackhole');
      const wh = document.getElementById('sim-switch-wormhole');
      const bin = document.getElementById('sim-switch-binary');
      const warp = document.getElementById('sim-switch-warp');
      return {
        hasNav: Boolean(nav),
        noTabRole: nav?.getAttribute('role') !== 'tab' && bh?.getAttribute('role') !== 'tab',
        currentId: cur?.id,
        bhHref: bh?.getAttribute('href'),
        whHref: wh?.getAttribute('href'),
        binHref: bin?.getAttribute('href'),
        warpHref: warp?.getAttribute('href'),
      };
    })()`);

    await evalJS(`document.getElementById('sim-switch-blackhole')?.click()`);
    const diagBlackholeSwitch = await waitForReady('__GARGANTUA__', '/sims/blackhole/');
    await waitFrames(12);
    await captureShot('11_e2e_blackhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-supernova')?.click()`);
    const diagSupernovaFromBH = await waitForReady('__SUPERNOVA__', '/sims/supernova/');
    await waitFrames(10);

    await evalJS(`document.getElementById('sim-switch-wormhole')?.click()`);
    const diagWormholeSwitch = await waitForReady('__WORMHOLE__', '/sims/wormhole/');
    await waitFrames(12);
    await captureShot('12_e2e_wormhole_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-binary')?.click()`);
    const diagBinarySwitch = await waitForReady('__BINARY_BH__', '/sims/binary/');
    await waitFrames(12);
    await captureShot('13_e2e_binary_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-warp')?.click()`);
    const diagWarpSwitch = await waitForReady('__WARP_DRIVE__', '/sims/warp/');
    await waitFrames(12);
    await captureShot('14_e2e_warp_via_switcher.png');

    await evalJS(`document.getElementById('sim-switch-supernova')?.click()`);
    const diagSupernovaFromWarp = await waitForReady('__SUPERNOVA__', '/sims/supernova/');
    await waitFrames(10);

    const report = {
      diagWebGPU,
      liveFpsWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      pngBytesWebGPU,
      statsInit,
      shots,
      paletteToggle: {
        shoUiCheck,
        chandraUiCheck,
        trueColorUiCheck,
        statsPaletteSHO,
        statsPaletteChandra,
        paletteDiff,
        chandraDiff,
      },
      evolveTest: {
        ageAtDetonateStart,
        evolveStateMid,
      },
      flythroughTest: {
        camBeforeFly,
        camAfterW,
        camAfterS,
        telAfterW,
        telAfterS,
        statsFlyBefore,
        statsFlyW,
        statsFlyS,
        flyDiffW,
      },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck,
      e2eSwitchChain: {
        diagBlackholeSwitch,
        diagSupernovaFromBH,
        diagWormholeSwitch,
        diagBinarySwitch,
        diagWarpSwitch,
        diagSupernovaFromWarp,
      },
      errors: { consoleErrors, consoleWarnings, exceptions, failedRequests },
    };

    fs.writeFileSync(path.join(SHOT_DIR, 'qa_report.json'), JSON.stringify(report, null, 2));

    console.log('\n=== AUTOMATED SUPERNOVA CHROME QA ASSERTIONS ===');
    let qaFail = 0;
    const check = (cond, msg, detail = '') => {
      if (cond) console.log(`  [PASS] ${msg}${detail ? ` — ${detail}` : ''}`);
      else {
        qaFail++;
        console.error(`  [FAIL] ${msg}${detail ? ` — ${detail}` : ''}`);
      }
    };

    check(consoleErrors.length === 0, 'Zero JS console errors', consoleErrors.join(' | '));
    check(exceptions.length === 0, 'Zero uncaught runtime exceptions', exceptions.join(' | '));
    check(failedRequests.length === 0, 'Zero failed HTTP/network requests', failedRequests.join(' | '));

    check(diagWebGPU?.allShadersCompiled === true, 'WebGPU WGSL shaders compiled cleanly');
    check(diagWebGPU?.volumeBaked === true, 'WebGPU baked 128^3 3D volume via compute shader');
    check(diagWebGPU?.skyMapLoaded === true, 'WebGPU uploaded 4K Milky Way sky');
    check(
      diagWebGPU?.adapterInfo?.isFallbackAdapter === false && /nvidia|blackwell|rtx|geforce/i.test(String(diagWebGPU?.gpuRenderer || '')),
      'WebGPU running on hardware NVIDIA GPU (not SwiftShader)',
      diagWebGPU?.gpuRenderer
    );
    check(drawerClosedInitially === true, 'Controls drawer starts collapsed');
    check(backendToggleAbsent === true, 'Controls drawer has no legacy #ctrl-backend toggle');
    check(
      statsInit.meanLuma > 3.0 && statsInit.maxLuma > 80 && statsInit.stdLuma > 2.0,
      'Initial default HUD frame renders bright non-blank WebGPU image',
      `meanLuma=${statsInit.meanLuma}, maxLuma=${statsInit.maxLuma}, std=${statsInit.stdLuma}`
    );
    check(liveFpsWebGPU >= 20, 'WebGPU runs smoothly (>= 20 FPS)', `fps=${liveFpsWebGPU}`);

    for (const [key, shot] of Object.entries(shots)) {
      check(
        shot.stats.meanLuma > 3.0 && shot.stats.maxLuma > 80 && shot.stats.stdLuma > 2.0,
        `Preset '${key}' renders bright non-blank WebGPU image`,
        `meanLuma=${shot.stats.meanLuma}, maxLuma=${shot.stats.maxLuma}, std=${shot.stats.stdLuma}`
      );
    }

    const rBreakout = shots.breakout.tel?.shockRadiusLy ?? 0;
    const rSn87 = shots.sn1987a.tel?.shockRadiusLy ?? 0;
    const rPulsar = shots.pulsar_cathedral.tel?.shockRadiusLy ?? 0;
    const rCrab = shots.crab.tel?.shockRadiusLy ?? 0;
    const rVeil = shots.veil.tel?.shockRadiusLy ?? 0;
    const vBreakout = shots.breakout.tel?.expansionVelocityKms ?? 0;
    const vCrab = shots.crab.tel?.expansionVelocityKms ?? 0;
    const vVeil = shots.veil.tel?.expansionVelocityKms ?? 0;
    const tauSho = shots.hubble_sho.tel?.opticalDepth ?? 0;
    const tauVeil = shots.veil.tel?.opticalDepth ?? 0;
    check(
      rVeil > rCrab && rCrab > rPulsar && rPulsar > rSn87 && rSn87 > rBreakout &&
        vBreakout > vCrab && vCrab > vVeil && tauSho > tauVeil,
      'Sedov-Taylor shock radius, expansion velocity & optical depth ordering hold across lifecycle presets',
      `Rsh=[${rBreakout.toExponential(2)}, ${rSn87.toFixed(2)}, ${rPulsar.toFixed(2)}, ${rCrab.toFixed(2)}, ${rVeil.toFixed(2)}] ly, tau=[Veil=${tauVeil.toFixed(2)}, SHO=${tauSho.toFixed(2)}]`
    );

    check(
      shoUiCheck?.paletteMode === 0 &&
        shoUiCheck?.shoChecked === 'true' &&
        /hubble\s*sho/i.test(shoUiCheck?.drawerMeta || '') &&
        chandraUiCheck?.paletteMode === 2 &&
        chandraUiCheck?.chandraChecked === 'true' &&
        /chandra/i.test(chandraUiCheck?.drawerMeta || '') &&
        trueColorUiCheck?.paletteMode === 1 &&
        trueColorUiCheck?.trueChecked === 'true' &&
        /true\s*color/i.test(trueColorUiCheck?.drawerMeta || '') &&
        statsPaletteSHO.meanLuma > 3.0 &&
        statsPaletteChandra.meanLuma > 3.0 &&
        paletteDiff > 2.5 &&
        chandraDiff > 2.5,
      'Palette toggle (Hubble SHO <-> True Color <-> Chandra/JWST) updates UI, state & rendered image distinctly',
      `shoDiff=${paletteDiff}, chandraDiff=${chandraDiff}, meta='${chandraUiCheck?.drawerMeta}'`
    );

    check(
      evolveStateMid?.evolving === true && evolveStateMid?.shockAge > ageAtDetonateStart * 2.0,
      'Detonate & Evolve advances shockAge smoothly across the logarithmic lifecycle',
      `age: ${ageAtDetonateStart} -> ${evolveStateMid?.shockAge}`
    );

    const flyFinite =
      camAfterW?.pos?.every(Number.isFinite) &&
      camAfterS?.pos?.every(Number.isFinite) &&
      Number.isFinite(telAfterW?.shockRadiusLy) &&
      Number.isFinite(telAfterS?.opticalDepth);
    check(
      flyFinite &&
        camAfterW.pos[2] < camBeforeFly.pos[2] - 1.0 &&
        camAfterS.pos[2] > camAfterW.pos[2] + 0.5 &&
        statsFlyW.meanLuma > 3.0 &&
        statsFlyW.maxLuma > 60 &&
        statsFlyW.stdLuma > 2.0 &&
        statsFlyS.meanLuma > 3.0 &&
        statsFlyS.maxLuma > 60 &&
        flyDiffW > 1.5,
      'Interior W/S fly-through moves smoothly along ray through remnant with non-black, NaN-free frames',
      `posZ=[${camBeforeFly?.pos?.[2]?.toFixed?.(2)} -> W:${camAfterW?.pos?.[2]?.toFixed?.(2)} -> S:${camAfterS?.pos?.[2]?.toFixed?.(2)}], lumaW=${statsFlyW.meanLuma}, diffW=${flyDiffW}`
    );

    check(sliderTest?.ok === true, 'Live #ctrl-shockAge slider updates simulator state cleanly');
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      pngBytesWebGPU > 50000,
      'capturePNG() produces a valid WebGPU PNG Blob',
      `bytes=${pngBytesWebGPU}`
    );
    check(
      switcherCheck?.hasNav &&
        switcherCheck?.noTabRole &&
        switcherCheck?.currentId === 'sim-switch-supernova' &&
        switcherCheck?.bhHref?.includes('sims/blackhole') &&
        switcherCheck?.whHref?.includes('sims/wormhole') &&
        switcherCheck?.binHref?.includes('sims/binary') &&
        switcherCheck?.warpHref?.includes('sims/warp') &&
        !switcherCheck?.bhHref?.includes('?backend=') &&
        !switcherCheck?.whHref?.includes('?backend=') &&
        !switcherCheck?.binHref?.includes('?backend=') &&
        !switcherCheck?.warpHref?.includes('?backend='),
      '5-simulator navbar switcher uses aria-current="page" and clean WebGPU-only hrefs'
    );
    check(
      diagBlackholeSwitch?.allShadersCompiled === true &&
        diagBlackholeSwitch?.skyMapLoaded === true &&
        diagSupernovaFromBH?.allShadersCompiled === true &&
        diagSupernovaFromBH?.skyMapLoaded === true &&
        diagWormholeSwitch?.allShadersCompiled === true &&
        diagWormholeSwitch?.skyMapLoaded === true &&
        diagBinarySwitch?.allShadersCompiled === true &&
        diagBinarySwitch?.skyMapLoaded === true &&
        diagWarpSwitch?.allShadersCompiled === true &&
        diagWarpSwitch?.skyMapLoaded === true &&
        diagSupernovaFromWarp?.allShadersCompiled === true &&
        diagSupernovaFromWarp?.skyMapLoaded === true,
      'E2E 5-simulator switcher boots WebGPU cleanly across Supernova <-> Black Hole <-> Wormhole <-> Binary BH <-> Warp Drive'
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
