#!/usr/bin/env node
/**
 * Magnetar & Millisecond Pulsar (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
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

  const { server, port } = await startStaticServer({ preferredPort: 8786 });
  const debugPort = 9550 + Math.floor(Math.random() * 400);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: VIEWPORT_W,
    viewportH: VIEWPORT_H,
    profilePrefix: 'pulsar-qa-',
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
      globalVar = '__PULSAR__',
      expectedPath = '/sims/pulsar/',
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

    const waitForSamples = async (targetSamples = 20, maxMs = 8000) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        const d = await evalJS(`window.__PULSAR__?.getDiagnostics?.()`);
        if (d && (d.samples ?? 0) >= targetSamples) return d;
        await sleep(100);
      }
      return await evalJS(`window.__PULSAR__?.getDiagnostics?.()`);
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
          let cyanBluePixels = 0, goldWarmPixels = 0;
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

              if (b > r + 15 && luma > 25) cyanBluePixels++;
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
            cyanBluePixels,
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
      const payload = {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      };
      if (key.length === 1) payload.text = key;
      await cdp.send('Input.dispatchKeyEvent', payload);
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
      await sleep(220);
    };

    const baseUrl = `http://127.0.0.1:${port}/sims/pulsar/`;
    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady();
    await waitFrames(30);

    const drawerClosedInitially = await evalJS(`(() => {
      const drawer = document.getElementById('controls-drawer');
      return !!drawer && drawer.getAttribute('aria-hidden') === 'true' && drawer.inert === true && !drawer.classList.contains('is-open');
    })()`);

    // Check HUD top-right compact switcher trigger + categorized dropdown popover
    const hudLayoutCheck = await (async () => {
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
        const rectsOverlap = (a, b, pad = 2) => Boolean(a && b && a.left < b.right + pad && b.left < a.right + pad && a.top < b.bottom + pad && b.top < a.bottom + pad);
        return {
          hasTrigger: Boolean(trigger),
          hasPopover: Boolean(popover),
          initiallyClosed: trigger?.getAttribute('aria-expanded') === 'false' && popover?.getAttribute('aria-hidden') === 'true',
          navHeight: Math.round(navRect?.height ?? 0),
          navWidth: Math.round(navRect?.width ?? 0),
          hdrNavOverlap: rectsOverlap(hdrRect, navRect, 4),
          ctrlOverlap: rectsOverlap(navRect, ctrlRect, 1) || rectsOverlap(navRect, hideRect, 1) || rectsOverlap(hdrRect, ctrlRect, 2),
        };
      })()`);

      await evalJS(`document.getElementById('sim-switch-trigger')?.click()`);
      await sleep(240);

      const openState = await evalJS(`(() => {
        const trigger = document.getElementById('sim-switch-trigger');
        const popover = document.getElementById('sim-switch-popover');
        const search = document.getElementById('sim-switch-search');
        const groups = Array.from(popover?.querySelectorAll('.sim-switch-group') || []);
        const items = Array.from(popover?.querySelectorAll('a[data-sim-href]') || []);
        const itemRects = items.map(a => {
          const r = a.getBoundingClientRect();
          return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
        });
        let overlap = false;
        for (let i = 1; i < itemRects.length; i++) {
          if (itemRects[i].top < itemRects[i - 1].bottom - 1) overlap = true;
        }
        let filteredCount = -1;
        if (search) {
          search.value = 'warp';
          search.dispatchEvent(new Event('input', { bubbles: true }));
          filteredCount = items.filter(a => !a.classList.contains('is-filtered-out')).length;
        }
        return {
          opened: trigger?.getAttribute('aria-expanded') === 'true' && popover?.getAttribute('aria-hidden') === 'false',
          groupCount: groups.length,
          pillCount: items.length,
          overlap,
          filteredCount,
        };
      })()`);

      await pressKey('Escape', 'Escape', 27);
      await sleep(220);

      const closedAfterEsc = await evalJS(`(() => {
        const trigger = document.getElementById('sim-switch-trigger');
        const popover = document.getElementById('sim-switch-popover');
        return trigger?.getAttribute('aria-expanded') === 'false' && popover?.getAttribute('aria-hidden') === 'true';
      })()`);

      return { ...closedState, ...openState, closedAfterEsc };
    })();

    const s1 = await captureShot('01_default_hud_webgpu.png');
    const statsInit = await analyzePng(s1.base64);
    console.log('Captured 01_default_hud_webgpu.png', {
      meanLuma: statsInit.meanLuma,
      cyanBluePixels: statsInit.cyanBluePixels,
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
    await evalJS(`window.__PULSAR__.setState({ paused: false, autoOrbit: true })`);
    await sleep(1200);
    const liveFpsWebGPU = await evalJS(`window.__PULSAR__.getTelemetry().fps`);

    const pngBytesWebGPU = await evalJS(`(async () => {
      const b = await window.__PULSAR__.capturePNG();
      return b ? b.size : 0;
    })()`, true);

    // Capture all 6 presets in WebGPU
    const presetIds = ['crab', 'millisecond', 'magnetar', 'polar_cap', 'edge_on', 'pwn_torus'];
    const capturePreset = async (presetId, filename, targetSamples = 20) => {
      await evalJS(`
        (window.__PULSAR__.selectPreset ? window.__PULSAR__.selectPreset('${presetId}', true) : window.__PULSAR__.applyPreset('${presetId}', true));
        window.__PULSAR__.setState({ paused: true, autoOrbit: false, spinPhase: 0.4 });
      `);
      await waitFrames(6);
      const d = await waitForSamples(targetSamples, 7000);
      await waitFrames(4);
      const tel = await evalJS(`window.__PULSAR__.getTelemetry()`);
      const shot = await captureShot(filename);
      const stats = await analyzePng(shot.base64);
      console.log(
        `Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, std=${stats.stdLuma}, z=${tel?.surfaceRedshiftZ?.toFixed?.(3)}, f_vis=${((tel?.visibleSurfaceFraction ?? 0) * 100).toFixed(1)}%)`
      );
      return { file: shot.outPath, samples: d?.samples, tel, stats };
    };

    const webgpuShots = {};
    for (let i = 0; i < presetIds.length; i++) {
      const id = presetIds[i];
      webgpuShots[id] = await capturePreset(id, `0${i + 3}_${id}_webgpu.png`, 20);
    }

    // 3. Test Lensing Toggle: GR Curved (1) vs Flat Space (0) on Magnetar preset
    console.log('3. Testing GR Curved (#ctrl-lensingMode-1) vs Flat Space (#ctrl-lensingMode-0) lensing toggle...');
    await evalJS(`
      (window.__PULSAR__.selectPreset ? window.__PULSAR__.selectPreset('magnetar', true) : window.__PULSAR__.applyPreset('magnetar', true));
      window.__PULSAR__.setState({ paused: true, autoOrbit: false, spinPhase: 0.4 });
      document.getElementById('controls-toggle')?.click();
    `);
    await sleep(300);
    const grCheck = await evalJS(`({
      lensingMode: window.__PULSAR__.getState().lensingMode,
      fVis: window.__PULSAR__.getTelemetry().visibleSurfaceFraction,
      fVisText: document.getElementById('tel-visible-frac')?.textContent?.trim(),
      grChecked: document.getElementById('ctrl-lensingMode-1')?.getAttribute('aria-checked'),
    })`);

    await evalJS(`document.getElementById('ctrl-lensingMode-0')?.click()`);
    await waitFrames(4);
    const flatCheck = await evalJS(`({
      lensingMode: window.__PULSAR__.getState().lensingMode,
      fVis: window.__PULSAR__.getTelemetry().visibleSurfaceFraction,
      fVisText: document.getElementById('tel-visible-frac')?.textContent?.trim(),
      flatChecked: document.getElementById('ctrl-lensingMode-0')?.getAttribute('aria-checked'),
      grChecked: document.getElementById('ctrl-lensingMode-1')?.getAttribute('aria-checked'),
    })`);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(250);
    const flatDiag = await waitForSamples(20, 6000);
    await waitFrames(4);
    const sFlat = await captureShot('09_magnetar_flat_space_webgpu.png');
    const statsFlat = await analyzePng(sFlat.base64);
    const lensingDiff = imageMeanAbsDiff(webgpuShots.magnetar.stats, statsFlat);
    console.log(
      `Captured 09_magnetar_flat_space_webgpu.png (samples=${flatDiag?.samples}, f_vis: ${grCheck.fVisText} -> ${flatCheck.fVisText}, diff=${lensingDiff})`
    );

    // Restore GR Curved
    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(200);
    await evalJS(`document.getElementById('ctrl-lensingMode-1')?.click()`);
    await waitFrames(4);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(200);

    // 4. Test Space 128-sample progressive accumulation & resume
    console.log('4. Testing Space 128-sample progressive accumulation...');
    await evalJS(`
      document.activeElement?.blur?.();
      (window.__PULSAR__.selectPreset ? window.__PULSAR__.selectPreset('crab', true) : window.__PULSAR__.applyPreset('crab', true));
      window.__PULSAR__.setState({ paused: false, autoOrbit: true });
    `);
    await waitFrames(10);
    await pressKey(' ', 'Space', 32);
    const pausedAfterSpace = await evalJS(`window.__PULSAR__.getState().paused`);
    const diag128 = await waitForSamples(128, 12000);
    const samplesReached = diag128?.samples ?? 0;
    const s128 = await captureShot('10_crab_128x_webgpu.png');
    const stats128 = await analyzePng(s128.base64);
    await pressKey(' ', 'Space', 32);
    const resumedAfterSpace = await evalJS(`!window.__PULSAR__.getState().paused`);
    console.log(`Space 128x check: paused=${pausedAfterSpace}, samplesReached=${samplesReached}, resumed=${resumedAfterSpace}`);

    // 5. Live slider (#ctrl-compactness) and H HUD toggle
    console.log('5. Testing live slider (#ctrl-compactness) and H HUD toggle...');
    const sliderTest = await evalJS(`(() => {
      const target = document.getElementById('ctrl-compactness');
      if (!target) return { ok: false };
      const before = window.__PULSAR__.getState().compactness;
      const origVal = target.value;
      target.value = '0.285';
      target.dispatchEvent(new Event('input', { bubbles: true }));
      const after = window.__PULSAR__.getState().compactness;
      target.value = origVal;
      target.dispatchEvent(new Event('input', { bubbles: true }));
      return { ok: Math.abs(after - 0.285) < 0.01 && Math.abs(before - after) > 0.02, before, after };
    })()`);

    await evalJS(`document.activeElement?.blur?.()`);
    await pressKey('h', 'KeyH', 72);
    const hudHiddenAfterH = await evalJS(`!!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await pressKey('h', 'KeyH', 72);
    const hudRestoredAfterH = await evalJS(`!document.getElementById('hud-chrome')?.classList.contains('is-hud-hidden')`);
    await waitFrames(4);

    // 6. 6-Simulator Switcher E2E & Root /?sim=pulsar redirect
    console.log('6. Testing 6-sim switcher E2E & root /?sim=pulsar redirect...');
    const switcherCheck = await evalJS(`(() => {
      const nav = document.querySelector('nav[aria-label="Simulation switcher"]');
      const cur = nav?.querySelector('[aria-current="page"]');
      const links = Array.from(nav?.querySelectorAll('a[data-sim-href]') || []);
      const findHref = (sub) => links.find(a => a.getAttribute('data-sim-href')?.includes(sub))?.getAttribute('href');
      return {
        hasNav: Boolean(nav),
        count: links.length,
        noTabRole: nav?.getAttribute('role') !== 'tab' && links.every(a => a.getAttribute('role') !== 'tab'),
        currentId: cur?.id,
        bhHref: findHref('sims/blackhole'),
        whHref: findHref('sims/wormhole'),
        binHref: findHref('sims/binary'),
        warpHref: findHref('sims/warp'),
        snHref: findHref('sims/supernova'),
      };
    })()`);

    const clickSimLink = async (substr) => {
      await evalJS(`document.querySelector('nav[aria-label="Simulation switcher"] a[data-sim-href*="${substr}"]')?.click()`);
    };

    await clickSimLink('sims/blackhole');
    const diagBlackholeSwitch = await waitForReady('__GARGANTUA__', '/sims/blackhole/');
    await waitFrames(10);

    await clickSimLink('sims/wormhole');
    const diagWormholeSwitch = await waitForReady('__WORMHOLE__', '/sims/wormhole/');
    await waitFrames(10);

    await clickSimLink('sims/binary');
    const diagBinarySwitch = await waitForReady('__BINARY_BH__', '/sims/binary/');
    await waitFrames(10);

    await clickSimLink('sims/warp');
    const diagWarpSwitch = await waitForReady('__WARP_DRIVE__', '/sims/warp/');
    await waitFrames(10);

    await clickSimLink('sims/supernova');
    const diagSupernovaSwitch = await waitForReady('__SUPERNOVA__', '/sims/supernova/');
    await waitFrames(10);

    await clickSimLink('sims/pulsar');
    const diagPulsarFromSupernova = await waitForReady('__PULSAR__', '/sims/pulsar/');
    await waitFrames(10);
    await captureShot('11_e2e_pulsar_after_6sim_loop.png');

    // Also test root index.html ?sim=pulsar forwarding
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=pulsar` });
    const diagRootRedirect = await waitForReady('__PULSAR__', '/sims/pulsar/');

    const report = {
      diagWebGPU,
      diagRootRedirect,
      liveFpsWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      hudLayoutCheck,
      pngBytesWebGPU,
      statsInit,
      webgpuShots,
      lensingToggle: {
        grCheck,
        flatCheck,
        statsFlat,
        lensingDiff,
      },
      accumulation128: {
        pausedAfterSpace,
        samplesReached,
        resumedAfterSpace,
        stats128,
      },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck,
      e2eSwitchChain: {
        diagBlackholeSwitch,
        diagWormholeSwitch,
        diagBinarySwitch,
        diagWarpSwitch,
        diagSupernovaSwitch,
        diagPulsarFromSupernova,
      },
      errors: { consoleErrors, consoleWarnings, exceptions, failedRequests },
    };

    fs.writeFileSync(path.join(SHOT_DIR, 'qa_report.json'), JSON.stringify(report, null, 2));

    console.log('\n=== AUTOMATED PULSAR CHROME QA ASSERTIONS ===');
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
      hudLayoutCheck?.hasTrigger &&
        hudLayoutCheck?.hasPopover &&
        hudLayoutCheck?.initiallyClosed &&
        hudLayoutCheck?.navHeight <= 42 &&
        hudLayoutCheck?.navWidth <= 260 &&
        !hudLayoutCheck?.hdrNavOverlap &&
        !hudLayoutCheck?.ctrlOverlap &&
        hudLayoutCheck?.opened &&
        hudLayoutCheck?.groupCount === 4 &&
        hudLayoutCheck?.pillCount >= 8 &&
        !hudLayoutCheck?.overlap &&
        hudLayoutCheck?.filteredCount === 1 &&
        hudLayoutCheck?.closedAfterEsc,
      'Compact switcher trigger + categorized dropdown popover fit cleanly, filter live, and close on Escape',
      JSON.stringify(hudLayoutCheck)
    );
    check(
      statsInit.meanLuma > 3.0 && statsInit.maxLuma > 80 && statsInit.stdLuma > 2.0,
      'Initial default HUD frame renders bright non-blank WebGPU image',
      `meanLuma=${statsInit.meanLuma}, maxLuma=${statsInit.maxLuma}, std=${statsInit.stdLuma}`
    );
    check(liveFpsWebGPU >= 20, 'WebGPU runs smoothly (>= 20 FPS)', `fps=${liveFpsWebGPU}`);

    for (const id of presetIds) {
      const gpuShot = webgpuShots[id];
      check(
        gpuShot.stats.meanLuma > 3.0 && gpuShot.stats.maxLuma > 80 && gpuShot.stats.stdLuma > 2.0,
        `WebGPU preset '${id}' renders bright non-blank image`,
        `meanLuma=${gpuShot.stats.meanLuma}, maxLuma=${gpuShot.stats.maxLuma}, std=${gpuShot.stats.stdLuma}`
      );
    }

    // Physical ordering checks across presets
    const zCrab = webgpuShots.crab.tel?.surfaceRedshiftZ ?? 0;
    const zMag = webgpuShots.magnetar.tel?.surfaceRedshiftZ ?? 0;
    const fVisCrab = webgpuShots.crab.tel?.visibleSurfaceFraction ?? 0;
    const fVisMag = webgpuShots.magnetar.tel?.visibleSurfaceFraction ?? 0;
    const fSpinCrab = webgpuShots.crab.tel?.spinFreqHz ?? 0;
    const fSpinMs = webgpuShots.millisecond.tel?.spinFreqHz ?? 0;
    check(
      zMag > zCrab && fVisMag > fVisCrab && fSpinMs > fSpinCrab * 10,
      'Relativistic redshift, visible surface fraction & millisecond spin frequency ordering hold across presets',
      `z=[crab:${zCrab.toFixed(3)}, mag:${zMag.toFixed(3)}], f_vis=[crab:${(fVisCrab * 100).toFixed(1)}%, mag:${(fVisMag * 100).toFixed(1)}%], f_spin=[crab:${fSpinCrab.toFixed(1)}Hz, ms:${fSpinMs.toFixed(1)}Hz]`
    );

    check(
      grCheck?.lensingMode === 1 &&
        grCheck?.fVis > 0.85 &&
        flatCheck?.lensingMode === 0 &&
        Math.abs((flatCheck?.fVis ?? 0) - 0.5) < 1e-4 &&
        /50\.0%/.test(flatCheck?.fVisText || '') &&
        statsFlat.meanLuma > 3.0 &&
        lensingDiff > 1.5,
      'Lensing toggle (GR Curved <-> Flat Space) updates f_vis to 50.0% and alters rendered image distinctly',
      `GR=${grCheck?.fVisText}, Flat=${flatCheck?.fVisText}, diff=${lensingDiff}`
    );

    check(
      pausedAfterSpace && samplesReached >= 128 && resumedAfterSpace && stats128.meanLuma > 3.0,
      'Space pauses spin & accumulates 128 progressive samples cleanly, then resumes',
      `samples=${samplesReached}`
    );

    check(sliderTest?.ok === true, 'Live #ctrl-compactness slider updates simulator state cleanly');
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(
      pngBytesWebGPU > 50000,
      'capturePNG() produces a valid WebGPU PNG Blob',
      `bytes=${pngBytesWebGPU}`
    );
    check(
      diagRootRedirect?.allShadersCompiled === true &&
        diagRootRedirect?.volumeBaked === true &&
        diagRootRedirect?.skyMapLoaded === true,
      'Root /?sim=pulsar routes cleanly into pulsar-sim on WebGPU'
    );
    check(
      switcherCheck?.hasNav &&
        switcherCheck?.count >= 6 &&
        switcherCheck?.noTabRole &&
        switcherCheck?.currentId === 'sim-switch-pulsar' &&
        switcherCheck?.bhHref?.includes('sims/blackhole') &&
        switcherCheck?.whHref?.includes('sims/wormhole') &&
        switcherCheck?.binHref?.includes('sims/binary') &&
        switcherCheck?.warpHref?.includes('sims/warp') &&
        switcherCheck?.snHref?.includes('sims/supernova') &&
        !switcherCheck?.bhHref?.includes('?backend=') &&
        !switcherCheck?.whHref?.includes('?backend=') &&
        !switcherCheck?.binHref?.includes('?backend=') &&
        !switcherCheck?.warpHref?.includes('?backend=') &&
        !switcherCheck?.snHref?.includes('?backend='),
      'Simulation navbar switcher uses aria-current="page" and clean WebGPU-only hrefs'
    );
    check(
      diagBlackholeSwitch?.allShadersCompiled === true &&
        diagBlackholeSwitch?.skyMapLoaded === true &&
        diagWormholeSwitch?.allShadersCompiled === true &&
        diagWormholeSwitch?.skyMapLoaded === true &&
        diagBinarySwitch?.allShadersCompiled === true &&
        diagBinarySwitch?.skyMapLoaded === true &&
        diagWarpSwitch?.allShadersCompiled === true &&
        diagWarpSwitch?.skyMapLoaded === true &&
        diagSupernovaSwitch?.allShadersCompiled === true &&
        diagSupernovaSwitch?.skyMapLoaded === true &&
        diagPulsarFromSupernova?.allShadersCompiled === true &&
        diagPulsarFromSupernova?.skyMapLoaded === true,
      'E2E 6-simulator switcher boots WebGPU cleanly across Pulsar -> Black Hole -> Wormhole -> Binary BH -> Warp Drive -> Supernova -> Pulsar'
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
