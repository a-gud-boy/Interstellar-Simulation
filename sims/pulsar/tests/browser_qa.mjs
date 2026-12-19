#!/usr/bin/env node
/**
 * Magnetar & Millisecond Pulsar (WebGPU) — Automated Hardware NVIDIA Chrome QA & E2E Capture Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'pulsar',
  debugHandle: '__PULSAR__',
  preferredPort: 8786,
  profilePrefix: 'pulsar-qa-',
  banner: '=== AUTOMATED PULSAR CHROME QA ASSERTIONS ===',
  ignoreCanceledRequests: false,
  logErrorsOnThrow: true,
  async run(ctx) {
    const {
      cdp, port, baseUrl, evalJS, sleep, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, imageMeanAbsDiff,
      checkDrawerClosedInitially, checkBackendToggleAbsent, measureLiveFps,
      testHudLayout, testHotkeyH, testSpaceAccumulation, capturePreset,
      clickSimLink, getErrors, check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__PULSAR__', '/sims/pulsar/', { maxMs: 15000 });
    await waitFrames(30);
    const drawerClosedInitially = await checkDrawerClosedInitially(true);
    const hudLayoutCheck = await testHudLayout({ filterQuery: 'warp', useEscKey: true });

    const s1 = await captureShot('01_default_hud_webgpu.png');
    const statsInit = await analyzePng(s1.base64);
    console.log('Captured 01_default_hud_webgpu.png', {
      meanLuma: statsInit.meanLuma, cyanBluePixels: statsInit.cyanBluePixels, goldWarmPixels: statsInit.goldWarmPixels,
    });

    const backendToggleAbsent = await checkBackendToggleAbsent({ drawerShotName: '02_controls_drawer_webgpu.png' });
    const liveFpsWebGPU = await measureLiveFps({ mode: 'telemetry', enableAutoOrbit: true, sleepMs: 1200 });
    const pngBytesWebGPU = await capturePngSize();

    const presetIds = ['crab', 'millisecond', 'magnetar', 'polar_cap', 'edge_on', 'pwn_torus'];
    const logPreset = ({ filename, d, tel, stats }) =>
      console.log(`Captured ${filename} (samples=${d?.samples}, meanLuma=${stats.meanLuma}, std=${stats.stdLuma}, z=${tel?.surfaceRedshiftZ?.toFixed?.(3)}, f_vis=${((tel?.visibleSurfaceFraction ?? 0) * 100).toFixed(1)}%)`);
    const webgpuShots = {};
    for (let i = 0; i < presetIds.length; i++) {
      const id = presetIds[i];
      webgpuShots[id] = await capturePreset(id, `0${i + 3}_${id}_webgpu.png`, {
        targetSamples: 20, maxMs: 7000, extraState: { spinPhase: 0.4 }, includeTelemetry: true, logFn: logPreset,
      });
    }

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
    await waitForSamples(20, 6000);
    await waitFrames(4);
    const statsFlat = await analyzePng((await captureShot('09_magnetar_flat_space_webgpu.png')).base64);
    const lensingDiff = imageMeanAbsDiff(webgpuShots.magnetar.stats, statsFlat);

    await evalJS(`document.getElementById('controls-toggle')?.click()`);
    await sleep(200);
    await evalJS(`document.getElementById('ctrl-lensingMode-1')?.click()`);
    await waitFrames(4);
    await evalJS(`document.getElementById('controls-close')?.click()`);
    await sleep(200);

    console.log('4. Testing Space 128-sample progressive accumulation...');
    const accumulation128 = await testSpaceAccumulation({
      presetId: 'crab', preState: { paused: false, autoOrbit: true }, targetSamples: 128, maxMs: 12000,
      shotName: '10_crab_128x_webgpu.png', preFrames: 10, pollMs: 100,
    });
    const { pausedAfterSpace, samplesReached, resumedAfterSpace, stats: stats128 } = accumulation128;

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
    const { hidden: hudHiddenAfterH, restored: hudRestoredAfterH } = await testHotkeyH({ blurFirst: true, postFrames: 4 });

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

    const e2eSwitchChain = {};
    for (const [key, sub, handle, expectedPath] of [
      ['diagBlackholeSwitch', 'sims/blackhole', '__GARGANTUA__', '/sims/blackhole/'],
      ['diagWormholeSwitch', 'sims/wormhole', '__WORMHOLE__', '/sims/wormhole/'],
      ['diagBinarySwitch', 'sims/binary', '__BINARY_BH__', '/sims/binary/'],
      ['diagWarpSwitch', 'sims/warp', '__WARP_DRIVE__', '/sims/warp/'],
      ['diagSupernovaSwitch', 'sims/supernova', '__SUPERNOVA__', '/sims/supernova/'],
      ['diagPulsarFromSupernova', 'sims/pulsar', '__PULSAR__', '/sims/pulsar/'],
    ]) {
      await clickSimLink(sub);
      e2eSwitchChain[key] = await waitForReady(handle, expectedPath, { maxMs: 15000 });
      await waitFrames(10);
    }
    await captureShot('11_e2e_pulsar_after_6sim_loop.png');

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=pulsar` });
    const diagRootRedirect = await waitForReady('__PULSAR__', '/sims/pulsar/', { maxMs: 15000 });

    writeReport({
      diagWebGPU,
      diagRootRedirect,
      liveFpsWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      hudLayoutCheck,
      pngBytesWebGPU,
      statsInit,
      webgpuShots,
      lensingToggle: { grCheck, flatCheck, statsFlat, lensingDiff },
      accumulation128: { pausedAfterSpace, samplesReached, resumedAfterSpace, stats128 },
      sliderTest,
      hudHiddenAfterH,
      hudRestoredAfterH,
      switcherCheck,
      e2eSwitchChain,
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent,
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
    });

    check(
      hudLayoutCheck?.hasTrigger && hudLayoutCheck?.hasPopover && hudLayoutCheck?.initiallyClosed &&
        hudLayoutCheck?.navHeight <= 42 && hudLayoutCheck?.navWidth <= 260 &&
        !hudLayoutCheck?.hdrNavOverlap && !hudLayoutCheck?.ctrlOverlap &&
        hudLayoutCheck?.opened && hudLayoutCheck?.groupCount === 4 && hudLayoutCheck?.pillCount >= 8 &&
        !hudLayoutCheck?.overlap && hudLayoutCheck?.filteredCount === 1 && hudLayoutCheck?.closedAfterEsc,
      'Compact switcher trigger + categorized dropdown popover fit cleanly, filter live, and close on Escape',
      JSON.stringify(hudLayoutCheck)
    );
    check(statsInit.meanLuma > 3.0 && statsInit.maxLuma > 80 && statsInit.stdLuma > 2.0, 'Initial default HUD frame renders bright non-blank WebGPU image', `meanLuma=${statsInit.meanLuma}, maxLuma=${statsInit.maxLuma}, std=${statsInit.stdLuma}`);
    for (const id of presetIds) {
      const gpuShot = webgpuShots[id];
      check(gpuShot.stats.meanLuma > 3.0 && gpuShot.stats.maxLuma > 80 && gpuShot.stats.stdLuma > 2.0, `WebGPU preset '${id}' renders bright non-blank image`, `meanLuma=${gpuShot.stats.meanLuma}, maxLuma=${gpuShot.stats.maxLuma}, std=${gpuShot.stats.stdLuma}`);
    }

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
      grCheck?.lensingMode === 1 && grCheck?.fVis > 0.85 && flatCheck?.lensingMode === 0 &&
        Math.abs((flatCheck?.fVis ?? 0) - 0.5) < 1e-4 && /50\.0%/.test(flatCheck?.fVisText || '') &&
        statsFlat.meanLuma > 3.0 && lensingDiff > 1.5,
      'Lensing toggle (GR Curved <-> Flat Space) updates f_vis to 50.0% and alters rendered image distinctly',
      `GR=${grCheck?.fVisText}, Flat=${flatCheck?.fVisText}, diff=${lensingDiff}`
    );
    check(pausedAfterSpace && samplesReached >= 128 && resumedAfterSpace && stats128.meanLuma > 3.0, 'Space pauses spin & accumulates 128 progressive samples cleanly, then resumes', `samples=${samplesReached}`);
    check(sliderTest?.ok === true, 'Live #ctrl-compactness slider updates simulator state cleanly');
    check(hudHiddenAfterH === true && hudRestoredAfterH === true, 'Hotkey H cleanly toggles HUD visibility');
    check(diagRootRedirect?.allShadersCompiled === true && diagRootRedirect?.volumeBaked === true && diagRootRedirect?.skyMapLoaded === true, 'Root /?sim=pulsar routes cleanly into pulsar-sim on WebGPU');
    check(
      switcherCheck?.hasNav && switcherCheck?.count >= 6 && switcherCheck?.noTabRole && switcherCheck?.currentId === 'sim-switch-pulsar' &&
        switcherCheck?.bhHref?.includes('sims/blackhole') && switcherCheck?.whHref?.includes('sims/wormhole') &&
        switcherCheck?.binHref?.includes('sims/binary') && switcherCheck?.warpHref?.includes('sims/warp') &&
        switcherCheck?.snHref?.includes('sims/supernova') &&
        !switcherCheck?.bhHref?.includes('?backend=') && !switcherCheck?.whHref?.includes('?backend=') &&
        !switcherCheck?.binHref?.includes('?backend=') && !switcherCheck?.warpHref?.includes('?backend=') &&
        !switcherCheck?.snHref?.includes('?backend='),
      'Simulation navbar switcher uses aria-current="page" and clean WebGPU-only hrefs'
    );
    check(
      Object.values(e2eSwitchChain).every((d) => d?.allShadersCompiled === true && d?.skyMapLoaded === true),
      'E2E 6-simulator switcher boots WebGPU cleanly across Pulsar -> Black Hole -> Wormhole -> Binary BH -> Warp Drive -> Supernova -> Pulsar'
    );

    finishReport();
  },
});
