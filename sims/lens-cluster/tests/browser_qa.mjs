#!/usr/bin/env node
/**
 * Gravitational Lensing Observatory (WebGPU) — Automated Hardware NVIDIA Chrome QA Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';
import { SIMULATORS } from '../../../shared/simRegistry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'lens-cluster',
  debugHandle: '__LENS_CLUSTER__',
  preferredPort: 8793,
  profilePrefix: 'lens-cluster-qa-',
  banner: '=== AUTOMATED LENS CLUSTER CHROME QA ASSERTIONS ===',
  async run(ctx) {
    const {
      cdp, port, baseUrl, evalJS, sleep, waitFrames, waitForReady, waitForSamples,
      captureShot, analyzePng, capturePngSize, captureCanvasPng, pressKey,
      imageMeanAbsDiff, checkDrawerClosedInitially, checkBackendToggleAbsent,
      measureLiveFps, testHudLayout, verifySwitcherLinks, clickSimLink,
      getSkyRequestCount, getErrors, check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU boot)...`);
    await cdp.send('Page.navigate', { url: baseUrl });

    const diagWebGPU = await waitForReady('__LENS_CLUSTER__', '/sims/lens-cluster/', { maxMs: 15000 });
    await waitFrames(18);
    const skyRequests = getSkyRequestCount();
    const liveFpsWebGPU = await measureLiveFps({ mode: 'raf', frames: 24 });
    const drawerClosedInitially = await checkDrawerClosedInitially(false);
    const hudLayoutCheck = await testHudLayout({ filterQuery: 'starflight', useEscKey: false });
    const backendControlRemoved = await checkBackendToggleAbsent({ openMs: 320, closeMs: 250 });

    const pngBytesWebGPU = await capturePngSize();
    const sInit = await captureShot('01_webgpu_jwst_cluster.png');
    const statsWebGPUInit = await analyzePng(sInit.base64);

    console.log('2. Capturing all 6 lens-cluster presets in WebGPU...');
    const presetIds = ['einstein_ring', 'einstein_cross', 'jwst_cluster', 'fold_caustic', 'microlensing', 'caustic_fermat'];
    const webgpuShots = {};
    for (const id of presetIds) {
      await evalJS(`window.__LENS_CLUSTER__.applyPreset('${id}', true); window.__LENS_CLUSTER__.setState({ paused: true, autoOrbit: false });`);
      await waitForSamples(24, 6000, '__LENS_CLUSTER__', 100);
      const s = await captureShot(`02_webgpu_preset_${id}.png`);
      const tel = await evalJS(`window.__LENS_CLUSTER__.getTelemetry()`);
      webgpuShots[id] = { stats: await analyzePng(s.base64), tel };
    }

    await evalJS(`window.__LENS_CLUSTER__.applyPreset('jwst_cluster', true); window.__LENS_CLUSTER__.setState({ paused: true, autoOrbit: false });`);
    await waitForSamples(128, 12000, '__LENS_CLUSTER__', 100);
    await captureCanvasPng('00_hero_jwst_cluster_canvas.png');

    console.log('3. Verifying T Drag Source hotkey, pointer source drag, overlays, and 128x pause...');
    await evalJS(`window.__LENS_CLUSTER__.applyPreset('einstein_cross', true); window.__LENS_CLUSTER__.setState({ paused: true, autoOrbit: false, dragMode: 0 });`);
    await waitForSamples(8, 4000, '__LENS_CLUSTER__', 100);
    const dragBeforeT = await evalJS(`window.__LENS_CLUSTER__.getState()`);
    await pressKey('t', 'KeyT', 84, { upDelayMs: 30, afterDelayMs: 90 });
    const dragAfterT = await evalJS(`window.__LENS_CLUSTER__.getState()`);

    await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: 720, y: 405, button: 'left', clickCount: 1 });
    await sleep(30);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 840, y: 345, button: 'left', buttons: 1 });
    await sleep(30);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 900, y: 315, button: 'left', buttons: 1 });
    await sleep(30);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: 900, y: 315, button: 'left', clickCount: 1 });
    await sleep(120);
    const dragAfterMove = await evalJS(`window.__LENS_CLUSTER__.getState()`);

    await pressKey('t', 'KeyT', 84, { upDelayMs: 30, afterDelayMs: 90 });
    const dragAfterT2 = await evalJS(`window.__LENS_CLUSTER__.getState()`);

    await evalJS(`window.__LENS_CLUSTER__.applyPreset('caustic_fermat', true); window.__LENS_CLUSTER__.setState({ paused: true, showCaustics: 0, showFermat: 0 });`);
    await waitForSamples(16, 5000, '__LENS_CLUSTER__', 100);
    const sNoOverlay = await captureShot('03_fermat_off.png');
    await evalJS(`window.__LENS_CLUSTER__.setState({ showCaustics: 1, showFermat: 1 });`);
    await waitForSamples(16, 5000, '__LENS_CLUSTER__', 100);
    const sWithOverlay = await captureShot('04_fermat_caustic_on.png');
    const overlayVisualDiff = imageMeanAbsDiff((await analyzePng(sNoOverlay.base64)).thumb, (await analyzePng(sWithOverlay.base64)).thumb);

    await evalJS(`window.__LENS_CLUSTER__.applyPreset('jwst_cluster', true); window.__LENS_CLUSTER__.setState({ paused: false });`);
    await waitFrames(6);
    await pressKey(' ', 'Space', 32, { upDelayMs: 30, afterDelayMs: 90 });
    const pausedAfterSpace = await evalJS(`window.__LENS_CLUSTER__.getState().paused === true`);
    const diag128 = await waitForSamples(128, 12000, '__LENS_CLUSTER__', 100);
    await pressKey(' ', 'Space', 32, { upDelayMs: 30, afterDelayMs: 90 });
    const resumedAfterSpace = await evalJS(`window.__LENS_CLUSTER__.getState().paused === false`);

    console.log('4. Verifying switcher clean hrefs, cross-sim WebGPU boot, and root redirect...');
    const switcherCheck = await verifySwitcherLinks('sim-switch-lens-cluster');
    await clickSimLink('sims/starflight');
    const diagStarflightSwitch = await waitForReady('__STARFLIGHT__', '/sims/starflight/', { maxMs: 15000 });
    await waitFrames(8);

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=lens-cluster` });
    const diagRootRedirect = await waitForReady('__LENS_CLUSTER__', '/sims/lens-cluster/', { maxMs: 15000 });

    const sourceDelta = [dragAfterMove.sourceX - dragBeforeT.sourceX, dragAfterMove.sourceY - dragBeforeT.sourceY];
    writeReport({
      diagWebGPU,
      diagStarflightSwitch,
      diagRootRedirect,
      liveFpsWebGPU,
      skyRequests,
      drawerClosedInitially,
      backendControlRemoved,
      hudLayoutCheck,
      pngBytesWebGPU,
      statsWebGPUInit,
      webgpuShots,
      hotkeyT: { dragBefore: dragBeforeT.dragMode, dragAfterT: dragAfterT.dragMode, sourceDelta, dragAfterT2: dragAfterT2.dragMode },
      overlayVisualDiff,
      accumulation128: { pausedAfterSpace, samplesReached: diag128?.samples ?? 0, resumedAfterSpace },
      switcherCheck,
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent: backendControlRemoved,
      skyRequests,
      liveFps: liveFpsWebGPU,
      pngBytes: pngBytesWebGPU,
      pngMinBytes: 40000,
    });

    check(
      hudLayoutCheck?.hasTrigger && hudLayoutCheck?.hasPopover && hudLayoutCheck?.initiallyClosed &&
        !hudLayoutCheck?.hdrNavOverlap && !hudLayoutCheck?.ctrlOverlap && hudLayoutCheck?.opened &&
        hudLayoutCheck?.groupCount === 4 && hudLayoutCheck?.pillCount === SIMULATORS.length &&
        !hudLayoutCheck?.overlap && hudLayoutCheck?.filteredCount === 1 && hudLayoutCheck?.closedAfterEsc,
      'Compact switcher trigger + categorized dropdown popover fit cleanly, filter live, and close on Escape',
      JSON.stringify(hudLayoutCheck)
    );
    check(statsWebGPUInit.meanLuma > 3.0 && statsWebGPUInit.maxLuma > 90 && statsWebGPUInit.stdLuma > 3.0, 'Default WebGPU JWST cluster viewport renders bright non-blank lensed scene', `mean=${statsWebGPUInit.meanLuma}, max=${statsWebGPUInit.maxLuma}, std=${statsWebGPUInit.stdLuma}`);
    for (const id of presetIds) {
      const gpuShot = webgpuShots[id];
      check(gpuShot.stats.meanLuma > 3.0 && gpuShot.stats.maxLuma > 90 && gpuShot.stats.stdLuma > 3.0, `WebGPU preset '${id}' renders bright non-blank lensed scene`, `mean=${gpuShot.stats.meanLuma}, max=${gpuShot.stats.maxLuma}, std=${gpuShot.stats.stdLuma}`);
    }

    const srcMovedDist = Math.hypot(...sourceDelta);
    check(dragBeforeT.dragMode === 0 && dragAfterT.dragMode === 1 && dragAfterT2.dragMode === 0 && srcMovedDist > 0.25, 'Hotkey T toggles Drag Source mode & pointer drag translates background source position cleanly', `srcMoved=${srcMovedDist.toFixed(3)}"`);
    check(overlayVisualDiff > 1.2, 'Caustics & Fermat contour overlays render clearly with visible image diff', `diff=${overlayVisualDiff}`);
    check(pausedAfterSpace && (diag128?.samples ?? 0) >= 128 && resumedAfterSpace, 'Space pauses source drift & accumulates 128 progressive samples cleanly, then resumes', `samples=${diag128?.samples ?? 0}`);
    check(
      switcherCheck?.hasNav && switcherCheck?.count === SIMULATORS.length && switcherCheck?.currentId === 'sim-switch-lens-cluster' &&
        switcherCheck?.noBackendParams && switcherCheck?.targetHrefsClean,
      `${SIMULATORS.length}-simulator navbar switcher marks lens-cluster current with clean hrefs (no ?backend=)`
    );
    check(diagStarflightSwitch?.allShadersCompiled === true && diagStarflightSwitch?.skyMapLoaded === true, 'Cross-sim switcher navigation to Starflight boots cleanly in WebGPU');
    check(diagRootRedirect?.allShadersCompiled === true && diagRootRedirect?.skyMapLoaded === true, 'Root /?sim=lens-cluster redirect boots cleanly in WebGPU');

    finishReport();
  },
});
