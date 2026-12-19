#!/usr/bin/env node
/**
 * Tidal Disruption Event Observatory (WebGPU) — Automated Hardware NVIDIA Chrome QA Suite
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchSimBrowserQA } from '../../../shared/testing/browserQaRunner.mjs';
import { SIMULATORS } from '../../../shared/simRegistry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

launchSimBrowserQA({
  shotDir: SHOT_DIR,
  simId: 'tde',
  debugHandle: '__TDE__',
  preferredPort: 8794,
  profilePrefix: 'tde-qa-',
  banner: '=== AUTOMATED TDE CHROME QA ASSERTIONS ===',
  async run(ctx) {
    const {
      cdp, port, baseUrl, evalJS, sleep, waitFrames, waitForReady,
      captureShot, analyzePng, capturePngSize, pressKey,
      checkDrawerClosedInitially, checkBackendToggleAbsent, measureLiveFps,
      testHudLayout, verifySwitcherLinks, clickSimLink, getSkyRequestCount,
      getErrors, check, runCommonAssertions, writeReport, finishReport,
    } = ctx;

    console.log(`1. Navigating to ${baseUrl} (WebGPU boot)...`);
    await cdp.send('Page.navigate', { url: baseUrl });
    const diagWebGPU = await waitForReady('__TDE__', '/sims/tde/', {
      maxMs: 45000, pollMs: 200, minSamples: 1, throwOnTimeout: true,
    });
    await waitFrames(18);
    const skyRequests = getSkyRequestCount();
    const liveFpsWebGPU = await measureLiveFps({ mode: 'raf', frames: 24 });
    const drawerClosedInitially = await checkDrawerClosedInitially(false);
    const backendControlRemoved = await checkBackendToggleAbsent({ openMs: 320, closeMs: 250 });
    const hudLayoutCheck = await testHudLayout({ filterQuery: 'tidal disruption', useEscKey: false });

    const presetIds = ['self_intersection', 'tidal_rip', 'deep_plunge', 'eddington_flare', 'jetted_tde', 'hills_horizon'];
    const webgpuShots = {};
    for (const id of presetIds) {
      await evalJS(`window.__TDE__.applyPreset('${id}', true)`);
      await waitFrames(14);
      const shot = await captureShot(`tde_${id}_webgpu.png`);
      webgpuShots[id] = { stats: await analyzePng(shot.base64), shot: shot.outPath };
    }

    const webgpuCaptureBytes = await capturePngSize('__TDE__', true);

    await evalJS(`window.__TDE__.applyPreset('self_intersection', true)`);
    await waitFrames(8);
    await pressKey('t', 'KeyT', 84, { upDelayMs: 30, afterDelayMs: 90 });
    await sleep(450);
    const afterSweepPhase = await evalJS(`window.__TDE__.getState().tdePhase`);
    await evalJS(`window.__TDE__.applyPreset('self_intersection', true)`);
    await waitFrames(6);

    await pressKey(' ', 'Space', 32, { upDelayMs: 30, afterDelayMs: 90 });
    const pausedAfterSpace = await evalJS(`window.__TDE__.getState().paused`);
    const diagProg = await ctx.waitForSamples(8, 5000, '__TDE__', 80);
    await pressKey(' ', 'Space', 32, { upDelayMs: 30, afterDelayMs: 90 });
    const resumedAfterSpace = await evalJS(`!window.__TDE__.getState().paused`);

    const switcherCheck = await verifySwitcherLinks('sim-switch-tde');
    await clickSimLink('sims/blackhole');
    const diagBlackholeSwitch = await waitForReady('__GARGANTUA__', '/sims/blackhole/', {
      maxMs: 45000, pollMs: 200, minSamples: 1, throwOnTimeout: true,
    });
    await waitFrames(8);

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=tde` });
    const diagRootRedirect = await waitForReady('__TDE__', '/sims/tde/', {
      maxMs: 45000, pollMs: 200, minSamples: 1, throwOnTimeout: true,
    });

    writeReport({
      diagWebGPU,
      liveFpsWebGPU,
      skyRequests,
      drawerClosedInitially,
      backendControlRemoved,
      hudLayoutCheck,
      webgpuShots,
      webgpuCaptureBytes,
      afterSweepPhase,
      accumulation: { pausedAfterSpace, samples: diagProg?.samples ?? 0, resumedAfterSpace },
      switcherCheck,
      diagBlackholeSwitch,
      diagRootRedirect,
      errors: getErrors(),
    });

    runCommonAssertions({
      diagWebGPU,
      drawerClosedInitially,
      backendToggleAbsent: backendControlRemoved,
      skyRequests,
      liveFps: liveFpsWebGPU,
      pngBytes: webgpuCaptureBytes,
      pngMinBytes: 30000,
    });

    check(
      hudLayoutCheck?.hasTrigger && hudLayoutCheck?.hasPopover && hudLayoutCheck?.initiallyClosed &&
        !hudLayoutCheck?.hdrNavOverlap && !hudLayoutCheck?.ctrlOverlap && hudLayoutCheck?.opened &&
        hudLayoutCheck?.pillCount === SIMULATORS.length && hudLayoutCheck?.filteredCount >= 1 &&
        hudLayoutCheck?.closedAfterEsc,
      `Switcher trigger + ${SIMULATORS.length}-sim popover fit cleanly`,
      JSON.stringify(hudLayoutCheck)
    );
    for (const id of presetIds) {
      const gpuS = webgpuShots[id].stats;
      check(
        gpuS.meanLuma > 3.0 && gpuS.maxLuma > 85 && gpuS.stdLuma > 3.0,
        `WebGPU preset '${id}' renders bright non-blank TDE scene`,
        `mean=${gpuS.meanLuma}, max=${gpuS.maxLuma}`
      );
    }
    check(afterSweepPhase > 0.06 && afterSweepPhase < 0.45, 'KeyT triggers Disruption Evolution Sweep cleanly', `phase=${afterSweepPhase}`);
    check(pausedAfterSpace && (diagProg?.samples ?? 0) >= 2 && resumedAfterSpace, 'Space pauses & accumulates cleanly', `samples=${diagProg?.samples ?? 0}`);
    check(
      switcherCheck?.hasNav && switcherCheck?.count === SIMULATORS.length && switcherCheck?.currentId === 'sim-switch-tde' &&
        switcherCheck?.noBackendParams && switcherCheck?.targetHrefsClean,
      `${SIMULATORS.length}-simulator navbar marks tde current with clean hrefs (no ?backend=)`
    );
    check(diagBlackholeSwitch?.allShadersCompiled === true && diagBlackholeSwitch?.skyMapLoaded === true, 'Cross-sim switcher navigation to Black Hole boots cleanly in WebGPU');
    check(diagRootRedirect?.allShadersCompiled === true && diagRootRedirect?.skyMapLoaded === true, 'Root /?sim=tde redirect boots cleanly in WebGPU');

    finishReport();
  },
});
