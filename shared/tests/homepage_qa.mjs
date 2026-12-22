#!/usr/bin/env node
/**
 * Interstellar Observatory Homepage — Automated Hardware Chrome QA, Low-Resource Audit & Visual Capture Suite
 *
 * Verifies:
 *  1. Homepage Load & Zero Errors (1440x810): 0 console/runtime/HTTP errors, 9 cards, all preview <img> loaded, 0 horizontal overflow
 *  2. Strict Low-Resource Audit: 0 <canvas> elements, 0 idle rAF ticks over 1500ms, 0 milkyway_4k.jpg requests, total transfer < 1.2 MB
 *  3. Interactive UX Flows: hero stage rail switcher, scrolled header separation, catalog category filters,
 *     Quick-Inspect <dialog> dossier (open, 6 presets + equation, single launch CTA, close button + Escape),
 *     Controls/Footer section + Shortcuts <dialog>, and Navigation E2E (launch WebGPU + return via #sim-switch-home)
 *  4. Routing Backwards Compatibility: /?sim=pulsar redirects to /sims/pulsar/ (stripping legacy ?backend=); /?hub renders homepage
 *  5. WebGPU-Unavailable Fallback: verifies #webgpu-compat-banner on homepage and #webgpu-error diagnostic overlay in sims
 *  6. Visual Screenshots at desktop (1440x810 hero + scrolled catalog + controls/footer) and mobile (390x844, zero horizontal overflow)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startStaticServer } from '../testing/staticServer.mjs';
import { sleep, launchChromeCDP } from '../testing/chromeCdp.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHOT_DIR = path.join(__dirname, 'screenshots');

const DESKTOP_W = 1440;
const DESKTOP_H = 810;
const MOBILE_W = 390;
const MOBILE_H = 844;

async function main() {
  fs.mkdirSync(SHOT_DIR, { recursive: true });

  const { server, port, getSkyRequestCount } = await startStaticServer({ preferredPort: 8791 });
  const debugPort = 9650 + Math.floor(Math.random() * 250);
  const cdp = await launchChromeCDP({
    debugPort,
    viewportW: DESKTOP_W,
    viewportH: DESKTOP_H,
    profilePrefix: 'interstellar-homepage-qa-',
  });

  const consoleErrors = [];
  const consoleWarnings = [];
  const exceptions = [];
  const failedRequests = [];
  let currentStep = 'init';

  // Track network traffic for homepage load audit
  let trackHomepageNetwork = true;
  const homepageRequests = new Map(); // requestId -> { url, status, encodedBytes }

  try {
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');
    await cdp.send('Network.enable');

    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: DESKTOP_W,
      height: DESKTOP_H,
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
      exceptions.push(`[${currentStep}] ${ex?.exception?.description || ex?.text || JSON.stringify(ex)}`);
    });
    cdp.on('Log.entryAdded', (p) => {
      if (p.entry?.level === 'error') consoleErrors.push(`[Log] ${p.entry.text}`);
    });
    cdp.on('Network.responseReceived', (p) => {
      if (p.response.status >= 400) {
        failedRequests.push(`${p.response.status} ${p.response.url}`);
      }
      if (trackHomepageNetwork) {
        homepageRequests.set(p.requestId, {
          url: p.response.url,
          status: p.response.status,
          mimeType: p.response.mimeType,
          encodedBytes: 0,
        });
      }
    });
    cdp.on('Network.loadingFinished', (p) => {
      if (trackHomepageNetwork && homepageRequests.has(p.requestId)) {
        homepageRequests.get(p.requestId).encodedBytes = p.encodedDataLength || 0;
      }
    });
    cdp.on('Network.loadingFailed', (p) => {
      if (p.canceled || p.errorText === 'net::ERR_ABORTED') return;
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

    const waitForCondition = async (expr, maxMs = 12000, pollMs = 100) => {
      const start = Date.now();
      while (Date.now() - start < maxMs) {
        try {
          const val = await evalJS(expr);
          if (val) return val;
        } catch {
          // page mid-navigation
        }
        await sleep(pollMs);
      }
      return await evalJS(expr);
    };

    const captureShot = async (filename) => {
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const outPath = path.join(SHOT_DIR, filename);
      fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
      return outPath;
    };

    const pressKey = async (key, code, keyCode) => {
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
      await cdp.send('Input.dispatchKeyEvent', {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode: keyCode,
        nativeVirtualKeyCode: keyCode,
      });
      await sleep(180);
    };

    // =========================================================================
    // TEST 1 & 2: Homepage Load, Low-Resource Audit & Desktop Screenshots
    // =========================================================================
    const homeUrl = `http://127.0.0.1:${port}/`;
    currentStep = '1_home_load';
    console.log(`1. Navigating to Homepage ${homeUrl} (${DESKTOP_W}x${DESKTOP_H})...`);
    await cdp.send('Page.navigate', { url: homeUrl });

    await waitForCondition(
      `document.readyState === 'complete' && document.querySelectorAll('#catalog-grid .sim-card').length === 9 && document.querySelectorAll('#hero-stage-rail .stage-rail-tab').length === 9 && document.getElementById('stage-bg-img')?.complete && document.getElementById('stage-bg-img')?.naturalWidth > 0`
    );
    await evalJS(`document.fonts ? document.fonts.ready : Promise.resolve()`, true);
    await sleep(300);

    // Capture full-bleed Observatory Hero screenshot
    const shotDesktopHero = await captureShot('01_desktop_hero.png');
    console.log('Captured 01_desktop_hero.png');

    // Audit idle rAF (0 ticks over 1500ms) BEFORE any pointer/scroll interaction
    currentStep = '2_idle_audit';
    console.log('2. Running Strict Low-Resource Audit (1500ms idle rAF + canvas + network)...');
    const idleAudit = await evalJS(
      `(async () => {
        const canvasCount = document.querySelectorAll('canvas').length;
        let rafCount = 0;
        const origRaf = window.requestAnimationFrame;
        window.requestAnimationFrame = function (...args) {
          rafCount++;
          return origRaf.apply(this, args);
        };
        await new Promise((r) => setTimeout(r, 1500));
        window.requestAnimationFrame = origRaf;
        const heroRect = document.getElementById('hero-stage')?.getBoundingClientRect();
        const headerScrolledAtTop = document.getElementById('obs-header')?.classList.contains('is-scrolled');
        return {
          canvasCount,
          idleRafCount: rafCount,
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          overflowPx: document.documentElement.scrollWidth - window.innerWidth,
          heroHeight: heroRect ? heroRect.height : 0,
          innerHeight: window.innerHeight,
          headerScrolledAtTop,
        };
      })()`,
      true
    );

    // Snapshot initial above-the-fold homepage network weight before scrolling lazy cards
    trackHomepageNetwork = false;
    const homepageReqList = Array.from(homepageRequests.values());
    const homepageTotalBytes = homepageReqList.reduce((acc, r) => acc + (r.encodedBytes || 0), 0);
    const homepageSkyRequests = homepageReqList.filter((r) => r.url.includes('milkyway_4k.jpg')).length;
    const serverSkyRequestsOnHome = getSkyRequestCount();

    console.log(
      `Homepage payload: ${(homepageTotalBytes / 1024).toFixed(1)} KB across ${homepageReqList.length} requests (skyRequests=${serverSkyRequestsOnHome}, idleRaf=${idleAudit.idleRafCount})`
    );

    // Scroll catalog cards into view so loading="lazy" preview images trigger and decode cleanly
    await evalJS(`(async () => {
      const imgs = Array.from(document.querySelectorAll('#catalog-grid img'));
      for (const img of imgs) {
        img.scrollIntoView({ behavior: 'instant', block: 'center' });
        await new Promise((r) => requestAnimationFrame(() => r()));
      }
      window.scrollTo({ top: 0, behavior: 'instant' });
    })()`, true);
    await waitForCondition(
      `Array.from(document.querySelectorAll('img')).every((i) => i.complete && i.naturalWidth > 0)`,
      8000,
      100
    );

    const loadStats = await evalJS(`(() => {
      const cards = Array.from(document.querySelectorAll('#catalog-grid .sim-card'));
      const railTabs = Array.from(document.querySelectorAll('#hero-stage-rail .stage-rail-tab'));
      const imgs = Array.from(document.querySelectorAll('img')).map((img) => ({
        id: img.id || img.closest('.sim-card')?.dataset?.simId || 'img',
        src: img.getAttribute('src'),
        complete: img.complete,
        naturalWidth: img.naturalWidth,
        naturalHeight: img.naturalHeight,
      }));
      return {
        cardCount: cards.length,
        railTabCount: railTabs.length,
        cardIds: cards.map((c) => c.dataset.simId),
        imgCount: imgs.length,
        allImgsLoaded: imgs.length >= 9 && imgs.every((i) => i.complete && i.naturalWidth > 0),
        imgs,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    })()`);

    // =========================================================================
    // TEST 3: Interactive UX Flows
    // =========================================================================
    console.log('3. Testing interactive UX flows (Stage Rail, Scrolled Catalog, Filters, Backend Toggle, Dossier, Controls, Navigation E2E)...');

    // 3a. Hero stage rail spotlight switcher (Black Hole -> Wormhole)
    const heroBefore = await evalJS(`({
      title: document.getElementById('hero-sim-title')?.textContent?.trim(),
      imgSrc: document.getElementById('stage-bg-img')?.getAttribute('src'),
      launchHref: document.getElementById('hero-launch-btn')?.getAttribute('href'),
    })`);

    await evalJS(`document.querySelector('#hero-stage-rail .stage-rail-tab[data-sim-id="wormhole"]')?.click()`);
    await waitForCondition(
      `document.getElementById('stage-bg-img')?.getAttribute('src')?.includes('wormhole.webp') && document.getElementById('stage-bg-img')?.complete && document.getElementById('stage-bg-img')?.naturalWidth > 0`
    );
    await sleep(240);

    const shotWormholeSpotlight = await captureShot('02_desktop_wormhole_spotlight.png');
    console.log('Captured 02_desktop_wormhole_spotlight.png');

    const heroAfter = await evalJS(`({
      title: document.getElementById('hero-sim-title')?.textContent?.trim(),
      imgSrc: document.getElementById('stage-bg-img')?.getAttribute('src'),
      imgWidth: document.getElementById('stage-bg-img')?.naturalWidth,
      launchHref: document.getElementById('hero-launch-btn')?.getAttribute('href'),
      activeCardId: document.querySelector('#catalog-grid .sim-card.is-active')?.getAttribute('data-sim-id'),
      activeTabId: document.querySelector('#hero-stage-rail .stage-rail-tab.is-active')?.getAttribute('data-sim-id'),
      cardBtnPressed: document.querySelector('#catalog-grid .sim-card[data-sim-id="wormhole"] .sim-card-select')?.getAttribute('aria-pressed'),
    })`);

    // Switch back to blackhole via catalog plate click
    await evalJS(`document.querySelector('#catalog-grid .sim-card[data-sim-id="blackhole"] .sim-card-select')?.click()`);
    await waitForCondition(`document.getElementById('stage-bg-img')?.getAttribute('src')?.includes('blackhole.webp')`);
    await sleep(160);

    // 3b. Scroll to Catalog section and verify header separation + capture screenshot
    await evalJS(`window.scrollTo({ top: document.getElementById('simulators').offsetTop - 64, behavior: 'instant' })`);
    await sleep(260);
    const catalogScrollState = await evalJS(`({
      headerScrolled: document.getElementById('obs-header')?.classList.contains('is-scrolled'),
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    })`);
    const shotDesktopCatalog = await captureShot('03_desktop_catalog.png');
    console.log('Captured 03_desktop_catalog.png');

    // 3c. Category filter tabs (General Relativity -> 3 cards; All -> 9 cards)
    await evalJS(`document.querySelector('#category-filter-bar button[data-category="gr"]')?.click()`);
    await sleep(150);
    const filterGR = await evalJS(`(() => {
      const visible = Array.from(document.querySelectorAll('#catalog-grid .sim-card')).filter((c) => !c.hidden);
      return {
        count: visible.length,
        ids: visible.map((c) => c.dataset.simId),
        selected: document.querySelector('#category-filter-bar button[data-category="gr"]')?.getAttribute('aria-selected'),
      };
    })()`);
    const shotFilteredGR = await captureShot('04_desktop_filtered_gr.png');
    console.log('Captured 04_desktop_filtered_gr.png');

    await evalJS(`document.querySelector('#category-filter-bar button[data-category="all"]')?.click()`);
    await sleep(150);
    const filterAll = await evalJS(`(() => {
      const visible = Array.from(document.querySelectorAll('#catalog-grid .sim-card')).filter((c) => !c.hidden);
      return {
        count: visible.length,
        ids: visible.map((c) => c.dataset.simId),
      };
    })()`);

    // 3d. Clean WebGPU-only header & launch links (no legacy backend toggle, compat banner hidden)
    const webgpuHomeCheck = await evalJS(`(() => {
      const legacyToggle = document.getElementById('backend-radiogroup');
      const compatBanner = document.getElementById('webgpu-compat-banner');
      const dynamicLinks = Array.from(document.querySelectorAll('a[data-sim-launch]'));
      return {
        hasLegacyToggle: Boolean(legacyToggle),
        compatBannerHidden: Boolean(compatBanner && compatBanner.hidden === true),
        launchCount: dynamicLinks.length,
        allCleanHrefs:
          dynamicLinks.length >= 9 &&
          dynamicLinks.every((l) => !String(l.getAttribute('href') || '').includes('backend=')),
        sampleHrefs: dynamicLinks.slice(0, 4).map((a) => ({ id: a.id || a.dataset.simLaunch, href: a.getAttribute('href') })),
      };
    })()`);

    // 3e. Quick-Inspect <dialog> dossier (Card dossier button -> 6 presets & equation -> close -> Escape)
    await evalJS(`document.querySelector('.sim-card[data-sim-id="blackhole"] .sim-card-dossier')?.click()`);
    await waitForCondition(`document.getElementById('sim-dossier')?.open === true`);
    await sleep(200);

    const dossierOpenCheck = await evalJS(`({
      open: document.getElementById('sim-dossier')?.open === true,
      title: document.getElementById('dossier-title')?.textContent?.trim(),
      equation: document.getElementById('dossier-equation')?.textContent?.trim(),
      presetCount: document.querySelectorAll('#dossier-presets .preset-launch-chip').length,
      specCount: document.querySelectorAll('#dossier-specs .dossier-spec-item').length,
      cliCmd: document.getElementById('dossier-cli-cmd')?.textContent?.trim(),
      launchHref: document.getElementById('dossier-launch')?.getAttribute('href'),
      hasLegacyWebglLink: Boolean(document.getElementById('dossier-launch-webgl2')),
    })`);

    const shotDesktopDossier = await captureShot('05_desktop_dossier_open.png');
    console.log('Captured 05_desktop_dossier_open.png');

    await evalJS(`document.querySelector('#sim-dossier [data-close-dialog="sim-dossier"]')?.click()`);
    await sleep(140);
    const closedViaButton = await evalJS(`document.getElementById('sim-dossier')?.open === false`);

    // Re-open via card dossier button and verify Escape closes cleanly
    await evalJS(`document.querySelector('.sim-card[data-sim-id="blackhole"] .sim-card-dossier')?.click()`);
    await waitForCondition(`document.getElementById('sim-dossier')?.open === true`);
    await sleep(120);
    await pressKey('Escape', 'Escape', 27);
    const closedViaEscape = await evalJS(`document.getElementById('sim-dossier')?.open === false`);

    // 3f. Controls & Footer section + Shortcuts <dialog>
    await evalJS(`window.scrollTo({ top: document.documentElement.scrollHeight - window.innerHeight, behavior: 'instant' })`);
    await sleep(220);
    const shotDesktopControlsFooter = await captureShot('06_desktop_controls_footer.png');
    console.log('Captured 06_desktop_controls_footer.png');

    await evalJS(`document.getElementById('open-controls-btn')?.click()`);
    await waitForCondition(`document.getElementById('controls-dialog')?.open === true`);
    await sleep(160);
    await pressKey('Escape', 'Escape', 27);
    const controlsClosedViaEscape = await evalJS(`document.getElementById('controls-dialog')?.open === false`);

    // 3g. Navigation E2E: Launch simulator -> return via #sim-switch-home with clean URLs
    currentStep = '4a_launch_blackhole';
    console.log('4. Testing Navigation E2E (Homepage -> sims/blackhole -> #sim-switch-home -> Homepage)...');
    await evalJS(`window.scrollTo({ top: 0, behavior: 'instant' })`);
    await sleep(100);
    await evalJS(`document.getElementById('hero-launch-btn')?.click()`);
    const simLaunchDiag = await waitForCondition(`(() => {
      const api = window.__GARGANTUA__;
      const d = api?.getDiagnostics?.();
      const homeLink = document.getElementById('sim-switch-home');
      if (window.location.pathname.includes('/sims/blackhole/') && d && d.allShadersCompiled === true && homeLink) {
        return {
          pathname: window.location.pathname,
          search: window.location.search,
          allShadersCompiled: d.allShadersCompiled,
          gpuRenderer: d.gpuRenderer,
          homeHref: homeLink.getAttribute('href'),
          homeHasSimHrefAttr: homeLink.hasAttribute('data-sim-href'),
          simSwitchCount: document.querySelectorAll('nav[aria-label="Simulation switcher"] a[data-sim-href]').length,
        };
      }
      return null;
    })()`, 15000, 120);

    currentStep = '4b_return_home';
    await evalJS(`document.getElementById('sim-switch-home')?.click()`);
    const returnedHomeCheck = await waitForCondition(`(() => {
      const cards = document.querySelectorAll('#catalog-grid .sim-card');
      if (window.location.pathname === '/' && cards.length === 9) {
        return {
          pathname: window.location.pathname,
          search: window.location.search,
          heroLaunchHref: document.getElementById('hero-launch-btn')?.getAttribute('href'),
        };
      }
      return null;
    })()`, 10000, 100);

    // =========================================================================
    // TEST 4: Routing Backwards Compatibility
    // =========================================================================
    currentStep = '5a_redirect_pulsar';
    console.log('5. Testing Routing Backwards Compatibility (/?sim=pulsar & /?hub)...');
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?sim=pulsar&backend=webgl2` });
    const redirectPulsarCheck = await waitForCondition(`(() => {
      const d = window.__PULSAR__?.getDiagnostics?.();
      if (window.location.pathname.includes('/sims/pulsar/') && d && d.allShadersCompiled === true) {
        return {
          pathname: window.location.pathname,
          search: window.location.search,
          allShadersCompiled: d.allShadersCompiled,
        };
      }
      return null;
    })()`, 15000, 120);

    currentStep = '5b_hub_param';
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/?hub` });
    const hubCheck = await waitForCondition(`(() => {
      const cards = document.querySelectorAll('#catalog-grid .sim-card');
      if (window.location.pathname === '/' && window.location.search.includes('hub') && cards.length === 9) {
        return {
          pathname: window.location.pathname,
          search: window.location.search,
          cardCount: cards.length,
          canvasCount: document.querySelectorAll('canvas').length,
        };
      }
      return null;
    })()`, 10000, 100);

    // =========================================================================
    // TEST 5: Mobile Viewport (390x844) Layout & Zero Overflow Audit
    // =========================================================================
    currentStep = '6_mobile_audit';
    console.log(`6. Auditing Mobile Viewport (${MOBILE_W}x${MOBILE_H})...`);
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: MOBILE_W,
      height: MOBILE_H,
      deviceScaleFactor: 1,
      mobile: true,
    });
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/` });
    await waitForCondition(
      `document.readyState === 'complete' && document.querySelectorAll('#catalog-grid .sim-card').length === 9 && document.getElementById('stage-bg-img')?.complete && document.getElementById('stage-bg-img')?.naturalWidth > 0`
    );
    await evalJS(`document.fonts ? document.fonts.ready : Promise.resolve()`, true);
    await sleep(300);

    const mobileHeroOverflow = await evalJS(`({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      overflowPx: document.documentElement.scrollWidth - window.innerWidth,
    })`);
    const shotMobileHero = await captureShot('07_mobile_top.png');
    console.log('Captured 07_mobile_top.png');

    await evalJS(`window.scrollTo({ top: document.getElementById('simulators').offsetTop - 54, behavior: 'instant' })`);
    await sleep(350);
    const mobileCatalogOverflow = await evalJS(`({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      overflowPx: document.documentElement.scrollWidth - window.innerWidth,
    })`);
    const shotMobileCatalog = await captureShot('08_mobile_catalog.png');
    console.log('Captured 08_mobile_catalog.png');

    // =========================================================================
    // TEST 6: WebGPU-Unavailable Fallback (Simulated missing navigator.gpu)
    // =========================================================================
    currentStep = '6_webgpu_fallback';
    console.log('7. Testing WebGPU-Unavailable Fallback UX (Homepage banner & Sim diagnostic overlay)...');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: DESKTOP_W,
      height: DESKTOP_H,
      deviceScaleFactor: 1,
      mobile: false,
    });
    const consoleErrorsBeforeFallback = consoleErrors.length;
    const { identifier: mockScriptId } = await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: `try { Object.defineProperty(navigator, 'gpu', { get: () => undefined, configurable: true }); } catch {}`,
    });

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/` });
    const fallbackHomeCheck = await waitForCondition(`(() => {
      const banner = document.getElementById('webgpu-compat-banner');
      const cards = document.querySelectorAll('#catalog-grid .sim-card');
      if (banner && cards.length === 9 && banner.hidden === false) {
        return {
          bannerVisible: banner.hidden === false,
          cardCount: cards.length,
        };
      }
      return null;
    })()`, 8000, 100);

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/sims/blackhole/` });
    const fallbackSimCheck = await waitForCondition(`(() => {
      const errEl = document.getElementById('webgpu-error');
      if (errEl && errEl.hidden === false) {
        return {
          visible: true,
          code: errEl.getAttribute('data-error-code'),
          title: document.getElementById('webgpu-error-title')?.textContent?.trim(),
          hintCount: document.querySelectorAll('#webgpu-error-hints li').length,
          hasRetry: Boolean(document.getElementById('webgpu-error-retry')),
        };
      }
      return null;
    })()`, 8000, 100);

    await cdp.send('Page.removeScriptToEvaluateOnNewDocument', { identifier: mockScriptId });
    // Truncate expected WebGPU init console.error logged during intentional no-WebGPU simulation
    consoleErrors.length = consoleErrorsBeforeFallback;

    // =========================================================================
    // Report & Assertions
    // =========================================================================
    const report = {
      loadStats,
      idleAudit,
      catalogScrollState,
      network: {
        requestCount: homepageReqList.length,
        totalBytes: homepageTotalBytes,
        totalKB: +(homepageTotalBytes / 1024).toFixed(1),
        homepageSkyRequests,
        serverSkyRequestsOnHome,
        requests: homepageReqList,
      },
      interactions: {
        heroBefore,
        heroAfter,
        filterGR,
        filterAll,
        webgpuHomeCheck,
        dossierOpenCheck,
        closedViaButton,
        closedViaEscape,
        controlsClosedViaEscape,
        simLaunchDiag,
        returnedHomeCheck,
      },
      routing: {
        redirectPulsarCheck,
        hubCheck,
      },
      fallback: {
        fallbackHomeCheck,
        fallbackSimCheck,
      },
      mobile: {
        mobileHeroOverflow,
        mobileCatalogOverflow,
      },
      screenshots: {
        desktopHero: shotDesktopHero,
        desktopWormholeSpotlight: shotWormholeSpotlight,
        desktopCatalog: shotDesktopCatalog,
        desktopFilteredGR: shotFilteredGR,
        desktopDossier: shotDesktopDossier,
        desktopControlsFooter: shotDesktopControlsFooter,
        mobileTop: shotMobileHero,
        mobileCatalog: shotMobileCatalog,
      },
      errors: { consoleErrors, consoleWarnings, exceptions, failedRequests },
    };

    fs.writeFileSync(path.join(SHOT_DIR, 'homepage_qa_report.json'), JSON.stringify(report, null, 2));

    console.log('\n=== AUTOMATED HOMEPAGE QA ASSERTIONS ===');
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

    check(
      loadStats.cardCount === 9 && loadStats.railTabCount === 9,
      'All 9 simulator catalog plates and 9 hero stage tabs rendered',
      loadStats.cardIds.join(', ')
    );
    check(
      loadStats.allImgsLoaded === true,
      'All homepage preview <img> elements decoded cleanly (complete && naturalWidth > 0)',
      `${loadStats.imgCount} images`
    );
    check(
      idleAudit.scrollWidth <= idleAudit.innerWidth &&
        loadStats.scrollWidth <= loadStats.innerWidth &&
        catalogScrollState.scrollWidth <= catalogScrollState.innerWidth &&
        idleAudit.heroHeight >= DESKTOP_H - 1,
      'Zero horizontal overflow on desktop (hero + scrolled catalog) and full-bleed hero fills 100dvh',
      `w=${idleAudit.scrollWidth}/${idleAudit.innerWidth}, heroH=${idleAudit.heroHeight}/${DESKTOP_H}`
    );
    check(
      idleAudit.headerScrolledAtTop === false && catalogScrollState.headerScrolled === true,
      'Header transitions cleanly from borderless at y=0 to solid separated bar when scrolled',
      `atTop=${idleAudit.headerScrolledAtTop}, scrolled=${catalogScrollState.headerScrolled}`
    );

    check(idleAudit.canvasCount === 0, 'Zero <canvas> elements on homepage', `canvasCount=${idleAudit.canvasCount}`);
    check(
      idleAudit.idleRafCount === 0,
      'Zero requestAnimationFrame callbacks fired during 1500ms idle',
      `idleRafCount=${idleAudit.idleRafCount}`
    );
    check(
      homepageSkyRequests === 0 && serverSkyRequestsOnHome === 0,
      'Zero requests to milkyway_4k.jpg on homepage',
      `cdp=${homepageSkyRequests}, server=${serverSkyRequestsOnHome}`
    );
    check(
      homepageTotalBytes > 0 && homepageTotalBytes < 1.2 * 1024 * 1024,
      'Total homepage network weight is lightweight (< 1.2 MB)',
      `${(homepageTotalBytes / 1024).toFixed(1)} KB`
    );

    check(
      heroAfter.title !== heroBefore.title &&
        heroAfter.imgSrc !== heroBefore.imgSrc &&
        heroAfter.imgSrc?.includes('wormhole.webp') &&
        heroAfter.imgWidth > 0 &&
        heroAfter.launchHref?.includes('sims/wormhole') &&
        heroAfter.activeCardId === 'wormhole' &&
        heroAfter.activeTabId === 'wormhole' &&
        heroAfter.cardBtnPressed === 'true',
      'Stage rail switcher updates stage backdrop, title, active tab, catalog card, and launch href',
      `${heroBefore.title} -> ${heroAfter.title}`
    );

    check(
      filterGR.count === 3 &&
        filterGR.ids.includes('blackhole') &&
        filterGR.ids.includes('binary') &&
        filterGR.ids.includes('lens-cluster') &&
        filterAll.count === 9,
      'Category filter tabs filter General Relativity to 3 sims (blackhole, binary, lens-cluster) and restore all 9',
      `GR=[${filterGR.ids.join(', ')}], All=${filterAll.count}`
    );

    check(
      webgpuHomeCheck.hasLegacyToggle === false &&
        webgpuHomeCheck.compatBannerHidden === true &&
        webgpuHomeCheck.allCleanHrefs === true,
      'Homepage omits legacy backend toggle, hides compat banner on WebGPU browsers, and emits clean launch hrefs',
      `${webgpuHomeCheck.launchCount} clean launch links`
    );

    check(
      dossierOpenCheck.open === true &&
        dossierOpenCheck.presetCount === 6 &&
        Boolean(dossierOpenCheck.equation) &&
        dossierOpenCheck.launchHref === './sims/blackhole/' &&
        dossierOpenCheck.hasLegacyWebglLink === false &&
        closedViaButton === true &&
        closedViaEscape === true &&
        controlsClosedViaEscape === true,
      'Quick-Inspect <dialog> dossier (6 presets + equation + single launch CTA) and Shortcuts <dialog> open and close cleanly',
      `presets=${dossierOpenCheck.presetCount}, eq="${dossierOpenCheck.equation}"`
    );

    check(
      simLaunchDiag?.pathname?.includes('/sims/blackhole/') &&
        !String(simLaunchDiag?.search || '').includes('backend=') &&
        simLaunchDiag?.allShadersCompiled === true &&
        simLaunchDiag?.homeHref === '../../' &&
        simLaunchDiag?.homeHasSimHrefAttr === false &&
        simLaunchDiag?.simSwitchCount === 9,
      'Launching simulator from homepage boots in WebGPU with clean #sim-switch-home href',
      JSON.stringify(simLaunchDiag)
    );

    check(
      returnedHomeCheck?.pathname === '/' &&
        !String(returnedHomeCheck?.search || '').includes('backend=') &&
        !String(returnedHomeCheck?.heroLaunchHref || '').includes('backend='),
      'Clicking #sim-switch-home returns cleanly to / without legacy backend query params',
      JSON.stringify(returnedHomeCheck)
    );

    check(
      redirectPulsarCheck?.pathname?.includes('/sims/pulsar/') &&
        !String(redirectPulsarCheck?.search || '').includes('backend=') &&
        redirectPulsarCheck?.allShadersCompiled === true,
      'Backwards-compatible /?sim=pulsar redirects immediately to /sims/pulsar/ and strips legacy ?backend=',
      JSON.stringify(redirectPulsarCheck)
    );

    check(
      hubCheck?.pathname === '/' && hubCheck?.cardCount === 9 && hubCheck?.canvasCount === 0,
      'Backwards-compatible /?hub renders the Observatory Homepage cleanly',
      JSON.stringify(hubCheck)
    );

    check(
      fallbackHomeCheck?.bannerVisible === true &&
        fallbackHomeCheck?.cardCount === 9 &&
        fallbackSimCheck?.visible === true &&
        fallbackSimCheck?.code === 'NO_NAVIGATOR_GPU' &&
        fallbackSimCheck?.hintCount >= 2 &&
        fallbackSimCheck?.hasRetry === true,
      'WebGPU-unavailable fallback reveals non-blocking homepage banner and rich #webgpu-error diagnostic overlay',
      JSON.stringify({ fallbackHomeCheck, fallbackSimCheck })
    );

    check(
      mobileHeroOverflow.scrollWidth <= MOBILE_W &&
        mobileCatalogOverflow.scrollWidth <= MOBILE_W &&
        mobileHeroOverflow.scrollWidth <= mobileHeroOverflow.innerWidth &&
        mobileCatalogOverflow.scrollWidth <= mobileCatalogOverflow.innerWidth,
      'Zero horizontal overflow at mobile 390x844 (top + catalog)',
      `top=${mobileHeroOverflow.scrollWidth}/${mobileHeroOverflow.innerWidth}, catalog=${mobileCatalogOverflow.scrollWidth}/${mobileCatalogOverflow.innerWidth}`
    );

    console.log(`\nHOMEPAGE QA REPORT WRITTEN: ${path.join(SHOT_DIR, 'homepage_qa_report.json')}`);
    process.exitCode = qaFail > 0 ? 1 : 0;
  } finally {
    await cdp.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('FATAL HOMEPAGE QA ERROR:', err);
  process.exit(1);
});
