/**
 * shared/ui/liquidGlass.js
 *
 * Physics-grounded Liquid Glass optical engine for Interstellar Observatory.
 * - Pure mathematical Snell's Law convex squircle bezel profiles (zero <canvas>,
 *   zero idle requestAnimationFrame loops, zero external assets).
 * - Injects resolution-independent SVG <feDisplacementMap> + subtle RGB
 *   chromatic dispersion filters for Chromium `backdrop-filter: url(#...)`,
 *   with automatic graceful fallback to high-saturation frosted obsidian glass
 *   on Firefox / Safari / reduced-transparency modes.
 * - Delegated, passive pointer specular highlight tracking (zero idle cost).
 */

const SVG_NS = 'http://www.w3.org/2000/svg';
const FILTER_HOST_ID = 'lg-optical-filters';

/**
 * Computes normalized lateral refraction displacement along a convex squircle
 * bezel cross-section using Snell's Law (n1 * sin(theta_i) = n2 * sin(theta_t)).
 *
 * @param {number} samples Number of bevel sample points from outer rim (u=0) to flat core (u=1)
 * @param {number} ior Refractive index ratio n2 / n1 (optical crown glass ~ 1.5)
 * @returns {Array<{ u: number, deflection: number }>} Normalized deflection in [0, 1]
 */
export function computeSnellBezelProfile(samples = 10, ior = 1.5) {
  const count = Math.max(4, Math.floor(samples));
  const raw = [];
  let maxDeflect = 0;

  for (let i = 0; i <= count; i++) {
    // Clamp away from exact 0 to avoid infinite vertical tangent at u=0
    const u = i === 0 ? 0.035 : i / count;
    const oneMinusU = 1 - u;
    const pow4 = oneMinusU * oneMinusU * oneMinusU * oneMinusU;
    const inner = Math.max(1e-6, 1 - pow4);
    const height = Math.pow(inner, 0.25);
    const slope = (oneMinusU * oneMinusU * oneMinusU) * Math.pow(inner, -0.75);

    const thetaI = Math.atan(slope);
    const sinThetaT = Math.min(0.999, Math.sin(thetaI) / Math.max(1.01, ior));
    const thetaT = Math.asin(sinThetaT);
    const deflection = Math.max(0, Math.tan(Math.max(0, thetaI - thetaT)) * height);

    if (deflection > maxDeflect) maxDeflect = deflection;
    raw.push({ u: i / count, deflection });
  }

  const norm = maxDeflect > 1e-6 ? maxDeflect : 1;
  return raw.map((p, idx) => ({
    u: p.u,
    deflection: idx === raw.length - 1 ? 0 : Math.min(1, p.deflection / norm),
  }));
}

/**
 * Builds a pure-SVG data URI encoding a 1D convex bezel displacement channel
 * in either Red (axis='x') or Green (axis='y'), with exact neutral 128 in the
 * flat interior so center typography experiences zero optical distortion.
 *
 * @param {{ axis: 'x' | 'y', bezelPct: number, strength?: number, ior?: number }} opts
 * @returns {string} `data:image/svg+xml;charset=utf-8,...`
 */
export function buildBezelDisplacementSvgUri({
  axis = 'x',
  bezelPct = 14,
  strength = 1.0,
  ior = 1.5,
} = {}) {
  const b = Math.max(2, Math.min(44, bezelPct));
  const profile = computeSnellBezelProfile(8, ior);
  const maxAmp = Math.round(124 * Math.max(0.1, Math.min(1, strength)));

  const colorForVal = (val) => {
    const c = Math.max(0, Math.min(255, Math.round(val)));
    return axis === 'x' ? `rgb(${c},0,0)` : `rgb(0,${c},0)`;
  };

  const stops = [];
  // Leading edge (left or top): bends light inward (+delta)
  for (const pt of profile) {
    const offset = +(pt.u * b).toFixed(2);
    const val = 128 + pt.deflection * maxAmp;
    stops.push(`<stop offset="${offset}%" stop-color="${colorForVal(val)}"/>`);
  }
  // Trailing edge (right or bottom): symmetric inward bend (-delta)
  for (let i = profile.length - 1; i >= 0; i--) {
    const pt = profile[i];
    const offset = +(100 - pt.u * b).toFixed(2);
    const val = 128 - pt.deflection * maxAmp;
    stops.push(`<stop offset="${offset}%" stop-color="${colorForVal(val)}"/>`);
  }

  const coords =
    axis === 'x'
      ? 'x1="0%" y1="0%" x2="100%" y2="0%"'
      : 'x1="0%" y1="0%" x2="0%" y2="100%"';

  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none">` +
    `<defs><linearGradient id="g" ${coords}>${stops.join('')}</linearGradient></defs>` +
    `<rect width="100" height="100" fill="url(#g)"/>` +
    `</svg>`;

  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

function createSvgNode(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function createRefractionFilter({
  id,
  bezelX,
  bezelY,
  scaleR,
  scaleG,
  scaleB,
  blurStd = 0,
}) {
  const filter = createSvgNode('filter', {
    id,
    x: '0%',
    y: '0%',
    width: '100%',
    height: '100%',
    'color-interpolation-filters': 'sRGB',
  });

  const xUri = buildBezelDisplacementSvgUri({ axis: 'x', bezelPct: bezelX, ior: 1.52 });
  const yUri = buildBezelDisplacementSvgUri({ axis: 'y', bezelPct: bezelY, ior: 1.52 });

  const feX = createSvgNode('feImage', {
    href: xUri,
    preserveAspectRatio: 'none',
    x: '0%',
    y: '0%',
    width: '100%',
    height: '100%',
    result: 'xMap',
  });
  const feY = createSvgNode('feImage', {
    href: yUri,
    preserveAspectRatio: 'none',
    x: '0%',
    y: '0%',
    width: '100%',
    height: '100%',
    result: 'yMap',
  });
  const feDispMap = createSvgNode('feComposite', {
    in: 'xMap',
    in2: 'yMap',
    operator: 'arithmetic',
    k1: '0',
    k2: '1',
    k3: '1',
    k4: '0',
    result: 'dispMap',
  });

  filter.append(feX, feY, feDispMap);

  let sourceName = 'SourceGraphic';
  if (blurStd > 0) {
    filter.append(
      createSvgNode('feGaussianBlur', {
        in: 'SourceGraphic',
        stdDeviation: blurStd,
        edgeMode: 'duplicate',
        result: 'preBlur',
      })
    );
    sourceName = 'preBlur';
  }

  // Chromatic dispersion: subtle RGB wavelength-dependent lens refraction on the bevel
  const dispR = createSvgNode('feDisplacementMap', {
    in: sourceName,
    in2: 'dispMap',
    scale: scaleR,
    xChannelSelector: 'R',
    yChannelSelector: 'G',
    result: 'dispR',
  });
  const dispG = createSvgNode('feDisplacementMap', {
    in: sourceName,
    in2: 'dispMap',
    scale: scaleG,
    xChannelSelector: 'R',
    yChannelSelector: 'G',
    result: 'dispG',
  });
  const dispB = createSvgNode('feDisplacementMap', {
    in: sourceName,
    in2: 'dispMap',
    scale: scaleB,
    xChannelSelector: 'R',
    yChannelSelector: 'G',
    result: 'dispB',
  });

  // Isolate R, G, B with intact alpha (avoids premultiplied-alpha zeroing in Skia/Chromium)
  // and recombine via exact disjoint screen blend: screen((R,0,0),(0,G,0),(0,0,B)) = (R,G,B).
  const chR = createSvgNode('feColorMatrix', {
    in: 'dispR',
    type: 'matrix',
    values: '1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0',
    result: 'rOnly',
  });
  const chG = createSvgNode('feColorMatrix', {
    in: 'dispG',
    type: 'matrix',
    values: '0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0',
    result: 'gOnly',
  });
  const chB = createSvgNode('feColorMatrix', {
    in: 'dispB',
    type: 'matrix',
    values: '0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0',
    result: 'bOnly',
  });

  const sumRG = createSvgNode('feBlend', {
    in: 'rOnly',
    in2: 'gOnly',
    mode: 'screen',
    result: 'rgOnly',
  });
  const sumRGB = createSvgNode('feBlend', {
    in: 'rgOnly',
    in2: 'bOnly',
    mode: 'screen',
    result: 'refracted',
  });

  filter.append(dispR, dispG, dispB, chR, chG, chB, sumRG, sumRGB);
  return filter;
}

/**
 * Detects whether the current browser reliably supports SVG `url(#...)`
 * inside CSS `backdrop-filter` (Chromium engines; Firefox & Safari fall back
 * cleanly to high-vibrancy frosted smoked-obsidian glass).
 */
export function supportsSvgBackdropRefraction() {
  if (typeof window === 'undefined' || typeof CSS === 'undefined') return false;
  if (typeof CSS.supports !== 'function') return false;
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent || '' : '';
  const isChromium = /Chrome\/|Chromium\/|Edg\//.test(ua) && !/Firefox\//.test(ua);
  if (!isChromium) return false;
  return (
    CSS.supports('backdrop-filter', 'url(#lg-refract-pill)') ||
    CSS.supports('-webkit-backdrop-filter', 'url(#lg-refract-pill)')
  );
}

/**
 * Mounts the shared SVG optical filter bank once per document.
 */
export function mountLiquidGlassFilters() {
  if (typeof document === 'undefined' || !document.body) return null;

  let svg = document.getElementById(FILTER_HOST_ID);
  if (!svg) {
    svg = createSvgNode('svg', {
      id: FILTER_HOST_ID,
      width: '0',
      height: '0',
      'aria-hidden': 'true',
      focusable: 'false',
    });
    svg.style.position = 'fixed';
    svg.style.inset = '0';
    svg.style.width = '0';
    svg.style.height = '0';
    svg.style.overflow = 'hidden';
    svg.style.pointerEvents = 'none';

    const defs = createSvgNode('defs');
    defs.append(
      createRefractionFilter({
        id: 'lg-refract-pill',
        bezelX: 12,
        bezelY: 24,
        scaleR: 15,
        scaleG: 12,
        scaleB: 9,
      }),
      createRefractionFilter({
        id: 'lg-refract-sheet',
        bezelX: 6,
        bezelY: 8,
        scaleR: 10,
        scaleG: 8,
        scaleB: 6,
      })
    );
    svg.appendChild(defs);
    document.body.appendChild(svg);
  }

  if (supportsSvgBackdropRefraction()) {
    document.documentElement.setAttribute('data-lg-refract', 'svg');
  } else {
    document.documentElement.setAttribute('data-lg-refract', 'frost');
  }

  return svg;
}

const SPECULAR_SELECTOR = [
  '.glass-surface',
  '.lg-surface',
  '.sim-card',
  '.stage-rail',
  '.obs-header.is-scrolled .header-inner',
  '.dialog-surface',
  '.help-modal',
  '.controls-drawer',
  '.sim-switch-popover',
].join(',');

let pointerSpecularWired = false;

/**
 * Attaches a single passive delegated pointer listener that updates `--lg-mx`
 * and `--lg-my` on hovered Liquid Glass surfaces. Zero timers, zero idle rAF.
 */
export function attachLiquidGlassSpecular() {
  if (pointerSpecularWired || typeof window === 'undefined' || typeof document === 'undefined') {
    return;
  }
  const prefersReduced =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const coarsePointer =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches;
  if (prefersReduced || coarsePointer) return;

  pointerSpecularWired = true;
  let activeEl = null;

  document.addEventListener(
    'pointermove',
    (event) => {
      if (document.body?.classList.contains('reduced-glass')) return;
      const target =
        event.target && typeof event.target.closest === 'function'
          ? event.target.closest(SPECULAR_SELECTOR)
          : null;

      if (activeEl && activeEl !== target) {
        activeEl.removeAttribute('data-lg-hover');
        activeEl = null;
      }
      if (!target) return;

      const rect = target.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const mx = Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100));
      const my = Math.max(0, Math.min(100, ((event.clientY - rect.top) / rect.height) * 100));
      target.style.setProperty('--lg-mx', `${mx.toFixed(1)}%`);
      target.style.setProperty('--lg-my', `${my.toFixed(1)}%`);
      if (activeEl !== target) {
        target.setAttribute('data-lg-hover', 'true');
        activeEl = target;
      }
    },
    { passive: true }
  );

  document.addEventListener(
    'pointerleave',
    () => {
      if (activeEl) {
        activeEl.removeAttribute('data-lg-hover');
        activeEl = null;
      }
    },
    { passive: true }
  );
}

/**
 * Convenience initializer for both Homepage and Simulators.
 */
export function initLiquidGlass() {
  mountLiquidGlassFilters();
  attachLiquidGlassSpecular();
}
