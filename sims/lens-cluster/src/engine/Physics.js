/**
 * Physics.js — Exact analytical & numerical Gravitational Lensing physics in Float64.
 *
 * Canonical source of truth shared between main.js telemetry, renderers,
 * GLSL/WGSL parity checks, and unit tests.
 *
 * Units:
 *   - Angular coordinates (theta, beta): arcseconds (")
 *   - Einstein radius thetaE: arcseconds (")
 *   - Fermat potential tau(theta; beta): arcsec^2
 *   - Cosmological scaling: z_lens = 0.39, z_source = 1.45 (SMACS-0723 / JWST-like)
 */

export const LENS_MODEL_LABELS = Object.freeze([
  'Point Mass',
  'SIE Elliptical',
  'NFW Cluster',
]);

export const LENS_CONSTANTS = Object.freeze({
  Z_LENS: 0.39,
  Z_SOURCE: 1.45,
  // M(< theta_E) = (c^2 / 4G) * (D_L D_S / D_LS) * theta_E^2 in 10^12 M_sun for theta_E in arcsec
  MASS_PER_ARCSEC2_1E12_MSUN: 0.2279,
  // Time-delay distance factor: (1 + z_L) / c * (D_L D_S / D_LS) in days / arcsec^2
  TIME_DELAY_DAYS_PER_ARCSEC2: 72.24,
  POINT_SOFTENING_FRAC: 0.015,
  SIE_CORE_FRAC: 0.035,
  NFW_CORE_FRAC: 0.04,
  NFW_RS_RATIO: 2.6,
  MAX_SUBHALOS: 256,
  MAX_CUSTOM_CLUMPS: 32,
  MAX_SOURCE_GALAXIES: 32,
  LUMINOUS_CATALOG_CAP: 18,
  FIELD_GRID_SIZE: 512,
  // 6 deterministic 3D foreground cluster member galaxies (arcsec normalized to thetaE = 2.85")
  SUBHALOS: Object.freeze([
    Object.freeze({ x: -1.25, y:  0.72, z:  0.45, bFrac: 0.24, coreFrac: 0.14, ellip: 0.22, angleRad:  0.42, tempK: 4100 }),
    Object.freeze({ x:  1.48, y: -0.58, z: -0.55, bFrac: 0.22, coreFrac: 0.14, ellip: 0.28, angleRad: -0.65, tempK: 3850 }),
    Object.freeze({ x:  0.55, y:  1.42, z:  0.65, bFrac: 0.18, coreFrac: 0.12, ellip: 0.18, angleRad:  1.10, tempK: 4350 }),
    Object.freeze({ x: -1.62, y: -1.05, z: -0.40, bFrac: 0.20, coreFrac: 0.13, ellip: 0.30, angleRad: -0.25, tempK: 3700 }),
    Object.freeze({ x:  2.15, y:  1.10, z: -0.75, bFrac: 0.16, coreFrac: 0.12, ellip: 0.24, angleRad:  0.80, tempK: 4500 }),
    Object.freeze({ x: -0.42, y: -1.85, z:  0.60, bFrac: 0.17, coreFrac: 0.13, ellip: 0.20, angleRad: -1.05, tempK: 3950 }),
  ]),
});

const SUBHALO_SEED = 0x4c454e53; // 'LENS'
const SOURCE_GALAXY_SEED = 0x53524347; // 'SRCG'
const PROC_SUBHALO_BFRAC_BUDGET = 0.42;
const NFW_FOUR_KS = 1.5588027073065065; // Exact xE / (NFW_RS_RATIO * g(xE)) for NFW_RS_RATIO = 2.6

// Stride for precomputed subhalo Float64Array:
// [x, y, bFrac, coreFrac, c, si, qClamped, q2, qp, sqrtQ, c2, s2, cs, refDkFactor]
const PRECOMP_SUBHALO_STRIDE = 14;
const _subhaloCatalogCache = new Map();
const _subhaloPrecompCache = new Map();

function createMulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  };
}

function buildSubhaloPrecomp(catalog) {
  const n = catalog.length;
  const arr = new Float64Array(n * PRECOMP_SUBHALO_STRIDE);
  for (let i = 0; i < n; i++) {
    const sh = catalog[i];
    const o = i * PRECOMP_SUBHALO_STRIDE;
    const c = Math.cos(sh.angleRad);
    const si = Math.sin(sh.angleRad);
    const qClamped = clamp(1.0 - sh.ellip, 0.45, 1.0);
    const q2 = qClamped * qClamped;
    const qp2 = 1.0 - q2;
    arr[o + 0] = sh.x;
    arr[o + 1] = sh.y;
    arr[o + 2] = sh.bFrac;
    arr[o + 3] = sh.coreFrac;
    arr[o + 4] = c;
    arr[o + 5] = si;
    arr[o + 6] = qClamped;
    arr[o + 7] = q2;
    arr[o + 8] = qp2 < 1e-6 ? 0.0 : Math.sqrt(qp2);
    arr[o + 9] = Math.sqrt(qClamped);
    arr[o + 10] = c * c;
    arr[o + 11] = si * si;
    arr[o + 12] = c * si;
    arr[o + 13] = 1.0 + q2 + 2.0 * qClamped;
  }
  return arr;
}

/**
 * Generates a deterministic catalog of NFW cluster subhalos (up to MAX_SUBHALOS = 256).
 * Entries 0..6 match LENS_CONSTANTS.SUBHALOS identically; entries 6..count follow a
 * projected 3D NFW radial distribution with mass-conserving power-law substructure masses.
 */
export function generateSubhaloCatalog(count = 64) {
  const n = Math.max(0, Math.min(LENS_CONSTANTS.MAX_SUBHALOS, Math.round(Number(count) || 0)));
  const cached = _subhaloCatalogCache.get(n);
  if (cached) {
    return cached;
  }

  const out = [];
  const heroCount = Math.min(n, LENS_CONSTANTS.SUBHALOS.length);
  for (let i = 0; i < heroCount; i++) {
    out.push(LENS_CONSTANTS.SUBHALOS[i]);
  }
  if (n > LENS_CONSTANTS.SUBHALOS.length) {
    const rng = createMulberry32(SUBHALO_SEED);
    let rawProcSum = 0.0;
    for (let i = LENS_CONSTANTS.SUBHALOS.length; i < n; i++) {
      const uRad = rng();
      const angle = rng() * Math.PI * 2.0;
      const zRand = rng();
      const uMass = rng();
      const coreU = rng();
      const ellipU = rng();
      const paU = rng();
      const tempU = rng();

      // Projected 3D NFW-like radius in [0.45, 3.60] (normalized to thetaE = 2.85")
      const r = 0.45 + 3.15 * Math.pow(uRad, 0.72);
      const x = r * Math.cos(angle);
      const y = r * Math.sin(angle);
      const z = (zRand * 2.0 - 1.0) * 1.15;

      // Power-law substructure mass profile normalized below to conserve total cluster mass
      const bFrac = 0.010 + 0.035 * Math.pow(uMass, 2.2);
      rawProcSum += bFrac;
      const coreFrac = 0.06 + 0.08 * coreU;
      const ellip = 0.08 + 0.28 * ellipU;
      const angleRad = (paU - 0.5) * Math.PI * 2.0;
      const tempK = i < LENS_CONSTANTS.LUMINOUS_CATALOG_CAP ? 3500.0 + 1200.0 * tempU : -1.0;

      out.push({ x, y, z, bFrac, coreFrac, ellip, angleRad, tempK });
    }
    if (rawProcSum > PROC_SUBHALO_BFRAC_BUDGET) {
      const scale = PROC_SUBHALO_BFRAC_BUDGET / rawProcSum;
      for (let i = heroCount; i < n; i++) {
        out[i].bFrac *= scale;
      }
    }
    for (let i = heroCount; i < n; i++) {
      Object.freeze(out[i]);
    }
  }
  Object.freeze(out);
  _subhaloCatalogCache.set(n, out);
  _subhaloPrecompCache.set(n, buildSubhaloPrecomp(out));
  return out;
}

function getPrecompSubhalos(count) {
  const n = Math.max(0, Math.min(LENS_CONSTANTS.MAX_SUBHALOS, Math.round(Number(count) || 0)));
  let arr = _subhaloPrecompCache.get(n);
  if (!arr) {
    generateSubhaloCatalog(n);
    arr = _subhaloPrecompCache.get(n);
  }
  return arr;
}

/**
 * Generates 24 deterministic JWST deep-field background source galaxies.
 * Entries 0..5 match the canonical 5 strong-lensing & outer-field galaxies;
 * entries 5..24 populate the wider deep field with spiral and elliptical sources.
 */
export function generateSourceGalaxyCatalog() {
  const catalog = [
    // kind: 0 = spiral (rel scale), 1 = elliptical (rel scale), 2 = spiral (abs scale), 3 = elliptical (abs scale)
    { x: -0.78, y: 0.86, scale: 0.72, paRad: -0.85, inclOrQ: 0.56, extra: 0.40, kind: 0, weight: 1.0, tint: [0.30, 0.62, 1.48], tempK: 4800.0 },
    { x: 0.92, y: 0.52, scale: 0.44, paRad: 0.70, inclOrQ: 0.58, extra: 1.75, kind: 1, weight: 1.0, tint: [1.0, 1.0, 1.0], tempK: 2650.0 },
    { x: 0.16, y: -0.14, scale: 0.42, paRad: 1.30, inclOrQ: 0.72, extra: 0.32, kind: 0, weight: 1.0, tint: [0.95, 0.46, 0.78], tempK: 3900.0 },
    { x: -3.85, y: -2.55, scale: 0.78, paRad: -0.42, inclOrQ: 0.55, extra: 0.30, kind: 2, weight: 1.0, tint: [0.38, 0.72, 1.35], tempK: 4400.0 },
    { x: 4.10, y: 2.35, scale: 0.62, paRad: 0.95, inclOrQ: 0.74, extra: 1.25, kind: 3, weight: 1.0, tint: [1.0, 1.0, 1.0], tempK: 3600.0 },
  ];

  const rng = createMulberry32(SOURCE_GALAXY_SEED);
  for (let i = 5; i < 24; i++) {
    const r = 1.65 + 3.45 * Math.sqrt(rng());
    const ang = rng() * Math.PI * 2.0;
    const x = clamp(r * Math.cos(ang), -4.85, 4.85);
    const y = clamp(r * Math.sin(ang), -4.85, 4.85);
    const isEllip = rng() < 0.38;
    const scale = 0.18 + 0.34 * rng();
    const paRad = (rng() - 0.5) * Math.PI * 2.0;
    const inclOrQ = 0.45 + 0.45 * rng();
    const extra = isEllip ? (0.85 + 0.95 * rng()) : (0.18 + 0.42 * rng());
    const weight = 0.45 + 0.40 * rng();
    const tintRoll = rng();
    const tint = isEllip
      ? [1.0, 1.0, 1.0]
      : tintRoll < 0.5
        ? [0.34, 0.68, 1.42]
        : tintRoll < 0.8
          ? [0.76, 0.58, 1.28]
          : [1.15, 0.62, 0.82];
    const tempK = isEllip ? (2700.0 + 1300.0 * rng()) : (3800.0 + 1400.0 * rng());

    catalog.push({
      x,
      y,
      scale,
      paRad,
      inclOrQ,
      extra,
      kind: isEllip ? 3 : 2,
      weight,
      tint,
      tempK,
    });
  }
  return catalog;
}

/**
 * Packs user-placed custom clumps first ([0..customCount)), followed by
 * deterministic NFW catalog subhalos ([customCount..customCount + catalogCount)).
 * Layout per SubhaloEntry (32 bytes / 8 floats):
 *   vec4 pos_bFrac  = (x, y, bFrac, z)
 *   vec4 shape_meta = (coreFrac, ellip, angleRad, tempK)
 */
export function packSubhalosBuffer(subhaloCount = 64, customClumps = [], outF32 = null) {
  const maxEntries = LENS_CONSTANTS.MAX_CUSTOM_CLUMPS + LENS_CONSTANTS.MAX_SUBHALOS;
  const f32 = outF32 instanceof Float32Array && outF32.length >= maxEntries * 8
    ? outF32
    : new Float32Array(maxEntries * 8);
  f32.fill(0);

  const clumps = Array.isArray(customClumps)
    ? customClumps.slice(0, LENS_CONSTANTS.MAX_CUSTOM_CLUMPS)
    : [];
  let cursor = 0;

  for (let i = 0; i < clumps.length; i++) {
    const c = clumps[i];
    const o = cursor * 8;
    f32[o + 0] = Number.isFinite(Number(c?.x)) ? Number(c.x) : 0.0;
    f32[o + 1] = Number.isFinite(Number(c?.y)) ? Number(c.y) : 0.0;
    f32[o + 2] = Number.isFinite(Number(c?.bFrac)) ? Number(c.bFrac) : 0.28;
    f32[o + 3] = Number.isFinite(Number(c?.z)) ? Number(c.z) : 0.0;
    f32[o + 4] = Number.isFinite(Number(c?.coreFrac)) ? Number(c.coreFrac) : 0.10;
    f32[o + 5] = Number.isFinite(Number(c?.ellip)) ? Number(c.ellip) : 0.14;
    f32[o + 6] = Number.isFinite(Number(c?.angleRad)) ? Number(c.angleRad) : 0.0;
    f32[o + 7] = Number.isFinite(Number(c?.tempK)) ? Number(c.tempK) : 4400.0;
    cursor++;
  }

  const catalog = generateSubhaloCatalog(subhaloCount);
  for (let i = 0; i < catalog.length; i++) {
    const s = catalog[i];
    const o = cursor * 8;
    f32[o + 0] = s.x;
    f32[o + 1] = s.y;
    f32[o + 2] = s.bFrac;
    f32[o + 3] = s.z;
    f32[o + 4] = s.coreFrac;
    f32[o + 5] = s.ellip;
    f32[o + 6] = s.angleRad;
    f32[o + 7] = s.tempK;
    cursor++;
  }

  return f32;
}

/**
 * Packs deep-field background galaxies into storage layout (48 bytes / 12 floats per entry):
 *   vec4 pos_scale_pa  = (x, y, scale, paRad)
 *   vec4 incl_q_kind_wt = (inclOrQ, extra, kind, weight)
 *   vec4 tint_temp     = (tint.r, tint.g, tint.b, tempK)
 */
export function packSourceGalaxiesBuffer(catalog = null, outF32 = null) {
  const list = Array.isArray(catalog) ? catalog : generateSourceGalaxyCatalog();
  const maxEntries = LENS_CONSTANTS.MAX_SOURCE_GALAXIES;
  const f32 = outF32 instanceof Float32Array && outF32.length >= maxEntries * 12
    ? outF32
    : new Float32Array(maxEntries * 12);
  f32.fill(0);

  const n = Math.min(list.length, maxEntries);
  for (let i = 0; i < n; i++) {
    const g = list[i];
    const o = i * 12;
    f32[o + 0] = g.x;
    f32[o + 1] = g.y;
    f32[o + 2] = g.scale;
    f32[o + 3] = g.paRad;
    f32[o + 4] = g.inclOrQ;
    f32[o + 5] = g.extra;
    f32[o + 6] = g.kind;
    f32[o + 7] = g.weight;
    f32[o + 8] = g.tint[0];
    f32[o + 9] = g.tint[1];
    f32[o + 10] = g.tint[2];
    f32[o + 11] = g.tempK;
  }
  return f32;
}

const DEG2RAD = Math.PI / 180;

function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

/**
 * Computes C-infinity smooth NFW projection functions g(x), F(x), and h_psi(x)
 * across all x > 0 using exact analytic branches and Taylor matching near x = 1.
 *
 * g(x)   = ln(x/2) + C(x)
 * F(x)   = (1 - C(x)) / (x^2 - 1)
 * h_psi  = ln^2(x/2) + (x^2 - 1) * C(x)^2    [satisfies dh_psi/dx = 2*g(x)/x]
 */
export function evalNfwFunctions(rawX) {
  const x = Math.max(rawX, 1e-4);
  const lnHalfX = Math.log(0.5 * x);
  const d = x - 1.0;

  let C;
  let F;
  if (Math.abs(d) < 0.02) {
    // Exact Taylor series of C(1 + d) = acosh(1/x)/sqrt(1-x^2) = acos(1/x)/sqrt(x^2-1)
    C = 1.0 + d * (-2.0 / 3.0 + d * (7.0 / 15.0 + d * (-12.0 / 35.0 + d * (83.0 / 315.0))));
    F = (2.0 / 3.0 + d * (-7.0 / 15.0 + d * (12.0 / 35.0 - d * (83.0 / 315.0)))) / (2.0 + d);
  } else if (x < 1.0) {
    const oneMinusX2 = 1.0 - x * x;
    const sq = Math.sqrt(oneMinusX2);
    C = Math.acosh(1.0 / x) / sq;
    F = (C - 1.0) / oneMinusX2;
  } else {
    const x2Minus1 = x * x - 1.0;
    const sq = Math.sqrt(x2Minus1);
    C = Math.acos(1.0 / x) / sq;
    F = (1.0 - C) / x2Minus1;
  }

  const g = lnHalfX + C;
  const hPsi = lnHalfX * lnHalfX + (x * x - 1.0) * C * C;
  return { g, F, hPsi };
}

/**
 * Fast softened SIE evaluation using precomputed trig & ellipticity constants.
 * mode: 0 = deflection only (ax, ay), 1 = deflection + Hessian, 2 = full (psi + alpha + Hessian).
 */
function addSoftenedSiePrecomp(
  acc, tx, ty, b, s, c, si, qClamped, q2, qp, sqrtQ, c2, s2, cs, refDkFactor, mode
) {
  const xp = c * tx + si * ty;
  const yp = -si * tx + c * ty;
  const s2Val = s * s;
  const psiK = Math.sqrt(q2 * (s2Val + xp * xp) + yp * yp + 1e-12);

  let axp;
  let ayp;

  if (qp === 0.0) {
    const denom = psiK + s;
    const invD = 1.0 / (denom > 1e-7 ? denom : 1e-7);
    axp = b * xp * invD;
    ayp = b * yp * invD;
    if (mode >= 1) {
      const invPsi = 1.0 / (psiK > 1e-7 ? psiK : 1e-7);
      const pxxp = b * invD * (1.0 - xp * xp * invPsi * invD);
      const pyyp = b * invD * (1.0 - yp * yp * invPsi * invD);
      const pxyp = -b * xp * yp * invPsi * invD * invD;
      acc.psiXX += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
      acc.psiYY += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
      acc.psiXY += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
      if (mode >= 2) {
        const r2 = xp * xp + yp * yp + s2Val;
        acc.psi += b * (Math.sqrt(r2) - s - s * Math.log(0.5 * (psiK + s) / (s > 1e-6 ? s : 1e-6)));
      }
    }
  } else {
    const ps = psiK + s;
    const pqs = psiK + q2 * s;
    const bSqrtQ = b * sqrtQ;
    const bSqrtQOverQp = bSqrtQ / qp;
    axp = bSqrtQOverQp * Math.atan((qp * xp) / (ps > 1e-7 ? ps : 1e-7));
    const rawArg = (qp * yp) / (pqs > 1e-7 ? pqs : 1e-7);
    const arg = rawArg < -0.999999 ? -0.999999 : rawArg > 0.999999 ? 0.999999 : rawArg;
    ayp = bSqrtQOverQp * Math.atanh(arg);

    if (mode >= 1) {
      let dK = xp * xp + yp * yp + (1.0 + q2) * s2Val + 2.0 * s * psiK;
      if (dK < 1e-9) dK = 1e-9;
      const psiDk = psiK * dK;
      const invPsiDk = 1.0 / (psiDk > 1e-10 ? psiDk : 1e-10);
      const pxxp = bSqrtQ * (q2 * s2Val + yp * yp + s * psiK) * invPsiDk;
      const pyyp = bSqrtQ * (xp * xp + s2Val + s * psiK) * invPsiDk;
      const pxyp = -bSqrtQ * xp * yp * invPsiDk;
      acc.psiXX += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
      acc.psiYY += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
      acc.psiXY += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
      if (mode >= 2) {
        const refDk = refDkFactor * s2Val;
        const ratio = dK / (refDk > 1e-12 ? refDk : 1e-12);
        acc.psi += xp * axp + yp * ayp - 0.5 * bSqrtQ * s * Math.log(ratio > 1e-12 ? ratio : 1e-12);
      }
    }
  }

  acc.ax += c * axp - si * ayp;
  acc.ay += si * axp + c * ayp;
}

function buildLensContext(params = {}) {
  const lensModel = (params.lensModel | 0);
  const thetaE = Math.max(0.25, Number(params.einsteinRadius) || 2.85);
  const ellip = clamp(Number(params.ellipticity) || 0.0, 0.0, 0.72);
  const extShear = clamp(Number(params.extShear) || 0.0, 0.0, 0.40);
  const lensAngleRad = (Number(params.lensAngleDeg) || 0.0) * DEG2RAD;
  const shearAngleRad = (Number(params.shearAngleDeg) || 0.0) * DEG2RAD;
  const subhaloStrength = clamp(Number(params.subhaloStrength) || 0.0, 0.0, 3.0);
  const subhaloCount = params.subhaloCount !== undefined
    ? Math.max(0, Math.min(LENS_CONSTANTS.MAX_SUBHALOS, Math.round(Number(params.subhaloCount) || 0)))
    : LENS_CONSTANTS.SUBHALOS.length;

  const cLens = Math.cos(lensAngleRad);
  const siLens = Math.sin(lensAngleRad);
  const c2Lens = cLens * cLens;
  const s2Lens = siLens * siLens;
  const csLens = cLens * siLens;

  const qSie = clamp(1.0 - ellip, 0.25, 1.0);
  const q2Sie = qSie * qSie;
  const qp2Sie = 1.0 - q2Sie;
  const qpSie = qp2Sie < 1e-6 ? 0.0 : Math.sqrt(qp2Sie);
  const sqrtQSie = Math.sqrt(qSie);
  const refDkFactorSie = 1.0 + q2Sie + 2.0 * qSie;

  const qNfw = clamp(1.0 - ellip, 0.30, 1.0);
  const q2Nfw = qNfw * qNfw;
  const q4Nfw = q2Nfw * q2Nfw;
  const rs = LENS_CONSTANTS.NFW_RS_RATIO * thetaE;
  const coreNfw = LENS_CONSTANTS.NFW_CORE_FRAC * thetaE;
  const psiNormNfw = 0.5 * NFW_FOUR_KS * rs * rs;

  const hasShear = extShear > 1e-6;
  const g1 = hasShear ? extShear * Math.cos(2.0 * shearAngleRad) : 0.0;
  const g2 = hasShear ? extShear * Math.sin(2.0 * shearAngleRad) : 0.0;

  let subPrecomp = null;
  let subCountActive = 0;
  if (lensModel === 2 && subhaloStrength > 1e-5 && subhaloCount > 0) {
    subPrecomp = getPrecompSubhalos(subhaloCount);
    subCountActive = subPrecomp.length / PRECOMP_SUBHALO_STRIDE;
  }

  let clumpPrecomp = null;
  let clumpCount = 0;
  if (Array.isArray(params.customClumps) && params.customClumps.length > 0) {
    clumpCount = Math.min(params.customClumps.length, LENS_CONSTANTS.MAX_CUSTOM_CLUMPS);
    clumpPrecomp = new Float64Array(clumpCount * PRECOMP_SUBHALO_STRIDE);
    for (let i = 0; i < clumpCount; i++) {
      const cl = params.customClumps[i];
      const o = i * PRECOMP_SUBHALO_STRIDE;
      const ang = Number(cl?.angleRad) || 0.0;
      const c = Math.cos(ang);
      const si = Math.sin(ang);
      const qClamped = clamp(1.0 - (Number(cl?.ellip) || 0.14), 0.45, 1.0);
      const q2 = qClamped * qClamped;
      const qp2 = 1.0 - q2;
      clumpPrecomp[o + 0] = Number(cl?.x) || 0.0;
      clumpPrecomp[o + 1] = Number(cl?.y) || 0.0;
      clumpPrecomp[o + 2] = (Number(cl?.bFrac) || 0.28) * thetaE;
      clumpPrecomp[o + 3] = (Number(cl?.coreFrac) || 0.10) * thetaE;
      clumpPrecomp[o + 4] = c;
      clumpPrecomp[o + 5] = si;
      clumpPrecomp[o + 6] = qClamped;
      clumpPrecomp[o + 7] = q2;
      clumpPrecomp[o + 8] = qp2 < 1e-6 ? 0.0 : Math.sqrt(qp2);
      clumpPrecomp[o + 9] = Math.sqrt(qClamped);
      clumpPrecomp[o + 10] = c * c;
      clumpPrecomp[o + 11] = si * si;
      clumpPrecomp[o + 12] = c * si;
      clumpPrecomp[o + 13] = 1.0 + q2 + 2.0 * qClamped;
    }
  }

  return {
    lensModel,
    thetaE,
    te2: thetaE * thetaE,
    epsPm: LENS_CONSTANTS.POINT_SOFTENING_FRAC * thetaE,
    sSie: LENS_CONSTANTS.SIE_CORE_FRAC * thetaE,
    cLens,
    siLens,
    c2Lens,
    s2Lens,
    csLens,
    qSie,
    q2Sie,
    qpSie,
    sqrtQSie,
    refDkFactorSie,
    q2Nfw,
    q4Nfw,
    rs,
    invRs: 1.0 / rs,
    core2Nfw: coreNfw * coreNfw,
    psiNormNfw,
    subhaloStrength,
    clusterScale: thetaE / 2.85,
    subPrecomp,
    subCountActive,
    clumpPrecomp,
    clumpCount,
    hasShear,
    g1,
    g2,
  };
}

function evalLensFieldCtx(tx, ty, ctx, acc, mode) {
  acc.psi = 0.0;
  acc.ax = 0.0;
  acc.ay = 0.0;
  acc.psiXX = 0.0;
  acc.psiYY = 0.0;
  acc.psiXY = 0.0;

  if (ctx.lensModel === 0) {
    const eps2 = ctx.epsPm * ctx.epsPm;
    const r2 = tx * tx + ty * ty + eps2;
    const te2 = ctx.te2;
    const invR2 = 1.0 / r2;
    acc.ax = te2 * tx * invR2;
    acc.ay = te2 * ty * invR2;
    if (mode >= 1) {
      const invR4 = invR2 * invR2;
      acc.psiXX = te2 * (r2 - 2.0 * tx * tx) * invR4;
      acc.psiYY = te2 * (r2 - 2.0 * ty * ty) * invR4;
      acc.psiXY = -2.0 * te2 * tx * ty * invR4;
      if (mode >= 2) {
        acc.psi = 0.5 * te2 * Math.log(r2 / (eps2 > 1e-12 ? eps2 : 1e-12));
      }
    }
  } else if (ctx.lensModel === 1) {
    addSoftenedSiePrecomp(
      acc, tx, ty, ctx.thetaE, ctx.sSie,
      ctx.cLens, ctx.siLens, ctx.qSie, ctx.q2Sie, ctx.qpSie, ctx.sqrtQSie,
      ctx.c2Lens, ctx.s2Lens, ctx.csLens, ctx.refDkFactorSie, mode
    );
  } else {
    const c = ctx.cLens;
    const si = ctx.siLens;
    const xp = c * tx + si * ty;
    const yp = -si * tx + c * ty;

    const R2 = ctx.q2Nfw * xp * xp + yp * yp + ctx.core2Nfw;
    const R = Math.sqrt(R2);
    const u = R * ctx.invRs;
    const nfw = evalNfwFunctions(u);

    const a1 = NFW_FOUR_KS * (nfw.g / (u * u));
    const axp = a1 * ctx.q2Nfw * xp;
    const ayp = a1 * yp;
    acc.ax = c * axp - si * ayp;
    acc.ay = si * axp + c * ayp;

    if (mode >= 1) {
      const kappaRad = 0.5 * NFW_FOUR_KS * nfw.F;
      const a2 = (2.0 * (kappaRad - a1)) / (R2 > 1e-9 ? R2 : 1e-9);
      const pxxp = ctx.q2Nfw * a1 + ctx.q4Nfw * xp * xp * a2;
      const pyyp = a1 + yp * yp * a2;
      const pxyp = ctx.q2Nfw * xp * yp * a2;
      acc.psiXX = ctx.c2Lens * pxxp - 2.0 * ctx.csLens * pxyp + ctx.s2Lens * pyyp;
      acc.psiYY = ctx.s2Lens * pxxp + 2.0 * ctx.csLens * pxyp + ctx.c2Lens * pyyp;
      acc.psiXY = ctx.csLens * (pxxp - pyyp) + (ctx.c2Lens - ctx.s2Lens) * pxyp;
      if (mode >= 2) {
        acc.psi = ctx.psiNormNfw * nfw.hPsi;
      }
    }

    if (ctx.subCountActive > 0) {
      const arr = ctx.subPrecomp;
      const clusterScale = ctx.clusterScale;
      const bMul = ctx.thetaE * ctx.subhaloStrength;
      const sMul = ctx.thetaE;
      for (let i = 0; i < ctx.subCountActive; i++) {
        const o = i * PRECOMP_SUBHALO_STRIDE;
        addSoftenedSiePrecomp(
          acc,
          tx - arr[o + 0] * clusterScale,
          ty - arr[o + 1] * clusterScale,
          arr[o + 2] * bMul,
          arr[o + 3] * sMul,
          arr[o + 4], arr[o + 5], arr[o + 6], arr[o + 7], arr[o + 8],
          arr[o + 9], arr[o + 10], arr[o + 11], arr[o + 12], arr[o + 13],
          mode
        );
      }
    }
  }

  if (ctx.clumpCount > 0) {
    const arr = ctx.clumpPrecomp;
    for (let i = 0; i < ctx.clumpCount; i++) {
      const o = i * PRECOMP_SUBHALO_STRIDE;
      addSoftenedSiePrecomp(
        acc,
        tx - arr[o + 0],
        ty - arr[o + 1],
        arr[o + 2],
        arr[o + 3],
        arr[o + 4], arr[o + 5], arr[o + 6], arr[o + 7], arr[o + 8],
        arr[o + 9], arr[o + 10], arr[o + 11], arr[o + 12], arr[o + 13],
        mode
      );
    }
  }

  if (ctx.hasShear) {
    const g1 = ctx.g1;
    const g2 = ctx.g2;
    acc.ax += g1 * tx + g2 * ty;
    acc.ay += g2 * tx - g1 * ty;
    if (mode >= 1) {
      acc.psiXX += g1;
      acc.psiYY -= g1;
      acc.psiXY += g2;
      if (mode >= 2) {
        acc.psi += 0.5 * (g1 * (tx * tx - ty * ty) + 2.0 * g2 * tx * ty);
      }
    }
  }
}

const _sharedAcc = { psi: 0.0, ax: 0.0, ay: 0.0, psiXX: 0.0, psiYY: 0.0, psiXY: 0.0 };

/**
 * Evaluates full analytical lensing potential, deflection vector, Hessian,
 * convergence kappa, shear gamma, Jacobian eigenvalues lambdaT/lambdaR,
 * and scalar magnification mu at angular coordinate (tx, ty) [arcsec].
 */
export function evalLensField(tx, ty, params = {}) {
  const ctx = buildLensContext(params);
  evalLensFieldCtx(tx, ty, ctx, _sharedAcc, 2);

  const kappa = 0.5 * (_sharedAcc.psiXX + _sharedAcc.psiYY);
  const gamma1 = 0.5 * (_sharedAcc.psiXX - _sharedAcc.psiYY);
  const gamma2 = _sharedAcc.psiXY;
  const gamma = Math.hypot(gamma1, gamma2);

  const a11 = 1.0 - _sharedAcc.psiXX;
  const a22 = 1.0 - _sharedAcc.psiYY;
  const a12 = -_sharedAcc.psiXY;
  const detA = a11 * a22 - a12 * a12;
  const lambdaT = 1.0 - kappa - gamma;
  const lambdaR = 1.0 - kappa + gamma;
  const mu = 1.0 / Math.max(Math.abs(detA), 1e-3);

  return {
    psi: _sharedAcc.psi,
    ax: _sharedAcc.ax,
    ay: _sharedAcc.ay,
    psiXX: _sharedAcc.psiXX,
    psiYY: _sharedAcc.psiYY,
    psiXY: _sharedAcc.psiXY,
    kappa,
    gamma1,
    gamma2,
    gamma,
    detA,
    lambdaT,
    lambdaR,
    mu,
  };
}

/**
 * Evaluates dimensionless Fermat arrival-time surface tau(theta; beta) in arcsec^2.
 */
export function evalFermatPotential(tx, ty, sx, sy, params = {}) {
  const field = evalLensField(tx, ty, params);
  const dx = tx - sx;
  const dy = ty - sy;
  return 0.5 * (dx * dx + dy * dy) - field.psi;
}

/**
 * Exact Paczynski analytical formulas for an axisymmetric unsheared Point-Mass lens.
 */
export function evalPointMassExact(uNorm, thetaE) {
  const u = Math.max(Math.abs(uNorm), 1e-4);
  const sq = Math.sqrt(u * u + 4.0);
  const thetaPlus = 0.5 * thetaE * (u + sq);
  const thetaMinus = 0.5 * thetaE * (u - sq);
  const muTot = (u * u + 2.0) / (u * sq);
  const muPlus = 0.5 * (muTot + 1.0);
  const muMinus = 0.5 * (1.0 - muTot); // Negative parity
  const dTauDimless = 0.5 * u * sq + Math.log((sq + u) / (sq - u));
  const deltaTauArcsec2 = thetaE * thetaE * dTauDimless;
  return {
    u,
    thetaPlus,
    thetaMinus,
    muTot,
    muPlus,
    muMinus,
    deltaTauArcsec2,
    timeDelayDays: LENS_CONSTANTS.TIME_DELAY_DAYS_PER_ARCSEC2 * deltaTauArcsec2,
  };
}

const SOLVE_GRID_N = 40;
const _solveRxGrid = new Float64Array(SOLVE_GRID_N * SOLVE_GRID_N);
const _solveRyGrid = new Float64Array(SOLVE_GRID_N * SOLVE_GRID_N);
const _solveErr2Grid = new Float64Array(SOLVE_GRID_N * SOLVE_GRID_N);
const _cachedAxGrid = new Float64Array(SOLVE_GRID_N * SOLVE_GRID_N);
const _cachedAyGrid = new Float64Array(SOLVE_GRID_N * SOLVE_GRID_N);
let _cachedGridLensKey = '';
let _cachedGridCtx = null;
let _lastSolveFullKey = '';
let _lastSolveResult = null;
let _lastSolveLensKey = '';
let _lastSolveImages = null;

function buildLensParamsKey(params) {
  const lensModel = (params.lensModel | 0);
  const thetaE = Math.max(0.25, Number(params.einsteinRadius) || 2.85);
  const ellip = clamp(Number(params.ellipticity) || 0.0, 0.0, 0.72);
  const extShear = clamp(Number(params.extShear) || 0.0, 0.0, 0.40);
  const lensAngleDeg = Number(params.lensAngleDeg) || 0.0;
  const shearAngleDeg = Number(params.shearAngleDeg) || 0.0;
  const subhaloStrength = clamp(Number(params.subhaloStrength) || 0.0, 0.0, 3.0);
  const subhaloCount = params.subhaloCount !== undefined
    ? Math.max(0, Math.min(LENS_CONSTANTS.MAX_SUBHALOS, Math.round(Number(params.subhaloCount) || 0)))
    : LENS_CONSTANTS.SUBHALOS.length;
  let clumpKey = '0';
  if (Array.isArray(params.customClumps) && params.customClumps.length > 0) {
    const n = Math.min(params.customClumps.length, LENS_CONSTANTS.MAX_CUSTOM_CLUMPS);
    let parts = `${n}`;
    for (let i = 0; i < n; i++) {
      const cl = params.customClumps[i];
      parts += `:${Number(cl?.x) || 0},${Number(cl?.y) || 0},${Number(cl?.bFrac) || 0.28},${Number(cl?.coreFrac) || 0.1},${Number(cl?.ellip) || 0.14},${Number(cl?.angleRad) || 0}`;
    }
    clumpKey = parts;
  }
  return `${lensModel}|${thetaE}|${ellip}|${extShear}|${lensAngleDeg}|${shearAngleDeg}|${subhaloStrength}|${subhaloCount}|${clumpKey}`;
}

const _polarRingSeedsCos = new Float64Array(24);
const _polarRingSeedsSin = new Float64Array(24);
for (let k = 0; k < 24; k++) {
  const ang = (k * 2.0 * Math.PI) / 24.0;
  _polarRingSeedsCos[k] = Math.cos(ang);
  _polarRingSeedsSin[k] = Math.sin(ang);
}

/**
 * Finds all lensed images of point source (sourceX, sourceY) by scanning a 40x40 grid
 * over [-3.1*thetaE, +3.1*thetaE]^2 (cached per lens state) and polishing local minima
 * and warm-started seeds with damped Newton-Raphson.
 */
export function solveLensedImages(params = {}) {
  const thetaE = Math.max(0.25, Number(params.einsteinRadius) || 2.85);
  const sx = Number(params.sourceX) || 0.0;
  const sy = Number(params.sourceY) || 0.0;
  const extShear = Math.max(0.0, Number(params.extShear) || 0.0);
  const lensModel = (params.lensModel | 0);
  const offset = Math.hypot(sx, sy);

  const lensKey = buildLensParamsKey(params);
  const fullKey = `${lensKey}|${sx}|${sy}`;
  if (fullKey === _lastSolveFullKey && _lastSolveResult) {
    return _lastSolveResult;
  }

  const customClumpCount = Array.isArray(params.customClumps) ? params.customClumps.length : 0;

  // Axisymmetric Einstein ring special case
  if (lensModel === 0 && extShear < 1e-4 && customClumpCount === 0 && offset < 0.02 * thetaE) {
    const uEff = Math.max(offset / thetaE, 0.015);
    const ex = evalPointMassExact(uEff, thetaE);
    const res = {
      isEinsteinRing: true,
      images: [
        { x: thetaE, y: 0.0, mu: ex.muPlus, parity: 1, tau: evalFermatPotential(thetaE, 0.0, sx, sy, params) },
        { x: -thetaE, y: 0.0, mu: Math.abs(ex.muMinus), parity: -1, tau: evalFermatPotential(-thetaE, 0.0, sx, sy, params) },
      ],
      totalMag: ex.muTot,
      timeDelayDays: 0.0,
    };
    _lastSolveFullKey = fullKey;
    _lastSolveResult = res;
    _lastSolveLensKey = lensKey;
    _lastSolveImages = res.images;
    return res;
  }

  const N = SOLVE_GRID_N;
  const extent = 3.1 * thetaE;
  const step = (2.0 * extent) / (N - 1);
  const acc = _sharedAcc;

  let ctx;
  if (lensKey === _cachedGridLensKey && _cachedGridCtx) {
    ctx = _cachedGridCtx;
  } else {
    ctx = buildLensContext(params);
    for (let iy = 0; iy < N; iy++) {
      const ty = -extent + iy * step;
      const row = iy * N;
      for (let ix = 0; ix < N; ix++) {
        const tx = -extent + ix * step;
        evalLensFieldCtx(tx, ty, ctx, acc, 0);
        const idx = row + ix;
        _cachedAxGrid[idx] = acc.ax;
        _cachedAyGrid[idx] = acc.ay;
      }
    }
    _cachedGridLensKey = lensKey;
    _cachedGridCtx = ctx;
  }

  for (let iy = 0; iy < N; iy++) {
    const ty = -extent + iy * step;
    const row = iy * N;
    for (let ix = 0; ix < N; ix++) {
      const tx = -extent + ix * step;
      const idx = row + ix;
      const rx = tx - _cachedAxGrid[idx] - sx;
      const ry = ty - _cachedAyGrid[idx] - sy;
      _solveRxGrid[idx] = rx;
      _solveRyGrid[idx] = ry;
      _solveErr2Grid[idx] = rx * rx + ry * ry;
    }
  }

  const seeds = [];
  // Warm-start seeds from previous solve with the same lens parameters
  if (lensKey === _lastSolveLensKey && _lastSolveImages && _lastSolveImages.length > 0) {
    for (let i = 0; i < _lastSolveImages.length; i++) {
      seeds.push([_lastSolveImages[i].x, _lastSolveImages[i].y, -1.0]);
    }
  }

  for (let iy = 0; iy < N - 1; iy++) {
    const row = iy * N;
    for (let ix = 0; ix < N - 1; ix++) {
      const i00 = row + ix;
      const i10 = i00 + 1;
      const i01 = i00 + N;
      const i11 = i01 + 1;
      const rx00 = _solveRxGrid[i00], rx10 = _solveRxGrid[i10], rx01 = _solveRxGrid[i01], rx11 = _solveRxGrid[i11];
      const rxMin = rx00 < rx10 ? (rx00 < rx01 ? (rx00 < rx11 ? rx00 : rx11) : (rx01 < rx11 ? rx01 : rx11))
        : (rx10 < rx01 ? (rx10 < rx11 ? rx10 : rx11) : (rx01 < rx11 ? rx01 : rx11));
      if (rxMin > 0.0) continue;
      const rxMax = rx00 > rx10 ? (rx00 > rx01 ? (rx00 > rx11 ? rx00 : rx11) : (rx01 > rx11 ? rx01 : rx11))
        : (rx10 > rx01 ? (rx10 > rx11 ? rx10 : rx11) : (rx01 > rx11 ? rx01 : rx11));
      if (rxMax < 0.0) continue;
      const ry00 = _solveRyGrid[i00], ry10 = _solveRyGrid[i10], ry01 = _solveRyGrid[i01], ry11 = _solveRyGrid[i11];
      const ryMin = ry00 < ry10 ? (ry00 < ry01 ? (ry00 < ry11 ? ry00 : ry11) : (ry01 < ry11 ? ry01 : ry11))
        : (ry10 < ry01 ? (ry10 < ry11 ? ry10 : ry11) : (ry01 < ry11 ? ry01 : ry11));
      if (ryMin > 0.0) continue;
      const ryMax = ry00 > ry10 ? (ry00 > ry01 ? (ry00 > ry11 ? ry00 : ry11) : (ry01 > ry11 ? ry01 : ry11))
        : (ry10 > ry01 ? (ry10 > ry11 ? ry10 : ry11) : (ry01 > ry11 ? ry01 : ry11));
      if (ryMax < 0.0) continue;

      const cx = -extent + (ix + 0.5) * step;
      const cy = -extent + (iy + 0.5) * step;
      const v = Math.min(_solveErr2Grid[i00], _solveErr2Grid[i10], _solveErr2Grid[i01], _solveErr2Grid[i11]);
      seeds.push([cx, cy, v]);
    }
  }

  // Also add local minima and polar ring seeds around the tangential/radial critical curves
  for (let iy = 0; iy < N; iy++) {
    const row = iy * N;
    for (let ix = 0; ix < N; ix++) {
      const v = _solveErr2Grid[row + ix];
      let isLocalMin = true;
      for (let dy = -1; dy <= 1 && isLocalMin; dy++) {
        const ny = iy + dy;
        if (ny < 0 || ny >= N) continue;
        const nRow = ny * N;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = ix + dx;
          if (nx >= 0 && nx < N && _solveErr2Grid[nRow + nx] < v) {
            isLocalMin = false;
            break;
          }
        }
      }
      if (isLocalMin) {
        seeds.push([(-extent + ix * step), (-extent + iy * step), v]);
      }
    }
  }
  const rFracs = [0.45, 0.85, 1.0, 1.18, 1.5];
  const invSpan = (N - 1) / (2.0 * extent);
  const polarErrCut2 = (0.85 * thetaE) * (0.85 * thetaE);
  for (let ri = 0; ri < rFracs.length; ri++) {
    const rSeed = rFracs[ri] * thetaE;
    for (let k = 0; k < 24; k++) {
      const px = sx + rSeed * _polarRingSeedsCos[k];
      const py = sy + rSeed * _polarRingSeedsSin[k];
      const gx = Math.round((px + extent) * invSpan);
      const gy = Math.round((py + extent) * invSpan);
      if (gx >= 0 && gx < N && gy >= 0 && gy < N) {
        const gIdx = gy * N + gx;
        const rxEst = px - _cachedAxGrid[gIdx] - sx;
        const ryEst = py - _cachedAyGrid[gIdx] - sy;
        const estErr2 = rxEst * rxEst + ryEst * ryEst;
        if (estErr2 < polarErrCut2) {
          seeds.push([px, py, 0.5 + estErr2]);
        }
      }
    }
  }
  seeds.sort((a, b) => a[2] - b[2]);

  const found = [];
  const resTol2 = (1e-4 * thetaE) * (1e-4 * thetaE);
  const mergeDist2 = (0.04 * thetaE) * (0.04 * thetaE);
  const nearDupDist2 = (0.06 * thetaE) * (0.06 * thetaE);
  const maxStep = 0.75 * step;
  const maxR2 = (4.5 * thetaE) * (4.5 * thetaE);

  for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
    let tx = seeds[sIdx][0];
    let ty = seeds[sIdx][1];

    // Skip seeds that start right on top of an already-found image
    let startDup = false;
    for (let k = 0; k < found.length; k++) {
      const dx = tx - found[k].x;
      const dy = ty - found[k].y;
      if (dx * dx + dy * dy < mergeDist2) {
        startDup = true;
        break;
      }
    }
    if (startDup) continue;

    let converged = false;
    let prevR2 = Infinity;

    for (let iter = 0; iter < 20; iter++) {
      evalLensFieldCtx(tx, ty, ctx, acc, 1);
      const rx = tx - acc.ax - sx;
      const ry = ty - acc.ay - sy;
      const r2 = rx * rx + ry * ry;
      if (r2 < resTol2) {
        converged = true;
        break;
      }
      if (iter >= 5 && r2 > prevR2 * 2.25) break;
      prevR2 = r2;

      const a11 = 1.0 - acc.psiXX;
      const a22 = 1.0 - acc.psiYY;
      const a12 = -acc.psiXY;
      const det = a11 * a22 - a12 * a12;
      if (Math.abs(det) < 1e-8) break;

      const dtx = (a22 * rx - a12 * ry) / det;
      const dty = (-a12 * rx + a11 * ry) / det;
      const stepLen2 = dtx * dtx + dty * dty;
      const scale = stepLen2 > maxStep * maxStep ? maxStep / Math.sqrt(stepLen2) : 1.0;
      tx -= dtx * scale;
      ty -= dty * scale;

      if (tx * tx + ty * ty > maxR2) break;

      // Early-out if Newton trajectory enters the attraction basin of a known image
      if (iter >= 2 && stepLen2 < nearDupDist2) {
        let hitFound = false;
        for (let k = 0; k < found.length; k++) {
          const dx = tx - found[k].x;
          const dy = ty - found[k].y;
          if (dx * dx + dy * dy < mergeDist2) {
            hitFound = true;
            break;
          }
        }
        if (hitFound) break;
      }
    }

    if (!converged) continue;

    let duplicate = false;
    for (let k = 0; k < found.length; k++) {
      const dx = tx - found[k].x;
      const dy = ty - found[k].y;
      if (dx * dx + dy * dy < mergeDist2) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;

    evalLensFieldCtx(tx, ty, ctx, acc, 2);
    const rx = tx - acc.ax - sx;
    const ry = ty - acc.ay - sy;
    if (rx * rx + ry * ry >= resTol2) continue;

    const a11 = 1.0 - acc.psiXX;
    const a22 = 1.0 - acc.psiYY;
    const a12 = -acc.psiXY;
    const detA = a11 * a22 - a12 * a12;

    // Exclude ultra-demagnified central core image below observational threshold
    const absMu = 1.0 / Math.max(Math.abs(detA), 1e-3);
    if (absMu < 0.04) continue;

    const dxS = tx - sx;
    const dyS = ty - sy;
    const tau = 0.5 * (dxS * dxS + dyS * dyS) - acc.psi;
    found.push({
      x: tx,
      y: ty,
      mu: Math.min(absMu, 85.0),
      parity: detA >= 0 ? 1 : -1,
      tau,
    });
  }

  let totalMag = 0.0;
  let tauMin = Infinity;
  let tauMax = -Infinity;
  for (let i = 0; i < found.length; i++) {
    totalMag += found[i].mu;
    if (found[i].tau < tauMin) tauMin = found[i].tau;
    if (found[i].tau > tauMax) tauMax = found[i].tau;
  }
  totalMag = clamp(totalMag, 1.0, 250.0);
  const deltaTau = found.length >= 2 ? Math.max(0.0, tauMax - tauMin) : 0.0;

  const result = {
    isEinsteinRing: false,
    images: found,
    totalMag,
    timeDelayDays: LENS_CONSTANTS.TIME_DELAY_DAYS_PER_ARCSEC2 * deltaTau,
  };
  _lastSolveFullKey = fullKey;
  _lastSolveResult = result;
  _lastSolveLensKey = lensKey;
  _lastSolveImages = found;
  return result;
}

/**
 * Computes full physical telemetry for the HUD & unit tests.
 */
export function computeLensTelemetry(state = {}) {
  const lensModel = (state.lensModel | 0);
  const lensModelLabel = LENS_MODEL_LABELS[lensModel] || 'NFW Cluster';
  const thetaE = Math.max(0.25, Number(state.einsteinRadius) || 2.85);
  const sx = Number(state.sourceX) || 0.0;
  const sy = Number(state.sourceY) || 0.0;
  const sourceOffsetArcsec = Math.hypot(sx, sy);

  const solved = solveLensedImages(state);
  const totalMagnification = solved.totalMag;
  const imageCount = solved.isEinsteinRing ? 1 : solved.images.length;

  let multiplicityLabel;
  if (solved.isEinsteinRing) {
    multiplicityLabel = 'Ring';
  } else if (imageCount === 2) {
    multiplicityLabel = '2 (Double)';
  } else if (imageCount === 3) {
    multiplicityLabel = '3 (Cusp)';
  } else if (imageCount === 4) {
    multiplicityLabel = '4 (Quad)';
  } else if (imageCount >= 5) {
    multiplicityLabel = `${imageCount} (Cluster)`;
  } else {
    multiplicityLabel = `${Math.max(1, imageCount)} (Single)`;
  }

  // Enclosed lens mass M(< theta_E) inside Einstein radius (scaled for NFW/SIE halo richness)
  const subhaloCount = state.subhaloCount !== undefined
    ? Math.max(0, Math.min(LENS_CONSTANTS.MAX_SUBHALOS, Math.round(Number(state.subhaloCount) || 0)))
    : LENS_CONSTANTS.SUBHALOS.length;
  const customClumps = Array.isArray(state.customClumps) ? state.customClumps : [];
  const subhaloBoost = lensModel === 2 ? 1.0 + 0.08 * (Number(state.subhaloStrength) || 0.0) : 1.0;
  let clumpMassFrac = 0.0;
  for (let i = 0; i < customClumps.length; i++) {
    const bFrac = Number(customClumps[i]?.bFrac) || 0.28;
    clumpMassFrac += bFrac * bFrac * 0.65;
  }
  const enclosedMass1e12Msun =
    LENS_CONSTANTS.MASS_PER_ARCSEC2_1E12_MSUN * thetaE * thetaE * (subhaloBoost + clumpMassFrac);

  const isNearCaustic = solved.images.some((im) => im.mu >= 18.0) || solved.isEinsteinRing;

  return {
    lensModel,
    lensModelLabel,
    einsteinRadiusArcsec: thetaE,
    enclosedMass1e12Msun,
    totalMagnification,
    imageCount,
    multiplicityLabel,
    timeDelayDays: solved.timeDelayDays,
    sourceOffsetArcsec,
    isEinsteinRing: solved.isEinsteinRing,
    isNearCaustic,
    subhaloCount,
    customClumpCount: customClumps.length,
    images: solved.images,
  };
}
