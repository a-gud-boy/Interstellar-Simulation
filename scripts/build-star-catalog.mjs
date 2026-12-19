#!/usr/bin/env node
/**
 * Builds the compact binary 3D astronomical star catalog (`sims/starflight/assets/star_catalog.bin`)
 * containing 65,536 real stars from the ESA Hipparcos Main Catalog (NASA HEASARC public dump,
 * 118,218 stars) plus 13 real faint nearby white/brown dwarfs below Hipparcos magnitude limits,
 * stored in 3D sky-frame Cartesian parsecs (pre-baked J2000 ICRS -> Galactic sky frame)
 * with quantized T_eff and M_V.
 *
 * Usage:
 *   node scripts/build-star-catalog.mjs --hipparcos /path/to/heasarc_hipparcos.tdat.gz
 *   node scripts/build-star-catalog.mjs --fetch
 *
 * Binary layout (little-endian, 1,048,592 bytes total):
 *   Header (16 bytes): [magic="STAR" (0x52415453), version=1u, count=65536u, flags=1u]
 *     where flags bit 0 = 1 indicates positions are pre-baked in starflight sky frame.
 *   Records (65536 * 16 bytes): [f32 x_sky_pc, f32 y_sky_pc, f32 z_sky_pc, u32 meta]
 *     where meta = (clamp(round(T_eff), 600, 65000) & 0xFFFF)
 *                | ((clamp(round((M_V + 12.0) * 1000.0), 0, 65535) & 0xFFFF) << 16)
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const OUT_PATH = path.join(REPO_ROOT, 'sims/starflight/assets/star_catalog.bin');
const HEASARC_HIPPARCOS_URL =
  'https://heasarc.gsfc.nasa.gov/FTP/heasarc/dbase/dump/heasarc_hipparcos.tdat.gz';

const STAR_COUNT = 65536;
const HEADER_BYTES = 16;
const RECORD_BYTES = 16;
const DEG2RAD = Math.PI / 180.0;

function raDecDistToIcrs(raDeg, decDeg, distPc) {
  const ra = raDeg * DEG2RAD;
  const dec = decDeg * DEG2RAD;
  const cDec = Math.cos(dec);
  return [
    distPc * cDec * Math.cos(ra),
    distPc * cDec * Math.sin(ra),
    distPc * Math.sin(dec),
  ];
}

// Pre-bake J2000 ICRS -> starflight sky equirectangular frame:
//   gx = cos(b) cos(l), gy = cos(b) sin(l), gz = sin(b)
//   starflight sky frame has +X at (l=0,b=0), +Y at North Galactic Pole (b=+90), +Z at l=-90.
function icrsToSkyFrame(x, y, z) {
  const gx = -0.0548755604 * x - 0.8734370902 * y - 0.4838350155 * z;
  const gy =  0.4941094279 * x - 0.4448296300 * y + 0.7469822445 * z;
  const gz = -0.8676661490 * x - 0.1980763734 * y + 0.4559837762 * z;
  return [gx, gz, -gy];
}

// Canonical Sirius A (HIP 32349) placed at index 0 + real faint nearby white/brown dwarfs
// absent from Hipparcos (V > ~11.5) that drive SR forward-IR & aft-UV spectral bandpass effects.
// [name, raDeg, decDeg, distPc, absMag_V, T_eff_K]
const SUPPLEMENTAL_REAL_STARS = [
  ['Sirius A',         101.2872, -16.7161,   2.637,  1.42,  9940],
  ['Sirius B',         101.2885, -16.7172,   2.637, 11.18, 25200],
  ['Procyon B',        114.8261,   5.2242,   3.514, 13.00,  7740],
  ['Wolf 359',         164.1203,   7.0147,   2.408, 16.64,  2800],
  ['Luyten 726-8',      24.7564, -17.9505,   2.677, 15.46,  2670],
  ['Ross 248',         355.4791,  44.1779,   3.155, 14.79,  2799],
  ['Ross 128',         176.9350,   0.8046,   3.374, 13.51,  3192],
  ['40 Eridani B',      63.8162,  -7.6562,   5.010, 11.01, 16500],
  ['WISE 0855-0714',   133.7945,  -7.2450,   2.280, 26.00,   600],
  ['WISE 1049-5319A',  162.3289, -53.3195,   2.000, 16.50,  1350],
  ['WISE 1049-5319B',  162.3292, -53.3198,   2.000, 17.00,  1210],
  ['2MASS J0559-1404',  89.7990, -14.0790,  10.500, 13.80,  1600],
  ['WD 1145+017',      177.1400,   1.4831, 145.000, 11.50, 15900],
  ['G191-B2B',          76.3775,  52.8311,  52.500,  8.18, 52500],
];

// Exclude Sirius A (HIP 32349) from the Hipparcos loop since it is emitted at index 0.
const EXCLUDED_HIP_IDS = new Set([32349]);

function spectralTypeToTeff(specRaw) {
  const s = (specRaw || '').trim().toUpperCase();
  if (!s) return 5800;
  const letter = s[0];
  const digitMatch = s.slice(1).match(/^(\d)/);
  const sub = digitMatch ? parseInt(digitMatch[1], 10) : 5;
  const t = sub / 10.0;
  switch (letter) {
    case 'O': return 42000 - t * 12000;
    case 'B': return 29000 - t * 19000;
    case 'A': return 9900 - t * 2500;
    case 'F': return 7300 - t * 1300;
    case 'G': return 5950 - t * 700;
    case 'K': return 5200 - t * 1400;
    case 'M': return 3800 - t * 1200;
    case 'C':
    case 'R':
    case 'N':
    case 'S': return 3100;
    case 'W': return 45000;
    case 'D': return 18000;
    default:  return 5800;
  }
}

/**
 * Ballesteros (2012) B-V -> T_eff relation (Europhys. Lett. 97, 34008),
 * with spectral-type override for hot O/early-B stars where B-V saturates.
 */
function bvAndSpecToTeff(bv, specRaw) {
  const s = (specRaw || '').trim().toUpperCase();
  if (s.startsWith('O') || s.startsWith('W')) {
    return spectralTypeToTeff(s);
  }
  if (!Number.isFinite(bv)) {
    return spectralTypeToTeff(s);
  }
  const bvClamped = Math.max(-0.35, Math.min(2.2, bv));
  const tBall =
    4600.0 *
    (1.0 / (0.92 * bvClamped + 1.7) + 1.0 / (0.92 * bvClamped + 0.62));
  if (s.startsWith('B') && bvClamped < -0.15) {
    return Math.max(tBall, spectralTypeToTeff(s));
  }
  return Math.max(2400.0, Math.min(45000.0, tBall));
}

function parseHipparcosTdat(rawText) {
  const lines = rawText.split(/\r?\n/);
  let inData = false;
  const stars = [];

  for (const line of lines) {
    if (line === '<DATA>') {
      inData = true;
      continue;
    }
    if (!inData || !line || line === '<END>') continue;

    const cols = line.split('|');
    if (cols.length < 78) continue;

    const hip = parseInt(cols[5], 10);
    if (!Number.isFinite(hip) || EXCLUDED_HIP_IDS.has(hip)) continue;

    const ra = parseFloat(cols[1]);
    const dec = parseFloat(cols[2]);
    const vmag = parseFloat(cols[7]);
    const plx = parseFloat(cols[13]);
    const plxErr = parseFloat(cols[18]);
    const bv = parseFloat(cols[38]);
    const spec = cols[77] || '';

    if (!Number.isFinite(ra) || !Number.isFinite(dec) || !Number.isFinite(vmag)) {
      continue;
    }

    // Distance in parsecs from Hipparcos trigonometric parallax (mas).
    // Require positive parallax > 0.20 mas (<= 5 kpc); for low-SNR distant supergiants
    // (plx < plxErr), stabilize parallax with a conservative floor so M_V stays physical.
    if (!Number.isFinite(plx) || plx <= 0.20) continue;
    const effPlx =
      Number.isFinite(plxErr) && plxErr > 0 && plx < plxErr
        ? Math.max(plx, 0.5 * plxErr, 0.35)
        : plx;
    const distPc = Math.max(1.25, Math.min(3500.0, 1000.0 / effPlx));
    const absMagV = Math.max(-9.5, Math.min(18.0, vmag - 5.0 * Math.log10(distPc / 10.0)));
    const teff = bvAndSpecToTeff(bv, spec);

    stars.push({ hip, ra, dec, distPc, vmag, absMagV, teff });
  }

  // Sort brightest apparent V magnitude first so 100% of naked-eye, constellation,
  // cluster (Pleiades, Hyades, Orion, Sco-Cen), and binocular stars are included.
  stars.sort((a, b) => a.vmag - b.vmag || a.hip - b.hip);
  return stars;
}

async function loadHipparcosSource(args) {
  const pathIdx = args.indexOf('--hipparcos');
  if (pathIdx !== -1 && args[pathIdx + 1]) {
    const srcPath = path.resolve(args[pathIdx + 1]);
    const rawBuf = fs.readFileSync(srcPath);
    return srcPath.endsWith('.gz') ? zlib.gunzipSync(rawBuf).toString('utf8') : rawBuf.toString('utf8');
  }
  if (args.includes('--fetch')) {
    console.log(`Downloading ESA Hipparcos Main Catalog from ${HEASARC_HIPPARCOS_URL}...`);
    const res = await fetch(HEASARC_HIPPARCOS_URL);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${HEASARC_HIPPARCOS_URL}`);
    }
    const gzBuf = Buffer.from(await res.arrayBuffer());
    return zlib.gunzipSync(gzBuf).toString('utf8');
  }
  throw new Error(
    'Specify --hipparcos <path/to/heasarc_hipparcos.tdat.gz> or --fetch to download from NASA HEASARC.'
  );
}

async function writeCatalog() {
  const rawText = await loadHipparcosSource(process.argv.slice(2));
  const hipStars = parseHipparcosTdat(rawText);

  const neededHip = STAR_COUNT - SUPPLEMENTAL_REAL_STARS.length;
  if (hipStars.length < neededHip) {
    throw new Error(`Expected >= ${neededHip} valid Hipparcos stars, found ${hipStars.length}`);
  }

  const buf = new ArrayBuffer(HEADER_BYTES + STAR_COUNT * RECORD_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);

  // Header
  u32[0] = 0x52415453; // "STAR"
  u32[1] = 1;          // version
  u32[2] = STAR_COUNT;
  u32[3] = 1;          // flags: bit 0 = pre-baked sky-frame coordinates

  let idx = 0;
  const pushStar = (x, y, z, teffK, absMagV) => {
    if (idx >= STAR_COUNT) return;
    const tClamped = Math.max(600, Math.min(65000, Math.round(teffK))) & 0xffff;
    const mvQuant = Math.max(0, Math.min(65535, Math.round((absMagV + 12.0) * 1000.0))) & 0xffff;
    const base = (HEADER_BYTES >> 2) + idx * 4;
    f32[base + 0] = x;
    f32[base + 1] = y;
    f32[base + 2] = z;
    u32[base + 3] = (tClamped | (mvQuant << 16)) >>> 0;
    idx++;
  };

  for (const [, raDeg, decDeg, distPc, absMag, teff] of SUPPLEMENTAL_REAL_STARS) {
    const [ix, iy, iz] = raDecDistToIcrs(raDeg, decDeg, distPc);
    const [x, y, z] = icrsToSkyFrame(ix, iy, iz);
    pushStar(x, y, z, teff, absMag);
  }

  let maxVmagIncluded = -Infinity;
  for (let i = 0; i < neededHip; i++) {
    const s = hipStars[i];
    const [ix, iy, iz] = raDecDistToIcrs(s.ra, s.dec, s.distPc);
    const [x, y, z] = icrsToSkyFrame(ix, iy, iz);
    pushStar(x, y, z, s.teff, s.absMagV);
    if (s.vmag > maxVmagIncluded) maxVmagIncluded = s.vmag;
  }

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, Buffer.from(buf));
  console.log(
    `Generated ${OUT_PATH}: ${idx} real astronomical stars (${SUPPLEMENTAL_REAL_STARS.length} anchors + ${neededHip} ESA Hipparcos stars down to V=${maxVmagIncluded.toFixed(2)}), ${buf.byteLength} bytes.`
  );
}

writeCatalog().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
