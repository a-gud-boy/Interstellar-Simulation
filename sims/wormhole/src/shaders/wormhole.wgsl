struct WormholeUniforms {
  resolution_time_frame  : vec4f, // x=width, y=height, z=time, w=f32(frame)
  jitter_fov_camL        : vec4f, // x=jitterX, y=jitterY, z=fovY, w=camL
  camN0_tanHalfFov       : vec4f, // xyz=camN0, w=tanHalfFov
  camRight_rho           : vec4f, // xyz=basisCol0, w=throatRadius
  camUp_throatLen        : vec4f, // xyz=basisCol1, w=throatLength
  camForward_lensingW    : vec4f, // xyz=basisCol2, w=lensingWidth
  matter_skyParams       : vec4f, // x=throatGlow, y=dustDensity, z=swirlSpeed, w=skyIntensityA
  skyB_rotA_rotBx        : vec4f, // x=skyIntensityB, y=skyRotA.x, z=skyRotA.y, w=skyRotB.x
  rotBy_camR_escapeL_pad : vec4f, // x=skyRotB.y, y=camR, z=escapeL, w=0.0
  modes                  : vec4i, // x=frameIndex, y=metricType, z=quality, w=planetVisible
  skyTrigA               : vec4f, // x=cos(rotA.x), y=sin(rotA.x), z=cos(rotA.y), w=sin(rotA.y)
  skyTrigB               : vec4f, // x=cos(rotB.x), y=sin(rotB.x), z=cos(rotB.y), w=sin(rotB.y)
};

@group(0) @binding(0) var<uniform> u: WormholeUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var uSkyMapA: texture_2d<f32>;
@group(0) @binding(4) var uProcSkyMapA: texture_2d<f32>;
@group(0) @binding(5) var uSkyMapB: texture_2d<f32>;
@group(0) @binding(6) var sSky: sampler;
@group(0) @binding(7) var uBlueNoise: texture_2d<f32>;

@group(1) @binding(0) var uSceneOut: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var<storage, read> uTileWorklist: array<u32>;

struct CursorProbeData {
  metrics0   : vec4f, // (minAbsL, impactB, winding, onSideA)
  metrics1   : vec4f, // (curvHint, windingDeg, camL, rho)
  world_hit  : vec4f, // (skyDir.xyz, hitCode: 1=Univ A, 2=Univ B, 3=Throat Ring)
  probe_meta : vec4f, // (px, py, valid, frameIdx)
};

@group(2) @binding(0) var<uniform> uProbeReq             : vec4f;
@group(2) @binding(1) var<storage, read_write> uProbeOut : CursorProbeData;

var<workgroup> sQuadDir : array<vec4f, 64>; // xyz = active skyDir, w = sideFlag
var<workgroup> sQuadUv  : array<vec2f, 64>; // xy = equirectUv(active skyDir)

const PI      : f32 = 3.14159265359;
const TAU     : f32 = 6.28318530718;
const INV_PI  : f32 = 0.31830988618;
const INV_TAU : f32 = 0.15915494309;

// Pre-normalized landmark & throat-swirl direction constants
const SWIRL_AXIS      : vec3f = vec3f(0.18017124, 0.96091330, 0.21019978);
const SATURN_DIR      : vec3f = vec3f(-0.18012938, 0.22015813, -0.95868859);
const SUN_DIR         : vec3f = vec3f(-0.61999225, 0.29999625, -0.72499094);
const RING_NORMAL     : vec3f = vec3f(0.28037877, 0.90121747, 0.33044640);
const BEACON_DIR      : vec3f = vec3f(-0.72017250, 0.08001917, -0.68916507);
const BEACON_RIGHT    : vec3f = vec3f(-0.61322224, 0.39120252, 0.68623543);
const BEACON_ORTHO_UP : vec3f = vec3f(0.32451510, 0.91681924, -0.23266377);

// 8-point Gauss-Legendre nodes/weights on [0, 1] + pre-mapped tan^2(phi) tail constants
const GL8_T = array<f32, 8>(
  0.0198550717, 0.1016667613, 0.2372337950, 0.4082826788,
  0.5917173212, 0.7627662050, 0.8983332387, 0.9801449282
);
const GL8_W = array<f32, 8>(
  0.0506142681, 0.1111905172, 0.1568533229, 0.1813418917,
  0.1813418917, 0.1568533229, 0.1111905172, 0.0506142681
);
const GL8_TAN2 = array<f32, 8>(
  0.000973339543, 0.0259433452, 0.152810882, 0.557428715,
  1.79395136, 6.54403658, 38.5455303, 1027.39071
);
const GL8_TAIL_W = array<f32, 8>(
  0.00496566627, 0.0577236772, 0.222064330, 0.662446578,
  2.13192630, 9.50977499, 85.7634099, 5241.41797
);

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn sanitizeVec3Zero(v: vec3f) -> vec3f {
  return vec3f(
    select(v.x, 0.0, isBadFloat(v.x)),
    select(v.y, 0.0, isBadFloat(v.y)),
    select(v.z, 0.0, isBadFloat(v.z))
  );
}

// ============================================================================
// 1. EXACT MORRIS-THORNE (JAMES-THORNE DNEG & ELLIS) METRIC & GEODESIC ODE
// ============================================================================

struct MetricVal {
  r    : f32,
  drdl : f32,
};

fn evalMetric(l: f32, metricType: i32, rho: f32, a: f32, M: f32) -> MetricVal {
  var outM: MetricVal;
  if (metricType == 1) {
    let r = sqrt(rho * rho + l * l);
    outM.r = r;
    outM.drdl = l / max(r, 1e-6);
    return outM;
  }

  let absL = abs(l);
  if (absL <= a) {
    outM.r = rho;
    outM.drdl = 0.0;
    return outM;
  }

  let safeM = max(M, 1e-4);
  let x = (2.0 * (absL - a)) / (PI * safeM);
  let atanX = atan(x);
  outM.r = rho + safeM * (x * atanX - 0.5 * log(1.0 + x * x));
  outM.drdl = select(-1.0, 1.0, l >= 0.0) * (2.0 * INV_PI) * atanX;
  return outM;
}

fn evalMetricR(l: f32, metricType: i32, rho: f32, a: f32, M: f32) -> f32 {
  if (metricType == 1) {
    return sqrt(rho * rho + l * l);
  }
  let absL = abs(l);
  if (absL <= a) {
    return rho;
  }
  let safeM = max(M, 1e-4);
  let x = (2.0 * (absL - a)) / (PI * safeM);
  return rho + safeM * (x * atan(x) - 0.5 * log(1.0 + x * x));
}

struct GeodesicDeriv {
  dl   : f32,
  dpl  : f32,
  dpsi : f32,
  r    : f32,
};

fn evalGeodesicRHS(l: f32, pl: f32, b: f32, b2: f32, metricType: i32, rho: f32, a: f32, M: f32) -> GeodesicDeriv {
  let mv = evalMetric(l, metricType, rho, a, M);
  let invR = 1.0 / max(mv.r, 1e-5);
  let invR2 = invR * invR;
  var d: GeodesicDeriv;
  d.dl = pl;
  d.dpl = (b2 * invR2 * invR) * mv.drdl;
  d.dpsi = b * invR2;
  d.r = mv.r;
  return d;
}

// Exact Carlson symmetric elliptic integral R_F(x, y, z) for pure Ellis wormhole geodesics
fn carlsonRF(xIn: f32, yIn: f32, zIn: f32) -> f32 {
  var x = max(xIn, 0.0);
  var y = max(yIn, 0.0);
  var z = max(zIn, 0.0);
  var mu = max((x + y + z) * (1.0 / 3.0), 1e-12);
  for (var iter: i32 = 0; iter < 10; iter++) {
    let sx = sqrt(x);
    let sy = sqrt(y);
    let sz = sqrt(z);
    let lam = sx * (sy + sz) + sy * sz;
    x = 0.25 * (x + lam);
    y = 0.25 * (y + lam);
    z = 0.25 * (z + lam);
    mu = max((x + y + z) * (1.0 / 3.0), 1e-12);
    let invMu = 1.0 / mu;
    let dx = abs(1.0 - x * invMu);
    let dy = abs(1.0 - y * invMu);
    let dz = abs(1.0 - z * invMu);
    if (max(dx, max(dy, dz)) < 0.04) {
      break;
    }
  }
  let invMu = 1.0 / mu;
  let X = 1.0 - x * invMu;
  let Y = 1.0 - y * invMu;
  let Z = -X - Y;
  let E2 = X * Y - Z * Z;
  let E3 = X * Y * Z;
  return (1.0 - E2 * 0.1 + E3 * (1.0 / 14.0) + E2 * E2 * (1.0 / 24.0) - E2 * E3 * (3.0 / 44.0)) * inverseSqrt(mu);
}

// Exact 8-pt Gauss-Legendre integral of b / (r * sqrt(r^2 - b^2)) dl on [L1, +inf) for James-Thorne Dneg
fn integrateDnegTail(L1: f32, r1: f32, b: f32, b2: f32, rho: f32, a: f32, M: f32) -> f32 {
  if (b <= 1e-7) {
    return 0.0;
  }
  let sigma = max(r1, rho);
  var sum : f32 = 0.0;
  for (var i: i32 = 0; i < 8; i++) {
    let l = L1 + sigma * GL8_TAN2[i];
    let r = evalMetricR(l, 0, rho, a, M);
    let denom = r * sqrt(max(r * r - b2, 1e-12));
    sum += GL8_TAIL_W[i] / denom;
  }
  return sum * (b * sigma);
}

// Exact 8-pt Gauss-Legendre integral of b / (r * sqrt(r^2 - b^2)) dl on finite [La, Lb] for Dneg inbound jump
fn integrateDnegSegment(La: f32, Lb: f32, rLa: f32, b: f32, b2: f32, rho: f32, a: f32, M: f32) -> f32 {
  if (b <= 1e-7 || Lb <= La + 1e-6) {
    return 0.0;
  }
  let sigma = max(rLa, rho);
  let phiMax = atan(sqrt(max(Lb - La, 0.0) / sigma));
  var sum : f32 = 0.0;
  for (var i: i32 = 0; i < 8; i++) {
    let phi = GL8_T[i] * phiMax;
    let s = sin(phi);
    let c = cos(phi);
    let t = s / c;
    let l = La + sigma * t * t;
    let r = evalMetricR(l, 0, rho, a, M);
    let denom = r * sqrt(max(r * r - b2, 1e-12));
    let jac = s / (c * c * c);
    sum += GL8_W[i] * (jac / denom);
  }
  return sum * (2.0 * phiMax * sigma * b);
}

fn findDnegTurningL(b: f32, rho: f32, a: f32, M: f32) -> f32 {
  let safeM = max(M, 1e-4);
  let dr = max(b - rho, 1e-5);
  var L = a + select(dr + safeM * log(1.0 + dr / safeM), sqrt(dr * PI * safeM), dr < safeM * 0.5);
  for (var iter: i32 = 0; iter < 6; iter++) {
    let mv = evalMetric(L, 0, rho, a, safeM);
    let err = mv.r - b;
    if (abs(err) < 1e-5) {
      break;
    }
    L = max(a + 1e-5, L - err / max(mv.drdl, 1e-4));
  }
  return L;
}

// ============================================================================
// 2. VOLUMETRIC THROAT CAUSTIC HALO & SWIRLING DUST FILAMENTS
// ============================================================================

fn rotateAroundAxis(v: vec3f, axis: vec3f, angle: f32) -> vec3f {
  let c = cos(angle);
  let s = sin(angle);
  return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

struct MatterSample {
  emission   : vec3f,
  extinction : f32,
};

fn evalThroatMatter(
  l: f32,
  pl: f32,
  nVec: vec3f,
  a: f32,
  M: f32,
  matterBound: f32
) -> MatterSample {
  var outM: MatterSample;
  outM.emission = vec3f(0.0);
  outM.extinction = 0.0;

  let absL = abs(l);
  if (absL >= matterBound) {
    return outM;
  }

  let lipWidth = max(M, 0.35);
  let lipDist = max(absL - a, 0.0);

  let outerEnv = 1.0 - smoothstep(a + lipWidth * 0.4, matterBound, absL);
  let lipCenterDist = (absL - (a + 0.35 * lipWidth)) / max(lipWidth * 0.72, 0.32);
  let lipPeak = exp(-(lipCenterDist * lipCenterDist));
  let interiorEnv = smoothstep(a + 0.65 * lipWidth, max(a - 0.2, 0.0), absL);
  let env = max(outerEnv * 0.45, max(lipPeak * 0.92, interiorEnv * 0.68));
  if (env < 1e-4) {
    return outM;
  }

  let simTime = u.resolution_time_frame.z;
  let swirlSpeed = u.matter_skyParams.z;
  let throatGlow = u.matter_skyParams.x;
  let dustDensity = u.matter_skyParams.y;

  let swirlAngle = simTime * swirlSpeed * 0.36 + l * 0.24;
  let rotN = rotateAroundAxis(nVec, SWIRL_AXIS, swirlAngle);

  let flowT = simTime * swirlSpeed * 0.028;
  let uvw1 = rotN * 0.78 + vec3f(l * 0.11 - flowT * 0.45, flowT, -l * 0.08);
  let n1 = textureSampleLevel(uVolumeNoise, sVolume, uvw1, 0.0);

  let uvw2 = rotN * 1.85 + vec3f(n1.r * 0.18, l * 0.22 + flowT * 1.4, n1.g * 0.18);
  let n2 = textureSampleLevel(uVolumeNoise, sVolume, uvw2, 0.0);

  let rfRaw = clamp(n1.g * 0.58 + n2.a * 0.52, 0.0, 1.0);
  let ridgedFil = rfRaw * sqrt(rfRaw);
  let billow = smoothstep(0.20, 0.85, n1.r * 0.65 + n1.b * 0.35);
  let grRaw = clamp(1.0 - abs(pl), 0.0, 1.0);
  let grazing = grRaw * sqrt(grRaw);

  let sideBlend = smoothstep(-0.8, 0.8, l);
  let tintA = vec3f(0.42, 0.76, 1.00);
  let tintB = vec3f(1.00, 0.68, 0.26);
  let throatTint = mix(tintB, tintA, sideBlend);

  if (throatGlow > 0.001) {
    let caustic = (0.28 + 0.72 * ridgedFil) * (0.25 + 0.85 * grazing);
    outM.emission += throatTint * (throatGlow * env * caustic * 0.175);
  }

  if (dustDensity > 0.001) {
    let dmRaw = clamp(billow * 0.55 + ridgedFil * 0.55, 0.0, 1.0);
    let dustMask = dmRaw * sqrt(dmRaw);
    let dustCol = mix(vec3f(0.88, 0.52, 0.22), vec3f(0.45, 0.62, 0.86), sideBlend);
    outM.emission += dustCol * (dustDensity * env * dustMask * (0.045 + 0.055 * grazing));
    outM.extinction = dustDensity * env * (0.045 + 0.24 * dustMask) * (1.0 - 0.35 * exp(-lipDist));
  }

  return outM;
}

// ============================================================================
// 3. DUAL-UNIVERSE SKY BACKGROUND, MICRO-STARS & ICONIC LANDMARKS
// ============================================================================

fn rotateSkyDirTrig(d: vec3f, trig: vec4f) -> vec3f {
  let cy = trig.x;
  let sy = trig.y;
  let r1 = vec3f(cy * d.x + sy * d.z, d.y, -sy * d.x + cy * d.z);
  let cp = trig.z;
  let sp = trig.w;
  return vec3f(r1.x, cp * r1.y - sp * r1.z, sp * r1.y + cp * r1.z);
}

fn hash33f(pIn: vec3f) -> vec3f {
  var p = fract(pIn * vec3f(0.1031, 0.1030, 0.0973));
  p += vec3f(dot(p, p.yxz + vec3f(33.33)));
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn stellarTint(tNorm: f32, alienPalette: bool) -> vec3f {
  if (alienPalette) {
    let gold  = vec3f(1.00, 0.68, 0.28);
    let ivory = vec3f(1.00, 0.94, 0.82);
    let teal  = vec3f(0.42, 0.92, 1.00);
    if (tNorm < 0.55) {
      return mix(gold, ivory, tNorm / 0.55);
    }
    return mix(ivory, teal, (tNorm - 0.55) / 0.45);
  }
  let redK  = vec3f(1.00, 0.56, 0.26);
  let solG  = vec3f(1.00, 0.95, 0.88);
  let blueO = vec3f(0.64, 0.82, 1.00);
  if (tNorm < 0.5) {
    return mix(redK, solG, tNorm * 2.0);
  }
  return mix(solG, blueO, (tNorm - 0.5) * 2.0);
}

fn evalMicroStarLayer(dir: vec3f, scale: f32, densityThresh: f32, boost: f32, pixelFw: f32, alienPalette: bool) -> vec3f {
  let p = dir * scale;
  let cell = floor(p);
  let rnd = hash33f(cell);

  if (rnd.x < densityThresh) {
    return vec3f(0.0);
  }

  let starPos = cell + vec3f(0.22) + 0.56 * hash33f(cell + vec3f(19.17, 73.41, 41.83));
  let dist = length(p - starPos);

  let magU = clamp((rnd.x - densityThresh) / max(1.0 - densityThresh, 1e-4), 0.0, 1.0);
  let mag2 = magU * magU;
  let mag = mag2 * mag2 * sqrt(magU);

  let fw = clamp(pixelFw * scale, 0.018, 0.14);
  let starRad = mix(0.032, 0.095, mag) + fw * 0.42;
  let core = exp(-(dist * dist) / max(starRad * starRad * 0.34, 1e-5));
  if (core < 0.004) {
    return vec3f(0.0);
  }

  let energyComp = 1.0 / (1.0 + fw * 6.0);
  let ry = max(rnd.y, 0.0);
  let col = stellarTint(ry * sqrt(ry), alienPalette);
  let lum = (0.09 + 3.4 * mag) * boost * energyComp;
  return col * (core * lum);
}

struct LandmarkResult {
  color : vec3f,
  occ   : f32,
};

fn evalUniverseALandmarks(dir: vec3f, dirFw: f32) -> LandmarkResult {
  let saturnDir  = SATURN_DIR;
  let sunDir     = SUN_DIR;
  let ringNormal = RING_NORMAL;

  let saturnCos = dot(dir, saturnDir);
  var saturnTotal = vec3f(0.0);
  var saturnOcc : f32 = 0.0;

  if (saturnCos > 0.985) {
    let distUnits : f32 = 31.0;
    let C = saturnDir * distUnits;
    let aaUnit = clamp(min(dirFw, 0.012) * distUnits, 0.014, 0.25);

    let tCa = saturnCos * distUnits;
    var tGlobe : f32 = 1e6;
    var globeAlpha : f32 = 0.0;
    var globeCol = vec3f(0.0);

    let perp = dir * tCa - C;
    let d2 = dot(perp, perp);
    let d = sqrt(d2);
    globeAlpha = 1.0 - smoothstep(1.0 - aaUnit, 1.0 + aaUnit, d);
    if (globeAlpha > 0.001) {
      let zHit = sqrt(max(1.0 - min(d2, 0.9999), 0.0));
      tGlobe = tCa - zHit;
      let hitP = dir * tGlobe - C;
      let N = normalize(hitP);

      let lat = dot(N, ringNormal);
      let band = 0.5 + 0.5 * sin(lat * 26.0 + 0.6 * sin(lat * 9.0));
      let fineBand = 0.5 + 0.5 * cos(lat * 64.0);
      var baseAlbedo = mix(vec3f(0.76, 0.66, 0.49), vec3f(0.92, 0.85, 0.68), band * 0.72 + fineBand * 0.28);
      baseAlbedo = mix(baseAlbedo, vec3f(0.55, 0.60, 0.68), smoothstep(0.76, 0.98, abs(lat)) * 0.55);

      let denomShad = dot(sunDir, ringNormal);
      var ringShadow : f32 = 1.0;
      if (abs(denomShad) > 1e-4) {
        let tS = -dot(hitP, ringNormal) / denomShad;
        if (tS > 0.0) {
          let rShad = length(hitP + sunDir * tS);
          let inRingShad = smoothstep(1.30, 1.38, rShad) * (1.0 - smoothstep(2.34, 2.40, rShad));
          let cassiniDist = (rShad - 1.97) / 0.045;
          let cassiniGap = exp(-(cassiniDist * cassiniDist));
          ringShadow = 1.0 - inRingShad * (1.0 - cassiniGap * 0.85) * 0.78;
        }
      }

      let ndotl = max(dot(N, sunDir), 0.0);
      let lit = pow(ndotl, 0.86) * ringShadow;
      let fresnel = pow(clamp(1.0 - max(dot(N, -dir), 0.0), 0.0, 1.0), 3.0);
      let limbGlow = vec3f(0.72, 0.78, 0.88) * (fresnel * ndotl * 0.25);
      globeCol = baseAlbedo * (0.025 + 1.55 * lit) + limbGlow;
    }

    let denom = dot(dir, ringNormal);
    var tRing : f32 = 1e6;
    var ringAlpha : f32 = 0.0;
    var ringCol = vec3f(0.0);
    if (abs(denom) > 1e-4) {
      let tr = dot(C, ringNormal) / denom;
      if (tr > 0.0) {
        let rPos = dir * tr - C;
        let rDist = length(rPos);
        let innerFade = smoothstep(1.30 - aaUnit, 1.34 + aaUnit, rDist);
        let outerFade = 1.0 - smoothstep(2.36 - aaUnit, 2.40 + aaUnit, rDist);
        let ringMask = innerFade * outerFade;
        if (ringMask > 0.001) {
          tRing = tr;
          let casW = (rDist - 1.97) / max(0.042, aaUnit * 0.5);
          let encW = (rDist - 2.27) / max(0.018, aaUnit * 0.4);
          let cassini = 1.0 - 0.94 * exp(-(casW * casW));
          let encke   = 1.0 - 0.65 * exp(-(encW * encW));
          let cRing   = mix(0.28, 1.0, smoothstep(1.32, 1.54, rDist));
          let ringlets = 0.82 + 0.18 * sin(rDist * 48.0) * cos(rDist * 19.0);
          let density = ringMask * cassini * encke * cRing * ringlets;

          let sunProj = dot(rPos, sunDir);
          var planetShadow : f32 = 1.0;
          if (sunProj < 0.0) {
            let perpSun = length(rPos - sunDir * sunProj);
            planetShadow = smoothstep(0.96, 1.05, perpSun);
          }

          let rAlbedo = mix(vec3f(0.74, 0.66, 0.56), vec3f(0.95, 0.89, 0.77), smoothstep(1.52, 1.88, rDist));
          let sunLit = 0.03 + 1.45 * planetShadow * (0.55 + 0.45 * abs(dot(ringNormal, sunDir)));
          ringCol = rAlbedo * sunLit;
          ringAlpha = clamp(density * 0.86, 0.0, 0.94);
        }
      }
    }

    if (tRing < tGlobe) {
      saturnTotal = ringCol * ringAlpha + globeCol * globeAlpha * (1.0 - ringAlpha);
      saturnOcc = clamp(ringAlpha + globeAlpha * (1.0 - ringAlpha), 0.0, 1.0);
    } else {
      saturnTotal = globeCol * globeAlpha + ringCol * ringAlpha * (1.0 - globeAlpha);
      saturnOcc = clamp(globeAlpha + ringAlpha * (1.0 - globeAlpha), 0.0, 1.0);
    }
  }

  let sunCos = dot(dir, sunDir);
  var sunCol = vec3f(0.0);
  if (sunCos > 0.96) {
    let sunAng = acos(clamp(sunCos, -1.0, 1.0));
    let sunFw = min(dirFw, 0.009);
    let sunEnergy = min(1.0, 0.012 / max(dirFw * 1.5, 1e-4));
    let sunDisc = (1.0 - smoothstep(0.0085, 0.0115 + sunFw, sunAng)) * sunEnergy;
    let corona  = (exp(-sunAng * 56.0) * 0.72 + exp(-sunAng * 18.0) * 0.032) * (0.20 + 0.80 * sunEnergy);
    sunCol = vec3f(1.00, 0.95, 0.84) * (sunDisc * 10.5 + corona);
  }

  var resOut: LandmarkResult;
  resOut.color = saturnTotal + sunCol;
  resOut.occ = 1.0 - saturnOcc;
  return resOut;
}

fn evalUniverseBLandmark(dir: vec3f, dirFw: f32) -> vec3f {
  let front = smoothstep(-0.1, 0.3, dot(dir, BEACON_DIR));
  if (front <= 0.001) {
    return vec3f(0.0);
  }
  let rel = vec2f(dot(dir, BEACON_RIGHT), dot(dir, BEACON_ORTHO_UP));

  let angDist = length(rel);
  if (angDist > 0.30) {
    return vec3f(0.0);
  }

  let bFw = min(dirFw, 0.008);
  let bEnergy = min(1.0, 0.012 / max(dirFw * 1.5, 1e-4));

  let diskCoord = vec2f(rel.x * 0.92 + rel.y * 0.39, (-rel.x * 0.39 + rel.y * 0.92) * 3.1);
  let rDisk = length(diskCoord);
  let d1 = (rDisk - 0.022) / max(0.0085, bFw * 1.4);
  let d2 = (rDisk - 0.036) / max(0.011, bFw * 1.6);
  let diskRing = exp(-(d1 * d1)) + 0.45 * exp(-(d2 * d2));
  let diskTint = mix(vec3f(1.00, 0.72, 0.24), vec3f(0.18, 0.88, 0.96), smoothstep(0.014, 0.042, rDisk));

  let primCore = exp(-(angDist * angDist) / max(0.000045 + bFw * bFw, 1e-6)) * 5.2;
  let primHalo = exp(-angDist * 26.0) * 0.55;

  let compOffset = vec2f(0.032, 0.014);
  let compDist = length(rel - compOffset);
  let compCore = exp(-(compDist * compDist) / max(0.000028 + bFw * bFw, 1e-6)) * 3.6;
  let compHalo = exp(-compDist * 34.0) * 0.38;

  let col = diskTint * (diskRing * 1.45)
          + vec3f(1.00, 0.86, 0.54) * (primCore + primHalo)
          + vec3f(0.32, 0.94, 1.00) * (compCore + compHalo);
  return col * (front * bEnergy);
}

struct RayTraceResult {
  radiance      : vec3f,
  transmittance : f32,
  skyDir        : vec3f,
  onSideA       : bool,
  escaped       : bool,
  curvHint      : f32,
  winding       : f32,
  impactB       : f32,
  minAbsL       : f32,
};

fn traceWormholeGeodesic(
  pixelCoord: vec2f,
  res: vec2f,
  bnCoord: vec2i,
  sampleSalt: f32
) -> RayTraceResult {
  let ndc = vec2f(
    (pixelCoord.x / res.x) * 2.0 - 1.0,
    1.0 - (pixelCoord.y / res.y) * 2.0
  );

  let aspect = res.x / res.y;
  var tanHalfFov = u.camN0_tanHalfFov.w;
  if (tanHalfFov <= 1e-4) {
    tanHalfFov = tan(clamp(u.jitter_fov_camL.z, 0.1, 2.8) * 0.5);
  }
  let localRay = normalize(vec3f(ndc.x * aspect * tanHalfFov, ndc.y * tanHalfFov, 1.0));

  let camBasis = mat3x3f(
    u.camRight_rho.xyz,
    u.camUp_throatLen.xyz,
    u.camForward_lensingW.xyz
  );
  let d = normalize(camBasis * localRay);

  let n0 = normalize(u.camN0_tanHalfFov.xyz);
  let camL = u.jitter_fov_camL.w;
  let metricType = u.modes.y;
  let rho = max(u.camRight_rho.w, 0.05);
  let a   = max(u.camUp_throatLen.w, 0.0);
  let M   = max(u.camForward_lensingW.w, 1e-4);

  var r0 = u.rotBy_camR_escapeL_pad.y;
  if (r0 <= 1e-4) {
    r0 = evalMetricR(camL, metricType, rho, a, M);
  }
  var pl = dot(d, n0);
  let t = d - pl * n0;
  let sinAlpha = length(t);
  let tHat = t / max(sinAlpha, 1e-7);
  let b = r0 * sinAlpha;
  let b2 = b * b;

  let quality = u.modes.z;
  var maxSteps : i32 = 220;
  var qualScale : f32 = 0.92;
  if (quality <= 0) {
    maxSteps = 140;
    qualScale = 1.25;
  } else if (quality >= 2) {
    maxSteps = 320;
    qualScale = 0.68;
  }

  let absCamL = abs(camL);
  let escapeL = max(
    u.rotBy_camR_escapeL_pad.z,
    max(absCamL + 18.0, max(a + 16.0 * max(M, 0.35) + 12.0, 6.0 * rho))
  );
  let matterBound = a + 2.8 * max(M, 0.35);
  let hasMatter = (u.matter_skyParams.x > 0.001 || u.matter_skyParams.y > 0.001);
  let rMatter = evalMetricR(matterBound, metricType, rho, a, M);

  var l = camL;
  var psi : f32 = 0.0;
  var psiFinal : f32 = 0.0;
  var radiance = vec3f(0.0);
  var transmittance : f32 = 1.0;
  var escaped = false;
  var onSideA = (camL >= 0.0);
  var minAbsL = absCamL;
  var analyticDone = false;

  // Fast exact analytic paths for vacuum / exterior rays (Carlson R_F for Ellis, 8-pt GL for Dneg)
  let outerVacuumRay = !hasMatter || (absCamL >= matterBound && ((camL * pl >= 0.0) || b >= rMatter * 1.002));
  if (metricType == 1) {
    if (outerVacuumRay && abs(b - rho) > 1e-4 * rho) {
      let r0sq = rho * rho + absCamL * absCamL;
      let tail0 = select(0.0, b * carlsonRF(absCamL * absCamL, r0sq, max(r0sq - b2, 0.0)), b > 1e-7);
      if (camL * pl > 0.0 || absCamL <= 1e-5) {
        psiFinal = tail0;
        onSideA = select(camL >= 0.0, pl >= 0.0, absCamL <= 1e-5);
        minAbsL = absCamL;
      } else if (b < rho) {
        let half = select(0.0, b * carlsonRF(0.0, rho * rho, max(rho * rho - b2, 0.0)), b > 1e-7);
        psiFinal = max(2.0 * half - tail0, 0.0);
        onSideA = (camL < 0.0);
        minAbsL = 0.0;
      } else {
        let half = b * carlsonRF(max(b2 - rho * rho, 0.0), b2, 0.0);
        psiFinal = max(2.0 * half - tail0, 0.0);
        onSideA = (camL >= 0.0);
        minAbsL = sqrt(max(b2 - rho * rho, 0.0));
      }
      psi = psiFinal;
      escaped = true;
      analyticDone = true;
    } else if (hasMatter && absCamL > matterBound && camL * pl < 0.0 && b < rMatter * 0.999) {
      // Analytic jump straight to ±matterBound before volumetric throat marching
      let r0sq = rho * rho + absCamL * absCamL;
      let rMsq = rho * rho + matterBound * matterBound;
      let tail0 = select(0.0, b * carlsonRF(absCamL * absCamL, r0sq, max(r0sq - b2, 0.0)), b > 1e-7);
      let tailM = select(0.0, b * carlsonRF(matterBound * matterBound, rMsq, max(rMsq - b2, 0.0)), b > 1e-7);
      psi = max(tailM - tail0, 0.0);
      l = select(-matterBound, matterBound, camL >= 0.0);
      pl = select(-1.0, 1.0, pl >= 0.0) * sqrt(max(1.0 - b2 / rMsq, 0.0));
      minAbsL = matterBound;
    }
  } else {
    let dnegOuter = (absCamL >= matterBound && ((camL * pl >= 0.0) || b >= rMatter * 1.002));
    let dnegVacuumAll = (!hasMatter && abs(b - rho) > 0.02 * rho);
    if (dnegOuter || dnegVacuumAll) {
      if (absCamL <= a && abs(pl) > 1e-4 && b < rho * 0.999) {
        let wallDist = select(camL + a, a - camL, pl > 0.0);
        let cylRem = (wallDist * b) / (rho * sqrt(max(rho * rho - b2, 1e-12)));
        psiFinal = cylRem + integrateDnegTail(a, rho, b, b2, rho, a, M);
        onSideA = (pl >= 0.0);
        minAbsL = select(absCamL, 0.0, (camL * pl) < 0.0);
        psi = psiFinal;
        escaped = true;
        analyticDone = true;
      } else if (absCamL > a) {
        let tail0 = integrateDnegTail(absCamL, r0, b, b2, rho, a, M);
        if (camL * pl >= 0.0) {
          psiFinal = tail0;
          onSideA = (camL >= 0.0);
          minAbsL = absCamL;
          psi = psiFinal;
          escaped = true;
          analyticDone = true;
        } else if (b > rho * 1.002) {
          let Lmin = findDnegTurningL(b, rho, a, M);
          let half = integrateDnegTail(Lmin, b, b, b2, rho, a, M);
          psiFinal = max(2.0 * half - tail0, 0.0);
          onSideA = (camL >= 0.0);
          minAbsL = Lmin;
          psi = psiFinal;
          escaped = true;
          analyticDone = true;
        } else if (b < rho * 0.98) {
          let half = integrateDnegTail(a, rho, b, b2, rho, a, M);
          let cyl = (2.0 * a * b) / (rho * sqrt(max(rho * rho - b2, 1e-12)));
          psiFinal = cyl + max(2.0 * half - tail0, 0.0);
          onSideA = (camL < 0.0);
          minAbsL = 0.0;
          psi = psiFinal;
          escaped = true;
          analyticDone = true;
        }
      }
    } else if (hasMatter && absCamL > matterBound && camL * pl < 0.0 && b < rMatter * 0.998) {
      // Analytic jump straight to ±matterBound before volumetric throat marching
      psi = integrateDnegSegment(matterBound, absCamL, rMatter, b, b2, rho, a, M);
      l = select(-matterBound, matterBound, camL >= 0.0);
      pl = select(-1.0, 1.0, pl >= 0.0) * sqrt(max(1.0 - b2 / (rMatter * rMatter), 0.0));
      minAbsL = matterBound;
    }
  }

  if (!analyticDone) {
    let bnRaw = textureLoad(uBlueNoise, bnCoord, 0);
    let fIdx = f32(u.modes.x & 1023);
    let bn = fract(
      bnRaw +
      (fIdx + sampleSalt) * vec4f(0.75487766, 0.56984029, 0.43015971, 0.61803399)
    );

    var k1 = evalGeodesicRHS(l, pl, b, b2, metricType, rho, a, M);
    var analyticExit = false;

    for (var step: i32 = 0; step < 320; step++) {
      if (step >= maxSteps) { break; }

      let r = k1.r;
      let absL = abs(l);
      minAbsL = min(minAbsL, absL);

      // Analytic exit to infinity once outbound past matterBound (eliminates marching out to escapeL)
      if ((l * pl) > 0.0 && absL >= matterBound && b < r * 0.9999) {
        if (metricType == 1) {
          let rSq = rho * rho + absL * absL;
          psiFinal = psi + select(0.0, b * carlsonRF(absL * absL, rSq, max(rSq - b2, 0.0)), b > 1e-7);
        } else {
          psiFinal = psi + integrateDnegTail(absL, r, b, b2, rho, a, M);
        }
        psi = psiFinal;
        escaped = true;
        analyticExit = true;
        break;
      }

      if (absL >= escapeL - 1e-3 && (l * pl) > 0.0) {
        escaped = true;
        break;
      }

      let distEdge = absL - a;
      let curvScale = select(rho, max(M, 0.35), metricType == 0);
      var h: f32;

      let inCylThroat = (metricType == 0 && absL <= a);
      if (inCylThroat) {
        let wallDist = select(l + a, a - l, pl > 0.0);
        if (!hasMatter && abs(pl) > 1e-4) {
          // 1-step exact analytic jump across the cylindrical throat when vacuum
          let hJump = wallDist / abs(pl);
          let lExit = select(-a - 1e-4, a + 1e-4, pl > 0.0);
          if ((l * lExit) <= 0.0) {
            minAbsL = 0.0;
          }
          psi += hJump * k1.dpsi;
          l = lExit;
          k1 = evalGeodesicRHS(l, pl, b, b2, metricType, rho, a, M);
          continue;
        }
        h = max(0.08, min(0.50 * rho * qualScale, wallDist + 0.05));
        if (abs(pl) < 0.08) {
          h = min(h, 0.42 * rho);
        }
      } else {
        h = (0.14 * r + 0.08 * curvScale) * qualScale;
        if (distEdge < 2.5 * curvScale) {
          h = min(h, (0.06 * rho + 0.09 * max(distEdge, 0.0) + 0.04 * curvScale) * qualScale);
        }
        if ((l * pl) > 0.0 && r > 2.5 * rho && distEdge > 2.5 * curvScale) {
          h = max(h, 0.30 * r * qualScale);
        }
        h = clamp(h, 0.03 * qualScale, 18.0);
        if ((l * pl) > 0.0 && abs(pl) > 1e-4) {
          let remL = escapeL - absL;
          if (remL > 0.0 && abs(pl) * h > remL) {
            h = remL / abs(pl);
          }
        }
      }

      if (step == 0 && hasMatter && absL < matterBound) {
        h *= (0.55 + 0.45 * bn.x);
      }

      var lNext : f32;
      var plNext : f32;
      var psiNext : f32;
      var kNext : GeodesicDeriv;
      if (inCylThroat && abs(l + h * pl) <= a) {
        lNext   = l + h * pl;
        plNext  = pl;
        psiNext = psi + h * k1.dpsi;
        kNext   = k1;
      } else if (!inCylThroat && r > 3.0 * rho && distEdge > 2.5 * curvScale) {
        let k2 = evalGeodesicRHS(l + 0.5 * h * k1.dl, pl + 0.5 * h * k1.dpl, b, b2, metricType, rho, a, M);
        lNext   = l   + h * k2.dl;
        plNext  = pl  + h * k2.dpl;
        psiNext = psi + h * k2.dpsi;
        kNext   = evalGeodesicRHS(lNext, plNext, b, b2, metricType, rho, a, M);
      } else {
        let k2 = evalGeodesicRHS(l + 0.5 * h * k1.dl, pl + 0.5 * h * k1.dpl, b, b2, metricType, rho, a, M);
        let k3 = evalGeodesicRHS(l + 0.5 * h * k2.dl, pl + 0.5 * h * k2.dpl, b, b2, metricType, rho, a, M);
        let k4 = evalGeodesicRHS(l + h * k3.dl,       pl + h * k3.dpl,       b, b2, metricType, rho, a, M);

        lNext   = l   + (h / 6.0) * (k1.dl   + 2.0 * k2.dl   + 2.0 * k3.dl   + k4.dl);
        plNext  = pl  + (h / 6.0) * (k1.dpl  + 2.0 * k2.dpl  + 2.0 * k3.dpl  + k4.dpl);
        psiNext = psi + (h / 6.0) * (k1.dpsi + 2.0 * k2.dpsi + 2.0 * k3.dpsi + k4.dpsi);
        kNext   = evalGeodesicRHS(lNext, plNext, b, b2, metricType, rho, a, M);
      }

      if (hasMatter && transmittance > 0.004) {
        let segMinL = min(l, lNext);
        let segMaxL = max(l, lNext);
        if (segMinL < matterBound && segMaxL > -matterBound) {
          let nSub : i32 = select(1, 2, h > 0.45);
          let rMidSeg = max(0.5 * (r + kNext.r), rho);
          let totalDs = length(vec2f(lNext - l, rMidSeg * (psiNext - psi)));
          let dsSub = totalDs / f32(nSub);
          let jitBase = fract(bn.y + f32(step) * 0.61803399);

          for (var s: i32 = 0; s < 2; s++) {
            if (s >= nSub) { break; }
            let frac = (f32(s) + jitBase) / f32(nSub);
            let lSub = mix(l, lNext, frac);
            let plSub = mix(pl, plNext, frac);
            let psiSub = mix(psi, psiNext, frac);
            let nSubVec = cos(psiSub) * n0 + sin(psiSub) * tHat;

            let ms = evalThroatMatter(lSub, plSub, nSubVec, a, M, matterBound);
            if (ms.extinction > 1e-6 || dot(ms.emission, ms.emission) > 1e-10) {
              let tau = ms.extinction * dsSub;
              let stepT = exp(-tau);
              var stepRad = ms.emission * dsSub;
              if (tau > 1e-4) {
                stepRad = ms.emission * ((1.0 - stepT) / max(ms.extinction, 1e-5));
              }
              radiance += transmittance * stepRad;
              transmittance *= stepT;
            }
          }
        }
      }

      l = lNext;
      pl = plNext;
      psi = psiNext;
      k1 = kNext;

      if (transmittance < 0.004) {
        break;
      }
    }

    minAbsL = min(minAbsL, abs(l));
    if (!escaped && abs(l) >= escapeL - 1e-2 && (l * pl) > 0.0) {
      escaped = true;
    }

    let usePropSign = abs(l) <= a && abs(pl) > 1e-4;
    let finalSideSign = select(
      select(-1.0, 1.0, l >= 0.0),
      select(-1.0, 1.0, pl >= 0.0),
      usePropSign
    );
    onSideA = (finalSideSign > 0.0);

    if (!analyticExit) {
      psiFinal = psi;
      if ((l * pl) > 0.0) {
        let rEnd = k1.r;
        psiFinal += atan2(b / max(rEnd, 1e-5), abs(pl));
      }
    }
  }

  let nPsi = cos(psiFinal) * n0 + sin(psiFinal) * tHat;
  let dSkyRaw = select(-nPsi, nPsi, onSideA);
  let dSky = normalize(dSkyRaw);

  // Branch on active universe before rotating sky direction
  var trig = select(u.skyTrigB, u.skyTrigA, onSideA);
  if (dot(trig, trig) <= 0.5) {
    if (onSideA) {
      trig = vec4f(cos(u.skyB_rotA_rotBx.y), sin(u.skyB_rotA_rotBx.y), cos(u.skyB_rotA_rotBx.z), sin(u.skyB_rotA_rotBx.z));
    } else {
      trig = vec4f(cos(u.skyB_rotA_rotBx.w), sin(u.skyB_rotA_rotBx.w), cos(u.rotBy_camR_escapeL_pad.x), sin(u.rotBy_camR_escapeL_pad.x));
    }
  }
  let skyDir = normalize(rotateSkyDirTrig(dSky, trig));

  let bRel = abs(b - rho) / max(rho, 0.25);
  let photonRingHint = exp(-bRel * bRel * 18.0);
  let curvScaleEnd = select(rho, max(M, 0.35), metricType == 0);
  let throatNear = 1.0 - smoothstep(a + curvScaleEnd * 0.5, a + curvScaleEnd * 3.5, minAbsL);
  let windingHint = smoothstep(2.0, 4.2, psi);
  let trappedHint = select(0.0, 1.0, !escaped);
  let curvHint = clamp(
    max(max(photonRingHint * throatNear, windingHint * throatNear), trappedHint),
    0.0,
    1.0
  );

  var resOut: RayTraceResult;
  resOut.radiance = radiance;
  resOut.transmittance = transmittance;
  resOut.skyDir = skyDir;
  resOut.onSideA = onSideA;
  resOut.escaped = escaped;
  resOut.curvHint = curvHint;
  resOut.winding = psi * INV_TAU;
  resOut.impactB = b;
  resOut.minAbsL = minAbsL;
  return resOut;
}

fn equirectUv(dir: vec3f) -> vec2f {
  return vec2f(
    atan2(dir.z, dir.x) * INV_TAU + 0.5,
    acos(clamp(dir.y, -1.0, 1.0)) * INV_PI
  );
}

fn uvDiffWrap(uv1: vec2f, uv0: vec2f) -> vec2f {
  var du = uv1.x - uv0.x;
  if (du > 0.5) {
    du -= 1.0;
  } else if (du < -0.5) {
    du += 1.0;
  }
  return vec2f(du, uv1.y - uv0.y);
}

fn shadeWormholeSky(
  tr: RayTraceResult,
  uvSelf: vec2f,
  uvX0: vec2f,
  uvX1: vec2f,
  uvY0: vec2f,
  uvY1: vec2f,
  dirX0: vec3f,
  dirX1: vec3f,
  dirY0: vec3f,
  dirY1: vec3f,
  sideEdge: f32,
  gradScale: f32
) -> vec3f {
  var dUVdx = uvDiffWrap(uvX1, uvX0) * gradScale;
  var dUVdy = uvDiffWrap(uvY1, uvY0) * gradScale;

  let edgeMask = sideEdge + select(1.0, 0.0, tr.escaped);
  let ringFootprint = clamp(0.002 + 0.012 * max(tr.winding - 0.30, 0.0), 0.002, 0.065) * gradScale;
  var dirFw = length(abs(dirX1 - dirX0) + abs(dirY1 - dirY0)) * gradScale;

  if (edgeMask > 0.01) {
    let fFoot = max(0.004 * gradScale, ringFootprint);
    dUVdx = vec2f(fFoot, 0.0);
    dUVdy = vec2f(0.0, fFoot);
    dirFw = max(0.025 * gradScale, ringFootprint * 5.0);
  } else {
    if (tr.winding > 0.30) {
      let minUv = vec2f(ringFootprint);
      dUVdx = select(dUVdx, sign(dUVdx + vec2f(1e-6)) * ringFootprint, abs(dUVdx) < minUv);
      dUVdy = select(dUVdy, sign(dUVdy + vec2f(1e-6)) * ringFootprint, abs(dUVdy) < minUv);
      dirFw = max(dirFw, ringFootprint * 4.0);
    }
    dUVdx = clamp(dUVdx, vec2f(-0.065), vec2f(0.065));
    dUVdy = clamp(dUVdy, vec2f(-0.065), vec2f(0.065));
  }

  let sampleUv = vec2f(uvSelf.x, clamp(uvSelf.y, 0.005, 0.995));
  let planetVisible = (u.modes.w == 1);
  var skyColor = vec3f(0.0);

  if (tr.onSideA) {
    let srgbA = textureSampleGrad(uSkyMapA, sSky, sampleUv, dUVdx, dUVdy).rgb;
    var skyLinA = pow(max(srgbA, vec3f(0.0)), vec3f(2.2));
    let coresA = max(skyLinA - vec3f(0.32), vec3f(0.0));
    skyLinA += coresA * coresA * 2.4;
    skyLinA += evalMicroStarLayer(tr.skyDir, 110.0, 0.915, 0.55, dirFw, false)
             + evalMicroStarLayer(tr.skyDir, 230.0, 0.885, 0.26, dirFw, false);
    skyLinA *= max(u.matter_skyParams.w, 0.0);

    if (planetVisible) {
      let lmA = evalUniverseALandmarks(tr.skyDir, dirFw);
      skyLinA = skyLinA * lmA.occ + lmA.color;
    }
    skyColor = skyLinA;
  } else {
    let texB = textureSampleGrad(uSkyMapB, sSky, sampleUv, dUVdx, dUVdy).rgb;
    var skyLinB = pow(max(texB, vec3f(0.0)), vec3f(2.2));
    let coresB = max(skyLinB - vec3f(0.28), vec3f(0.0));
    skyLinB += coresB * coresB * 2.2;
    skyLinB += evalMicroStarLayer(tr.skyDir, 102.0, 0.900, 0.82, dirFw, true)
             + evalMicroStarLayer(tr.skyDir, 215.0, 0.870, 0.44, dirFw, true);
    skyLinB *= max(u.skyB_rotA_rotBx.x, 0.0);

    if (planetVisible) {
      skyLinB += evalUniverseBLandmark(tr.skyDir, dirFw);
    }
    skyColor = skyLinB;
  }

  let total = tr.radiance + tr.transmittance * skyColor;
  return clamp(sanitizeVec3Zero(total), vec3f(0.0), vec3f(28.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_primary(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let w = max(u32(u.resolution_time_frame.x), 1u);
  let h = max(u32(u.resolution_time_frame.y), 1u);
  let res = vec2f(f32(w), f32(h));
  let inBounds = gid.x < w && gid.y < h;
  let clamped = min(gid.xy, vec2u(w - 1u, h - 1u));
  let pixelCoord = vec2f(clamped) + vec2f(0.5) + vec2f(u.jitter_fov_camL.x, -u.jitter_fov_camL.y);
  let bnCoord = vec2i(clamped) & vec2i(127);

  let tr = traceWormholeGeodesic(pixelCoord, res, bnCoord, 0.0);

  let lIdx = lid.y * 8u + lid.x;
  let uvSelf = equirectUv(tr.skyDir);
  let sideFlag = select(0.0, 1.0, tr.onSideA);
  sQuadDir[lIdx] = vec4f(tr.skyDir, sideFlag);
  sQuadUv[lIdx] = uvSelf;
  workgroupBarrier();

  let qx0 = lid.x & 6u;
  let qy0 = lid.y & 6u;
  let iX0 = lid.y * 8u + qx0;
  let iX1 = iX0 + 1u;
  let iY0 = qy0 * 8u + lid.x;
  let iY1 = (qy0 + 1u) * 8u + lid.x;

  let qx0Dir = sQuadDir[iX0];
  let qx1Dir = sQuadDir[iX1];
  let qy0Dir = sQuadDir[iY0];
  let qy1Dir = sQuadDir[iY1];
  let sideEdge = abs(qx1Dir.w - qx0Dir.w) + abs(qy1Dir.w - qy0Dir.w);

  let finalRgb = shadeWormholeSky(
    tr,
    uvSelf,
    sQuadUv[iX0], sQuadUv[iX1], sQuadUv[iY0], sQuadUv[iY1],
    qx0Dir.xyz, qx1Dir.xyz, qy0Dir.xyz, qy1Dir.xyz,
    sideEdge,
    1.0
  );
  let curvOut = clamp(max(tr.curvHint, clamp(sideEdge, 0.0, 1.0)), 0.0, 1.0);

  if (inBounds) {
    textureStore(uSceneOut, vec2i(gid.xy), vec4f(finalRgb, curvOut));
    if (uProbeReq.z > 0.5 &&
        abs(f32(clamped.x) - floor(uProbeReq.x)) < 0.5 &&
        abs(f32(clamped.y) - floor(uProbeReq.y)) < 0.5) {
      let hitCode = select(select(2.0, 1.0, tr.onSideA), 3.0, tr.winding > 0.45);
      uProbeOut.metrics0 = vec4f(tr.minAbsL, tr.impactB, tr.winding, select(0.0, 1.0, tr.onSideA));
      uProbeOut.metrics1 = vec4f(tr.curvHint, degrees(tr.winding * TAU), u.jitter_fov_camL.w, u.camRight_rho.w);
      uProbeOut.world_hit = vec4f(tr.skyDir, hitCode);
      uProbeOut.probe_meta = vec4f(f32(clamped.x), f32(clamped.y), 1.0, uProbeReq.w);
    }
  }
}

const RGSS_OFFSETS = array<vec2f, 4>(
  vec2f(-0.125, -0.375),
  vec2f( 0.375, -0.125),
  vec2f(-0.375,  0.125),
  vec2f( 0.125,  0.375)
);

@compute @workgroup_size(8, 8, 1)
fn cs_refine(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  if (wid.x >= arrayLength(&uTileWorklist)) {
    return;
  }

  let packed = uTileWorklist[wid.x];
  let tileXY = vec2u(packed & 0xFFFFu, packed >> 16u);
  let px = tileXY * 8u + lid.xy;

  let w = max(u32(u.resolution_time_frame.x), 1u);
  let h = max(u32(u.resolution_time_frame.y), 1u);
  let res = vec2f(f32(w), f32(h));
  let inBounds = px.x < w && px.y < h;
  let clamped = min(px, vec2u(w - 1u, h - 1u));
  let baseCoord = vec2f(clamped) + vec2f(0.5) + 0.5 * vec2f(u.jitter_fov_camL.x, -u.jitter_fov_camL.y);
  let bnCoord = vec2i(clamped) & vec2i(127);

  let lIdx = lid.y * 8u + lid.x;
  let qx0 = lid.x & 6u;
  let qy0 = lid.y & 6u;
  let iX0 = lid.y * 8u + qx0;
  let iX1 = iX0 + 1u;
  let iY0 = qy0 * 8u + lid.x;
  let iY1 = (qy0 + 1u) * 8u + lid.x;

  var accumRgb = vec3f(0.0);
  var accumCurv : f32 = 0.0;

  for (var s: u32 = 0u; s < 4u; s++) {
    let tr = traceWormholeGeodesic(baseCoord + RGSS_OFFSETS[s], res, bnCoord, f32(s) * 0.25);
    let uvSelf = equirectUv(tr.skyDir);

    sQuadDir[lIdx] = vec4f(tr.skyDir, select(0.0, 1.0, tr.onSideA));
    sQuadUv[lIdx] = uvSelf;
    workgroupBarrier();

    let qx0Dir = sQuadDir[iX0];
    let qx1Dir = sQuadDir[iX1];
    let qy0Dir = sQuadDir[iY0];
    let qy1Dir = sQuadDir[iY1];
    let uvX0 = sQuadUv[iX0];
    let uvX1 = sQuadUv[iX1];
    let uvY0 = sQuadUv[iY0];
    let uvY1 = sQuadUv[iY1];
    if (s < 3u) {
      workgroupBarrier();
    }

    let sideEdge = abs(qx1Dir.w - qx0Dir.w) + abs(qy1Dir.w - qy0Dir.w);
    let sampleRgb = shadeWormholeSky(
      tr,
      uvSelf,
      uvX0, uvX1, uvY0, uvY1,
      qx0Dir.xyz, qx1Dir.xyz, qy0Dir.xyz, qy1Dir.xyz,
      sideEdge,
      0.5
    );
    accumRgb += sampleRgb;
    accumCurv = max(accumCurv, max(tr.curvHint, clamp(sideEdge, 0.0, 1.0)));
  }

  if (inBounds) {
    textureStore(uSceneOut, vec2i(px), vec4f(accumRgb * 0.25, clamp(accumCurv, 0.0, 1.0)));
  }
}
