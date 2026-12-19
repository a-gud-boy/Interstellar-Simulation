struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

struct LensClusterUniforms {
  resolution_time_frame : vec4<f32>,  // (width, height, simTime, float(frameIndex))
  jitter_fov_prog       : vec4<f32>,  // (jitterX, jitterY, fovY, isProgressive)
  camPos_unused         : vec4<f32>,  // (pos.x, pos.y, pos.z, 0.0)
  camRight_model        : vec4<f32>,  // (right.x, right.y, right.z, float(lensModel))
  camUp_thetaE          : vec4<f32>,  // (up.x, up.y, up.z, einsteinRadius)
  camFwd_ellip          : vec4<f32>,  // (forward.x, forward.y, forward.z, ellipticity)
  lensShapeParams       : vec4<f32>,  // (extShear, lensAngleRad, shearAngleRad, subhaloStrength)
  sourceParams          : vec4<f32>,  // (sourceX, sourceY, sourceScale, quasarCore)
  overlayParams         : vec4<f32>,  // (showCaustics, showFermat, dragMode, extraFieldGalaxies)
  clusterOpticsParams   : vec4<f32>,  // (clusterLight, icmGlow, skyIntensity, float(skyMode))
  skyQualityParams      : vec4<f32>,  // (skyRotX, skyRotY, float(quality), 0.0)
};

struct LensFieldMeta {
  extent_counts : vec4<f32>, // (fieldHalfExtent, fieldSize, customCount, luminousCatalogCount)
  source_flags  : vec4<f32>, // (sourceGalaxyCount, totalCatalogCount, subhaloStrength, 0.0)
};

struct SubhaloEntry {
  pos_bFrac  : vec4<f32>, // (x, y, bFrac, z)
  shape_meta : vec4<f32>, // (coreFrac, ellip, angleRad, tempK)
};

struct SourceGalaxyEntry {
  pos_scale_pa   : vec4<f32>, // (x, y, scale, paRad)
  incl_q_kind_wt : vec4<f32>, // (inclOrQ, quasarOrPeakGain, kind, weight)
  tint_temp      : vec4<f32>, // (tint.r, tint.g, tint.b, tempK)
};

@group(0) @binding(0) var<uniform> u: LensClusterUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var uSkyMap: texture_2d<f32>;
@group(0) @binding(4) var uProcSkyMap: texture_2d<f32>;
@group(0) @binding(5) var sSky: sampler;
@group(0) @binding(6) var uBlackbodyLut: texture_2d<f32>;
@group(0) @binding(7) var sLut: sampler;
@group(0) @binding(8) var uBlueNoise: texture_2d<f32>;

@group(1) @binding(0) var<uniform> uFieldMeta: LensFieldMeta;
@group(1) @binding(1) var uFieldMap: texture_2d<f32>;
@group(1) @binding(2) var uAuxMap: texture_2d<f32>;
@group(1) @binding(3) var uCausticMap: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> uSubhalos: array<SubhaloEntry>;
@group(1) @binding(5) var<storage, read> uSourceGalaxies: array<SourceGalaxyEntry>;

struct CursorProbeData {
  metrics0   : vec4f, // (kappa, gammaShear, muMag, alphaArcsec)
  metrics1   : vec4f, // (betaX, betaY, thetaE, detA)
  world_hit  : vec4f, // (thetaX, thetaY, fermatTau, hitCode: 0=sky, 1=Einstein arc/caustic, 2=cluster halo)
  probe_meta : vec4f, // (px, py, valid, frameIdx)
};

@group(2) @binding(0) var<uniform> uProbeReq             : vec4f;
@group(2) @binding(1) var<storage, read_write> uProbeOut : CursorProbeData;

const PI             : f32 = 3.14159265359;
const TAU            : f32 = 6.28318530718;
const INV_PI         : f32 = 0.31830988618;
const INV_TAU        : f32 = 0.15915494309;
const T_MIN          : f32 = 800.0;
const T_MAX          : f32 = 40000.0;
const INV_LOG_T_SPAN : f32 = 1.0 / 3.91202300543;
const POINT_SOFT     : f32 = 0.015;
const SIE_CORE       : f32 = 0.035;
const NFW_CORE       : f32 = 0.04;
const NFW_RS_RATIO   : f32 = 2.6;
const NFW_FOUR_KS    : f32 = 1.5588027;

fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn sanitizeHdr(v: vec3f) -> vec3f {
  let clean = vec3f(
    select(v.x, 0.0, isBadFloat(v.x)),
    select(v.y, 0.0, isBadFloat(v.y)),
    select(v.z, 0.0, isBadFloat(v.z))
  );
  return clamp(clean, vec3f(0.0), vec3f(32.0));
}

fn sampleBlackbody(tempK: f32) -> vec3f {
  let t = clamp(tempK, T_MIN, T_MAX);
  let uCoord = clamp(log(t / T_MIN) * INV_LOG_T_SPAN, 0.0, 1.0);
  return textureSampleLevel(uBlackbodyLut, sLut, vec2f(uCoord, 0.5), 0.0).rgb;
}

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q = q + vec2f(dot(q, q + vec2f(45.32)));
  return fract(q.x * q.y);
}

fn hash22(p: vec2f) -> vec2f {
  let a = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
  return fract(sin(a) * 43758.5453);
}

fn rotateSkyDir(d: vec3f, skyRot: vec2f) -> vec3f {
  let cy = cos(skyRot.x);
  let sy = sin(skyRot.x);
  let r1 = vec3f(cy * d.x + sy * d.z, d.y, -sy * d.x + cy * d.z);
  let cp = cos(skyRot.y);
  let sp = sin(skyRot.y);
  return vec3f(r1.x, cp * r1.y - sp * r1.z, sp * r1.y + cp * r1.z);
}

struct LensField {
  psi: f32,
  alpha: vec2f,
  kappa: f32,
  gamma: f32,
  detA: f32,
  lambdaT: f32,
  lambdaR: f32,
};

struct NfwVals {
  g: f32,
  F: f32,
  hPsi: f32,
};

fn evalNfwFunctions(rawX: f32) -> NfwVals {
  let x = max(rawX, 1e-4);
  let lnHalfX = log(0.5 * x);
  let d = x - 1.0;

  var C : f32;
  var F : f32;
  if (abs(d) < 0.02) {
    C = 1.0 + d * (-2.0 / 3.0 + d * (7.0 / 15.0 + d * (-12.0 / 35.0 + d * (83.0 / 315.0))));
    F = (2.0 / 3.0 + d * (-7.0 / 15.0 + d * (12.0 / 35.0 - d * (83.0 / 315.0)))) / (2.0 + d);
  } else if (x < 1.0) {
    let oneMinusX2 = 1.0 - x * x;
    let sq = sqrt(oneMinusX2);
    let invX = 1.0 / x;
    C = log(invX + sqrt(max(invX * invX - 1.0, 0.0))) / sq;
    F = (C - 1.0) / oneMinusX2;
  } else {
    let x2Minus1 = x * x - 1.0;
    let sq = sqrt(x2Minus1);
    C = acos(1.0 / x) / sq;
    F = (1.0 - C) / x2Minus1;
  }

  let g = lnHalfX + C;
  let hPsi = lnHalfX * lnHalfX + (x * x - 1.0) * C * C;
  return NfwVals(g, F, hPsi);
}

fn evalFarFieldMonopole(
  theta: vec2f,
  lensModel: i32,
  thetaE: f32,
  extShear: f32,
  shearAngleRad: f32
) -> LensField {
  let tx = theta.x;
  let ty = theta.y;
  let r2 = max(tx * tx + ty * ty, 1e-4);
  let r = sqrt(r2);
  let invR = 1.0 / r;
  let invR2 = 1.0 / r2;

  var alpha = vec2f(0.0);
  var psi = 0.0;
  var kappa = 0.0;
  var gamma = 0.0;

  if (lensModel == 1) {
    alpha = thetaE * theta * invR;
    psi = thetaE * r;
    kappa = 0.5 * thetaE * invR;
    gamma = kappa;
  } else if (lensModel == 2) {
    let rs = NFW_RS_RATIO * thetaE;
    let fourKs = NFW_FOUR_KS;
    let uCoord = r / rs;
    let nfw = evalNfwFunctions(uCoord);
    let alphaOverR = fourKs * (nfw.g / max(uCoord * uCoord, 1e-8));
    alpha = alphaOverR * theta;
    psi = 0.5 * fourKs * rs * rs * nfw.hPsi;
    kappa = 0.5 * fourKs * nfw.F;
    gamma = max(alphaOverR - kappa, 0.0);
  } else {
    let te2 = thetaE * thetaE;
    alpha = te2 * theta * invR2;
    psi = 0.5 * te2 * log(r2 / max(POINT_SOFT * POINT_SOFT * te2, 1e-6));
    kappa = 0.0;
    gamma = te2 * invR2;
  }

  var psiXX = kappa - gamma * (tx * tx - ty * ty) * invR2;
  var psiYY = kappa + gamma * (tx * tx - ty * ty) * invR2;
  var psiXY = -gamma * (2.0 * tx * ty) * invR2;

  if (extShear > 1e-5) {
    let g1 = extShear * cos(2.0 * shearAngleRad);
    let g2 = extShear * sin(2.0 * shearAngleRad);
    psi += 0.5 * (g1 * (tx * tx - ty * ty) + 2.0 * g2 * tx * ty);
    alpha.x += g1 * tx + g2 * ty;
    alpha.y += g2 * tx - g1 * ty;
    psiXX += g1;
    psiYY -= g1;
    psiXY += g2;
  }

  let kTot = 0.5 * (psiXX + psiYY);
  let g1Tot = 0.5 * (psiXX - psiYY);
  let gTot = sqrt(g1Tot * g1Tot + psiXY * psiXY);
  let a11 = 1.0 - psiXX;
  let a22 = 1.0 - psiYY;
  let detA = a11 * a22 - psiXY * psiXY;
  return LensField(psi, alpha, kTot, gTot, detA, 1.0 - kTot - gTot, 1.0 - kTot + gTot);
}

fn sampleBakedLensField(
  theta: vec2f,
  lensModel: i32,
  thetaE: f32,
  extShear: f32,
  shearAngleRad: f32
) -> LensField {
  let halfExt = max(uFieldMeta.extent_counts.x, 1.0);
  let fSize = max(uFieldMeta.extent_counts.y, 16.0);
  let maxIdx = i32(round(fSize)) - 1;

  let uv = theta / (2.0 * halfExt) + vec2f(0.5);
  let texPos = clamp(uv * fSize - vec2f(0.5), vec2f(0.0), vec2f(f32(maxIdx)));
  let p0 = vec2i(floor(texPos));
  let p1 = min(p0 + vec2i(1, 1), vec2i(maxIdx));
  let f = fract(texPos);

  let f00 = textureLoad(uFieldMap, p0, 0);
  let f10 = textureLoad(uFieldMap, vec2i(p1.x, p0.y), 0);
  let f01 = textureLoad(uFieldMap, vec2i(p0.x, p1.y), 0);
  let f11 = textureLoad(uFieldMap, p1, 0);
  let fieldMix = mix(mix(f00, f10, f.x), mix(f01, f11, f.x), f.y);

  let a00 = textureLoad(uAuxMap, p0, 0);
  let a10 = textureLoad(uAuxMap, vec2i(p1.x, p0.y), 0);
  let a01 = textureLoad(uAuxMap, vec2i(p0.x, p1.y), 0);
  let a11 = textureLoad(uAuxMap, p1, 0);
  let auxMix = mix(mix(a00, a10, f.x), mix(a01, a11, f.x), f.y);

  let edgeMax = max(abs(theta.x), abs(theta.y));
  let farBlend = smoothstep(0.90 * halfExt, 0.99 * halfExt, edgeMax);
  if (farBlend > 1e-4) {
    let far = evalFarFieldMonopole(theta, lensModel, thetaE, extShear, shearAngleRad);
    return LensField(
      mix(auxMix.x, far.psi, farBlend),
      mix(fieldMix.xy, far.alpha, farBlend),
      mix(fieldMix.z, far.kappa, farBlend),
      mix(fieldMix.w, far.gamma, farBlend),
      mix(auxMix.w, far.detA, farBlend),
      mix(auxMix.y, far.lambdaT, farBlend),
      mix(auxMix.z, far.lambdaR, farBlend)
    );
  }

  return LensField(
    auxMix.x,
    fieldMix.xy,
    fieldMix.z,
    fieldMix.w,
    auxMix.w,
    auxMix.y,
    auxMix.z
  );
}

// ============================================================================
// 2. PROCEDURAL GRAND-DESIGN SPIRAL & JWST DEEP-FIELD SOURCE PLANE
// ============================================================================

fn evalSpiralGalaxy(
  rel: vec2f,
  scale: f32,
  paRad: f32,
  inclination: f32,
  quasarCore: f32,
  armTint: vec3f,
  coreTempK: f32
) -> vec3f {
  let c = cos(paRad);
  let s = sin(paRad);
  let pRot = vec2f(c * rel.x + s * rel.y, (-s * rel.x + c * rel.y) / max(inclination, 0.25));
  let p = pRot / max(scale, 0.08);
  let r = length(p);
  if (r > 3.6) {
    return vec3f(0.0);
  }

  let theta = atan2(p.y, p.x);

  // Warm central de Vaucouleurs bulge + stellar bar with smooth outer boundary fade
  let outerFade = smoothstep(3.55, 1.85, r);
  let barR = length(vec2f(p.x * 0.65, p.y * 1.45));
  let bulge = exp(-2.7 * pow(r + 0.02, 0.72)) * outerFade;
  let barGlow = 0.42 * exp(-barR * barR * 4.5) * outerFade;
  let bulgeCol = sampleBlackbody(coreTempK) * (bulge * 2.2 + barGlow * 1.3);

  // Logarithmic 2-arm + secondary harmonic spiral structure
  let lnR = log(max(r, 0.06));
  let armPhase1 = 2.0 * theta - 3.65 * lnR;
  let armPhase2 = 4.0 * theta - 7.1 * lnR + 1.1;
  let armMain = pow(max(0.5 + 0.5 * cos(armPhase1), 0.0), 3.0);
  let armSub = pow(max(0.5 + 0.5 * cos(armPhase2), 0.0), 4.5);

  // Dust lane slightly on trailing inner edge of spiral arms
  let dustRidge = pow(max(0.5 + 0.5 * cos(armPhase1 + 0.62), 0.0), 5.0);
  let diskEnv = smoothstep(0.08, 0.34, r) * exp(-1.15 * r) * outerFade;
  let dustAtten = 1.0 - 0.52 * dustRidge * diskEnv;

  let youngStars = (armMain * 1.25 + armSub * 0.48 + 0.16) * diskEnv * dustAtten;
  let armCol = armTint * youngStars * 1.75;

  // Magenta-pink HII star-forming nebular knots beaded along spiral arms
  let knotCell = vec2f(theta * 3.82, r * 6.5);
  let knotId = floor(knotCell);
  let knotUv = fract(knotCell) - vec2f(0.5);
  let knotRnd = hash22(knotId);
  let knotDist = length(knotUv - (knotRnd - 0.5) * 0.42);
  let onArm = smoothstep(0.45, 0.92, armMain);
  let knotMask = exp(-knotDist * knotDist * 26.0) * onArm * diskEnv * step(0.46, knotRnd.x);
  let hiiCol = vec3f(1.35, 0.24, 0.68) * knotMask * 1.9;

  // Compact AGN / Quasar core with soft diffraction-halo bloom shoulder
  let coreTight = exp(-(r * r) / 0.0055) * 5.2;
  let coreHalo = exp(-r * 6.5) * 0.95;
  let qCol = sampleBlackbody(9200.0) * (coreTight + coreHalo) * quasarCore;

  return (bulgeCol + armCol + hiiCol + qCol);
}

fn evalEllipticalSource(rel: vec2f, scale: f32, paRad: f32, q: f32, tempK: f32, peakGain: f32) -> vec3f {
  let c = cos(paRad);
  let s = sin(paRad);
  let p = vec2f(c * rel.x + s * rel.y, (-s * rel.x + c * rel.y) / max(q, 0.3)) / max(scale, 0.06);
  let r = length(p);
  if (r > 3.8) {
    return vec3f(0.0);
  }
  let outerFade = smoothstep(3.7, 2.0, r);
  let sersic = exp(-2.9 * pow(r + 0.03, 0.65)) * outerFade;
  let core = exp(-r * r * 32.0) * 1.4 * outerFade;
  return sampleBlackbody(tempK) * (sersic + core) * peakGain;
}

fn evalSourcePlane(
  beta: vec2f,
  sourcePos: vec2f,
  sourceScale: f32,
  quasarCore: f32,
  extraGalaxies: f32
) -> vec3f {
  var col = vec3f(0.0);

  // Primary draggable source galaxy
  col += evalSpiralGalaxy(
    beta - sourcePos,
    sourceScale,
    0.52,
    0.66,
    quasarCore,
    vec3f(0.36, 0.68, 1.45),
    4200.0
  );

  // Secondary JWST deep-field source galaxies from storage catalog
  if (extraGalaxies > 0.01) {
    let srcCount = min(
      u32(max(i32(round(uFieldMeta.source_flags.x)), 0)),
      arrayLength(&uSourceGalaxies)
    );
    for (var i = 0u; i < srcCount; i++) {
      let g = uSourceGalaxies[i];
      let rel = beta - g.pos_scale_pa.xy;
      let kind = i32(round(g.incl_q_kind_wt.z));
      let useAbsScale = (kind & 2) != 0;
      let scale = max(select(sourceScale * g.pos_scale_pa.z, g.pos_scale_pa.z, useAbsScale), 0.06);
      let maxR = 3.85 * scale;
      if (dot(rel, rel) > maxR * maxR) {
        continue;
      }
      let wt = extraGalaxies * g.incl_q_kind_wt.w;
      if ((kind & 1) != 0) {
        col += wt * evalEllipticalSource(
          rel,
          scale,
          g.pos_scale_pa.w,
          g.incl_q_kind_wt.x,
          g.tint_temp.w,
          g.incl_q_kind_wt.y
        );
      } else {
        col += wt * evalSpiralGalaxy(
          rel,
          scale,
          g.pos_scale_pa.w,
          g.incl_q_kind_wt.x,
          g.incl_q_kind_wt.y,
          g.tint_temp.xyz,
          g.tint_temp.w
        );
      }
    }
  }

  return col;
}

// ============================================================================
// 3. DEEP-FIELD BACKGROUND STARS & 4K SKY
// ============================================================================

fn evalDeepStars(uvSky: vec2f, starBoost: f32) -> vec3f {
  var col = vec3f(0.0);
  // Two crisp procedural stellar tiers on aspect-correct square tiles with smooth border fade
  for (var layer = 0; layer < 2; layer++) {
    let scale = select(48.0, 108.0, layer == 1);
    let grid = vec2f(uvSky.x * scale * 2.0, uvSky.y * scale);
    let id = floor(grid);
    let f = fract(grid) - vec2f(0.5);
    let rnd = hash22(id + vec2f(f32(layer) * 37.0, 11.3));
    let prob = step(select(0.84, 0.88, layer == 1), rnd.x);
    if (prob > 0.5) {
      let jitter = (rnd - 0.5) * 0.42;
      let d = length(f - jitter);
      let cellFade = smoothstep(0.49, 0.24, max(abs(f.x), abs(f.y)));
      let size = select(0.032, 0.024, layer == 1);
      let core = exp(-(d * d) / (size * size));
      let halo = exp(-d / (size * 2.1)) * 0.22;
      let tempK = mix(2800.0, 16500.0, pow(fract(rnd.y * 13.7), 1.6));
      let lum = pow(fract(rnd.x * 29.3), 2.2) * select(1.6, 1.05, layer == 1);
      col += sampleBlackbody(tempK) * (core + halo) * lum * starBoost * cellFade;
    }
  }
  return col;
}

// ============================================================================
// 4. 3D FOREGROUND CLUSTER GALAXIES & VOLUMETRIC X-RAY ICM HAZE
// ============================================================================

fn evalClusterGalaxies3D(
  ro: vec3f,
  rd: vec3f,
  lensModel: i32,
  thetaE: f32,
  ellip: f32,
  lensAngleRad: f32,
  clusterLight: f32,
  subhaloStrength: f32
) -> vec4f {
  // Returns premultiplied foreground light (rgb) + transmittance alpha (1 - opacity)
  var accumRgb = vec3f(0.0);
  var transm = 1.0;

  if (clusterLight <= 1e-4) {
    return vec4f(accumRgb, transm);
  }

  // Central lens galaxy / compact relativistic star in Point Mass mode
  let tCent = dot(-ro, rd);
  if (tCent > 0.05) {
    let pC = ro + rd * tCent;
    let rC = length(pC);
    if (lensModel == 0) {
      // Point-Mass lens: bright compact relativistic compact core + faint lensing halo
      let rCore = 0.08 * thetaE;
      let starGlow = exp(-(rC * rC) / max(rCore * rCore, 1e-4)) * 2.6
                   + exp(-rC / max(0.18 * thetaE, 0.05)) * 0.35;
      let cCol = sampleBlackbody(8600.0) * starGlow * clusterLight;
      let op = clamp(exp(-(rC * rC) / max(0.03 * thetaE * thetaE, 1e-4)) * 0.72, 0.0, 0.85);
      accumRgb += cCol * transm;
      transm *= (1.0 - op);
    } else {
      let bcgScale = max(0.42 * thetaE, 0.25);
      let bcgMaxR = 3.4 * bcgScale;
      if (dot(pC, pC) < bcgMaxR * bcgMaxR) {
        let cA = cos(lensAngleRad);
        let sA = sin(lensAngleRad);
        let qBcg = clamp(1.0 - ellip * 0.82, 0.38, 1.0);
        let rotXY = vec2f(cA * pC.x + sA * pC.y, (-sA * pC.x + cA * pC.y) / qBcg);
        let rEll = length(vec3f(rotXY.x, rotXY.y, pC.z / 0.75)) / bcgScale;
        if (rEll < 3.4) {
          let fade = smoothstep(3.4, 2.0, rEll);
          let sersic = exp(-3.1 * pow(rEll + 0.04, 0.58)) * fade;
          let core = exp(-rEll * rEll * 22.0) * 1.55 * fade;
          let bcgCol = sampleBlackbody(3650.0) * (sersic * 1.28 + core) * clusterLight;
          let op = clamp(sersic * 0.45 * min(clusterLight, 1.4), 0.0, 0.82);
          accumRgb += bcgCol * transm;
          transm *= (1.0 - op);
        }
      }
    }
  }

  let customCount = u32(max(i32(round(uFieldMeta.extent_counts.z)), 0));
  let luminousCatalogCount = u32(max(i32(round(uFieldMeta.extent_counts.w)), 0));
  let maxSubhaloBuf = arrayLength(&uSubhalos);

  // User-placed interactive mass clumps (warm elliptical halos visible in all lens models)
  if (customCount > 0u) {
    let clumpLightGain = max(clusterLight, 0.65);
    let clumpEnd = min(customCount, maxSubhaloBuf);
    for (var i = 0u; i < clumpEnd; i++) {
      let entry = uSubhalos[i];
      let d0 = entry.pos_bFrac;
      let d1 = entry.shape_meta;
      let gPos = vec3f(d0.x, d0.y, d0.w);
      let tG = dot(gPos - ro, rd);
      if (tG > 0.05) {
        let dVec = (ro + rd * tG) - gPos;
        let clumpScale = max(0.24 * d0.z * thetaE * 3.5, 0.14);
        let maxBound = 3.2 * clumpScale;
        if (dot(dVec, dVec) >= maxBound * maxBound) {
          continue;
        }
        let cG = cos(d1.z);
        let sG = sin(d1.z);
        let qG = clamp(1.0 - d1.y, 0.45, 1.0);
        let rLoc = vec2f(cG * dVec.x + sG * dVec.y, (-sG * dVec.x + cG * dVec.y) / qG);
        let rad = length(vec3f(rLoc.x, rLoc.y, dVec.z * 1.15)) / clumpScale;
        if (rad < 3.2) {
          let mFade = smoothstep(3.2, 1.9, rad);
          let sersic = exp(-3.0 * pow(rad + 0.05, 0.62)) * mFade;
          let core = exp(-rad * rad * 24.0) * 1.65 * mFade;
          let memCol = sampleBlackbody(max(d1.w, 3600.0)) * (sersic * 1.15 + core) * clumpLightGain;
          let op = clamp(sersic * 0.42 * min(clumpLightGain, 1.4), 0.0, 0.74);
          accumRgb += memCol * transm;
          transm *= (1.0 - op);
        }
      }
    }
  }

  // Luminous foreground cluster member galaxies around BCG in NFW Cluster mode
  if (lensModel == 2 && subhaloStrength > 0.05 && clusterLight > 1e-4 && luminousCatalogCount > 0u) {
    let clusterScale = thetaE / 2.85;
    let memGain = clusterLight * smoothstep(0.0, 0.35, subhaloStrength);
    let catEnd = min(customCount + luminousCatalogCount, maxSubhaloBuf);
    for (var i = customCount; i < catEnd; i++) {
      let entry = uSubhalos[i];
      let d0 = entry.pos_bFrac;
      let d1 = entry.shape_meta;
      if (d1.w < 100.0) {
        continue;
      }
      let gPos = vec3f(d0.x, d0.y, d0.w) * clusterScale;
      let tG = dot(gPos - ro, rd);
      if (tG > 0.05) {
        let dVec = (ro + rd * tG) - gPos;
        let sizeScale = max(select(0.14 * thetaE, 0.22 * thetaE, i - customCount < 6u), 0.10);
        let maxBound = 3.2 * sizeScale;
        if (dot(dVec, dVec) >= maxBound * maxBound) {
          continue;
        }
        let cG = cos(d1.z);
        let sG = sin(d1.z);
        let qG = clamp(1.0 - d1.y, 0.45, 1.0);
        let rLoc = vec2f(cG * dVec.x + sG * dVec.y, (-sG * dVec.x + cG * dVec.y) / qG);
        let rad = length(vec3f(rLoc.x, rLoc.y, dVec.z * 1.15)) / sizeScale;
        if (rad < 3.2) {
          let mFade = smoothstep(3.2, 1.9, rad);
          let sersic = exp(-3.0 * pow(rad + 0.05, 0.62)) * mFade;
          let core = exp(-rad * rad * 26.0) * 1.4 * mFade;
          let memCol = sampleBlackbody(d1.w - 250.0) * (sersic * 1.08 + core) * memGain;
          let op = clamp(sersic * 0.40 * min(memGain, 1.4), 0.0, 0.74);
          accumRgb += memCol * transm;
          transm *= (1.0 - op);
        }
      }
    }
  }

  return vec4f(accumRgb, transm);
}

fn integrateIcmVolume(
  ro: vec3f,
  rd: vec3f,
  thetaE: f32,
  icmGlow: f32,
  quality: i32,
  bn: vec4f,
  simTime: f32
) -> vec4f {
  if (icmGlow <= 1e-4) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
  let rVol = max(3.4 * thetaE, 2.5);
  let b = dot(ro, rd);
  let c = dot(ro, ro) - rVol * rVol;
  let disc = b * b - c;
  if (disc <= 0.0) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
  let sq = sqrt(disc);
  let tNear = max(-b - sq, 0.05);
  let tFar = max(-b + sq, tNear);
  if (tFar <= tNear) {
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }

  var steps : i32 = 14;
  if (quality <= 0) {
    steps = 10;
  } else if (quality >= 2) {
    steps = 20;
  }

  let stepLen = (tFar - tNear) / f32(steps);
  var accum = vec3f(0.0);
  var transm : f32 = 1.0;

  let invRVol = 1.0 / rVol;
  let drift = vec3f(simTime * 0.008, -simTime * 0.005, simTime * 0.006);

  for (var i = 0; i < 20; i++) {
    if (i >= steps) {
      break;
    }
    let t = tNear + (f32(i) + bn.x) * stepLen;
    let p = ro + rd * t;
    let uRad = length(p) * invRVol;
    let radialFalloff = exp(-4.4 * uRad * uRad) * (1.0 - smoothstep(0.62, 1.0, uRad));

    if (radialFalloff > 0.004) {
      let nCoord = p * (0.14 / max(thetaE * 0.4, 0.5)) + drift;
      let nSample = textureSampleLevel(uVolumeNoise, sVolume, nCoord, 0.0);
      let filament = mix(nSample.r, nSample.g, 0.45);
      let density = radialFalloff * (0.22 + 0.78 * filament) * icmGlow * 0.015;
      // Chandra X-ray bremsstrahlung sapphire-indigo + cool cyan core
      let xRayCol = mix(vec3f(0.08, 0.22, 0.78), vec3f(0.24, 0.58, 1.05), nSample.b);
      let dTau = density * stepLen;
      accum += xRayCol * dTau * transm;
      transm *= exp(-dTau * 0.20);
    }
  }

  return vec4f(accum, transm);
}

// ============================================================================
// 5. MAIN FRAGMENT SHADER (UNIFORM CONTROL FLOW DERIVATIVES)
// ============================================================================

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let res = u.resolution_time_frame.xy;
  let simTime = u.resolution_time_frame.z;
  let frameIndex = i32(u.resolution_time_frame.w);

  let jitter = u.jitter_fov_prog.xy;
  let fovY = u.jitter_fov_prog.z;

  let ro = u.camPos_unused.xyz;
  let camRight = u.camRight_model.xyz;
  let camUp = u.camUp_thetaE.xyz;
  let camFwd = u.camFwd_ellip.xyz;

  let lensModel = i32(round(u.camRight_model.w));
  let thetaE = max(u.camUp_thetaE.w, 0.25);
  let ellip = clamp(u.camFwd_ellip.w, 0.0, 0.72);

  let extShear = clamp(u.lensShapeParams.x, 0.0, 0.40);
  let lensAngleRad = u.lensShapeParams.y;
  let shearAngleRad = u.lensShapeParams.z;
  let subhaloStrength = clamp(u.lensShapeParams.w, 0.0, 3.0);

  let sourcePos = u.sourceParams.xy;
  let sourceScale = clamp(u.sourceParams.z, 0.12, 2.0);
  let quasarCore = max(u.sourceParams.w, 0.0);

  let showCaustics = u.overlayParams.x;
  let showFermat = u.overlayParams.y;
  let extraGalaxies = max(u.overlayParams.w, 0.0);

  let clusterLight = max(u.clusterOpticsParams.x, 0.0);
  let icmGlow = max(u.clusterOpticsParams.y, 0.0);
  let skyIntensity = max(u.clusterOpticsParams.z, 0.0);
  let skyMode = i32(round(u.clusterOpticsParams.w));

  let skyRot = u.skyQualityParams.xy;
  let quality = i32(round(u.skyQualityParams.z));

  // Primary ray with Halton(2,3) sub-pixel TAA jitter
  let pxCoord = in.pos.xy + jitter;
  let ndc = vec2f(
    (pxCoord.x / max(res.x, 1.0)) * 2.0 - 1.0,
    1.0 - (pxCoord.y / max(res.y, 1.0)) * 2.0
  );
  let aspect = res.x / max(res.y, 1.0);
  let tanHalfFov = tan(0.5 * fovY);
  let rd = normalize(
    camFwd +
    camRight * (ndc.x * aspect * tanHalfFov) +
    camUp * (ndc.y * tanHalfFov)
  );

  // Camera-facing lens plane orthonormal basis aligned cleanly with (1,0,0)/(0,1,0) at front view
  let rLen = max(length(ro), 1e-4);
  let cFwd = ro / rLen;
  let rawRight = cross(vec3f(0.0, 1.0, 0.0), cFwd);
  let cRight = select(vec3f(1.0, 0.0, 0.0), normalize(rawRight), length(rawRight) > 1e-4);
  let cUp = cross(cFwd, cRight);

  // Ray closest-approach impact vector in cluster frame (singularity-free over all 360 deg orbit)
  let tImpact = -dot(ro, rd);
  let pImpact = ro + rd * tImpact;
  let theta = vec2f(dot(pImpact, cRight), dot(pImpact, cUp));

  // Compute-baked thin-lens deflection, potential & magnification Jacobian lookup
  let lf = sampleBakedLensField(theta, lensModel, thetaE, extShear, shearAngleRad);

  let beta = theta - lf.alpha;
  let fermatTau = 0.5 * dot(theta - sourcePos, theta - sourcePos) - lf.psi;

  // Screen-space derivatives computed UNCONDITIONALLY in uniform control flow
  let fwTheta = max(length(fwidth(theta)), 1e-4);
  let fwLambdaT = max(fwidth(lf.lambdaT), 1e-4);
  let fwLambdaR = max(fwidth(lf.lambdaR), 1e-4);
  let tauStep = max(0.14 * thetaE * thetaE, 0.12);
  let tauNorm = fermatTau / tauStep;
  let fwTauNorm = max(fwidth(tauNorm), 1e-4);

  // Lensed background sky direction & seam/pole-safe equirectangular derivatives
  let deflWorld = (cRight * lf.alpha.x + cUp * lf.alpha.y) * 0.022;
  let rdLensed = normalize(rd - deflWorld);
  let dir = normalize(rotateSkyDir(rdLensed, skyRot));
  let azim = select(0.0, atan2(dir.z, dir.x), abs(dir.x) + abs(dir.z) > 1e-6);
  let u1 = azim * INV_TAU + 0.5;
  let vCoord = acos(clamp(dir.y, -1.0, 1.0)) * INV_PI;
  let uv1 = vec2f(u1, vCoord);
  let uv2 = vec2f(fract(u1 + 0.5), vCoord);

  let dx1 = dpdx(uv1);
  let dy1 = dpdy(uv1);
  let dx2 = dpdx(uv2);
  let dy2 = dpdy(uv2);
  var dUVdx = vec2f(select(dx2.x, dx1.x, abs(dx1.x) < abs(dx2.x)), dx1.y);
  var dUVdy = vec2f(select(dy2.x, dy1.x, abs(dy1.x) < abs(dy2.x)), dy1.y);
  dUVdx = clamp(dUVdx, vec2f(-0.2), vec2f(0.2));
  dUVdy = clamp(dUVdy, vec2f(-0.2), vec2f(0.2));
  let sampleUv = vec2f(uv1.x, clamp(uv1.y, 0.002, 0.998));

  // Sample only the active 4K sky texture (uniform skyMode + explicit gradients)
  var skySample: vec3f;
  if (skyMode == 1) {
    skySample = textureSampleGrad(uProcSkyMap, sSky, sampleUv, dUVdx, dUVdy).rgb;
  } else {
    skySample = textureSampleGrad(uSkyMap, sSky, sampleUv, dUVdx, dUVdy).rgb;
  }

  let fieldHalfExt = max(uFieldMeta.extent_counts.x, 1.0);

  let bnCoord = vec2i(in.pos.xy) & vec2i(127);
  let bnRaw = textureLoad(uBlueNoise, bnCoord, 0);
  let fIdx = f32(frameIndex & 1023);
  let bn = fract(bnRaw + fIdx * vec4f(0.75487766, 0.56984029, 0.43015971, 0.61803399));

  // Background radiance: deep-field sky + procedural stars + strongly lensed galaxies
  let stars = evalDeepStars(sampleUv, 0.48 + 0.35 * skyIntensity);
  let galaxies = evalSourcePlane(beta, sourcePos, sourceScale, quasarCore, extraGalaxies);
  var radiance = skySample * skyIntensity * 0.20 + stars + galaxies;

  // Volumetric X-ray ICM halo in front of / around cluster
  let icm = integrateIcmVolume(ro, rd, thetaE, icmGlow, quality, bn, simTime);
  radiance = radiance * icm.w + icm.xyz;

  // Foreground 3D elliptical galaxies (BCG + catalog subhalos + placed mass clumps)
  let fg = evalClusterGalaxies3D(
    ro, rd, lensModel, thetaE, ellip, lensAngleRad, clusterLight, subhaloStrength
  );
  radiance = radiance * fg.w + fg.xyz;

  // Scientific Overlay 1: Critical Curves (cyan tan / amber rad) & Compute-Splatted Source Caustics (rose)
  if (showCaustics > 0.5) {
    let tanCritDist = abs(lf.lambdaT) / fwLambdaT;
    let tanCritMask = 1.0 - smoothstep(0.55, 1.55, tanCritDist);
    radiance = mix(radiance, vec3f(0.24, 0.88, 1.45), tanCritMask * 0.88);

    if (lensModel != 0) {
      let radCritDist = abs(lf.lambdaR) / fwLambdaR;
      let radCritMask = (1.0 - smoothstep(0.55, 1.55, radCritDist)) * smoothstep(0.05 * thetaE, 0.14 * thetaE, length(theta));
      radiance = mix(radiance, vec3f(1.25, 0.72, 0.22), radCritMask * 0.78);
    }

    if (abs(theta.x) < fieldHalfExt * 0.96 && abs(theta.y) < fieldHalfExt * 0.96) {
      let cauUv = clamp(theta / (2.0 * fieldHalfExt) + vec2f(0.5), vec2f(0.001), vec2f(0.999));
      let cauSample = textureSampleLevel(uCausticMap, sLut, cauUv, 0.0);
      let tanCauMask = clamp(cauSample.r * 1.15, 0.0, 1.0);
      radiance = mix(radiance, vec3f(1.45, 0.34, 0.86), tanCauMask * 0.92);

      if (lensModel != 0) {
        let radCauMask = clamp(cauSample.g * 1.15, 0.0, 1.0);
        radiance = mix(radiance, vec3f(1.15, 0.55, 0.24), radCauMask * 0.68);
      }
    }

    // Draggable source-plane marker reticle at (sourceX, sourceY)
    let dSrcPx = length(theta - sourcePos) / fwTheta;
    let ringPx = abs(dSrcPx - 9.0);
    let srcMarker = (1.0 - smoothstep(0.5, 1.5, ringPx)) + (1.0 - smoothstep(1.2, 2.5, dSrcPx)) * 0.65;
    radiance = mix(radiance, vec3f(1.55, 0.88, 1.25), clamp(srcMarker, 0.0, 1.0) * 0.85);
  }

  // Scientific Overlay 2: Fermat Arrival-Time Iso-Contours tau(theta; beta)
  if (showFermat > 0.5) {
    let contourDist = abs(fract(tauNorm - 0.5) - 0.5) / fwTauNorm;
    let fermatLine = 1.0 - smoothstep(0.50, 1.45, contourDist);
    radiance = mix(radiance, vec3f(1.28, 0.98, 0.48), fermatLine * 0.68);

    // Subtle highlight on stationary image loci |beta - beta_s| ~ 0
    let gradErr = length(beta - sourcePos) / max(thetaE, 0.25);
    let statGlow = exp(-(gradErr * gradErr) / 0.00055);
    radiance += vec3f(0.42, 0.92, 0.85) * statGlow * 0.55;
  }

  if (uProbeReq.z > 0.5 &&
      abs(floor(in.pos.x) - uProbeReq.x) < 0.5 &&
      abs(floor(in.pos.y) - uProbeReq.y) < 0.5) {
    let muSigned = 1.0 / select(lf.detA, 1e-4, abs(lf.detA) < 1e-4);
    let muMag = min(abs(muSigned), 999.9);
    let alphaMag = length(lf.alpha);
    let nearCrit = abs(lf.lambdaT) < 0.12 || abs(lf.lambdaR) < 0.12;
    let isArc = length(galaxies) > 0.05 || muMag > 3.0 || nearCrit;
    let isHalo = length(theta) < 1.8 * thetaE || lf.kappa > 0.08;
    let hitCode = select(select(0.0, 2.0, isHalo), 1.0, isArc);
    uProbeOut.metrics0 = vec4f(lf.kappa, lf.gamma, muMag, alphaMag);
    uProbeOut.metrics1 = vec4f(beta.x, beta.y, thetaE, lf.detA);
    uProbeOut.world_hit = vec4f(theta.x, theta.y, fermatTau, hitCode);
    uProbeOut.probe_meta = vec4f(floor(in.pos.x), floor(in.pos.y), 1.0, uProbeReq.w);
  }

  return vec4f(sanitizeHdr(radiance), 1.0);
}
