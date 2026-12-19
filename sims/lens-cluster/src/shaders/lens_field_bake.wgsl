struct LensBakeUniforms {
  grid_model_thetaE : vec4<f32>, // (fieldSize, fieldHalfExtent, float(lensModel), thetaE)
  shape_params      : vec4<f32>, // (ellip, extShear, lensAngleRad, shearAngleRad)
  subhalo_counts    : vec4<f32>, // (subhaloStrength, customCount, catalogCount, 0.0)
  camRight_pad      : vec4<f32>, // (cRight.x, cRight.y, cRight.z, 0.0)
  camUp_pad         : vec4<f32>, // (cUp.x, cUp.y, cUp.z, 0.0)
};

struct SubhaloEntry {
  pos_bFrac  : vec4<f32>, // (x, y, bFrac, z)
  shape_meta : vec4<f32>, // (coreFrac, ellip, angleRad, tempK)
};

@group(0) @binding(0) var<uniform> b: LensBakeUniforms;
@group(0) @binding(1) var<storage, read> bSubhalos: array<SubhaloEntry>;
@group(0) @binding(2) var outFieldMap: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var outAuxMap: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var inFieldMap: texture_2d<f32>;
@group(0) @binding(5) var inAuxMap: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> causticAccum: array<atomic<u32>>;
@group(0) @binding(7) var outCausticMap: texture_storage_2d<rgba16float, write>;

const POINT_SOFT   : f32 = 0.015;
const SIE_CORE     : f32 = 0.035;
const NFW_CORE     : f32 = 0.04;
const NFW_RS_RATIO : f32 = 2.6;
const NFW_FOUR_KS  : f32 = 1.5588027; // Exact xE / (NFW_RS_RATIO * g(xE)) for NFW_RS_RATIO = 2.6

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

struct LensAcc {
  psi: f32,
  alpha: vec2f,
  psiXX: f32,
  psiYY: f32,
  psiXY: f32,
};

fn addSoftenedSie(acc: ptr<function, LensAcc>, tx: f32, ty: f32, bScale: f32, q: f32, s: f32, angleRad: f32) {
  let c = cos(angleRad);
  let si = sin(angleRad);
  let xp = c * tx + si * ty;
  let yp = -si * tx + c * ty;

  let qClamped = clamp(q, 0.25, 1.0);
  let q2 = qClamped * qClamped;
  let qp2 = 1.0 - q2;
  let psiK = sqrt(q2 * (s * s + xp * xp) + yp * yp + 1e-8);

  var axp : f32;
  var ayp : f32;
  var dPsi : f32;
  var pxxp : f32;
  var pyyp : f32;
  var pxyp : f32;

  if (qp2 < 1e-5) {
    let denom = max(psiK + s, 1e-6);
    let invD = 1.0 / denom;
    let invPsi = 1.0 / max(psiK, 1e-6);
    axp = bScale * xp * invD;
    ayp = bScale * yp * invD;
    dPsi = bScale * (psiK - s - s * log(0.5 * denom / max(s, 1e-5)));
    pxxp = bScale * invD * (1.0 - xp * xp * invPsi * invD);
    pyyp = bScale * invD * (1.0 - yp * yp * invPsi * invD);
    pxyp = -bScale * xp * yp * invPsi * invD * invD;
  } else {
    let qp = sqrt(qp2);
    let ps = max(psiK + s, 1e-6);
    let pqs = max(psiK + q2 * s, 1e-6);
    let bSqrtQ = bScale * sqrt(qClamped);
    axp = (bSqrtQ / qp) * atan((qp * xp) / ps);
    let arg = clamp((qp * yp) / pqs, -0.99995, 0.99995);
    ayp = (bSqrtQ / qp) * 0.5 * log((1.0 + arg) / (1.0 - arg));

    let dK = max(xp * xp + yp * yp + (1.0 + q2) * s * s + 2.0 * s * psiK, 1e-7);
    let invPsiDk = 1.0 / max(psiK * dK, 1e-8);
    let refDk = max((1.0 + q2) * s * s + 2.0 * s * qClamped * s, 1e-8);
    dPsi = xp * axp + yp * ayp - 0.5 * bSqrtQ * s * log(max(dK / refDk, 1e-8));

    pxxp = bSqrtQ * (q2 * s * s + yp * yp + s * psiK) * invPsiDk;
    pyyp = bSqrtQ * (xp * xp + s * s + s * psiK) * invPsiDk;
    pxyp = -bSqrtQ * xp * yp * invPsiDk;
  }

  (*acc).psi += dPsi;
  (*acc).alpha.x += c * axp - si * ayp;
  (*acc).alpha.y += si * axp + c * ayp;

  let c2 = c * c;
  let s2 = si * si;
  let cs = c * si;
  (*acc).psiXX += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
  (*acc).psiYY += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
  (*acc).psiXY += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
}

struct PrecompSubhalo {
  pos_b_s      : vec4f, // (sx0, sy0, bScale, s)
  trig_q_qp    : vec4f, // (c, si, qClamped, qp)
  coeff_rCut2  : vec4f, // (bSqrtQ, bSqrtQOverQp, refDk, farCut2)
  rotMat       : vec4f, // (c2, s2, cs, q2)
};

var<workgroup> wgSubhalos: array<PrecompSubhalo, 64>;

fn buildPrecompSubhalo(
  entry: SubhaloEntry,
  posScale: f32,
  bMul: f32,
  sMul: f32,
  cRight: vec3f,
  cUp: vec3f,
  allowFarCutoff: bool
) -> PrecompSubhalo {
  let d0 = entry.pos_bFrac;
  let d1 = entry.shape_meta;
  let gPos = vec3f(d0.x, d0.y, d0.w) * posScale;
  let sx0 = dot(gPos, cRight);
  let sy0 = dot(gPos, cUp);
  let bScale = d0.z * bMul;
  let s = d1.x * sMul;
  let qClamped = clamp(1.0 - d1.y, 0.45, 1.0);
  let q2 = qClamped * qClamped;
  let qp2 = 1.0 - q2;
  let qp = select(sqrt(max(qp2, 0.0)), 0.0, qp2 < 1e-5);
  let bSqrtQ = bScale * sqrt(qClamped);
  let bSqrtQOverQp = select(bSqrtQ / max(qp, 1e-6), 0.0, qp == 0.0);
  let c = cos(d1.z);
  let si = sin(d1.z);
  let refDk = max((1.0 + q2 + 2.0 * qClamped) * s * s, 1e-8);
  let rCut = 6.0 * max(bScale, s);
  let farCut2 = select(1e20, rCut * rCut, allowFarCutoff && bScale < 0.08 * sMul);
  return PrecompSubhalo(
    vec4f(sx0, sy0, bScale, s),
    vec4f(c, si, qClamped, qp),
    vec4f(bSqrtQ, bSqrtQOverQp, refDk, farCut2),
    vec4f(c * c, si * si, c * si, q2)
  );
}

fn addSoftenedSiePrecomp(acc: ptr<function, LensAcc>, tx: f32, ty: f32, sh: PrecompSubhalo) {
  let bScale = sh.pos_b_s.z;
  if (bScale <= 1e-7) {
    return;
  }
  let s = sh.pos_b_s.w;
  let r2 = tx * tx + ty * ty;

  // Far-field isothermal monopole cutoff for small subhalos (skips atan + 2*log)
  if (r2 > sh.coeff_rCut2.w) {
    let r = sqrt(r2 + s * s);
    let denom = r + s;
    let invD = 1.0 / denom;
    let invR = 1.0 / r;
    let bInvD = bScale * invD;
    let k = bInvD * invR * invD;
    (*acc).psi += bScale * (r - s);
    (*acc).alpha.x += bInvD * tx;
    (*acc).alpha.y += bInvD * ty;
    (*acc).psiXX += bInvD - k * tx * tx;
    (*acc).psiYY += bInvD - k * ty * ty;
    (*acc).psiXY += -k * tx * ty;
    return;
  }

  let c = sh.trig_q_qp.x;
  let si = sh.trig_q_qp.y;
  let qp = sh.trig_q_qp.w;
  let q2 = sh.rotMat.w;

  let xp = c * tx + si * ty;
  let yp = -si * tx + c * ty;
  let s2Val = s * s;
  let psiK = sqrt(q2 * (s2Val + xp * xp) + yp * yp + 1e-8);

  var axp : f32;
  var ayp : f32;
  var dPsi : f32;
  var pxxp : f32;
  var pyyp : f32;
  var pxyp : f32;

  if (qp == 0.0) {
    let denom = max(psiK + s, 1e-6);
    let invD = 1.0 / denom;
    let invPsi = 1.0 / max(psiK, 1e-6);
    axp = bScale * xp * invD;
    ayp = bScale * yp * invD;
    dPsi = bScale * (psiK - s - s * log(0.5 * denom / max(s, 1e-5)));
    pxxp = bScale * invD * (1.0 - xp * xp * invPsi * invD);
    pyyp = bScale * invD * (1.0 - yp * yp * invPsi * invD);
    pxyp = -bScale * xp * yp * invPsi * invD * invD;
  } else {
    let ps = max(psiK + s, 1e-6);
    let pqs = max(psiK + q2 * s, 1e-6);
    let bSqrtQ = sh.coeff_rCut2.x;
    let bSqrtQOverQp = sh.coeff_rCut2.y;
    axp = bSqrtQOverQp * atan((qp * xp) / ps);
    let arg = clamp((qp * yp) / pqs, -0.99995, 0.99995);
    ayp = bSqrtQOverQp * 0.5 * log((1.0 + arg) / (1.0 - arg));

    let dK = max(xp * xp + yp * yp + (1.0 + q2) * s2Val + 2.0 * s * psiK, 1e-7);
    let invPsiDk = 1.0 / max(psiK * dK, 1e-8);
    dPsi = xp * axp + yp * ayp - 0.5 * bSqrtQ * s * log(max(dK / sh.coeff_rCut2.z, 1e-8));

    pxxp = bSqrtQ * (q2 * s2Val + yp * yp + s * psiK) * invPsiDk;
    pyyp = bSqrtQ * (xp * xp + s2Val + s * psiK) * invPsiDk;
    pxyp = -bSqrtQ * xp * yp * invPsiDk;
  }

  (*acc).psi += dPsi;
  (*acc).alpha.x += c * axp - si * ayp;
  (*acc).alpha.y += si * axp + c * ayp;

  let c2 = sh.rotMat.x;
  let s2 = sh.rotMat.y;
  let cs = sh.rotMat.z;
  (*acc).psiXX += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
  (*acc).psiYY += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
  (*acc).psiXY += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_field(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32
) {
  let gridSize = u32(round(b.grid_model_thetaE.x));
  let inBounds = gid.x < gridSize && gid.y < gridSize;

  let fSize = f32(gridSize);
  let halfExt = max(b.grid_model_thetaE.y, 1.0);
  let lensModel = i32(round(b.grid_model_thetaE.z));
  let thetaE = max(b.grid_model_thetaE.w, 0.25);

  let ellip = clamp(b.shape_params.x, 0.0, 0.72);
  let extShear = clamp(b.shape_params.y, 0.0, 0.40);
  let lensAngleRad = b.shape_params.z;
  let shearAngleRad = b.shape_params.w;

  let subhaloStrength = clamp(b.subhalo_counts.x, 0.0, 3.0);
  let customCount = u32(max(i32(round(b.subhalo_counts.y)), 0));
  let catalogCount = u32(max(i32(round(b.subhalo_counts.z)), 0));

  let cRight = b.camRight_pad.xyz;
  let cUp = b.camUp_pad.xyz;

  let uv = (vec2f(f32(gid.x), f32(gid.y)) + 0.5) / fSize;
  let theta = (uv * 2.0 - 1.0) * halfExt;
  let tx = theta.x;
  let ty = theta.y;

  var acc: LensAcc;
  acc.psi = 0.0;
  acc.alpha = vec2f(0.0);
  acc.psiXX = 0.0;
  acc.psiYY = 0.0;
  acc.psiXY = 0.0;

  if (lensModel == 0) {
    if (inBounds) {
      let eps = POINT_SOFT * thetaE;
      let r2 = tx * tx + ty * ty + eps * eps;
      let te2 = thetaE * thetaE;
      let invR2 = 1.0 / r2;
      let invR4 = invR2 * invR2;

      acc.psi += 0.5 * te2 * log(r2 / max(eps * eps, 1e-8));
      acc.alpha += te2 * vec2f(tx, ty) * invR2;
      acc.psiXX += te2 * (r2 - 2.0 * tx * tx) * invR4;
      acc.psiYY += te2 * (r2 - 2.0 * ty * ty) * invR4;
      acc.psiXY += -2.0 * te2 * tx * ty * invR4;
    }
  } else if (lensModel == 1) {
    if (inBounds) {
      let q = clamp(1.0 - ellip, 0.25, 1.0);
      let s = SIE_CORE * thetaE;
      addSoftenedSie(&acc, tx, ty, thetaE, q, s, lensAngleRad);
    }
  } else {
    if (inBounds) {
      let c = cos(lensAngleRad);
      let si = sin(lensAngleRad);
      let xp = c * tx + si * ty;
      let yp = -si * tx + c * ty;

      let q = clamp(1.0 - ellip, 0.30, 1.0);
      let q2 = q * q;
      let q4 = q2 * q2;
      let rs = NFW_RS_RATIO * thetaE;
      let core = NFW_CORE * thetaE;
      let fourKs = NFW_FOUR_KS;

      let R2 = q2 * xp * xp + yp * yp + core * core;
      let R = sqrt(R2);
      let uCoord = R / rs;
      let nfw = evalNfwFunctions(uCoord);

      let psiNorm = 0.5 * fourKs * rs * rs;
      let a1 = fourKs * (nfw.g / (uCoord * uCoord));
      let kappaRad = 0.5 * fourKs * nfw.F;
      let a2 = (2.0 * (kappaRad - a1)) / max(R2, 1e-7);

      acc.psi += psiNorm * nfw.hPsi;
      let axp = a1 * q2 * xp;
      let ayp = a1 * yp;
      acc.alpha.x += c * axp - si * ayp;
      acc.alpha.y += si * axp + c * ayp;

      let pxxp = q2 * a1 + q4 * xp * xp * a2;
      let pyyp = a1 + yp * yp * a2;
      let pxyp = q2 * xp * yp * a2;

      let c2 = c * c;
      let s2 = si * si;
      let cs = c * si;
      acc.psiXX += c2 * pxxp - 2.0 * cs * pxyp + s2 * pyyp;
      acc.psiYY += s2 * pxxp + 2.0 * cs * pxyp + c2 * pyyp;
      acc.psiXY += cs * (pxxp - pyyp) + (c2 - s2) * pxyp;
    }

    if (subhaloStrength > 1e-4 && catalogCount > 0u) {
      let clusterScale = thetaE / 2.85;
      let bMul = thetaE * subhaloStrength;
      let totalLimit = min(customCount + catalogCount, arrayLength(&bSubhalos));
      var base = customCount;
      loop {
        if (base >= totalLimit) {
          break;
        }
        let tileCount = min(64u, totalLimit - base);
        if (lid < tileCount) {
          wgSubhalos[lid] = buildPrecompSubhalo(
            bSubhalos[base + lid],
            clusterScale,
            bMul,
            thetaE,
            cRight,
            cUp,
            true
          );
        }
        workgroupBarrier();
        if (inBounds) {
          for (var j = 0u; j < tileCount; j++) {
            let sh = wgSubhalos[j];
            addSoftenedSiePrecomp(&acc, tx - sh.pos_b_s.x, ty - sh.pos_b_s.y, sh);
          }
        }
        workgroupBarrier();
        base += 64u;
      }
    }
  }

  // User-placed interactive mass clumps (active across all lens models)
  if (customCount > 0u) {
    let clumpLimit = min(customCount, arrayLength(&bSubhalos));
    let tileCount = min(64u, clumpLimit);
    if (lid < tileCount) {
      wgSubhalos[lid] = buildPrecompSubhalo(
        bSubhalos[lid],
        1.0,
        thetaE,
        thetaE,
        cRight,
        cUp,
        false
      );
    }
    workgroupBarrier();
    if (inBounds) {
      for (var j = 0u; j < tileCount; j++) {
        let sh = wgSubhalos[j];
        addSoftenedSiePrecomp(&acc, tx - sh.pos_b_s.x, ty - sh.pos_b_s.y, sh);
      }
    }
  }

  if (!inBounds) {
    return;
  }

  if (extShear > 1e-5) {
    let g1 = extShear * cos(2.0 * shearAngleRad);
    let g2 = extShear * sin(2.0 * shearAngleRad);
    acc.psi += 0.5 * (g1 * (tx * tx - ty * ty) + 2.0 * g2 * tx * ty);
    acc.alpha.x += g1 * tx + g2 * ty;
    acc.alpha.y += g2 * tx - g1 * ty;
    acc.psiXX += g1;
    acc.psiYY -= g1;
    acc.psiXY += g2;
  }

  let kappa = 0.5 * (acc.psiXX + acc.psiYY);
  let g1Total = 0.5 * (acc.psiXX - acc.psiYY);
  let g2Total = acc.psiXY;
  let gamma = sqrt(g1Total * g1Total + g2Total * g2Total);
  let a11 = 1.0 - acc.psiXX;
  let a22 = 1.0 - acc.psiYY;
  let a12 = -acc.psiXY;
  let detA = a11 * a22 - a12 * a12;
  let lambdaT = 1.0 - kappa - gamma;
  let lambdaR = 1.0 - kappa + gamma;

  textureStore(outFieldMap, vec2i(gid.xy), vec4f(acc.alpha.x, acc.alpha.y, kappa, gamma));
  textureStore(outAuxMap, vec2i(gid.xy), vec4f(acc.psi, lambdaT, lambdaR, detA));
}

fn splatCausticSegment(
  p0: vec2f,
  p1: vec2f,
  halfExt: f32,
  gridSizeU: u32,
  channel: u32
) {
  let fSize = f32(gridSizeU);
  let pix0 = (p0 / (2.0 * halfExt) + 0.5) * fSize - 0.5;
  let pix1 = (p1 / (2.0 * halfExt) + 0.5) * fSize - 0.5;
  let delta = pix1 - pix0;
  let segLen = length(delta);
  if (segLen > fSize * 0.35) {
    return;
  }

  // Tight DDA line deposit (1 atomic/step; cs_resolve_caustics applies the 3x3 smoothing kernel)
  let maxAxis = max(abs(delta.x), abs(delta.y));
  let steps = clamp(i32(ceil(maxAxis * 1.25)), 1, 32);
  let stepWeight = max(segLen / f32(steps), 0.45);
  let iw = u32(clamp(stepWeight * 512.0, 1.0, 4096.0));
  let maxCoord = i32(gridSizeU) - 1;
  let invSteps = 1.0 / f32(steps);

  for (var s = 0; s < steps; s++) {
    let t = (f32(s) + 0.5) * invSteps;
    let px = pix0 + delta * t;
    let cx = i32(round(px.x));
    let cy = i32(round(px.y));
    if (cx >= 0 && cx <= maxCoord && cy >= 0 && cy <= maxCoord) {
      let bufIdx = (u32(cy) * gridSizeU + u32(cx)) * 2u + channel;
      atomicAdd(&causticAccum[bufIdx], iw);
    }
  }
}

fn traceCellCaustic(
  l00: f32, l10: f32, l01: f32, l11: f32,
  b00: vec2f, b10: vec2f, b01: vec2f, b11: vec2f,
  halfExt: f32,
  gridSizeU: u32,
  channel: u32
) {
  let maxAbs = max(max(abs(l00), abs(l10)), max(abs(l01), abs(l11)));
  if (maxAbs > 8.0) {
    return;
  }

  var pts = array<vec2f, 4>(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0));
  var nCross = 0i;

  if ((l00 <= 0.0 && l10 > 0.0) || (l00 > 0.0 && l10 <= 0.0)) {
    let t = clamp(-l00 / (l10 - l00), 0.0, 1.0);
    pts[nCross] = mix(b00, b10, t);
    nCross++;
  }
  if ((l10 <= 0.0 && l11 > 0.0) || (l10 > 0.0 && l11 <= 0.0)) {
    let t = clamp(-l10 / (l11 - l10), 0.0, 1.0);
    pts[nCross] = mix(b10, b11, t);
    nCross++;
  }
  if ((l01 <= 0.0 && l11 > 0.0) || (l01 > 0.0 && l11 <= 0.0)) {
    let t = clamp(-l01 / (l11 - l01), 0.0, 1.0);
    pts[nCross] = mix(b01, b11, t);
    nCross++;
  }
  if ((l00 <= 0.0 && l01 > 0.0) || (l00 > 0.0 && l01 <= 0.0)) {
    let t = clamp(-l00 / (l01 - l00), 0.0, 1.0);
    pts[nCross] = mix(b00, b01, t);
    nCross++;
  }

  if (nCross >= 2) {
    splatCausticSegment(pts[0], pts[1], halfExt, gridSizeU, channel);
    if (nCross == 4) {
      splatCausticSegment(pts[2], pts[3], halfExt, gridSizeU, channel);
    }
  }
}

@compute @workgroup_size(8, 8, 1)
fn cs_splat_caustics(@builtin(global_invocation_id) gid: vec3u) {
  let gridSizeU = u32(round(b.grid_model_thetaE.x));
  if (gid.x + 1u >= gridSizeU || gid.y + 1u >= gridSizeU) {
    return;
  }

  let fSize = f32(gridSizeU);
  let halfExt = max(b.grid_model_thetaE.y, 1.0);
  let lensModel = i32(round(b.grid_model_thetaE.z));
  let thetaE = max(b.grid_model_thetaE.w, 0.25);

  let c00 = vec2i(i32(gid.x), i32(gid.y));
  let c10 = c00 + vec2i(1, 0);
  let c01 = c00 + vec2i(0, 1);
  let c11 = c00 + vec2i(1, 1);

  let f00 = textureLoad(inFieldMap, c00, 0);
  let f10 = textureLoad(inFieldMap, c10, 0);
  let f01 = textureLoad(inFieldMap, c01, 0);
  let f11 = textureLoad(inFieldMap, c11, 0);

  let a00 = textureLoad(inAuxMap, c00, 0);
  let a10 = textureLoad(inAuxMap, c10, 0);
  let a01 = textureLoad(inAuxMap, c01, 0);
  let a11 = textureLoad(inAuxMap, c11, 0);

  let cellStep = (2.0 * halfExt) / fSize;
  let t00 = ((vec2f(f32(c00.x), f32(c00.y)) + 0.5) / fSize * 2.0 - 1.0) * halfExt;
  let t10 = t00 + vec2f(cellStep, 0.0);
  let t01 = t00 + vec2f(0.0, cellStep);
  let t11 = t00 + vec2f(cellStep, cellStep);

  let b00 = t00 - f00.xy;
  let b10 = t10 - f10.xy;
  let b01 = t01 - f01.xy;
  let b11 = t11 - f11.xy;

  // Tangential critical curve (lambdaT = 0) -> tangential caustic (channel 0)
  traceCellCaustic(
    a00.y, a10.y, a01.y, a11.y,
    b00, b10, b01, b11,
    halfExt, gridSizeU, 0u
  );

  // Radial critical curve (lambdaR = 0) -> radial caustic (channel 1)
  let tCenter = t00 + vec2f(0.5 * cellStep);
  if (lensModel != 0 && length(tCenter) > 0.055 * thetaE) {
    traceCellCaustic(
      a00.z, a10.z, a01.z, a11.z,
      b00, b10, b01, b11,
      halfExt, gridSizeU, 1u
    );
  }
}

@compute @workgroup_size(8, 8, 1)
fn cs_resolve_caustics(@builtin(global_invocation_id) gid: vec3u) {
  let gridSizeU = u32(round(b.grid_model_thetaE.x));
  if (gid.x >= gridSizeU || gid.y >= gridSizeU) {
    return;
  }

  let maxC = i32(gridSizeU) - 1;
  var sumTan = 0.0;
  var sumRad = 0.0;
  var wSum = 0.0;

  for (var dy = -1; dy <= 1; dy++) {
    let y = clamp(i32(gid.y) + dy, 0, maxC);
    for (var dx = -1; dx <= 1; dx++) {
      let x = clamp(i32(gid.x) + dx, 0, maxC);
      let k = select(select(0.55, 0.75, dx == 0 || dy == 0), 1.0, dx == 0 && dy == 0);
      let base = (u32(y) * gridSizeU + u32(x)) * 2u;
      sumTan += (f32(atomicLoad(&causticAccum[base])) / 256.0) * k;
      sumRad += (f32(atomicLoad(&causticAccum[base + 1u])) / 256.0) * k;
      wSum += k;
    }
  }

  let tanAvg = sumTan / max(wSum, 1.0);
  let radAvg = sumRad / max(wSum, 1.0);
  let tanVal = 1.0 - exp(-tanAvg * 1.45);
  let radVal = 1.0 - exp(-radAvg * 1.45);

  textureStore(outCausticMap, vec2i(gid.xy), vec4f(tanVal, radVal, 0.0, 1.0));
}
