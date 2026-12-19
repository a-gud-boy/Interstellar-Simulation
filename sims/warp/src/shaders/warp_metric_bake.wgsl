// Compute pre-pass: bakes 3D ADM warp shift vector beta(x,y,z), effective radius r_eff,
// Eulerian energy density T_00 = (K^2 - K_ij K^ij)/(16*pi), and York expansion theta = -div(beta)
// into co-moving 96x96x96 rgba16float 3D textures.

struct WarpBakeParams {
  gridExtent_R_sigma_vs : vec4<f32>, // (gridExtent, R, sigma, v_s)
  meta_metric_pad       : vec4<f32>, // (float(gridSize), float(metricType), 0.0, 0.0)
};

@group(0) @binding(0) var<uniform> params : WarpBakeParams;
@group(0) @binding(1) var uOutShift  : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var uOutEnergy : texture_storage_3d<rgba16float, write>;

const PI : f32 = 3.14159265359;

fn safeTanh(x: f32) -> f32 {
  return tanh(clamp(x, -15.0, 15.0));
}

struct ShapeVals {
  f       : f32,
  df      : f32,
  d2f     : f32,
  dfOverR : f32,
};

fn evalTopHatShape(r: f32, R: f32, sigma: f32) -> ShapeVals {
  let sigmaR = sigma * R;
  let tanhSR = max(safeTanh(sigmaR), 1e-5);
  let sech2SR = max(1.0 - tanhSR * tanhSR, 0.0);
  let invDenom2 = 1.0 / max(2.0 * tanhSR, 1e-5);
  let sigmaInvD2 = sigma * invDenom2;
  let sigma2 = sigma * sigma;
  let sigma2InvD1 = sigma2 / max(tanhSR, 1e-5);
  let dfOverR0 = -2.0 * sigma2 * sech2SR;

  let a = sigma * (r + R);
  let b = sigma * (r - R);
  let ta = safeTanh(a);
  let tb = safeTanh(b);
  let sa = max(1.0 - ta * ta, 0.0);
  let sb = max(1.0 - tb * tb, 0.0);

  var s: ShapeVals;
  s.f = (ta - tb) * invDenom2;
  s.df = sigmaInvD2 * (sa - sb);
  s.d2f = sigma2InvD1 * (-sa * ta + sb * tb);
  s.dfOverR = select(s.df / max(r, 1e-6), dfOverR0, r < 1e-3);
  return s;
}

// Twin asymmetric multi-bubble shift vector beta(pos) in co-moving bubble frame:
// couples a compressed leading bow soliton (z > 0) with a slightly wider trailing wake
// soliton (z < 0) and helical toroidal recirculation, creating asymmetric positive/negative
// T_00 lobes impossible to express with a single-center analytical formula.
fn evalTwinBeta(pos: vec3<f32>, R: f32, sigma: f32, v_s: f32, extent: f32) -> vec4<f32> {
  let rBowOrigin = vec3<f32>(0.18 * R, 0.05 * R, 0.56 * R);
  let rSternOrigin = vec3<f32>(-0.14 * R, -0.04 * R, -0.66 * R);

  let pBow = pos - rBowOrigin;
  let pStern = pos - rSternOrigin;

  // Slightly prolate bow cell, slightly oblate stern cell
  let dBow = length(vec3<f32>(pBow.x * 1.15, pBow.y * 1.15, pBow.z * 0.92));
  let dStern = length(vec3<f32>(pStern.x * 0.92, pStern.y * 0.92, pStern.z * 1.08));

  let shBow = evalTopHatShape(dBow, 0.68 * R, sigma * 1.15);
  let shStern = evalTopHatShape(dStern, 0.78 * R, sigma * 0.95);

  let wBow = 0.62 * (1.0 - shBow.f);
  let wStern = 0.56 * (1.0 - shStern.f);
  let combined = clamp(wBow + wStern - 0.18 * wBow * wStern, 0.0, 1.15);
  let twinFar = 0.62 + 0.56 - 0.18 * 0.62 * 0.56;

  // Asymmetric dipole diversion around bow (+outward) and stern (-inward) with mild off-axis shear
  let invDB = 1.0 / max(dBow, 0.12 * R);
  let invDS = 1.0 / max(dStern, 0.12 * R);
  let divBow = -0.24 * v_s * shBow.df * invDB;
  let divStern = 0.18 * v_s * shStern.df * invDS;
  let azMix = 0.06 * v_s * (shBow.df - shStern.df);

  let maxCoord = max(abs(pos.x), max(abs(pos.y), abs(pos.z)));
  let boxAtten = 1.0 - smoothstep(0.92 * extent, 0.99 * extent, maxCoord);
  let bx = ((divBow + divStern) * pos.x - azMix * pos.y) * boxAtten;
  let by = ((divBow + divStern) * pos.y + azMix * pos.x) * boxAtten;
  let bz = v_s * (combined / twinFar - 1.0) * boxAtten;
  let rEff = min(dBow * (1.0 / 0.68), dStern * (1.0 / 0.78));
  return vec4<f32>(bx, by, bz, rEff);
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(uOutShift);
  if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) {
    return;
  }

  let extent = max(params.gridExtent_R_sigma_vs.x, 2.0);
  let R = max(params.gridExtent_R_sigma_vs.y, 0.5);
  let sigma = max(params.gridExtent_R_sigma_vs.z, 0.3);
  let v_s = max(params.gridExtent_R_sigma_vs.w, 0.0);
  let metricType = clamp(i32(round(params.meta_metric_pad.y)), 0, 3);

  let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / vec3<f32>(dims);
  let pos = (uvw * 2.0 - vec3<f32>(1.0)) * extent;

  let r2 = dot(pos, pos);
  let r = sqrt(r2);

  // Smooth taper of residual near outer box rim [0.96*E .. 0.995*E] for analytic metrics
  // (Twin applies boxAtten inside evalTwinBeta before FD so derivatives match stored beta)
  let maxCoord = max(abs(pos.x), max(abs(pos.y), abs(pos.z)));
  let analyticAtten = 1.0 - smoothstep(0.96 * extent, 0.995 * extent, maxCoord);

  var beta = vec3<f32>(0.0);
  var dBdx = vec3<f32>(0.0);
  var dBdy = vec3<f32>(0.0);
  var dBdz = vec3<f32>(0.0);
  var theta = 0.0;
  var t00 = 0.0;
  var rEff = r;
  var kSqSum = 0.0;

  if (metricType == 0) {
    let sh = evalTopHatShape(r, R, sigma);
    beta = vec3<f32>(0.0, 0.0, -v_s * sh.f);
    dBdx = vec3<f32>(0.0, 0.0, -v_s * sh.dfOverR * pos.x);
    dBdy = vec3<f32>(0.0, 0.0, -v_s * sh.dfOverR * pos.y);
    dBdz = vec3<f32>(0.0, 0.0, -v_s * sh.dfOverR * pos.z);
    theta = -dBdz.z;
    t00 = -(dBdx.z * dBdx.z + dBdy.z * dBdy.z) / (32.0 * PI);
    kSqSum = 0.5 * (dBdx.z * dBdx.z + dBdy.z * dBdy.z) + dBdz.z * dBdz.z;
    rEff = r;
  } else if (metricType == 1) {
    let sh = evalTopHatShape(r, R, sigma);
    let h = sh.dfOverR;
    let sR = sigma * R;
    let tanhSR = max(safeTanh(sR), 1e-5);
    let sech2SR = max(1.0 - tanhSR * tanhSR, 0.0);
    let sigma2 = sigma * sigma;
    let dhOverR0 = (8.0 / 3.0) * (sigma2 * sigma2) * sech2SR * (3.0 * sech2SR - 1.0);
    let dhOverR = select((sh.d2f - h) / max(r * r, 1e-6), dhOverR0, r < 2e-3);

    let halfVs = 0.5 * v_s;
    let rho2 = pos.x * pos.x + pos.y * pos.y;
    beta = vec3<f32>(
      halfVs * h * pos.x * pos.z,
      halfVs * h * pos.y * pos.z,
      -v_s * sh.f - halfVs * h * rho2
    );
    dBdx = vec3<f32>(
      halfVs * (dhOverR * pos.x * pos.x * pos.z + h * pos.z),
      halfVs * (dhOverR * pos.x * pos.y * pos.z),
      -2.0 * v_s * h * pos.x - halfVs * dhOverR * pos.x * rho2
    );
    dBdy = vec3<f32>(
      halfVs * (dhOverR * pos.y * pos.x * pos.z),
      halfVs * (dhOverR * pos.y * pos.y * pos.z + h * pos.z),
      -2.0 * v_s * h * pos.y - halfVs * dhOverR * pos.y * rho2
    );
    dBdz = vec3<f32>(
      halfVs * (dhOverR * pos.z * pos.x * pos.z + h * pos.x),
      halfVs * (dhOverR * pos.z * pos.y * pos.z + h * pos.y),
      -v_s * h * pos.z - halfVs * dhOverR * pos.z * rho2
    );
    theta = 0.0;
    let k01 = 0.5 * (dBdx.y + dBdy.x);
    let k02 = 0.5 * (dBdx.z + dBdz.x);
    let k12 = 0.5 * (dBdy.z + dBdz.y);
    kSqSum = dBdx.x * dBdx.x + dBdy.y * dBdy.y + dBdz.z * dBdz.z
      + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
    t00 = -kSqSum / (16.0 * PI);
    rEff = r;
  } else if (metricType == 2) {
    const p : f32 = 1.38;
    const halfP : f32 = 0.69;
    let eps = 0.12 * R;
    let eps2 = eps * eps;
    let rho2 = pos.x * pos.x + pos.y * pos.y;
    let uVal = rho2 + eps2;
    let vVal = pos.z * pos.z + eps2;
    let aTerm = pow(uVal, halfP);
    let bTerm = pow(vVal, halfP);
    let sTerm = aTerm + bTerm;
    let rL = pow(sTerm, 1.0 / p);

    let kRho = (rL / sTerm) * (aTerm / uVal);
    let kZ = (rL / sTerm) * (bTerm / vVal);
    let drdx = kRho * pos.x;
    let drdy = kRho * pos.y;
    let drdz = kZ * pos.z;

    let sh = evalTopHatShape(rL, R, sigma);
    let invRL = 1.0 / max(rL, 1e-3);
    let invR = 1.0 / max(R, 1e-3);
    let c = -0.28 * v_s;
    let zArg = 2.0 * pos.z * invR;
    let tz = safeTanh(zArg);
    let dtz = 2.0 * invR * max(1.0 - tz * tz, 0.0);
    let gL = sh.df * invRL;
    let dgL = (sh.d2f - gL) * invRL;

    let sc = c * gL * tz;
    let dscdx = c * tz * dgL * drdx;
    let dscdy = c * tz * dgL * drdy;
    let dscdz = c * (tz * dgL * drdz + gL * dtz);

    beta = vec3<f32>(sc * pos.x, sc * pos.y, -v_s * sh.f);
    dBdx = vec3<f32>(sc + pos.x * dscdx, pos.y * dscdx, -v_s * sh.df * drdx);
    dBdy = vec3<f32>(pos.x * dscdy, sc + pos.y * dscdy, -v_s * sh.df * drdy);
    dBdz = vec3<f32>(pos.x * dscdz, pos.y * dscdz, -v_s * sh.df * drdz);

    theta = -(dBdx.x + dBdy.y + dBdz.z);
    let k01 = 0.5 * (dBdx.y + dBdy.x);
    let k02 = 0.5 * (dBdx.z + dBdz.x);
    let k12 = 0.5 * (dBdy.z + dBdz.y);
    kSqSum = dBdx.x * dBdx.x + dBdy.y * dBdy.y + dBdz.z * dBdz.z
      + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
    t00 = (theta * theta - kSqSum) / (16.0 * PI);
    rEff = rL;
  } else {
    // metricType == 3: Twin Asymmetric Multi-Bubble (central FD at bake time; boxAtten baked in before FD)
    let cRes = evalTwinBeta(pos, R, sigma, v_s, extent);
    beta = cRes.xyz;
    rEff = cRes.w;

    let h = max(0.015 * R, 0.012);
    let inv2h = 0.5 / h;
    dBdx = (evalTwinBeta(pos + vec3<f32>(h, 0.0, 0.0), R, sigma, v_s, extent).xyz -
            evalTwinBeta(pos - vec3<f32>(h, 0.0, 0.0), R, sigma, v_s, extent).xyz) * inv2h;
    dBdy = (evalTwinBeta(pos + vec3<f32>(0.0, h, 0.0), R, sigma, v_s, extent).xyz -
            evalTwinBeta(pos - vec3<f32>(0.0, h, 0.0), R, sigma, v_s, extent).xyz) * inv2h;
    dBdz = (evalTwinBeta(pos + vec3<f32>(0.0, 0.0, h), R, sigma, v_s, extent).xyz -
            evalTwinBeta(pos - vec3<f32>(0.0, 0.0, h), R, sigma, v_s, extent).xyz) * inv2h;

    theta = -(dBdx.x + dBdy.y + dBdz.z);
    let k01 = 0.5 * (dBdx.y + dBdy.x);
    let k02 = 0.5 * (dBdx.z + dBdz.x);
    let k12 = 0.5 * (dBdy.z + dBdz.y);
    kSqSum = dBdx.x * dBdx.x + dBdy.y * dBdy.y + dBdz.z * dBdz.z
      + 2.0 * (k01 * k01 + k02 * k02 + k12 * k12);
    t00 = (theta * theta - kSqSum) / (16.0 * PI);
  }

  let outAtten = select(analyticAtten, 1.0, metricType == 3);
  beta *= outAtten;
  theta = clamp(theta * outAtten, -60000.0, 60000.0);
  t00 = clamp(t00 * outAtten, -60000.0, 60000.0);
  kSqSum = clamp(kSqSum * outAtten, 0.0, 60000.0);

  textureStore(uOutShift, gid, vec4<f32>(beta, rEff));
  textureStore(uOutEnergy, gid, vec4<f32>(t00, theta, kSqSum, 0.0));
}
