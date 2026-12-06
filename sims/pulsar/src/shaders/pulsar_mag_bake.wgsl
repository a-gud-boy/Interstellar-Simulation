struct PulsarMagBakeUniforms {
  obl_twist_lc_dens : vec4f, // x=obliquityRad, y=twistShear, z=rLightCylVis, w=plasmaDensity
  magHalf_pad       : vec4f, // x=magHalf, yzw=0
};

@group(0) @binding(0) var<uniform> b: PulsarMagBakeUniforms;
@group(0) @binding(1) var uVolumeNoise: texture_3d<f32>;
@group(0) @binding(2) var sVolume: sampler;
@group(0) @binding(3) var uOutMagVol: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_bake(@builtin(global_invocation_id) id: vec3u) {
  let dims = textureDimensions(uOutMagVol);
  if (id.x >= dims.x || id.y >= dims.y || id.z >= dims.z) {
    return;
  }

  let uvw = (vec3f(id) + vec3f(0.5)) / vec3f(dims);
  let magHalf = max(b.magHalf_pad.x, 7.5);
  let pRot = (uvw * 2.0 - 1.0) * magHalf;

  let r2 = dot(pRot, pRot);
  if (r2 < 1.0) {
    textureStore(uOutMagVol, vec3i(id), vec4f(0.0));
    return;
  }
  let invR = inverseSqrt(r2);
  let r = r2 * invR;

  let obliquityRad = b.obl_twist_lc_dens.x;
  let twistShear = max(b.obl_twist_lc_dens.y, 0.0);
  let rLightCylVis = max(b.obl_twist_lc_dens.z, 1.5);
  let plasmaDensity = max(b.obl_twist_lc_dens.w, 0.0);
  let sinObl = sin(obliquityRad);
  let cosObl = cos(obliquityRad);
  let twistFactor = smoothstep(0.60, 1.85, twistShear);
  let invSepW = 1.0 / max(rLightCylVis * 0.11, 0.34);
  let rMagLoopMax = rLightCylVis * 1.14;
  let rSheetMin = 0.80 * rLightCylVis;
  let rSheetMax = min(rLightCylVis * 1.45, 10.5);

  let zM = pRot.x * sinObl + pRot.y * cosObl;
  let xM = pRot.x * cosObl - pRot.y * sinObl;
  let yM = -pRot.z;
  let rhoM2 = xM * xM + yM * yM;
  let rawSin2Theta = rhoM2 * invR * invR;
  let sin2Theta = max(rawSin2Theta, 1e-5);
  let cosThetaM = zM * invR;
  let L = r / sin2Theta;

  var loopDensity : f32 = 0.0;
  var filamentCore : f32 = 0.0;
  var sheetDensity : f32 = 0.0;
  var coronaDensity : f32 = 0.0;

  if (r < 2.05) {
    let coronaRad = smoothstep(1.01, 1.035, r) * exp(-min((r - 1.0) * 5.4, 40.0));
    let poleBoost = 0.75 + 0.55 * abs(cosThetaM);
    coronaDensity = coronaRad * poleBoost * (0.18 + 0.12 * plasmaDensity);
  }

  if (L > 1.04 && L < rMagLoopMax) {
    let logL = log(L);
    let sepDist = (L - rLightCylVis * 0.90) * invSepW;
    let sepSq = sepDist * sepDist * 2.5;
    let sBApprox = sin(logL * 9.5 + 0.225);
    let lEnv = smoothstep(1.04, 1.24, L) * (1.0 - smoothstep(rLightCylVis * 0.88, rMagLoopMax, L));
    let drLoop = max(r - 1.0, 0.0);
    let rFade = smoothstep(1.02, 1.15, r) / (1.0 + 0.36 * drLoop * sqrt(drLoop));

    if (sBApprox < -0.525 && sepSq >= 12.0) {
      loopDensity = lEnv * rFade * 0.00555 * plasmaDensity;
    } else {
      let invL = sin2Theta * invR;
      let dTwist = twistShear * cosThetaM * (1.0 - invL) * 2.2;
      var invRhoM : f32 = 1.0;
      var cPhi : f32 = 1.0;
      var sPhi : f32 = 0.0;
      if (rhoM2 > 1e-10) {
        invRhoM = inverseSqrt(rhoM2);
        cPhi = xM * invRhoM;
        sPhi = yM * invRhoM;
      }
      let cTw = cos(dTwist);
      let sTw = sin(dTwist);
      let cTwist = cPhi * cTw + sPhi * sTw;
      let sTwist = sPhi * cTw - cPhi * sTw;

      let qMag = vec3f(cTwist * (0.55 + 0.22 * logL), sTwist * (0.55 + 0.22 * logL), cosThetaM * 1.85);
      let nMag = textureSampleLevel(uVolumeNoise, sVolume, qMag, 0.0);
      let sB0 = clamp(0.5 + 0.5 * sin(logL * 9.5 + 0.45 * nMag.r), 0.0, 1.0);
      var sepEnv : f32 = 0.0;
      if (sepSq < 12.0) {
        sepEnv = exp(-sepSq);
      }

      if (sB0 > 0.35 || sepEnv > 1e-4) {
        let c2 = cTwist * cTwist - sTwist * sTwist;
        let s2 = 2.0 * cTwist * sTwist;
        let c4 = c2 * c2 - s2 * s2;
        let s4 = 2.0 * c2 * s2;
        let c8 = c4 * c4 - s4 * s4;
        let s8 = 2.0 * c4 * s4;
        let c10 = c8 * c2 - s8 * s2;
        let s10 = s8 * c2 + c8 * s2;
        let c18 = c10 * c8 - s10 * s8;
        let s18 = s10 * c8 + c10 * s8;

        let angB = 0.65 * nMag.b - 1.4 * logL;
        let fB = clamp(0.5 + 0.5 * (c18 * cos(angB) - s18 * sin(angB)), 0.0, 1.0);
        let fB2 = fB * fB;
        let fB4 = fB2 * fB2;
        let tubeB = fB4 * fB4 * fB4;

        var shellBands : f32 = 0.0;
        var tubeA : f32 = 0.0;
        if (sB0 > 0.35) {
          let sB2 = sB0 * sB0;
          shellBands = sB2 * sB2 * sB2 * sB2 * sB2;
          let A = 0.55 * nMag.r;
          let A2 = A * A;
          let cosA = 1.0 - A2 * (0.5 - A2 * 0.0416667);
          let sinA = A * (1.0 - A2 * (0.1666667 - A2 * 0.0083333));
          let fA = clamp(0.5 + 0.5 * (c10 * cosA - s10 * sinA), 0.0, 1.0);
          let fA2 = fA * fA;
          let fA4 = fA2 * fA2;
          tubeA = fA4 * fA4 * fA4 * fA2;
        }
        filamentCore = min(
          1.85 * tubeA * shellBands + 0.85 * tubeB * shellBands + 1.10 * sepEnv * (0.25 + 0.95 * tubeB),
          2.5
        );
      }

      let tubeStruct = (0.006 + filamentCore * (0.45 + 0.75 * nMag.a)) * (0.65 + 0.55 * nMag.g);
      loopDensity = lEnv * rFade * tubeStruct * plasmaDensity;
    }
  }

  if (r > rSheetMin && r < rSheetMax && abs(cosThetaM) < 0.097) {
    let sheetRatio = cosThetaM * (1.0 / 0.042);
    let sheetProf = exp(-sheetRatio * sheetRatio);
    if (sheetProf > 0.005) {
      let yPtDist = (r - 0.96 * rLightCylVis) / max(0.14 * rLightCylVis, 0.35);
      let yPoint = exp(-min(yPtDist * yPtDist, 40.0)) * 1.45;
      let sheetEnv = smoothstep(rSheetMin, 0.94 * rLightCylVis, r)
                   * (1.0 - smoothstep(rSheetMax * 0.72, rSheetMax, r))
                   / (1.0 + 0.18 * max(r - rSheetMin, 0.0));
      sheetDensity = sheetEnv * sheetProf * (0.65 + yPoint) * plasmaDensity;
    }
  }

  textureStore(
    uOutMagVol,
    vec3i(id),
    vec4f(clamp(loopDensity, 0.0, 12.0), clamp(filamentCore, 0.0, 3.0), clamp(sheetDensity, 0.0, 12.0), clamp(coronaDensity, 0.0, 12.0))
  );
}
