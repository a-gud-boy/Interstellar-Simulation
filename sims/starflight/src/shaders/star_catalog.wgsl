struct StarflightUniforms {
  resolution_time_frame : vec4<f32>,  // (width, height, simTime, float(frameIndex))
  jitter_fov_prog       : vec4<f32>,  // (jitterX, jitterY, fovY, isProgressive)
  camRight_beta         : vec4<f32>,  // (right.x, right.y, right.z, beta)
  camUp_gamma           : vec4<f32>,  // (up.x, up.y, up.z, gamma)
  camFwd_oneMinusBeta   : vec4<f32>,  // (forward.x, forward.y, forward.z, oneMinusBeta)
  flightKinematics      : vec4<f32>,  // (flightDir, flightPosZ, rapidity, dopplerStrength)
  spectralParams        : vec4<f32>,  // (cmbVisibility, starDensity, uvIrGain, aberrationStrength)
  foregroundParams      : vec4<f32>,  // (geometryVisibility, dustDensity, dustStreakScale, properAccelG)
  skyParams             : vec4<f32>,  // (skyIntensity, float(skyMode), skyRotX, skyRotY)
  qualityParams         : vec4<f32>,  // (float(quality), properTimeYr, coordTimeYr, visualPace)
  extraParams           : vec4<f32>,  // (beamingGain, cmbTempScale, catalogMode, shipPosPc)
};

struct CatalogStar {
  pos_pc     : vec3<f32>,
  packedMeta : u32,
};

struct VisibleStar {
  ndc_rad_sigma : vec4<f32>, // (ndcX, ndcY, radiusPx, coreSigmaPx)
  color_lum     : vec4<f32>, // (r, g, b, lumaWeight)
};

struct DrawIndirectArgs {
  vertexCount   : u32,
  instanceCount : atomic<u32>,
  firstVertex   : u32,
  firstInstance : u32,
};

@group(0) @binding(0) var<uniform> u: StarflightUniforms;
@group(0) @binding(1) var<storage, read> catalogStars: array<CatalogStar>;
@group(0) @binding(2) var<storage, read_write> visibleStarsOut: array<VisibleStar>;
@group(0) @binding(3) var<storage, read_write> drawArgs: DrawIndirectArgs;
@group(0) @binding(4) var uBlackbodyLut: texture_2d<f32>;
@group(0) @binding(5) var sLut: sampler;
@group(0) @binding(6) var<storage, read> visibleStarsIn: array<VisibleStar>;

const T_MIN          : f32 = 800.0;
const T_MAX          : f32 = 40000.0;
const INV_LOG_T_SPAN : f32 = 1.0 / 3.91202300543;
const PLANCK_VIS_K   : f32 = 25920.0;

fn sampleBlackbody(tempK: f32) -> vec3f {
  let t = clamp(tempK, T_MIN, T_MAX);
  let uCoord = clamp(log(t / T_MIN) * INV_LOG_T_SPAN, 0.0, 1.0);
  return textureSampleLevel(uBlackbodyLut, sLut, vec2f(uCoord, 0.5), 0.0).rgb;
}

fn logExpm1(x: f32) -> f32 {
  if (x > 20.0) {
    return x;
  }
  if (x < 0.01) {
    let xs = max(x, 1e-6);
    return log(xs) + 0.5 * xs;
  }
  return x + log(max(1.0 - exp(-x), 1e-7));
}

fn evalPlanckBeam(tBase: f32, dBeam: f32, beamingGain: f32) -> f32 {
  let t0 = max(tBase, 250.0);
  let d = max(dBeam, 1e-4);
  let t1 = max(t0 * d, 40.0);

  // Unresolved point-source flux scales as [B_nu(D*T)/B_nu(T)] * D^(-2) (solid-angle aberration)
  let logR = logExpm1(PLANCK_VIS_K / t0) - logExpm1(PLANCK_VIS_K / t1) - 2.0 * log(d);
  var baseRatio : f32;
  if (logR >= 0.0) {
    let rawGain = exp(min(logR * 0.572, 12.0));
    let excess = rawGain - 1.0;
    baseRatio = 1.0 + excess / (1.0 + excess / 11.2);
  } else {
    let absL = -logR;
    baseRatio = exp(-0.55 * absL / (1.0 + 0.16 * absL) - 0.022 * absL);
  }
  return pow(max(baseRatio, 1e-5), clamp(beamingGain, 0.0, 2.0));
}

// Exact inverse of rotateSkyDir(rdRest, skyRot) in starflight.wgsl
// Note: star.pos_pc is pre-baked in starflight sky frame (+X at l=0,b=0; +Y at NGP; +Z at l=-90) in star_catalog.bin.
fn invRotateSkyPos(pSky: vec3f, rot: vec2f) -> vec3f {
  let cp = cos(rot.y);
  let sp = sin(rot.y);
  let r1 = vec3f(pSky.x, cp * pSky.y + sp * pSky.z, -sp * pSky.y + cp * pSky.z);
  let cy = cos(rot.x);
  let sy = sin(rot.x);
  return vec3f(cy * r1.x - sy * r1.z, r1.y, sy * r1.x + cy * r1.z);
}

var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;

@compute @workgroup_size(128, 1, 1)
fn cs_transform_cull(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_index) lid: u32
) {
  let starDensity = max(u.spectralParams.y, 0.0);
  let skyIntensity = max(u.skyParams.x, 0.0);
  let catalogMode = u.extraParams.z;
  if (catalogMode < 0.5 || starDensity <= 0.001 || skyIntensity <= 0.001) {
    return;
  }

  if (lid == 0u) {
    atomicStore(&wgCount, 0u);
  }
  workgroupBarrier();

  let idx = id.x;
  let totalStars = arrayLength(&catalogStars);

  var visible = false;
  var outNdcRad = vec4f(0.0);
  var outColLum = vec4f(0.0);

  if (idx < totalStars) {
    let star = catalogStars[idx];
    let teff = max(f32(star.packedMeta & 0xFFFFu), 250.0);
    let absMagV = f32(star.packedMeta >> 16u) * 0.001 - 12.0;

    let res = max(u.resolution_time_frame.xy, vec2f(1.0));
    let aspect = res.x / res.y;
    let tanHalfFov = tan(clamp(u.jitter_fov_prog.z, 0.1, 2.8) * 0.5);

    let beta = clamp(u.camRight_beta.w, 0.0, 0.9999996);
    let gamma = max(u.camUp_gamma.w, 1.0);
    let oneMinusBeta = max(u.camFwd_oneMinusBeta.w, 0.0);
    let flightDir = u.flightKinematics.x;
    let dopplerStrength = clamp(u.flightKinematics.w, 0.0, 2.0);
    let uvIrGain = max(u.spectralParams.z, 0.0);
    let aberrationStrength = u.spectralParams.w;
    let skyMode = i32(round(u.skyParams.y));
    let skyRot = u.skyParams.zw;
    let beamingGain = max(u.extraParams.x, 0.0);
    let shipPosPc = u.extraParams.w;

    // Pre-baked sky-frame position -> ship rest frame + smooth symmetric toroidal 3D parallax wrap
    // Commensurate wrap tiers (600 / 3000 / 12000 pc, LCM = 12000 pc) preserve exact positions at
    // shipPosPc = 0 while eliminating global modulo jumps and boundary popping during long flights.
    let restPos = invRotateSkyPos(star.pos_pc, skyRot);
    let s = select(-1.0, 1.0, flightDir >= 0.0);
    let absRestZ = abs(restPos.z);
    let wrapSpan = select(select(12000.0, 3000.0, absRestZ < 1200.0), 600.0, absRestZ < 240.0);
    let halfWrap = 0.5 * wrapSpan;
    var relPos = restPos - vec3f(0.0, 0.0, shipPosPc * s);
    relPos.z -= round(relPos.z / wrapSpan) * wrapSpan;
    let wrapFade = smoothstep(halfWrap, halfWrap * 0.85, abs(relPos.z));
    let distPc = max(length(relPos), 0.05);
    let rdRest = relPos / distPc;

    // Cancellation-free exact Special Relativity rest-to-ship Lorentz aberration
    var rdShip = rdRest;
    var doppler : f32 = 1.0;
    if (aberrationStrength > 0.5) {
      let muRest = s * rdRest.z;
      let onePlusMuRest = select(
        1.0 + muRest,
        (rdRest.x * rdRest.x + rdRest.y * rdRest.y) / max(1.0 - muRest, 1e-6),
        muRest <= 0.0
      );
      let denomShip = select(
        1.0 + beta * muRest,
        oneMinusBeta + beta * onePlusMuRest,
        muRest <= 0.0
      );
      let muPrime = select(
        muRest + beta,
        onePlusMuRest - oneMinusBeta,
        muRest <= 0.0
      ) / max(denomShip, 1e-7);
      let perpScale = 1.0 / max(gamma * denomShip, 1e-7);
      let rawShip = vec3f(rdRest.x * perpScale, rdRest.y * perpScale, s * muPrime);
      let rawLen = length(rawShip);
      rdShip = select(vec3f(0.0, 0.0, s), rawShip / max(rawLen, 1e-7), rawLen > 1e-7);
      doppler = clamp(gamma * denomShip, 1e-4, 2500.0);
    }

    // Camera frustum projection & culling (ship frame)
    let zCam = dot(rdShip, u.camFwd_oneMinusBeta.xyz);
    if (zCam > 0.05 && wrapFade > 1e-4) {
      let ndcX = dot(rdShip, u.camRight_beta.xyz) / (zCam * aspect * tanHalfFov);
      let ndcY = dot(rdShip, u.camUp_gamma.xyz) / (zCam * tanHalfFov);
      if (abs(ndcX) <= 1.06 && abs(ndcY) <= 1.06) {
        // Apparent magnitude m_V = M_V + 5 log10(d_pc) - 5
        let appMagV = absMagV + log(distPc) * 2.1714724095 - 5.0;
        let relMag = clamp(appMagV, -2.5, 16.0);
        let dColor = pow(max(doppler, 1e-4), dopplerStrength);
        let tObs = teff * max(dColor, 1e-4);
        let skyGain = select(0.95, 1.18, skyMode >= 1) * starDensity * skyIntensity;

        var bandpassGain : f32 = 1.0;
        var beamFactor : f32 = 1.0;
        var wienCut : f32 = smoothstep(240.0, 760.0, tObs);
        var effRelMag : f32 = relMag;
        var maySurvive = wienCut > 0.0;

        if (maySurvive) {
          if (teff < 2100.0) {
            // Cool L/T Brown Dwarfs: bolometric IR->visible correction ignites inside forward headlight cone (D > 1.3)
            wienCut = smoothstep(480.0, 920.0, tObs);
            bandpassGain = smoothstep(1.25, 2.35, doppler) * uvIrGain * 3.8;
            if (wienCut > 0.0 && bandpassGain > 1e-4) {
              let irBeam = evalPlanckBeam(max(teff, 600.0), max(doppler * 0.55, 1.0), beamingGain);
              beamFactor = mix(1.0, irBeam, 0.70);
              effRelMag = mix(relMag, clamp(appMagV - 14.5, 2.5, 7.5), smoothstep(1.25, 2.1, doppler));
            } else {
              maySurvive = false;
            }
          } else if (teff < 3400.0 && absMagV > 12.0) {
            // Nearby faint M dwarfs: IR bolometric boost when blueshifted into optical bandpass
            let fwdBoost = smoothstep(1.15, 2.20, doppler);
            bandpassGain = mix(1.0, 1.0 + 1.8 * uvIrGain, fwdBoost);
            let msBeam = evalPlanckBeam(teff, doppler, beamingGain);
            beamFactor = mix(1.0, msBeam, 0.88);
            effRelMag = mix(relMag, clamp(appMagV - 6.8, 2.5, 7.5), fwdBoost);
          } else if (teff > 14500.0 && absMagV > 3.5) {
            // Hot UV White Dwarfs: UV->visible bolometric boost when redshifted aft into optical window
            let aftWin = smoothstep(0.018, 0.044, doppler) * (1.0 - smoothstep(0.45, 0.68, doppler));
            let restTrace = 0.08 * smoothstep(0.68, 1.02, doppler) * (1.0 - smoothstep(1.45, 2.8, doppler));
            bandpassGain = restTrace + aftWin * uvIrGain * 4.5;
            if (bandpassGain > 1e-4) {
              let uvBeam = mix(0.85, 1.45, smoothstep(0.025, 0.35, doppler));
              beamFactor = pow(max(uvBeam, 1e-4), clamp(beamingGain, 0.0, 2.0));
              effRelMag = mix(relMag, clamp(appMagV - 10.5, 2.5, 7.8), smoothstep(0.02, 0.15, aftWin));
            } else {
              maySurvive = false;
            }
          } else if (absMagV > 11.5 && teff > 7000.0) {
            // Cool degenerate white dwarf (e.g., Procyon B)
            let msBeam = evalPlanckBeam(teff, doppler, beamingGain);
            beamFactor = mix(1.0, msBeam, 0.88);
            effRelMag = clamp(appMagV - 3.6, 2.5, 7.8);
          } else {
            // Main-sequence stars (99.97% of catalog): cheap upper-bound flux cull before evalPlanckBeam & sampleBlackbody
            let rawFlux = exp(-0.921034 * (relMag - 1.5)) * 0.68;
            let maxBeam = select(
              1.0,
              mix(1.0, pow(12.2, clamp(beamingGain, 0.0, 2.0)), 0.88),
              doppler > 1.0
            );
            if (rawFlux * skyGain * maxBeam * wienCut < 0.0025) {
              maySurvive = false;
            } else {
              let msBeam = evalPlanckBeam(teff, doppler, beamingGain);
              beamFactor = mix(1.0, msBeam, 0.88);
            }
          }
        }

        if (maySurvive) {
          let effFlux = exp(-0.921034 * (effRelMag - 1.5)) * 0.68;
          let totalLum = effFlux * skyGain * bandpassGain * beamFactor * wienCut * wrapFade;
          if (totalLum >= 0.0025) {
            var col = sampleBlackbody(tObs);
            if (tObs < 820.0) {
              col = mix(vec3f(1.0, 0.03, 0.003), col, smoothstep(260.0, 820.0, tObs));
            } else if (tObs > 32000.0) {
              col = mix(col, vec3f(0.48, 0.72, 1.00), smoothstep(32000.0, 120000.0, tObs) * 0.25);
            }
            let rgb = clamp(col * totalLum, vec3f(0.0), vec3f(28.0));
            let magBright = clamp((5.5 - effRelMag) / 7.0, 0.0, 1.0);
            let coreSigmaPx = mix(0.54, 1.12, magBright);
            // Tighten faint-star quad radius under extreme relativistic headlight clustering
            let headCompress = smoothstep(0.85, 0.995, beta);
            let minRadPx = mix(1.65, 1.15, headCompress);
            let maxRadPx = mix(5.8, 4.4, headCompress);
            let quadRadiusPx = mix(minRadPx, maxRadPx, magBright);
            visible = true;
            outNdcRad = vec4f(ndcX, ndcY, quadRadiusPx, coreSigmaPx);
            outColLum = vec4f(rgb, magBright);
          }
        }
      }
    }
  }

  var localSlot : u32 = 0u;
  if (visible) {
    localSlot = atomicAdd(&wgCount, 1u);
  }
  workgroupBarrier();

  if (lid == 0u) {
    let c = atomicLoad(&wgCount);
    if (c > 0u) {
      wgBase = atomicAdd(&drawArgs.instanceCount, c);
    }
  }
  workgroupBarrier();

  if (visible) {
    let outSlot = wgBase + localSlot;
    visibleStarsOut[outSlot].ndc_rad_sigma = outNdcRad;
    visibleStarsOut[outSlot].color_lum = outColLum;
  }
}

struct VSOut {
  @builtin(position) pos  : vec4f,
  @location(0) localPx    : vec2f,
  @location(1) colorBright: vec4f, // rgb = peak HDR radiance, w = magBright
  @location(2) sigmaRadSq : vec2f, // x = coreSigmaPx, y = radiusPx^2
};

@vertex
fn vs_star(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32
) -> VSOut {
  let star = visibleStarsIn[iid];
  let ndcCenter = star.ndc_rad_sigma.xy;
  let radiusPx = star.ndc_rad_sigma.z;
  let coreSigma = star.ndc_rad_sigma.w;

  // 2 triangles covering [-1, 1]^2
  var corner = vec2f(-1.0, -1.0);
  if (vid == 1u || vid == 4u) {
    corner = vec2f(1.0, -1.0);
  } else if (vid == 2u || vid == 3u) {
    corner = vec2f(-1.0, 1.0);
  } else if (vid == 5u) {
    corner = vec2f(1.0, 1.0);
  }

  let res = max(u.resolution_time_frame.xy, vec2f(1.0));
  // Match fragment ray jitter convention from starflight.wgsl:
  // starflight reads pixelCoord = pos.xy + vec2f(jitterX, -jitterY) -> shifts image by (-jitterX, +jitterY)
  let jitterNdc = vec2f(
    -2.0 * u.jitter_fov_prog.x / res.x,
    -2.0 * u.jitter_fov_prog.y / res.y
  );
  let offsetNdc = corner * (radiusPx * vec2f(2.0 / res.x, 2.0 / res.y));

  var out: VSOut;
  out.pos = vec4f(ndcCenter + jitterNdc + offsetNdc, 0.0, 1.0);
  out.localPx = corner * radiusPx;
  out.colorBright = star.color_lum;
  out.sigmaRadSq = vec2f(coreSigma, radiusPx * radiusPx);
  return out;
}

@fragment
fn fs_star(in: VSOut) -> @location(0) vec4f {
  let r2 = dot(in.localPx, in.localPx);
  if (r2 > in.sigmaRadSq.y) {
    discard;
  }
  let s = max(in.sigmaRadSq.x, 0.35);
  let core = exp(-min(r2 / (s * s), 28.0));
  var psf = core;
  let bright = in.colorBright.w;
  if (bright > 0.25) {
    let bf = (bright - 0.25) / 0.75;
    let moffatR = mix(1.25, 2.35, bf);
    let uM2 = r2 / (moffatR * moffatR);
    let invM = 1.0 / (1.0 + uM2);
    psf += (0.12 * bf) * (invM * invM * sqrt(invM));
  }
  return vec4f(in.colorBright.rgb * psf, 0.0);
}
