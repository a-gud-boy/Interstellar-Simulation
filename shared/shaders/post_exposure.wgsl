fn isBadFloat(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

struct ExposureUniforms {
  logRange_low_high  : vec4f, // x=minLogLum, y=logLumRange, z=lowPercentile, w=highPercentile
  key_dt_tauUp_tauDn : vec4f, // x=keyValue, y=dt, z=speedBright, w=speedDark
  min_max_reset_pad  : vec4f, // x=minExposure, y=maxExposure, z=resetFlag (0/1), w=0
};

struct ExposureState {
  adaptedExposure : f32,
  adaptedLuma     : f32,
  targetExposure  : f32,
  flags           : f32,
};

@group(0) @binding(0) var<uniform> u: ExposureUniforms;
@group(0) @binding(1) var<storage, read_write> histogram: array<u32, 256>;
@group(0) @binding(2) var<storage, read_write> exposureState: ExposureState;

var<workgroup> sharedCdf: array<u32, 256>;
var<workgroup> sharedWeightedLog: array<f32, 256>;
var<workgroup> sharedTrimWeight: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_main(@builtin(local_invocation_index) idx: u32) {
  let rawCount = histogram[idx];
  histogram[idx] = 0u;

  // Exclude bin 0 (pure black void / sub-threshold background) from percentile CDF
  sharedCdf[idx] = select(rawCount, 0u, idx == 0u);
  workgroupBarrier();

  // Inclusive Hillis-Steele prefix sum across 256 bins
  for (var offset : u32 = 1u; offset < 256u; offset = offset << 1u) {
    var addVal : u32 = 0u;
    if (idx >= offset) {
      addVal = sharedCdf[idx - offset];
    }
    workgroupBarrier();
    sharedCdf[idx] = sharedCdf[idx] + addVal;
    workgroupBarrier();
  }

  let totalLit = sharedCdf[255u];
  let currCdf = sharedCdf[idx];
  let prevCdf = select(0u, sharedCdf[idx - 1u], idx > 0u);

  var weightedLog : f32 = 0.0;
  var trimW : f32 = 0.0;
  if (idx > 0u && totalLit > 0u) {
    let lowPct = clamp(u.logRange_low_high.z, 0.0, 0.99);
    let highPct = clamp(u.logRange_low_high.w, lowPct + 0.01, 1.0);
    let lowCount = f32(totalLit) * lowPct;
    let highCount = f32(totalLit) * highPct;

    let lo = max(f32(prevCdf), lowCount);
    let hi = min(f32(currCdf), highCount);
    let overlap = max(hi - lo, 0.0);

    let binLogLum = u.logRange_low_high.x + ((f32(idx) - 0.5) / 255.0) * u.logRange_low_high.y;
    weightedLog = overlap * binLogLum;
    trimW = overlap;
  }

  sharedWeightedLog[idx] = weightedLog;
  sharedTrimWeight[idx] = trimW;
  workgroupBarrier();

  for (var stride : u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (idx < stride) {
      sharedWeightedLog[idx] = sharedWeightedLog[idx] + sharedWeightedLog[idx + stride];
      sharedTrimWeight[idx] = sharedTrimWeight[idx] + sharedTrimWeight[idx + stride];
    }
    workgroupBarrier();
  }

  if (idx == 0u) {
    let minExp = max(u.min_max_reset_pad.x, 1e-3);
    let maxExp = max(u.min_max_reset_pad.y, minExp);
    let keyValue = max(u.key_dt_tauUp_tauDn.x, 1e-4);

    var avgLuma : f32 = keyValue;
    var targetExp : f32 = clamp(1.0, minExp, maxExp);
    if (totalLit >= 16u && sharedTrimWeight[0u] > 1e-4) {
      let avgLogLum = sharedWeightedLog[0u] / sharedTrimWeight[0u];
      avgLuma = exp2(avgLogLum);
      targetExp = clamp(keyValue / max(avgLuma, 1e-5), minExp, maxExp);
    }

    let prevExp = exposureState.adaptedExposure;
    let prevLuma = exposureState.adaptedLuma;
    let prevValid = exposureState.flags > 0.5 && !isBadFloat(prevExp) && prevExp > 1e-4;
    let doSnap = (u.min_max_reset_pad.z > 0.5) || !prevValid;

    var nextExp : f32 = targetExp;
    var nextLuma : f32 = avgLuma;
    if (!doSnap) {
      let dt = clamp(u.key_dt_tauUp_tauDn.y, 0.0, 0.25);
      let speed = select(u.key_dt_tauUp_tauDn.w, u.key_dt_tauUp_tauDn.z, targetExp < prevExp);
      let alpha = 1.0 - exp(-dt * max(speed, 0.0));
      let nextLogExp = mix(log2(prevExp), log2(targetExp), alpha);
      nextExp = clamp(exp2(nextLogExp), minExp, maxExp);
      let safePrevLuma = select(avgLuma, prevLuma, !isBadFloat(prevLuma) && prevLuma > 0.0);
      nextLuma = mix(safePrevLuma, avgLuma, alpha);
    }

    exposureState.adaptedExposure = nextExp;
    exposureState.adaptedLuma = nextLuma;
    exposureState.targetExposure = targetExp;
    exposureState.flags = 1.0;
  }
}
