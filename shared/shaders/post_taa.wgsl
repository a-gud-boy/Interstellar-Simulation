struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  // Single oversized triangle covering NDC [-1, 1]^2 with uv in [0, 1]^2 (top-left origin)
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}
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

// 80-byte (5 * vec4f) uniform buffer for motion-vector reprojected TAA
struct TaaUniforms {
  // x=texelX, y=texelY, z=blendFactor, w=progressiveFlag (0.0 or 1.0)
  texel_blend_prog : vec4f,
  // x=aspect (w/h), y=tanHalfFovCur, z=invTanHalfFovPrev, w=reprojEnabled (0.0 or 1.0)
  reproj_params    : vec4f,
  // Columns 0..2 of M = B_prev^T * B_cur; .w stores u_delta = (B_prev^T * (P_cur - P_prev)) / focusDist
  reproj_col0_dx   : vec4f,
  reproj_col1_dy   : vec4f,
  reproj_col2_dz   : vec4f,
};

@group(0) @binding(0) var<uniform> u: TaaUniforms;
@group(0) @binding(1) var uCurrentTex: texture_2d<f32>;
@group(0) @binding(2) var uHistoryTex: texture_2d<f32>;
@group(0) @binding(3) var sLinear: sampler;

const MAX_HDR_RADIANCE : f32 = 50000.0;

fn sanitizeHdr(c: vec3f) -> vec3f {
  return clamp(sanitizeVec3Zero(c), vec3f(0.0), vec3f(MAX_HDR_RADIANCE));
}

fn compressHdr(c: vec3f) -> vec3f {
  let peak = max(c.r, max(c.g, c.b));
  return c / (1.0 + peak);
}

fn expandHdr(c: vec3f) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(0.99995));
  let peak = max(clamped.r, max(clamped.g, clamped.b));
  return clamped / max(1e-4, 1.0 - peak);
}

fn rgbToYCoCg(c: vec3f) -> vec3f {
  let y  =  0.25 * c.r + 0.50 * c.g + 0.25 * c.b;
  let co =  0.50 * c.r              - 0.50 * c.b;
  let cg = -0.25 * c.r + 0.50 * c.g - 0.25 * c.b;
  return vec3f(y, co, cg);
}

fn yCoCgToRgb(ycc: vec3f) -> vec3f {
  let t = ycc.x - ycc.z;
  return max(vec3f(0.0), vec3f(t + ycc.y, ycc.x + ycc.z, t - ycc.y));
}

fn clipToAabb(history: vec3f, boxMin: vec3f, boxMax: vec3f) -> vec3f {
  let center = 0.5 * (boxMax + boxMin);
  let extents = max(0.5 * (boxMax - boxMin), vec3f(1e-5));
  let offset = history - center;
  let unitOffset = abs(offset / extents);
  let maxUnit = max(unitOffset.x, max(unitOffset.y, unitOffset.z));
  if (maxUnit > 1.0) {
    return center + offset / maxUnit;
  }
  return history;
}

fn projectPrevRay(v: vec3f, invAspect: f32, invTanHalfFovPrev: f32) -> vec3f {
  if (v.z <= 1e-4) {
    return vec3f(-1.0, -1.0, 0.0);
  }
  let invZ = 1.0 / v.z;
  let prevNdcX = (v.x * invZ) * invTanHalfFovPrev * invAspect;
  let prevNdcY = (v.y * invZ) * invTanHalfFovPrev;
  let prevUv = vec2f(prevNdcX * 0.5 + 0.5, 0.5 - prevNdcY * 0.5);
  let inBounds =
    !isBadFloat(prevUv.x) &&
    !isBadFloat(prevUv.y) &&
    prevUv.x >= 0.0 &&
    prevUv.x <= 1.0 &&
    prevUv.y >= 0.0 &&
    prevUv.y <= 1.0;
  return vec3f(prevUv, select(0.0, 1.0, inBounds));
}

fn sampleHistoryComp(uv: vec2f) -> vec3f {
  return compressHdr(sanitizeHdr(textureSampleLevel(uHistoryTex, sLinear, uv, 0.0).rgb));
}

fn sampleHistoryCatmullRomComp(uv: vec2f, texelSize: vec2f) -> vec3f {
  let texSize = 1.0 / max(texelSize, vec2f(1e-6));
  let samplePos = uv * texSize;
  let tc1 = floor(samplePos - 0.5) + 0.5;
  let f = samplePos - tc1;
  let f2 = f * f;
  let f3 = f2 * f;

  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w3 = 0.5 * (f3 - f2);
  let w2 = 1.0 - w0 - w1 - w3;

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2f(1e-5));

  let tc0 = clamp((tc1 - 1.0) * texelSize, vec2f(0.0), vec2f(1.0));
  let tc3 = clamp((tc1 + 2.0) * texelSize, vec2f(0.0), vec2f(1.0));
  let tc12 = clamp((tc1 + offset12) * texelSize, vec2f(0.0), vec2f(1.0));

  let wt0 = w12.x * w0.y;
  let wt1 = w0.x * w12.y;
  let wt2 = w12.x * w12.y;
  let wt3 = w3.x * w12.y;
  let wt4 = w12.x * w3.y;

  let accum =
    sampleHistoryComp(vec2f(tc12.x, tc0.y)) * wt0 +
    sampleHistoryComp(vec2f(tc0.x, tc12.y)) * wt1 +
    sampleHistoryComp(tc12) * wt2 +
    sampleHistoryComp(vec2f(tc3.x, tc12.y)) * wt3 +
    sampleHistoryComp(vec2f(tc12.x, tc3.y)) * wt4;
  let wtSum = max(wt0 + wt1 + wt2 + wt3 + wt4, 1e-5);
  return clamp(accum / wtSum, vec3f(0.0), vec3f(0.99995));
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let blendFactor = u.texel_blend_prog.z;
  let current = sanitizeHdr(textureSampleLevel(uCurrentTex, sLinear, in.uv, 0.0).rgb);

  // Hard reset: bypass full-res history fetch, 3x3 neighborhood, and reprojection cleanly
  if (blendFactor >= 0.999) {
    return vec4f(current, 1.0);
  }

  let texelSize = u.texel_blend_prog.xy;
  let progressive = u.texel_blend_prog.w > 0.5;

  if (progressive) {
    let history = sanitizeHdr(textureSampleLevel(uHistoryTex, sLinear, in.uv, 0.0).rgb);
    let accum = mix(history, current, clamp(blendFactor, 0.0, 1.0));
    return vec4f(sanitizeHdr(accum), 1.0);
  }

  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  let curComp = compressHdr(current);
  let curYcc = rgbToYCoCg(curComp);

  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      var s: vec3f;
      if (dx == 0 && dy == 0) {
        s = curComp;
      } else {
        let sampleUv = clamp(in.uv + vec2f(f32(dx), f32(dy)) * texelSize, vec2f(0.0), vec2f(1.0));
        let sRaw = sanitizeHdr(textureSampleLevel(uCurrentTex, sLinear, sampleUv, 0.0).rgb);
        s = compressHdr(sRaw);
      }
      let ycc = rgbToYCoCg(s);
      m1 += ycc;
      m2 += ycc * ycc;
    }
  }

  let mean = m1 / 9.0;
  let variance = max(vec3f(0.0), m2 / 9.0 - mean * mean);
  let stddev = sqrt(variance);

  var velPx : f32 = 0.0;
  var histComp : vec3f;

  if (u.reproj_params.w > 0.5) {
    let aspect = max(u.reproj_params.x, 1e-5);
    let invAspect = 1.0 / aspect;
    let tanHalfFovCur = u.reproj_params.y;
    let invTanHalfFovPrev = u.reproj_params.z;

    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let localRay = vec3f(ndc.x * aspect * tanHalfFovCur, ndc.y * tanHalfFovCur, 1.0);
    let vInf =
      u.reproj_col0_dx.xyz * localRay.x +
      u.reproj_col1_dy.xyz * localRay.y +
      u.reproj_col2_dz.xyz * localRay.z;
    let uDelta = vec3f(u.reproj_col0_dx.w, u.reproj_col1_dy.w, u.reproj_col2_dz.w);
    let hasTranslation = dot(uDelta, uDelta) > 1e-10;

    let projInf = projectPrevRay(vInf, invAspect, invTanHalfFovPrev);
    var chosenUv : vec2f;
    var reusedBilinear = false;
    var quickHist = vec3f(0.0);

    if (!hasTranslation) {
      if (projInf.z < 0.5) {
        return vec4f(current, 1.0);
      }
      chosenUv = projInf.xy;
    } else {
      let projFocus = projectPrevRay(vInf + uDelta, invAspect, invTanHalfFovPrev);
      let validInf = projInf.z >= 0.5;
      let validFoc = projFocus.z >= 0.5;
      if (!validInf && !validFoc) {
        return vec4f(current, 1.0);
      } else if (validInf && !validFoc) {
        chosenUv = projInf.xy;
      } else if (!validInf && validFoc) {
        chosenUv = projFocus.xy;
      } else {
        let invTexel = 1.0 / max(texelSize, vec2f(1e-6));
        let sepPx = length((projInf.xy - projFocus.xy) * invTexel);
        if (sepPx < 0.5) {
          chosenUv = projFocus.xy;
        } else {
          let hInfComp = sampleHistoryComp(projInf.xy);
          let hFocComp = sampleHistoryComp(projFocus.xy);
          let dInf = length(rgbToYCoCg(hInfComp) - curYcc);
          let dFoc = length(rgbToYCoCg(hFocComp) - curYcc);
          if (dInf + 0.002 < dFoc) {
            chosenUv = projInf.xy;
            quickHist = hInfComp;
          } else {
            chosenUv = projFocus.xy;
            quickHist = hFocComp;
          }
          reusedBilinear = true;
        }
      }
    }

    velPx = length((in.uv - chosenUv) / max(texelSize, vec2f(1e-6)));
    if (velPx < 0.01) {
      if (reusedBilinear) {
        histComp = quickHist;
      } else {
        histComp = sampleHistoryComp(chosenUv);
      }
    } else {
      histComp = sampleHistoryCatmullRomComp(chosenUv, texelSize);
    }
  } else {
    histComp = sampleHistoryComp(in.uv);
  }

  let velNorm = clamp(velPx / 12.0, 0.0, 1.0);
  let gamma = mix(1.25, 0.75, velNorm);
  let boxMin = mean - gamma * stddev;
  let boxMax = mean + gamma * stddev;

  let histYcc = rgbToYCoCg(histComp);
  let clippedHistYcc = clipToAabb(histYcc, boxMin, boxMax);
  let clippedHistComp = yCoCgToRgb(clippedHistYcc);

  let extents = max(gamma * stddev, vec3f(0.012));
  let clipDist = length((histYcc - clippedHistYcc) / extents);
  let disocc = smoothstep(0.35, 2.5, clipDist) * smoothstep(0.25, 2.0, velPx);

  let baseBlend = clamp(blendFactor, 0.02, 1.0);
  let velBlend = mix(baseBlend, max(baseBlend, 0.42), velNorm * 0.65);
  let effBlend = mix(velBlend, 0.92, disocc);

  let blendedComp = mix(clippedHistComp, curComp, clamp(effBlend, 0.02, 1.0));
  let result = sanitizeHdr(expandHdr(blendedComp));
  return vec4f(result, 1.0);
}
