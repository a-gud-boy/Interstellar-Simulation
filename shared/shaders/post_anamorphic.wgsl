// @shader-f16-aliases
alias Half = f32;
alias Half3 = vec3<f32>;
alias Half4 = vec4<f32>;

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

struct AnamorphicUniforms {
  texelSize_thresh_spread : vec4f, // xy=texelSize, z=threshold, w=spread
  pass_pad                : vec4f, // x=pass (0.0 or 1.0)
  tint_inner_edge         : vec4f, // xyz=innerTint, w=edgeStart
  tint_outer_mix          : vec4f, // xyz=outerTint, w=mixWeight
};

@group(0) @binding(0) var<uniform> u: AnamorphicUniforms;
@group(0) @binding(1) var uSrcTex: texture_2d<f32>;
@group(0) @binding(2) var uDstTex: texture_storage_2d<rgba16float, write>;

var<workgroup> sRow: array<Half3, 192>;

fn isolateHighlights(cIn: vec3f, threshold: Half) -> Half3 {
  let c = Half3(clamp(sanitizeVec3Zero(cIn), vec3f(0.0), vec3f(12.0)));
  let br = max(c.r, max(c.g, c.b));
  let knee = max(threshold * Half(0.40), Half(1e-4));
  let soft = clamp(br - threshold + knee, Half(0.0), Half(2.0) * knee);
  let softTerm = (soft * soft) / (Half(4.0) * knee + Half(1e-4));
  let contrib = max(softTerm, br - threshold) / max(br, Half(1e-4));
  return c * max(contrib, Half(0.0));
}

fn sampleSharedRow(uvX: f32, srcWF: f32, srcMaxX: i32, baseX: i32, maxIdx: i32) -> Half3 {
  let px = clamp(clamp(uvX, 0.0, 1.0) * srcWF - 0.5, 0.0, srcWF - 1.0);
  let i0 = i32(floor(px));
  let i1 = min(i0 + 1, srcMaxX);
  let f = px - f32(i0);
  let l0 = clamp(i0 - baseX, 0, maxIdx);
  let l1 = clamp(i1 - baseX, 0, maxIdx);
  return mix(sRow[u32(l0)], sRow[u32(l1)], Half(f));
}

fn pass0SymPair(
  baseUvX: f32,
  dx: f32,
  srcWF: f32,
  srcMaxX: i32,
  baseX: i32,
  maxIdx: i32,
  w: Half,
  tintWeighted: Half3,
  sum: ptr<function, Half3>,
  weightSum: ptr<function, Half>
) {
  let uvR = baseUvX + dx;
  let uvL = baseUvX - dx;
  var tapSum = Half3(0.0);
  var tapW : Half = Half(0.0);
  if (uvR <= 1.0) {
    tapSum += sampleSharedRow(uvR, srcWF, srcMaxX, baseX, maxIdx);
    tapW += w;
  }
  if (uvL >= 0.0) {
    tapSum += sampleSharedRow(uvL, srcWF, srcMaxX, baseX, maxIdx);
    tapW += w;
  }
  if (tapW > Half(0.0)) {
    *sum += tapSum * tintWeighted;
    *weightSum += tapW;
  }
}

fn pass1SymPair(
  baseUvX: f32,
  dx: f32,
  srcWF: f32,
  srcMaxX: i32,
  baseX: i32,
  maxIdx: i32,
  w: Half,
  sum: ptr<function, Half3>,
  weightSum: ptr<function, Half>
) {
  let uvR = baseUvX + dx;
  let uvL = baseUvX - dx;
  if (uvR <= 1.0) {
    let sR = max(sampleSharedRow(uvR, srcWF, srcMaxX, baseX, maxIdx), Half3(0.0));
    *sum += sR * w;
    *weightSum += w;
  }
  if (uvL >= 0.0) {
    let sL = max(sampleSharedRow(uvL, srcWF, srcMaxX, baseX, maxIdx), Half3(0.0));
    *sum += sL * w;
    *weightSum += w;
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(global_invocation_id) gid: vec3u
) {
  let dstDims = textureDimensions(uDstTex);
  let srcDims = textureDimensions(uSrcTex);
  let srcWF = f32(srcDims.x);
  let srcMaxX = i32(srcDims.x) - 1;
  let srcMaxY = i32(srcDims.y) - 1;
  let y = clamp(i32(gid.y), 0, srcMaxY);

  let texelSize = u.texelSize_thresh_spread.xy;
  let threshold = Half(u.texelSize_thresh_spread.z);
  let spread    = u.texelSize_thresh_spread.w;
  let passIdx   = i32(round(u.pass_pad.x));

  var baseX : i32 = 0;
  var maxIdx : i32 = 127;
  if (passIdx == 0) {
    baseX = i32(wid.x * 64u) - 32;
    maxIdx = 127;
    let yUp = max(y - 1, 0);
    let yDn = min(y + 1, srcMaxY);
    for (var k = 0u; k < 2u; k++) {
      let idx = lid.x + k * 64u;
      let sx = clamp(baseX + i32(idx), 0, srcMaxX);
      let s0 = textureLoad(uSrcTex, vec2i(sx, y), 0).rgb;
      let s1 = textureLoad(uSrcTex, vec2i(sx, yUp), 0).rgb;
      let s2 = textureLoad(uSrcTex, vec2i(sx, yDn), 0).rgb;
      sRow[idx] = Half(0.50) * isolateHighlights(s0, threshold)
                + Half(0.25) * isolateHighlights(s1, threshold)
                + Half(0.25) * isolateHighlights(s2, threshold);
    }
  } else {
    baseX = i32(wid.x * 64u) - 64;
    maxIdx = 191;
    for (var k = 0u; k < 3u; k++) {
      let idx = lid.x + k * 64u;
      let sx = clamp(baseX + i32(idx), 0, srcMaxX);
      sRow[idx] = max(Half3(textureLoad(uSrcTex, vec2i(sx, y), 0).rgb), Half3(0.0));
    }
  }

  workgroupBarrier();

  if (gid.x < dstDims.x && gid.y < dstDims.y) {
    let baseUvX = (f32(gid.x) + 0.5) / f32(dstDims.x);
    var sum = Half3(0.0);
    var weightSum : Half = Half(0.0);

    if (passIdx == 0) {
      let stride = texelSize.x * spread * 1.85;
      let tintInner = Half3(u.tint_inner_edge.xyz);
      let edgeStart = Half(u.tint_inner_edge.w);
      let tintOuter = Half3(u.tint_outer_mix.xyz);
      let mixWeight = Half(u.tint_outer_mix.w);

      // Center tap (i = 0: w = 1.22, af = 0.0 -> pure tintInner)
      sum = sampleSharedRow(baseUvX, srcWF, srcMaxX, baseX, maxIdx) * (tintInner * Half(1.22));
      weightSum = Half(1.22);

      // Symmetric +/-i taps with precomputed Lorentzian + Gaussian optical weights
      // Fold smoothstep(edgeStart, 1.0, af) * mixWeight and tint*w once per tap
      let tintDelta = (tintOuter - tintInner) * mixWeight;
      let invEdgeSpan = Half(1.0) / max(Half(1.0) - edgeStart, Half(1e-4));
      let t01 = clamp((Half(1.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t02 = clamp((Half(2.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t03 = clamp((Half(3.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t04 = clamp((Half(4.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t05 = clamp((Half(5.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t06 = clamp((Half(6.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t07 = clamp((Half(7.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t08 = clamp((Half(8.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t09 = clamp((Half(9.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t10 = clamp((Half(10.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      let t11 = clamp((Half(11.0 / 12.0) - edgeStart) * invEdgeSpan, Half(0.0), Half(1.0));
      pass0SymPair(baseUvX, stride *  1.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.979397), (tintInner + tintDelta * (t01 * t01 * (Half(3.0) - Half(2.0) * t01))) * Half(0.979397), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  2.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.772506), (tintInner + tintDelta * (t02 * t02 * (Half(3.0) - Half(2.0) * t02))) * Half(0.772506), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  3.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.601504), (tintInner + tintDelta * (t03 * t03 * (Half(3.0) - Half(2.0) * t03))) * Half(0.601504), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  4.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.465819), (tintInner + tintDelta * (t04 * t04 * (Half(3.0) - Half(2.0) * t04))) * Half(0.465819), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  5.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.360666), (tintInner + tintDelta * (t05 * t05 * (Half(3.0) - Half(2.0) * t05))) * Half(0.360666), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  6.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.279940), (tintInner + tintDelta * (t06 * t06 * (Half(3.0) - Half(2.0) * t06))) * Half(0.279940), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  7.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.218081), (tintInner + tintDelta * (t07 * t07 * (Half(3.0) - Half(2.0) * t07))) * Half(0.218081), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  8.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.170607), (tintInner + tintDelta * (t08 * t08 * (Half(3.0) - Half(2.0) * t08))) * Half(0.170607), &sum, &weightSum);
      pass0SymPair(baseUvX, stride *  9.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.134072), (tintInner + tintDelta * (t09 * t09 * (Half(3.0) - Half(2.0) * t09))) * Half(0.134072), &sum, &weightSum);
      pass0SymPair(baseUvX, stride * 10.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.105867), (tintInner + tintDelta * (t10 * t10 * (Half(3.0) - Half(2.0) * t10))) * Half(0.105867), &sum, &weightSum);
      pass0SymPair(baseUvX, stride * 11.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.084022), (tintInner + tintDelta * (t11 * t11 * (Half(3.0) - Half(2.0) * t11))) * Half(0.084022), &sum, &weightSum);
      pass0SymPair(baseUvX, stride * 12.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.067049), (tintInner + tintDelta) * Half(0.067049), &sum, &weightSum);
    } else {
      let stride = texelSize.x * spread * 5.2;

      // Center tap (i = 0: w = 1.16)
      sum = max(sampleSharedRow(baseUvX, srcWF, srcMaxX, baseX, maxIdx), Half3(0.0)) * Half(1.16);
      weightSum = Half(1.16);

      // Symmetric +/-i taps with precomputed double-exponential weights
      pass1SymPair(baseUvX, stride *  1.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.928934), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  2.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.746270), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  3.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.601646), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  4.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.486939), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  5.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.395778), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  6.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.323165), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  7.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.265178), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  8.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.218739), &sum, &weightSum);
      pass1SymPair(baseUvX, stride *  9.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.181428), &sum, &weightSum);
      pass1SymPair(baseUvX, stride * 10.0, srcWF, srcMaxX, baseX, maxIdx, Half(0.151345), &sum, &weightSum);
    }

    textureStore(uDstTex, gid.xy, vec4f(vec3f(sum / max(weightSum, Half(1e-4))), 1.0));
  }
}
