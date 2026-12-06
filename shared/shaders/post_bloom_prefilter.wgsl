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

struct BloomPrefilterUniforms {
  texelSize_thresh_knee : vec4f, // xy=texelSize, z=threshold, w=knee
  clampMax_pad          : vec4f, // x=clampMax
};

@group(0) @binding(0) var<uniform> u: BloomPrefilterUniforms;
@group(0) @binding(1) var uSrcTex: texture_2d<f32>;
@group(0) @binding(2) var sLinear: sampler;
@group(0) @binding(3) var uDstTex: texture_storage_2d<rgba16float, write>;

var<workgroup> sTile: array<Half4, 256>;

fn sanitizeSample(c: vec3f) -> Half3 {
  return Half3(clamp(sanitizeVec3Zero(c), vec3f(0.0), vec3f(u.clampMax_pad.x)));
}

fn luminance(c: Half3) -> Half {
  return dot(c, Half3(0.2126, 0.7152, 0.0722));
}

fn softKneeThreshold(color: Half3) -> Half3 {
  let thresh = Half(u.texelSize_thresh_knee.z);
  let kneeFrac = Half(u.texelSize_thresh_knee.w);
  let br = max(color.r, max(color.g, color.b));
  let knee = max(thresh * kneeFrac, Half(1e-4));
  let soft = clamp(br - thresh + knee, Half(0.0), Half(2.0) * knee);
  let softTerm = (soft * soft) / (Half(4.0) * knee + Half(1e-4));
  let contrib = max(softTerm, br - thresh) / max(br, Half(1e-4));
  return color * max(contrib, Half(0.0));
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u
) {
  let dstDims = textureDimensions(uDstTex);
  let outCoord = wid.xy * vec2u(8u) + (lid.xy >> vec2u(1u));
  let baseUv = (vec2f(outCoord) + vec2f(0.5)) / vec2f(dstDims);
  let offset = (vec2f(f32(lid.x & 1u), f32(lid.y & 1u)) - vec2f(0.5)) * u.texelSize_thresh_knee.xy;
  let sampleUv = clamp(baseUv + offset, vec2f(0.0), vec2f(1.0));

  let c = softKneeThreshold(sanitizeSample(textureSampleLevel(uSrcTex, sLinear, sampleUv, 0.0).rgb));
  let w = Half(1.0) / (Half(1.0) + luminance(c));
  sTile[lid.y * 16u + lid.x] = Half4(c * w, w);

  workgroupBarrier();

  if ((lid.x & 1u) == 0u && (lid.y & 1u) == 0u && outCoord.x < dstDims.x && outCoord.y < dstDims.y) {
    let idx = lid.y * 16u + lid.x;
    let sum = sTile[idx] + sTile[idx + 1u] + sTile[idx + 16u] + sTile[idx + 17u];
    let result = sum.rgb / max(sum.a, Half(1e-4));
    textureStore(uDstTex, outCoord, vec4f(vec3f(max(result, Half3(0.0))), 1.0));
  }
}
