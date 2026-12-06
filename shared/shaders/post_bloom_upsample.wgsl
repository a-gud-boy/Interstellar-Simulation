// @shader-f16-aliases
alias Half = f32;
alias Half3 = vec3<f32>;
alias Half4 = vec4<f32>;

// xy=texelSize, z=filterRadius, w=mipWeight
@group(0) @binding(0) var<uniform> u: vec4f;
@group(0) @binding(1) var uLowTex: texture_2d<f32>;
@group(0) @binding(2) var uHighTex: texture_2d<f32>;
@group(0) @binding(3) var uDstTex: texture_storage_2d<rgba16float, write>;

var<workgroup> sLow: array<Half3, 196>;

fn sampleSharedLow(uv: vec2f, lowDimsF: vec2f, lowMaxI: vec2i, lowOrigin: vec2i) -> Half3 {
  let p = clamp(clamp(uv, vec2f(0.0), vec2f(1.0)) * lowDimsF - vec2f(0.5), vec2f(0.0), lowDimsF - vec2f(1.0));
  let i0 = vec2i(floor(p));
  let i1 = min(i0 + vec2i(1), lowMaxI);
  let f = p - vec2f(i0);
  let fx = Half(f.x);
  let fy = Half(f.y);
  let l0 = clamp(i0 - lowOrigin, vec2i(0), vec2i(13));
  let l1 = clamp(i1 - lowOrigin, vec2i(0), vec2i(13));

  let s00 = sLow[u32(l0.y * 14 + l0.x)];
  let s10 = sLow[u32(l0.y * 14 + l1.x)];
  let s01 = sLow[u32(l1.y * 14 + l0.x)];
  let s11 = sLow[u32(l1.y * 14 + l1.x)];
  return mix(mix(s00, s10, fx), mix(s01, s11, fx), fy);
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(global_invocation_id) gid: vec3u
) {
  let dstDims = textureDimensions(uDstTex);
  let lowDims = textureDimensions(uLowTex);
  let lowDimsF = vec2f(lowDims);
  let lowMaxI = vec2i(lowDims) - vec2i(1);
  let d = u.xy * u.z;
  let uvMin = (vec2f(wid.xy * vec2u(16u)) + vec2f(0.5)) / vec2f(dstDims) - d;
  let lowOrigin = vec2i(floor(clamp(uvMin * lowDimsF - vec2f(0.5), vec2f(0.0), lowDimsF - vec2f(1.0))));

  let flatIdx = lid.y * 16u + lid.x;
  if (flatIdx < 196u) {
    let sx = i32(flatIdx % 14u);
    let sy = i32(flatIdx / 14u);
    let tc = clamp(lowOrigin + vec2i(sx, sy), vec2i(0), lowMaxI);
    sLow[flatIdx] = Half3(textureLoad(uLowTex, tc, 0).rgb);
  }

  workgroupBarrier();

  if (gid.x < dstDims.x && gid.y < dstDims.y) {
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dstDims);

    let a  = sampleSharedLow(uv + vec2f(-d.x,  d.y), lowDimsF, lowMaxI, lowOrigin);
    let b  = sampleSharedLow(uv + vec2f( 0.0,  d.y), lowDimsF, lowMaxI, lowOrigin);
    let c  = sampleSharedLow(uv + vec2f( d.x,  d.y), lowDimsF, lowMaxI, lowOrigin);

    let d1 = sampleSharedLow(uv + vec2f(-d.x,  0.0), lowDimsF, lowMaxI, lowOrigin);
    let e  = sampleSharedLow(uv,                     lowDimsF, lowMaxI, lowOrigin);
    let f  = sampleSharedLow(uv + vec2f( d.x,  0.0), lowDimsF, lowMaxI, lowOrigin);

    let g  = sampleSharedLow(uv + vec2f(-d.x, -d.y), lowDimsF, lowMaxI, lowOrigin);
    let h  = sampleSharedLow(uv + vec2f( 0.0, -d.y), lowDimsF, lowMaxI, lowOrigin);
    let i  = sampleSharedLow(uv + vec2f( d.x, -d.y), lowDimsF, lowMaxI, lowOrigin);

    let upsampled = (
      (a + c + g + i) +
      (b + d1 + f + h) * Half(2.0) +
      e * Half(4.0)
    ) * Half(1.0 / 16.0);

    let higher = Half3(textureLoad(uHighTex, vec2i(gid.xy), 0).rgb);
    let combined = max(higher + upsampled * Half(u.w), Half3(0.0));
    textureStore(uDstTex, gid.xy, vec4f(vec3f(combined), 1.0));
  }
}
