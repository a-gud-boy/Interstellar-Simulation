// @shader-f16-aliases
alias Half = f32;
alias Half3 = vec3<f32>;
alias Half4 = vec4<f32>;

// xy=texelSize, z=useKaris (0.0 or 1.0), w=0.0
@group(0) @binding(0) var<uniform> u: vec4f;
@group(0) @binding(1) var uSrcTex: texture_2d<f32>;
@group(0) @binding(2) var sLinear: sampler;
@group(0) @binding(3) var uDstTex: texture_storage_2d<rgba16float, write>;

var<workgroup> sEven: array<Half3, 100>;
var<workgroup> sOdd: array<Half3, 81>;

fn luminance(c: Half3) -> Half {
  return dot(c, Half3(0.2126, 0.7152, 0.0722));
}

fn karisWeight(c: Half3) -> Half {
  return Half(1.0) / (Half(1.0) + luminance(max(c, Half3(0.0))));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(global_invocation_id) gid: vec3u
) {
  let dstDims = textureDimensions(uDstTex);
  let invDst = 1.0 / vec2f(dstDims);
  let wgOrigin = vec2f(wid.xy * vec2u(8u));
  let flatIdx = lid.y * 8u + lid.x;

  for (var idx = flatIdx; idx < 100u; idx += 64u) {
    let ex = idx % 10u;
    let ey = idx / 10u;
    let uv = clamp((wgOrigin + vec2f(f32(ex) - 0.5, f32(ey) - 0.5)) * invDst, vec2f(0.0), vec2f(1.0));
    sEven[idx] = Half3(textureSampleLevel(uSrcTex, sLinear, uv, 0.0).rgb);
  }

  for (var idx = flatIdx; idx < 81u; idx += 64u) {
    let ox = idx % 9u;
    let oy = idx / 9u;
    let uv = clamp((wgOrigin + vec2f(f32(ox), f32(oy))) * invDst, vec2f(0.0), vec2f(1.0));
    sOdd[idx] = Half3(textureSampleLevel(uSrcTex, sLinear, uv, 0.0).rgb);
  }

  workgroupBarrier();

  if (gid.x < dstDims.x && gid.y < dstDims.y) {
    let r0 = lid.y * 10u + lid.x;
    let r1 = (lid.y + 1u) * 10u + lid.x;
    let r2 = (lid.y + 2u) * 10u + lid.x;

    let g = sEven[r0];
    let h = sEven[r0 + 1u];
    let i = sEven[r0 + 2u];

    let d = sEven[r1];
    let e = sEven[r1 + 1u];
    let f = sEven[r1 + 2u];

    let a = sEven[r2];
    let b = sEven[r2 + 1u];
    let c = sEven[r2 + 2u];

    let o0 = lid.y * 9u + lid.x;
    let o1 = (lid.y + 1u) * 9u + lid.x;
    let l = sOdd[o0];
    let m = sOdd[o0 + 1u];
    let j = sOdd[o1];
    let k = sOdd[o1 + 1u];

    let g0 = Half(0.25) * (j + k + l + m);
    let g1 = Half(0.25) * (a + b + d + e);
    let g2 = Half(0.25) * (b + c + e + f);
    let g3 = Half(0.25) * (d + e + g + h);
    let g4 = Half(0.25) * (e + f + h + i);

    var color: Half3;
    if (u.z > 0.5) {
      let w0 = Half(0.500) * karisWeight(g0);
      let w1 = Half(0.125) * karisWeight(g1);
      let w2 = Half(0.125) * karisWeight(g2);
      let w3 = Half(0.125) * karisWeight(g3);
      let w4 = Half(0.125) * karisWeight(g4);
      color = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, Half(1e-4));
    } else {
      color = g0 * Half(0.500) + (g1 + g2 + g3 + g4) * Half(0.125);
    }

    textureStore(uDstTex, gid.xy, vec4f(vec3f(max(color, Half3(0.0))), 1.0));
  }
}
