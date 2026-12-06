// Compute 3D reduction over the baked uEnergyVol to integrate weak/null energy condition (T_00)
// violations, positive normal energy, peak |T_00|, and horizon blueshift hazard into a 16-byte result.

struct WarpReduceParams {
  gridExtent_R_sigma_vs : vec4<f32>, // (gridExtent, R, sigma, v_s)
  meta_metric_pad       : vec4<f32>, // (float(gridSize), float(metricType), 0.0, 0.0)
};

@group(0) @binding(0) var<uniform> params       : WarpReduceParams;
@group(0) @binding(1) var uShiftVol            : texture_3d<f32>;
@group(0) @binding(2) var uEnergyVol           : texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> bPartials : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> bResult   : vec4<f32>;

var<workgroup> wgAccum : array<vec4<f32>, 64>;

@compute @workgroup_size(4, 4, 4)
fn cs_reduce_tiles(
  @builtin(workgroup_id) wid        : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
  @builtin(local_invocation_index) lidx : u32,
  @builtin(num_workgroups) numWg    : vec3<u32>
) {
  let dims = textureDimensions(uEnergyVol);
  let extent = max(params.gridExtent_R_sigma_vs.x, 2.0);
  let v_s = max(params.gridExtent_R_sigma_vs.w, 0.0);
  let dx = (2.0 * extent) / max(f32(dims.x), 1.0);
  let dV = dx * dx * dx;

  // Dispatch (6, 6, 6) * workgroup_size(4, 4, 4) => global stride (24, 24, 24) covers 96x96x96 in 4x4x4 steps
  let stride = numWg * vec3<u32>(4u, 4u, 4u);
  let startCoord = wid * vec3<u32>(4u, 4u, 4u) + lid;

  var negSum = 0.0;
  var posSum = 0.0;
  var peakAbsT00 = 0.0;
  var peakHazard = 0.0;

  for (var z: u32 = startCoord.z; z < dims.z; z += stride.z) {
    for (var y: u32 = startCoord.y; y < dims.y; y += stride.y) {
      for (var x: u32 = startCoord.x; x < dims.x; x += stride.x) {
        let ev = textureLoad(uEnergyVol, vec3<u32>(x, y, z), 0);
        let sv = textureLoad(uShiftVol, vec3<u32>(x, y, z), 0);
        let t00 = ev.x;
        let theta = ev.y;
        let kSq = max(ev.z, 0.0);

        if (t00 < 0.0) {
          negSum += t00 * dV;
        } else {
          posSum += t00 * dV;
        }
        peakAbsT00 = max(peakAbsT00, abs(t00));
        let betaMag = length(sv.xyz);
        let hazard = (1.0 + v_s) * (abs(theta) + sqrt(kSq) * 0.25) * (1.0 + betaMag * 0.25);
        peakHazard = max(peakHazard, hazard);
      }
    }
  }

  wgAccum[lidx] = vec4<f32>(negSum, posSum, peakAbsT00, peakHazard);
  workgroupBarrier();

  for (var offset: u32 = 32u; offset > 0u; offset >>= 1u) {
    if (lidx < offset) {
      let a = wgAccum[lidx];
      let b = wgAccum[lidx + offset];
      wgAccum[lidx] = vec4<f32>(a.x + b.x, a.y + b.y, max(a.z, b.z), max(a.w, b.w));
    }
    workgroupBarrier();
  }

  if (lidx == 0u) {
    let wgLinear = (wid.z * numWg.y + wid.y) * numWg.x + wid.x;
    bPartials[wgLinear] = wgAccum[0];
  }
}

var<workgroup> wgFinal : array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_reduce_final(@builtin(local_invocation_index) lidx : u32) {
  let count = arrayLength(&bPartials);
  var v = vec4<f32>(0.0);
  var i = lidx;
  while (i < count) {
    let p = bPartials[i];
    v = vec4<f32>(v.x + p.x, v.y + p.y, max(v.z, p.z), max(v.w, p.w));
    i += 256u;
  }
  wgFinal[lidx] = v;
  workgroupBarrier();

  for (var offset: u32 = 128u; offset > 0u; offset >>= 1u) {
    if (lidx < offset) {
      let a = wgFinal[lidx];
      let b = wgFinal[lidx + offset];
      wgFinal[lidx] = vec4<f32>(a.x + b.x, a.y + b.y, max(a.z, b.z), max(a.w, b.w));
    }
    workgroupBarrier();
  }

  if (lidx == 0u) {
    bResult = wgFinal[0];
  }
}
