// What stands behind something else is left out of the camera's draws (cull.rs). The largest solid things
// are drawn in depth alone; that depth is halved again and again (cull_depth.wgsl), each texel keeping
// the farthest of its four; and every instance whose box lies wholly behind the farthest depth over its place on the screen
// is dropped. The rest are written close together, in the order they had, for indirect draws. (Prefixed
// with common.wgsl at build time.)

struct Cull {
    view_proj: mat4x4f,
    // xy the depth's size in pixels, zw one pixel as a share of it
    size: vec4f,
    // x where the camera's list begins in `indices`, y how long it is, z where what is seen of it goes,
    // w how many draws there are
    list: vec4u,
}

struct Drawn {
    lo: vec3f,  // the model's box; none (lo > hi) where only the sphere is to be trusted
    first: u32, // its place in the camera's list
    hi: vec3f,
    count: u32,
}

@group(0) @binding(0) var<uniform> cull: Cull;
@group(0) @binding(4) var<storage, read> spheres: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> indices: array<u32>;
@group(0) @binding(11) var<storage, read> draws: array<Drawn>;
// For each of the list, which draw it is of.
@group(0) @binding(7) var<storage, read> owners: array<u32>;
// For each of the list whether it is seen; then how many before it are, and one more for the end; then
// the same for each 64 of it.
@group(0) @binding(8) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> args: array<u32>;
@group(0) @binding(10) var depths: texture_2d<f32>;

// Whether any of the box `lo` to `hi`, placed by the rows `r`, can be seen past the depths.
fn in_sight(lo: vec3f, hi: vec3f, r: mat3x4f) -> bool {
    // How a point's depth and distance change with a step away from the eye.
    let vp = transpose(cull.view_proj);
    let step_z = length(vp[2].xyz);
    let step_w = length(vp[3].xyz);
    var a = vec2f(1e9);
    var b = vec2f(-1e9);
    var near = 1.0;
    for (var k = 0u; k < 8u; k++) {
        // (The way `model_point` goes, whose depths these are compared with.)
        let p = vec4f(select(lo, hi, vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u)), 1.0);
        let at = vec3f(dot(r[0], p), dot(r[1], p), dot(r[2], p));
        var c = cull.view_proj * vec4f(at, 1.0);
        // Nearer by a few steps of what a number that large can tell apart: a box that lies in its own
        // surface isn't behind it.
        let slack = 1e-6 * max(max(abs(at.x), abs(at.y)), max(abs(at.z), 1.0));
        c.z -= step_z * slack;
        c.w -= step_w * slack;
        // Some of it is beside or behind the eye.
        if (c.w < 1e-4 || c.z < 0.0) {
            return true;
        }
        let q = c.xyz / c.w;
        a = min(a, q.xy);
        b = max(b, q.xy);
        near = min(near, q.z);
    }
    // On the picture, y down, and a pixel wider, for what rounding does to an edge.
    let least = vec2f(a.x, -b.y) * 0.5 + 0.5 - cull.size.zw;
    let most = vec2f(b.x, -a.y) * 0.5 + 0.5 + cull.size.zw;
    if (any(least >= vec2f(1.0)) || any(most <= vec2f(0.0))) {
        return false;
    }
    let u = clamp(least, vec2f(0.0), vec2f(1.0));
    let v = clamp(most, vec2f(0.0), vec2f(1.0));
    // The level at which it covers no more than five texels each way.
    let whole_size = vec2f(textureDimensions(depths, 0));
    let wide = max((v.x - u.x) * whole_size.x, (v.y - u.y) * whole_size.y);
    let level = clamp(i32(ceil(log2(max(wide, 1.0)))) - 2, 0, i32(textureNumLevels(depths)) - 1);
    // (Not asked of the texture, whose answer for a level is wrong on some drivers: Mesa's llvmpipe.)
    let size = max(vec2i(whole_size) >> vec2u(u32(level)), vec2i(1));
    let first = clamp(vec2i(floor(u * vec2f(size))), vec2i(0), size - 1);
    let last = clamp(vec2i(floor(v * vec2f(size))), vec2i(0), size - 1);
    // (And a few of the depth's own steps.)
    near -= 3e-7;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            if (textureLoad(depths, vec2i(x, y), level).r >= near) {
                return true;
            }
        }
    }
    return false;
}

fn seen(at: u32) -> bool {
    let i = indices[cull.list.x + at];
    let d = draws[owners[at]];
    let inst = instances[i];
    // What bends in the wind or takes another shape has only its sphere.
    if (d.lo.x > d.hi.x || inst.params.z < 0.0 || any(inst.wind.xy != vec2f(0.0)) || inst.wind.z < 0.0) {
        let s = spheres[i];
        return in_sight(s.xyz - s.w, s.xyz + s.w, mat3x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0));
    }
    return in_sight(d.lo, d.hi, mat3x4f(inst.row0, inst.row1, inst.row2));
}

var<workgroup> found: atomic<u32>;

@compute @workgroup_size(64)
fn cs_look(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) here: u32,
    @builtin(workgroup_id) group: vec3u,
) {
    let n = cull.list.y;
    if (id.x < n) {
        let is = u32(seen(id.x));
        atomicStore(&work[id.x], is);
        atomicAdd(&found, is);
    }
    workgroupBarrier();
    if (here == 0u) {
        atomicStore(&work[2u * n + 1u + group.x], atomicLoad(&found));
    }
}

// (One after the other: there is one for each 64 things.)
@compute @workgroup_size(1)
fn cs_add() {
    let n = cull.list.y;
    var sum = 0u;
    for (var g = 0u; g <= n / 64u; g++) {
        let at = 2u * n + 1u + g;
        let more = atomicLoad(&work[at]);
        atomicStore(&work[at], sum);
        sum += more;
    }
}

@compute @workgroup_size(64)
fn cs_count(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u) {
    let n = cull.list.y;
    if (id.x > n) {
        return;
    }
    var before = atomicLoad(&work[2u * n + 1u + group.x]);
    for (var k = group.x * 64u; k < id.x; k++) {
        before += atomicLoad(&work[k]);
    }
    atomicStore(&work[n + id.x], before);
}

@compute @workgroup_size(64)
fn cs_pack(@builtin(global_invocation_id) id: vec3u) {
    let n = cull.list.y;
    if (id.x >= n || atomicLoad(&work[id.x]) == 0u) {
        return;
    }
    let first = draws[owners[id.x]].first;
    let to = first + atomicLoad(&work[n + id.x]) - atomicLoad(&work[n + first]);
    indices[cull.list.z + to] = indices[cull.list.x + id.x];
}

// How many of each draw are left: the second number of its arguments.
@compute @workgroup_size(64)
fn cs_draws(@builtin(global_invocation_id) id: vec3u) {
    let n = cull.list.y;
    if (id.x >= cull.list.w) {
        return;
    }
    let d = draws[id.x];
    args[id.x * 5u + 1u] = atomicLoad(&work[n + d.first + d.count]) - atomicLoad(&work[n + d.first]);
}
