// The triangles of finely made models that this frame draws (fine.rs): the chosen clusters' corners are copied one
// after the other into the indices that the draws read. Then, where the depth of what stands before them is known,
// the corners of those that lie wholly behind it are all made one, which leaves no triangle. (Followed by sight.wgsl
// at build time.)

struct Cull {
    view_proj: mat4x4f,
    size: vec4f,
}

struct Cluster {
    // About it, in the world.
    sphere: vec4f,
    // Its first corner in `own`, and in `corners`.
    first: u32,
    to: u32,
    triangles: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> cull: Cull;
// The place in `clusters` of the first of this run, and how many it has.
@group(0) @binding(1) var<uniform> run: vec4u;
@group(0) @binding(2) var<storage, read> clusters: array<Cluster>;
@group(0) @binding(3) var<storage, read_write> corners: array<u32>;
@group(0) @binding(4) var<storage, read> own: array<u32>;
@group(0) @binding(5) var depths: texture_2d<f32>;

// A group for each cluster, and one of it for each triangle.
@compute @workgroup_size(MOST_TRIANGLES)
fn cs_lay(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) k: u32) {
    let at = group.x + group.y * ROW;
    if (at >= run.y) {
        return;
    }
    let c = clusters[run.x + at];
    if (k < c.triangles) {
        for (var j = 0u; j < 3u; j++) {
            corners[c.to + k * 3u + j] = own[c.first + k * 3u + j];
        }
    }
}

@compute @workgroup_size(64)
fn cs_hide(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= run.y) {
        return;
    }
    let c = clusters[run.x + id.x];
    let s = c.sphere;
    let as_it_is = mat3x4f(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    if (!in_sight(s.xyz - s.w, s.xyz + s.w, as_it_is)) {
        for (var k = 0u; k < c.triangles * 3u; k++) {
            corners[c.to + k] = 0u;
        }
    }
}
