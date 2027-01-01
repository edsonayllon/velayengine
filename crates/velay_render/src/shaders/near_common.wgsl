// What the passes of near.rs share: the scene's depth, and where the point behind a pixel is.

struct Near {
    inv: mat4x4f, // from the picture back to the world, as seen from the eye (which is at 0)
    right: vec4f, // xyz the camera's right, w how strongly surfaces shade each other
    up: vec4f,    // xyz its up, w how far they look for others, in metres
    fwd: vec4f,   // xyz where it looks, w how much light they throw on each other
    // x how strong the sun's small shadows are, y how long; z pixels a metre is high, a metre away
    // (or anywhere, in an orthographic view), w 1 in an orthographic view
    more: vec4f,
}

@group(1) @binding(0) var<uniform> near: Near;
@group(1) @binding(1) var near_depth: texture_depth_multisampled_2d;
// The lit scene, before any of this.
@group(1) @binding(2) var near_picture: texture_2d<f32>;

@vertex
fn vs_near(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn near_size() -> vec2i {
    return vec2i(textureDimensions(near_depth));
}

// xyz where what a pixel shows is, from the eye; w 0 where it shows nothing.
fn seen_at(px: vec2i) -> vec4f {
    let size = near_size();
    let q = clamp(px, vec2i(0), size - 1);
    let d = textureLoad(near_depth, q, 0);
    let uv = (vec2f(q) + 0.5) / vec2f(size);
    let p = near.inv * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    return vec4f(p.xyz / p.w, select(1.0, 0.0, d >= 1.0));
}

// The lit scene at a pixel. (Its light is kept in half floats, in which a glint may be infinite: the
// difference of two such is no number, and would spread as black squares.)
fn picture_at(px: vec2i) -> vec3f {
    return clamp(textureLoad(near_picture, px, 0).rgb, vec3f(0.0), vec3f(6e4));
}

fn depth_at(px: vec2i) -> f32 {
    return textureLoad(near_depth, clamp(px, vec2i(0), near_size() - 1), 0);
}

// The way to the next pixel along `step` on the surface behind `px`, by whichever of the two sides lies
// on it. A flat surface's depth runs evenly over the picture, so that is the side whose next two
// pixels point straight at this one's depth.
fn along(px: vec2i, p: vec3f, step: vec2i) -> vec3f {
    let here = depth_at(px);
    let back = abs(2.0 * depth_at(px - step) - depth_at(px - 2 * step) - here);
    let on = abs(2.0 * depth_at(px + step) - depth_at(px + 2 * step) - here);
    let size = near_size();
    if ((back < on && all(px - step >= vec2i(0))) || any(px + step >= size)) {
        return p - seen_at(px - step).xyz;
    }
    return seen_at(px + step).xyz - p;
}

// Which way the surface behind a pixel faces.
fn faces(px: vec2i, p: vec3f) -> vec3f {
    let n = cross(along(px, p, vec2i(0, 1)), along(px, p, vec2i(1, 0)));
    return n / max(length(n), 1e-20);
}

// How far away a point is for the size of a pixel there: its depth, or 1 in an orthographic view.
fn depth_of(p: vec3f) -> f32 {
    return select(max(dot(p, near.fwd.xyz), 1e-4), 1.0, near.more.w > 0.5);
}

// How much a pixel's neighbour that shows `q` has to do with the surface at `p` that faces `n`.
fn same_surface(q: vec4f, p: vec3f, n: vec3f) -> f32 {
    let pixel = depth_of(p) / near.more.z;
    return q.w * max(1.0 - abs(dot(q.xyz - p, n)) / (pixel * 4.0 + 1e-5), 0.0);
}
