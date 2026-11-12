// Ray casting shared by the scene shader (rt.wgsl) and the half-resolution trace pass
// (trace.wgsl). Each of those declares `scene_tlas` at its own binding.
//
// No frame-to-frame accumulation: each pixel turns one fixed sample pattern by a per-pixel angle,
// so a still view is the same every frame (and captures are repeatable) and what noise is left
// is an even dither, not a flicker.

const GOLDEN_ANGLE: f32 = 2.39996323;

// Interleaved gradient noise (Jimenez 2014): 0..1, evenly spread over any small pixel block.
fn rt_noise(pixel: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
}

// Two unit vectors square to `n` and each other.
fn rt_basis(n: vec3f) -> mat2x3f {
    let t = normalize(cross(n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9)));
    return mat2x3f(t, cross(n, t));
}

// The share of the sun's disc seen from `origin`, 0 (in shadow) to 1. `l` points at the sun and
// `tan_radius` is the tangent of its angular radius. A `count` of 0 casts nothing and answers 1.
fn rt_trace_sun(origin: vec3f, l: vec3f, tan_radius: f32, count: u32, pixel: vec2f) -> f32 {
    let rays = min(count, 16u);
    let basis = rt_basis(l);
    let turn = rt_noise(pixel) * 6.2831853;
    var lit = 0.0;
    // Declared once, outside the loop: Metal can't re-create a query each time round.
    var rq: ray_query;
    for (var k = 0u; k < rays; k++) {
        // A Vogel spiral over the sun's disc.
        let r = sqrt((f32(k) + 0.5) / f32(rays)) * tan_radius;
        let a = f32(k) * GOLDEN_ANGLE + turn;
        let dir = normalize(l + (basis[0] * cos(a) + basis[1] * sin(a)) * r);
        rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, 1.0e5, origin, dir));
        while (rayQueryProceed(&rq)) {}
        if (rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE) {
            lit += 1.0;
        }
    }
    return select(1.0, lit / f32(rays), rays > 0u);
}

// How open the hemisphere over a surface facing `n` is, 1 (nothing near) to 0: cosine-weighted
// rays out to `radius`, each hit counting for more the nearer it is. A `count` of 0 casts
// nothing and answers 1.
fn rt_trace_ao(origin: vec3f, n: vec3f, radius: f32, count: u32, pixel: vec2f) -> f32 {
    let rays = min(count, 16u);
    let basis = rt_basis(n);
    let turn = rt_noise(pixel + vec2f(37.0, 17.0)) * 6.2831853;
    var blocked = 0.0;
    var rq: ray_query;
    for (var k = 0u; k < rays; k++) {
        let u = (f32(k) + 0.5) / f32(rays);
        let r = sqrt(u);
        let a = f32(k) * GOLDEN_ANGLE + turn;
        let dir = normalize((basis[0] * cos(a) + basis[1] * sin(a)) * r + n * sqrt(1.0 - u));
        rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_NONE, 0xFFu, 0.0, radius, origin, dir));
        while (rayQueryProceed(&rq)) {}
        let hit = rayQueryGetCommittedIntersection(&rq);
        if (hit.kind != RAY_QUERY_INTERSECTION_NONE) {
            let near = 1.0 - hit.t / radius;
            blocked += near * (2.0 - near);
        }
    }
    return 1.0 - blocked / f32(max(rays, 1u));
}

// A unit vector in two 0..1 numbers (octahedral), and back.
fn rt_pack_normal(n: vec3f) -> vec2f {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let q = select(p, (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)), n.z < 0.0);
    return q * 0.5 + 0.5;
}

fn rt_unpack_normal(e: vec2f) -> vec3f {
    let f = e * 2.0 - 1.0;
    var n = vec3f(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}
