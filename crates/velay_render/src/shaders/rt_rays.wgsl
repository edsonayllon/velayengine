// What blocks the light, found with the card's ray queries (see rt_core.wgsl).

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
        rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0x1u, 0.0, 1.0e5, origin, dir));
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
        rayQueryInitialize(&rq, scene_tlas, RayDesc(RAY_FLAG_NONE, 0x1u, 0.0, radius, origin, dir));
        while (rayQueryProceed(&rq)) {}
        let hit = rayQueryGetCommittedIntersection(&rq);
        if (hit.kind != RAY_QUERY_INTERSECTION_NONE) {
            let near = 1.0 - hit.t / radius;
            blocked += near * (2.0 - near);
        }
    }
    return 1.0 - blocked / f32(max(rays, 1u));
}
