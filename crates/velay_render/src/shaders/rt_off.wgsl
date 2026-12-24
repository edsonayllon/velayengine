// Stands in for rt.wgsl on devices without ray queries: nothing is traced, so all light arrives.

fn rt_light(world_pos: vec3f, n: vec3f, pixel: vec2f) -> vec2f {
    return vec2f(1.0);
}

fn rt_sun_at(p: vec3f, pixel: vec2f) -> f32 {
    return 1.0;
}

fn rt_sun_in_air(p: vec3f) -> f32 {
    return 1.0;
}

fn rt_sun_only(world_pos: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    return 1.0;
}
