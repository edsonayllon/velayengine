// How much cloud stands over a place, 0 to 1: what the sky draws (weather.wgsl) and the ground is
// shaded by (scene.wgsl). Two readings of the noise veined stone is drawn from, at sizes that don't
// divide each other, so the sky doesn't repeat where anyone could see it.
//
// `sky` is x the cover, y and z the metres each reading repeats over, w a slow change; `drift` how
// far each has blown.
fn cloud_over(p: vec2f, sky: vec4f, drift: vec4f) -> f32 {
    let a = textureSampleLevel(vein_noise, vein_sampler, vec3f((p - drift.xy) / sky.y, sky.w), 0.0).r;
    let b = textureSampleLevel(vein_noise, vein_sampler, vec3f((p.yx - drift.wz) / sky.z, sky.w + 0.5), 0.0).g;
    // (The last of it closes the gaps.)
    let low = 0.74 - 0.62 * sky.x - 0.25 * pow(sky.x, 6.0);
    return smoothstep(low, low + 0.24, a * 0.6 + b * 0.4) * min(sky.x * 8.0, 1.0);
}
