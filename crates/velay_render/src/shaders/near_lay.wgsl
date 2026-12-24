// The last two passes of near.rs, after near_common.wgsl: the 4 by 4 neighbours that each looked their
// own way are taken together, then added to the full picture.

// What the pass before made: how much light is gained or lost, and for the last pass the picture as
// it was, both as means over the same neighbours.
@group(1) @binding(3) var near_change: texture_2d<f32>;
@group(1) @binding(4) var near_mean: texture_2d<f32>;

// The pixel of the whole picture a pixel at half size stands for (`fs_near`).
fn full_px(half_px: vec2i) -> vec2i {
    return min(half_px * 2 + 1, near_size() - 1);
}

struct Spread {
    @location(0) change: vec4f,
    @location(1) mean: vec4f,
}

@fragment
fn fs_spread(@builtin(position) clip: vec4f) -> Spread {
    let half_px = vec2i(clip.xy);
    let px = full_px(half_px);
    let p = seen_at(px);
    let own = textureLoad(near_change, half_px, 0).rgb;
    let shown = textureLoad(near_picture, px, 0).rgb;
    if (p.w == 0.0) {
        return Spread(vec4f(own, 1.0), vec4f(shown, 1.0));
    }
    let n = faces(px, p.xyz);
    let last = vec2i(textureDimensions(near_change)) - 1;
    var sum = own * 1e-3;
    var mean = shown * 1e-3;
    var weight = 1e-3;
    for (var y = -2; y < 2; y++) {
        for (var x = -2; x < 2; x++) {
            let at = clamp(half_px + vec2i(x, y), vec2i(0), last);
            let from_px = full_px(at);
            let w = same_surface(seen_at(from_px), p.xyz, n);
            sum += textureLoad(near_change, at, 0).rgb * w;
            mean += textureLoad(near_picture, from_px, 0).rgb * w;
            weight += w;
        }
    }
    return Spread(vec4f(sum / weight, 1.0), vec4f(mean / weight, 1.0));
}

@fragment
fn fs_lay(@builtin(position) clip: vec4f) -> @location(0) vec4f {
    let px = vec2i(clip.xy);
    let p = seen_at(px);
    if (p.w == 0.0) {
        discard;
    }
    let n = faces(px, p.xyz);
    let last = vec2i(textureDimensions(near_change)) - 1;
    // Between the four pixels at half size round it: they stand on every other one of its own. (And
    // half of one up and left, by which taking 4 by 4 of them together moved each.)
    let at = (vec2f(px) - 1.0) * 0.5 + 0.5;
    let first = vec2i(floor(at));
    let f = at - vec2f(first);
    var sum = vec3f(0.0);
    var mean = vec3f(0.0);
    var weight = 0.0;
    for (var k = 0; k < 4; k++) {
        let step = vec2i(k & 1, k >> 1u);
        let h = clamp(first + step, vec2i(0), last);
        let w = (mix(1.0 - f.x, f.x, f32(step.x)) * mix(1.0 - f.y, f.y, f32(step.y)) + 1e-3)
            * same_surface(seen_at(full_px(h)), p.xyz, n);
        sum += textureLoad(near_change, h, 0).rgb * w;
        mean += textureLoad(near_mean, h, 0).rgb * w;
        weight += w;
    }
    if (weight <= 0.0) {
        discard;
    }
    // More where the surface is lighter than round it, less where it is darker, as its colour gives
    // back light; but not by more than that, for the light on it may differ too, at a shadow's edge.
    let shown = textureLoad(near_picture, px, 0).rgb;
    let own = clamp(shown * weight / max(mean, vec3f(1e-9)), vec3f(0.0), vec3f(1.5));
    return vec4f(max(sum / weight * own, -shown), 0.0);
}
