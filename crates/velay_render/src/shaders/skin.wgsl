// Light that travels under skin (skin.rs): what falls on it is spread along the picture, across and then down, red
// the farthest, and the picture is changed by what that changes.

struct Skin {
    lens: vec4f, // x near, y far, z 1 without perspective, w pixels a metre spans one metre away (or anywhere, without)
    reach: vec4f, // x metres red light goes
}

@group(0) @binding(0) var<uniform> u: Skin;
@group(0) @binding(1) var light_tex: texture_2d<f32>; // rgb the light to spread, w 1 where there is skin
@group(0) @binding(2) var light_sampler: sampler;
@group(0) @binding(3) var own_tex: texture_2d<f32>;    // rgb its colour as the eye gets it, w how much light it lets in
@group(0) @binding(4) var skin_depth: texture_depth_2d;
@group(0) @binding(5) var before_tex: texture_2d<f32>; // the light before any of it was spread
@group(0) @binding(6) var scene_depth: texture_depth_multisampled_2d;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

// Metres in front of the camera, from a depth (0 near .. 1 far).
fn ahead(z: f32) -> f32 {
    if (u.lens.z > 0.5) {
        return mix(u.lens.x, u.lens.y, z);
    }
    return u.lens.x * u.lens.y / (u.lens.y - z * (u.lens.y - u.lens.x));
}

fn skin_at(p: vec2i) -> f32 {
    return ahead(textureLoad(skin_depth, clamp(p, vec2i(0), vec2i(textureDimensions(skin_depth)) - 1), 0));
}

const TAPS = 12.0;

// How many pixels the light goes here.
fn goes(p: vec2i, here: f32) -> f32 {
    return u.reach.x * textureLoad(own_tex, p, 0).w * u.lens.w / select(here, 1.0, u.lens.z > 0.5);
}

fn spread(at: vec2f, way: vec2f) -> vec3f {
    let p = vec2i(at);
    let here = skin_at(p);
    let middle = textureLoad(light_tex, p, 0).rgb;
    let long = goes(p, here);
    let size = vec2f(textureDimensions(light_tex));
    // Each colour falls off as a bell of its own. The taps lie closer together near the middle, where blue and green
    // have all of theirs, and each counts for as much of the line as it stands for.
    var sum = middle * 0.5;
    var all = vec3f(0.5);
    for (var i = 1.0; i <= TAPS; i += 1.0) {
        let t = i * i / (TAPS * TAPS);
        let weight = exp(-t * t * vec3f(4.5, 22.0, 72.0)) * 2.0 * i;
        for (var side = -1.0; side < 2.0; side += 2.0) {
            let q = at + way * (t * long * side);
            let there = textureSampleLevel(light_tex, light_sampler, q / size, 0.0);
            // Past the end of the skin, or on another fold of it nearer or farther than the light goes, the middle
            // stands in.
            let apart = abs(skin_at(vec2i(q)) - here) / max(u.reach.x, 1e-5);
            let same = there.w * (1.0 - smoothstep(0.5, 1.5, apart));
            sum += mix(middle, there.rgb / max(there.w, 1e-3), same) * weight;
            all += weight;
        }
    }
    return sum / all;
}

@fragment
fn fs_across(@builtin(position) at: vec4f) -> @location(0) vec4f {
    if (textureLoad(own_tex, vec2i(at.xy), 0).w <= 0.0) {
        discard;
    }
    return vec4f(spread(at.xy, vec2f(1.0, 0.0)), 1.0);
}

@fragment
fn fs_down(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let p = vec2i(at.xy);
    let own = textureLoad(own_tex, p, 0);
    if (own.w <= 0.0) {
        discard;
    }
    let here = skin_at(p);
    // Less than a pixel: too far away to see.
    let seen = smoothstep(0.7, 1.5, goes(p, here));
    // Something stands before it. (The scene's depth is of another point of the pixel: as far off as the skin slopes.)
    let slope = min(abs(skin_at(p + vec2i(1, 0)) - here) + abs(skin_at(p + vec2i(0, 1)) - here), u.reach.x);
    if (seen <= 0.0 || here > ahead(textureLoad(scene_depth, p, 0)) * 1.001 + 0.001 + slope) {
        discard;
    }
    let change = spread(at.xy, vec2f(0.0, 1.0)) - textureLoad(before_tex, p, 0).rgb;
    return vec4f(change * own.rgb * seen, 0.0);
}
