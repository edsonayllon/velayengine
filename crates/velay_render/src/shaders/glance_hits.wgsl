// What a reflection meets where the picture doesn't show it (`RayTracing::reflections`; glance.rs). It follows
// hits.wgsl.

struct Glancing {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    eye: vec4f,
    lens: vec4f,
    more: vec4f,
}

// (As in glance.wgsl.)
@group(1) @binding(0) var<uniform> glancing: Glancing;
@group(1) @binding(3) var glancing_depth: texture_depth_2d;
@group(1) @binding(4) var glancing_way: texture_2d<f32>;
@group(2) @binding(0) var found_light: texture_2d<f32>; // rgb what the screen had that way, w how sure that is
@group(2) @binding(1) var found_way: texture_2d<f32>;   // xyz the way each pixel looked, w 1 where there was one

// (`met_light` asks how light it is all round what it met.)
fn met_around(p: vec3f, n: vec3f, pixel: vec2f) -> vec4f {
    return vec4f(0.0);
}

@vertex
fn vs_met(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

// What each pixel's ray found, with what it would have met off the picture where the picture doesn't say.
@fragment
fn fs_met(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let px = vec2i(at.xy);
    let seen = textureLoad(found_light, px, 0);
    let way = textureLoad(found_way, px, 0);
    if (way.w <= 0.0 || seen.w >= 0.99) {
        return seen;
    }
    let size = vec2f(textureDimensions(glancing_depth));
    let ndc = vec3f((at.xy / size * 2.0 - 1.0) * vec2f(1.0, -1.0), textureLoad(glancing_depth, px, 0));
    let h = glancing.inv_view_proj * vec4f(ndc, 1.0);
    let place = h.xyz / h.w;
    let looks = select(normalize(place - glancing.eye.xyz), glancing.eye.xyz, glancing.eye.w > 0.5);
    let mirrors = textureLoad(glancing_way, px, 0);
    let n = normalize(mirrors.xyz - looks + vec3f(1e-6));
    // A pixel's width there, and about how wide a lobe each ray is a share of (`fs_scattered`).
    let ahead = (glancing.view_proj * vec4f(place, 1.0)).w;
    let wide = select(ahead, 1.0, glancing.eye.w > 0.5) / glancing.lens.w;
    let widens = select(1.0, 0.0, glancing.eye.w > 0.5) / glancing.lens.w + mirrors.w * mirrors.w * 0.35;
    let met = met_light(rt_origin(place, n), way.xyz, wide, widens, at.xy);
    if (met.w <= 0.0) {
        return seen;
    }
    return vec4f(mix(clamp(met.rgb, vec3f(0.0), vec3f(6e4)), seen.rgb, seen.w), 1.0);
}
