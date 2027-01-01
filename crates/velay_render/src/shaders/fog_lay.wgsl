// The fog's cells added up from the eye outward, and laid over the picture (fog.rs).

@group(1) @binding(1) var fog_sum: texture_storage_3d<rgba16float, write>;
@group(1) @binding(2) var fog_air: texture_3d<f32>;
@group(1) @binding(3) var fog_depth: texture_depth_multisampled_2d;
@group(1) @binding(4) var fog_sampler: sampler;

// Each cell of `fog_sum`: the light sent by all the air up to its far side, and what comes through it.
@compute @workgroup_size(8, 8, 1)
fn cs_add(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(fog_sum);
    if (any(id.xy >= size.xy)) {
        return;
    }
    let long = length(fog_ray((vec2f(id.xy) + 0.5) / vec2f(size.xy)));
    var sent = vec3f(0.0);
    var through = 1.0;
    var start = 0.0;
    for (var k = 0u; k < FOG_DEEP; k++) {
        let end = fog_ahead(f32(k + 1u) / f32(FOG_DEEP));
        let air = textureLoad(fog_air, vec3u(id.xy, k), 0);
        let left = exp(-air.w * (end - start) * long);
        // The cell hides some of its own light too.
        sent += through * air.rgb * select((1.0 - left) / max(air.w, 1e-9), 0.0, air.w <= 0.0);
        through *= left;
        textureStore(fog_sum, vec3u(id.xy, k), vec4f(min(sent, vec3f(6e4)), through));
        start = end;
    }
}

struct FogLaid {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_lay(@builtin(vertex_index) vi: u32) -> FogLaid {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return FogLaid(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

@fragment
fn fs_lay(i: FogLaid) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(fog_depth));
    let d = textureLoad(fog_depth, clamp(vec2i(i.clip.xy), vec2i(0), size - 1), 0);
    // (Of the sky, a point as far off as can be told.)
    let p = fog.inv * vec4f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0, min(d, 0.999999), 1.0);
    let ahead = dot(p.xyz / p.w - fog.eye.xyz, fog.fwd.xyz);
    let at = clamp(fog_share(ahead), 0.0, 1.0) * f32(FOG_DEEP);
    // A cell holds the sum up to its far side, and before the first there is none.
    let w = (max(at, 1.0) - 0.5) / f32(FOG_DEEP);
    // Four looks half a cell apart, or a cell's corners would show in the edge of a beam.
    let half_cell = 0.5 / vec2f(textureDimensions(fog_air).xy);
    var sum = vec4f(0.0);
    for (var k = 0u; k < 4u; k++) {
        let off = vec2f(f32(k & 1u), f32(k >> 1u)) * 2.0 - 1.0;
        sum += textureSampleLevel(fog_air, fog_sampler, vec3f(i.uv + off * half_cell, w), 0.0) * 0.25;
    }
    return mix(vec4f(0.0, 0.0, 0.0, 1.0), sum, min(at, 1.0));
}
