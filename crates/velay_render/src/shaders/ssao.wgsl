// Screen-space ambient occlusion: contact shadows between separate assets, which their own baked
// AO can't know about. Half resolution, eight samples on a spiral (alchemy AO), then a full
// resolution pass that blurs it a little and multiplies it into the lit HDR image.

struct Ssao {
    proj: vec4f,   // x proj[0][0], y proj[1][1], z near, w far (0..1 depth, near at 0)
    params: vec4f, // x radius (m), y strength (0..1)
}

@group(0) @binding(0) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(1) var<uniform> u: Ssao;
@group(0) @binding(2) var ao_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_sampler: sampler;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: Out;
    o.clip = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2f(xy.x, 1.0 - xy.y);
    return o;
}

// The view-space point at a depth texel: x right, y up, z the distance in front of the camera.
fn view_pos(px: vec2i) -> vec3f {
    let size = vec2i(textureDimensions(depth_tex));
    let q = clamp(px, vec2i(0), size - vec2i(1));
    let d = textureLoad(depth_tex, q, 0);
    let z = u.proj.z * u.proj.w / (u.proj.w - d * (u.proj.w - u.proj.z));
    let uv = (vec2f(q) + 0.5) / vec2f(size);
    return vec3f((uv.x * 2.0 - 1.0) * z / u.proj.x, (1.0 - uv.y * 2.0) * z / u.proj.y, z);
}

@fragment
fn fs_ao(i: Out) -> @location(0) vec4f {
    let full = vec2f(textureDimensions(depth_tex));
    let px = vec2i(i.uv * full);
    if (textureLoad(depth_tex, clamp(px, vec2i(0), vec2i(full) - vec2i(1)), 0) >= 1.0) {
        return vec4f(1.0); // sky
    }
    let p = view_pos(px);
    // The normal from neighbouring depths, taking the nearer side so edges don't smear.
    let l = view_pos(px - vec2i(1, 0));
    let r = view_pos(px + vec2i(1, 0));
    let d = view_pos(px - vec2i(0, 1));
    let t = view_pos(px + vec2i(0, 1));
    let dx = select(r - p, p - l, abs(l.z - p.z) < abs(r.z - p.z));
    let dy = select(t - p, p - d, abs(d.z - p.z) < abs(t.z - p.z));
    var n = normalize(cross(dx, dy));
    if (dot(n, p) > 0.0) {
        n = -n; // face the camera
    }
    let radius = u.params.x;
    let radius_px = radius * u.proj.y * full.y * 0.5 / p.z;
    if (radius_px < 1.0) {
        return vec4f(1.0);
    }
    // Interleaved gradient noise turns the spiral per pixel; the apply pass's blur hides it.
    let noise = fract(52.9829189 * fract(dot(i.clip.xy, vec2f(0.06711056, 0.00583715))));
    var occ = 0.0;
    for (var k = 0; k < 8; k++) {
        let a = (f32(k) + noise) * 2.3999632;
        let rr = sqrt((f32(k) + 0.5) / 8.0) * radius_px;
        let q = view_pos(px + vec2i(vec2f(cos(a), sin(a)) * rr));
        let v = q - p;
        let vv = dot(v, v);
        // Only nearby occluders count, fading out at the radius.
        let fade = 1.0 - smoothstep(radius * radius * 0.25, radius * radius, vv);
        occ += max(dot(v, n) - 0.002 * p.z, 0.0) / (vv + 1e-4) * fade;
    }
    let ao = clamp(1.0 - occ * radius * 0.1, 0.0, 1.0);
    return vec4f(ao, ao, ao, 1.0);
}

// Full resolution: a small blur of the half-resolution AO, written as a multiplier (the blend
// state multiplies the HDR image by it).
@fragment
fn fs_apply(i: Out) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(ao_tex));
    let ao = (textureSampleLevel(ao_tex, ao_sampler, i.uv + vec2f(-0.75, -0.75) * t, 0.0).r
        + textureSampleLevel(ao_tex, ao_sampler, i.uv + vec2f(0.75, -0.75) * t, 0.0).r
        + textureSampleLevel(ao_tex, ao_sampler, i.uv + vec2f(-0.75, 0.75) * t, 0.0).r
        + textureSampleLevel(ao_tex, ao_sampler, i.uv + vec2f(0.75, 0.75) * t, 0.0).r) * 0.25;
    let m = mix(1.0, ao, u.params.y);
    return vec4f(m, m, m, 1.0);
}
