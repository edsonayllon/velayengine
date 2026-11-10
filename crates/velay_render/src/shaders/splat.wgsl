// 3D Gaussian splats as screen-aligned quads (Kerbl et al. 2023): project each 3D covariance to
// a 2D one with the perspective Jacobian, size the quad to its eigenvectors, and blend a
// Gaussian falloff back to front (premultiplied alpha). Depth-tested against the mesh pass.

struct Cloud {
    model: mat4x4f,
    view: mat4x4f,
    proj: mat4x4f,
    viewport: vec4f, // width, height, focal x, focal y (pixels)
    params: vec4f,   // opacity multiplier, tan half fov x, tan half fov y, true-colour exposure (0: off)
}

struct Splat {
    pos: vec3f,
    color: u32,
    cov_a: vec4f, // xx, xy, xz, yy
    cov_b: vec4f, // yz, zz
}

@group(0) @binding(0) var<uniform> cloud: Cloud;
@group(0) @binding(1) var<storage, read> splats: array<Splat>;
@group(0) @binding(2) var<storage, read> order: array<u32>;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) offset: vec2f, // quad coordinate in standard deviations / sqrt(2)
    @location(1) color: vec4f,
}

// The inverse of post.wgsl's tone curve (Khronos PBR Neutral): the scene colour that comes out
// of it as `y`. Highlight compression is undone first (its small desaturation is ignored, and the
// very top is capped), then the shadow offset. Keep in step with `neutral` in post.wgsl.
fn inverse_neutral(y: vec3f) -> vec3f {
    let start = 0.8 - 0.04;
    let d = 1.0 - start;
    var c = y;
    let peak = max(c.r, max(c.g, c.b));
    if (peak >= start) {
        // Capped near 0.93 scene light: undoing the curve's top would turn a painted white into
        // light many times brighter than 1, which the bloom spreads as a glow the painting
        // never had. The brightest few percent stay gently compressed instead.
        let p = min(peak, 0.86);
        c *= (d * d / (1.0 - p) - d + start) / peak;
    }
    let m = max(min(c.r, min(c.g, c.b)), 0.0);
    let m_in = select(m + 0.04, sqrt(m) / 2.5, m < 0.04);
    return c + (m_in - m);
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
    var o: Out;
    let s = splats[order[ii]];
    let world = cloud.model * vec4f(s.pos, 1.0);
    let t = cloud.view * world;
    let clip = cloud.proj * t;
    let d = -t.z;
    // Cull behind the camera or far outside the frustum.
    let ndc = clip.xy / clip.w;
    if (d <= 0.0 || abs(ndc.x) > 1.3 || abs(ndc.y) > 1.3) {
        o.clip = vec4f(0.0, 0.0, 2.0, 1.0);
        return o;
    }

    let sigma = mat3x3f(
        vec3f(s.cov_a.x, s.cov_a.y, s.cov_a.z),
        vec3f(s.cov_a.y, s.cov_a.w, s.cov_b.x),
        vec3f(s.cov_a.z, s.cov_b.x, s.cov_b.y),
    );
    // World-to-view rotation for this cloud (model scale and rotation included).
    let m3 = mat3x3f(cloud.model[0].xyz, cloud.model[1].xyz, cloud.model[2].xyz);
    let v3 = mat3x3f(cloud.view[0].xyz, cloud.view[1].xyz, cloud.view[2].xyz);
    let w = v3 * m3;
    // Perspective Jacobian, with the tangent clamped like the reference so edge splats don't explode.
    let fx = cloud.viewport.z;
    let fy = cloud.viewport.w;
    let lim = cloud.params.yz * 1.3;
    let tx = clamp(t.x / d, -lim.x, lim.x) * d;
    let ty = clamp(t.y / d, -lim.y, lim.y) * d;
    let j = mat3x3f(
        vec3f(fx / d, 0.0, 0.0),
        vec3f(0.0, fy / d, 0.0),
        vec3f(-fx * tx / (d * d), -fy * ty / (d * d), 0.0),
    );
    // View space has -z forward; the Jacobian is written for (x, y, d) with depth d = -z.
    let flip = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0));
    let tm = j * flip * w;
    let cov = tm * sigma * transpose(tm);
    // A 0.3 px low-pass keeps sub-pixel splats from aliasing.
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let c = cov[1][1] + 0.3;
    let mid = 0.5 * (a + c);
    let rad = length(vec2f(0.5 * (a - c), b));
    let l1 = mid + rad;
    let l2 = max(mid - rad, 0.1);
    if (l2 <= 0.0 || l1 <= 0.0) {
        o.clip = vec4f(0.0, 0.0, 2.0, 1.0);
        return o;
    }
    var axis = vec2f(b, l1 - a);
    axis = select(vec2f(1.0, 0.0), normalize(axis), length(axis) > 1e-6);
    let major = min(sqrt(2.0 * l1), 2048.0) * axis;
    let minor = min(sqrt(2.0 * l2), 2048.0) * vec2f(axis.y, -axis.x);

    let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 4.0 - 2.0;
    let px = corner.x * major + corner.y * minor;
    let ndc_off = px * 2.0 / cloud.viewport.xy;
    o.clip = vec4f(clip.xy + ndc_off * clip.w, clip.z, clip.w);
    o.offset = corner;
    let col = unpack4x8unorm(s.color);
    var rgb = col.rgb;
    if (cloud.params.w > 0.0) {
        // True colour: the scene light that exposure and the tone curve turn back into this.
        rgb = inverse_neutral(rgb) / cloud.params.w;
    }
    o.color = vec4f(rgb, col.a * cloud.params.x);
    return o;
}

@fragment
fn fs_main(i: Out) -> @location(0) vec4f {
    let a = -dot(i.offset, i.offset);
    if (a < -4.0) {
        discard;
    }
    let alpha = min(exp(a) * i.color.a, 0.99);
    if (alpha < 1.0 / 255.0) {
        discard;
    }
    return vec4f(i.color.rgb * alpha, alpha);
}
