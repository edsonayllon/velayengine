// 3D Gaussian splats as screen-aligned quads (Kerbl et al. 2023): project each 3D covariance to
// a 2D one with the perspective Jacobian, size the quad to its eigenvectors, and blend a
// Gaussian falloff back to front (premultiplied alpha). Depth-tested against the mesh pass.

struct Cloud {
    model: mat4x4f,
    view: mat4x4f,
    proj: mat4x4f,
    viewport: vec4f, // width, height, focal x, focal y (pixels)
    params: vec4f,   // opacity multiplier, tan half fov x, tan half fov y, true-colour exposure (0: off)
    film: vec4f,     // x the tone curve to undo for true colour (as film.wgsl numbers them)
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

// The most scene light a true colour is given: the tops of these curves, undone, would be light many
// times brighter than 1 (see `inverse_neutral`).
const MOST: f32 = 2.0;

// The inverses of film.wgsl's `aces`, `agx` and `filmic`. Keep them in step.
fn inverse_aces(y: vec3f) -> vec3f {
    let out = mat3x3f(0.643038, 0.059269, 0.005962, 0.311187, 0.931436, 0.063929, 0.045775, 0.009295, 0.930118);
    let into = mat3x3f(1.764741, -0.147028, -0.036337, -0.675778, 1.160252, -0.162436, -0.088963, -0.013224, 1.198773);
    let r = clamp(out * y, vec3f(0.0), vec3f(0.95));
    let a = 1.0 - 0.983729 * r;
    let b = 0.0245786 - 0.4329510 * r;
    let c = 0.000090537 + 0.238081 * r;
    return into * ((-b + sqrt(b * b + 4.0 * a * c)) / (2.0 * a)) * 0.6;
}

fn inverse_agx(y: vec3f) -> vec3f {
    let to_2020 = mat3x3f(0.627409, 0.069125, 0.016423, 0.329260, 0.919549, 0.088048, 0.043272, 0.011321, 0.895617);
    let outset = mat3x3f(0.899797, 0.111421, 0.111421, 0.087200, 0.875576, 0.087200, 0.013003, 0.013003, 0.801379);
    let into = mat3x3f(2.114514, -0.370541, -0.165953, -1.027466, 1.552986, -0.254686, -0.087107, -0.182332, 1.420629);
    let want = outset * pow(max(to_2020 * y, vec3f(0.0)), vec3f(1.0 / 2.2));
    // Its contrast curve only rises, so it is searched: twelve halvings are a 250th of a stop.
    var lo = vec3f(0.0);
    var hi = vec3f(1.0);
    for (var k = 0; k < 12; k++) {
        let x = (lo + hi) * 0.5;
        let x2 = x * x;
        let x4 = x2 * x2;
        let got = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
        lo = select(lo, x, got < want);
        hi = select(x, hi, got < want);
    }
    return into * exp2((lo + hi) * 0.5 * 16.5 - 12.47393);
}

fn inverse_filmic(y: vec3f) -> vec3f {
    let t = min(pow(max(y, vec3f(0.0)), vec3f(1.0 / 2.2)), vec3f(0.97));
    let a = 6.2 * (1.0 - t);
    let b = 0.5 - 1.7 * t;
    return (-b + sqrt(b * b + 0.24 * a * t)) / (2.0 * a) + 0.004;
}

// The scene colour the frame's tone curve shows as `y`.
fn untoned(y: vec3f) -> vec3f {
    var c: vec3f;
    switch u32(cloud.film.x) {
        case 1u: { c = inverse_aces(y); }
        case 2u: { c = inverse_agx(y); }
        case 3u: { c = inverse_filmic(y); }
        case 4u: { return y; }
        default: { return inverse_neutral(y); }
    }
    c = max(c, vec3f(0.0));
    return c * min(1.0, MOST / max(max(c.r, max(c.g, c.b)), 1e-6));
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
        rgb = untoned(rgb) / cloud.params.w;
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
