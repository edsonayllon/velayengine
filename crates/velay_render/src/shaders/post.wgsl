// Post-processing after the HDR scene: bloom (downsample/upsample chain), tone mapping, and the
// painterly look (anisotropic Kuwahara along the image's structure, edge darkening, canvas).
//
// Every pass shares one layout: two input textures, a linear sampler and the post uniform.

struct Post {
    exposure: f32,
    painterly: f32,
    encode_srgb: f32, // 1 when the target isn't an sRGB format, so the shader must encode
    bloom: f32,
    vignette: f32,
    radius: f32,      // Kuwahara radius in painting pixels
    direct: f32,      // 1 when the composite pass writes the final image (no painterly passes)
    bloom_levels: f32,
    bloom_threshold: f32, // 0: energy-conserving mix of the whole image; >0: additive bright-pass
    flat_grain: f32,      // grain strength kept in flat, low-detail areas (sky)
    grain_radius: f32,    // the stroke radius in target pixels, which sizes the marks and weave
    source_taps: f32,     // >0: fs_composite averages four HDR taps this many HDR texels apart
    raw: f32,             // 1: the scene wrote display values (a debug channel); pass them through
    keep_alpha: f32,      // 1: passthrough; the final image keeps the scene's alpha
    edge_filter: f32,     // 1: smooth the scene's edges here (a frame drawn with one sample)
    grown: f32,           // >0: tex_a was scaled up by fs_grow; how much to sharpen it
    wb: vec4f,            // grade: white-balance gains (rgb), saturation (w)
    lift: vec4f,          // grade: lift (rgb), warm darks amount (w)
    inv_gamma: vec4f,     // grade: 1 / gamma (rgb)
    gain: vec4f,          // grade: gain (rgb)
}

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> post: Post;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    return Out(vec4f(xy, 0.0, 1.0), vec2f(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}

// ----- bloom -----

fn luma(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// 13-tap downsample (Jimenez 2014): five overlapping 2x2 boxes, no aliasing or pulsing.
// `spread` 1 halves the source; 2 quarters it, each tap then the mean of a 2x2 block of it.
fn down13(uv: vec2f, karis: bool, spread: f32) -> vec3f {
    let t = spread / vec2f(textureDimensions(tex_a));
    let a = textureSampleLevel(tex_a, samp, uv + t * vec2f(-2.0, -2.0), 0.0).rgb;
    let b = textureSampleLevel(tex_a, samp, uv + t * vec2f(0.0, -2.0), 0.0).rgb;
    let c = textureSampleLevel(tex_a, samp, uv + t * vec2f(2.0, -2.0), 0.0).rgb;
    let d = textureSampleLevel(tex_a, samp, uv + t * vec2f(-2.0, 0.0), 0.0).rgb;
    let e = textureSampleLevel(tex_a, samp, uv, 0.0).rgb;
    let f = textureSampleLevel(tex_a, samp, uv + t * vec2f(2.0, 0.0), 0.0).rgb;
    let g = textureSampleLevel(tex_a, samp, uv + t * vec2f(-2.0, 2.0), 0.0).rgb;
    let h = textureSampleLevel(tex_a, samp, uv + t * vec2f(0.0, 2.0), 0.0).rgb;
    let i = textureSampleLevel(tex_a, samp, uv + t * vec2f(2.0, 2.0), 0.0).rgb;
    let j = textureSampleLevel(tex_a, samp, uv + t * vec2f(-1.0, -1.0), 0.0).rgb;
    let k = textureSampleLevel(tex_a, samp, uv + t * vec2f(1.0, -1.0), 0.0).rgb;
    let l = textureSampleLevel(tex_a, samp, uv + t * vec2f(-1.0, 1.0), 0.0).rgb;
    let m = textureSampleLevel(tex_a, samp, uv + t * vec2f(1.0, 1.0), 0.0).rgb;
    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;
    if (karis) {
        // Weight each box by 1/(1+luma) on the first level so single hot pixels can't flicker.
        let w0 = 1.0 / (1.0 + luma(g0));
        let w1 = 1.0 / (1.0 + luma(g1));
        let w2 = 1.0 / (1.0 + luma(g2));
        let w3 = 1.0 / (1.0 + luma(g3));
        let w4 = 1.0 / (1.0 + luma(g4));
        let s = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3) * 0.125 + g4 * w4 * 0.5;
        return s / ((w0 + w1 + w2 + w3) * 0.125 + w4 * 0.5);
    }
    return (g0 + g1 + g2 + g3) * 0.125 + g4 * 0.5;
}

// Soft-knee bright pass: only light above the threshold blooms, easing in over half of it.
fn bright_pass(c: vec3f) -> vec3f {
    let t = post.bloom_threshold;
    if (t <= 0.0) {
        return c;
    }
    let l = max(c.r, max(c.g, c.b));
    let knee = t * 0.5;
    var soft = clamp(l - t + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-5);
    return c * (max(soft, l - t) / max(l, 1e-5));
}

@fragment
fn fs_down_first(i: Out) -> @location(0) vec4f {
    return vec4f(bright_pass(min(down13(i.uv, true, 1.0), vec3f(6.0e4))), 1.0);
}

// The first level at a quarter of the frame's size, for a glow of the whole picture (no
// threshold): a haze is soft at every scale, so the half-size level it would start from adds
// nothing to see and is most of what the glow costs.
@fragment
fn fs_down_quarter(i: Out) -> @location(0) vec4f {
    return vec4f(bright_pass(min(down13(i.uv, true, 2.0), vec3f(6.0e4))), 1.0);
}

@fragment
fn fs_down(i: Out) -> @location(0) vec4f {
    return vec4f(down13(i.uv, false, 1.0), 1.0);
}

// 3x3 tent upsample, added onto the next larger level by the blend state.
@fragment
fn fs_up(i: Out) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(tex_a));
    var c = textureSampleLevel(tex_a, samp, i.uv, 0.0).rgb * 4.0;
    c += (textureSampleLevel(tex_a, samp, i.uv + vec2f(-t.x, 0.0), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(t.x, 0.0), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(0.0, -t.y), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(0.0, t.y), 0.0).rgb) * 2.0;
    c += textureSampleLevel(tex_a, samp, i.uv + vec2f(-t.x, -t.y), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(t.x, -t.y), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(-t.x, t.y), 0.0).rgb
        + textureSampleLevel(tex_a, samp, i.uv + vec2f(t.x, t.y), 0.0).rgb;
    return vec4f(c / 16.0, 1.0);
}

// ----- tone mapping -----

// Khronos PBR Neutral: keeps base colors true up to the highlights.
fn neutral(c_in: vec3f) -> vec3f {
    let start = 0.8 - 0.04;
    let desat = 0.15;
    let x = min(c_in.r, min(c_in.g, c_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = c_in - offset;
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start) {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    return mix(c, vec3f(new_peak), g);
}

fn to_srgb(c: vec3f) -> vec3f {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3f(0.0031308));
}

fn to_linear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

fn vignette(c: vec3f, uv: vec2f) -> vec3f {
    if (post.vignette <= 0.0) {
        return c;
    }
    let size = vec2f(textureDimensions(tex_a));
    let aspect = size.x / size.y;
    let p = (uv - 0.5) * vec2f(aspect, 1.0);
    let d = length(p) / length(vec2f(aspect, 1.0) * 0.5);
    return c * (1.0 - post.vignette * pow(smoothstep(0.3, 1.05, d), 1.6) * 0.85);
}

// The colour grade, on display (perceptual) values. `lum` is the luminance the warm darks key
// on. With the defaults this is only the warm darks, which follow the painterly amount.
fn grade(c_in: vec3f, lum: f32) -> vec3f {
    // Warm, rich darks: an umber ground showing through.
    var c = mix(c_in, c_in * vec3f(1.07, 0.98, 0.86), post.lift.w * (1.0 - lum));
    c *= post.wb.rgb;
    c = c * post.gain.rgb + post.lift.rgb * (1.0 - c);
    c = pow(max(c, vec3f(0.0)), post.inv_gamma.rgb);
    let g = vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722)));
    return mix(g, c, post.wb.w);
}

// Writes display color: sRGB-encoded when the target needs it, linear when the hardware encodes.
fn display(perceptual: vec3f) -> vec4f {
    let c = clamp(perceptual, vec3f(0.0), vec3f(1.0));
    if (post.encode_srgb > 0.5) {
        return vec4f(c, 1.0);
    }
    return vec4f(to_linear(c), 1.0);
}

// ----- edges -----

// How bright a scene colour looks, for finding edges: luma after the exposure, squeezed as tone
// mapping squeezes it, so an edge against the bright sky counts no more than one against stone.
fn edge_luma(c: vec3f) -> f32 {
    let l = luma(c) * post.exposure;
    return l / (1.0 + l);
}

// The scene's colour at `uv` with its edges smoothed, for a frame drawn with one sample a pixel
// (FXAA, after Timothy Lottes): the four diagonal neighbours give the edge's direction, and the
// colour is blended along it from two and then four taps, keeping two where four would reach
// past the neighbourhood's range (a thin line, a corner). Flat areas return the plain tap. The
// blend is of scene (HDR) colour before tone mapping, where multisampling averages too.
fn smoothed(uv: vec2f) -> vec3f {
    let px = 1.0 / vec2f(textureDimensions(tex_a));
    let m = textureSampleLevel(tex_a, samp, uv, 0.0).rgb;
    let nw = edge_luma(textureSampleLevel(tex_a, samp, uv + vec2f(-1.0, -1.0) * px, 0.0).rgb);
    let ne = edge_luma(textureSampleLevel(tex_a, samp, uv + vec2f(1.0, -1.0) * px, 0.0).rgb);
    let sw = edge_luma(textureSampleLevel(tex_a, samp, uv + vec2f(-1.0, 1.0) * px, 0.0).rgb);
    let se = edge_luma(textureSampleLevel(tex_a, samp, uv + vec2f(1.0, 1.0) * px, 0.0).rgb);
    let lm = edge_luma(m);
    let lo = min(lm, min(min(nw, ne), min(sw, se)));
    let hi = max(lm, max(max(nw, ne), max(sw, se)));
    // No edge worth smoothing: most of the picture stops here.
    if (hi - lo < max(0.0312, hi * 0.125)) {
        return m;
    }
    var dir = vec2f(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    let reduce = max((nw + ne + sw + se) * 0.25 * (1.0 / 8.0), 1.0 / 128.0);
    let scale = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * scale, vec2f(-8.0), vec2f(8.0)) * px;
    let a = 0.5 * (textureSampleLevel(tex_a, samp, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb
        + textureSampleLevel(tex_a, samp, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    let b = a * 0.5 + 0.25 * (textureSampleLevel(tex_a, samp, uv - dir * 0.5, 0.0).rgb
        + textureSampleLevel(tex_a, samp, uv + dir * 0.5, 0.0).rgb);
    let lb = edge_luma(b);
    return select(b, a, lb < lo || lb > hi);
}

// ----- scaling up -----

// A scene drawn smaller than the picture, scaled up along its edges instead of across them, and then sharpened no
// further than its neighbours allow (after AMD's FidelityFX Super Resolution 1, by Timothy Lottes). Both go by what
// is seen: colours are squeezed below 1 first, as tone mapping will.

fn squeezed(c: vec3f) -> vec3f {
    let e = max(c, vec3f(0.0)) * post.exposure;
    return e / (1.0 + max(e.r, max(e.g, e.b)));
}

fn released(c: vec3f) -> vec3f {
    return c / (max(1.0 - max(c.r, max(c.g, c.b)), 1e-4) * max(post.exposure, 1e-6));
}

// Which way the colour changes fastest about one of the four pixels round the place, and how much of an edge that
// is: `up`, `left`, `mid`, `right`, `down` are its and its neighbours' brightness. xy the way, z how clear an edge.
fn edge_about(up: f32, left: f32, mid: f32, right: f32, down: f32) -> vec3f {
    let way = vec2f(right - left, down - up);
    let most = max(max(abs(vec2f(right, down) - mid), abs(mid - vec2f(left, up))), vec2f(1e-6));
    let clear = clamp(abs(way) / most, vec2f(0.0), vec2f(1.0));
    return vec3f(way, dot(clear, clear));
}

@fragment
fn fs_grow(i: Out) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(tex_a));
    let at = i.uv * size - 0.5;
    let base = floor(at);
    let f = at - base;
    //     0  1
    //  2  3  4  5
    //  6  7  8  9
    //    10 11
    var places = array<vec2f, 12>(
        vec2f(0.0, -1.0), vec2f(1.0, -1.0),
        vec2f(-1.0, 0.0), vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(2.0, 0.0),
        vec2f(-1.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0), vec2f(2.0, 1.0),
        vec2f(0.0, 2.0), vec2f(1.0, 2.0),
    );
    var c: array<vec3f, 12>;
    var l: array<f32, 12>;
    for (var k = 0; k < 12; k++) {
        let q = clamp(vec2i(base + places[k]), vec2i(0), vec2i(size) - 1);
        c[k] = squeezed(textureLoad(tex_a, q, 0).rgb);
        l[k] = luma(c[k]);
    }
    let edge = edge_about(l[0], l[2], l[3], l[4], l[7]) * ((1.0 - f.x) * (1.0 - f.y))
        + edge_about(l[1], l[3], l[4], l[5], l[8]) * (f.x * (1.0 - f.y))
        + edge_about(l[3], l[6], l[7], l[8], l[10]) * ((1.0 - f.x) * f.y)
        + edge_about(l[4], l[7], l[8], l[9], l[11]) * (f.x * f.y);
    var way = vec2f(1.0, 0.0);
    if (dot(edge.xy, edge.xy) > 1e-9) {
        way = normalize(edge.xy);
    }
    // A kernel drawn out along the edge, the more the clearer it is, with a deeper dip beside it.
    let clear = edge.z * edge.z * 0.25;
    let diagonal = 1.0 / max(abs(way.x), abs(way.y));
    let scale = vec2f(1.0 + (diagonal - 1.0) * clear, 1.0 - 0.5 * clear);
    let dip = 0.5 - 0.29 * clear;
    var sum = vec3f(0.0);
    var all = 0.0;
    for (var k = 0; k < 12; k++) {
        let o = places[k] - f;
        let v = vec2f(dot(o, way), dot(o, vec2f(-way.y, way.x))) * scale;
        let d2 = min(dot(v, v), 1.0 / dip);
        let a = dip * d2 - 1.0;
        let b = 0.4 * d2 - 1.0;
        let w = (1.5625 * b * b - 0.5625) * (a * a);
        sum += c[k] * w;
        all += w;
    }
    // Never past the four pixels round it, so nothing rings.
    let lo = min(min(c[3], c[4]), min(c[7], c[8]));
    let hi = max(max(c[3], c[4]), max(c[7], c[8]));
    return vec4f(released(clamp(sum / all, lo, hi)), textureSampleLevel(tex_a, samp, i.uv, 0.0).a);
}

// The scaled-up scene at `uv`, sharpened by as much as its four neighbours leave room for.
fn sharpened(uv: vec2f) -> vec3f {
    let px = 1.0 / vec2f(textureDimensions(tex_a));
    let mid = squeezed(textureSampleLevel(tex_a, samp, uv, 0.0).rgb);
    let a = squeezed(textureSampleLevel(tex_a, samp, uv + vec2f(0.0, -px.y), 0.0).rgb);
    let b = squeezed(textureSampleLevel(tex_a, samp, uv + vec2f(-px.x, 0.0), 0.0).rgb);
    let c = squeezed(textureSampleLevel(tex_a, samp, uv + vec2f(px.x, 0.0), 0.0).rgb);
    let d = squeezed(textureSampleLevel(tex_a, samp, uv + vec2f(0.0, px.y), 0.0).rgb);
    let lo = min(min(a, b), min(c, d));
    let hi = max(max(a, b), max(c, d));
    // The share of its neighbours' mean that can be taken away before a channel goes below 0 or over 1.
    let room = min(lo / max(4.0 * hi, vec3f(1e-5)), (1.0 - hi) / max(4.0 - 4.0 * lo, vec3f(1e-5)));
    let takes = clamp(min(room.r, min(room.g, room.b)), 0.0, 0.1875) * post.grown;
    return released(max((mid - takes * (a + b + c + d)) / (1.0 - 4.0 * takes), vec3f(0.0)));
}

// HDR + bloom → tone mapped. In direct mode this is the final image; otherwise it writes
// perceptual (sRGB-encoded) color for the painterly passes, which compare colors as the eye does.
@fragment
fn fs_composite(i: Out) -> @location(0) vec4f {
    var hdr: vec3f;
    if (post.edge_filter > 0.5 && post.source_taps <= 0.0) {
        hdr = smoothed(i.uv);
    } else if (post.grown > 0.0) {
        hdr = sharpened(i.uv);
    } else {
        hdr = textureSampleLevel(tex_a, samp, i.uv, 0.0).rgb;
    }
    if (post.raw > 0.5) {
        return display(hdr);
    }
    if (post.source_taps > 0.0) {
        // Painting smaller than the scene: one bilinear tap would skip texels and shimmer.
        let t = post.source_taps / vec2f(textureDimensions(tex_a));
        hdr = (textureSampleLevel(tex_a, samp, i.uv + vec2f(-t.x, -t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, i.uv + vec2f(t.x, -t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, i.uv + vec2f(-t.x, t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, i.uv + vec2f(t.x, t.y), 0.0).rgb) * 0.25;
    }
    var c = hdr;
    if (post.bloom > 0.0 && post.bloom_levels > 0.0) {
        let glow = textureSampleLevel(tex_b, samp, i.uv, 0.0).rgb / post.bloom_levels;
        if (post.bloom_threshold > 0.0) {
            c = hdr + glow * post.bloom;
        } else {
            c = mix(hdr, glow, post.bloom);
        }
    }
    var p = to_srgb(clamp(neutral(c * post.exposure), vec3f(0.0), vec3f(1.0)));
    if (post.direct > 0.5) {
        let out = display(vignette(grade(p, dot(p, vec3f(0.2126, 0.7152, 0.0722))), i.uv));
        if (post.keep_alpha > 0.5) {
            return vec4f(out.rgb, textureSampleLevel(tex_a, samp, i.uv, 0.0).a);
        }
        return out;
    }
    return vec4f(p, 1.0);
}

// ----- painterly -----

fn load_a(p: vec2i) -> vec3f {
    let size = vec2i(textureDimensions(tex_a));
    return textureLoad(tex_a, clamp(p, vec2i(0), size - 1), 0).rgb;
}

// Structure tensor of the color image (Sobel): where strokes should run.
@fragment
fn fs_tensor(i: Out) -> @location(0) vec4f {
    let p = vec2i(i.clip.xy);
    let u = (-1.0 * load_a(p + vec2i(-1, -1)) - 2.0 * load_a(p + vec2i(-1, 0)) - 1.0 * load_a(p + vec2i(-1, 1))
        + 1.0 * load_a(p + vec2i(1, -1)) + 2.0 * load_a(p + vec2i(1, 0)) + 1.0 * load_a(p + vec2i(1, 1))) / 4.0;
    let v = (-1.0 * load_a(p + vec2i(-1, -1)) - 2.0 * load_a(p + vec2i(0, -1)) - 1.0 * load_a(p + vec2i(1, -1))
        + 1.0 * load_a(p + vec2i(-1, 1)) + 2.0 * load_a(p + vec2i(0, 1)) + 1.0 * load_a(p + vec2i(1, 1))) / 4.0;
    return vec4f(dot(u, u), dot(v, v), dot(u, v), 1.0);
}

fn blur_tensor(i: Out, dir: vec2i) -> vec4f {
    let p = vec2i(i.clip.xy);
    let sigma = 2.0;
    var sum = vec4f(0.0);
    var wsum = 0.0;
    for (var k = -5; k <= 5; k++) {
        let w = exp(-f32(k * k) / (2.0 * sigma * sigma));
        let size = vec2i(textureDimensions(tex_a));
        sum += textureLoad(tex_a, clamp(p + dir * k, vec2i(0), size - 1), 0) * w;
        wsum += w;
    }
    return sum / wsum;
}

@fragment
fn fs_blur_h(i: Out) -> @location(0) vec4f {
    return blur_tensor(i, vec2i(1, 0));
}

@fragment
fn fs_blur_v(i: Out) -> @location(0) vec4f {
    return blur_tensor(i, vec2i(0, 1));
}

fn hash(p: vec2f) -> f32 {
    let q = fract(p * vec2f(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2f(1.0, 0.0)), u.x), mix(hash(i + vec2f(0.0, 1.0)), hash(i + vec2f(1.0, 1.0)), u.x), u.y);
}

// Height of a woven canvas at pixel `p`: two thread directions, slightly irregular.
fn canvas(p: vec2f) -> f32 {
    let s = p * 0.42 * max(1.0, post.grain_radius / 5.0);
    let warp = sin(s.x * 3.14159 + noise(s * vec2f(0.15, 0.6)) * 2.0);
    let weft = sin(s.y * 3.14159 + noise(s.yx * vec2f(0.15, 0.6)) * 2.0);
    return warp * 0.5 + weft * 0.5 + (noise(p * 0.7) - 0.5) * 0.6;
}

// The local flow, from a texel of the structure tensor.
struct Flow {
    l1: f32,
    l2: f32,
    dir: vec2f,
}

fn flow_at(t: vec4f) -> Flow {
    let e = t.x;
    let g = t.y;
    let f = t.z;
    let root = sqrt((e - g) * (e - g) + 4.0 * f * f);
    let l1 = 0.5 * (e + g + root);
    let l2 = 0.5 * (e + g - root);
    var dir = vec2f(l1 - e, -f);
    dir = select(vec2f(0.0, 1.0), normalize(dir), length(dir) > 1e-6);
    return Flow(l1, l2, dir);
}

// Anisotropic Kuwahara with polynomial sector weights (Kyprianidis et al. 2009/2010): an ellipse
// stretched along the local structure, split into eight sectors; each pixel takes the
// variance-weighted mean of the sectors. Flat regions become broad strokes, edges stay sharp.
//
// This loop runs for about pi * radius^2 texels of every painting pixel, so it is the most
// expensive code in the renderer. It keeps the eight sectors in vec4 pairs (`*a` holds sectors
// 0 2 4 6, `*b` holds 1 3 5 7) because arrays indexed in a loop cost several times more here.
@fragment
fn fs_kuwahara(i: Out) -> @location(0) vec4f {
    let pix = vec2i(i.clip.xy);
    let last = vec2i(textureDimensions(tex_a)) - 1;
    let fl = flow_at(textureLoad(tex_b, pix, 0));
    let phi = -atan2(fl.dir.y, fl.dir.x);
    let aniso = select(0.0, (fl.l1 - fl.l2) / (fl.l1 + fl.l2), fl.l1 + fl.l2 > 1e-8);

    let r = post.radius;
    let alpha = 1.0;
    let a = r * clamp((alpha + aniso) / alpha, 0.1, 2.0);
    let b = r * clamp(alpha / (alpha + aniso), 0.1, 2.0);
    let cp = cos(phi);
    let sp = sin(phi);
    // Rows (cp, -sp) and (sp, cp); WGSL takes columns.
    let rot = mat2x2f(cp, sp, -sp, cp);
    let sr = mat2x2f(0.5 / a, 0.0, 0.0, 0.5 / b) * rot;
    let max_x = i32(sqrt(a * a * cp * cp + b * b * sp * sp));
    let max_y = i32(sqrt(a * a * sp * sp + b * b * cp * cp));

    let zeta = 2.0 / r;
    let zero_cross = 0.58;
    let sin_zc = sin(zero_cross);
    let eta = (zeta + cos(zero_cross)) / (sin_zc * sin_zc);

    // Per sector: summed weight, weighted colour, and weighted squared colour (dot(c, c), which
    // is all the summed variance of the three channels needs).
    var wa = vec4f(0.0);
    var ra = vec4f(0.0);
    var ga = vec4f(0.0);
    var ba = vec4f(0.0);
    var sa = vec4f(0.0);
    var wb = vec4f(0.0);
    var rb = vec4f(0.0);
    var gb = vec4f(0.0);
    var bb = vec4f(0.0);
    var sb = vec4f(0.0);
    for (var y = -max_y; y <= max_y; y++) {
        for (var x = -max_x; x <= max_x; x++) {
            let v = sr * vec2f(f32(x), f32(y));
            let vv = dot(v, v);
            if (vv > 0.25) {
                continue;
            }
            let c = textureLoad(tex_a, clamp(pix + vec2i(x, y), vec2i(0), last), 0).rgb;
            let vxx = zeta - eta * v.x * v.x;
            let vyy = zeta - eta * v.y * v.y;
            let za = max(vec4f(0.0), vec4f(v.y + vxx, -v.x + vyy, -v.y + vxx, v.x + vyy));
            let d = 0.70710678 * vec2f(v.x - v.y, v.x + v.y);
            let dxx = zeta - eta * d.x * d.x;
            let dyy = zeta - eta * d.y * d.y;
            let zb = max(vec4f(0.0), vec4f(d.y + dxx, -d.x + dyy, -d.y + dxx, d.x + dyy));
            let ka = za * za;
            let kb = zb * zb;
            let sum = dot(ka, vec4f(1.0)) + dot(kb, vec4f(1.0));
            let gw = exp(-3.125 * vv) / max(sum, 1e-6);
            let qa = ka * gw;
            let qb = kb * gw;
            let cc = dot(c, c);
            wa += qa;
            ra += qa * c.r;
            ga += qa * c.g;
            ba += qa * c.b;
            sa += qa * cc;
            wb += qb;
            rb += qb * c.r;
            gb += qb * c.g;
            bb += qb * c.b;
            sb += qb * cc;
        }
    }
    let src = textureLoad(tex_a, pix, 0).rgb;
    let filtered = sectors(wa, ra, ga, ba, sa) + sectors(wb, rb, gb, bb, sb);
    let c = select(src, filtered.rgb / filtered.a, filtered.a > 1e-8);
    return vec4f(mix(src, c, clamp(post.painterly * 1.5, 0.0, 1.0)), 1.0);
}

// Four sectors' contribution: rgb the colour weighted by how uniform each sector is, a the weight.
fn sectors(w: vec4f, r: vec4f, g: vec4f, b: vec4f, s: vec4f) -> vec4f {
    let live = step(vec4f(1e-8), w);
    let inv = live / max(w, vec4f(1e-8));
    let mr = r * inv;
    let mg = g * inv;
    let mb = b * inv;
    let sigma2 = abs(s * inv - (mr * mr + mg * mg + mb * mb));
    let x = 8000.0 * sigma2;
    let x2 = x * x;
    let k = live / (vec4f(1.0) + x2 * x2);
    return vec4f(dot(mr, k), dot(mg, k), dot(mb, k), dot(k, vec4f(1.0)));
}

// The painting's surface, at the target's full resolution over the filtered colour (tex_a) and
// the structure tensor (tex_b): the fine marks that a scaled-up filter result can't carry.
fn finished(i: Out) -> vec3f {
    let pix = i.clip.xy;
    var c = textureSampleLevel(tex_a, samp, i.uv, 0.0).rgb;
    let fl = flow_at(textureSampleLevel(tex_b, samp, i.uv, 0.0));
    let l1 = fl.l1;
    let dir = fl.dir;

    // Brush strokes: white noise smeared along the flow (a short line integral convolution), so
    // smooth areas read as bristle marks that follow form instead of airbrush.
    let len = max(post.grain_radius * 0.6, 1.5);
    var bristle = 0.0;
    var body = 0.0;
    for (var k = -4; k <= 4; k++) {
        let q = pix + dir * f32(k) * len * 0.5;
        bristle += hash(floor(q));
        body += noise(q / (len * 2.0));
    }
    bristle = bristle / 9.0 - 0.5;
    body = body / 9.0 - 0.5;
    let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    // Strongest in the midtones, where a painter's marks show most, and where there is form to
    // follow: in flat areas (an open sky) the marks have no structure and read as noise.
    let mid = 1.0 - abs(lum - 0.5) * 1.4;
    let detail = mix(post.flat_grain, 1.0, smoothstep(0.004, 0.04, sqrt(max(l1, 0.0))));
    c *= 1.0 + (bristle * 0.32 + body * 0.25) * post.painterly * mid * detail;

    // Edge darkening: pigment pools where strokes meet, broken up so it never reads as an outline.
    let edge = smoothstep(0.03, 0.15, sqrt(max(l1, 0.0))) * (0.4 + 0.9 * noise(pix / 3.0));
    c *= 1.0 - 0.14 * post.painterly * edge;

    // Warm, rich darks (an umber ground showing through) and a touch more body in color.
    let grey = vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722)));
    c = mix(grey, c, 1.0 + 0.12 * post.painterly);
    c = grade(c, lum);

    // Canvas: the weave lit from the upper left, and a little tooth.
    let h0 = canvas(pix);
    let h1 = canvas(pix + vec2f(1.0, 1.0));
    let shade = (h0 - h1) * 0.035 + (hash(pix) - 0.5) * 0.02;
    c *= 1.0 + shade * post.painterly * detail;

    return vignette(c, i.uv);
}

@fragment
fn fs_finish(i: Out) -> @location(0) vec4f {
    return display(finished(i));
}
