// Screen-space UI over the finished (tone-mapped) frame: rounded panels, images, glyphs from the
// font atlas and their soft shadows. One instanced quad per element; colours arrive linear and
// leave premultiplied, encoded to sRGB when the target doesn't do it in hardware.

struct Ui {
    screen: vec2f, // target size in pixels
    encode_srgb: f32,
    atlas_size: f32,
}

@group(0) @binding(0) var<uniform> ui: Ui;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct Quad {
    @location(0) rect: vec4f,   // x, y, w, h in pixels (top-left origin)
    @location(1) uv: vec4f,     // u0, v0, u1, v1
    @location(2) color: vec4f,  // linear RGBA
    @location(3) color2: vec4f, // border colour (panels)
    // Mode 4 is an orb: y liveliness, z time in seconds, w swirl.
    @location(4) params: vec4f, // x mode (0 panel, 1 image, 2 glyph, 3 glyph shadow), y corner radius, z border, w blur (glyph shadows) or wash (panels)
    @location(5) radii: vec4f,  // per-corner radii in pixels (top left, top right, bottom right, bottom left); x < 0 uses params.y
    // A hand-drawn outline and dashes (panels and the textures on them): x how far the edge
    // wavers in pixels (the quad arrives grown by that much), y the waver's wavelength, z a dash
    // and w its gap along the outline. The waver's seed is uv.x on a panel, color2.y on a texture.
    @location(6) extra: vec4f,
}

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) local: vec2f, // pixels from the quad's centre
    @location(2) @interpolate(flat) half_size: vec2f,
    @location(3) @interpolate(flat) color: vec4f,
    @location(4) @interpolate(flat) color2: vec4f,
    @location(5) @interpolate(flat) params: vec4f,
    @location(6) @interpolate(flat) radii: vec4f,
    @location(7) @interpolate(flat) extra: vec4f,
    @location(8) @interpolate(flat) seed: f32,
    // A panel's blend: 0 over, 1 multiply, 2 add (its uv.y).
    @location(9) @interpolate(flat) blend: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, q: Quad) -> VsOut {
    let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u));
    var px = q.rect.xy + corner * q.rect.zw;
    // An image turned about its centre (radians in color2.x, clockwise on screen).
    if (q.params.x > 0.5 && q.params.x < 1.5 && q.color2.x != 0.0) {
        let c = cos(q.color2.x);
        let s = sin(q.color2.x);
        let d = (corner - 0.5) * q.rect.zw;
        px = q.rect.xy + 0.5 * q.rect.zw + vec2f(d.x * c - d.y * s, d.x * s + d.y * c);
    }
    var o: VsOut;
    o.pos = vec4f(px.x / ui.screen.x * 2.0 - 1.0, 1.0 - px.y / ui.screen.y * 2.0, 0.0, 1.0);
    o.uv = mix(q.uv.xy, q.uv.zw, corner);
    o.local = (corner - 0.5) * q.rect.zw;
    // The shape is the quad less the room it was given for a wavering outline.
    o.half_size = q.rect.zw * 0.5 - q.extra.x;
    o.extra = q.extra;
    o.seed = select(q.uv.x, q.color2.y, q.params.x > 0.5);
    o.blend = select(q.uv.y, 0.0, q.params.x > 0.5);
    o.color = q.color;
    o.color2 = q.color2;
    o.params = q.params;
    o.radii = q.radii;
    return o;
}

// Signed distance to a rounded box centred on the origin (negative inside).
fn rounded_box(p: vec2f, half_size: vec2f, r: f32) -> f32 {
    let rr = min(r, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + rr;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - rr;
}

// A rounded box with each corner's own radius (top left, top right, bottom right, bottom left;
// y grows downward on screen).
fn rounded_box4(p: vec2f, half_size: vec2f, r4: vec4f) -> f32 {
    let side = select(vec2f(r4.x, r4.w), vec2f(r4.y, r4.z), p.x > 0.0);
    let r = min(select(side.x, side.y, p.y > 0.0), min(half_size.x, half_size.y));
    let q = abs(p) - half_size + r;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// The quad's shape: its per-corner radii when it has them, else one radius.
fn shape(i: VsOut) -> f32 {
    if (i.radii.x >= 0.0) {
        return rounded_box4(i.local, i.half_size, i.radii);
    }
    return rounded_box(i.local, i.half_size, i.params.y);
}

// How far along the box's outline the point nearest `p` is, in pixels, clockwise from the top
// left, and the outline's whole length. Corners are measured as if square: close enough to space
// dashes by.
fn outline_at(p: vec2f, h: vec2f) -> vec2f {
    let total = 4.0 * (h.x + h.y);
    let dx = h.x - abs(p.x);
    let dy = h.y - abs(p.y);
    var s = 0.0;
    if (dy < dx) {
        // Nearest the top or bottom edge.
        s = select(2.0 * h.x + 2.0 * h.y + (h.x - p.x), p.x + h.x, p.y < 0.0);
    } else {
        s = select(4.0 * h.x + 2.0 * h.y + (h.y - p.y), 2.0 * h.x + (p.y + h.y), p.x > 0.0);
    }
    return vec2f(s, total);
}

fn to_srgb(c: vec3f) -> vec3f {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3f(0.0031308));
}

fn out(c: vec4f) -> vec4f {
    var rgb = c.rgb;
    if (ui.encode_srgb > 0.5) {
        rgb = to_srgb(rgb);
    }
    return vec4f(rgb * c.a, c.a);
}

fn hash2(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

// Smooth value noise in 0..1.
fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2f(1.0, 0.0));
    let c = hash2(i + vec2f(0.0, 1.0));
    let d = hash2(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2f) -> f32 {
    return vnoise(p) * 0.55 + vnoise(p * 2.03 + 17.0) * 0.3 + vnoise(p * 4.1 + 41.0) * 0.15;
}

// A watercolor wash over a panel's flat colour: pigment pools darker toward the edge, the body
// breathes in soft blotches, the paper's grain shows, and the edge wavers. `amount` 0..1.
fn wash(c: vec3f, d: f32, half_size: vec2f, frag: vec2f, amount: f32) -> vec3f {
    let size = max(max(half_size.x, half_size.y), 4.0);
    let blot = fbm(frag / (size * 0.7));
    let edge = clamp(1.0 + d / (size * 0.25), 0.0, 1.0);
    let pool = smoothstep(0.45, 1.0, edge);
    let grain = vnoise(frag * 0.85);
    let k = amount * (0.26 * pool + 0.22 * (blot - 0.5) + 0.08 * (grain - 0.5));
    return c * clamp(1.0 - k, 0.0, 2.0);
}

// Segments per ring of the orb: enough that its wavering edge stays round at full size.
const RING_SEGMENTS: i32 = 64;

// A luminous orb: two wavering rings like membranes of light in a soft halo, with nothing
// filling the middle. `p` is -1..1 across the panel; the rings take the middle and the rest is
// room for the halo. One hue throughout, so it reads as a single light. `energy` 0..1 is how
// lively it is; `t` is seconds; `swirl` turns the rings in the screen's plane, and `turn`
// (radians) turns them in 3D, each about its own axis.
fn orb(p: vec2f, tint: vec3f, ring_tint: vec3f, energy: f32, t: f32, swirl: f32, turn: f32) -> vec4f {
    let r = length(p);
    let body_r = 0.44;

    // Rings: thin bright lines whose radius wavers around the circle, each with a soft glow.
    var rings = 0.0;
    // (Ring 0, close around the middle, is left out: it crowded it.)
    for (var k = 1; k < 3; k++) {
        let fk = f32(k);
        let radius = body_r * (0.72 + 0.26 * fk);
        // A wheel within a wheel: each ring is a circle in 3D, turned by `turn` about an axis in
        // the screen's plane and seen straight on. The two axes cross at right angles and drift
        // slowly round together. A turned circle can close to a line, which no formula for
        // distance to an ellipse handles well, so the ring is walked as a closed polyline and
        // the nearest segment wins; it also gives the depth there. The inner ring turns twice as
        // fast as the outer, so the two are never edge-on at once (two lines would make a cross),
        // and both lie flat again at every multiple of π.
        let c = cos(turn * (3.0 - fk));
        let s = sin(turn * (3.0 - fk));
        let axis = t * 0.21 + fk * 1.5708;
        let along = vec2f(cos(axis), sin(axis));
        let across = vec2f(-along.y, along.x);
        let drift = select(1.0, -1.0, k == 1) * t * (0.12 + 0.08 * fk) * (1.0 + 5.0 * swirl);
        var best = 1e9;
        var depth = 0.0;
        var prev = vec3f(0.0);
        for (var i = 0; i <= RING_SEGMENTS; i++) {
            let phi = f32(i) * (6.2831853 / f32(RING_SEGMENTS));
            // Equals the screen angle while the ring lies flat.
            let ang = phi + axis + drift;
            // Noise looked up around a circle, so there's no seam where the angle wraps.
            let n = vnoise(vec2f(cos(ang), sin(ang)) * 1.7 + vec2f(fk * 9.0 + t * 0.25, -t * 0.18));
            let wobble = (sin(ang * 3.0 + t * 0.9 + fk * 2.1) * 0.5 + sin(ang * 7.0 - t * 1.3 + fk) * 0.25 + (n - 0.5) * 1.4)
                * (0.010 + 0.030 * energy);
            let x = (radius + wobble) * cos(phi);
            let y = (radius + wobble) * sin(phi);
            let cur = vec3f(along * x + across * (y * c), y * s);
            if (i > 0) {
                let ab = cur.xy - prev.xy;
                let h = clamp(dot(p - prev.xy, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
                let dd = length(p - prev.xy - ab * h);
                if (dd < best) {
                    best = dd;
                    depth = mix(prev.z, cur.z, h);
                }
            }
            prev = cur;
        }
        let w = 0.007 + 0.003 * fk;
        // The near half of a turned ring is a touch brighter than the far half: just enough depth.
        let near = 1.0 + 0.3 * clamp(depth / radius, -1.0, 1.0);
        rings += (exp(-best * best / (w * w)) * (1.0 - 0.22 * fk) + exp(-best * best / (w * w * 40.0)) * 0.10) * near;
    }

    // Nothing fills the middle: no body and no core. A glow inside the rings pulled the eye; the
    // sphere is a helper beside the game, and shouldn't hold more attention than it needs.

    // Halo: a soft, even glow around it, brighter the livelier it is. No rays or beams: the
    // sphere is a servant, and light streaming off it would make it look divine.
    let halo = exp(-r * r / 0.16) * (0.16 + 0.16 * energy);

    let light = halo + rings;
    let rgb = (tint * halo + ring_tint * rings) / max(light, 1e-4);
    // Gone before the panel's edge, so no square ever shows.
    let alpha = clamp(light, 0.0, 1.0) * smoothstep(1.0, 0.82, r);
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), alpha);
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4f {
    // Derivatives up front, in uniform control flow, for mip-correct image sampling below.
    let dx = dpdx(i.uv);
    let dy = dpdy(i.uv);
    let mode = i.params.x;
    if (mode > 3.5) {
        let p = i.local / max(min(i.half_size.x, i.half_size.y), 1.0);
        let o = orb(p, i.color.rgb, i.color2.rgb, i.params.y, i.params.z, i.params.w, i.color2.a);
        return out(vec4f(o.rgb, o.a * i.color.a));
    }
    // A hand-drawn outline: the edge strays from the ruled shape, slowly, the same every frame.
    var sketch_d = 0.0;
    var pen = 1.0;
    if (i.extra.x > 0.0) {
        let q = i.local / i.extra.y + vec2f(i.seed * 0.37, i.seed * 0.113);
        sketch_d = i.extra.x * 2.6 * (fbm(q) - 0.5);
        // The pen's weight breathes along the line.
        pen = 1.0 + 0.5 * (vnoise(q * 2.3 + 31.0) - 0.5);
    }
    if (mode < 0.5) {
        var d = shape(i) + sketch_d;
        let amount = i.params.w;
        if (amount > 0.0) {
            // A brushed edge: the outline wavers with the blotches.
            let size = max(max(i.half_size.x, i.half_size.y), 4.0);
            d += amount * (fbm(i.pos.xy / (size * 0.18) + 7.0) - 0.5) * size * 0.05;
        }
        let fill = clamp(0.5 - d, 0.0, 1.0);
        var c = i.color;
        if (amount > 0.0) {
            c = vec4f(wash(c.rgb, d, i.half_size, i.pos.xy, amount), c.a);
        }
        let border = i.params.z * pen;
        if (border > 0.0) {
            let inner = clamp(0.5 - (d + border), 0.0, 1.0);
            var line = 1.0 - inner;
            if (i.extra.z > 0.0) {
                // Dashes: whole periods around the outline, so the pattern closes.
                let o = outline_at(i.local, i.half_size);
                let period = o.y / max(round(o.y / (i.extra.z + i.extra.w)), 1.0);
                let duty = i.extra.z / (i.extra.z + i.extra.w);
                let t = fract(o.x / period + i.seed * 0.0173);
                // Soft ends, about a pixel.
                let edge = 1.0 / period;
                line *= smoothstep(0.0, edge, t) * (1.0 - smoothstep(duty, duty + edge, t));
            }
            // Where the line isn't, the fill shows; a clear fill leaves only the line.
            let fill_a = c.a * (1.0 - line);
            let a = i.color2.a * line + fill_a;
            c = vec4f((i.color2.rgb * i.color2.a * line + c.rgb * fill_a) / max(a, 1e-5), a);
        }
        if (i.blend > 0.5) {
            // Multiply and add work on encoded values, as paint programs do: white (multiply)
            // or black (add) where the panel isn't, so the target is left alone there.
            var rgb = c.rgb;
            if (ui.encode_srgb > 0.5) {
                rgb = to_srgb(rgb);
            }
            let a = c.a * fill;
            if (i.blend < 1.5) {
                return vec4f(mix(vec3f(1.0), rgb, a), a);
            }
            return vec4f(rgb * a, a);
        }
        return out(vec4f(c.rgb, c.a * fill));
    }
    if (mode < 1.5) {
        let s = textureSampleGrad(tex, samp, i.uv, dx, dy);
        let d = shape(i) + sketch_d;
        let fill = clamp(0.5 - d, 0.0, 1.0);
        return out(vec4f(s.rgb * i.color.rgb, s.a * i.color.a * fill));
    }
    if (mode < 2.5) {
        let cov = textureSampleLevel(tex, samp, i.uv, 0.0).r;
        return out(vec4f(i.color.rgb, i.color.a * cov));
    }
    // Shadow: the glyph's coverage blurred over a 5x5 Gaussian, spaced to the blur radius.
    let texel = 1.0 / ui.atlas_size;
    let step = i.params.w * 0.5 * texel;
    var sum = 0.0;
    var wsum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let w = exp(-f32(x * x + y * y) * 0.35);
            sum += textureSampleLevel(tex, samp, i.uv + vec2f(f32(x), f32(y)) * step, 0.0).r * w;
            wsum += w;
        }
    }
    let cov = clamp(sum / wsum * 1.6, 0.0, 1.0);
    return out(vec4f(i.color.rgb, i.color.a * cov));
}
