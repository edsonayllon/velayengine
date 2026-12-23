// Screen-space UI over the finished (tone-mapped) frame: rounded panels, images, glyphs from the
// font atlas and their soft shadows. One instanced quad per element; colours arrive linear and
// leave premultiplied, encoded to sRGB when the target doesn't do it in hardware.

struct Ui {
    screen: vec2f, // target size in pixels
    encode_srgb: f32,
    atlas_size: f32,
    // Where the target's top-left pixel sits in what it is part of: a kept picture's corner
    // (zero for the screen or a panel). Fills drawn from pixel positions add it, so they come
    // out the same kept or not.
    origin: vec2f,
    // Whether what is under the UI can be sampled (1), in `mask_tex`, for a liquid panel to
    // bend. 0 in a kept picture and on a world-space panel.
    lens: f32,
    pad: f32,
}

@group(0) @binding(0) var<uniform> ui: Ui;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
// The mask a picture is revealed through. For everything else: the frame under the UI, with its
// blurrier levels, when `ui.lens` is 1, and otherwise the atlas, unread.
@group(2) @binding(0) var mask_tex: texture_2d<f32>;
@group(2) @binding(1) var mask_samp: sampler;

struct Quad {
    @location(0) rect: vec4f,   // x, y, w, h in pixels (top-left origin)
    @location(1) uv: vec4f,     // u0, v0, u1, v1
    @location(2) color: vec4f,  // linear RGBA
    // The border colour (panels). On an image: x its own turn in radians, y the seed of the
    // panel it is the texture of, z how far its reveal has got (0..1) and w what it has: 1 a
    // mask it is shown through, 2 a second tint (which rides in `radii`), 3 both.
    // An image's params.z is how far it is softened, in pixels.
    @location(3) color2: vec4f,
    // Mode 4 is an orb: y liveliness, z time in seconds, w swirl. Mode 5 is a kept picture,
    // laid down texel for pixel as it was drawn. Mode 6 is liquid: z how far in it curves in
    // pixels, w how much of it is metal; `paint` holds x its strength, y its flow, z the pixels
    // in a UI unit and w its opacity.
    @location(4) params: vec4f, // x mode (0 panel, 1 image, 2 glyph, 3 glyph shadow), y corner radius, z border, w blur (glyph shadows) or wash (panels)
    @location(5) radii: vec4f,  // per-corner radii in pixels (top left, top right, bottom right, bottom left); x < 0 uses params.y
    // A hand-drawn outline and dashes (panels and the textures on them): x how far the edge
    // wavers in pixels (the quad arrives grown by that much), y the waver's wavelength, z a dash
    // and w its gap along the outline. The waver's seed is uv.x on a panel, color2.y on a texture.
    @location(6) extra: vec4f,
    // A panel's painted fill: x bleed, y grain, z cloud, w dry (each 0..1; zero for the rest).
    // A panel's uv carries what goes with it: x its seed (a whole number), y its blend, z the
    // pixels in a UI unit, w its line: a stroke's weight in pixels, or a vein's, negated.
    // On an image shown through a mask: the part of the mask laid over it (u0, v0, u1, v1).
    @location(7) paint: vec4f,
    // A turn about a point: xy the point in pixels, z the angle in radians, clockwise on
    // screen (a turned panel with its text and picture, a turned text block). z = 0: no turn.
    @location(8) turn: vec4f,
}

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec4f,    // xy in the texture, zw in the mask
    @location(1) local: vec2f, // pixels from the quad's centre
    @location(2) @interpolate(flat) half_size: vec2f,
    @location(3) @interpolate(flat) color: vec4f,
    @location(4) @interpolate(flat) color2: vec4f,
    @location(5) @interpolate(flat) params: vec4f,
    @location(6) @interpolate(flat) radii: vec4f,
    @location(7) @interpolate(flat) extra: vec4f,
    // x the seed, y a panel's blend (0 over, 1 multiply, 2 add, 3 screen), z pixels in a UI
    // unit, w a panel's line (a stroke's weight in pixels, or a vein's, negated).
    @location(8) @interpolate(flat) flags: vec4f,
    @location(9) @interpolate(flat) paint: vec4f,
    // A vein's two branches: where each leaves it (xy) and which way it runs (zw). The vein's
    // own ends ride in `radii`, which a vein has no use for. Worked out once a corner here,
    // not once a pixel.
    @location(10) @interpolate(flat) twig0: vec4f,
    @location(11) @interpolate(flat) twig1: vec4f,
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
    // Then the turn of what it belongs to. Only where the quad lands turns: its own
    // coordinates (`local`) don't, so shapes and their soft edges are worked out as upright.
    if (q.turn.z != 0.0) {
        let c = cos(q.turn.z);
        let s = sin(q.turn.z);
        let d = px - q.turn.xy;
        px = q.turn.xy + vec2f(d.x * c - d.y * s, d.x * s + d.y * c);
    }
    var o: VsOut;
    o.pos = vec4f(px.x / ui.screen.x * 2.0 - 1.0, 1.0 - px.y / ui.screen.y * 2.0, 0.0, 1.0);
    o.uv = vec4f(mix(q.uv.xy, q.uv.zw, corner), mix(q.paint.xy, q.paint.zw, corner));
    o.local = (corner - 0.5) * q.rect.zw;
    // The shape is the quad less the room it was given for a wavering outline.
    o.half_size = q.rect.zw * 0.5 - select(q.extra.x, 0.0, q.params.x > 5.5);
    o.extra = q.extra;
    let panel = q.params.x < 0.5;
    o.flags = vec4f(select(q.color2.y, q.uv.x, panel), select(0.0, q.uv.y, panel), select(1.0, max(q.uv.z, 1e-3), panel), select(0.0, q.uv.w, panel));
    o.paint = q.paint;
    o.twig0 = vec4f(0.0);
    o.twig1 = vec4f(0.0);
    o.color = q.color;
    o.color2 = q.color2;
    o.params = q.params;
    o.radii = q.radii;
    if (q.params.x > 0.5 && q.params.x < 1.5 && q.color2.w > 1.5) {
        // A picture's second tint arrives where a panel's corner radii do; it has one radius.
        o.twig0 = q.radii;
        o.radii = vec4f(-1.0);
    }
    if (panel) {
        // A panel's crispness (`crisp`) rides in the turn's spare slot (`turn.w`) and on in `twig0.x`.
        o.twig0 = vec4f(q.turn.w, 0.0, 0.0, 0.0);
    }
    if (panel && q.uv.w < 0.0) {
        let v = vein_path(o.half_size, u32(q.uv.x));
        o.radii = v.ends;
        o.twig0 = v.twig0;
        o.twig1 = v.twig1;
    }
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
    return shape_at(i, i.local);
}

fn shape_at(i: VsOut, p: vec2f) -> f32 {
    if (i.radii.x >= 0.0) {
        return rounded_box4(p, i.half_size, i.radii);
    }
    return rounded_box(p, i.half_size, i.params.y);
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

// ----- Painted fills -----
// Everything below is drawn from a panel's seed and its own coordinates, never the clock or the
// target's pixels, so a panel paints the same every frame and at every resolution.

fn to_linear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3f(0.0)) + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

// A lattice point's value in 0..1: integer hashing, so it is exact on every GPU.
fn lattice(p: vec2i, s: u32) -> f32 {
    // WGSL (and browsers' compilers) require parentheses when mixing `*` and `^`.
    var h = (bitcast<u32>(p.x) * 0x9E3779B1u) ^ (bitcast<u32>(p.y) * 0x85EBCA77u) ^ ((s + 1u) * 0xC2B2AE3Du);
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    h *= 0x297A2D39u;
    h ^= h >> 15u;
    return f32(h >> 8u) / 16777216.0;
}

fn noise_at(p: vec2f, u: vec2f, s: u32) -> f32 {
    let i = vec2i(floor(p));
    let a = lattice(i, s);
    let b = lattice(i + vec2i(1, 0), s);
    let c = lattice(i + vec2i(0, 1), s);
    let d = lattice(i + vec2i(1, 1), s);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Seeded value noise in 0..1, smooth.
fn snoise(p: vec2f, s: u32) -> f32 {
    let f = fract(p);
    return noise_at(p, f * f * (3.0 - 2.0 * f), s);
}

// The same without the smoothing: its contours run in short straight facets, like the edge of
// paint that crept across paper.
fn facets(p: vec2f, s: u32) -> f32 {
    return noise_at(p, fract(p), s);
}

// Four octaves of it, 0..1.
fn sfbm(p: vec2f, s: u32) -> f32 {
    return snoise(p, s) * 0.533 + snoise(p * 2.03 + 17.0, s) * 0.267 + snoise(p * 4.12 + 41.0, s) * 0.133 + snoise(p * 8.37 + 67.0, s) * 0.067;
}

// Seeded noise along a line, about -1..1: a curve through the lattice's values with no flat
// spots or corners, as a hand wanders. `row` picks an independent line.
fn wave(x: f32, row: i32, s: u32) -> f32 {
    let k = i32(floor(x));
    let f = fract(x);
    let a = lattice(vec2i(k - 1, row), s);
    let b = lattice(vec2i(k, row), s);
    let c = lattice(vec2i(k + 1, row), s);
    let d = lattice(vec2i(k + 2, row), s);
    let v = 0.5 * (2.0 * b + (c - a) * f + (2.0 * a - 5.0 * b + 4.0 * c - d) * f * f + (3.0 * b - a - 3.0 * c + d) * f * f * f);
    return 2.0 * v - 1.0;
}

// The corner radius the quad's shape has nearest `p`, for a box of half-size `h`.
fn radius_at(i: VsOut, p: vec2f, h: vec2f) -> f32 {
    var r = i.params.y;
    if (i.radii.x >= 0.0) {
        let side = select(vec2f(i.radii.x, i.radii.w), vec2f(i.radii.y, i.radii.z), p.x > 0.0);
        r = select(side.x, side.y, p.y > 0.0);
    }
    return min(r, min(h.x, h.y));
}

// How far the paint may run from the inset body, as a share of the panel's shorter side.
const BLEED_RUN: f32 = 0.14;
// Layers a bled fill dries in: each stops at its own frayed edge.
const BLEED_LAYERS: u32 = 6u;

// Glazes inside a crisp wash: how much more pigment lies at this pixel, 0 up. Two sheets laid over
// the body, each a band of slow noise with its own crisp edge where it dried and a faint darker
// water line along it; where they overlap the pigment deepens a step. Two, and faint: three
// sheets with strong lines made too many layers of colour, which pulled the eye off the digits.
// Scaled to the panel, so the sheets are broad enough to stay on a face seen from arm's length.
fn glazed(i: VsOut, s: u32) -> f32 {
    let short = 2.0 * min(i.half_size.x, i.half_size.y);
    let u = i.local / short;
    var more = 0.0;
    for (var k = 0u; k < 2u; k++) {
        let freq = 1.3 + 0.55 * f32(k);
        let n = sfbm(u * freq + vec2f(3.1, 7.7) * f32(k), s + 61u + k);
        let at = 0.5 + 0.04 * f32(k);
        // About a pixel and a half of noise: the slope of sfbm is about its frequency.
        let px = max(1.5 * freq / short, 1e-4);
        let sheet = smoothstep(at - px, at + px, n);
        let line = sheet * (1.0 - smoothstep(0.0, 6.0 * px, n - at));
        more += 0.11 * sheet + 0.14 * line;
    }
    return more;
}

// Wet paint (`bleed`): x how much of it covers this pixel, y the tide line where the last layer
// dried, z the distance to the edge the layers share. The body is the quad's shape drawn inside
// its box; broad lobes move its whole edge in and out, then each layer frays on its own, so the
// edge steps down in overlapping, feathered sheets. The noise is read at the nearest point of
// the body's outline, not at the pixel: the edge is then one line pushed in and out, which
// can't break into islands or holes.
fn bled(i: VsOut, amount: f32, s: u32) -> vec3f {
    let short = 2.0 * min(i.half_size.x, i.half_size.y);
    let run = BLEED_RUN * amount * short;
    let h = max(i.half_size - run, vec2f(0.5));
    let r = radius_at(i, i.local, h);
    let c = abs(i.local) - h + r;
    let d0 = length(max(c, vec2f(0.0))) + min(max(c.x, c.y), 0.0) - r;
    // How crisply it dries (`crisp`, in `twig0.x`): soft paint frays over a wide band; a crisp
    // watercolor edge frays within a few pixels of one wandering line.
    let crisp = i.twig0.x;
    // Not a single cut either: a crisp wash still frays a little, so its edge looks wet, not
    // cut from paper.
    let fray = mix(0.3, 0.2, crisp) * run;
    if (d0 < -run) {
        return vec3f(1.0, 0.0, d0);
    }
    var n = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), c.x > c.y);
    if (c.x > 0.0 && c.y > 0.0) {
        n = normalize(c);
    }
    let q = (i.local - select(vec2f(-1.0), vec2f(1.0), i.local >= vec2f(0.0)) * n * d0) / short;
    // Three octaves of lobes, pushed hard and then eased in under the limit, so the edge wanders
    // widely yet never reaches the panel's own.
    let push = 2.0 * ((snoise(q * 3.0, s) - 0.5) + 0.62 * (facets(q * 6.0, s + 1u) - 0.5) + 0.4 * (facets(q * 12.0, s + 2u) - 0.5));
    // A crisp edge wanders less, and bites in more than it bulges out: a careful hand stops short
    // of the line it paints up to, so the wash doesn't run under it into the next shape.
    let lean = push / sqrt(1.0 + push * push);
    let d = d0 + select(lean, mix(1.0, 0.35, crisp) * lean, lean < 0.0) * mix(1.0, 0.65, crisp) * (run - fray - 1.0);
    if (d > fray + 1.0) {
        return vec3f(0.0, 0.0, d);
    }
    if (d < -fray - 1.0) {
        return vec3f(1.0, 0.0, d);
    }
    var cover = 0.0;
    var last = 0.0;
    for (var k = 0u; k < BLEED_LAYERS; k++) {
        let f = 0.75 * (facets(q * 20.0, s + 8u + k) - 0.5) + 0.25 * (facets(q * 42.0, s + 24u + k) - 0.5);
        last = d + 2.0 * fray * f;
        cover += clamp(0.5 - last, 0.0, 1.0);
    }
    // A crisp wash's tide line sits just inside where the last layer stopped, where the paint is
    // still whole: at the very edge the cover has faded, and a line there doesn't show.
    let w = max(mix(0.004, 0.005, crisp) * short, 0.75);
    let tide = clamp(1.0 - abs(last + 0.5 + 1.5 * w * crisp) / w, 0.0, 1.0);
    return vec3f(cover / f32(BLEED_LAYERS), tide, d);
}

// A stroke (`stroke`): the distance to a line `weight` pixels thick along the panel's longer
// side, wandering within the shorter one by `sketch` 0..1 of the room it has, its weight
// swelling and easing along the way.
fn stroke_d(i: VsOut, weight: f32, s: u32) -> f32 {
    let wide = i.half_size.x >= i.half_size.y;
    let along = select(i.local.y, i.local.x, wide);
    let across = select(i.local.x, i.local.y, wide);
    let reach = max(i.half_size.x, i.half_size.y);
    let room = max(min(i.half_size.x, i.half_size.y) - 0.5 * weight, 0.0);
    let unit = i.flags.z;
    let sketch = clamp(i.extra.x / (1.4 * unit), 0.0, 1.0);
    let t = along / max(i.extra.y, 1.0);
    let wander = clamp(0.75 * wave(t, 0, s) + 0.25 * wave(t * 2.7, 1, s), -1.0, 1.0);
    let press = 1.0 + sketch * 0.3 * wave(t * 1.9, 2, s);
    let d = abs(across - sketch * room * wander) - 0.5 * weight * press;
    return max(d, abs(along) - reach);
}

fn turned(v: vec2f, a: f32) -> vec2f {
    let c = cos(a);
    let s = sin(a);
    return vec2f(v.x * c - v.y * s, v.x * s + v.y * c);
}

// A point `t` 0..1 along one side of the box (0 top, 1 right, 2 bottom, 3 left), just outside.
fn on_side(side: u32, t: f32, h: vec2f) -> vec2f {
    let a = (t * 2.0 - 1.0);
    switch side {
        case 0u: { return vec2f(a * h.x, -h.y * 1.04); }
        case 1u: { return vec2f(h.x * 1.04, a * h.y); }
        case 2u: { return vec2f(a * h.x, h.y * 1.04); }
        default: { return vec2f(-h.x * 1.04, a * h.y); }
    }
}

// How far a vein strays from the straight at `t` along it, as a share of its length.
fn vein_stray(t: f32, s: u32) -> f32 {
    return 0.15 * wave(t * 2.3, 0, s) + 0.06 * wave(t * 5.1, 1, s) + 0.03 * wave(t * 11.0, 2, s) + 0.012 * wave(t * 25.0, 3, s) + 0.004 * wave(t * 61.0, 4, s);
}

// Where a vein runs: from `ends.xy` to `ends.zw`, and its two branches (see `VsOut.twig0`).
struct VeinPath {
    ends: vec4f,
    twig0: vec4f,
    twig1: vec4f,
}

fn vein_twig(a: vec2f, dir: vec2f, len: f32, k: i32, s: u32) -> vec4f {
    let r0 = lattice(vec2i(5, k), s);
    let r1 = lattice(vec2i(6, k), s);
    let t0 = 0.2 + 0.6 * r0;
    // Off to one side of the vein, by a quarter to a full radian.
    let lean = select(-1.0, 1.0, r1 > 0.5) * (0.4 + 0.6 * fract(r1 * 7.0));
    return vec4f(a + dir * (len * t0) + vec2f(-dir.y, dir.x) * (len * vein_stray(t0, s)), turned(dir, lean));
}

fn vein_path(h: vec2f, s: u32) -> VeinPath {
    let side_a = u32(lattice(vec2i(1, 0), s) * 3.999);
    let side_b = (side_a + 1u + u32(lattice(vec2i(2, 0), s) * 2.999)) % 4u;
    let a = on_side(side_a, 0.1 + 0.8 * lattice(vec2i(3, 0), s), h);
    let b = on_side(side_b, 0.1 + 0.8 * lattice(vec2i(4, 0), s), h);
    let len = max(length(b - a), 1.0);
    let dir = (b - a) / len;
    return VeinPath(vec4f(a, b), vein_twig(a, dir, len, 0, s), vein_twig(a, dir, len, 1, s));
}

// Veins (`veins`): the distance to a vein `weight` pixels thick at its widest that meanders across
// the panel from one side to another, swelling and pinching.
fn veins_d(i: VsOut, weight: f32, s: u32) -> f32 {
    let a = i.radii.xy;
    let len = max(length(i.radii.zw - a), 1.0);
    let dir = (i.radii.zw - a) / len;
    let t = dot(i.local - a, dir) / len;
    // The broad sweep first: a pixel farther from it than the finer wandering can reach is
    // done, which is nearly all of them.
    var y = dot(i.local - a, vec2f(-dir.y, dir.x)) - len * 0.15 * wave(t * 2.3, 0, s);
    var d = 1e6;
    if (abs(y) < len * 0.12 + weight) {
        // A meander, not a fracture: the finest wiggles are kept small, so the line flows.
        y -= len * (0.06 * wave(t * 5.1, 1, s) + 0.03 * wave(t * 11.0, 2, s) + 0.005 * wave(t * 25.0, 3, s) + 0.0012 * wave(t * 61.0, 4, s));
        let swell = clamp(0.62 + 0.38 * wave(t * 9.0, 12, s), 0.2, 1.0);
        // Never thinner than a pixel, or a fine vein breaks into dots.
        d = abs(y) - 0.5 * max(weight * swell, 1.0);
    }
    // No branches: a vein that forks reads as lightning or cracked glass, not as stone.
    return d;
}

// Tooth (`grain`), on a display colour: a fine weave lit from one side, as paper under a lamp,
// a slower mottle, and scattered specks, pale and dark. `u` is in UI units.
fn grained(c: vec3f, u: vec2f, amount: f32, s: u32) -> vec3f {
    let weave = snoise(u * 0.8, s + 3u) - snoise(u * 0.8 + vec2f(0.45, 0.45), s + 3u);
    let mottle = snoise(u * 0.11, s + 4u) - 0.5;
    var k = amount * (0.045 * weave + 0.03 * mottle);
    // A speck in about one cell in twelve, somewhere inside it.
    let cell = floor(u / 3.0);
    let ci = vec2i(cell);
    let pick = lattice(ci, s + 5u);
    if (pick > 0.92) {
        let at = (cell + 0.25 + 0.5 * vec2f(lattice(ci, s + 6u), lattice(ci, s + 7u))) * 3.0;
        let size = 0.35 + 0.9 * fract(pick * 53.0);
        let speck = 1.0 - smoothstep(size * 0.6, size, length(u - at));
        // Specks belong to a rough surface: a faint grain has next to none.
        k += amount * amount * speck * select(-0.12, 0.1, fract(pick * 211.0) > 0.5) * (0.4 + 0.6 * fract(pick * 97.0));
    }
    // Paler toward white, darker toward black.
    return c + k * select(c, 1.0 - c, k > 0.0);
}

// Two independent noises for the price of one, each 0..1: one hash gives both.
fn snoise2(p: vec2f, s: u32) -> vec2f {
    let i = vec2i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    var c: array<vec2f, 4>;
    for (var k = 0; k < 4; k++) {
        let h = u32(lattice(i + vec2i(k & 1, k >> 1), s) * 16777216.0);
        c[k] = vec2f(f32(h & 0xFFFu), f32(h >> 12u)) / 4096.0;
    }
    return mix(mix(c[0], c[1], u.x), mix(c[2], c[3], u.x), u.y);
}

fn sfbm2(p: vec2f, s: u32) -> vec2f {
    return snoise2(p, s) * 0.57 + snoise2(p * 2.03 + 17.0, s) * 0.29 + snoise2(p * 4.12 + 41.0, s) * 0.14;
}

// Stone (`cloud`), on a display colour: layers folded over one another twice, deep where they
// sink and paler where they rise, with fine pale bands where they turn. `q` spans the panel.
fn clouded(c: vec3f, q: vec2f, amount: f32, s: u32) -> vec3f {
    let u = q * 1.7;
    let w1 = sfbm2(u + vec2f(1.7, 9.2), s + 30u);
    let w2 = sfbm2(u + 2.4 * w1 + vec2f(1.2, 4.6), s + 31u);
    let f = sfbm(u + 2.0 * w2, s);
    let mottle = sfbm2(u * 3.6 + 40.0, s + 32u).x - 0.5;
    let deep = c * 0.5;
    let pale = mix(c, vec3f(0.957, 0.937, 0.902), 0.62);
    let risen = mix(c, pale, 0.22);
    // Kept shallow: polished stone is even under what is written on it, and deep folds made
    // near-black patches on a dark ground, so a digit sat on light here and dark there.
    var o = mix(c, deep, (1.0 - smoothstep(0.35, 0.43, f)) * 0.15);
    o = mix(o, select(risen, deep, mottle < 0.0), min(abs(mottle) * 0.3, 1.0));
    o = mix(o, risen, smoothstep(0.56, 0.62, f) * 0.6);
    // The fine pale bands where the layers turn are what read as marble: drawn over a wider
    // turn and a little stronger than the folds' shading.
    let turn = exp(-pow((f - 0.5) / 0.12, 2.0));
    let ring = 0.5 + 0.5 * cos(f * 40.0 + w2.x * 4.0);
    o = mix(o, pale, pow(ring, 10.0) * turn * 0.22);
    return mix(c, o, amount);
}

// What's left of a dry fill (`dry`), 0..1: the paint skips the surface's pits and leaves drag
// marks along `u.x`, and lies thicker and thinner. `u` is in UI units.
fn dried(u: vec2f, amount: f32, s: u32) -> f32 {
    let pit = max(smoothstep(0.7, 0.8, snoise(u * 0.42, s + 12u)), smoothstep(0.74, 0.82, snoise(u * 1.1, s + 15u)));
    let drag = smoothstep(0.66, 0.8, snoise(vec2f(u.x * 0.09, u.y * 1.3), s + 13u));
    let thin = 1.0 - snoise(u * 0.07, s + 14u);
    return (1.0 - min(amount * 1.6, 1.0) * 0.92 * max(pit, drag * amount)) * (1.0 - amount * 0.3 * thin);
}

// Where a softened picture is read: its middle and four points around it.
const SOFT_TAPS = array<vec2f, 5>(vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(-1.0, -1.0));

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

// Eight directions round a disc, for softening what liquid shows behind it.
const LENS_TAPS = array<vec2f, 8>(
    vec2f(1.0, 0.0), vec2f(0.38, 0.92), vec2f(-0.71, 0.71), vec2f(-0.92, -0.38),
    vec2f(0.0, -0.5), vec2f(0.46, -0.19), vec2f(0.19, 0.46), vec2f(-0.46, 0.19),
);

// Gold by how much light it returns, 0..1, as displayed: umber, bronze, gold, champagne, white.
// Metal has no colour of its own to lighten and darken; it is these tones, side by side.
fn gold(t: f32) -> vec3f {
    let x = clamp(t, 0.0, 1.0);
    var c = mix(vec3f(0.075, 0.045, 0.022), vec3f(0.227, 0.133, 0.055), smoothstep(0.0, 0.16, x));
    c = mix(c, vec3f(0.455, 0.282, 0.118), smoothstep(0.12, 0.34, x));
    c = mix(c, vec3f(0.690, 0.482, 0.216), smoothstep(0.30, 0.54, x));
    c = mix(c, vec3f(0.870, 0.698, 0.404), smoothstep(0.50, 0.72, x));
    c = mix(c, vec3f(0.973, 0.886, 0.671), smoothstep(0.68, 0.88, x));
    return mix(c, vec3f(1.0, 0.988, 0.941), smoothstep(0.86, 1.0, x));
}

// The room polished gold mirrors, by the direction it sends the eye (`r`, y down): dark at the
// foot, one tall window above, and a dark line under the window. Few lights and long ones: a
// surface that mirrors many small ones reads as foil.
fn room(r: vec2f) -> f32 {
    let up = -r.y * 0.94 - r.x * 0.34;
    var l = 0.52 + 0.34 * up;
    l += 0.34 * smoothstep(0.16, 0.34, up) * (1.0 - smoothstep(0.50, 0.95, up));
    l -= 0.20 * smoothstep(0.10, -0.06, up) * (1.0 - smoothstep(-0.16, -0.42, up));
    return l;
}

// The height of a slow swell at `p`: long, drawn out along x, and bent once, so what it mirrors
// runs in one or two sweeping lines.
fn swell(p: vec2f, flow: f32) -> f32 {
    let q = p * vec2f(0.55, 1.0);
    let bend = vec2f(snoise2(q * 0.7 + vec2f(flow * 0.23, 1.7), 7u));
    return snoise2(q + 0.9 * bend + vec2f(2.8, flow * 0.11), 19u).x;
}

// Glass or gold with a fine edge (`UiPanel.liquid`). Blended as displayed, since how much it
// hides and how bright it looks are judged by eye.
fn liquid(i: VsOut) -> vec4f {
    let d = shape(i);
    let fill = clamp(0.5 - d, 0.0, 1.0);
    if (fill <= 0.0) {
        return vec4f(0.0);
    }
    let unit = max(i.paint.z, 1e-3);
    let flow = i.paint.y;
    let metal = i.params.w;
    let seed = i.extra.x;
    let gild = i.extra.w;
    // Out from the nearest edge.
    let e = 0.75;
    let g = vec2f(
        shape_at(i, i.local + vec2f(e, 0.0)) - shape_at(i, i.local - vec2f(e, 0.0)),
        shape_at(i, i.local + vec2f(0.0, e)) - shape_at(i, i.local - vec2f(0.0, e)),
    ) / (2.0 * e);
    let p = i.local / unit;

    var body = to_srgb(i.color.rgb);
    var alpha = i.color.a;
    if (metal > 0.0) {
        // A flat polished plate with one slow swell running through it, so a long reflection
        // sweeps across. No bulge and no bevel: gold drawn as a cushion reads as plastic. Under
        // words it is calmer and faces the light, so ink reads on it.
        let size = max(i.half_size.y / unit, 14.0);
        // A wide plate gets a longer sweep, not more of them.
        let long = max(size * 3.2, 0.9 * i.half_size.x / unit);
        let at = p / vec2f(long, size * 3.2) + seed;
        let k = 0.05;
        let h = swell(at, flow);
        let lean = vec2f(swell(at + vec2f(k, 0.0), flow) - h, swell(at + vec2f(0.0, k), flow) - h) / k;
        let down = i.local.y / max(i.half_size.y, 1.0);
        let n = normalize(vec3f(lean * 0.30, 1.0));
        let tone = room(2.0 * n.z * n.xy + vec2f(0.0, -0.10)) - 0.05 * down;
        body = mix(body, gold(mix(tone, 0.72 + 0.26 * (tone - 0.6), i.extra.y)), metal);
        alpha = max(alpha, metal);
    } else if (ui.lens > 0.5 && alpha > 0.0 && alpha < 1.0) {
        // What is behind, bent toward the middle at the edge as through a lens, and softened.
        let lean = 1.0 - clamp(-d / (12.0 * unit), 0.0, 1.0);
        let at = i.pos.xy - g * lean * lean * 16.0 * unit;
        let soft = mix(14.0, 5.0, lean) * unit;
        let level = max(log2(soft * 0.6), 0.0);
        var seen = vec3f(0.0);
        for (var k = 0; k < 8; k++) {
            seen += textureSampleLevel(mask_tex, mask_samp, (at + LENS_TAPS[k] * soft) / ui.screen, level).rgb;
        }
        seen /= 8.0;
        if (ui.encode_srgb < 0.5) {
            seen = to_srgb(seen);
        }
        body = mix(seen, body, alpha);
        alpha = 1.0;
    }

    // The edge: a hairline in `border_color`, or a bezel of polished gold. Its tone runs slowly
    // along the outline, light where it faces the window, and rolls over across its width.
    let width = max(i.params.z, 1.0);
    let on_edge = clamp(0.5 + d + width, 0.0, 1.0);
    let across = clamp(-d / width, 0.0, 1.0);
    let run = snoise2(p / 74.0 + seed + vec2f(flow * 0.5, 0.0), 41u).x;
    let facing = dot(g, vec2f(-0.34, -0.94));
    let bezel = gold(0.60 + 0.20 * facing + 0.50 * run + 0.16 * sin(across * 6.2831853));
    let line = mix(to_srgb(i.color2.rgb), bezel, gild);
    let line_a = on_edge * mix(i.color2.a, 1.0, gild);
    let a = line_a + alpha * (1.0 - line_a);
    let rgb = (line * line_a + body * alpha * (1.0 - line_a)) / max(a, 1e-4);
    return out(vec4f(to_linear(clamp(rgb, vec3f(0.0), vec3f(1.0))), a * i.paint.w * fill));
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4f {
    // Derivatives up front, in uniform control flow, for mip-correct image sampling below.
    let dx = dpdx(i.uv);
    let dy = dpdy(i.uv);
    let mode = i.params.x;
    if (mode > 5.5) {
        return liquid(i);
    }
    if (mode > 4.5) {
        // A kept picture: already blended, premultiplied and encoded for this target.
        return textureSampleLevel(tex, samp, i.uv.xy, 0.0) * i.color.a;
    }
    if (mode > 3.5) {
        let p = i.local / max(min(i.half_size.x, i.half_size.y), 1.0);
        let o = orb(p, i.color.rgb, i.color2.rgb, i.params.y, i.params.z, i.params.w, i.color2.a);
        return out(vec4f(o.rgb, o.a * i.color.a));
    }
    // A hand-drawn outline: the edge strays from the ruled shape, slowly, the same every frame.
    var sketch_d = 0.0;
    var pen = 1.0;
    if (i.extra.x > 0.0) {
        let q = i.local / i.extra.y + vec2f(i.flags.x * 0.37, i.flags.x * 0.113);
        sketch_d = i.extra.x * 2.6 * (fbm(q) - 0.5);
        // The pen's weight breathes along the line.
        pen = 1.0 + 0.5 * (vnoise(q * 2.3 + 31.0) - 0.5);
    }
    if (mode < 0.5) {
        let amount = i.params.w;
        let trace = i.flags.w;
        let seed = u32(i.flags.x);
        var d = 0.0;
        var fill = 0.0;
        var c = i.color;
        if (trace > 0.0) {
            d = stroke_d(i, trace, seed);
            fill = clamp(0.5 - d, 0.0, 1.0);
        } else if (trace < 0.0) {
            // `wash` blurs a vein's edges, as one seen inside polished stone.
            d = veins_d(i, -trace, seed);
            fill = clamp(0.5 - d / (1.0 - amount * trace), 0.0, 1.0);
        } else if (i.paint.x > 0.0) {
            let b = bled(i, i.paint.x, seed);
            d = b.z;
            fill = b.x;
            if (amount > 0.0) {
                // Pigment carried to where the water stopped, and a body that breathes a little.
                let blot = sfbm(i.local / max(i.half_size.x, i.half_size.y) * 1.4, seed + 40u);
                c = vec4f(c.rgb * (1.0 - amount * (0.3 * b.y + 0.12 * (blot - 0.5))), c.a);
            }
            let crisp = i.twig0.x;
            if (crisp > 0.0) {
                // What says watercolor inside a crisp wash: water lines where a second glaze
                // dried over the first, and pigment granulated into the paper's tooth.
                let tooth = sfbm(i.local / 7.0, seed + 90u);
                let more = crisp * (glazed(i, seed) + 0.16 * (tooth - 0.5));
                c = vec4f(1.0 - (1.0 - c.rgb) * max(1.0 + more, 0.0), c.a);
            }
        } else {
            d = shape(i) + sketch_d;
            if (amount > 0.0) {
                // A brushed edge: the outline wavers with the blotches.
                let size = max(max(i.half_size.x, i.half_size.y), 4.0);
                d += amount * (fbm((i.pos.xy + ui.origin) / (size * 0.18) + 7.0) - 0.5) * size * 0.05;
            }
            fill = clamp(0.5 - d, 0.0, 1.0);
            if (amount > 0.0) {
                c = vec4f(wash(c.rgb, d, i.half_size, i.pos.xy + ui.origin, amount), c.a);
            }
        }
        if (i.paint.y > 0.0 || i.paint.z > 0.0) {
            // Stone and tooth are judged by eye, so they work on the colour as displayed.
            var e = to_srgb(c.rgb);
            if (i.paint.z > 0.0) {
                e = clouded(e, i.local / (2.0 * max(i.half_size.x, i.half_size.y)), i.paint.z, seed);
            }
            if (i.paint.y > 0.0) {
                e = grained(e, i.local / i.flags.z, i.paint.y, seed);
            }
            c = vec4f(to_linear(clamp(e, vec3f(0.0), vec3f(1.0))), c.a);
        }
        if (i.paint.w > 0.0) {
            // Drag marks follow a stroke; on a box they run across it.
            let u = select(i.local.xy, i.local.yx, trace > 0.0 && i.half_size.y > i.half_size.x) / i.flags.z;
            fill *= dried(u, i.paint.w, seed);
        }
        let border = i.params.z * pen;
        if (border > 0.0) {
            let inner = clamp(0.5 - (d + border), 0.0, 1.0);
            var line = 1.0 - inner;
            if (i.extra.z > 0.0 && i.flags.w == 0.0) {
                // Dashes: whole periods around the outline, so the pattern closes.
                let o = outline_at(i.local, i.half_size);
                let period = o.y / max(round(o.y / (i.extra.z + i.extra.w)), 1.0);
                let duty = i.extra.z / (i.extra.z + i.extra.w);
                let t = fract(o.x / period + i.flags.x * 0.0173);
                // Soft ends, about a pixel.
                let edge = 1.0 / period;
                line *= smoothstep(0.0, edge, t) * (1.0 - smoothstep(duty, duty + edge, t));
            }
            // Where the line isn't, the fill shows; a clear fill leaves only the line.
            let fill_a = c.a * (1.0 - line);
            let a = i.color2.a * line + fill_a;
            c = vec4f((i.color2.rgb * i.color2.a * line + c.rgb * fill_a) / max(a, 1e-5), a);
        }
        if (i.flags.y > 0.5) {
            // Multiply, add and screen hand the target's blend a tint: white (multiply) or
            // black (add, screen) where the panel isn't, so the target is left alone there. A
            // target that stores display values is given display values, as paint programs
            // blend; an sRGB target blends light.
            var rgb = c.rgb;
            if (ui.encode_srgb > 0.5) {
                rgb = to_srgb(rgb);
            }
            let a = c.a * fill;
            if (i.flags.y < 1.5) {
                return vec4f(mix(vec3f(1.0), rgb, a), a);
            }
            return vec4f(rgb * a, a);
        }
        return out(vec4f(c.rgb, c.a * fill));
    }
    if (mode < 1.5) {
        var s = textureSampleGrad(tex, samp, i.uv.xy, dx.xy, dy.xy);
        if (i.params.z > 0.0) {
            // Softened: the picture spread out by about that many pixels. Five taps, each
            // read from a blurrier level, weighed by how much is there.
            let r = i.params.z;
            let bx = dx.xy * (1.0 + r);
            let by = dy.xy * (1.0 + r);
            let ox = dx.xy * (0.5 * r);
            let oy = dy.xy * (0.5 * r);
            var sum = vec4f(0.0);
            for (var k = 0; k < 5; k++) {
                let at = i.uv.xy + ox * SOFT_TAPS[k].x + oy * SOFT_TAPS[k].y;
                let t = textureSampleGrad(tex, samp, at, bx, by);
                sum += vec4f(t.rgb * t.a, t.a);
            }
            s = vec4f(sum.rgb / max(sum.a, 1e-4), clamp(sum.a * 0.4, 0.0, 1.0));
        }
        var tint = i.color;
        let has = u32(i.color2.w + 0.5);
        if ((has & 2u) != 0u) {
            // A second tint: from the first at the top-left corner to it at the bottom-right.
            let across = i.local / max(i.half_size, vec2f(1e-3));
            tint = mix(i.color, i.twig0, clamp(0.5 + 0.25 * (across.x + across.y), 0.0, 1.0));
        }
        let d = shape(i) + sketch_d;
        var fill = clamp(0.5 - d, 0.0, 1.0);
        if ((has & 4u) != 0u) {
            // A sprite: the whole quad, with no softened edge, so tiles laid side by side
            // meet without a seam wherever they land between pixels.
            fill = 1.0;
        }
        if ((has & 1u) != 0u) {
            // Shown through a mask: where the mask is at most how far the reveal has got, with
            // a soft edge. The mask is a picture like any other, stored for display; what it
            // holds is the number in the file.
            let order = to_srgb(textureSampleGrad(mask_tex, mask_samp, i.uv.zw, dx.zw, dy.zw).rrr).x;
            fill *= 1.0 - smoothstep(i.color2.z, i.color2.z + 2.0 / 128.0, order);
        }
        return out(vec4f(s.rgb * tint.rgb, s.a * tint.a * fill));
    }
    if (mode < 2.5) {
        let cov = textureSampleLevel(tex, samp, i.uv.xy, 0.0).r;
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
            sum += textureSampleLevel(tex, samp, i.uv.xy + vec2f(f32(x), f32(y)) * step, 0.0).r * w;
            wsum += w;
        }
    }
    let cov = clamp(sum / wsum * 1.6, 0.0, 1.0);
    return out(vec4f(i.color.rgb, i.color.a * cov));
}
