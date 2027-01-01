// The film and the lens (`Environment::film`): the composite of a frame that asks for a tone
// curve of its own, a colour table, adapting exposure, grain, sharpening, or a lens's faults.
// (Appended to post.wgsl, whose passes a plain frame keeps to.)

struct Film {
    tone: f32,        // ToneCurve: 0 neutral, 1 ACES, 2 AgX, 3 filmic, 4 none
    lut_amount: f32,  // 0: no colour table
    lut_size: f32,
    grain: f32,
    sharpen: f32,
    fringe: f32,      // how far apart the colours are at the corner, in picture heights
    distortion: f32,
    seed: f32,        // changes the grain from frame to frame
    flare: f32,
    streak: f32,
    flare_from: f32,
    adapts: f32,      // 1: the exposure is multiplied by what `fs_meter` keeps
    streak_color: vec4f,
    meter: vec4f,     // the least and most to multiply by, the brightness to aim for, how far to go
    // x the camera's own exposure, which the meter sees through; y the blur's step in texels; z how far
    // each part of the picture is exposed for itself, and w the step its light is blurred by
    more: vec4f,
}

@group(1) @binding(0) var<uniform> film: Film;
@group(1) @binding(1) var metered: texture_2d<f32>;
@group(1) @binding(2) var lens_tex: texture_2d<f32>;
@group(1) @binding(3) var lut: texture_3d<f32>;
@group(1) @binding(4) var broad: texture_2d<f32>;

// ----- exposure -----

// The multiplier (as a power of two) that would bring the picture's average to the key, blended
// over the one kept from the frame before by the alpha. The average is of logarithms, so a small
// bright window doesn't black out a room, and the middle of the picture counts for more.
@fragment
fn fs_meter(i: Out) -> @location(0) vec4f {
    var sum = 0.0;
    var weight = 0.0;
    for (var y = 0; y < 32; y++) {
        for (var x = 0; x < 32; x++) {
            let uv = (vec2f(f32(x), f32(y)) + 0.5) / 32.0;
            let d = uv - 0.5;
            let w = exp(-dot(d, d) * 5.0);
            let l = luma(textureSampleLevel(tex_a, samp, uv, 0.0).rgb) * film.more.x;
            sum += w * log2(clamp(l, 1e-6, 6.0e4));
            weight += w;
        }
    }
    let want = log2(max(film.meter.z, 1e-4)) - sum / weight;
    let lo = log2(max(film.meter.x, 1e-6));
    return vec4f(clamp(want, lo, max(log2(max(film.meter.y, 1e-6)), lo)), 0.0, 0.0, film.meter.w);
}

// ----- exposing each part for itself -----
//
// The picture's light is split into broad light and shade and the detail in it, and only the first is
// evened out. A plain blur for the broad part would leave bright rims round dark things, so it is a
// guided filter (He, Sun and Tang): the broad part is a straight line of the pixel's own light, `a L + b`,
// fitted over what lies around it, which follows a strong edge and smooths over a weak one. Light is in
// powers of two here.

fn stops(c: vec3f) -> f32 {
    return clamp(log2(max(luma(c), 1e-9)), -12.0, 12.0);
}

// The light and its square, at an eighth of the size.
@fragment
fn fs_broad_from(i: Out) -> @location(0) vec4f {
    let t = 2.0 / vec2f(textureDimensions(tex_a));
    var sum = vec2f(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let l = stops(textureSampleLevel(tex_a, samp, i.uv + (vec2f(f32(x), f32(y)) - 1.5) * t, 0.0).rgb);
            sum += vec2f(l, l * l);
        }
    }
    return vec4f(sum / 16.0, 0.0, 1.0);
}

fn broad_blur(uv: vec2f, along: vec2f) -> vec4f {
    let t = along * film.more.w / vec2f(textureDimensions(tex_a));
    var sum = vec4f(0.0);
    var weight = 0.0;
    for (var k = -8; k <= 8; k++) {
        let w = exp(-f32(k * k) / 32.0);
        sum += textureSampleLevel(tex_a, samp, uv + f32(k) * t, 0.0) * w;
        weight += w;
    }
    return sum / weight;
}

@fragment
fn fs_broad_across(i: Out) -> @location(0) vec4f {
    return broad_blur(i.uv, vec2f(1.0, 0.0));
}

@fragment
fn fs_broad_down(i: Out) -> @location(0) vec4f {
    return broad_blur(i.uv, vec2f(0.0, 1.0));
}

// The line that fits the light around each place: steep where it varies by more than a stop or so.
@fragment
fn fs_broad_fit(i: Out) -> @location(0) vec4f {
    let m = textureSampleLevel(tex_a, samp, i.uv, 0.0).rg;
    let varies = max(m.y - m.x * m.x, 0.0);
    let a = varies / (varies + 1.0);
    return vec4f(a, m.x * (1.0 - a), 0.0, 1.0);
}

// What to multiply a pixel by: half of the way from its broad light to middle grey at most.
fn exposed_here(c: vec3f, uv: vec2f, exposure: f32) -> f32 {
    let line = textureSampleLevel(broad, samp, uv, 0.0).rg;
    let light = line.x * stops(c) + line.y + log2(max(exposure, 1e-6));
    return exp2(clamp((log2(0.18) - light) * 0.5 * film.more.z, -4.0, 4.0));
}

// ----- flares -----

// What is bright enough to flare, at an eighth of the size.
@fragment
fn fs_flare_from(i: Out) -> @location(0) vec4f {
    let t = 2.0 / vec2f(textureDimensions(tex_a));
    var c = vec3f(0.0);
    var weight = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let s = textureSampleLevel(tex_a, samp, i.uv + (vec2f(f32(x), f32(y)) - 1.5) * t, 0.0).rgb;
            let l = max(s.r, max(s.g, s.b));
            // A single white-hot pixel counts for little, or it would flicker.
            let w = 1.0 / (1.0 + l);
            c += min(s, vec3f(6.0e4)) * w * smoothstep(film.flare_from, film.flare_from * 1.5, l);
            weight += w;
        }
    }
    return vec4f(c / weight, 1.0);
}

// Smears the bright spots sideways, each step (`film.more.y`) longer than the last.
@fragment
fn fs_streak(i: Out) -> @location(0) vec4f {
    let t = film.more.y / f32(textureDimensions(tex_a).x);
    var c = vec3f(0.0);
    var weight = 0.0;
    for (var k = -8; k <= 8; k++) {
        let w = exp(-abs(f32(k)) * 0.28);
        c += textureSampleLevel(tex_a, samp, i.uv + vec2f(f32(k) * t, 0.0), 0.0).rgb * w;
        weight += w;
    }
    return vec4f(c / weight, 1.0);
}

// Nothing past the picture's edge flares.
fn bright_at(uv: vec2f) -> vec3f {
    let e = smoothstep(vec2f(0.0), vec2f(0.05), uv) * smoothstep(vec2f(0.0), vec2f(0.05), 1.0 - uv);
    return textureSampleLevel(tex_a, samp, uv, 0.0).rgb * e.x * e.y;
}

// The ghosts and halo of the bright spots (tex_a), with their streaks (tex_b) laid over.
@fragment
fn fs_flare(i: Out) -> @location(0) vec4f {
    var c = vec3f(0.0);
    if (film.flare > 0.0) {
        // Light bounced between the glasses lands across the middle from its lamp, larger or
        // smaller for each pair of them, and tinted by their coating.
        let from_middle = i.uv - 0.5;
        var scales = array<f32, 5>(-0.45, -0.8, -1.35, 0.35, 0.6);
        var tints = array<vec3f, 5>(
            vec3f(1.0, 0.75, 0.45), vec3f(0.45, 0.9, 0.6), vec3f(0.55, 0.5, 1.0),
            vec3f(1.0, 0.5, 0.4), vec3f(0.4, 0.7, 1.0),
        );
        for (var k = 0; k < 5; k++) {
            let spread = 0.012 * (1.0 + f32(k));
            var g = vec3f(0.0);
            for (var a = 0; a < 6; a++) {
                let turn = f32(a) * 1.0472;
                g += bright_at(0.5 + from_middle * scales[k] + vec2f(cos(turn), sin(turn)) * spread);
            }
            c += g / 6.0 * tints[k] * 0.12;
        }
        // The halo, a ring at a fixed distance, its colours a little apart.
        let away = normalize(from_middle + vec2f(1e-5)) * 0.42;
        c += vec3f(bright_at(i.uv - away * 0.98).r, bright_at(i.uv - away).g, bright_at(i.uv - away * 1.02).b) * 0.15;
        c *= film.flare;
    }
    if (film.streak > 0.0) {
        c += textureSampleLevel(tex_b, samp, i.uv, 0.0).rgb * film.streak_color.rgb * film.streak * 4.0;
    }
    return vec4f(c, 1.0);
}

// ----- tone curves -----

// Stephen Hill's fit of the ACES reference and output transforms.
fn aces(c_in: vec3f) -> vec3f {
    let into = mat3x3f(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    let out = mat3x3f(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    // Over 0.6, so that middle grey stays about where the other curves put it.
    let v = into * (c_in / 0.6);
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return out * (a / b);
}

// AgX (Troy Sobotka), with Benjamin Wrensch's fit of its contrast curve and Rec. 2020 primaries.
fn agx(c_in: vec3f) -> vec3f {
    let to_2020 = mat3x3f(0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.0880, 0.0433, 0.0113, 0.8956);
    let from_2020 = mat3x3f(1.6605, -0.1246, -0.0182, -0.5876, 1.1329, -0.1006, -0.0728, -0.0083, 1.1187);
    let inset = mat3x3f(0.8566272, 0.1373190, 0.1118982, 0.0951212, 0.7612420, 0.0767994, 0.0482516, 0.1014390, 0.8113024);
    let outset = mat3x3f(1.1271006, -0.1413298, -0.1413298, -0.1106066, 1.1578237, -0.1106066, -0.0164939, -0.0164939, 1.2519364);
    let v = inset * (to_2020 * c_in);
    let x = clamp((log2(max(v, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
    let x2 = x * x;
    let x4 = x2 * x2;
    let y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    return from_2020 * pow(max(outset * y, vec3f(0.0)), vec3f(2.2));
}

// Jim Hejl and Richard Burgess-Dawson's, which gives display values: brought back to linear.
fn filmic(c_in: vec3f) -> vec3f {
    let c = max(c_in - 0.004, vec3f(0.0));
    return pow((c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06), vec3f(2.2));
}

fn tone(c: vec3f) -> vec3f {
    switch u32(film.tone) {
        case 1u: { return aces(c); }
        case 2u: { return agx(c); }
        case 3u: { return filmic(c); }
        case 4u: { return c; }
        default: { return neutral(c); }
    }
}

// ----- the frame -----

// Where the light at `uv` came through a lens that bends straight lines: the picture is scaled so
// that nothing past its edge shows.
fn bent(uv: vec2f, aspect: f32) -> vec2f {
    let k = film.distortion;
    let p = (uv - 0.5) * vec2f(aspect, 1.0);
    let corner = 0.25 * (aspect * aspect + 1.0);
    let full = 1.0 + k * select(0.25 * min(aspect * aspect, 1.0), corner, k > 0.0);
    return 0.5 + (uv - 0.5) * (1.0 + k * dot(p, p)) / full;
}

// The scene at `uv`; where a painting is smaller than the frame, the mean of what one of its
// pixels covers.
fn seen_at(uv: vec2f) -> vec3f {
    if (post.source_taps > 0.0) {
        let t = post.source_taps / vec2f(textureDimensions(tex_a));
        return (textureSampleLevel(tex_a, samp, uv + vec2f(-t.x, -t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, uv + vec2f(t.x, -t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, uv + vec2f(-t.x, t.y), 0.0).rgb
            + textureSampleLevel(tex_a, samp, uv + vec2f(t.x, t.y), 0.0).rgb) * 0.25;
    }
    return textureSampleLevel(tex_a, samp, uv, 0.0).rgb;
}

fn scene_at(uv: vec2f) -> vec3f {
    if (post.edge_filter > 0.5 && post.source_taps <= 0.0) {
        return smoothed(uv);
    }
    if (post.grown > 0.0) {
        return sharpened(uv);
    }
    return seen_at(uv);
}

// Film grain on the display colour `p` of the pixel at `pix`, in a frame `lines` tall.
fn grained(p: vec3f, pix: vec2f, lines: f32) -> vec3f {
    if (film.grain <= 0.0) {
        return p;
    }
    // Grains about a pixel wide at 1080 lines, two at 2160: the same on every screen.
    let at = pix / max(lines / 1080.0, 1.0);
    let n = noise(at + film.seed * vec2f(37.7, 91.3)) + noise(at * 1.9 - film.seed * vec2f(53.1, 17.9)) - 1.0;
    let l = clamp(dot(p, vec3f(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    return p + n * film.grain * 0.22 * sqrt(l * (1.0 - l) + 0.02);
}

// `fs_finish` with the film's grain over the painting.
@fragment
fn fs_finish_film(i: Out) -> @location(0) vec4f {
    let lines = f32(textureDimensions(tex_a).y) * max(post.source_taps * 4.0, 1.0);
    return display(grained(finished(i), i.clip.xy, lines));
}

// As `fs_composite`, with the film's parts in their places.
@fragment
fn fs_composite_film(i: Out) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(tex_a));
    let aspect = size.x / size.y;
    var uv = i.uv;
    if (film.distortion != 0.0) {
        uv = bent(uv, aspect);
    }
    var hdr = scene_at(uv);
    if (film.fringe > 0.0) {
        let p = (uv - 0.5) * vec2f(aspect, 1.0);
        let r2 = dot(p, p) / (0.25 * (aspect * aspect + 1.0));
        let apart = normalize(p + vec2f(1e-6)) * r2 * film.fringe / vec2f(aspect, 1.0);
        hdr.r = seen_at(clamp(uv + apart * 0.5, vec2f(0.0), vec2f(1.0))).r;
        hdr.b = seen_at(clamp(uv - apart * 0.5, vec2f(0.0), vec2f(1.0))).b;
    }
    if (film.sharpen > 0.0) {
        let t = max(post.source_taps * 4.0, 1.0) / size;
        let a = seen_at(uv + vec2f(t.x, 0.0));
        let b = seen_at(uv - vec2f(t.x, 0.0));
        let c = seen_at(uv + vec2f(0.0, t.y));
        let d = seen_at(uv - vec2f(0.0, t.y));
        // Never past what its neighbours already are, so an edge gets no bright line beside it.
        let lo = min(hdr, min(min(a, b), min(c, d)));
        let hi = max(hdr, max(max(a, b), max(c, d)));
        hdr = clamp(hdr + (hdr - (a + b + c + d) * 0.25) * film.sharpen * 1.5, lo, hi);
    }
    var c = hdr;
    if (post.bloom > 0.0 && post.bloom_levels > 0.0) {
        let glow = textureSampleLevel(tex_b, samp, uv, 0.0).rgb / post.bloom_levels;
        if (post.bloom_threshold > 0.0) {
            c = hdr + glow * post.bloom;
        } else {
            c = mix(hdr, glow, post.bloom);
        }
    }
    if (film.flare > 0.0 || film.streak > 0.0) {
        c += textureSampleLevel(lens_tex, samp, uv, 0.0).rgb;
    }
    var exposure = post.exposure;
    if (film.adapts > 0.5) {
        exposure *= exp2(textureLoad(metered, vec2i(0), 0).r);
    }
    if (film.more.z > 0.0) {
        exposure *= exposed_here(c, uv, exposure);
    }
    var p = to_srgb(clamp(tone(c * exposure), vec3f(0.0), vec3f(1.0)));
    if (film.lut_amount > 0.0) {
        let at = (p * (film.lut_size - 1.0) + 0.5) / film.lut_size;
        p = mix(p, textureSampleLevel(lut, samp, at, 0.0).rgb, film.lut_amount);
    }
    if (post.direct < 0.5) {
        return vec4f(p, 1.0);
    }
    p = vignette(grade(p, dot(p, vec3f(0.2126, 0.7152, 0.0722))), i.uv);
    p = grained(p, i.clip.xy, size.y);
    let out = display(p);
    if (post.keep_alpha > 0.5) {
        return vec4f(out.rgb, textureSampleLevel(tex_a, samp, uv, 0.0).a);
    }
    return out;
}
