// Depth of field (`Camera.depth_of_field`): what lies behind the subject is blurred into discs,
// as a lens does it, and everything up to the subject's far side is left exactly as drawn.
//
// Three passes. `fs_down` halves the lit image, keeping only what is behind the subject and how
// blurred each part of it is. `fs_gather` spreads every half-size pixel over a disc of its own
// blur's size: a disc, not a bell curve, which is what turns a lamp into a round of light.
// `fs_apply` lays the result over the full-size image, by how blurred each pixel is.
//
// Blur is carried as a share of the horizon's (0 at the subject, 1 infinitely far away), and
// colour is carried multiplied by it wherever two neighbours may be mixed by the sampler, so the
// sharp subject (blur 0) never weighs in and leaves no halo of itself in the background.

struct Dof {
    lens: vec4f, // x near, y far (0..1 depth, near at 0), z where the blur begins (m), w the horizon's blur radius (full-size pixels)
}

@group(0) @binding(0) var<uniform> u: Dof;
@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;
@group(0) @binding(2) var color_tex: texture_2d<f32>;
@group(0) @binding(3) var color_sampler: sampler;

// How many samples a pixel of the depth texture has (the host writes the real number in).
const SAMPLES: i32 = 1;
// Points spread evenly over the unit disc (the host writes them in: a sunflower's spiral).
const TAP_COUNT: i32 = 1;
const TAPS = array<vec2f, 1>(vec2f(0.0));
// The gap between neighbouring taps, as a share of the disc's radius: what `fs_apply` smooths over.
const TAP_GAP: f32 = 1.0;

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

// The blur of one sample of a depth texel, as a share of the horizon's.
fn blur_at(px: vec2i, sample: i32) -> f32 {
    let d = textureLoad(depth_tex, px, sample);
    let z = u.lens.x * u.lens.y / (u.lens.y - d * (u.lens.y - u.lens.x));
    return clamp(1.0 - u.lens.z / z, 0.0, 1.0);
}

// Half size: the mean colour of what is behind the subject in each 2x2 block, times the block's
// largest blur, with that blur in alpha. All zero where the whole block is sharp. A pixel counts
// by the least blurred of its depth samples: one an edge of the subject crosses holds some of the
// subject's colour, and would carry it out into the blur as a rim of light round the subject.
@fragment
fn fs_down(i: Out) -> @location(0) vec4f {
    let last = vec2i(textureDimensions(color_tex)) - vec2i(1);
    let base = vec2i(i.clip.xy) * 2;
    var sum = vec4f(0.0);
    var most = 0.0;
    for (var k = 0; k < 4; k++) {
        let px = min(base + vec2i(k & 1, k >> 1), last);
        var b = blur_at(px, 0);
        for (var s = 1; s < SAMPLES; s++) {
            b = min(b, blur_at(px, s));
        }
        sum += vec4f(textureLoad(color_tex, px, 0).rgb, 1.0) * b;
        most = max(most, b);
    }
    if (most <= 0.0) {
        return vec4f(0.0);
    }
    return vec4f(sum.rgb / sum.a * most, most);
}

// Half size: each pixel takes the mean of a disc as wide as its own blur, counting only the
// neighbours blurred enough to reach it. One less blurred than that is nearer the camera and in
// front, so it doesn't spread over what is behind it; the sharp subject counts for nothing.
// Out: the colour, with 1 in alpha where there is one.
@fragment
fn fs_gather(i: Out) -> @location(0) vec4f {
    let px = vec2i(i.clip.xy);
    let centre = textureLoad(color_tex, px, 0);
    if (centre.a <= 0.0) {
        return vec4f(0.0);
    }
    // The horizon's radius in pixels of this half-size image.
    let horizon = u.lens.w * 0.5;
    let radius = centre.a * horizon;
    let own = centre.rgb / centre.a;
    if (radius < 0.5) {
        return vec4f(own, 1.0);
    }
    let texel = 1.0 / vec2f(textureDimensions(color_tex));
    var sum = vec4f(0.0);
    for (var k = 0; k < TAP_COUNT; k++) {
        let off = TAPS[k] * radius;
        let s = textureSampleLevel(color_tex, color_sampler, (i.clip.xy + off) * texel, 0.0);
        let reach = clamp(s.a * horizon - length(off) + 1.0, 0.0, 1.0) * step(1e-4, s.a);
        sum += vec4f(s.rgb / max(s.a, 1e-4), 1.0) * reach;
    }
    if (sum.a <= 1e-3) {
        return vec4f(own, 1.0);
    }
    return vec4f(sum.rgb / sum.a, 1.0);
}

// Full size, blended over the lit image by alpha: the gathered image wherever the picture is
// blurred. Four taps a little apart close the gaps between the disc's samples. Where an edge of
// the subject crosses a pixel, the blur of every sample of its depth is weighed, so the edge
// stays as smooth as it was drawn.
@fragment
fn fs_apply(i: Out) -> @location(0) vec4f {
    let px = vec2i(i.clip.xy);
    var cover = 0.0;
    var most = 0.0;
    for (var s = 0; s < SAMPLES; s++) {
        let b = blur_at(px, s);
        // A blur under a quarter of a pixel is none; the half-size image stands in from two.
        cover += smoothstep(0.25, 2.0, b * u.lens.w);
        most = max(most, b);
    }
    cover /= f32(SAMPLES);
    if (cover <= 0.0) {
        return vec4f(0.0);
    }
    // The gathered image is half the lit image's size, less the odd pixel.
    let texel = 0.5 / vec2f(textureDimensions(color_tex));
    // Half the gap between the disc's samples each way, and no less than half a pixel.
    let gap = max(most * u.lens.w * TAP_GAP * 0.5, 0.5);
    var sum = vec4f(0.0);
    for (var k = 0; k < 4; k++) {
        let off = vec2f(f32(k & 1) * 2.0 - 1.0, f32(k >> 1) * 2.0 - 1.0) * gap;
        sum += textureSampleLevel(color_tex, color_sampler, (i.clip.xy + off) * texel, 0.0);
    }
    if (sum.a <= 1e-3) {
        return vec4f(0.0);
    }
    return vec4f(sum.rgb / sum.a, cover * min(sum.a, 1.0));
}
