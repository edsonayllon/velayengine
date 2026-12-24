// What motion vectors are for: this frame laid over the ones before it (`Environment::temporal`),
// and the blur of what moves (`Environment::motion_blur`).

struct Params {
    size: vec4f,   // xy the scene's size in pixels, zw the finished picture's
    // xy how far this frame is nudged, in the scene's pixels (y down), z 1 once nothing moves (then
    // frames are averaged as they are) and a half where nothing has since the last frame, whatever
    // the motion says (it is the last tick's), w how many frames count at most
    jitter: vec4f,
    lens: vec4f,   // x near, y far (near below 0: no perspective), z exposure, w 1 to begin afresh
    // x the blur's length as a share of the motion, y its longest reach in the picture's pixels,
    // z how many of the scene's pixels a tile is across, w spare
    blur: vec4f,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var color: texture_2d<f32>;
@group(0) @binding(3) var other: texture_2d<f32>; // the history, or the blur's tiles
@group(0) @binding(4) var motion: texture_2d<f32>;
@group(0) @binding(5) var depth: texture_depth_2d;

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> Out {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return Out(vec4f(xy * 2.0 - 1.0, 0.0, 1.0), vec2f(xy.x, 1.0 - xy.y));
}

// Bright light is weighed down while pixels are averaged, or one glint outshouts its neighbours and
// its edge stays jagged. (Light too bright to store comes as infinity, which divided by itself is
// no number at all, and would stay in the history for good.)
fn press(c: vec3f) -> vec3f {
    let e = clamp(c, vec3f(0.0), vec3f(65000.0)) * p.lens.z;
    return e / (1.0 + max(e.r, max(e.g, e.b)));
}

fn release(c: vec3f) -> vec3f {
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4) / max(p.lens.z, 1e-6);
}

fn ycocg(c: vec3f) -> vec3f {
    return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), 0.5 * c.r - 0.5 * c.b, dot(c, vec3f(-0.25, 0.5, -0.25)));
}

fn rgb(c: vec3f) -> vec3f {
    return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// The history between its texels, by Catmull-Rom in five reads: bilinear reads, frame after
// frame, would blur it away.
fn remembered(uv: vec2f) -> vec4f {
    let size = p.size.zw;
    let at = uv * size;
    let mid = floor(at - 0.5) + 0.5;
    let f = at - mid;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (mid - 1.0) / size;
    let t3 = (mid + 2.0) / size;
    let t12 = (mid + w2 / w12) / size;
    let middle = textureSampleLevel(other, samp, t12, 0.0);
    var sum = vec4f(press(middle.rgb), 1.0) * w12.x * w12.y;
    sum += vec4f(press(textureSampleLevel(other, samp, vec2f(t12.x, t0.y), 0.0).rgb), 1.0) * w12.x * w0.y;
    sum += vec4f(press(textureSampleLevel(other, samp, vec2f(t0.x, t12.y), 0.0).rgb), 1.0) * w0.x * w12.y;
    sum += vec4f(press(textureSampleLevel(other, samp, vec2f(t3.x, t12.y), 0.0).rgb), 1.0) * w3.x * w12.y;
    sum += vec4f(press(textureSampleLevel(other, samp, vec2f(t12.x, t3.y), 0.0).rgb), 1.0) * w12.x * w3.y;
    return vec4f(clamp(sum.rgb / sum.w, vec3f(0.0), vec3f(0.9999)), middle.a);
}

@fragment
fn fs_resolve(i: Out) -> @location(0) vec4f {
    let last = vec2i(p.size.xy) - 1;
    // Where this pixel's middle lies among the scene's samples, which stand `jitter` to one side.
    let at = i.uv * p.size.xy + p.jitter.xy;
    let near = vec2i(floor(at));
    // A sample counts by how near it is, measured in the finished picture's pixels.
    let finer = p.size.z / p.size.x;
    var sum = vec4f(0.0);
    var soft = vec4f(0.0);
    var best = 0.0;
    var mean = vec3f(0.0);
    var square = vec3f(0.0);
    var lo = vec3f(1e9);
    var hi = vec3f(-1e9);
    var closest = 1.0;
    var source = clamp(near, vec2i(0), last);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let t = clamp(near + vec2i(x, y), vec2i(0), last);
            let c = press(textureLoad(color, t, 0).rgb);
            let off = vec2f(near + vec2i(x, y)) + 0.5 - at;
            let w = exp(-4.0 * dot(off, off) * finer * finer);
            sum += vec4f(c, 1.0) * w;
            soft += vec4f(c, 1.0) * exp(-2.3 * dot(off, off));
            best = max(best, w);
            let k = ycocg(c);
            mean += k;
            square += k * k;
            lo = min(lo, k);
            hi = max(hi, k);
            // The motion of the nearest thing about, so an edge goes with what it is the edge of.
            let d = textureLoad(depth, t, 0);
            if (d < closest) {
                closest = d;
                source = t;
            }
        }
    }
    let now = sum.rgb / max(sum.w, 1e-6);
    let first = soft.rgb / soft.w;
    var been = i.uv;
    if (p.jitter.z < 0.25) {
        been -= textureLoad(motion, source, 0).xy;
    }
    if (p.lens.w > 0.5 || any(been < vec2f(0.0)) || any(been > vec2f(1.0))) {
        return vec4f(release(first), min(best, 1.0) * 0.5);
    }
    if (p.jitter.z > 0.75) {
        // Nothing moves: the plain average, to the texel.
        let old = textureLoad(other, vec2i(i.clip.xy), 0);
        let n = min(old.a, p.jitter.w);
        return vec4f(release(mix(press(old.rgb), now, best / (n + best))), n + best);
    }
    let old = remembered(been);
    // What was there before is held to the range of colours about the pixel now: that is how the
    // trail of what has moved away is told from the picture.
    mean /= 9.0;
    let spread = sqrt(max(square / 9.0 - mean * mean, vec3f(0.0))) * 1.25;
    let a = max(mean - spread, lo);
    let b = min(mean + spread, hi);
    let was = ycocg(old.rgb);
    let held = clamp(was, a, b);
    // Far out of range, it says little about this pixel, and is soon forgotten.
    let trust = 1.0 / (1.0 + 8.0 * length(was - held));
    // Read from between its texels, the history softens a little each time: fewer frames then.
    let part = abs(fract(been * p.size.zw) - 0.5);
    let n = min(old.a, p.jitter.w * (1.0 - 1.2 * max(part.x, part.y))) * trust;
    let k = best / (n + best);
    // With little to go on, the smoother reading of this frame: the sharp one is all steps.
    let mine = mix(now, first, exp(-n));
    return vec4f(release(max(mix(rgb(held), mine, k), vec3f(0.0))), n + best);
}

// ----- the blur of what moves (McGuire and others, 2012) -----

// Half the way a pixel is blurred over, in the finished picture's pixels.
fn reach(m: vec2f) -> vec2f {
    let v = m * p.size.zw * p.blur.x * 0.5;
    return v * min(1.0, p.blur.y / max(length(v), 1e-4));
}

@fragment
fn fs_tile(i: Out) -> @location(0) vec4f {
    let across = i32(p.blur.z);
    let start = vec2i(i.clip.xy) * across;
    let end = min(start + across, vec2i(p.size.xy));
    var far = vec2f(0.0);
    for (var y = start.y; y < end.y; y++) {
        for (var x = start.x; x < end.x; x++) {
            let v = reach(textureLoad(motion, vec2i(x, y), 0).xy);
            if (dot(v, v) > dot(far, far)) {
                far = v;
            }
        }
    }
    return vec4f(far, 0.0, 0.0);
}

@fragment
fn fs_around(i: Out) -> @location(0) vec4f {
    let last = vec2i(textureDimensions(other)) - 1;
    var far = vec2f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let v = textureLoad(other, clamp(vec2i(i.clip.xy) + vec2i(x, y), vec2i(0), last), 0).xy;
            if (dot(v, v) > dot(far, far)) {
                far = v;
            }
        }
    }
    return vec4f(far, 0.0, 0.0);
}

// Metres from the camera.
fn away(uv: vec2f) -> f32 {
    let d = textureLoad(depth, clamp(vec2i(uv * p.size.xy), vec2i(0), vec2i(p.size.xy) - 1), 0);
    let near = abs(p.lens.x);
    if (p.lens.x < 0.0) {
        return near + d * (p.lens.y - near);
    }
    return near * p.lens.y / (p.lens.y - d * (p.lens.y - near));
}

@fragment
fn fs_blur(i: Out) -> @location(0) vec4f {
    let here = textureSampleLevel(color, samp, i.uv, 0.0);
    let tile = vec2i(i.uv * p.size.xy / p.blur.z);
    let v = textureLoad(other, tile, 0).xy;
    let longest = length(v);
    if (longest < 0.5) {
        return here;
    }
    let mine = length(reach(textureSampleLevel(motion, samp, i.uv, 0.0).xy));
    let z = away(i.uv);
    let noise = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2f(0.06711056, 0.00583715)))) - 0.5;
    var weight = 1.0 / max(mine, 0.5);
    var sum = here * weight;
    let count = 16;
    for (var k = 0; k < count; k++) {
        let t = mix(-1.0, 1.0, (f32(k) + noise + 1.0) / f32(count + 1));
        let uv = i.uv + v * t / p.size.zw;
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
            continue;
        }
        let dist = abs(t) * longest;
        let theirs = length(reach(textureSampleLevel(motion, samp, uv, 0.0).xy));
        let zs = away(uv);
        // How surely it lies in front of this pixel, and behind it.
        let front = clamp(1.0 + (z - zs) / (0.02 * z + 0.01), 0.0, 1.0);
        let back = clamp(1.0 + (zs - z) / (0.02 * z + 0.01), 0.0, 1.0);
        // What smears over this pixel; what this pixel, smeared, lets through; and both at once.
        let w = front * clamp(1.0 - dist / max(theirs, 0.5), 0.0, 1.0) + back * clamp(1.0 - dist / max(mine, 0.5), 0.0, 1.0)
            + 2.0 * (1.0 - smoothstep(0.95 * theirs, 1.05 * theirs + 0.01, dist)) * (1.0 - smoothstep(0.95 * mine, 1.05 * mine + 0.01, dist));
        sum += textureSampleLevel(color, samp, uv, 0.0) * w;
        weight += w;
    }
    return sum / weight;
}
