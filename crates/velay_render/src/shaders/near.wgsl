// Light between near surfaces (near.rs), at half size: how much more or less light each point of the
// picture sends to the eye with its neighbours in the way and throwing light of their own. It
// follows scene.wgsl, whose sun, sky and lamps it asks for the light, and near_common.wgsl.
//
// The occlusion is by horizons (Jimenez and others 2016, "Practical Realtime Strategies for Accurate
// Indirect Occlusion") kept as sectors that are open or not (Therrien and others 2023, "Screen Space
// Indirect Lighting with Visibility Bitmask"), so that light passes behind thin things.

const NEAR_SLICES = 2;
const NEAR_STEPS = 6;
const CONTACT_STEPS = 12;

// The light from all round on a surface at `p` that faces `n`, as the scene has it.
fn all_round(p: vec3f, n: vec3f) -> vec3f {
    var hemi = ambient_light(n);
    // <if probes>
    let clear = hemi;
    // </if probes>
    // <if weather>
    hemi = clouded(hemi);
    // </if weather>
    var light = hemi * frame.sky_zenith.w;
    // <if probes>
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    let baked = probe_light(p, n);
    let less = select(dot(hemi, luma) / max(dot(clear, luma), 1e-4), 1.0, frame.probe_size.w < 0.0);
    light = mix(light, baked.rgb * less, baked.w);
    // </if probes>
    return light;
}

// What is left of the sun past the small things in its way.
fn sun_past(p: vec3f, n: vec3f, l: vec3f, jitter: f32) -> f32 {
    let long = near.more.y;
    let pixel = depth_of(p) / near.more.z;
    let from_p = p + frame.camera_pos.xyz + n * pixel;
    for (var k = 0; k < CONTACT_STEPS; k++) {
        let t = (f32(k) + 0.3 + 0.7 * jitter) / f32(CONTACT_STEPS);
        let at = from_p + l * (long * t * t + pixel);
        let c = frame.view_proj * vec4f(at, 1.0);
        let ndc = c.xy / c.w;
        if (c.w <= 0.0 || any(abs(ndc) >= vec2f(1.0))) {
            break;
        }
        let q = seen_at(vec2i((ndc * vec2f(0.5, -0.5) + 0.5) * vec2f(near_size())));
        // How far behind what is seen there the way to the sun runs.
        let behind = dot(at - frame.camera_pos.xyz - q.xyz, near.fwd.xyz);
        if (q.w > 0.0 && behind > pixel * 1.5 && behind < long * 0.4 + pixel * 3.0) {
            return smoothstep(0.6, 1.0, t);
        }
    }
    return 1.0;
}

@fragment
fn fs_near(@builtin(position) clip: vec4f) -> @location(0) vec4f {
    let half_px = vec2i(clip.xy);
    let px = min(half_px * 2 + 1, near_size() - 1);
    let here = seen_at(px);
    if (here.w == 0.0) {
        return vec4f(0.0);
    }
    let p = here.xyz;
    var n = faces(px, p);
    let v = select(-normalize(p), -near.fwd.xyz, near.more.w > 0.5);
    if (dot(n, v) <= 0.0) {
        n = -n;
    }
    // Each of 4 by 4 neighbours looks its own way, and the next pass takes them together.
    let cell = vec2u(half_px) & vec2u(3u);
    let order = ((cell.x ^ cell.y) & 1u) * 8u + (cell.y & 1u) * 4u + (((cell.x ^ cell.y) >> 1u) & 1u) * 2u + (cell.y >> 1u);
    let turn = (f32(order) + 0.5) / 16.0;
    let jitter = fract(f32(order) * 0.618034 + 0.25);

    // ----- what stands in the way of the light from all round, and what it throws itself -----
    let radius = near.up.w;
    let radius_px = min(radius * near.more.z / depth_of(p), f32(near_size().y) * 0.4);
    var open = 1.0;
    var toward = n;
    var thrown = vec3f(0.0);
    if (radius_px > 1.5 && near.right.w + near.fwd.w > 0.0) {
        var lit = 0.0;
        var all = 0.0;
        var bent = vec3f(0.0);
        for (var s = 0; s < NEAR_SLICES; s++) {
            let a = (f32(s) + turn) * PI / f32(NEAR_SLICES);
            let way = vec2f(cos(a), sin(a));
            let side = near.right.xyz * way.x + near.up.xyz * way.y;
            // The slice through the eye: `t` across, `v` toward the eye, the normal as it lies in it.
            let t = normalize(side - v * dot(side, v));
            let off = normalize(cross(v, t));
            let flat_n = n - off * dot(n, off);
            let share = length(flat_n);
            if (share < 1e-3) {
                continue;
            }
            let up = flat_n / share;
            let along = t * dot(up, v) - v * dot(up, t);
            var shut = 0u;
            for (var k = 0; k < NEAR_STEPS * 2; k++) {
                let r = (f32(k >> 1u) + jitter) / f32(NEAR_STEPS);
                let hand = select(1.0, -1.0, (k & 1) == 1);
                let far = max(r * r * radius_px, 1.0 + f32(k >> 1u)) * hand;
                let qx = px + vec2i(round(vec2f(way.x, -way.y) * far));
                if (any(qx < vec2i(0)) || any(qx >= near_size())) {
                    continue;
                }
                let q = seen_at(qx);
                let to_q = q.xyz - p;
                let d2 = dot(to_q, to_q);
                if (q.w == 0.0 || d2 > radius * radius || d2 < 1e-12) {
                    continue;
                }
                // The sectors of the half circle over the surface it covers, from its front to its back.
                // They are even in the sine of the angle, so that each brings as much light. (What is
                // under the surface ends at its edge, on the side it was looked for.)
                let front = to_q / sqrt(d2);
                // How thick what is seen is taken to be: by its distance, as the samples are spaced, so
                // that one wall leaves no gaps between them.
                let back = normalize(front - v * 0.75);
                let fs = select(hand, dot(front, along), dot(front, up) > 0.0);
                let bs = select(hand, dot(back, along), dot(back, up) > 0.0);
                let lo = u32(round((min(fs, bs) * 0.5 + 0.5) * 32.0));
                let hi = u32(round((max(fs, bs) * 0.5 + 0.5) * 32.0));
                if (hi <= lo) {
                    continue;
                }
                let covers = select((1u << (hi - lo)) - 1u, 0xffffffffu, hi - lo >= 32u) << lo;
                let newly = covers & ~shut;
                shut |= covers;
                if (newly != 0u) {
                    let c = picture_at(qx);
                    // (A glint or the sun's own disc would sparkle.)
                    thrown += min(c, vec3f(16.0)) * f32(countOneBits(newly)) / 32.0 * share;
                }
            }
            let free = ~shut;
            let count = f32(countOneBits(free));
            all += share;
            lit += share * count / 32.0;
            if (count > 0.0) {
                // The middle of the open sectors: the mean of their numbers, a binary digit at a time.
                let mean = (f32(countOneBits(free & 0xaaaaaaaau)) + 2.0 * f32(countOneBits(free & 0xccccccccu))
                    + 4.0 * f32(countOneBits(free & 0xf0f0f0f0u)) + 8.0 * f32(countOneBits(free & 0xff00ff00u))
                    + 16.0 * f32(countOneBits(free & 0xffff0000u))) / count;
                let sine = (mean + 0.5) / 16.0 - 1.0;
                bent += (up * sqrt(max(1.0 - sine * sine, 0.0)) + along * sine) * share * count;
            }
        }
        if (all > 0.0) {
            open = lit / all;
            thrown /= all;
            toward = normalize(mix(n, bent / max(length(bent), 1e-6), near.right.w) + n * 1e-3);
        }
    }

    // ----- the light there without them, and with -----
    let wp = p + frame.camera_pos.xyz;
    // x how much of the sun, y of the light all round, rays have found to arrive already.
    let traced = rt_light(wp, n, vec2f(px) + 0.5);
    let around = all_round(wp, n) * traced.y;
    let around_left = all_round(wp, toward) * traced.y * mix(1.0, open, near.right.w);
    var direct = vec3f(0.0);
    var direct_left = vec3f(0.0);
    if (frame.sun_dir.w > 0.5) {
        let l = -frame.sun_dir.xyz;
        let nl = dot(n, l);
        if (nl > 0.0) {
            var sun = frame.sun_color.rgb * nl / PI * sun_shadow(wp, n, nl, traced.x);
            // <if masks>
            sun *= sun_mask(wp);
            // </if masks>
            // <if weather>
            sun *= cloud_sun(wp);
            // </if weather>
            var past = 1.0;
            if (near.more.x > 0.0 && frame.sun_color.w > 0.5 && any(sun > vec3f(0.0))) {
                past = mix(1.0, sun_past(p, n, l, jitter), near.more.x);
            }
            direct = sun;
            direct_left = sun * past;
        }
    }
    // <if lights>
    for (var k = 0u; k < frame.counts.x; k++) {
        var lamp = vec3f(0.0);
        if (frame.lights[k].kind.x > 2.5) {
            // <if area>
            lamp = area_light(frame.lights[k], wp, n, v, vec3f(1.0), 0.0, 1.0);
            // </if area>
        } else {
            lamp = point_light(frame.lights[k], wp, n, v, vec3f(1.0), 0.0, 1.0);
        }
        direct += lamp;
        direct_left += lamp;
    }
    // </if lights>
    // <if crowd>
    let crowd = crowd_bucket(wp);
    let crowd_end = crowd_cells[crowd + 1u];
    for (var at = crowd_cells[crowd]; at < crowd_end; at++) {
        let k = crowd_cells[at];
        var lamp = vec3f(0.0);
        if (crowd_lamps[k].kind.x > 2.5) {
            // <if area>
            lamp = area_light(crowd_lamps[k], wp, n, v, vec3f(1.0), 0.0, 1.0);
            // </if area>
        } else {
            lamp = point_light(crowd_lamps[k], wp, n, v, vec3f(1.0), 0.0, 1.0);
        }
        direct += lamp;
        direct_left += lamp;
    }
    // </if crowd>
    let before = around + direct;
    let after = around_left + direct_left + thrown * near.fwd.w;
    // (By moonlight in real units there is next to nothing to divide by.)
    let least = vec3f(1e-9);
    let change = clamp((after + least) / (before + least), vec3f(0.0), vec3f(8.0)) - 1.0;

    // What is brighter than the light on it glows by itself, and the air between is lit elsewhere.
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    let shown = picture_at(px);
    var part = min(1.0, dot(before, luma) / max(dot(shown, luma), 1e-9));
    if (frame.ground.w > 0.0) {
        part *= exp(-frame.ground.w * fog_to(wp));
    }
    var sent = shown * change * part;
    // <if sky>
    if (frame.sky_image.w > 0.0) {
        sent *= air_share(length(p));
    }
    // </if sky>
    return vec4f(sent, 1.0);
}
