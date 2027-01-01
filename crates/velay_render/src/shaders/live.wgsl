// How light goes about the blocks, built after the scene's own shader: what each surface gives off, and what
// the probes then see of it.

@group(1) @binding(1) var<storage, read> faces: array<u32>;

// How much of a lamp reaches a block's surface, over pi.
fn live_lamp(lt: Light, p: vec3f, n: vec3f) -> vec3f {
    let to_l = lt.pos_range.xyz - p;
    let d2 = dot(to_l, to_l);
    let range2 = lt.pos_range.w * lt.pos_range.w;
    let nl = dot(n, to_l);
    if (d2 >= range2 || nl <= 0.0) {
        return vec3f(0.0);
    }
    let l = to_l * inverseSqrt(max(d2, 1e-8));
    let q = d2 / range2;
    var atten = (1.0 - q * q) * (1.0 - q * q);
    if (lt.kind.x > 2.5) {
        let area = 4.0 * lt.right.w * lt.shape.x;
        atten *= max(dot(-l, lt.dir_cos.xyz), 0.0) * area / (d2 + area / PI);
    } else {
        // (No nearer than half a block, or one that holds a lamp would be brighter than anything.)
        atten /= max(d2 + lt.shape.y, live.origin.w * live.origin.w * 0.25);
        if (lt.kind.x > 1.5) {
            atten *= smoothstep(lt.dir_cos.w, mix(lt.dir_cos.w, 1.0, 0.2), dot(-l, normalize(lt.dir_cos.xyz)));
        }
    }
    var light = lt.color_intensity.rgb * lt.color_intensity.w * atten * dot(n, l) / PI;
    if (max(light.r, max(light.g, light.b)) < 1e-4) {
        return vec3f(0.0);
    }
    // <if masks>
    light *= light_mask(lt, -l);
    // </if masks>
    // Past the surface itself, and short of what the lamp is set in or hangs from.
    let a = (p - live.origin.xyz) / live.origin.w + n;
    let lamp = (lt.pos_range.xyz - live.origin.xyz) / live.origin.w;
    let far = length(lamp - a);
    if (far > 1.65) {
        let b = walk(a, (lamp - a) / far, 0.75, far - 0.9);
        if (b.x >= 0) {
            // The globe a lamp stands in glows, and lets its light out.
            let one = u32(b.x) + live.blocks.x * (u32(b.y) + live.blocks.y * u32(b.z));
            let other = one + live.blocks.x * live.blocks.y * live.blocks.z;
            let glows = (faces[one * 2u + 1u] | faces[other * 2u + 1u]) != 0u;
            if (!glows || distance(vec3f(b) + 0.5, lamp) > 3.0) {
                return vec3f(0.0);
            }
        }
    }
    return light;
}

@group(1) @binding(3) var<storage, read_write> shine: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn cs_shine(@builtin(global_invocation_id) id: vec3u) {
    var b = id;
    let all_blocks = live.probes.w == 1u || live.cells_from.w == 1;
    if (!all_blocks) {
        b.z = b.z * 4u + live.blocks.w;
    }
    if (any(b >= live.blocks.xyz)) {
        return;
    }
    let one = b.x + live.blocks.x * (b.y + live.blocks.y * b.z);
    let all = live.blocks.x * live.blocks.y * live.blocks.z;
    let there = is_solid(vec3i(b));
    for (var side = 0u; side < 2u; side++) {
        let at = one + side * all;
        let face = select(0u, faces[at * 2u], there);
        if (face == 0u) {
            shine[at] = 0u;
            continue;
        }
        let n = face_normal(face);
        let p = live.origin.xyz + (vec3f(b) + 0.5) * live.origin.w;
        var light = vec3f(0.0);
        let nl = -dot(n, frame.sun_dir.xyz);
        if (frame.sun_dir.w > 0.5 && nl > 0.0) {
            if (walk(vec3f(b) + 0.5 + n, -frame.sun_dir.xyz, 0.75, 1e6).x < 0) {
                var sun = frame.sun_color.rgb * nl / PI;
                // <if masks>
                sun *= sun_mask(p);
                // </if masks>
                // <if weather>
                sun *= cloud_sun(p);
                // </if weather>
                light += sun;
            }
        }
        // <if lights>
        for (var k = 0u; k < frame.counts.x; k++) {
            light += live_lamp(frame.lights[k], p, n);
        }
        // </if lights>
        // <if crowd>
        let cell = crowd_bucket(p);
        let cell_end = crowd_cells[cell + 1u];
        for (var k = crowd_cells[cell]; k < cell_end; k++) {
            light += live_lamp(crowd_lamps[crowd_cells[k]], p, n);
        }
        // </if crowd>
        // What it was seen to receive from the others before now: one bounce more each time round.
        if (live.cells.w == 0u) {
            // (Which lies as it did before the box moved.)
            let q = p + vec3f(live.cells_from.xyz) * 2.0 * live.origin.w;
            light += probes_read(q, q + n * live.origin.w * 2.0, n).rgb * live.how.y;
        }
        // (No surface gives back all the light there is, or it would never settle.)
        shine[at] = glow_pack(min(face_color(face), vec3f(0.95)) * light + glow_unpack(faces[at * 2u + 1u]));
    }
}
