// Fog that light shines in (`Environment::lit_fog`; fog.rs), built after the scene's own shader: what
// each cell of air hides a metre, and the light it sends to the eye.

@group(1) @binding(1) var fog_made: texture_storage_3d<rgba16float, write>;

// The light all round a point, from the sky or the baked light there: the mean of what comes from above
// and from below, as drops throw it every way.
fn fog_round(p: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    for (var k = 0; k < 2; k++) {
        let n = vec3f(0.0, f32(1 - 2 * k), 0.0);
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
        sum += light;
    }
    return sum * 0.5;
}

// The share of a light's rays along `way` that a drop throws back along `ray`, to the eye: mostly onward
// (Henyey-Greenstein), over a part that has been thrown from drop to drop so often that it goes every
// way (thick fog would be near black without it).
fn fog_throws(way: vec3f, ray: vec3f) -> f32 {
    let g = fog.shape.z;
    let c = dot(way, -ray);
    return (2.0 + (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-3), 1.5)) / (4.0 * PI);
}

// <if lamp_shadows>
// As `lamp_shadow`, from one look, for a point in the air.
fn fog_lamp_open(lt: Light, p: vec3f, out: vec3f) -> f32 {
    var face = u32(lt.kind.y) - 1u;
    if (lt.kind.x < 1.5) {
        let a = abs(out);
        if (a.x >= a.y && a.x >= a.z) {
            face += select(0u, 1u, out.x < 0.0);
        } else if (a.y >= a.z) {
            face += select(2u, 3u, out.y < 0.0);
        } else {
            face += select(4u, 5u, out.z < 0.0);
        }
    }
    let q = frame.lamp_vp[face] * vec4f(p, 1.0);
    if (q.w <= 0.0) {
        return 1.0;
    }
    let ndc = q.xyz / q.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || ndc.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(lamp_map, shadow_sampler, uv, face, ndc.z);
}
// </if lamp_shadows>

// What a lamp adds to the light a drop at `p` throws back along `ray`.
fn fog_lamp(lt: Light, p: vec3f, ray: vec3f) -> vec3f {
    let to_l = lt.pos_range.xyz - p;
    let d2 = dot(to_l, to_l);
    let range2 = lt.pos_range.w * lt.pos_range.w;
    if (d2 >= range2) {
        return vec3f(0.0);
    }
    let l = to_l * inverseSqrt(max(d2, 1e-8));
    let q = d2 / range2;
    var atten = 1.0 - q * q;
    // (In real units a lamp is a point, and the air touching it would be brighter than anything: no
    // nearer than a hand's breadth.)
    atten = atten * atten / (d2 + max(lt.shape.y, 0.01));
    if (lt.kind.x > 2.5) {
        // A glowing rectangle, by how large it looks: up close, half of all that is round the drop.
        let area = 4.0 * lt.right.w * lt.shape.x;
        atten = (1.0 - q * q) * (1.0 - q * q) * max(dot(-l, lt.dir_cos.xyz), 0.0) * area / (d2 + area / PI);
    } else if (lt.kind.x > 1.5) {
        let cd = dot(-l, normalize(lt.dir_cos.xyz));
        atten *= smoothstep(lt.dir_cos.w, mix(lt.dir_cos.w, 1.0, 0.2), cd);
    }
    if (atten <= 0.0) {
        return vec3f(0.0);
    }
    // <if lamp_shadows>
    if (lt.kind.y > 0.5) {
        atten *= fog_lamp_open(lt, p, -to_l);
    }
    // </if lamp_shadows>
    var light = lt.color_intensity.rgb * lt.color_intensity.w * atten;
    // <if masks>
    light *= light_mask(lt, -l);
    // </if masks>
    return light * fog_throws(-l, ray);
}

// One of `count` places in a cell, spread over it: the middle, if there is but one.
fn fog_place(id: vec3u, k: u32, count: u32) -> vec3f {
    var off = vec2f(0.5);
    if (count > 1u) {
        off = vec2f(f32(k & 1u), f32((k + (k >> 1u)) & 1u)) * 0.5 + 0.25;
    }
    let ahead = fog_ahead((f32(id.z) + (f32(k) + 0.5) / f32(count)) / f32(FOG_DEEP));
    return fog.eye.xyz + fog_ray((vec2f(id.xy) + off) / vec2f(textureDimensions(fog_made).xy)) * ahead;
}

// How much of a volume's density the way through a cell meets, on the whole. A far cell is deeper than a
// small volume, which it would else miss, or be filled with.
fn fog_share_of(v: FogVolume, ray: vec3f, start: f32, end: f32) -> f32 {
    let eye = vec4f(fog.eye.xyz, 1.0);
    let o = vec3f(dot(v.into[0], eye), dot(v.into[1], eye), dot(v.into[2], eye));
    let d = vec3f(dot(v.into[0].xyz, ray), dot(v.into[1].xyz, ray), dot(v.into[2].xyz, ray));
    let round = v.glow.w < 0.0;
    var near = start;
    var far = end;
    if (round) {
        let a = max(dot(d, d), 1e-20);
        let b = dot(o, d) / a;
        let c = b * b - (dot(o, o) - 1.0) / a;
        if (c <= 0.0) {
            return 0.0;
        }
        near = max(near, -b - sqrt(c));
        far = min(far, -b + sqrt(c));
    } else {
        let flat_d = select(d, vec3f(1e-9), abs(d) < vec3f(1e-9));
        let t0 = (-1.0 - o) / flat_d;
        let t1 = (1.0 - o) / flat_d;
        let enters = min(t0, t1);
        let leaves = max(t0, t1);
        near = max(near, max(enters.x, max(enters.y, enters.z)));
        far = min(far, min(leaves.x, min(leaves.y, leaves.z)));
    }
    if (far <= near) {
        return 0.0;
    }
    var sum = 0.0;
    for (var k = 0; k < 4; k++) {
        let q = o + d * mix(near, far, (f32(k) + 0.5) / 4.0);
        let a = abs(q);
        let out = select(max(a.x, max(a.y, a.z)), length(q), round);
        sum += smoothstep(0.0, 1.0, (1.0 - out) / abs(v.glow.w)) * 0.25;
    }
    return sum * (far - near) / (end - start);
}

@compute @workgroup_size(4, 4, 4)
fn cs_fill(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(fog_made);
    if (any(id >= size)) {
        return;
    }
    let ray = fog_ray((vec2f(id.xy) + 0.5) / vec2f(size.xy));
    let start = fog_ahead(f32(id.z) / f32(FOG_DEEP));
    let end = fog_ahead(f32(id.z + 1u) / f32(FOG_DEEP));
    let p = fog.eye.xyz + ray * (start + end) * 0.5;

    // ----- how much a metre of it hides, and in what colour it throws light -----
    var thick = fog.color.w;
    if (thick > 0.0 && fog.shape.y > 0.0) {
        thick *= exp(-max(p.y - fog.shape.x, 0.0) / fog.shape.y);
    }
    if (thick > 0.0 && fog.light.z > 0.0) {
        // Two fields turned from each other, of breadths that don't divide, so no repeat shows.
        let s = fog.light.w;
        let q = vec3f(p.x - fog.drift.x, p.y, p.z - fog.drift.y);
        let turned = vec3f(q.x * 0.8 - q.z * 0.6, q.y, q.x * 0.6 + q.z * 0.8);
        let broad = textureSampleLevel(vein_noise, vein_sampler, q / (3.0 * s) + vec3f(0.0, fog.drift.z, 0.0), 0.0).x;
        let fine = textureSampleLevel(vein_noise, vein_sampler, turned / (1.3 * s) - vec3f(0.0, 1.7 * fog.drift.z, 0.0), 0.0).w;
        thick *= mix(1.0, 1.8 * smoothstep(0.4, 0.64, broad * 0.6 + fine * 0.4), fog.light.z);
    }
    var tint = fog.color.rgb * thick;
    var glow = vec3f(0.0);
    var cleared = 0.0;
    for (var k = 0u; k < u32(fog.eye.w); k++) {
        let v = fog.volumes[k];
        let part = v.color.w * fog_share_of(v, ray, start, end);
        if (part == 0.0) {
            continue;
        }
        if (part < 0.0) {
            cleared -= part;
            continue;
        }
        thick += part;
        tint += v.color.rgb * part;
        glow += v.glow.rgb * part;
    }
    let left = max(thick - cleared, 0.0) / max(thick, 1e-9);
    thick *= left;
    tint *= left;
    glow *= left;
    if (thick <= 1e-7) {
        textureStore(fog_made, id, vec4f(0.0));
        return;
    }

    // ----- the light there -----
    let way = normalize(ray);
    var light = fog_round(p) * fog.shape.w;
    if (frame.sun_dir.w > 0.5 && fog.light.x > 0.0) {
        // Its shadow from four places in the cell, so that an edge falls softly across it.
        var open = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let at = fog_place(id, k, 4u);
            // (What moves is in the shadow maps even where the rest is traced.)
            open += far_shadow(at, vec3f(0.0), 1.0) * rt_sun_in_air(at) * 0.25;
        }
        var sun = frame.sun_color.rgb * open * fog.light.x;
        // <if masks>
        sun *= sun_mask(p);
        // </if masks>
        // <if weather>
        sun *= cloud_sun(p);
        // </if weather>
        light += sun * fog_throws(frame.sun_dir.xyz, way);
    }
    // <if lights>
    // (Cells far off are deeper than a street lamp's cone is wide.)
    let places = clamp(u32(ceil((end - start) / 0.5)), 1u, 4u);
    var lamps = vec3f(0.0);
    for (var j = 0u; j < places; j++) {
        let here = fog_place(id, j, places);
        for (var k = 0u; k < frame.counts.x; k++) {
            lamps += fog_lamp(frame.lights[k], here, way);
        }
        // <if crowd>
        let crowd = crowd_bucket(here);
        let crowd_end = crowd_cells[crowd + 1u];
        for (var at = crowd_cells[crowd]; at < crowd_end; at++) {
            lamps += fog_lamp(crowd_lamps[crowd_cells[at]], here, way);
        }
        // </if crowd>
    }
    light += lamps * fog.light.y / f32(places);
    // </if lights>
    // (Past what a half float holds is infinity, which would turn into black squares.)
    textureStore(fog_made, id, vec4f(min(light * tint + glow, vec3f(6e4)), thick));
}
