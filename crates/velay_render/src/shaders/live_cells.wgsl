// The light in each cell of the air, from the probes about it that it can see (after live_walk.wgsl): what
// surfaces are lit by.

@group(1) @binding(4) var<storage, read> probes: array<vec4f>;
@group(1) @binding(5) var<storage, read> before: array<vec2u>;
@group(1) @binding(6) var<storage, read_write> after: array<vec2u>;
@group(1) @binding(7) var out_r: texture_storage_3d<rgba16float, write>;
@group(1) @binding(8) var out_g: texture_storage_3d<rgba16float, write>;
@group(1) @binding(9) var out_b: texture_storage_3d<rgba16float, write>;

const PROBE = 13u;

fn half_pack(v: vec4f) -> vec2u {
    return vec2u(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn half_unpack(v: vec2u) -> vec4f {
    return vec4f(unpack2x16float(v.x), unpack2x16float(v.y));
}

// Whether a probe stands in the open, by how many of its 128 rays met the backs of things.
fn probe_sees(w: f32) -> bool {
    let b = u32(max(w, 0.0));
    return w >= 0.0 && (b & 63u) + ((b >> 6u) & 63u) + ((b >> 12u) & 63u) + (b >> 18u) <= 32u;
}

fn cell_at(c: vec3i) -> u32 {
    return (u32(c.x) + live.cells.x * (u32(c.y) + live.cells.y * u32(c.z))) * 3u;
}

fn cell_known(c: vec3i) -> bool {
    return live.cells.w == 0u && all(c >= vec3i(0)) && all(c < vec3i(live.cells.xyz));
}

@compute @workgroup_size(4, 4, 4)
fn cs_cells(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= live.cells.xyz)) {
        return;
    }
    let to = cell_at(vec3i(id));
    let from_id = vec3i(id) + live.cells_from.xyz;
    let known = cell_known(from_id);
    var was = array<vec4f, 3>();
    if (known) {
        let f = cell_at(from_id);
        for (var c = 0u; c < 3u; c++) {
            was[c] = half_unpack(before[f + c]);
        }
    }
    var now = was;
    // A quarter of them a frame, spread about.
    let turn = u32(from_id.x + from_id.y * 2 + from_id.z * 3 + 1024) % 4u;
    if (live.probes.w == 1u || !known || turn == live.blocks.w) {
        var sum = array<vec4f, 3>();
        var total = 0.0;
        var nook = false;
        let p = vec3f(id) * 2.0 + 0.5;
        if (is_solid(vec3i(id) * 2)) {
            // Inside a wall or a floor, where only the half-way reading of a neighbour looks: as they are, and
            // mostly as the darker of them, so that no daylight shows through along a ceiling's edge.
            // (Those past its edges and corners too: at a room's corner none but one of them is in the room.)
            for (var k = 0; k < 27; k++) {
                let off = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
                let c = from_id + off;
                if (cell_known(c) && !is_solid((vec3i(id) + off) * 2)) {
                    let f = cell_at(c);
                    let r = half_unpack(before[f]);
                    let g = half_unpack(before[f + 1u]);
                    let b = half_unpack(before[f + 2u]);
                    let bright = max(r.w, 0.0) + max(g.w, 0.0) + max(b.w, 0.0) + 1e-3;
                    let weight = 1.0 / (bright * bright);
                    sum[0] += r * weight;
                    sum[1] += g * weight;
                    sum[2] += b * weight;
                    total += weight;
                }
            }
        } else {
            let g = (p - 4.5) / 8.0;
            let base = floor(g);
            let part = g - base;
            for (var k = 0u; k < 8u; k++) {
                let o = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u));
                let c = vec3u(clamp(base + o, vec3f(0.0), vec3f(live.probes.xyz) - 1.0));
                let at = (c.x + live.probes.x * (c.y + live.probes.y * c.z)) * PROBE;
                let head = probes[at];
                if (!probe_sees(head.w)) {
                    continue;
                }
                let near = o * part + (1.0 - o) * (1.0 - part);
                var weight = max(near.x * near.y * near.z, 1e-4);
                let place = vec3f(c) * 8.0 + 4.5 + head.xyz;
                if (!open_between(p, place, 0.0, 0.0)) {
                    continue;
                }
                for (var j = 0u; j < 3u; j++) {
                    for (var q = 0u; q < 4u; q++) {
                        sum[j] += probes[at + 1u + q * 3u + j] * weight * 0.25;
                    }
                }
                total += weight;
            }
            if (total == 0.0) {
                // A nook that sees none of them: what comes to it from the cells beside it.
                nook = true;
                for (var k = 0u; k < 6u; k++) {
                    var off = vec3i(0);
                    off[k / 2u] = select(-1, 1, k % 2u == 0u);
                    let b = vec3i(id) * 2 + off;
                    total += 1.0;
                    if (!is_solid(b) && !is_solid(b + off) && cell_known(from_id + off)) {
                        let f = cell_at(from_id + off);
                        for (var j = 0u; j < 3u; j++) {
                            sum[j] += half_unpack(before[f + j]);
                        }
                    }
                }
            }
        }
        if (total > 0.0) {
            // Small changes ease in, so that nothing flickers; a lamp switched on is there at once.
            let a = vec3f(was[0].w, was[1].w, was[2].w);
            let b = vec3f(sum[0].w, sum[1].w, sum[2].w) / total;
            let change = dot(abs(a - b), vec3f(1.0)) / max(dot(max(a, b), vec3f(1.0)), 1e-4);
            var rate = select(1.0, max(live.how.x, smoothstep(0.1, 0.5, change)), known);
            // (Nooks take from each other, and would swing if they went further than told.)
            rate = select(rate, 1.0, nook);
            for (var j = 0u; j < 3u; j++) {
                now[j] = mix(was[j], sum[j] / total, rate);
            }
        }
    }
    for (var c = 0u; c < 3u; c++) {
        after[to + c] = half_pack(now[c]);
    }
    textureStore(out_r, id, now[0]);
    textureStore(out_g, id, now[1]);
    textureStore(out_b, id, now[2]);
}
