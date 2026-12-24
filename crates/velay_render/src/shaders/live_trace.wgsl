// What the probes see (after the scene's shader, live_common.wgsl and live_walk.wgsl).

@group(1) @binding(1) var<storage, read> faces: array<u32>;
@group(1) @binding(3) var<storage, read> shine: array<u32>;
@group(1) @binding(4) var<storage, read> before: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> after: array<vec4f>;

// Per probe: how far it was moved out of a wall, in blocks, w how many of each quarter's rays met the backs of
// things (6 bits each; -1 if it stands in the middle of something); then for each quarter
// of its rays the light from +x, +y, +z and the even part, of red, green and blue.
const PROBE = 13u;
const RAYS = 32u;

// Light of the open sky from direction `d`, as the scene's ambient has it.
fn live_sky(d: vec3f) -> vec3f {
    // <if sky>
    // (Few rays stand for the whole of it, so each sees a wide part.)
    var c = textureSampleLevel(env_cube, env_sampler, d, 3.0).rgb;
    // </if sky>
    // <unless sky>
    var c = sky(d);
    // </unless sky>
    if (frame.ambient.w < 1.0) {
        c = mix(frame.ambient.rgb * mix(0.55, 1.0, d.y * 0.5 + 0.5), c, frame.ambient.w);
    }
    // <if weather>
    c = clouded(c);
    // </if weather>
    return c * frame.sky_zenith.w;
}

// A place near `at` that no block fills, or w 0.
fn live_open_place(at: vec3f) -> vec4f {
    if (!is_solid(vec3i(floor(at)))) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    for (var far = 1; far <= 3; far++) {
        for (var k = 0u; k < 6u; k++) {
            var off = vec3f(0.0);
            // (Up first: more often than not it is the floor it stands in.)
            off[(k / 2u + 1u) % 3u] = f32(far) * select(-1.0, 1.0, k % 2u == 0u);
            if (!is_solid(vec3i(floor(at + off)))) {
                return vec4f(off, 1.0);
            }
        }
    }
    return vec4f(0.0);
}

@compute @workgroup_size(4, 4, 4)
fn cs_trace(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= live.probes.xyz)) {
        return;
    }
    let at = (id.x + live.probes.x * (id.y + live.probes.y * id.z)) * PROBE;
    let from_id = vec3i(id) + live.probes_from.xyz;
    let known = live.cells.w == 0u && all(from_id >= vec3i(0)) && all(from_id < vec3i(live.probes.xyz));
    let was = (u32(from_id.x) + live.probes.x * (u32(from_id.y) + live.probes.y * u32(from_id.z))) * PROBE;
    let place = vec3f(id) * 8.0 + 4.5;
    let moved = live_open_place(place);
    let o = place + moved.xyz;
    let whole = live.probes.w == 1u || !known || before[was].w < 0.0 || any(before[was].xyz != moved.xyz);
    var backs = select(u32(max(before[was].w, 0.0)), 0u, whole);
    for (var quarter = 0u; quarter < 4u; quarter++) {
        if (!whole && quarter != live.blocks.w) {
            for (var c = 0u; c < 3u; c++) {
                after[at + 1u + quarter * 3u + c] = before[was + 1u + quarter * 3u + c];
            }
            continue;
        }
        backs &= ~(63u << (quarter * 6u));
        var even = vec3f(0.0);
        var along = mat3x3f();
        for (var k = 0u; k < select(0u, RAYS, moved.w > 0.0); k++) {
            // Spread evenly over the sphere, each quarter's too, and the same from every probe.
            let i = f32(k * 4u + quarter);
            let up = 1.0 - (2.0 * i + 1.0) / f32(RAYS * 4u);
            let round = sqrt(1.0 - up * up);
            let turn = i * 2.3999631;
            let d = vec3f(round * cos(turn), up, round * sin(turn));
            let b = walk(o, d, 0.0, 1e6);
            var light = vec3f(0.0);
            if (b.x < 0) {
                light = live_sky(d);
            } else {
                let one = u32(b.x) + live.blocks.x * (u32(b.y) + live.blocks.y * u32(b.z));
                let other = one + live.blocks.x * live.blocks.y * live.blocks.z;
                let faces_in = vec2u(faces[one * 2u], faces[other * 2u]);
                // The side that faces the ray; its back is dark.
                let to = vec2f(
                    select(1.0, dot(face_normal(faces_in.x), d), faces_in.x != 0u),
                    select(1.0, dot(face_normal(faces_in.y), d), faces_in.y != 0u),
                );
                if (min(to.x, to.y) < 0.0) {
                    light = glow_unpack(shine[select(other, one, to.x < to.y)]);
                } else if (min(to.x, to.y) > 0.2) {
                    backs += 1u << (quarter * 6u);
                }
            }
            // (One small bright thing seen by one ray in many would flash as it moved.)
            let top = max(light.r, max(light.g, light.b));
            light *= min(1.0, 12.0 / max(top, 1e-6));
            even += light;
            along += mat3x3f(light * d.x, light * d.y, light * d.z);
        }
        for (var c = 0u; c < 3u; c++) {
            // Gathered by a surface facing n: mean(L) + 2 mean(L d) . n.
            after[at + 1u + quarter * 3u + c] = vec4f(2.0 * along[0][c], 2.0 * along[1][c], 2.0 * along[2][c], even[c]) / f32(RAYS);
        }
    }
    after[at] = vec4f(moved.xyz, select(-1.0, f32(backs), moved.w > 0.0));
}
