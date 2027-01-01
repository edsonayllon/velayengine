// Forward PBR: GGX specular, Lambert diffuse, one sun with cascaded shadows, point, spot
// and rectangle lights, a sky-gradient ambient, and exponential fog. Output is linear HDR.
// (Prefixed with common.wgsl at build time.)

const PI: f32 = 3.14159265;
const MAX_LIGHTS: u32 = 24u;
const LAMP_LAYERS: u32 = 26u;

struct Light {
    pos_range: vec4f,       // xyz position, w range
    color_intensity: vec4f, // rgb color, w intensity
    dir_cos: vec4f,         // xyz direction the spot points, w cos(cone half-angle)
    // x: 1 point, 2 spot, 3 rectangle; y its first shadow map + 1 (0 = casts none; a point light has six, for
    // +X -X +Y -Y +Z -Z); z the width of a shadow texel a metre from the light; w 1 if rays may find it hidden
    kind: vec4f,
    right: vec4f, // xyz the light's own right, w half a rectangle's width
    // x half a rectangle's height, y what is added to the squared distance, z its profile's layer
    // of `light_masks` + 1 (0 = none), w its cookie's
    shape: vec4f,
}

// A figure's own key and rim (FigureLight), already placed for this view. They light only the
// instances that point at them.
struct Figure {
    key_dir: vec4f,   // xyz toward the key, w intensity
    key_color: vec4f, // w share of the ambient the figure receives
    rim_dir: vec4f,   // xyz toward the rim, w intensity
    rim_color: vec4f,
}

const MAX_FIGURES: u32 = 8u;

// A room as its polished surfaces mirror it (mirrors.rs).
struct Mirror {
    lo: vec4f, // the box's lowest corner, w metres it fades over past its sides
    hi: vec4f, // its highest, w strength
    at: vec4f, // where it was seen from, w its cube of `mirror_cubes`
}
const MAX_MIRRORS = 4u;

struct Frame {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    cascade_vp: array<mat4x4f, 4>,
    cascade_splits: vec4f, // view depth where each cascade ends
    cascade_texel: vec4f,  // world size of one shadow texel per cascade
    camera_pos: vec4f,
    camera_fwd: vec4f,     // w cascade count
    sun_dir: vec4f,        // xyz direction light travels, w = 1 if there is a sun
    sun_color: vec4f,      // rgb premultiplied by intensity, w = 1 if the sun casts shadows
    sky_zenith: vec4f,     // w ambient intensity
    sky_horizon: vec4f,    // w exposure
    ground: vec4f,         // w fog density
    fog_color: vec4f,      // w painterly amount
    ambient: vec4f,        // rgb ambient colour, w sky share of the ambient (1 = all sky)
    sky_band: vec4f,       // rgb mid-sky band, w its elevation (sine of the angle)
    sky_params: vec4f,     // x 1 if there is a band, y sun disc size (0 = none)
    clip_plane: vec4f,     // discard where dot(xyz, p) + w < 0 (the mirrored view); 0 = none
    water: vec4f,          // x reflection strength, y ripple, z seconds, w 1 in the mirrored view
    // w 1 for the cheap shadow filter (`Environment::soft_shadows` off).
    viewport: vec4f,       // xy target size in pixels, z 1 if traced light comes from the
                           // trace pass's texture (else, in the mirrored view, from the pixel)
    rt: vec4f,             // traced light: x 1 if the sun's shadow is traced, y tangent of the
                           // sun's angular radius, z occlusion strength (0 = off), w its reach
    counts: vec4u,         // x light count, y shadow map size, z shadow rays, w occlusion rays
    lens: vec4f,           // x view depth past which the lens blurs a point wide enough that it
                           // is shaded the cheap way (`soft_far`); 0 = shade everything fully;
                           // y 1 / the side of a cell of `crowd_lamps`; z how much of the light all round
                           // rays gathered, w 1 if they ask for the lamps' shadows too (cast.rs)
    lights: array<Light, MAX_LIGHTS>,
    figures: array<Figure, MAX_FIGURES>,
    probe_min: vec4f,  // xyz the first light probe's place, w how strong they are (0 = none)
    probe_size: vec4f, // xyz the box the probes stand in, w metres between them (negative: live light)
    // x the height the fog lies up to, y the metres it thins over (0 = even fog); z the tangent of half
    // the sun's width (0 = every shadow is as soft)
    mist: vec4f,
    // A sky that is a picture: x 1 the atmosphere's, 2 a photograph (0 = the colours above), y how
    // far it is turned, z how bright the stars are, w how strongly distance fades into it
    sky_image: vec4f,
    sky_sh: array<vec4f, 9>, // its light on a surface facing each way (sky_image.rs)
    sun_cookie: vec4f, // x its layer of `light_masks` + 1 (0 = none), y metres a repeat, zw its drift
    lamp_vp: array<mat4x4f, LAMP_LAYERS>, // each lamp shadow map's view and projection
    // x how many baked reflections there are, y the first instance of the planar mirror's own mesh
    // and z how many it has
    mirror_count: vec4u,
    mirrors: array<Mirror, MAX_MIRRORS>, // smallest box first
    // The weather (`Weather`): x how wet it has made things, y how much snow lies, z how hard it
    // rains, w the layer of `lamp_map` that looks straight down + 1 (0 = nothing gives shelter); the next
    // one sees farther
    weather: vec4f,
    clouds: vec4f,      // the sky and drift of `cloud_over` (cloud_map.wgsl)
    cloud_drift: vec4f,
    cloud_shade: vec4f, // x how high clouds are, y how dark their shade, z how closed the sky, w lightning
    // x the weather's clock, y how many pools there are, z where the ground under things that blend into it is
    // found (`land::Settled`): the first of the matrices of `joints` that tell each instance's (0 = none),
    // w likewise the figures that shade what is near them (limbs.rs)
    rainfall: vec4f,
    // Water: where its middle is and how deep it goes (0 = to the bottom), its x axis on the ground and
    // half its size
    pools: array<vec4f, 8>,
    // The sun's shadow in squares (pages.rs): from the world to metres on its plane and depth in the maps; x how
    // many metres a pixel covers a metre off, y at any distance in a view without perspective, z levels coarser than
    // that asks for, w how far from the eye it goes
    pages_vp: mat4x4f,
    pages: vec4f,
    // Large pictures: one pixel of every x each way asks for what it reads (0: none), from yz on; w how many levels
    // coarser than its size it reads
    mosaic: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(4) var shadow_map: texture_depth_2d_array;
@group(0) @binding(5) var shadow_sampler: sampler_comparison;
// The sky prefiltered by GGX: mip = roughness * (levels - 1) (ibl.rs).
@group(0) @binding(7) var env_cube: texture_cube<f32>;
@group(0) @binding(8) var env_sampler: sampler;
// The slow fields veined stone is drawn from (`veined`).
@group(0) @binding(12) var vein_noise: texture_3d<f32>;
@group(0) @binding(13) var vein_sampler: sampler;
// The shadow maps of point and spot lights (`Light::kind`.y), one layer a face.
@group(0) @binding(14) var lamp_map: texture_depth_2d_array;
// Baked light (LightProbes; probes.rs), a texture for each of red, green and blue: the light from
// +x, +y and +z, and the even part.
@group(0) @binding(15) var probes_r: texture_3d<f32>;
@group(0) @binding(16) var probes_g: texture_3d<f32>;
@group(0) @binding(17) var probes_b: texture_3d<f32>;
// What lights shine through, and the shapes of measured lamps, a layer each (masks.rs).
@group(0) @binding(18) var light_masks: texture_2d_array<f32>;
// The tables of a glowing rectangle's light (`area_tables` in masks.rs).
@group(0) @binding(19) var area_tables: texture_2d_array<f32>;
const ENV_LEVELS: f32 = 6.0;
// Material maps (glTF conventions). The water pass binds only 0 and 1 (the mirrored view).
// <if mirrors>
@group(0) @binding(20) var mirror_cubes: texture_cube_array<f32>;
// </if mirrors>

// <if crowd>
// The lamps past those in `frame.lights`, and the cells of space they are found by (crowd.rs): where
// each bucket's list begins, one more for where the last ends, then the lists.
@group(0) @binding(21) var<storage, read> crowd_lamps: array<Light>;
@group(0) @binding(22) var<storage, read> crowd_cells: array<u32>;
const CROWD_BUCKETS = 16384u;

// Which bucket holds the lamps that reach a point.
fn crowd_bucket(p: vec3f) -> u32 {
    let c = vec3u(vec3i(floor(p * frame.lens.y)));
    let h = (c.x * 73856093u) ^ (c.y * 19349663u) ^ (c.z * 83492791u);
    return (h ^ (h >> 15u)) % CROWD_BUCKETS;
}
// </if crowd>

@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;   // tangent space, linear
@group(1) @binding(3) var orm_tex: texture_2d<f32>;      // R occlusion, G roughness, B metallic
@group(1) @binding(4) var emissive_tex: texture_2d<f32>; // sRGB, times the emissive factor

@group(1) @binding(5) var height_tex: texture_2d<f32>;   // bumps (`Surface::relief`), as sRGB

// A point of the ground under a thing (`land::Settled`): its colour, and its height in w.
fn ground_node(block: u32, k: u32) -> vec4f {
    var part = joints[block + (k + 2u) / 8u];
    let pair = part[((k + 2u) / 2u) % 4u];
    let at = select(pair.xy, pair.zw, k % 2u == 1u);
    let c = vec3f(floor(at.y / 65536.0), floor(at.y / 256.0) % 256.0, at.y % 256.0) / 255.0;
    return vec4f(c * c, at.x);
}

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) inst: u32,
    @location(4) tangent: vec4f,
    // <if tinted>
    @location(5) color: vec3f,
    // </if tinted>
    // <if light_map>
    @location(6) light_at: vec2f, // on the picture of the light baked onto it (lightmap.rs)
    // </if light_map>
}

fn vs_out(idx: u32, wp: vec3f, n: vec3f, v: VsIn, t: vec4f) -> VsOut {
    var o: VsOut;
    o.clip = frame.view_proj * vec4f(wp, 1.0);
    o.world_pos = wp;
    o.normal = n;
    o.uv = v.uv;
    o.inst = idx;
    o.tangent = t;
    // <if tinted>
    o.color = v.color.rgb * v.color.rgb;
    // </if tinted>
    // <if light_map>
    o.light_at = vec2f(dot(v.color.xy, vec2f(65280.0, 255.0)), dot(v.color.zw, vec2f(65280.0, 255.0))) / 65535.0;
    // </if light_map>
    return o;
}

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> VsOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    if (inst.params.z < 0.0) {
        let m = apply_morphs(inst, u32(-inst.params.z), vid, v.pos, v.normal);
        return vs_out(idx, model_point(inst, m.pos), model_normal(inst, m.normal), v, model_tangent(inst, v.tangent));
    }
    return vs_out(idx, model_point(inst, v.pos), model_normal(inst, v.normal), v, model_tangent(inst, v.tangent));
}

@vertex
fn vs_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> VsOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var pos = v.pos;
    var normal = v.normal;
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        let m = apply_morphs(inst, h, vid, pos, normal);
        pos = m.pos;
        normal = m.normal;
    }
    let sm = skin_matrix(s, base);
    let p = (sm * vec4f(pos, 1.0)).xyz;
    let n = (sm * vec4f(normal, 0.0)).xyz;
    let t = vec4f((sm * vec4f(v.tangent.xyz, 0.0)).xyz, v.tangent.w);
    return vs_out(idx, model_point(inst, p), model_normal(inst, n), v, model_tangent(inst, t));
}

// <if weather>
// What a flash of lightning adds to the sky's light.
const LIGHTNING = vec3f(0.6, 0.7, 0.95);

// The sun left on `p` by the clouds over it.
fn cloud_sun(p: vec3f) -> f32 {
    let up = frame.cloud_shade.x - p.y;
    if (frame.clouds.x <= 0.0 || up <= 0.0) {
        return 1.0;
    }
    let to = -frame.sun_dir.xyz;
    let over = cloud_over(p.xz + to.xz * (up / max(to.y, 0.12)), frame.clouds, frame.cloud_drift);
    return 1.0 - frame.cloud_shade.y * smoothstep(0.0, 0.7, over);
}

// The light of the sky `c` once clouds have closed it: grey, with the sun's in it, and lightning's.
fn clouded(c: vec3f) -> vec3f {
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    let grey = dot(c, luma) * 0.85 + dot(frame.sun_color.rgb, luma) * max(-frame.sun_dir.y, 0.0) * frame.sun_dir.w * 0.15;
    return mix(c, vec3f(0.96, 0.99, 1.04) * grey * (1.0 - 0.35 * frame.weather.z), frame.cloud_shade.z)
        + LIGHTNING * frame.cloud_shade.w;
}

// How much of what falls from the sky reaches `p`: none under a roof.
fn open_to_sky(p: vec3f) -> f32 {
    if (frame.weather.w < 0.5) {
        return 1.0;
    }
    var layer = i32(frame.weather.w) - 1;
    var q = frame.lamp_vp[layer] * vec4f(p + vec3f(0.0, 0.25, 0.0), 1.0);
    if (any(abs(q.xy) > vec2f(0.98)) || q.z < 0.0 || q.z > 1.0) {
        layer += 1;
        q = frame.lamp_vp[layer] * vec4f(p + vec3f(0.0, 0.6, 0.0), 1.0);
        if (any(abs(q.xy) > vec2f(0.98)) || q.z < 0.0 || q.z > 1.0) {
            return 1.0;
        }
    }
    let uv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    // A soft edge: the wind drives some of it in.
    var open = 0.0;
    for (var k = 0; k < 9; k++) {
        let to = vec2f(f32(k % 3) - 1.0, f32(k / 3) - 1.0) * 1.7 / 512.0;
        open += textureSampleCompareLevel(lamp_map, shadow_sampler, uv + to, layer, q.z);
    }
    return open / 9.0;
}

// Whether `p` lies under water.
fn in_pool(p: vec3f) -> bool {
    for (var k = 0u; k < u32(frame.rainfall.y); k++) {
        let at = frame.pools[k * 2u];
        let turn = frame.pools[k * 2u + 1u];
        let off = p.xz - at.xz;
        let own = abs(vec2f(dot(off, turn.xy), dot(off, vec2f(-turn.y, turn.x))));
        if (p.y < at.y - 0.02 && (at.w <= 0.0 || p.y > at.y - at.w - 0.05) && all(own < turn.zw)) {
            return true;
        }
    }
    return false;
}

// The slope of the rings drops make on standing water.
fn rain_rings(p: vec2f, hard: f32) -> vec2f {
    var slope = vec2f(0.0);
    for (var k = 0; k < 2; k++) {
        let at = p * (5.0 + f32(k) * 1.7) + f32(k) * 7.3;
        let cell = floor(at);
        let own = fract(sin(dot(cell, vec2f(12.9898, 78.233)) + f32(k)) * 43758.547);
        let time = frame.rainfall.x * 1.4 + own;
        // Another place in the cell with every drop, and not all of them get one.
        let turn = fract(sin(own * 91.7 + floor(time) * 3.17) * 43758.547);
        let out = at - cell - 0.5 - (vec2f(turn, fract(turn * 17.0)) - 0.5) * 0.4;
        let far = length(out);
        let ring = fract(time) * 0.32;
        let near = (far - ring) * 22.0;
        slope += out / max(far, 1e-3) * near * exp(-near * near) * (1.0 - fract(time)) * step(turn, hard);
    }
    return slope;
}
// </if weather>

// Fog that thins with height (`Environment::fog_falloff`): full up to a base, then falling off.
// This is its density summed from the base up to `y`.
fn fog_rise(y: f32, base: f32, falloff: f32) -> f32 {
    let up = y - base;
    return select(falloff * (1.0 - exp(-max(up, 0.0) / falloff)), up, up <= 0.0);
}

// How much fog (metres of it at full density) lies on the straight way from height `a` to `b`,
// `len` metres long.
fn fog_between(a: f32, b: f32, len: f32, base: f32, falloff: f32) -> f32 {
    if (falloff <= 0.0) {
        return len;
    }
    if (abs(b - a) < 0.01) {
        return len * exp(-max((a + b) * 0.5 - base, 0.0) / falloff);
    }
    return len * (fog_rise(b, base, falloff) - fog_rise(a, base, falloff)) / (b - a);
}

// The fog between the eye and a point. The mirrored view's eye stands under the mirror; the light
// it sees came down to the mirror and back up, so the part below counts at the height above.
fn fog_to(p: vec3f) -> f32 {
    let eye = frame.camera_pos.xyz;
    let len = length(eye - p);
    let clip = frame.clip_plane;
    if (frame.water.w > 0.5 && clip.y > 0.5 && frame.mist.y > 0.0) {
        let top = -clip.w / clip.y;
        let share = clamp((top - eye.y) / max(p.y - eye.y, 1e-3), 0.0, 1.0);
        return fog_between(2.0 * top - eye.y, top, len * share, frame.mist.x, frame.mist.y)
            + fog_between(top, p.y, len * (1.0 - share), frame.mist.x, frame.mist.y);
    }
    return fog_between(eye.y, p.y, len, frame.mist.x, frame.mist.y);
}

// The sky as a function of direction; also the ambient light source unless `ambient` is set.
// Above the horizon: horizon -> zenith, halfway at the band height; or, with a band colour,
// horizon -> band (purest at the band height) -> zenith, so a warm band can sit low under a
// cool ceiling without the two mixing to grey.
// From a surface point toward the viewer. An orthographic view (`camera_pos.w` 0) sees every
// point from the same direction.
fn view_dir(world_pos: vec3f) -> vec3f {
    if (frame.camera_pos.w < 0.5) {
        return -frame.camera_fwd.xyz;
    }
    return normalize(frame.camera_pos.xyz - world_pos);
}

fn sky(dir: vec3f) -> vec3f {
    let y = dir.y;
    if (y >= 0.0) {
        let h = frame.sky_band.w;
        if (frame.sky_params.x > 0.5) {
            if (y < h) {
                return mix(frame.sky_horizon.rgb, frame.sky_band.rgb, smoothstep(0.0, 1.0, y / h));
            }
            return mix(frame.sky_band.rgb, frame.sky_zenith.rgb, smoothstep(0.0, 1.0, (y - h) / (1.0 - h)));
        }
        // pow(h, k) = 0.5: the default h = 0.315 gives k = 0.6, the original curve.
        let k = log(0.5) / log(h);
        return mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, pow(y, k));
    }
    return mix(frame.sky_horizon.rgb, frame.ground.rgb, pow(min(-y * 4.0, 1.0), 0.5));
}

// <if sky>
// The light of a picture sky on a surface facing `n`, over pi.
fn sky_light(n: vec3f) -> vec3f {
    let s = frame.sky_sh;
    return max(vec3f(0.0), s[0].rgb + s[1].rgb * n.y + s[2].rgb * n.z + s[3].rgb * n.x + s[4].rgb * n.x * n.y
        + s[5].rgb * n.y * n.z + s[6].rgb * (3.0 * n.z * n.z - 1.0) + s[7].rgb * n.x * n.z
        + s[8].rgb * (n.x * n.x - n.y * n.y));
}

// The share of a colour that comes through `len` metres of air and haze, at sea level (as `Air` in
// velay_core has them).
fn air_share(len: f32) -> vec3f {
    return exp(-vec3f(1.02e-5, 1.8e-5, 3.75e-5) * len * frame.sky_image.w);
}

// `color` seen from the eye through the air between: what is far away pales into the sky behind it.
fn through_air(color: vec3f, world_pos: vec3f) -> vec3f {
    let way = world_pos - frame.camera_pos.xyz;
    let len = length(way);
    let seen = air_share(len);
    let dir = way / max(len, 1e-4);
    // The sky low in that direction, softly.
    let behind = normalize(vec3f(dir.x, max(dir.y, 0.03), dir.z));
    var air = textureSampleLevel(env_cube, env_sampler, behind, 1.0).rgb;
    // <if weather>
    air = clouded(air);
    // </if weather>
    return mix(air, color, seen);
}
// </if sky>

// Diffuse ambient arriving at a surface facing `n`: the sky hemisphere, or the ambient colour
// (brighter from above, like a sky) mixed with it.
fn ambient_light(n: vec3f) -> vec3f {
    let up = n.y * 0.5 + 0.5;
    // <if sky>
    let hemi = sky_light(n);
    // </if sky>
    // <unless sky>
    let hemi = mix(sky(vec3f(0.0, -1.0, 0.0)), sky(vec3f(0.0, 1.0, 0.0)), up);
    // </unless sky>
    let mix_sky = frame.ambient.w;
    if (mix_sky >= 1.0) {
        return hemi;
    }
    let own = frame.ambient.rgb * mix(0.55, 1.0, up);
    return mix(own, hemi, mix_sky);
}

// <if mirrors>
// The room's light that a surface at `p` mirrors from direction `r`, and in w how much of the sky's
// is left: 0 in a box, 1 past where it has faded.
fn room_light(p: vec3f, r: vec3f, rough: f32) -> vec4f {
    var out = vec4f(0.0, 0.0, 0.0, 1.0);
    for (var k = 0u; k < frame.mirror_count.x && out.w > 0.0; k++) {
        let m = frame.mirrors[k];
        let past = max(m.lo.xyz - p, p - m.hi.xyz);
        let share = 1.0 - clamp(max(past.x, max(past.y, past.z)) / m.lo.w, 0.0, 1.0);
        if (share <= 0.0) {
            continue;
        }
        // Where the ray meets the box's walls, as seen from where the room was seen.
        let from_p = clamp(p, m.lo.xyz, m.hi.xyz);
        let way = select(r, vec3f(1e-5), abs(r) < vec3f(1e-5));
        let walls = (select(m.lo.xyz, m.hi.xyz, way > vec3f(0.0)) - from_p) / way;
        let d = from_p + way * min(walls.x, min(walls.y, walls.z)) - m.at.xyz;
        let c = textureSampleLevel(mirror_cubes, env_sampler, d, i32(m.at.w), rough * (ENV_LEVELS - 1.0)).rgb;
        out = vec4f(out.rgb + c * m.hi.w * share * out.w, out.w * (1.0 - share));
    }
    return out;
}
// </if mirrors>

// <if probes>
// The baked light a surface facing `n` receives, and in w how much of it to use: 1 in the box,
// fading to 0 over the space between two probes past its sides.
fn probe_light(world_pos: vec3f, n: vec3f) -> vec4f {
    let gap = abs(frame.probe_size.w);
    // Read a little way off the surface, so a wall takes the light of its own side.
    var p = world_pos + n * gap * 0.35;
    if (frame.probe_size.w < 0.0) {
        // Live light goes finer than walls are thick, and in a corner that leads out past the other wall:
        // nothing stands between here and the eye.
        let clear = select(1e6, distance(frame.camera_pos.xyz, world_pos) * 0.7, frame.camera_pos.w > 0.5);
        p += view_dir(world_pos) * min(gap * 0.35, clear);
    }
    return probes_read(world_pos, p, n);
}

// The light that `n` faces at `p`, faded out with how far `world_pos` lies past the probes.
fn probes_read(world_pos: vec3f, p: vec3f, n: vec3f) -> vec4f {
    let gap = abs(frame.probe_size.w);
    let past = max(frame.probe_min.xyz - world_pos, world_pos - frame.probe_min.xyz - frame.probe_size.xyz);
    let share = 1.0 - clamp(max(past.x, max(past.y, past.z)) / gap, 0.0, 1.0);
    if (share <= 0.0) {
        return vec4f(0.0);
    }
    let counts = vec3f(textureDimensions(probes_r));
    let at = (clamp((p - frame.probe_min.xyz) / frame.probe_size.xyz, vec3f(0.0), vec3f(1.0)) * (counts - 1.0) + 0.5) / counts;
    let facing = vec4f(n, 1.0);
    let light = vec3f(
        dot(textureSampleLevel(probes_r, env_sampler, at, 0.0), facing),
        dot(textureSampleLevel(probes_g, env_sampler, at, 0.0), facing),
        dot(textureSampleLevel(probes_b, env_sampler, at, 0.0), facing),
    );
    return vec4f(max(light, vec3f(0.0)) * frame.probe_min.w, share);
}
// </if probes>

fn d_ggx(nh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn v_smith(nv: f32, nl: f32, a: f32) -> f32 {
    let k = a * 0.5;
    return 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
}

fn f_schlick(f0: vec3f, vh: f32) -> vec3f {
    let m = 1.0 - vh;
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// <if surface>
// ----- finer materials (`Material::surface`) -----

// What this pixel's surface is made of beyond colour, roughness and metal, once `finer` has
// worked it out: read by `brdf` and the ambient light.
struct Finer {
    coat: f32,
    coat_rough: f32,
    coat_n: vec3f,     // the lacquer lies smooth over the bumps
    film: f32,
    film_nm: f32,
    sheen: vec3f,
    sheen_rough: f32,
    stretch: f32,      // of highlights, across the grain
    grain: vec3f,      // along the brushing
    translucent: vec3f,
    keep: vec3f,       // what rough metal would lose of light that bounces about in it
    micro: f32,        // how much of the sun the hollows of its occlusion map keep out
    dielectric: f32,   // how much a surface that isn't metal reflects, seen square on
}
var<private> made: Finer;

// How a thin film `nm` thick tints what it reflects, seen at the cosine `c`: the light off its
// top meets the light off its bottom, and colour by colour they add up or cancel.
fn film_tint(c: f32, nm: f32) -> vec3f {
    let inside = sqrt(1.0 - (1.0 - c * c) / (1.33 * 1.33));
    let path = 2.0 * 1.33 * nm * inside;
    // (Half a wave lost at the top.) Each colour is a band, so a thick film pales.
    let turn = 2.0 * PI * path / vec3f(620.0, 540.0, 455.0);
    return 0.5 - 0.5 * cos(turn) * exp(-path * vec3f(1.1e-4, 1.4e-4, 1.8e-4));
}

fn finer_f0(f0: vec3f, c: f32) -> vec3f {
    if (made.film <= 0.0) {
        return f0;
    }
    return mix(f0, film_tint(c, made.film_nm) * max(f0 * 1.6, vec3f(0.35)), made.film);
}

fn d_sheen(nh: f32, rough: f32) -> f32 {
    let inv = 1.0 / max(rough * rough, 0.005);
    return (2.0 + inv) * pow(max(1.0 - nh * nh, 0.0078), inv * 0.5) / (2.0 * PI);
}

// `brdf` for a finer material: the lacquer on top, the sheen under it, then the rest.
fn finer_brdf(n: vec3f, v: vec3f, l: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
    let h = normalize(v + l);
    let vh = max(dot(v, h), 0.0);
    let nl_raw = dot(n, l);
    let nl = max(nl_raw, 0.0);
    let nv = max(dot(n, v), 1e-4);
    let nh = max(dot(n, h), 0.0);
    var sum = vec3f(0.0);
    if (nl > 0.0) {
        let a = max(rough * rough, 0.002);
        let f = f_schlick(finer_f0(mix(vec3f(made.dielectric), base, metallic), vh), vh);
        var lobe: f32;
        if (made.stretch != 0.0) {
            // Burley's stretched GGX: long across the grain, short along it.
            let along = max(a * (1.0 - made.stretch), 0.002);
            let across = max(a * (1.0 + made.stretch), 0.002);
            let side = cross(n, made.grain);
            let hs = vec3f(dot(made.grain, h) / along, dot(side, h) / across, nh);
            let d = dot(hs, hs);
            let vs = length(vec3f(along * dot(made.grain, v), across * dot(side, v), nv));
            let ls = length(vec3f(along * dot(made.grain, l), across * dot(side, l), nl));
            lobe = 1.0 / (PI * along * across * d * d) * 0.5 / max(nl * vs + nv * ls, 1e-5);
        } else {
            lobe = d_ggx(nh, a) * v_smith(nv, nl, a);
        }
        let kd = (1.0 - f) * (1.0 - metallic);
        sum = (kd * base / PI + lobe * f * made.keep) * nl;
        let sheen_most = max(made.sheen.r, max(made.sheen.g, made.sheen.b));
        if (sheen_most > 0.0) {
            let cloth = d_sheen(nh, made.sheen_rough) * 0.25 / max(nl + nv - nl * nv, 1e-3);
            sum = sum * (1.0 - 0.157 * sheen_most) + made.sheen * cloth * nl;
        }
    }
    if (made.coat > 0.0) {
        let cnl = max(dot(made.coat_n, l), 0.0);
        let a = max(made.coat_rough * made.coat_rough, 0.002);
        let f = f_schlick(vec3f(0.04), vh).x * made.coat;
        let lobe = d_ggx(max(dot(made.coat_n, h), 0.0), a) * v_smith(max(dot(made.coat_n, v), 1e-4), max(cnl, 1e-4), a);
        sum = sum * (1.0 - f) + f * lobe * cnl;
    }
    return sum;
}

// The share of light a rough surface sends back at all, and the part of it that comes at a
// grazing angle, for light from every side (Karis's fit).
fn sent_back(rough: f32, nv: f32) -> vec2f {
    let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a + r.zw;
}

// How a pixel's maps are read: by the mesh's own coordinates, from the world's three sides
// (`triplanar`), or in shifted patches that hide the repeat (`untile`).
struct Laid {
    uv: vec2f,
    dx: vec2f,
    dy: vec2f,
    p: vec3f,      // the point, in repeats of the map
    pdx: vec3f,
    pdy: vec3f,
    side: vec3f,   // how much each of the three sides counts
    how: u32,      // 0 plain, 1 from three sides, 2 in patches
}

fn hash2(p: vec2f) -> vec2f {
    var q = fract(p.xyx * vec3f(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}

fn laid_read(t: texture_2d<f32>, at: Laid) -> vec4f {
    if (at.how == 1u) {
        return textureSampleGrad(t, base_sampler, vec2f(at.p.z, -at.p.y), vec2f(at.pdx.z, -at.pdx.y), vec2f(at.pdy.z, -at.pdy.y)) * at.side.x
            + textureSampleGrad(t, base_sampler, at.p.xz, at.pdx.xz, at.pdy.xz) * at.side.y
            + textureSampleGrad(t, base_sampler, vec2f(at.p.x, -at.p.y), vec2f(at.pdx.x, -at.pdx.y), vec2f(at.pdy.x, -at.pdy.y)) * at.side.z;
    }
    if (at.how == 2u) {
        // A grid of triangles, each corner with a shift of its own (Heitz and Neyret 2018).
        let skew = vec2f(at.uv.x - 0.57735027 * at.uv.y, 1.15470054 * at.uv.y) * 1.7;
        let cell = floor(skew);
        let f = fract(skew);
        let low = f.x + f.y < 1.0;
        let c0 = select(cell + 1.0, cell, low);
        let w0 = select(f.x + f.y - 1.0, 1.0 - f.x - f.y, low);
        let c1 = cell + vec2f(1.0, 0.0);
        let c2 = cell + vec2f(0.0, 1.0);
        var w = vec3f(w0, select(1.0 - f.y, f.x, low), select(1.0 - f.x, f.y, low));
        // Narrow blends, or three patches at once would grey the pattern out.
        w = pow(w, vec3f(7.0));
        w /= w.x + w.y + w.z;
        return textureSampleGrad(t, base_sampler, at.uv + hash2(c0), at.dx, at.dy) * w.x
            + textureSampleGrad(t, base_sampler, at.uv + hash2(c1), at.dx, at.dy) * w.y
            + textureSampleGrad(t, base_sampler, at.uv + hash2(c2), at.dx, at.dy) * w.z;
    }
    return textureSampleGrad(t, base_sampler, at.uv, at.dx, at.dy);
}

// The relief's height at `uv` (in its own repeats).
fn relief_at(uv: vec2f, dx: vec2f, dy: vec2f) -> f32 {
    return pow(textureSampleGrad(height_tex, base_sampler, uv, dx, dy).r, 1.0 / 2.2);
}

// Where the eye's way into the surface meets the relief, as a shift of the texture coordinates:
// `way` is that way across the texture for the whole depth of it.
fn into_relief(uv: vec2f, way: vec2f, dx: vec2f, dy: vec2f, steep: f32) -> vec2f {
    let steps = mix(28.0, 10.0, steep);
    let step = 1.0 / steps;
    var depth = 0.0;
    var under = 1.0 - relief_at(uv, dx, dy);
    var before = under;
    for (var i = 0; i < 28; i++) {
        if (depth >= under) {
            break;
        }
        before = under - depth;
        depth += step;
        under = 1.0 - relief_at(uv + way * depth, dx, dy);
    }
    let past = depth - under;
    return way * (depth - step * past / max(past + before, 1e-4));
}

// <if mosaic>
// Pictures too large to hold whole (mosaic.rs): a texel for every square of every level of them, which says where it is
// held + 1 (0: it isn't); those held; and a bit for each that is asked for.
@group(0) @binding(28) var mosaic_book: texture_2d<u32>;
@group(0) @binding(29) var mosaic_tiles: texture_2d_array<f32>;
@group(0) @binding(30) var<storage, read_write> mosaic_asked: array<atomic<u32>>;
const MOSAIC_BOOK: u32 = 1024u;
const MOSAIC_INNER: f32 = 128.0;
const MOSAIC_EDGE: f32 = 4.0;
const MOSAIC_WIDE: u32 = 136u;
const MOSAIC_ACROSS: u32 = 15u;
const MOSAIC_LAYER: f32 = 2048.0;

// A level of the picture `large` (`Mosaics::place`) at `at`, the mean of so many `taps` along `long`, or the next
// coarser that is held, down to its overview.
fn mosaic_level(large: mat4x4f, first: i32, at: vec2f, long: vec2f, taps: i32, overview: vec4f, asks: bool) -> vec4f {
    let levels = i32(large[0].z);
    for (var level = first; level < levels; level++) {
        let size = max(floor(large[0].xy * exp2(-f32(level))), vec2f(1.0));
        let here = fract(at) * size;
        let square = min(floor(here / MOSAIC_INNER), ceil(size / MOSAIC_INNER) - 1.0);
        let base = large[1 + level / 4][level % 4];
        let entry = u32(base + square.x + square.y * ceil(size.x / MOSAIC_INNER));
        if (asks && level == first) {
            atomicOr(&mosaic_asked[entry / 32u], 1u << (entry % 32u));
        }
        let held = textureLoad(mosaic_book, vec2u(entry % MOSAIC_BOOK, entry / MOSAIC_BOOK), 0).r;
        if (held > 0u) {
            let slot = held - 1u;
            let corner = vec2f(vec2u(slot % MOSAIC_ACROSS, slot / MOSAIC_ACROSS % MOSAIC_ACROSS) * MOSAIC_WIDE);
            let uv = (corner + MOSAIC_EDGE + here - square * MOSAIC_INNER) / MOSAIC_LAYER;
            let layer = slot / (MOSAIC_ACROSS * MOSAIC_ACROSS);
            // (Read along the way the pixel is long: these have no smaller levels for the sampler to do it by.)
            let way = long * size / MOSAIC_LAYER;
            var sum = vec4f(0.0);
            for (var k = 0; k < taps; k++) {
                sum += textureSampleLevel(mosaic_tiles, base_sampler, uv + way * ((f32(k) + 0.5) / f32(taps) - 0.5), layer, 0.0);
            }
            return sum / f32(taps);
        }
    }
    return overview;
}

fn mosaic_read(large: mat4x4f, at: Laid, overview: vec4f, pixel: vec2i) -> vec4f {
    let across = length(at.dx * large[0].xy);
    let along = length(at.dy * large[0].xy);
    // (A square has four texels of its neighbours', so no more than that on each side is read at once.)
    let most = max(across, along);
    let wide = max(min(across, along), most / 4.0);
    let long = select(at.dy, at.dx, across > along);
    let taps = clamp(i32(ceil(most / max(wide, 1.0) - 0.1)), 1, 4);
    let fine = max(log2(max(wide, 1e-6)) + frame.mosaic.w, 0.0);
    if (fine >= large[0].z) {
        return overview;
    }
    let step = i32(frame.mosaic.x);
    let asks = step > 0 && all(pixel % vec2i(max(step, 1)) == vec2i(frame.mosaic.yz));
    let level = i32(fine);
    let near = mosaic_level(large, level, at.uv, long, taps, overview, asks);
    return mix(near, mosaic_level(large, level + 1, at.uv, long, taps, overview, asks), fract(fine));
}
// </if mosaic>
// </if surface>

fn brdf(n: vec3f, v: vec3f, l: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
    // <if skin>
    // What goes into it, without what it mirrors.
    let into = 1.0 - f_schlick(vec3f(0.04), max(dot(v, normalize(v + l)), 0.0));
    return into * (1.0 - metallic) * base / PI * max(dot(n, l), 0.0);
    // </if skin>
    // <unless skin>
    // <if surface>
    return finer_brdf(n, v, l, base, metallic, rough);
    // </if surface>
    // <unless surface>
    let nl = max(dot(n, l), 0.0);
    if (nl <= 0.0) {
        return vec3f(0.0);
    }
    let h = normalize(v + l);
    let nv = max(dot(n, v), 1e-4);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let a = max(rough * rough, 0.002);
    let f0 = mix(vec3f(0.04), base, metallic);
    let f = f_schlick(f0, vh);
    let spec = d_ggx(nh, a) * v_smith(nv, nl, a) * f;
    let kd = (1.0 - f) * (1.0 - metallic);
    return (kd * base / PI + spec) * nl;
    // </unless surface>
    // </unless skin>
}

// What a point or spot light adds to a surface at `world_pos`: nothing beyond its range.
fn point_light(lt: Light, world_pos: vec3f, facing: vec3f, v: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
    let to_l = lt.pos_range.xyz - world_pos;
    // <unless surface>
    let n = facing;
    // </unless surface>
    // <if surface>
    // A lamp behind a thin leaf shines through it: its shadow is looked up on the lamp's side.
    let behind = dot(facing, to_l) < 0.0;
    if (behind && all(made.translucent <= vec3f(0.0))) {
        return vec3f(0.0);
    }
    let n = select(facing, -facing, behind);
    // </if surface>
    let d2 = dot(to_l, to_l);
    let range2 = lt.pos_range.w * lt.pos_range.w;
    if (d2 >= range2) {
        return vec3f(0.0);
    }
    let l = to_l * inverseSqrt(max(d2, 1e-8));
    // (1 - (d / range)^4)^2 / (d^2 + 1), from the squared distance.
    let q = d2 / range2;
    var atten = 1.0 - q * q;
    atten = atten * atten / (d2 + lt.shape.y);
    if (lt.kind.x > 1.5) {
        let cd = dot(-l, normalize(lt.dir_cos.xyz));
        atten *= smoothstep(lt.dir_cos.w, mix(lt.dir_cos.w, 1.0, 0.2), cd);
    }
    // <if lamp_shadows>
    if (lt.kind.y > 0.5) {
        let nl = dot(n, l);
        if (nl <= 0.0 || atten <= 0.0) {
            return vec3f(0.0);
        }
        atten *= lamp_shadow(lt, world_pos, n, nl, -to_l);
    }
    // </if lamp_shadows>
    var light = lt.color_intensity.rgb * lt.color_intensity.w * atten;
    // <if masks>
    light *= light_mask(lt, -l);
    // </if masks>
    // <if surface>
    if (behind) {
        return made.translucent * dot(n, l) / PI * light;
    }
    // </if surface>
    return brdf(n, v, l, base, metallic, rough) * light;
}

// <if masks>
// What a light's profile and cookie leave of it on its way out along `out`.
fn light_mask(lt: Light, out: vec3f) -> vec3f {
    if (lt.shape.z + lt.shape.w == 0.0) {
        return vec3f(1.0);
    }
    let ahead = dot(out, lt.dir_cos.xyz);
    let right = dot(out, lt.right.xyz);
    let up = dot(out, cross(lt.right.xyz, lt.dir_cos.xyz));
    var kept = vec3f(1.0);
    if (lt.shape.z > 0.5) {
        let uv = vec2f(clamp(acos(clamp(ahead, -1.0, 1.0)) / PI, 0.002, 0.998), atan2(right, -up) / (2.0 * PI) + 0.5);
        kept = textureSampleLevel(light_masks, vein_sampler, uv, u32(lt.shape.z) - 1u, 0.0).rgb;
    }
    if (lt.shape.w > 0.5) {
        var uv: vec2f;
        if (lt.kind.x < 1.5) {
            uv = vec2f(atan2(right, ahead) / (2.0 * PI) + 0.5, acos(clamp(up, -1.0, 1.0)) / PI);
        } else {
            let c = clamp(lt.dir_cos.w, 0.05, 0.9999);
            uv = vec2f(right, -up) / (max(ahead, 1e-3) * sqrt(1.0 - c * c) / c) * 0.5 + 0.5;
        }
        kept *= textureSampleLevel(light_masks, vein_sampler, clamp(uv, vec2f(0.002), vec2f(0.998)), u32(lt.shape.w) - 1u, 0.0).rgb;
    }
    return kept;
}

// What the sun's cookie leaves of it at a point: laid over the level ground, and down the way the
// light falls onto everything above it.
fn sun_mask(p: vec3f) -> vec3f {
    if (frame.sun_cookie.x < 0.5) {
        return vec3f(1.0);
    }
    let size = frame.sun_cookie.y;
    let d = frame.sun_dir.xyz;
    let at = (p.xz - d.xz * (p.y / min(d.y, -0.05)) - frame.sun_cookie.zw) / size;
    // The level whose texels are about a pixel wide this far off.
    let lod = log2(max(length(p - frame.camera_pos.xyz) / frame.viewport.y * 256.0 / size, 1.0));
    return textureSampleLevel(light_masks, vein_sampler, at, u32(frame.sun_cookie.x) - 1u, lod).rgb;
}
// </if masks>

// <if area>
// ----- a glowing rectangle -----
// "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines" (Heitz, Dupuy, Hill and
// Neubelt, 2016), with the clipping at the horizon by the form factor of a sphere from the same
// authors' follow-up.

// One edge's part of the light a surface takes from a polygon, as a vector.
fn edge_flux(a: vec3f, b: vec3f) -> vec3f {
    let x = dot(a, b);
    let y = abs(x);
    let k = (0.8543985 + (0.4965155 + 0.0145206 * y) * y) / (3.4175940 + (4.1616724 + y) * y);
    let theta = select(0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - k, k, x > 0.0);
    return cross(a, b) * theta;
}

// The share of a cosine lobe, turned by `m` about the normal, that four corners fill.
fn lobe_share(m: mat3x3f, c0: vec3f, c1: vec3f, c2: vec3f, c3: vec3f) -> f32 {
    let a = normalize(m * c0);
    let b = normalize(m * c1);
    let c = normalize(m * c2);
    let d = normalize(m * c3);
    let f = edge_flux(a, b) + edge_flux(b, c) + edge_flux(c, d) + edge_flux(d, a);
    let len = length(f);
    return max((len * len + f.z) / (len + 1.0), 0.0);
}

// What a rectangle adds: its even glow, `color_intensity` bright, from its front face alone.
fn area_light(lt: Light, p: vec3f, n: vec3f, v: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
    let to_l = lt.pos_range.xyz - p;
    let d2 = dot(to_l, to_l);
    let range2 = lt.pos_range.w * lt.pos_range.w;
    let front = -dot(to_l, lt.dir_cos.xyz);
    if (d2 >= range2 || front <= 0.0) {
        return vec3f(0.0);
    }
    var fade = 1.0 - (d2 / range2) * (d2 / range2);
    fade *= fade;
    let up = cross(lt.right.xyz, lt.dir_cos.xyz) * lt.shape.x;
    let right = lt.right.xyz * lt.right.w;
    // Into a frame whose z is the normal and whose x leans toward the eye.
    let nv = clamp(dot(n, v), 0.0, 1.0);
    let t1 = normalize(v - n * dot(n, v) + vec3f(1e-5, 0.0, 0.0));
    let t2 = -cross(n, t1);
    let into = transpose(mat3x3f(t1, t2, n));
    let c0 = into * (to_l + right - up);
    let c1 = into * (to_l - right - up);
    let c2 = into * (to_l - right + up);
    let c3 = into * (to_l + right + up);
    let uv = vec2f(rough, sqrt(1.0 - nv)) * (63.0 / 64.0) + 0.5 / 64.0;
    let a = textureSampleLevel(area_tables, env_sampler, uv, 0u, 0.0);
    let b = textureSampleLevel(area_tables, env_sampler, uv, 1u, 0.0);
    let lobe = mat3x3f(vec3f(a.x, 0.0, a.y), vec3f(0.0, 1.0, 0.0), vec3f(a.z, 0.0, a.w));
    let even = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
    let f0 = mix(vec3f(0.04), base, metallic);
    var spec = (f0 * b.x + (1.0 - f0) * b.y) * lobe_share(lobe, c0, c1, c2, c3);
    // <if surface>
    spec *= made.keep;
    if (made.coat > 0.0) {
        let cuv = vec2f(made.coat_rough, sqrt(1.0 - nv)) * (63.0 / 64.0) + 0.5 / 64.0;
        let ca = textureSampleLevel(area_tables, env_sampler, cuv, 0u, 0.0);
        let cb = textureSampleLevel(area_tables, env_sampler, cuv, 1u, 0.0);
        let clobe = mat3x3f(vec3f(ca.x, 0.0, ca.y), vec3f(0.0, 1.0, 0.0), vec3f(ca.z, 0.0, ca.w));
        spec += made.coat * (0.04 * cb.x + 0.96 * cb.y) * lobe_share(clobe, c0, c1, c2, c3);
    }
    // </if surface>
    // <if skin>
    spec = vec3f(0.0);
    // </if skin>
    let diffuse = base * (1.0 - metallic) * lobe_share(even, c0, c1, c2, c3);
    var light = lt.color_intensity.rgb * lt.color_intensity.w * fade;
    // <if masks>
    light *= light_mask(lt, normalize(-to_l));
    // </if masks>
    // <if lamp_shadows>
    if (lt.kind.y > 0.5) {
        light *= area_shadow(lt, p, n, -to_l);
    }
    // </if lamp_shadows>
    return (diffuse + spec) * light;
}

// <if lamp_shadows>
// A rectangle's shadow from its one map, taken from its middle: sharp where a thing touches what it
// shades and softer the farther off it stands, as wide as the rectangle seen past it.
fn area_shadow(lt: Light, world_pos: vec3f, n: vec3f, out: vec3f) -> f32 {
    let face = u32(lt.kind.y) - 1u;
    let along = dot(out, lt.dir_cos.xyz);
    let p = frame.lamp_vp[face] * vec4f(world_pos + n * lt.kind.z * along * 3.0, 1.0);
    if (p.w <= 0.0) {
        return 1.0;
    }
    let ndc = p.xyz / p.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let size = f32(textureDimensions(lamp_map).x);
    // Depth back to metres: the map's near and far planes, as `lamp_faces` in shadow.rs sets them.
    let far = lt.pos_range.w;
    let near = clamp(far * 0.005, 0.01, 0.05);
    let here = near * far / (far - ndc.z * (far - near));
    // Half the light's breadth, as a share of the map a metre from the light.
    let half_light = 0.5 * (lt.right.w + lt.shape.x) / (lt.kind.z * size);
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(world_pos.xz + world_pos.yy, vec2f(67.11056, 5.83715))));
    // What stands between: how far from the light, on average.
    let reach = clamp(half_light * 2.3 / here, 2.0 / size, 0.08);
    var met = 0.0;
    var count = 0.0;
    for (var i = 0; i < 12; i++) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * reach;
        let a = f32(i) * 2.3999632 + turn;
        let at = vec2i(clamp(uv + r * vec2f(cos(a), sin(a)), vec2f(0.0), vec2f(0.9999)) * size);
        let z = textureLoad(lamp_map, at, face, 0);
        if (z < ndc.z) {
            met += near * far / (far - z * (far - near));
            count += 1.0;
        }
    }
    if (count == 0.0) {
        return 1.0;
    }
    let between = met / count;
    let soft = clamp(half_light * (1.0 / between - 1.0 / here), 1.0 / size, 0.08);
    var sum = 0.0;
    for (var i = 0; i < 20; i++) {
        let r = sqrt((f32(i) + 0.5) / 20.0) * soft;
        let a = f32(i) * 2.3999632 + turn;
        sum += textureSampleCompareLevel(lamp_map, shadow_sampler, uv + r * vec2f(cos(a), sin(a)), face, ndc.z);
    }
    return sum / 20.0;
}
// </if lamp_shadows>
// </if area>

// <if lamp_shadows>
// How much of a point or spot light reaches a surface past what stands between them. `out` is
// the way from the light to the point.
fn lamp_shadow(lt: Light, world_pos: vec3f, n: vec3f, nl: f32, out: vec3f) -> f32 {
    var face = u32(lt.kind.y) - 1u;
    let a = abs(out);
    var along = dot(out, lt.dir_cos.xyz);
    if (lt.kind.x < 1.5) {
        // The face of the cube around a point light that this point is seen through.
        if (a.x >= a.y && a.x >= a.z) {
            face += select(0u, 1u, out.x < 0.0);
        } else if (a.y >= a.z) {
            face += select(2u, 3u, out.y < 0.0);
        } else {
            face += select(4u, 5u, out.z < 0.0);
        }
        along = max(a.x, max(a.y, a.z));
    }
    // Lifted off the surface by the width of a texel there, as the sun's cascades are.
    let texel = lt.kind.z * along;
    let p = frame.lamp_vp[face] * vec4f(world_pos + n * texel * (1.5 + 2.0 * (1.0 - nl)), 1.0);
    if (p.w <= 0.0) {
        return 1.0;
    }
    let ndc = p.xyz / p.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let px = 1.0 / f32(textureDimensions(lamp_map).x);
    if (frame.viewport.w > 0.5) {
        let h = 0.5 * px;
        return 0.25 * (textureSampleCompareLevel(lamp_map, shadow_sampler, uv + vec2f(-h, -h), face, ndc.z)
            + textureSampleCompareLevel(lamp_map, shadow_sampler, uv + vec2f(h, -h), face, ndc.z)
            + textureSampleCompareLevel(lamp_map, shadow_sampler, uv + vec2f(-h, h), face, ndc.z)
            + textureSampleCompareLevel(lamp_map, shadow_sampler, uv + vec2f(h, h), face, ndc.z));
    }
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let w = f32((2 - abs(x)) * (2 - abs(y)));
            sum += w * textureSampleCompareLevel(lamp_map, shadow_sampler, uv + vec2f(f32(x), f32(y)) * px * 1.3, face, ndc.z);
        }
    }
    return sum / 16.0;
}
// </if lamp_shadows>

// <if limbs>
// What figures near `p` leave of the light from all round on a surface facing `n` (limbs.rs): each limb is a
// capsule, which hides as much as the ball on its line nearest the point does (after Inigo Quilez). `own` is where
// the joints of the figure it is itself part of begin (below 0: its morph header), whose occlusion is baked.
fn limb_shade(p: vec3f, n: vec3f, own: f32) -> f32 {
    let table = u32(frame.rainfall.w);
    let head = joints[table][0];
    var me = own;
    if (own < 0.0) {
        me = joints[u32(-own)][0].x;
    }
    var open = 1.0;
    for (var k = 1u; k <= u32(head.x); k++) {
        let ball = joints[table + k][0];
        let of_it = joints[table + k][1];
        if (distance(p, ball.xyz) > ball.w + head.z || of_it.z == me) {
            continue;
        }
        for (var l = 0u; l < u32(of_it.y); l++) {
            let two = joints[table + u32(of_it.x) + l / 2u];
            let a = two[(l % 2u) * 2u];
            let line = two[(l % 2u) * 2u + 1u].xyz - a.xyz;
            let t = clamp(dot(p - a.xyz, line) / max(dot(line, line), 1e-8), 0.0, 1.0);
            let to = a.xyz + line * t - p;
            let far = max(length(to), a.w);
            let share = a.w / far;
            let fade = 1.0 - smoothstep(0.5, 1.0, (far - a.w) / head.z);
            open *= 1.0 - clamp(dot(to, n) / far * share * share, 0.0, 1.0) * fade;
        }
    }
    return mix(1.0, open, head.y);
}
// </if limbs>

// Skin: wrapped diffuse minus Lambert, the light that travels under the skin past the
// terminator. Reddened, because blood scatters red farthest; this is what keeps a shadowed
// cheek warm instead of grey (art direction: shadows are never cold).
fn scatter(n: vec3f, l: vec3f, base: vec3f, sss: f32) -> vec3f {
    if (sss <= 0.0) {
        return vec3f(0.0);
    }
    let nl = dot(n, l);
    let w = 0.6 * sss;
    let wrapped = max((nl + w) / (1.0 + w), 0.0);
    let extra = max(wrapped - max(nl, 0.0), 0.0);
    return base * vec3f(1.0, 0.45, 0.3) * extra * (1.4 / PI);
}

// 7x7 tent-filtered PCF from 16 bilinear comparison taps (Castaño 2013): soft, noise-free edges.
fn pcf(uv: vec2f, z: f32, layer: u32) -> f32 {
    let size = f32(frame.counts.y);
    let inv = 1.0 / size;
    let st = uv * size;
    var base = floor(st + 0.5);
    let s = st.x + 0.5 - base.x;
    let t = st.y + 0.5 - base.y;
    base = (base - 0.5) * inv;
    let uw = vec4f(5.0 * s - 6.0, 11.0 * s - 28.0, -(11.0 * s + 17.0), -(5.0 * s + 1.0));
    let u = vec4f((4.0 * s - 5.0) / uw.x - 3.0, (4.0 * s - 16.0) / uw.y - 1.0, -(7.0 * s + 5.0) / uw.z + 1.0, -s / uw.w + 3.0);
    let vw = vec4f(5.0 * t - 6.0, 11.0 * t - 28.0, -(11.0 * t + 17.0), -(5.0 * t + 1.0));
    let vv = vec4f((4.0 * t - 5.0) / vw.x - 3.0, (4.0 * t - 16.0) / vw.y - 1.0, -(7.0 * t + 5.0) / vw.z + 1.0, -t / vw.w + 3.0);
    var sum = 0.0;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let p = base + vec2f(u[i], vv[j]) * inv;
            sum += uw[i] * vw[j] * textureSampleCompareLevel(shadow_map, shadow_sampler, p, layer, z);
        }
    }
    return sum / 2704.0;
}

// A 3x3 tent from 4 bilinear comparison taps: a quarter of `pcf`'s reads, a little harder at the
// edge. For devices where the soft filter costs too much on every lit pixel.
fn pcf_fast(uv: vec2f, z: f32, layer: u32) -> f32 {
    let h = 0.5 / f32(frame.counts.y);
    return 0.25 * (textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2f(-h, -h), layer, z)
        + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2f(h, -h), layer, z)
        + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2f(-h, h), layer, z)
        + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2f(h, h), layer, z));
}

fn sample_cascade(c: u32, world_pos: vec3f, n: vec3f, nl: f32) -> f32 {
    // Normal offset scaled to the cascade's texel size, larger at grazing angles where acne starts.
    let texel = frame.cascade_texel[c];
    let p = frame.cascade_vp[c] * vec4f(world_pos + n * texel * (1.5 + 2.0 * (1.0 - nl)), 1.0);
    let ndc = p.xyz / p.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    if (frame.viewport.w > 0.5) {
        return pcf_fast(uv, ndc.z, c);
    }
    if (frame.mist.z > 0.0) {
        return wide_shadow(uv, ndc.z, c, n, world_pos);
    }
    return pcf(uv, ndc.z, c);
}

// The shadow of a sun with a width (`Light::width_deg`; `mist.z` the tangent of half of it): what
// stands between is looked for round the point first, and the further off it is, the wider the shadow's
// edge. The taps follow the surface, which would else shade itself.
fn wide_shadow(uv: vec2f, z: f32, layer: u32, n: vec3f, world_pos: vec3f) -> f32 {
    let m = frame.cascade_vp[layer];
    let across = vec3f(m[0].x, m[1].x, m[2].x);
    let up = vec3f(m[0].y, m[1].y, m[2].y);
    let into = vec3f(m[0].z, m[1].z, m[2].z);
    // Of the map, and of its depth, to the metre.
    let to_uv = vec2f(length(across), -length(up)) * 0.5;
    let to_z = length(into);
    let ln = vec3f(dot(n, across) / length(across), dot(n, up) / length(up), dot(n, into) / to_z);
    let lean = -ln.xy / min(ln.z, -0.2) * to_z;
    let size = f32(frame.counts.y);
    let texel = frame.cascade_texel[layer];
    // Things up to 25 metres off, but no wider than some 60 texels.
    let reach = clamp(frame.mist.z * 25.0, texel * 2.0, texel * 60.0);
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(world_pos.xz + world_pos.yy, vec2f(67.11056, 5.83715))));
    var gap = 0.0;
    var count = 0.0;
    for (var i = 0; i < 16; i++) {
        let a = f32(i) * 2.3999632 + turn;
        // (Closer together toward the middle, so that a thin thing right in the way isn't missed.)
        let o = f32(i) / 15.0 * reach * vec2f(cos(a), sin(a));
        let at = vec2i(clamp(uv + o * to_uv, vec2f(0.0), vec2f(0.9999)) * size);
        let past = z + dot(o, lean) - textureLoad(shadow_map, at, layer, 0);
        if (past > texel * to_z) {
            gap += past;
            count += 1.0;
        }
    }
    if (count == 0.0) {
        return pcf(uv, z, layer);
    }
    let soft = min(frame.mist.z * gap / (count * to_z), reach);
    if (soft < texel * 1.5) {
        return pcf(uv, z, layer);
    }
    var sum = 0.0;
    for (var i = 0; i < 32; i++) {
        let a = f32(i) * 2.3999632 + turn;
        let o = sqrt((f32(i) + 0.5) / 32.0) * soft * vec2f(cos(a), sin(a));
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + o * to_uv, layer, z + dot(o, lean));
    }
    return sum / 32.0;
}

// <if pages>
// Where each square of the sun's shadow is among the maps (pages.rs writes it: 1 in the highest bit, what its
// place is beyond the book's 64 each way, its number), and the maps.
@group(0) @binding(26) var page_book: texture_2d<u32>;
@group(0) @binding(27) var page_maps: texture_depth_2d_array;
const PAGE_LEVELS: i32 = 12;
const PAGE_SIDE: i32 = 64;
const PAGE_WIDE: f32 = 128.0;
const PAGE_EDGE: f32 = 4.0;
const PAGE_INNER: f32 = 120.0;
const PAGE_ACROSS: u32 = 4u;
const PAGE_FINEST: f32 = 0.0025;

// Where the point `g` (in texels of its level) lies in the maps: xy in texels, z the layer; less than 0 if its
// square isn't drawn.
fn page_at(g: vec2f, level: i32) -> vec3f {
    let page = vec2i(floor(g / PAGE_INNER));
    let here = page & vec2i(PAGE_SIDE - 1);
    let word = textureLoad(page_book, vec2i(here.x, here.y + level * PAGE_SIDE), 0).r;
    let far = vec2u((page >> vec2u(6u)) & vec2i(511));
    if ((word & 0x8ffffc00u) != (0x80000000u | (far.x << 19u) | (far.y << 10u))) {
        return vec3f(-1.0);
    }
    let slot = word & 1023u;
    let corner = vec2f(vec2u(slot % PAGE_ACROSS, slot / PAGE_ACROSS % PAGE_ACROSS)) * PAGE_WIDE + PAGE_EDGE;
    return vec3f(corner + g - vec2f(page) * PAGE_INNER, f32(slot / (PAGE_ACROSS * PAGE_ACROSS)));
}

fn page_tap(at: vec2f, layer: u32, z: f32) -> f32 {
    return textureSampleCompareLevel(page_maps, shadow_sampler, at / (PAGE_WIDE * f32(PAGE_ACROSS)), layer, z);
}

// The sun's shadow from the squares, or -1 where none is drawn.
fn page_shadow(world_pos: vec3f, n: vec3f, nl: f32) -> f32 {
    let off = dot(world_pos - frame.camera_pos.xyz, frame.camera_fwd.xyz);
    if (frame.sun_color.w < 0.5 || off > frame.pages.w) {
        return -1.0;
    }
    // The level whose texels are as large as a pixel is here.
    var fine = log2(max(off * frame.pages.x + frame.pages.y, 1e-6) / PAGE_FINEST) + 0.5 + frame.pages.z;
    let wide = frame.mist.z > 0.0 && frame.viewport.w <= 0.5;
    if (wide) {
        fine = max(fine, ceil(log2(frame.mist.z * 25.0 / (60.0 * PAGE_FINEST))));
    }
    for (var level = clamp(i32(floor(fine)), 0, PAGE_LEVELS - 1); level < PAGE_LEVELS; level++) {
        let texel = PAGE_FINEST * exp2(f32(level));
        // (As in `sample_cascade`.)
        let p = (frame.pages_vp * vec4f(world_pos + n * texel * (1.5 + 2.0 * (1.0 - nl)), 1.0)).xyz;
        let at = page_at(p.xy / texel, level);
        if (at.z < 0.0) {
            continue;
        }
        if (wide) {
            return page_soft(p, level, texel, n, world_pos);
        }
        // (A tent three texels wide, which are about as many pixels.)
        let layer = u32(at.z);
        return 0.25 * (page_tap(at.xy + vec2f(-0.5, -0.5), layer, p.z) + page_tap(at.xy + vec2f(0.5, -0.5), layer, p.z)
            + page_tap(at.xy + vec2f(-0.5, 0.5), layer, p.z) + page_tap(at.xy + vec2f(0.5, 0.5), layer, p.z));
    }
    return -1.0;
}

// That of a sun with a width, as `wide_shadow` has it, each tap in whichever square it falls in.
fn page_soft(p: vec3f, level: i32, texel: f32, n: vec3f, world_pos: vec3f) -> f32 {
    let m = frame.pages_vp;
    let into = vec3f(m[0].z, m[1].z, m[2].z);
    let to_z = length(into);
    let ln = vec3f(dot(n, vec3f(m[0].x, m[1].x, m[2].x)), dot(n, vec3f(m[0].y, m[1].y, m[2].y)), dot(n, into) / to_z);
    let lean = -ln.xy / min(ln.z, -0.2) * to_z;
    let reach = clamp(frame.mist.z * 25.0, texel * 2.0, texel * 60.0);
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(world_pos.xz + world_pos.yy, vec2f(67.11056, 5.83715))));
    var gap = 0.0;
    var count = 0.0;
    for (var i = 0; i < 16; i++) {
        let a = f32(i) * 2.3999632 + turn;
        let o = f32(i) / 15.0 * reach * vec2f(cos(a), sin(a));
        let at = page_at((p.xy + o) / texel, level);
        if (at.z < 0.0) {
            continue;
        }
        let past = p.z + dot(o, lean) - textureLoad(page_maps, vec2i(at.xy), u32(at.z), 0);
        if (past > texel * to_z) {
            gap += past;
            count += 1.0;
        }
    }
    let soft = clamp(frame.mist.z * gap / (max(count, 1.0) * to_z), texel, reach);
    var sum = 0.0;
    var taps = 0.0;
    for (var i = 0; i < 24; i++) {
        let a = f32(i) * 2.3999632 + turn;
        let o = sqrt((f32(i) + 0.5) / 24.0) * soft * vec2f(cos(a), sin(a));
        let at = page_at((p.xy + o) / texel, level);
        if (at.z >= 0.0) {
            sum += page_tap(at.xy, u32(at.z), p.z + dot(o, lean));
            taps += 1.0;
        }
    }
    return sum / max(taps, 1.0);
}
// </if pages>

// The sun's shadow at a point: the shadow maps times the traced share (`traced`: `rt_light().x`,
// 1 where the frame doesn't trace). When shadows are traced the maps hold only what rays can't
// hit: skinned, morphing and cut-out casters.
fn sun_shadow(world_pos: vec3f, n: vec3f, nl: f32, traced: f32) -> f32 {
    // <if pages>
    let paged = page_shadow(world_pos, n, nl);
    if (paged >= 0.0) {
        return paged * traced;
    }
    // </if pages>
    if (soft_far(world_pos)) {
        return far_shadow(world_pos, n, nl) * traced;
    }
    return map_shadow(world_pos, n, nl) * traced;
}

// Whether the lens will blur this point into a disc several pixels wide (`Frame::lens`): its
// shading is then spread over that disc, so detail finer than the disc can be left out. A
// filtered shadow edge, the blend between two cascades and the sky's reflection are all finer.
fn soft_far(world_pos: vec3f) -> bool {
    return frame.lens.x > 0.0 && dot(world_pos - frame.camera_pos.xyz, frame.camera_fwd.xyz) > frame.lens.x;
}

// The sun's shadow from one comparison tap (a 2x2 filter in hardware) of the cascade the point
// falls in, with no blend into the next: for points the lens blurs (`soft_far`).
fn far_shadow(world_pos: vec3f, n: vec3f, nl: f32) -> f32 {
    if (frame.sun_color.w < 0.5) {
        return 1.0;
    }
    let count = u32(frame.camera_fwd.w);
    let depth = dot(world_pos - frame.camera_pos.xyz, frame.camera_fwd.xyz);
    if (depth > frame.cascade_splits[count - 1u]) {
        return 1.0;
    }
    let past = vec3u(vec3f(depth) > frame.cascade_splits.xyz);
    let c = min(past.x + past.y + past.z, count - 1u);
    let texel = frame.cascade_texel[c];
    let p = frame.cascade_vp[c] * vec4f(world_pos + n * texel * (1.5 + 2.0 * (1.0 - nl)), 1.0);
    let ndc = p.xyz / p.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, c, ndc.z);
}

fn map_shadow(world_pos: vec3f, n: vec3f, nl: f32) -> f32 {
    if (frame.sun_color.w < 0.5) {
        return 1.0;
    }
    let count = u32(frame.camera_fwd.w);
    let depth = dot(world_pos - frame.camera_pos.xyz, frame.camera_fwd.xyz);
    if (depth > frame.cascade_splits[count - 1u]) {
        return 1.0;
    }
    // The cascade this depth falls in: one past each split it lies beyond (worked out without a
    // loop, which for every lit pixel cost more than it looks).
    let past = vec3u(vec3f(depth) > frame.cascade_splits.xyz);
    let c = min(past.x + past.y + past.z, count - 1u);
    var s = sample_cascade(c, world_pos, n, nl);
    // Blend into the next cascade (or out to unshadowed past the last) so seams don't show.
    let end = frame.cascade_splits[c];
    let start = select(0.0, frame.cascade_splits[max(c, 1u) - 1u], c > 0u);
    let f = (end - depth) / max((end - start) * 0.15, 1e-4);
    if (f < 1.0) {
        var next = 1.0;
        if (c + 1u < count) {
            next = sample_cascade(c + 1u, world_pos, n, nl);
        }
        s = mix(next, s, f);
    }
    return s;
}

// ----- veined stone (Material::veins) -----

// One family of veins: sheets through the stone, bent by `warp`, cut by the surface into lines.
// 1 on a vein, falling to 0 within `width` of it (in units of the family's own spacing).
fn vein_lines(across: f32, warp: f32, width: f32) -> f32 {
    let d = abs(fract(across + warp) - 0.5) * 2.0; // 0 at each sheet, 1 midway between
    return 1.0 - smoothstep(0.0, width, d);
}

// `base` with veins through it at `p` (a point in the solid pattern, in vein spacings): a few
// strong wandering veins, a finer fainter set across them, and a slight clouding of the stone.
// The slow fields these are cut from come ready-made in `vein_noise`, one sample for all four:
// how far the main veins wander (r) and the fine ones (g), where veins show and where they fade
// out, as they do in real stone (b), and the clouding (a). It repeats every VEIN_REACH units.
const VEIN_REACH: f32 = 2.0;
fn veined(base: vec3f, p: vec3f, veins: vec4f) -> vec3f {
    let field = textureSampleLevel(vein_noise, vein_sampler, p / VEIN_REACH, 0.0);
    let warp = field.r * 1.5;
    let main = vein_lines(dot(p, vec3f(0.55, 0.38, 0.27)), warp, 0.07);
    let fine = vein_lines(dot(p, vec3f(-0.9, 0.7, 1.6)), field.g * 1.05, 0.05);
    let presence = smoothstep(0.35, 0.6, field.b);
    let line = max(main * mix(0.45, 1.0, presence), fine * 0.35 * presence);
    let cloud = field.a * 0.94 - 0.5;
    // Around a vein the stone is stained a little way out.
    let stain = vein_lines(dot(p, vec3f(0.55, 0.38, 0.27)), warp, 0.35) * 0.12;
    let stone = base * (1.0 + cloud * 0.10 * veins.a);
    return mix(stone, veins.rgb, clamp((line + stain) * veins.a, 0.0, 1.0));
}

// `base` mottled with broad, soft-edged patches at `p` (in patch breadths), as dry and lush grass
// drift across a hillside (Material::veins with `patches`): the main veins' wander and the fine
// ones', both noise over several octaves, so the patches are irregular and ragged at the edge,
// and `veins.rgb` multiplying the surface where they lie.
fn patched(base: vec3f, p: vec3f, veins: vec4f) -> vec3f {
    let field = textureSampleLevel(vein_noise, vein_sampler, p * 0.25, 0.0);
    let t = smoothstep(0.42, 0.58, field.r * 0.65 + field.g * 0.35);
    return base * mix(vec3f(1.0), veins.rgb, t * veins.a);
}

// A surface channel for lookdev sheets (`Renderer::debug`), written as display values that the
// post pass passes through untouched. `curv` is the screen-space change of the normal per metre.
fn debug_channel(mode: u32, base: vec3f, n: vec3f, rough: f32, metallic: f32, occlusion: f32, curv: f32, glow: vec3f, unlit: bool) -> vec4f {
    switch mode {
        case 1u: { return vec4f(pow(base, vec3f(1.0 / 2.2)), 1.0); }
        case 2u: {
            // View space, as a tangent-space map reads: +X right, +Y up, +Z toward the viewer.
            let f = frame.camera_fwd.xyz;
            let r = normalize(cross(f, vec3f(0.0, 1.0, 0.0)));
            let u = cross(r, f);
            return vec4f(vec3f(dot(n, r), dot(n, u), -dot(n, f)) * 0.5 + 0.5, 1.0);
        }
        case 3u: { return vec4f(vec3f(rough), 1.0); }
        case 4u: { return vec4f(vec3f(occlusion), 1.0); }
        // Dark is flat; lighter is a sharper bend (convex and concave alike), measured against
        // the subject's size (`sky_params.w`) so a figure and a pebble read alike.
        case 5u: { return vec4f(vec3f(0.08 + 0.92 * (1.0 - exp(-curv * frame.sky_params.w / 40.0))), 1.0); }
        case 6u: { return vec4f(0.0, 0.0, 0.0, 1.0); }
        case 8u: { return vec4f(pow(glow / (1.0 + glow), vec3f(1.0 / 2.2)), 1.0); }
        case 9u: { return vec4f(vec3f(f32(unlit)), 1.0); }
        default: { return vec4f(vec3f(metallic), 1.0); }
    }
}

/// A panel's picture under this pixel: four taps on a rotated grid over the pixel's footprint,
/// at the mip level where each tap spans about a texel, so a 1-texel stroke neither shimmers (one
/// tap skipping texels) nor greys out (a level too far down). A panel's texture is bound without
/// sRGB decoding: the taps are averaged on encoded values, as a 2D canvas filters, and only the
/// result is turned to linear light. Averaged in linear light, dark strokes on paper thin out.
fn panel_sample(uv: vec2f, dx: vec2f, dy: vec2f, layer: f32) -> vec4f {
    let size = vec2f(textureDimensions(base_tex, 0));
    let footprint = max(length(dx * size), length(dy * size));
    // The four taps split the footprint in two each way, so they read the level where a pixel
    // spans two texels: full size up to that, and 1-texel stripes seen up to five texels a pixel
    // come out an even grey (tests/panel_filter.rs).
    let lod = max(log2(max(footprint, 1e-6)) - 1.0, 0.0);
    let c = (textureSampleLevel(base_tex, base_sampler, uv - 0.125 * dx - 0.375 * dy, lod)
        + textureSampleLevel(base_tex, base_sampler, uv + 0.375 * dx - 0.125 * dy, lod)
        + textureSampleLevel(base_tex, base_sampler, uv + 0.125 * dx + 0.375 * dy, lod)
        + textureSampleLevel(base_tex, base_sampler, uv - 0.375 * dx + 0.125 * dy, lod)) * 0.25;
    // A layer (`UiWorld::blend`), in the emissive slot: multiplied in or added on as the UI pass
    // blends, on the encoded values, so it comes out as if drawn on the panel itself.
    var rgb = c.rgb;
    if (layer > 0.5) {
        let lsize = vec2f(textureDimensions(emissive_tex, 0));
        let lfoot = max(length(dx * lsize), length(dy * lsize));
        let llod = max(log2(max(lfoot, 1e-6)) - 1.0, 0.0);
        // The panel's own four taps, so the layer's edges soften as the picture's do.
        let l = (textureSampleLevel(emissive_tex, base_sampler, uv - 0.125 * dx - 0.375 * dy, llod)
            + textureSampleLevel(emissive_tex, base_sampler, uv + 0.375 * dx - 0.125 * dy, llod)
            + textureSampleLevel(emissive_tex, base_sampler, uv + 0.125 * dx + 0.375 * dy, llod)
            + textureSampleLevel(emissive_tex, base_sampler, uv - 0.375 * dx + 0.125 * dy, llod)).rgb * 0.25;
        rgb = select(min(rgb + l, vec3f(1.0)), rgb * l, layer < 1.5);
    }
    return vec4f(srgb_to_linear(rgb), c.a);
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

// The colour a mesh writes. Into the HDR scene image, as shaded; in a direct frame (drawn
// straight into an sRGB target, `LeanKey::DIRECT`), exposed and tone mapped here as the post
// pass's composite would have, with no grade or vignette (a direct frame has neither). The
// target encodes sRGB itself, so this is the linear display value.
fn finish(c: vec4f) -> vec4f {
    // <if direct>
    return vec4f(clamp(tone_neutral(c.rgb * frame.sky_horizon.w), vec3f(0.0), vec3f(1.0)), c.a);
    // </if direct>
    // <unless direct>
    // <if weather>
    // (As in fs_sky: clouds and hot air are laid over it.)
    return vec4f(min(c.rgb, vec3f(6e4)), c.a);
    // </if weather>
    // <unless weather>
    return c;
    // </unless weather>
    // </unless direct>
}

// <if direct>
// Khronos PBR Neutral, as post.wgsl's `neutral`.
fn tone_neutral(c_in: vec3f) -> vec3f {
    let start = 0.8 - 0.04;
    let desat = 0.15;
    let x = min(c_in.r, min(c_in.g, c_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = c_in - offset;
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start) {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    return mix(c, vec3f(new_peak), g);
}
// </if direct>

// How far toward the sun a point of an impostor's card must be looked up to be clear of the card that casts
// the thing's shadow (`gather`), in metres; 0 for anything else. (No plant's `wind` has a 1 there.)
fn card_of(inst: u32) -> f32 {
    let w = instances[inst].wind;
    return select(0.0, w.z, w.w == 1.0 && w.x == 0.0 && w.y == 0.0);
}

// How an instance is shaded: 0 lit, 1 unlit, 2 painted, 3 a panel.
fn mode_of(inst: u32) -> f32 {
    let y = instances[inst].params.y;
    // <if surface>
    return y - 4.0 * floor(y * 0.25);
    // </if surface>
    // <unless surface>
    return y;
    // </unless surface>
}

// <if gather>
// What a polished pixel would mirror, for glance.wgsl to look for on the screen.
struct Gathered {
    @location(0) way: vec4f,    // xyz the way it mirrors, w roughness
    @location(1) weight: vec4f, // rgb how much of what is there reaches the eye
    @location(2) env: vec4f,    // rgb what `fs_main` has it mirror
}
// </if gather>

// A colour at a point as it arrives at the eye through the haze and the plain fog between.
fn hazed(color: vec3f, p: vec3f) -> vec3f {
    var seen = color;
    // <if sky>
    if (frame.sky_image.w > 0.0) {
        seen = through_air(seen, p);
    }
    // </if sky>
    let fog = frame.ground.w;
    if (fog > 0.0) {
        seen = mix(frame.fog_color.rgb, seen, exp(-fog * fog_to(p)));
    }
    return seen;
}

// <if glass_fog>
// The fog that light shines in, added up from the eye outward (fog.rs, whose settings begin like this).
struct AirSeen {
    inv: mat4x4f,
    eye: vec4f,
    fwd: vec4f, // w how far it reaches
}
@group(3) @binding(0) var<uniform> air_seen: AirSeen;
@group(3) @binding(2) var air_sum: texture_3d<f32>;
@group(3) @binding(4) var air_sampler: sampler;

// What it sends from before `p`, seen at `pixel`, and in w how much comes through it. (As `fs_lay` in
// fog_lay.wgsl looks it up.)
fn fog_before(p: vec3f, pixel: vec2f) -> vec4f {
    let deep = f32(textureDimensions(air_sum).z);
    let ahead = max(dot(p - air_seen.eye.xyz, air_seen.fwd.xyz), 0.0) / air_seen.fwd.w;
    let at = clamp(log(1.0 + ahead * (exp(3.0) - 1.0)) / 3.0, 0.0, 1.0) * deep;
    let w = (max(at, 1.0) - 0.5) / deep;
    let sum = textureSampleLevel(air_sum, air_sampler, vec3f(pixel / frame.viewport.xy, w), 0.0);
    return mix(vec4f(0.0, 0.0, 0.0, 1.0), sum, min(at, 1.0));
}
// </if glass_fog>

// <if glass>
// The scene without what is clear, each level half the last (glass.rs).
@group(2) @binding(0) var behind_tex: texture_2d<f32>;
@group(2) @binding(1) var behind_sampler: sampler;

// (Brightness past what a half float holds is infinity, which would turn into black squares.)
fn behind_at(uv: vec2f, level: f32) -> vec3f {
    return clamp(textureSampleLevel(behind_tex, behind_sampler, uv, level).rgb, vec3f(0.0), vec3f(6e4));
}

// What of it a ray through clear stuff comes out in front of. `glass` holds y how it bends, z how far
// through it goes and w how far it spreads colours.
fn behind_glass(p: vec3f, n: vec3f, v: vec3f, rough: f32, glass: vec4f) -> vec3f {
    let size = vec2f(textureDimensions(behind_tex));
    // Frosted, it is seen as wide as the roughness throws it; what hardly bends light hardly blurs.
    // (0.03 is as smooth as anything gets.)
    let level = log2(size.y) * (rough - 0.03) * clamp(glass.y * 2.0 - 2.0, 0.0, 1.0);
    var seen = vec3f(0.0);
    let apart = select(1, 3, glass.w > 0.0);
    for (var k = 0; k < apart; k++) {
        let bend = max(glass.y + f32(k - apart / 2) * glass.w * 0.12, 1.0);
        let c = frame.view_proj * vec4f(p + refract(-v, n, 1.0 / bend) * glass.z, 1.0);
        let uv = vec2f(c.x, -c.y) / max(c.w, 1e-4) * 0.5 + 0.5;
        var got = vec3f(0.0);
        if (level < 0.05) {
            got = behind_at(uv, 0.0);
        } else {
            // Four looks half a texel apart, or the coarse levels' squares would show.
            let half_texel = 0.5 * exp2(level) / size;
            for (var j = 0; j < 4; j++) {
                let off = vec2f(f32(j & 1), f32(j >> 1u)) * 2.0 - 1.0;
                got += behind_at(uv + off * half_texel, level) * 0.25;
            }
        }
        if (apart == 1) {
            return got;
        }
        seen[k] = got[k];
    }
    return seen;
}
// </if glass>

@fragment
// <unless gather>
fn fs_main(i: VsOut) -> @location(0) vec4f {
// </unless gather>
// <if gather>
fn fs_main(i: VsOut) -> Gathered {
// </if gather>
    // This shader is built in several variants (`scene_variant` in renderer.rs): a block between
    // `<if name>` marks is left out of a variant that has no use for it, and one between
    // `<unless name>` marks stands in for it there. Code that is there but never run still costs
    // a GPU time on every pixel (it works out both sides of an `if`), so a frame is drawn with
    // the variant that holds only what it uses.
    //
    // Every map is read up front, in uniform control flow (sampling needs screen derivatives).
    // <if surface>
    var tex: vec4f;
    // </if surface>
    // <unless surface>
    var tex = textureSample(base_tex, base_sampler, i.uv);
    // </unless surface>
    // A world-space UI panel (`params.y` 3) is read sharper than a mipmapped surface: text is
    // shrunk 2 to 4 times on its way to an XR eye, and a trilinear tap there reads a level or two
    // down, where thin strokes have already been averaged into grey.
    let uv_dx = dpdx(i.uv);
    let uv_dy = dpdy(i.uv);
    if (mode_of(i.inst) > 2.5) {
        tex = panel_sample(i.uv, uv_dx, uv_dy, instances[i.inst].params.z);
    }
    // <if surface>
    // The finer make-up: three matrices (`Finer::place` in renderer.rs).
    let s_at = u32(instances[i.inst].params.y * 0.25);
    let s0 = joints[s_at];
    let s1 = joints[s_at + 1u];
    let s2 = joints[s_at + 2u];
    let p_dx = dpdx(i.world_pos);
    let p_dy = dpdy(i.world_pos);
    let flat_n = normalize(i.normal);
    let n_dx = dpdx(flat_n);
    let n_dy = dpdy(flat_n);
    var laid: Laid;
    laid.uv = i.uv;
    laid.dx = uv_dx;
    laid.dy = uv_dy;
    let sides = s1[3].z;
    if (sides > 0.0) {
        laid.how = 1u;
        laid.p = i.world_pos / sides;
        laid.pdx = p_dx / sides;
        laid.pdy = p_dy / sides;
        let w = pow(abs(flat_n), vec3f(6.0));
        laid.side = w / (w.x + w.y + w.z);
    } else if (s1[3].w > 0.5) {
        laid.how = 2u;
    }
    // Along the texture's u and up against its v. Only a part with a normal map has tangents of its
    // own; for any other, the way the coordinates run across the picture says.
    var along_u = i.tangent.xyz;
    var against_v = cross(i.normal, i.tangent.xyz) * i.tangent.w;
    if (instances[i.inst].figure.z <= 0.0) {
        let way = sign(uv_dx.x * uv_dy.y - uv_dx.y * uv_dy.x);
        along_u = (p_dx * uv_dy.y - p_dy * uv_dx.y) * way;
        against_v = (p_dx * uv_dy.x - p_dy * uv_dx.x) * way;
    }
    let tiles = s2[0].w;
    if (tiles > 0.0 && s2[1].y > 0.0 && sides <= 0.0) {
        // Parallax: the maps are read where the eye's way in meets the hollows.
        let e = view_dir(i.world_pos);
        let down = abs(dot(e, flat_n));
        // A step across the texture's u and v, for a step into the surface.
        let way = -vec2f(dot(e, normalize(along_u + vec3f(1e-12))), dot(e, normalize(against_v + vec3f(1e-12)))) / max(down, 0.2);
        // (glTF's v runs down the picture, against the bitangent.)
        let shift = into_relief(laid.uv * tiles, vec2f(way.x, -way.y) * s2[1].y, uv_dx * tiles, uv_dy * tiles, down);
        laid.uv += shift / tiles;
    }
    tex = laid_read(base_tex, laid);
    // <if mosaic>
    let mosaic_at = u32(s2[3].w);
    if (mosaic_at > 0u && laid.how == 0u) {
        tex = mosaic_read(joints[mosaic_at], laid, tex, vec2i(i.clip.xy));
    }
    // </if mosaic>
    // </if surface>
    // <if maps>
    // <if surface>
    let emissive_tex_c = laid_read(emissive_tex, laid).rgb;
    let orm = laid_read(orm_tex, laid).rgb;
    let nmap = laid_read(normal_tex, laid).xyz * 2.0 - 1.0;
    // </if surface>
    // <unless surface>
    let emissive_tex_c = textureSample(emissive_tex, base_sampler, i.uv).rgb;
    // Per pixel: glTF ORM times the material factors.
    let orm = textureSample(orm_tex, base_sampler, i.uv).rgb;
    let nmap = textureSample(normal_tex, base_sampler, i.uv).xyz * 2.0 - 1.0;
    // </unless surface>
    // </if maps>
    // <unless maps>
    // A material with no maps but its colour: what the blank ones would have read.
    let emissive_tex_c = vec3f(1.0);
    let orm = vec3f(1.0);
    // </unless maps>
    let inst = instances[i.inst];
    let geo_n = normalize(i.normal);
    var n = geo_n;
    // <if maps>
    // The normal map bends the surface within the tangent frame (MikkTSpace: the frame is
    // interpolated, not renormalized per vertex, and the bitangent is rebuilt here).
    let strength = inst.figure.z;
    if (strength > 0.0) {
        // Skip a tangent that collapsed onto the normal (degenerate UVs): no frame to bend in.
        let off_normal = i.tangent.xyz - geo_n * dot(geo_n, i.tangent.xyz);
        if (dot(off_normal, off_normal) > 1e-10) {
            let b = cross(i.normal, i.tangent.xyz) * i.tangent.w;
            let ts = vec3f(nmap.xy * strength, nmap.z);
            n = normalize(ts.x * i.tangent.xyz + ts.y * b + ts.z * i.normal);
        }
    }
    // <if surface>
    if (strength > 0.0 && sides > 0.0) {
        // From three sides there is no one tangent: each side bends the normal its own way.
        let side_x = textureSampleGrad(normal_tex, base_sampler, vec2f(laid.p.z, -laid.p.y), vec2f(laid.pdx.z, -laid.pdx.y), vec2f(laid.pdy.z, -laid.pdy.y)).xy * 2.0 - 1.0;
        let side_y = textureSampleGrad(normal_tex, base_sampler, laid.p.xz, laid.pdx.xz, laid.pdy.xz).xy * 2.0 - 1.0;
        let side_z = textureSampleGrad(normal_tex, base_sampler, vec2f(laid.p.x, -laid.p.y), vec2f(laid.pdx.x, -laid.pdx.y), vec2f(laid.pdy.x, -laid.pdy.y)).xy * 2.0 - 1.0;
        n = normalize(geo_n + strength * (vec3f(0.0, side_x.y, side_x.x) * laid.side.x
            + vec3f(side_y.x, 0.0, -side_y.y) * laid.side.y + vec3f(side_z.x, side_z.y, 0.0) * laid.side.z));
    }
    // </if surface>
    // </if maps>
    // <if surface>
    if (tiles > 0.0 && s2[1].x != 0.0) {
        // Bumps, from how the height changes from this pixel to the next (Mikkelsen 2010), so they
        // need no tangents.
        var rise = vec2f(0.0);
        var repeat = sides / tiles;
        if (sides > 0.0) {
            var here = laid;
            here.p *= tiles;
            here.pdx *= tiles;
            here.pdy *= tiles;
            var right = here;
            right.p += here.pdx;
            var below = here;
            below.p += here.pdy;
            let h = pow(laid_read(height_tex, here).r, 1.0 / 2.2);
            rise = vec2f(pow(laid_read(height_tex, right).r, 1.0 / 2.2), pow(laid_read(height_tex, below).r, 1.0 / 2.2)) - h;
        } else {
            let uv = laid.uv * tiles;
            let dx = uv_dx * tiles;
            let dy = uv_dy * tiles;
            let h = relief_at(uv, dx, dy);
            rise = vec2f(relief_at(uv + dx, dx, dy), relief_at(uv + dy, dx, dy)) - h;
            repeat = sqrt(length(cross(p_dx, p_dy)) / max(abs(dx.x * dy.y - dx.y * dy.x), 1e-12));
        }
        // As deep as it is made to look, or a twentieth of a repeat.
        rise *= repeat * s2[1].x * max(s2[1].y, 0.05);
        let r1 = cross(p_dy, n);
        let r2 = cross(n, p_dx);
        let det = dot(p_dx, r1);
        let bent = abs(det) * n - sign(det) * (rise.x * r1 + rise.y * r2);
        if (dot(bent, bent) > 0.0) {
            n = normalize(bent);
        }
    }
    let bent_dx = dpdx(n);
    let bent_dy = dpdy(n);
    // </if surface>
    let v = view_dir(i.world_pos);
    if (dot(geo_n, v) < 0.0) {
        n = -n; // two-sided lighting for planes and open meshes
    }
    // <if debug>
    let debug = u32(frame.sky_params.z);
    var curv = 0.0;
    if (debug == 5u) {
        curv = length(fwidth(n)) / max(length(fwidth(i.world_pos)), 1e-5);
    }
    // </if debug>

    // <if tinted>
    // What the mesh's vertices say: its colour, or where things lie on it (`Surface::corners_place`).
    // <if surface>
    let place = select(vec3f(1.0), i.color, s2[3].z > 0.5);
    let albedo = inst.base_color * tex * vec4f(select(i.color, vec3f(1.0), s2[3].z > 0.5), 1.0);
    // </if surface>
    // <unless surface>
    let albedo = inst.base_color * tex * vec4f(i.color, 1.0);
    // </unless surface>
    // </if tinted>
    // <unless tinted>
    let place = vec3f(1.0);
    let albedo = inst.base_color * tex;
    // </unless tinted>
    // <if cut>
    // Left out of the variants that draw surfaces which never leave a pixel out: a fragment
    // shader that can discard makes a tile-based GPU shade surfaces that end up hidden.
    //
    // Below full opacity the surface is an even stipple: each pixel is kept or left out by a
    // fixed screen pattern, and multisampling blends the result.
    if (left_out(inst.veins_shape.y, i.clip.xy) || albedo.a < inst.params.w || dot(frame.clip_plane.xyz, i.world_pos) + frame.clip_plane.w < 0.0) {
        discard;
    }
    // </if cut>
    // <if laid>
    // A decal covers by its alpha, less toward its edge (`figure.x`: 0 to 1 how much of the way out
    // it fades over; round ones -1 to -2).
    let out_from = i.uv * 2.0 - 1.0;
    let round = inst.figure.x < 0.0;
    let fades = select(inst.figure.x, -1.0 - inst.figure.x, round);
    // (At least over a pixel, so that a clean edge isn't a jagged one: a pixel's size along each of
    // its sides, or outward.)
    let pixel = (abs(uv_dx) + abs(uv_dy)) * 2.0 + 1e-6;
    let ends = (1.0 - abs(out_from)) / max(vec2f(fades), pixel);
    let outward = out_from / max(length(out_from), 1e-6);
    let rim = (1.0 - length(out_from)) / max(fades, abs(dot(outward, uv_dx)) * 2.0 + abs(dot(outward, uv_dy)) * 2.0 + 1e-6);
    let cover = clamp(albedo.a, 0.0, 1.0) * smoothstep(0.0, 1.0, clamp(select(min(ends.x, ends.y), rim, round), 0.0, 1.0));
    if (cover <= 0.0) {
        discard;
    }
    // <if gather>
    // Which way a pixel mirrors can't be a mix of two: the decal's where it covers most of it.
    if (cover < 0.5) {
        discard;
    }
    // </if gather>
    // </if laid>
    // <unless laid>
    let cover = 1.0;
    // </unless laid>
    var base = albedo.rgb;
    if (inst.veins.a > 0.0) {
        // The point in the pattern's own space: the world, or what carries it (`PatternSpace`).
        let laid = u32(inst.veins_shape.w);
        var at = i.world_pos;
        if (laid > 1u) {
            at = (joints[laid >> 1u] * vec4f(at, 1.0)).xyz;
        }
        if ((laid & 1u) == 1u) {
            base = patched(base, at / max(inst.veins_shape.x, 1e-3), inst.veins);
        } else {
            base = veined(base, at / max(inst.veins_shape.x, 1e-3), inst.veins);
        }
    }
    let emissive = inst.emissive_metallic.rgb * emissive_tex_c;
    let occlusion = orm.r;
    var metallic = inst.emissive_metallic.w * orm.b;
    var rough = clamp(inst.params.x * orm.g, 0.03, 1.0);
    // <if surface>
    var smooth_n = geo_n;
    if (dot(geo_n, v) < 0.0) {
        smooth_n = -geo_n;
    }
    made.dielectric = 0.04;
    made.micro = s2[1].w;
    var under_cover = 0.0;
    var pooled = 0.0;
    {
        // The point as it lies on the model, so wear and dirt go with it when it moves.
        let away = i.world_pos - vec3f(inst.row0.w, inst.row1.w, inst.row2.w);
        let ax = vec3f(inst.row0.x, inst.row1.x, inst.row2.x);
        let ay = vec3f(inst.row0.y, inst.row1.y, inst.row2.y);
        let az = vec3f(inst.row0.z, inst.row1.z, inst.row2.z);
        let own = vec3f(dot(away, ax) / length(ax), dot(away, ay) / length(ay), dot(away, az) / length(az));
        if (s2[3].x > 0.5) {
            // An eye (`Eye`), in its own space: a ball of radius 1 that looks along +z.
            let eye = joints[s_at + 3u];
            let ex = ax / length(ax);
            let ey = ay / length(ay);
            let ez = az / length(az);
            let p = normalize(own);
            let to_v = vec3f(dot(v, ex), dot(v, ey), dot(v, ez));
            let size = eye[0].w;
            let rim = length(p.xy);
            // (A pixel's breadth on it.)
            let pixel = length(abs(p_dx) + abs(p_dy)) / max(length(away), 1e-6);
            let soft = max(size * 0.07, pixel);
            let within = select(0.0, 1.0 - smoothstep(size - soft, size + soft * 0.5, rim), p.z > 0.0);
            let red = textureSampleLevel(vein_noise, vein_sampler, p * 1.3, 0.0);
            let ridge = max(smoothstep(0.035, 0.0, abs(red.r - 0.5)), 0.7 * smoothstep(0.03, 0.0, abs(red.g - 0.5)));
            let outer = smoothstep(size * 1.15, 1.0, select(1.0, rim, p.z > 0.0));
            base *= mix(vec3f(1.0), vec3f(0.95, 0.38, 0.32), clamp(eye[1].z * (outer * 0.4 + ridge * (0.15 + outer * 0.6)), 0.0, 1.0));
            // The iris lies flat behind the cornea, which bends the way to it.
            let into = refract(-to_v, normalize(p + vec3f(p.xy, 0.0) * 0.5), 1.0 / 1.336);
            let floor_z = sqrt(1.0 - size * size) - size * 0.05;
            let h = (p + into * ((floor_z - p.z) / min(into.z, -0.15))).xy / size;
            let out = length(h);
            let way = h / max(out, 1e-4);
            let fibre = textureSampleLevel(vein_noise, vein_sampler, vec3f(way * 1.4, out * 0.16), 0.0);
            let fleck = textureSampleLevel(vein_noise, vein_sampler, vec3f(h * 0.45, 0.7), 0.0).b;
            var iris = eye[0].rgb * (0.35 + 1.1 * smoothstep(0.3, 0.7, fibre.r * 0.5 + fibre.g * 0.5) + 0.4 * (fleck - 0.5));
            // Lighter about the pupil, dark where it meets the white.
            iris *= mix(1.5, 1.0, smoothstep(eye[1].x, eye[1].x + 0.35, out)) * mix(1.0, 0.22, smoothstep(0.72, 1.0, out));
            let narrow = mix(1.0, 0.22, eye[1].y);
            let tall = mix(1.0, min(0.9 / eye[1].x, 2.4), eye[1].y);
            let hole = length(h / vec2f(narrow, tall)) / eye[1].x;
            let edge = max(0.08, pixel / (size * eye[1].x * narrow));
            iris *= mix(0.012, 1.0, smoothstep(1.0 - edge, 1.0 + edge, hole));
            base = mix(base, iris, within);
            metallic *= 1.0 - within;
            rough = mix(rough, 0.7, within);
            // It is lit as the hollow it is: brightest across from the light.
            let cup = normalize(vec3f(-h * 0.45, 1.0));
            n = normalize(mix(n, ex * cup.x + ey * cup.y + ez * cup.z, within));
            // The cornea stands out from the ball.
            let bulge = normalize(p + vec3f(p.xy, 0.0) * 0.5 * (1.0 - smoothstep(size * 0.8, size * 1.1, rim)));
            if (p.z > 0.0) {
                smooth_n = normalize(ex * bulge.x + ey * bulge.y + ez * bulge.z);
            }
        }
        let wear = s1[2].w * place.g;
        let grime = s1[1].w * place.g;
        if (wear > 0.0 || grime > 0.0) {
            let coarse = textureSampleLevel(vein_noise, vein_sampler, own * 0.9, 0.0);
            let fine = textureSampleLevel(vein_noise, vein_sampler, own * 4.3, 0.0);
            let grain = coarse.r * 0.55 + fine.g * 0.45;
            // How sharply the surface turns outward here, in turns of the normal a metre.
            let turns = dot(n_dx, p_dx) / max(dot(p_dx, p_dx), 1e-12) + dot(n_dy, p_dy) / max(dot(p_dy, p_dy), 1e-12);
            let edge = turns / mix(90.0, 9.0, sqrt(wear)) - 0.4 - (grain - 0.5) * 3.0;
            let worn = select(0.0, smoothstep(0.35, 0.6, edge), wear > 0.0);
            base = mix(base, s1[2].rgb, worn);
            metallic = mix(metallic, s1[3].x, worn);
            rough = mix(rough, max(s1[3].y, 0.03), worn);
            made.coat = 1.0 - worn;
            let hollow = smoothstep(0.97, 0.45, occlusion);
            let dirt = grime * clamp(hollow * 1.3 + smoothstep(0.45, 0.75, grain) * 0.35, 0.0, 1.0);
            base = mix(base, s2[0].rgb, dirt);
            metallic *= 1.0 - dirt;
            rough = mix(rough, 0.92, dirt);
            made.coat *= 1.0 - dirt;
        } else {
            made.coat = 1.0;
        }
        let wet = s0[2].w * place.b;
        let puddles = s0[3].w * place.b;
        var pool = 0.0;
        if (puddles > 0.0) {
            // Shallow bowls in level ground, that join up as the water rises.
            let field = textureSampleLevel(vein_noise, vein_sampler, vec3f(i.world_pos.x * 0.13, 0.37, i.world_pos.z * 0.13), 0.0);
            let bowl = field.r * 0.65 + field.g * 0.35;
            let level = mix(0.4, 0.6, puddles);
            pool = smoothstep(level + 0.02, level - 0.02, bowl) * smoothstep(0.96, 0.995, smooth_n.y);
            pooled = pool;
        }
        let soaked = max(max(wet, pool), select(0.0, 0.6 * smoothstep(0.0, 0.25, puddles), smooth_n.y > 0.9));
        if (soaked > 0.0) {
            // Water in the pores: light goes further in before it comes out, so it comes out darker.
            let pores = (1.0 - metallic) * smoothstep(0.15, 0.6, rough);
            base *= mix(vec3f(1.0), mix(vec3f(0.45), base, 0.35), soaked * pores);
            rough = mix(rough, 0.12, soaked * 0.8);
        }
        if (pool > 0.0) {
            n = normalize(mix(n, smooth_n, pool));
            rough = mix(rough, 0.03, pool);
            metallic *= 1.0 - pool;
            base *= mix(1.0, 0.65, pool);
        }
        let amount = s1[0].w * place.r;
        if (amount > 0.0) {
            let lies = smoothstep(-0.18, 0.18, n.y * 0.4 + smooth_n.y * 0.6 - (1.0 - s1[1].y));
            let field = textureSampleLevel(vein_noise, vein_sampler, i.world_pos / s1[1].z * 0.35, 0.0);
            let patches = clamp((field.r * 0.6 + field.g * 0.4 - 0.25) * 2.0, 0.0, 1.0);
            var thick = amount * 1.25 - patches * (1.0 - amount * 0.35);
            if (s2[1].z != 0.0 && tiles > 0.0) {
                // By the height map: none more at 0 and all of it at 1, whatever its hollows.
                var here = laid;
                here.uv *= tiles;
                here.dx *= tiles;
                here.dy *= tiles;
                here.p *= tiles;
                here.pdx *= tiles;
                here.pdy *= tiles;
                let high = pow(laid_read(height_tex, here).r, 1.0 / 2.2);
                thick += (0.5 - high) * 2.0 * s2[1].z * min(1.0, 4.0 * amount * (1.0 - amount));
            }
            under_cover = smoothstep(0.0, 0.18, lies * thick - 0.02);
            base = mix(base, s1[0].rgb * (0.94 + 0.12 * field.b), under_cover);
            rough = mix(rough, max(s1[1].x, 0.05), under_cover);
            metallic *= 1.0 - under_cover;
            n = normalize(mix(n, smooth_n, under_cover * 0.8));
            made.coat *= 1.0 - under_cover;
        }
        if (s2[3].y > 0.0 && frame.rainfall.z > 0.0) {
            // What it stands on creeps up it (`land::Settled`), where there is something under it.
            let table = u32(frame.rainfall.z);
            var row = joints[table + i.inst / 16u];
            let lies = table + u32(row[(i.inst / 4u) % 4u][i.inst % 4u]);
            if (lies > table) {
                var first = joints[lies];
                let head = first[0];
                let nodes = u32(head.w);
                let q = clamp((i.world_pos.xz - head.xy) * head.z, vec2f(0.0), vec2f(f32(nodes) - 1.001));
                let cell = floor(q);
                let f = q - cell;
                let k = u32(cell.y) * nodes + u32(cell.x);
                let a = ground_node(lies, k);
                let b = ground_node(lies, k + 1u);
                let c = ground_node(lies, k + nodes);
                let d = ground_node(lies, k + nodes + 1u);
                let above = i.world_pos.y - mix(mix(a.w, b.w, f.x), mix(c.w, d.w, f.x), f.y);
                let slope = vec2f(mix(b.w - a.w, d.w - c.w, f.y), mix(c.w - a.w, d.w - b.w, f.x)) * head.z;
                let rag = textureSampleLevel(vein_noise, vein_sampler, i.world_pos * 0.7, 0.0).r * 0.6
                    + textureSampleLevel(vein_noise, vein_sampler, i.world_pos * 2.9, 0.0).g * 0.4;
                // (More of it on what leans back than on what stands upright.)
                let share = fract(head.w) * 2.0 * (1.0 - smoothstep(0.1, 1.0,
                    above / (s2[3].y * (0.75 + 0.5 * max(smooth_n.y, 0.0))) + (rag - 0.5) * 1.6));
                let earth = mix(mix(a.rgb, b.rgb, f.x), mix(c.rgb, d.rgb, f.x), f.y);
                base = mix(base, earth * (0.8 + 0.4 * rag), share);
                rough = mix(rough, 0.95, share);
                metallic *= 1.0 - share;
                n = normalize(mix(n, normalize(vec3f(-slope.x, 1.0, -slope.y)), share * 0.75));
                made.coat *= 1.0 - share;
                under_cover = max(under_cover, share);
            }
        }
        made.coat *= s0[0].x;
        let bare = 1.0 - max(under_cover, pool);
        made.coat_rough = max(s0[0].y, 0.03);
        made.coat_n = smooth_n;
        made.film = s0[0].z * bare;
        made.film_nm = s0[0].w;
        made.sheen = s0[1].rgb * bare;
        made.sheen_rough = s0[1].w;
        made.translucent = s0[3].rgb * (1.0 - under_cover);
        // Fine bumps far away: what one pixel can't show of them is roughness (Tokuyoshi and
        // Kaplanyan 2019), which keeps them from glittering.
        let spread = min(0.5 * (dot(bent_dx, bent_dx) + dot(bent_dy, bent_dy)), 0.18);
        rough = clamp(pow(pow(rough, 4.0) + spread * 0.5, 0.25), 0.03, 1.0);
        made.stretch = 0.0;
        if (s0[2].x != 0.0) {
            // Along the texture's u, or along the model's own x where it has no coordinates.
            var along = along_u;
            if (dot(along, along) < 1e-20) {
                along = ax;
            }
            let t = normalize(along - n * dot(n, along) + vec3f(1e-6));
            made.grain = normalize(t * s0[2].y + cross(n, t) * s0[2].z);
            made.stretch = s0[2].x * bare;
        }
        let back = sent_back(rough, max(dot(n, v), 1e-4));
        made.keep = 1.0 + mix(vec3f(0.04), base, metallic) * (1.0 / max(back.x + back.y, 0.1) - 1.0);
    }
    // <if glass>
    // As much of it as is clear throws no light back by itself. (What lies on it does.)
    let glass = s2[2];
    var clear = glass.x * (1.0 - under_cover) * (1.0 - metallic);
    let tint = base;
    base *= 1.0 - clear;
    let mirrors = (glass.y - 1.0) / (glass.y + 1.0);
    made.dielectric = mix(0.04, mirrors * mirrors, clear);
    // </if glass>
    // </if surface>
    // <if weather>
    // What the weather has done to it: wet, in puddles, under snow. (Not to what glows or isn't lit,
    // nor to people and beasts, who would carry their snow about.)
    var under_snow = 0.0;
    if (max(frame.weather.x, frame.weather.y) > 0.0 && (mode_of(i.inst) < 0.5 || abs(mode_of(i.inst) - 2.0) < 0.5)
        && !in_pool(i.world_pos)) {
        // (A card is as steep as what its picture shows, and doesn't shelter itself.)
        let card = card_of(i.inst);
        let flat_n = select(select(geo_n, -geo_n, dot(geo_n, v) < 0.0), n, card > 0.0);
        let open = open_to_sky(i.world_pos + flat_n * 0.05 + vec3f(0.0, card, 0.0));
        let field = textureSampleLevel(vein_noise, vein_sampler, vec3f(i.world_pos.x, i.world_pos.y * 0.5, i.world_pos.z) * 0.13, 0.0);
        let wet = clamp(frame.weather.x * (0.75 + 0.5 * field.b), 0.0, 1.0) * open * smoothstep(-0.7, 0.4, flat_n.y);
        if (wet > 0.0) {
            // (As `Wear::wet` and its puddles, above.)
            let pores = (1.0 - metallic) * smoothstep(0.15, 0.6, rough);
            base *= mix(vec3f(1.0), mix(vec3f(0.45), base, 0.35), wet * pores);
            rough = mix(rough, 0.15, wet * mix(0.45, 0.75, smoothstep(0.3, 0.9, flat_n.y)));
            let level = mix(0.3, 0.44, wet);
            let pool = smoothstep(level + 0.03, level - 0.03, field.r * 0.65 + field.g * 0.35)
                * smoothstep(0.96, 0.995, flat_n.y) * smoothstep(0.3, 0.8, wet);
            if (pool > 0.0) {
                n = normalize(mix(n, flat_n, pool));
                rough = mix(rough, 0.03, pool);
                metallic *= 1.0 - pool;
                base *= mix(1.0, 0.65, pool);
                // <if surface>
                pooled = max(pooled, pool);
                // </if surface>
            }
            if (frame.weather.z > 0.0 && flat_n.y > 0.9) {
                let near = 1.0 - smoothstep(8.0, 25.0, distance(i.world_pos, frame.camera_pos.xyz));
                if (near > 0.0) {
                    let slope = rain_rings(i.world_pos.xz, frame.weather.z) * near * open * mix(0.12, 0.5, pool);
                    n = normalize(n - vec3f(slope.x, 0.0, slope.y));
                }
            }
        }
        // (With blend shapes the first joint is in their header.)
        var bones = inst.params.z;
        if (bones < 0.0) {
            bones = joints[u32(-bones)][0].x;
        }
        if (frame.weather.y > 0.0 && bones <= 0.0) {
            let lies = smoothstep(0.25, 0.75, n.y * 0.35 + flat_n.y * 0.65);
            let patches = clamp((field.r * 0.6 + field.g * 0.4 - 0.25) * 2.0, 0.0, 1.0);
            under_snow = open * smoothstep(0.0, 0.2, lies * (frame.weather.y * 1.3 - patches * (1.0 - frame.weather.y * 0.6)) - 0.02);
            base = mix(base, vec3f(0.86, 0.89, 0.93) * (0.95 + 0.1 * field.b), under_snow);
            rough = mix(rough, 0.85, under_snow);
            metallic *= 1.0 - under_snow;
            n = normalize(mix(n, flat_n, under_snow * 0.7));
        }
        // <if surface>
        under_cover = max(under_cover, under_snow);
        made.coat *= 1.0 - under_snow;
        made.film *= 1.0 - under_snow;
        made.sheen *= 1.0 - under_snow;
        made.translucent *= 1.0 - under_snow;
        made.stretch *= 1.0 - under_snow;
        // </if surface>
        // <if glass>
        clear *= 1.0 - under_snow;
        // </if glass>
    }
    // </if weather>
    // <if debug>
    if (debug > 0u) {
        return vec4f(debug_channel(debug, base, n, rough, metallic, occlusion, curv, emissive, mode_of(i.inst) == 1.0).rgb, cover);
    }
    // </if debug>
    // Unlit (1) and panels (3) show their colour as it is.
    if ((mode_of(i.inst) > 0.5 && mode_of(i.inst) < 1.5) || mode_of(i.inst) > 2.5) {
        // <if gather>
        return Gathered(vec4f(0.0), vec4f(0.0), vec4f(0.0));
        // </if gather>
        // <unless gather>
        return finish(vec4f(base + emissive, cover));
        // </unless gather>
    }
    // Painted (Material::painted): the sun lights it in three flat tones, lit, halftone and
    // shade, with crisp edges; its shadow is the shade tone. Light and shade fall as shapes.
    let painted = mode_of(i.inst) > 1.5;

    // <if laid>
    let sss = 0.0;
    // </if laid>
    // <unless laid>
    let sss = inst.figure.x;
    // </unless laid>
    // <if skin>
    if (sss <= 0.0) {
        discard;
    }
    // The light alone is spread, so that freckles stay sharp.
    let skin_colour = base;
    base = vec3f(1.0);
    // </if skin>
    // x the sun's visible share, y the ambient light's (both 1 unless the frame traces them).
    // <unless glass>
    var traced = rt_light(i.world_pos, n, i.clip.xy);
    // </unless glass>
    // <if glass>
    // (The traced picture is of what is behind it.)
    var traced = vec2f(rt_sun_at(i.world_pos + n * 0.01, i.clip.xy), 1.0);
    // </if glass>
    // <if limbs>
    traced.y *= limb_shade(i.world_pos, n, inst.params.z);
    // </if limbs>
    var color = vec3f(0.0);
    var sunlight = frame.sun_color.rgb;
    // <if masks>
    sunlight *= sun_mask(i.world_pos);
    // </if masks>
    // <if weather>
    sunlight *= cloud_sun(i.world_pos);
    // </if weather>
    let sunward = i.world_pos - frame.sun_dir.xyz * card_of(i.inst);
    // <if painted>
    if (frame.sun_dir.w > 0.5 && painted) {
        let l = -frame.sun_dir.xyz;
        let ndl = dot(n, l);
        let t = max(ndl, 0.0) * select(0.0, sun_shadow(sunward, n, max(ndl, 0.0), traced.x), ndl > 0.0);
        let tone = 0.5 * smoothstep(0.08, 0.12, t) + 0.42 * smoothstep(0.40, 0.44, t);
        color += base * sunlight * tone * (1.0 / PI) * 1.6;
    } else
    // </if painted>
    if (frame.sun_dir.w > 0.5) {
        let l = -frame.sun_dir.xyz;
        let ndl = dot(n, l);
        if (ndl > 0.0 || (sss > 0.0 && ndl > -0.6)) {
            var lit = brdf(n, v, l, base, metallic, rough) + scatter(n, l, base, sss);
            // <if surface>
            // Hollows too fine for the shadow map, as wide open as the occlusion map has them.
            lit *= mix(1.0, clamp(ndl + 2.0 * occlusion * occlusion - 1.0, 0.0, 1.0), made.micro);
            // </if surface>
            color += lit * sunlight * sun_shadow(sunward, n, max(ndl, 0.0), traced.x);
        }
        // <if surface>
        if (ndl < 0.0 && any(made.translucent > vec3f(0.0))) {
            // Through a thin leaf from behind. (Rays were cast from its other side.) The shadow is
            // looked up a little way out, or a leaf with two faces would shade itself.
            color += made.translucent * -ndl / PI * sunlight * sun_shadow(sunward - n * 0.04, -n, -ndl, 1.0);
        }
        // </if surface>
    }
    let slot = u32(inst.figure.y);
    var amb = frame.sky_zenith.w;
    // The share of the ambient light a figure lit by its own lights receives.
    var own_share = 1.0;
    // <if figures>
    if (slot > 0u && slot <= MAX_FIGURES) {
        // The figure's own key and rim: unshadowed painter's light that only this figure receives.
        let fg = frame.figures[slot - 1u];
        let kl = fg.key_dir.xyz;
        color += (brdf(n, v, kl, base, metallic, rough) + scatter(n, kl, base, sss)) * fg.key_color.rgb * fg.key_dir.w;
        color += brdf(n, v, fg.rim_dir.xyz, base, metallic, rough) * fg.rim_color.rgb * fg.rim_dir.w;
        own_share = fg.key_color.w;
        amb *= own_share;
    }
    // </if figures>
    // <if cast>
    let cast_here = rt_cast(i.world_pos, n, i.clip.xy);
    let before_lamps = color;
    // </if cast>
    // <if lights>
    // The point and spot lights whose range reaches this instance (`Instance::veins_shape.z`).
    var reached = u32(inst.veins_shape.z);
    while (reached != 0u) {
        let k = firstTrailingBit(reached);
        reached &= reached - 1u;
        // <if area>
        if (frame.lights[k].kind.x > 2.5) {
            color += area_light(frame.lights[k], i.world_pos, n, v, base, metallic, rough);
            continue;
        }
        // </if area>
        color += point_light(frame.lights[k], i.world_pos, n, v, base, metallic, rough);
    }
    // </if lights>
    // <if crowd>
    let cell = crowd_bucket(i.world_pos);
    let cell_end = crowd_cells[cell + 1u];
    for (var at = crowd_cells[cell]; at < cell_end; at++) {
        let k = crowd_cells[at];
        // <if area>
        if (crowd_lamps[k].kind.x > 2.5) {
            color += area_light(crowd_lamps[k], i.world_pos, n, v, base, metallic, rough);
            continue;
        }
        // </if area>
        color += point_light(crowd_lamps[k], i.world_pos, n, v, base, metallic, rough);
    }
    // </if crowd>
    // <if lamp_rays>
    color = before_lamps + (color - before_lamps) * cast_here.lamps;
    // </if lamp_rays>

    // Ambient: diffuse from the sky hemisphere, specular from the sky in the reflected direction.
    let nv = max(dot(n, v), 1e-4);
    // <unless surface>
    let f0 = mix(vec3f(0.04), base, metallic);
    // </unless surface>
    // <if surface>
    let f0 = finer_f0(mix(vec3f(made.dielectric), base, metallic), nv);
    // </if surface>
    let gz = 1.0 - nv;
    let gz2 = gz * gz;
    let fr = f0 + (max(vec3f(1.0 - rough), f0) - f0) * (gz2 * gz2 * gz);
    var hemi = ambient_light(n);
    // <if weather>
    let clear_hemi = hemi;
    hemi = clouded(hemi);
    // </if weather>
    // <unless surface>
    let r = reflect(-v, n);
    // </unless surface>
    // <if surface>
    // Brushed metal mirrors what lies across its grain, smeared along it.
    var off = n;
    if (made.stretch != 0.0) {
        let line = select(made.grain, cross(n, made.grain), made.stretch < 0.0);
        off = normalize(mix(n, normalize(cross(cross(line, v), line)), abs(made.stretch) * 0.5));
    }
    let r = reflect(-v, off);
    // </if surface>
    // Specular light: the sky blurred to this roughness. With an `ambient_color`, rough surfaces
    // lean to that ambient as their diffuse does, so a turquoise sky doesn't tint them.
    // Past where the lens blurs (`soft_far`), a surface rough enough that its reflection is at
    // least nine tenths the sky's diffuse light takes that light alone: the reflection's read
    // is left out where it would change the colour by less than a tenth, under the blur. A
    // smooth or metal surface still reads it.
    let to_hemi = rough * rough * (1.0 - frame.ambient.w);
    var spec_sky = hemi;
    if (to_hemi < 0.9 || !soft_far(i.world_pos)) {
        spec_sky = textureSampleLevel(env_cube, env_sampler, r, rough * (ENV_LEVELS - 1.0)).rgb;
        // <if weather>
        spec_sky = clouded(spec_sky);
        // </if weather>
    }
    let spec_env = mix(spec_sky, hemi, to_hemi);
    // Baked occlusion darkens only the ambient: direct light has its own shadows.
    // Traced occlusion does the same for what stands near the surface.
    var diffuse_amb = hemi * amb;
    var spec_amb = spec_env * amb;
    // <if baked>
    // <if light_map>
    var baked = vec4f(textureSampleLevel(height_tex, base_sampler, i.light_at, 0.0).rgb, 1.0);
    let live = false;
    // </if light_map>
    // <unless light_map>
    var baked = probe_light(i.world_pos, n);
    let live = frame.probe_size.w < 0.0;
    // </unless light_map>
    // <if weather>
    // (Baked under a clear sky: as much less, or more, as the sky's own light has become.
    // Lightning comes in by as much as the sky does, and not where lamps outshine it. Live light knows of
    // both by itself.)
    let bright = vec3f(0.2126, 0.7152, 0.0722);
    let was = max(dot(clear_hemi, bright), 1e-4);
    let flash = LIGHTNING * frame.cloud_shade.w;
    var let_in = dot(baked.rgb, bright) / was;
    let_in = min(let_in, 1.0) * smoothstep(3.0, 1.5, let_in);
    if (!live) {
        baked = vec4f(baked.rgb * max(dot(hemi - flash, bright), 0.0) / was + flash * let_in, baked.w);
    }
    // </if weather>
    if (baked.w > 0.0) {
        diffuse_amb = mix(diffuse_amb, baked.rgb * own_share, baked.w);
        // Where less light reaches than the open sky gives, less of the sky is mirrored too.
        let luma = vec3f(0.2126, 0.7152, 0.0722);
        let seen = clamp(dot(baked.rgb, luma) / max(dot(hemi, luma) * frame.sky_zenith.w, 1e-4), 0.0, 1.0);
        spec_amb *= mix(1.0, seen, baked.w);
    }
    // </if baked>
    // <if bounce>
    if (cast_here.bounce.w > 0.0) {
        diffuse_amb = mix(diffuse_amb, cast_here.bounce.rgb * own_share, cast_here.bounce.w);
        // (What is mirrored goes by it as it does by baked light.)
        let bright = vec3f(0.2126, 0.7152, 0.0722);
        let open = clamp(dot(cast_here.bounce.rgb, bright) / max(dot(hemi, bright) * frame.sky_zenith.w, 1e-4), 0.0, 1.0);
        spec_amb = mix(spec_amb, spec_env * amb * open, cast_here.bounce.w);
    }
    // </if bounce>
    // <if mirrors>
    let room = room_light(i.world_pos, r, rough);
    spec_amb = room.rgb * own_share + spec_amb * room.w;
    // </if mirrors>
    // <if surface>
    var mouth = 1.0;
    if (made.micro > 0.0) {
        // What a polished hollow mirrors comes from one way: out through its mouth where it is looked straight
        // into, off its own wall where it is seen from the side (Lagarde and de Rousiers' fit). `occlusion` itself
        // follows below.
        let way_out = clamp(pow(nv + occlusion, exp2(-16.0 * rough * rough - 1.0)) - 1.0 + occlusion, 0.0, 1.0);
        // (Of what a cover or water has filled there is nothing to block it.)
        mouth = mix(1.0, way_out / max(occlusion, 1e-3), made.micro * (1.0 - max(under_cover, pooled)));
        spec_amb *= mouth;
    }
    // </if surface>
    // <if skin>
    color += (1.0 - fr) * (1.0 - metallic) * diffuse_amb * occlusion * traced.y;
    let air = hazed(vec3f(1.0), i.world_pos) - hazed(vec3f(0.0), i.world_pos);
    return Gathered(vec4f(min(color, vec3f(6e4)), 1.0), vec4f(skin_colour * air, sss), vec4f(0.0));
    // </if skin>
    // <unless skin>
    // <if gather>
    var g = Gathered(vec4f(r, rough), vec4f(fr * occlusion * traced.y, 1.0), vec4f(spec_amb, 1.0));
    // <if surface>
    // (What a ray finds comes through the same mouth as what it takes the place of.)
    g.env = vec4f(spec_amb / max(mouth, 1e-3), 1.0);
    g.weight = vec4f(fr * made.keep * mouth * mix(occlusion, 1.0, under_cover * 0.7) * traced.y, 1.0);
    if (made.coat > 0.5) {
        // Under varnish, the varnish's own reflection is the sharp one.
        let cv = clamp(dot(made.coat_n, v), 1e-4, 1.0);
        let coat_way = reflect(-v, made.coat_n);
        let f = (0.04 + 0.96 * pow(1.0 - cv, 5.0)) * made.coat;
        g.way = vec4f(coat_way, made.coat_rough);
        g.weight = vec4f(vec3f(f * mix(occlusion, 1.0, under_cover * 0.7) * traced.y), 1.0);
        var behind = textureSampleLevel(env_cube, env_sampler, coat_way, made.coat_rough * (ENV_LEVELS - 1.0)).rgb;
        // <if weather>
        behind = clouded(behind);
        // </if weather>
        behind = mix(behind, hemi, made.coat_rough * made.coat_rough * (1.0 - frame.ambient.w)) * amb;
        // <if mirrors>
        let coat_sees = room_light(i.world_pos, coat_way, made.coat_rough);
        behind = coat_sees.rgb * own_share + behind * coat_sees.w;
        // </if mirrors>
        g.env = vec4f(behind, 1.0);
    }
    // </if surface>
    // The mesh of a planar mirror has a reflection of its own laid over it.
    if (i.inst - frame.mirror_count.y < frame.mirror_count.z) {
        g.weight = vec4f(0.0);
    }
    // As much of it as the air between lets through (`through_air`, the fog).
    // <if sky>
    if (frame.sky_image.w > 0.0) {
        g.weight = vec4f(g.weight.rgb * air_share(distance(i.world_pos, frame.camera_pos.xyz)), 1.0);
    }
    // </if sky>
    if (frame.ground.w > 0.0) {
        g.weight = vec4f(g.weight.rgb * exp(-frame.ground.w * fog_to(i.world_pos)), 1.0);
    }
    // <if laid>
    g.weight = vec4f(g.weight.rgb * cover, 1.0);
    // </if laid>
    return g;
    // </if gather>
    // <unless gather>
    // <unless surface>
    color += (base * (1.0 - metallic) * diffuse_amb * (1.0 - fr) + spec_amb * fr) * occlusion * traced.y;
    // </unless surface>
    // <if surface>
    // (Snow and water fill the hollows the baked occlusion darkens.)
    let open = mix(occlusion, 1.0, under_cover * 0.7) * traced.y;
    var around = base * (1.0 - metallic) * diffuse_amb * (1.0 - fr) + spec_amb * fr * made.keep;
    var from_behind = ambient_light(-n);
    // <if weather>
    from_behind = clouded(from_behind);
    // </if weather>
    around += made.translucent * from_behind * amb;
    let sheen_most = max(made.sheen.r, max(made.sheen.g, made.sheen.b));
    if (sheen_most > 0.0) {
        // How much of the light from every side cloth turns toward the eye (Estevez and Kulla's
        // lobe, by three.js's fit).
        let sr = made.sheen_rough;
        let k = select(vec2f(-8.48 * sr * sr + 14.3 * sr - 9.95, 1.97 * sr * sr - 3.27 * sr + 0.72),
            vec2f(-339.2 * sr * sr + 161.4 * sr - 25.9, 44.0 * sr * sr - 23.7 * sr + 3.26), sr < 0.25);
        let turned = exp(k.x * nv + k.y) + select(0.1 * (sr - 0.25), 0.0, sr < 0.25);
        around = around * (1.0 - 0.157 * sheen_most) + made.sheen * diffuse_amb * clamp(turned, 0.0, 1.0);
    }
    if (made.coat > 0.0) {
        let cnv = clamp(dot(made.coat_n, v), 1e-4, 1.0);
        let f = (0.04 + 0.96 * pow(1.0 - cnv, 5.0)) * made.coat;
        let coat_r = reflect(-v, made.coat_n);
        var sky_shine = textureSampleLevel(env_cube, env_sampler, coat_r, made.coat_rough * (ENV_LEVELS - 1.0)).rgb;
        // <if weather>
        sky_shine = clouded(sky_shine);
        // </if weather>
        var shine = mix(sky_shine, hemi, made.coat_rough * made.coat_rough * (1.0 - frame.ambient.w)) * amb;
        // <if mirrors>
        let coat_room = room_light(i.world_pos, coat_r, made.coat_rough);
        shine = coat_room.rgb * own_share + shine * coat_room.w;
        // </if mirrors>
        around = around * (1.0 - f) + shine * f;
    }
    color += around * open;
    // </if surface>
    color += emissive;

    color = hazed(color, i.world_pos);
    // <if glass>
    let lacquer = (0.04 + 0.96 * pow(1.0 - clamp(dot(made.coat_n, v), 1e-4, 1.0), 5.0)) * made.coat;
    let through = tint * clear * (1.0 - fr) * (1.0 - lacquer);
    // <if glass_fog>
    let air = fog_before(i.world_pos, i.clip.xy);
    color = color * air.w + air.rgb * (1.0 - through);
    // </if glass_fog>
    // <unless glass_fog>
    let air = vec4f(0.0, 0.0, 0.0, 1.0);
    // </unless glass_fog>
    // What shows through has all the haze up to it in it already, so what is before the glass counts only
    // as far as the glass hides it.
    color -= hazed(vec3f(0.0), i.world_pos) * air.w * through;
    color += behind_glass(i.world_pos, n, v, rough, glass) * through;
    return vec4f(clamp(color, vec3f(0.0), vec3f(6e4)), 1.0);
    // </if glass>
    // <unless glass>
    return finish(vec4f(color, cover));
    // </unless glass>
    // </unless gather>
    // </unless skin>
}

// ----- sky -----

struct SkyOut {
    @builtin(position) clip: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOut {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    var o: SkyOut;
    // At the far plane, so the sky can be drawn after opaque geometry and only fill what's left.
    o.clip = vec4f(xy, 1.0, 1.0);
    o.ndc = xy;
    return o;
}

// The sky's picture (bound as `base_tex`) in direction `dir`: `SkyImage::at`.
fn sky_picture(dir: vec3f) -> vec3f {
    let e = asin(clamp(dir.y, -1.0, 1.0)) / (PI * 0.5);
    let up = select(e, sign(e) * sqrt(abs(e)), frame.sky_image.x < 1.5);
    let u = atan2(dir.x, -dir.z) / (2.0 * PI) + 0.5 - frame.sky_image.y;
    // Half a texel in from the top and bottom, whose far sides would wrap or clamp.
    let c = textureSampleLevel(base_tex, base_sampler, vec2f(u, 0.5 - 0.5 * up), 0.0).rgb;
    // A photograph is kept as it was taken, and shown at its intensity.
    return select(c, min(c * frame.sky_image.z, vec3f(65000.0)), frame.sky_image.x > 1.5);
}

fn hash3(p: vec3f) -> vec3f {
    var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

// Stars, a pixel or two across at any size, from faint and many to bright and few.
fn stars(dir: vec3f) -> vec3f {
    // The face of a cube around the eye that `dir` goes through, and where.
    let a = abs(dir);
    var p = vec3f(dir.yz / a.x, sign(dir.x));
    if (a.y >= a.x && a.y >= a.z) {
        p = vec3f(dir.xz / a.y, 2.0 * sign(dir.y));
    } else if (a.z >= a.x) {
        p = vec3f(dir.xy / a.z, 3.0 * sign(dir.z));
    }
    let cells = 90.0;
    let at = p.xy * cells;
    let cell = floor(at);
    let h = hash3(vec3f(cell, p.z * 17.0) + 200.0);
    let big = hash3(vec3f(cell, p.z * 31.0) + 700.0);
    if (big.x > 0.3) {
        return vec3f(0.0);
    }
    // Never finer than a pixel, and the fainter for being drawn larger than it is.
    let wider = max(1.0, 900.0 / frame.viewport.y);
    let size = 0.0009 * cells * wider;
    let off = length(at - cell - 0.15 - 0.7 * h.xy) / size;
    let bright = (0.04 + 1.6 * pow(h.z, 14.0)) / wider;
    let tint = mix(vec3f(1.0, 0.82, 0.65), vec3f(0.7, 0.82, 1.0), big.y);
    return tint * bright * exp(-off * off);
}

@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4f {
    // Channel views sit on a plain backdrop: mid grey, or white behind a silhouette.
    let debug = u32(frame.sky_params.z);
    if (debug == 6u) {
        return vec4f(1.0);
    }
    if (debug > 0u) {
        return vec4f(0.22, 0.22, 0.24, 1.0);
    }
    let far = frame.inv_view_proj * vec4f(i.ndc, 1.0, 1.0);
    // An orthographic view looks one way everywhere: its sky is the one colour straight ahead.
    var dir = frame.camera_fwd.xyz;
    if (frame.camera_pos.w > 0.5) {
        dir = normalize(far.xyz / far.w - frame.camera_pos.xyz);
    }
    var c: vec3f;
    let disc = frame.sky_params.y;
    if (frame.sky_image.x > 0.5) {
        c = sky_picture(dir);
        // A photograph has its own sun. The atmosphere has the glow, and here gets the disc.
        if (frame.sun_dir.w > 0.5 && disc > 0.0 && frame.sky_image.x < 1.5) {
            let s = dot(dir, -frame.sun_dir.xyz);
            // A disc of 1 is about twice the real sun's half degree across.
            let away = acos(clamp(s, -1.0, 1.0)) / (0.0095 * disc);
            let edge = max(fwidth(away), 0.05);
            c += frame.sun_color.rgb * 8.0 * (1.0 - smoothstep(1.0 - edge, 1.0 + edge, away)) * smoothstep(-0.001, 0.001, dir.y);
        }
        if (frame.sky_image.z > 0.0 && frame.sky_image.x < 1.5) {
            c += stars(dir) * frame.sky_image.z * exp(-dot(c, vec3f(0.2126, 0.7152, 0.0722)) * 80.0) * smoothstep(0.0, 0.25, dir.y);
        }
    } else {
        c = sky(dir);
    }
    if (frame.sun_dir.w > 0.5 && disc > 0.0 && frame.sky_image.x < 0.5) {
        // The disc's angular size scales with `disc`; its halo fades out with small discs.
        let s = max(dot(dir, -frame.sun_dir.xyz), 0.0);
        let sharp = 1200.0 / (disc * disc);
        c += frame.sun_color.rgb * (pow(s, sharp) * 8.0 + pow(s, 12.0) * 0.08 * min(disc, 1.0));
    }
    // <if weather>
    // What a mirror shows of the weather's sky: its clouds as a flat sheet. (Over the picture itself
    // they are drawn with their depth, weather.wgsl.)
    if (frame.water.w > 0.5) {
        c = mix(c, clouded(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722)))), frame.cloud_shade.z);
        let up = frame.cloud_shade.x - frame.camera_pos.y;
        if (frame.clouds.x > 0.0 && dir.y > 0.02 && up > 0.0) {
            let far = up / dir.y;
            let over = cloud_over(frame.camera_pos.xz + dir.xz * far, frame.clouds, frame.cloud_drift);
            let sunny = frame.sun_color.rgb * frame.sun_dir.w * (0.3 * (1.0 - 0.6 * over) * (1.0 - frame.cloud_shade.z));
            let lit = clouded(ambient_light(vec3f(0.0, 1.0, 0.0))) * 0.8 + sunny;
            c = mix(c, lit, smoothstep(0.0, 0.6, over) * frame.cloud_shade.y * exp(-max(far - 9000.0, 0.0) / 12000.0));
        }
    }
    // </if weather>
    // Fog that thins with height ends somewhere, so the sky shows through it overhead.
    if (frame.ground.w > 0.0 && frame.mist.y > 0.0) {
        let eye = frame.camera_pos.xyz;
        c = mix(frame.fog_color.rgb, c, exp(-frame.ground.w * fog_to(eye + dir * 1e4)) * smoothstep(-0.02, 0.01, dir.y));
    }
    // <if weather>
    // (Past what a half float holds is infinity, which the clouds laid over it would make no number.)
    c = min(c, vec3f(6e4));
    // </if weather>
    return vec4f(c, 1.0);
}

// ----- planar reflection -----

// A see-through silhouette (`Material::silhouette`): its fill (base_color) laid over what is
// behind, shaded by how squarely each part faces the eye so the shape keeps its form, and its
// outline (veins, width in veins_shape.x) where the surface turns away. Premultiplied.
@fragment
fn fs_silhouette(i: VsOut) -> @location(0) vec4f {
    return silhouette(i);
}

// The same laid over the gathered weights (glance.rs): what it covers sends less of its reflection on.
@fragment
fn fs_silhouette_over(i: VsOut) -> @location(1) vec4f {
    return silhouette(i);
}

fn silhouette(i: VsOut) -> vec4f {
    let inst = instances[i.inst];
    let v = normalize(frame.camera_pos.xyz - i.world_pos);
    let facing = abs(dot(normalize(i.normal), v));
    let width = max(inst.veins_shape.x, 0.001);
    let edge = 1.0 - smoothstep(width * 0.55, width, facing);
    let line = inst.veins.a * edge;
    let fill = inst.base_color.a * (1.0 - line);
    let shade = mix(0.6, 1.0, facing);
    return vec4f(inst.veins.rgb * line + inst.base_color.rgb * shade * fill, line + fill);
}

// A shadow catcher (`Material::shadow_catcher`): draws nothing of its own, only the sun's shadow
// on it, as an alpha that the blend state turns into `dst * (1 - a)`. Faces turned from the sun
// are left alone: the picture under them (a splat world) already paints its own shade there.
@fragment
fn fs_catcher(i: VsOut) -> @location(0) vec4f {
    return caught_shadow(i);
}

@fragment
fn fs_catcher_over(i: VsOut) -> @location(1) vec4f {
    return caught_shadow(i);
}

fn caught_shadow(i: VsOut) -> vec4f {
    if (frame.sun_dir.w < 0.5 || frame.sky_params.z > 0.5 || dot(frame.clip_plane.xyz, i.world_pos) + frame.clip_plane.w < 0.0) {
        discard;
    }
    var n = normalize(i.normal);
    if (dot(n, frame.camera_pos.xyz - i.world_pos) < 0.0) {
        n = -n;
    }
    let l = -frame.sun_dir.xyz;
    let nl = dot(n, l);
    if (nl <= 0.0) {
        discard;
    }
    let shade = 1.0 - sun_shadow(i.world_pos, n, nl, rt_sun_only(i.world_pos, n, i.clip.xy));
    let a = shade * instances[i.inst].base_color.a * smoothstep(0.0, 0.25, nl);
    return vec4f(0.0, 0.0, 0.0, a);
}

// The reflecting surface, drawn again over its own shading: the mirrored view (bound as
// `base_tex`) sampled at this pixel, mirrored in x (the mirrored view is flipped to keep its
// winding), nudged by a slow two-wave ripple, and faded by a Fresnel term so it is strongest at
// grazing angles and lets the surface's own colour through looking down.
@fragment
fn fs_water(i: VsOut) -> @location(0) vec4f {
    var uv = i.clip.xy / frame.viewport.xy;
    uv.x = 1.0 - uv.x;
    let t = frame.water.z;
    let p = i.world_pos.xz;
    let ripple = vec2f(
        sin(p.x * 3.1 + p.y * 1.7 + t * 1.3) + 0.5 * sin(p.x * 7.3 - p.y * 5.1 + t * 2.1),
        sin(p.y * 2.9 - p.x * 1.3 + t * 1.1) + 0.5 * sin(p.y * 6.7 + p.x * 4.3 - t * 1.9),
    ) * frame.water.y * 0.006;
    let refl = textureSampleLevel(base_tex, base_sampler, clamp(uv + ripple, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
    let n = normalize(i.normal);
    let v = view_dir(i.world_pos);
    let nv = min(abs(dot(n, v)), 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
    // Painterly water: a floor of reflection even looking down, so the mirror reads at all.
    let a = frame.water.x * clamp(0.45 + fresnel, 0.0, 1.0);
    // No fog here: the mirrored view already fogged each reflection over its whole path.
    return vec4f(refl, a);
}
