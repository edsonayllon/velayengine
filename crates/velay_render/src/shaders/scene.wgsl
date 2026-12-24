// Forward PBR: GGX specular, Lambert diffuse, one sun with cascaded shadows, up to 16 point/spot
// lights, a sky-gradient ambient, and exponential fog. Output is linear HDR.
// (Prefixed with common.wgsl at build time.)

const PI: f32 = 3.14159265;
const MAX_LIGHTS: u32 = 24u;
const LAMP_FACES: u32 = 24u;

struct Light {
    pos_range: vec4f,       // xyz position, w range
    color_intensity: vec4f, // rgb color, w intensity
    dir_cos: vec4f,         // xyz direction the spot points, w cos(cone half-angle)
    // x: 1 point, 2 spot, 3 rectangle; y its first shadow map + 1 (0 = casts none; a point light has six, for
    // +X -X +Y -Y +Z -Z); z the width of a shadow texel a metre from the light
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
                           // is shaded the cheap way (`soft_far`); 0 = shade everything fully
    lights: array<Light, MAX_LIGHTS>,
    figures: array<Figure, MAX_FIGURES>,
    probe_min: vec4f,  // xyz the first light probe's place, w how strong they are (0 = none)
    probe_size: vec4f, // xyz the box the probes stand in, w metres between them
    mist: vec4f,       // x the height the fog lies up to, y the metres it thins over (0 = even fog)
    // A sky that is a picture: x 1 the atmosphere's, 2 a photograph (0 = the colours above), y how
    // far it is turned, z how bright the stars are, w how strongly distance fades into it
    sky_image: vec4f,
    sky_sh: array<vec4f, 9>, // its light on a surface facing each way (sky_image.rs)
    sun_cookie: vec4f, // x its layer of `light_masks` + 1 (0 = none), y metres a repeat, zw its drift
    lamp_vp: array<mat4x4f, LAMP_FACES>, // each lamp shadow map's view and projection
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
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;   // tangent space, linear
@group(1) @binding(3) var orm_tex: texture_2d<f32>;      // R occlusion, G roughness, B metallic
@group(1) @binding(4) var emissive_tex: texture_2d<f32>; // sRGB, times the emissive factor

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) inst: u32,
    @location(4) tangent: vec4f,
}

fn vs_out(idx: u32, wp: vec3f, n: vec3f, uv: vec2f, t: vec4f) -> VsOut {
    var o: VsOut;
    o.clip = frame.view_proj * vec4f(wp, 1.0);
    o.world_pos = wp;
    o.normal = n;
    o.uv = uv;
    o.inst = idx;
    o.tangent = t;
    return o;
}

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> VsOut {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    if (inst.params.z < 0.0) {
        let m = apply_morphs(u32(-inst.params.z), vid, v.pos, v.normal);
        return vs_out(idx, model_point(inst, m.pos), model_normal(inst, m.normal), v.uv, model_tangent(inst, v.tangent));
    }
    return vs_out(idx, model_point(inst, v.pos), model_normal(inst, v.normal), v.uv, model_tangent(inst, v.tangent));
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
        let m = apply_morphs(h, vid, pos, normal);
        pos = m.pos;
        normal = m.normal;
    }
    let sm = skin_matrix(s, base);
    let p = (sm * vec4f(pos, 1.0)).xyz;
    let n = (sm * vec4f(normal, 0.0)).xyz;
    let t = vec4f((sm * vec4f(v.tangent.xyz, 0.0)).xyz, v.tangent.w);
    return vs_out(idx, model_point(inst, p), model_normal(inst, n), v.uv, model_tangent(inst, t));
}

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

// `color` seen from the eye through the air between: what is far away pales into the sky behind it.
fn through_air(color: vec3f, world_pos: vec3f) -> vec3f {
    let way = world_pos - frame.camera_pos.xyz;
    let len = length(way);
    // Air and haze a metre at sea level, as `Air` in velay_core has them.
    let seen = exp(-vec3f(1.02e-5, 1.8e-5, 3.75e-5) * len * frame.sky_image.w);
    let dir = way / max(len, 1e-4);
    // The sky low in that direction, softly.
    let behind = normalize(vec3f(dir.x, max(dir.y, 0.03), dir.z));
    let air = textureSampleLevel(env_cube, env_sampler, behind, 1.0).rgb;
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

// <if probes>
// The baked light a surface facing `n` receives, and in w how much of it to use: 1 in the box,
// fading to 0 over the space between two probes past its sides.
fn probe_light(world_pos: vec3f, n: vec3f) -> vec4f {
    let gap = frame.probe_size.w;
    let past = max(frame.probe_min.xyz - world_pos, world_pos - frame.probe_min.xyz - frame.probe_size.xyz);
    let share = 1.0 - clamp(max(past.x, max(past.y, past.z)) / gap, 0.0, 1.0);
    if (share <= 0.0) {
        return vec4f(0.0);
    }
    // Read a little way off the surface, so a wall takes the light of its own side.
    let p = world_pos + n * gap * 0.35;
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

fn brdf(n: vec3f, v: vec3f, l: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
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
}

// What a point or spot light adds to a surface at `world_pos`: nothing beyond its range.
fn point_light(lt: Light, world_pos: vec3f, n: vec3f, v: vec3f, base: vec3f, metallic: f32, rough: f32) -> vec3f {
    let to_l = lt.pos_range.xyz - world_pos;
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
    let spec = (f0 * b.x + (1.0 - f0) * b.y) * lobe_share(lobe, c0, c1, c2, c3);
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
    return pcf(uv, ndc.z, c);
}

// The sun's shadow at a point: the shadow maps times the traced share (`traced`: `rt_light().x`,
// 1 where the frame doesn't trace). When shadows are traced the maps hold only what rays can't
// hit: skinned, morphing and cut-out casters.
fn sun_shadow(world_pos: vec3f, n: vec3f, nl: f32, traced: f32) -> f32 {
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
fn debug_channel(mode: u32, base: vec3f, n: vec3f, rough: f32, metallic: f32, occlusion: f32, curv: f32) -> vec4f {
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
    return c;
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

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4f {
    // This shader is built in several variants (`scene_variant` in renderer.rs): a block between
    // `<if name>` marks is left out of a variant that has no use for it, and one between
    // `<unless name>` marks stands in for it there. Code that is there but never run still costs
    // a GPU time on every pixel (it works out both sides of an `if`), so a frame is drawn with
    // the variant that holds only what it uses.
    //
    // Every map is read up front, in uniform control flow (sampling needs screen derivatives).
    var tex = textureSample(base_tex, base_sampler, i.uv);
    // A world-space UI panel (`params.y` 3) is read sharper than a mipmapped surface: text is
    // shrunk 2 to 4 times on its way to an XR eye, and a trilinear tap there reads a level or two
    // down, where thin strokes have already been averaged into grey.
    let uv_dx = dpdx(i.uv);
    let uv_dy = dpdy(i.uv);
    if (instances[i.inst].params.y > 2.5) {
        tex = panel_sample(i.uv, uv_dx, uv_dy, instances[i.inst].params.z);
    }
    // <if maps>
    let emissive_tex_c = textureSample(emissive_tex, base_sampler, i.uv).rgb;
    // Per pixel: glTF ORM times the material factors.
    let orm = textureSample(orm_tex, base_sampler, i.uv).rgb;
    let nmap = textureSample(normal_tex, base_sampler, i.uv).xyz * 2.0 - 1.0;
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
    // </if maps>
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

    let albedo = inst.base_color * tex;
    // <if cut>
    // Left out of the variants that draw surfaces which never leave a pixel out: a fragment
    // shader that can discard makes a tile-based GPU shade surfaces that end up hidden.
    //
    // Below full opacity the surface is an even stipple: each pixel is kept or left out by a
    // fixed screen pattern, and multisampling blends the result.
    let left_out = inst.veins_shape.y;
    if (left_out > 0.0) {
        let dither = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2f(0.06711056, 0.00583715))));
        if (dither < left_out) {
            discard;
        }
    }
    if (albedo.a < inst.params.w || dot(frame.clip_plane.xyz, i.world_pos) + frame.clip_plane.w < 0.0) {
        discard;
    }
    // </if cut>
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
    let metallic = inst.emissive_metallic.w * orm.b;
    let rough = clamp(inst.params.x * orm.g, 0.03, 1.0);
    // <if debug>
    if (debug > 0u) {
        return debug_channel(debug, base, n, rough, metallic, occlusion, curv);
    }
    // </if debug>
    // Unlit (1) and panels (3) show their colour as it is.
    if ((inst.params.y > 0.5 && inst.params.y < 1.5) || inst.params.y > 2.5) {
        return finish(vec4f(base + emissive, 1.0));
    }
    // Painted (Material::painted): the sun lights it in three flat tones, lit, halftone and
    // shade, with crisp edges; its shadow is the shade tone. Light and shade fall as shapes.
    let painted = inst.params.y > 1.5;

    let sss = inst.figure.x;
    // x the sun's visible share, y the ambient light's (both 1 unless the frame traces them).
    let traced = rt_light(i.world_pos, n, i.clip.xy);
    var color = vec3f(0.0);
    var sunlight = frame.sun_color.rgb;
    // <if masks>
    sunlight *= sun_mask(i.world_pos);
    // </if masks>
    // <if painted>
    if (frame.sun_dir.w > 0.5 && painted) {
        let l = -frame.sun_dir.xyz;
        let ndl = dot(n, l);
        let t = max(ndl, 0.0) * select(0.0, sun_shadow(i.world_pos, n, max(ndl, 0.0), traced.x), ndl > 0.0);
        let tone = 0.5 * smoothstep(0.08, 0.12, t) + 0.42 * smoothstep(0.40, 0.44, t);
        color += base * sunlight * tone * (1.0 / PI) * 1.6;
    } else
    // </if painted>
    if (frame.sun_dir.w > 0.5) {
        let l = -frame.sun_dir.xyz;
        let ndl = dot(n, l);
        if (ndl > 0.0 || (sss > 0.0 && ndl > -0.6)) {
            let lit = brdf(n, v, l, base, metallic, rough) + scatter(n, l, base, sss);
            color += lit * sunlight * sun_shadow(i.world_pos, n, max(ndl, 0.0), traced.x);
        }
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

    // Ambient: diffuse from the sky hemisphere, specular from the sky in the reflected direction.
    let f0 = mix(vec3f(0.04), base, metallic);
    let nv = max(dot(n, v), 1e-4);
    let gz = 1.0 - nv;
    let gz2 = gz * gz;
    let fr = f0 + (max(vec3f(1.0 - rough), f0) - f0) * (gz2 * gz2 * gz);
    let hemi = ambient_light(n);
    let r = reflect(-v, n);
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
    }
    let spec_env = mix(spec_sky, hemi, to_hemi);
    // Baked occlusion darkens only the ambient: direct light has its own shadows.
    // Traced occlusion does the same for what stands near the surface.
    var diffuse_amb = hemi * amb;
    var spec_amb = spec_env * amb;
    // <if probes>
    let baked = probe_light(i.world_pos, n);
    if (baked.w > 0.0) {
        diffuse_amb = mix(diffuse_amb, baked.rgb * own_share, baked.w);
        // Where less light reaches than the open sky gives, less of the sky is mirrored too.
        let luma = vec3f(0.2126, 0.7152, 0.0722);
        let seen = clamp(dot(baked.rgb, luma) / max(dot(hemi, luma) * frame.sky_zenith.w, 1e-4), 0.0, 1.0);
        spec_amb *= mix(1.0, seen, baked.w);
    }
    // </if probes>
    color += (base * (1.0 - metallic) * diffuse_amb * (1.0 - fr) + spec_amb * fr) * occlusion * traced.y;
    color += emissive;

    // <if sky>
    if (frame.sky_image.w > 0.0) {
        color = through_air(color, i.world_pos);
    }
    // </if sky>
    let fog = frame.ground.w;
    if (fog > 0.0) {
        color = mix(frame.fog_color.rgb, color, exp(-fog * fog_to(i.world_pos)));
    }
    return finish(vec4f(color, 1.0));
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
    return textureSampleLevel(base_tex, base_sampler, vec2f(u, 0.5 - 0.5 * up), 0.0).rgb;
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
        if (frame.sky_image.z > 0.0) {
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
    // Fog that thins with height ends somewhere, so the sky shows through it overhead.
    if (frame.ground.w > 0.0 && frame.mist.y > 0.0) {
        let eye = frame.camera_pos.xyz;
        c = mix(frame.fog_color.rgb, c, exp(-frame.ground.w * fog_to(eye + dir * 1e4)) * smoothstep(-0.02, 0.01, dir.y));
    }
    return vec4f(c, 1.0);
}

// ----- planar reflection -----

// A see-through silhouette (`Material::silhouette`): its fill (base_color) laid over what is
// behind, shaded by how squarely each part faces the eye so the shape keeps its form, and its
// outline (veins, width in veins_shape.x) where the surface turns away. Premultiplied.
@fragment
fn fs_silhouette(i: VsOut) -> @location(0) vec4f {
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
    let nv = abs(dot(n, v));
    let fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
    // Painterly water: a floor of reflection even looking down, so the mirror reads at all.
    let a = frame.water.x * clamp(0.45 + fresnel, 0.0, 1.0);
    // No fog here: the mirrored view already fogged each reflection over its whole path.
    return vec4f(refl, a);
}
