// How far each pixel's surface moved on the screen since the last frame: the scene drawn once more,
// each vertex placed where it is and where it was. (Prefixed at build time with common.wgsl, and
// with its skinning and blend shapes a second time, as `was_…`, reading the last frame's bones.)

struct Motion {
    view_proj: mat4x4f, // with this frame's nudge, so the pixels are the scene's own
    now: mat4x4f,       // without it
    was: mat4x4f,       // the last frame's
    inv_now: mat4x4f,
}

@group(0) @binding(0) var<uniform> motion: Motion;
@group(0) @binding(7) var<storage, read> was_instances: array<Instance>;
@group(0) @binding(8) var<storage, read> was_joints: array<mat4x4f>;
// Where each of this frame's instances stood in the last one's; NEW for what wasn't there.
@group(0) @binding(9) var<storage, read> was_index: array<u32>;
const NEW: u32 = 0xffffffffu;

@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;

struct Moved {
    @builtin(position) clip: vec4f,
    @location(0) now: vec3f, // clip x, y and w
    @location(1) was: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) inst: u32,
    @location(4) at: vec3f,
    @location(5) normal: vec3f,
}

fn moved(idx: u32, uv: vec2f, at: vec3f, before: vec3f, normal: vec3f) -> Moved {
    var o: Moved;
    o.clip = motion.view_proj * vec4f(at, 1.0);
    o.now = (motion.now * vec4f(at, 1.0)).xyw;
    o.was = (motion.was * vec4f(before, 1.0)).xyw;
    o.uv = uv;
    o.inst = idx;
    o.at = at;
    o.normal = model_normal(instances[idx], normal);
    return o;
}

@vertex
fn vs_motion(v: VsIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> Moved {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var p = Morphed(v.pos, v.normal);
    if (inst.params.z < 0.0) {
        p = apply_morphs(u32(-inst.params.z), vid, p.pos, p.normal);
    }
    let at = model_point(inst, p.pos);
    var before = at;
    let old = was_index[idx];
    if (old != NEW) {
        let was = was_instances[old];
        var q = v.pos;
        if (was.params.z < 0.0) {
            q = was_apply_morphs(u32(-was.params.z), vid, q, v.normal).pos;
        }
        before = model_point(was, q);
    }
    return moved(idx, v.uv, at, before, p.normal);
}

@vertex
fn vs_motion_skinned(v: VsIn, s: SkinIn, @builtin(instance_index) ii: u32, @builtin(vertex_index) vid: u32) -> Moved {
    let idx = draw_indices[ii];
    let inst = instances[idx];
    var p = Morphed(v.pos, v.normal);
    var base = u32(inst.params.z);
    if (inst.params.z < 0.0) {
        let h = u32(-inst.params.z);
        base = u32(joints[h][0].x);
        p = apply_morphs(h, vid, p.pos, p.normal);
    }
    let bones = skin_matrix(s, base);
    let at = model_point(inst, (bones * vec4f(p.pos, 1.0)).xyz);
    var before = at;
    let old = was_index[idx];
    if (old != NEW) {
        let was = was_instances[old];
        var q = v.pos;
        var was_base = u32(was.params.z);
        if (was.params.z < 0.0) {
            let h = u32(-was.params.z);
            was_base = u32(was_joints[h][0].x);
            q = was_apply_morphs(h, vid, q, v.normal).pos;
        }
        before = model_point(was, (was_skin_matrix(s, was_base) * vec4f(q, 1.0)).xyz);
    }
    return moved(idx, v.uv, at, before, (bones * vec4f(p.normal, 0.0)).xyz);
}

// The way from where it was to where it is, in shares of the picture (y down).
fn shift(now: vec3f, was: vec3f) -> vec4f {
    // What was behind the camera has no place in the last frame to have come from.
    if (was.z <= 1e-5) {
        return vec4f(0.0);
    }
    return vec4f((now.xy / now.z - was.xy / was.z) * vec2f(0.5, -0.5), 0.0, 0.0);
}

@fragment
fn fs_motion(i: Moved) -> @location(0) vec4f {
    return shift(i.now, i.was);
}

// For surfaces that leave pixels out: the same ones are left out here (`fs_main` in scene.wgsl; only
// the shift a deep relief gives its cut-outs is not followed).
@fragment
fn fs_motion_cut(i: Moved) -> @location(0) vec4f {
    let inst = instances[i.inst];
    // As `fs_main` lays a finer material's maps (`Finer::place` in renderer.rs).
    let s_at = u32(inst.params.y * 0.25);
    let s1 = joints[select(0u, s_at + 1u, s_at > 0u)];
    let sides = select(0.0, s1[3].z, s_at > 0u);
    let spread = max(sides, 1e-6);
    let w = pow(abs(normalize(i.normal)), vec3f(6.0));
    var laid: Laid;
    laid.uv = i.uv;
    laid.dx = dpdx(i.uv);
    laid.dy = dpdy(i.uv);
    laid.p = i.at / spread;
    laid.pdx = dpdx(i.at) / spread;
    laid.pdy = dpdy(i.at) / spread;
    laid.side = w / (w.x + w.y + w.z);
    if (sides > 0.0) {
        laid.how = 1u;
    } else if (s_at > 0u && s1[3].w > 0.5) {
        laid.how = 2u;
    }
    let a = inst.base_color.a * laid_read(base_tex, laid).a;
    let dither = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2f(0.06711056, 0.00583715))));
    if (a < inst.params.w || dither < inst.veins_shape.y) {
        discard;
    }
    return shift(i.now, i.was);
}

struct Far {
    @builtin(position) clip: vec4f,
    @location(0) ndc: vec2f,
}

@vertex
fn vs_far(@builtin(vertex_index) vi: u32) -> Far {
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
    return Far(vec4f(xy, 1.0, 1.0), xy);
}

// The sky, which moves only as the camera turns.
@fragment
fn fs_far(i: Far) -> @location(0) vec4f {
    let far = motion.inv_now * vec4f(i.ndc, 1.0, 1.0);
    let was = motion.was * far;
    return shift(vec3f(i.ndc, 1.0), was.xyw * sign(far.w));
}
