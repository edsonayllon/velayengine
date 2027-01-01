//! What a figure does with the world around it, over whatever clip plays: feet that find the
//! ground ([`FootPlant`]) and hands that reach for things ([`Reach`]).

use crate::clip::LocalPose;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::mesh::Skeleton;
use velay_core::{Component, EntityId, World};

/// A place on something solid, and which way its surface faces there.
pub type Contact = (Vec3, Vec3);

/// What a figure can feel of the world's solid things. The standard game fills it in from its
/// physics; without it figures plant no feet and ragdolls fall through the floor.
#[derive(Clone, Copy)]
pub struct Touch {
    /// The first solid thing a ray from `origin` along the unit vector `dir` meets within `far`,
    /// other than the figure `who`. Nothing while the figure is in the air.
    pub ray: FeelRay,
    /// Where a ball that went from `from` to `at` has to be to have passed through nothing solid but
    /// the figure `who`, and which way it was pushed; `None` when it is clear.
    pub push: FeelPush,
}

/// See [`Touch::ray`]: world, who, origin, dir, far.
pub type FeelRay = fn(&World, EntityId, Vec3, Vec3, f32) -> Option<Contact>;
/// See [`Touch::push`]: world, who, from, at, radius.
pub type FeelPush = fn(&World, EntityId, Vec3, Vec3, f32) -> Option<Contact>;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Puts a character's feet on the ground that is there: up a step, down a slope, tilted to it,
/// with the hips sinking so the lower foot reaches. Clips are made for flat ground at the
/// entity's origin; this bends the legs over them. For rigs with `thigh_l`, `shin_l`, `foot_l` and
/// the same on the right (every forged humanoid), over anything with a collider.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FootPlant {
    /// How much of it is done, 0 to 1.
    pub weight: f32,
    /// The furthest above or below the entity's origin a foot looks for ground, in meters.
    pub reach: f32,
    /// How much the feet tilt to the slope they stand on, 0 to 1.
    pub tilt: f32,
    /// Seconds to get most of the way to new ground.
    pub ease_time: f32,
    /// How far each foot (left, right) is raised now, and the hips, in meters. Kept by the engine.
    #[serde(skip_serializing_if = "is_flat")]
    pub raised: [f32; 3],
    /// Which way the ground under each foot faces now, in the figure's own space. Kept by the
    /// engine.
    #[serde(skip_serializing_if = "is_up")]
    pub facing: [[f32; 3]; 2],
}

const UP: [[f32; 3]; 2] = [[0.0, 1.0, 0.0]; 2];

fn is_flat(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

fn is_up(v: &[[f32; 3]; 2]) -> bool {
    *v == UP
}

impl Component for FootPlant {
    const NAME: &'static str = "FootPlant";
}

impl Default for FootPlant {
    fn default() -> Self {
        FootPlant { weight: 1.0, reach: 0.45, tilt: 1.0, ease_time: 0.12, raised: [0.0; 3], facing: UP }
    }
}

/// Brings hands (or any limb of two bones) to places in the world, over whatever clip plays: a
/// hand on a door handle, both hands on a wheel. `{"Reach": {"limbs": {"hand_r": {"target":
/// "handle"}}}}`; clear a limb's `target` (or set its `weight` 0) and it eases back to the clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Reach {
    /// What each limb reaches for, by the name of the bone at its end (`hand_l`, `hand_r`,
    /// `foot_l`, ...).
    pub limbs: BTreeMap<String, ReachFor>,
    /// How far the back bends to bring a hand nearer to what is out of its reach, 0 (stays as the
    /// clip has it) to 1.
    pub lean: f32,
    /// How far the legs help where the back alone doesn't bring a hand there, 0 (not at all, the default) to 1: the
    /// hips go down and across over feet that stay where they are, as far as the knees allow.
    #[serde(skip_serializing_if = "is_zero")]
    pub crouch: f32,
    /// Seconds to get most of the way to a new place.
    pub ease_time: f32,
    /// Why a limb isn't reaching, if something is wrong (no such entity, no such bone).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for Reach {
    const NAME: &'static str = "Reach";
}

impl Default for Reach {
    fn default() -> Self {
        Reach { limbs: BTreeMap::new(), lean: 0.5, crouch: 0.0, ease_time: 0.25, error: None }
    }
}

/// What one limb of a [`Reach`] goes for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ReachFor {
    /// Name of the entity to reach for. Empty: nothing, unless `point` is set.
    pub target: String,
    /// A world point to reach for instead of an entity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point: Option<[f32; 3]>,
    /// Offset from the target's origin, in the target's own space.
    pub offset: [f32; 3],
    /// How much of the way is made, 0 to 1.
    pub weight: f32,
    /// How much of the way is made now. Kept by the engine.
    #[serde(skip_serializing_if = "is_zero")]
    pub shown: f32,
    /// Where it is going, in the figure's own space. Kept by the engine.
    #[serde(skip_serializing_if = "is_flat")]
    pub going: [f32; 3],
}

impl Default for ReachFor {
    fn default() -> Self {
        ReachFor { target: String::new(), point: None, offset: [0.0; 3], weight: 1.0, shown: 0.0, going: [0.0; 3] }
    }
}

/// The share of the way made in `dt` when most of it takes `time`.
pub(crate) fn ease(dt: f32, time: f32) -> f32 {
    if time <= 1e-3 { 1.0 } else { 1.0 - velay_core::exact::exp(-3.0 * dt / time) }
}

pub(crate) fn find(skel: &Skeleton, name: &str) -> Option<usize> {
    skel.bones.iter().position(|b| b.name == name)
}

pub(crate) fn turned(m: &Mat4) -> Quat {
    m.to_scale_rotation_translation().1
}

/// Turns bone `i` by `turn`, given in the figure's space. `model` is brought up to date.
pub(crate) fn turn_bone(pose: &mut LocalPose, skel: &Skeleton, model: &mut Vec<Mat4>, i: usize, turn: Quat) {
    let parent = skel.bones[i].parent.map_or(Quat::IDENTITY, |p| turned(&model[p as usize]));
    pose.rotations[i] = (parent.inverse() * turn * parent * pose.rotations[i]).normalize();
    *model = pose.model_matrices(skel);
}

/// Bends the two bones above `end` so it comes to `goal` (in the figure's space), or as near as
/// they reach. The joint between bends the way it is bent already; `hint` says which way when the
/// limb is straight.
pub(crate) fn bend_to(
    pose: &mut LocalPose,
    skel: &Skeleton,
    model: &mut Vec<Mat4>,
    end: usize,
    goal: Vec3,
    hint: Vec3,
) -> bool {
    let Some(mid) = skel.bones[end].parent.map(|p| p as usize) else { return false };
    let Some(root) = skel.bones[mid].parent.map(|p| p as usize) else { return false };
    let at = |m: &[Mat4], i: usize| m[i].w_axis.truncate();
    let (a, b, c) = (at(model, root), at(model, mid), at(model, end));
    let (upper, lower) = ((b - a).length(), (c - b).length());
    if upper < 1e-5 || lower < 1e-5 {
        return false;
    }
    let way = goal - a;
    let far = way.length().clamp((upper - lower).abs() + 1e-4, (upper + lower) * 0.9995);
    let way = way.normalize_or((c - a).normalize_or(Vec3::NEG_Y));
    // Which way the joint sticks out from the line the limb will lie along.
    let out = |v: Vec3, along: Vec3| v - along * v.dot(along);
    let now = (c - a).normalize_or(way);
    let bent = out(b - a, now);
    let bent = if bent.length() > 0.02 * upper { Quat::from_rotation_arc(now, way) * bent } else { hint };
    let bent = out(bent, way).normalize_or(way.any_orthonormal_vector());
    let along = (upper * upper - lower * lower + far * far) / (2.0 * far);
    let off = (upper * upper - along * along).max(0.0).sqrt();
    let joint = a + way * along + bent * off;
    turn_bone(pose, skel, model, root, arc(b - a, joint - a));
    let (b, c) = (at(model, mid), at(model, end));
    turn_bone(pose, skel, model, mid, arc(c - b, a + way * far - b));
    true
}

/// The shortest turn from one direction to another.
pub(crate) fn arc(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(a), Some(b)) => Quat::from_rotation_arc(a, b),
        _ => Quat::IDENTITY,
    }
}

impl FootPlant {
    /// Moves the legs of `pose` onto the ground. `own` places the figure in the world.
    pub(crate) fn plant(
        &mut self,
        pose: &mut LocalPose,
        skel: &Skeleton,
        own: Mat4,
        ray: impl Fn(Vec3, Vec3, f32) -> Option<Contact>,
        dt: f32,
    ) {
        let feet = ["foot_l", "foot_r"].map(|n| find(skel, n));
        let [Some(l), Some(r)] = feet else { return };
        let (Some(hips), feet) = (skel.bones.iter().position(|b| b.parent.is_none()), [l, r]) else { return };
        let mut model = pose.model_matrices(skel);
        let ankle = feet.map(|f| model[f].w_axis.truncate());
        let weight = self.weight.clamp(0.0, 1.0);
        let back = own.inverse();
        let up = own.transform_vector3(Vec3::Y);
        // The figure may be larger or smaller than it was made.
        let size = up.length().max(1e-6);
        let (up, reach) = (up / size, self.reach.max(0.0));
        let ground = ankle.map(|a| {
            let over = own.transform_point3(a.with_y(0.0)) + up * reach;
            let (at, faces) = ray(over, -up, reach * 2.0)?;
            // A wall's face is no ground.
            (faces.dot(up) > 0.35)
                .then(|| (back.transform_point3(at).y, back.transform_vector3(faces).normalize_or(Vec3::Y)))
        });
        // With no ground under either foot the figure is in the air, and hangs as the clip has it. A
        // single foot over an edge rests at the height of the other.
        let known = ground[0].or(ground[1]).map(|g| (g.0, Vec3::Y));
        let k = ease(dt, self.ease_time);
        for (i, under) in ground.iter().enumerate() {
            let (h, faces) = under.or(known).unwrap_or((0.0, Vec3::Y));
            self.raised[i] += (h * weight - self.raised[i]) * k;
            let was = Vec3::from_array(self.facing[i]);
            self.facing[i] = was.lerp(faces, k).normalize_or(Vec3::Y).to_array();
        }
        // The hips go down with the lower foot; the higher one bends its knee.
        let sink = self.raised[0].min(self.raised[1]).min(0.0);
        self.raised[2] += (sink - self.raised[2]) * k;
        for v in &mut self.raised {
            if v.abs() < 1e-5 {
                *v = 0.0;
            }
        }
        for f in &mut self.facing {
            if Vec3::from_array(*f).y > 1.0 - 1e-6 {
                *f = UP[0];
            }
        }
        if self.raised == [0.0; 3] && self.facing == UP {
            return;
        }
        let lift = match skel.bones[hips].parent {
            Some(_) => Vec3::ZERO,
            None => Vec3::Y * self.raised[2],
        };
        pose.translations[hips] += lift;
        model = pose.model_matrices(skel);
        for i in 0..2 {
            let foot = turned(&model[feet[i]]);
            bend_to(pose, skel, &mut model, feet[i], ankle[i] + Vec3::Y * self.raised[i], Vec3::NEG_Z);
            // The foot keeps the clip's own angle to the ground; one swinging high above it, less.
            let rest = skel_height(skel, feet[i]);
            let down = 1.0 - ((ankle[i].y - rest) / 0.15).clamp(0.0, 1.0);
            let tilt = Quat::IDENTITY.slerp(
                Quat::from_rotation_arc(Vec3::Y, Vec3::from_array(self.facing[i])),
                down * weight * self.tilt.clamp(0.0, 1.0),
            );
            let now = turned(&model[feet[i]]);
            turn_bone(pose, skel, &mut model, feet[i], tilt * foot * now.inverse());
        }
    }
}

/// How high a bone is in the rest pose.
fn skel_height(skel: &Skeleton, i: usize) -> f32 {
    Mat4::from_cols_array(&skel.bones[i].inverse_bind).inverse().w_axis.y
}

impl Reach {
    /// Brings the limbs of `pose` to `goals`: for each name, where it goes in the figure's space
    /// (`None`: nowhere) or why it can't.
    pub(crate) fn reach(
        &mut self,
        pose: &mut LocalPose,
        skel: &Skeleton,
        goals: &BTreeMap<String, Result<Option<Vec3>, String>>,
        dt: f32,
    ) {
        self.error = None;
        let k = ease(dt, self.ease_time);
        let mut hands: Vec<(usize, Vec3, f32)> = Vec::new();
        for (name, limb) in &mut self.limbs {
            let goal = match goals.get(name) {
                Some(Ok(g)) => *g,
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    None
                }
                None => None,
            };
            let Some(end) = find(skel, name) else {
                self.error = Some(format!("this rig has no bone {name:?} to reach with"));
                continue;
            };
            let want = if goal.is_some() { limb.weight.clamp(0.0, 1.0) } else { 0.0 };
            if let Some(g) = goal {
                // From one thing to the next the hand travels; from rest it goes straight there.
                let from = if limb.shown < 1e-3 { g } else { Vec3::from_array(limb.going) };
                limb.going = from.lerp(g, k).to_array();
            }
            limb.shown += (want - limb.shown) * k;
            if want == 0.0 && limb.shown < 1e-3 {
                (limb.shown, limb.going) = (0.0, [0.0; 3]);
                continue;
            }
            if name.starts_with("hand") {
                hands.push((end, Vec3::from_array(limb.going), limb.shown));
            }
        }
        let crouch = if self.crouch.is_finite() { self.crouch.clamp(0.0, 1.0) } else { 0.0 };
        if crouch > 0.0 && !hands.is_empty() {
            self::crouch(pose, skel, &hands, self.lean.clamp(0.0, 1.0), crouch);
        }
        for (name, limb) in &self.limbs {
            let Some(end) = find(skel, name).filter(|_| limb.shown > 0.0) else { continue };
            let mut model = pose.model_matrices(skel);
            let hand = turned(&model[end]);
            let at = model[end].w_axis.truncate().lerp(Vec3::from_array(limb.going), limb.shown);
            if name.starts_with("hand") {
                lean(pose, skel, &mut model, end, at, self.lean.clamp(0.0, 1.0) * limb.shown);
            }
            // Elbows point back and down, knees forward.
            let hint = if name.starts_with("hand") { Vec3::new(0.0, -0.5, 1.0) } else { Vec3::NEG_Z };
            if !bend_to(pose, skel, &mut model, end, at, hint) {
                self.error = Some(format!("{name:?} has no two bones above it to bend"));
                continue;
            }
            // The hand itself keeps the direction the clip gave it.
            let now = turned(&model[end]);
            turn_bone(pose, skel, &mut model, end, hand * now.inverse());
        }
    }
}

/// Takes the hips nearer to what the `hands` (each bone with its place and how much of the way it makes) can't reach
/// by leaning, over feet that stay where they are.
fn crouch(pose: &mut LocalPose, skel: &Skeleton, hands: &[(usize, Vec3, f32)], back: f32, share: f32) {
    let up = |i: usize| skel.bones[i].parent.map(|p| p as usize);
    let place = |m: &[Mat4], i: usize| m[i].w_axis.truncate();
    let Some(hips) = skel.bones.iter().position(|b| b.parent.is_none()) else { return };
    let mut model = pose.model_matrices(skel);
    // Each leg: its foot, and the joint it hangs from.
    let legs: Vec<(usize, usize, f32)> = ["foot_l", "foot_r"]
        .iter()
        .filter_map(|n| {
            let foot = find(skel, n)?;
            let knee = up(foot)?;
            let top = up(knee)?;
            let long =
                place(&model, foot).distance(place(&model, knee)) + place(&model, knee).distance(place(&model, top));
            Some((foot, top, long))
        })
        .collect();
    let Some(long) = legs.iter().map(|l| l.2).min_by(f32::total_cmp).filter(|l| *l > 1e-4) else { return };
    let feet: Vec<(Vec3, Quat)> = legs.iter().map(|l| (place(&model, l.0), turned(&model[l.0]))).collect();
    let tops: Vec<Vec3> = legs.iter().map(|l| place(&model, l.1)).collect();
    let mut shift = Vec3::ZERO;
    for _ in 0..4 {
        // What the back leaves over, tried on a copy.
        let mut tried = pose.clone();
        tried.translations[hips] += shift;
        let mut m = tried.model_matrices(skel);
        let mut left = Vec3::ZERO;
        for &(end, going, shown) in hands {
            let Some((low, top)) = up(end).and_then(|m| Some((m, up(m)?))) else { continue };
            let at = place(&model, end).lerp(going, shown);
            lean(&mut tried, skel, &mut m, end, at, back * shown);
            let arm = place(&m, end).distance(place(&m, low)) + place(&m, low).distance(place(&m, top));
            let way = at - place(&m, top);
            left += way.normalize_or_zero() * (way.length() - arm * 0.98).max(0.0) / hands.len() as f32;
        }
        if left.length() < 1e-4 {
            break;
        }
        shift += left;
        // Not so far to a side that it would fall over, nor lower than a squat.
        let side = (shift * Vec3::new(1.0, 0.0, 1.0)).clamp_length_max(long * 0.35);
        shift = side.with_y(shift.y.clamp(-long * 0.7, long * 0.05));
        // And only as far as both feet stay down.
        for (top, ((foot, _), leg)) in tops.iter().zip(feet.iter().zip(&legs)) {
            let hangs = *top + shift - *foot;
            let most = leg.2 * 0.998;
            if hangs.length() > most.max(top.distance(*foot)) {
                shift = *foot + hangs.normalize_or_zero() * most - *top;
            }
        }
    }
    shift *= share;
    if shift == Vec3::ZERO {
        return;
    }
    pose.translations[hips] += shift;
    model = pose.model_matrices(skel);
    for ((foot, ..), (at, faced)) in legs.into_iter().zip(feet) {
        bend_to(pose, skel, &mut model, foot, at, Vec3::NEG_Z);
        let now = turned(&model[foot]);
        turn_bone(pose, skel, &mut model, foot, faced * now.inverse());
    }
}

/// Bends the back toward `at` by as much as the arm that ends at `end` is too short.
fn lean(pose: &mut LocalPose, skel: &Skeleton, model: &mut Vec<Mat4>, end: usize, at: Vec3, share: f32) {
    let up = |i: usize| skel.bones[i].parent.map(|p| p as usize);
    let Some((low, top)) = up(end).and_then(|m| Some((m, up(m)?))) else { return };
    let place = |m: &[Mat4], i: usize| m[i].w_axis.truncate();
    let arm = (place(model, end) - place(model, low)).length() + (place(model, low) - place(model, top)).length();
    for name in ["spine", "chest"] {
        let Some(b) = find(skel, name) else { continue };
        let shoulder = place(model, top);
        let short = shoulder.distance(at) - arm * 0.98;
        if short <= 0.0 || share <= 0.0 {
            return;
        }
        let from = place(model, b);
        let to = shoulder + (at - shoulder).normalize_or_zero() * short;
        let turn = arc(shoulder - from, to - from);
        // No back bends further than this at one joint.
        let (axis, angle) = turn.to_axis_angle();
        let angle = (angle * share).min(0.5);
        turn_bone(pose, skel, model, b, Quat::from_axis_angle(axis, angle));
    }
}
