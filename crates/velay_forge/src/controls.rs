//! A rig worked by hand ([`BoneControls`]): any bone turned, moved, aimed or made to follow another, over whatever plays.

use crate::clip::LocalPose;
use crate::limbs::{ease, find, turn_bone, turned};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::mesh::Skeleton;
use velay_core::{Component, EntityId, World};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_still(v: &[f32; 4]) -> bool {
    *v == [0.0; 4] || *v == [0.0, 0.0, 0.0, 1.0]
}

/// Moves single bones over whatever the figure plays: a tail that points, a turret that aims, a jaw that drops, twist
/// bones that share a forearm's turn, a pose keyed by hand. `{"BoneControls": {"controls": [{"bone": "head", "turn_deg":
/// [0, 30, 0]}]}}`. They are worked in order, each on top of the ones before, and before `HeadLook`, `Reach` and
/// `FootPlant`, so hands still find their places.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BoneControls {
    pub controls: Vec<BoneControl>,
    /// Why one isn't doing anything, if something is wrong (no such bone, no such entity).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for BoneControls {
    const NAME: &'static str = "BoneControls";
}

/// One bone of [`BoneControls`]. What it follows comes first, then where it aims, then its own turn and move.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BoneControl {
    /// The bone it moves, with everything below it.
    pub bone: String,
    /// Degrees it is turned about the figure's own axes (x its right, y up, z its back), on top of the clip.
    pub turn_deg: [f32; 3],
    /// Metres it is moved along them.
    #[serde(rename = "move")]
    pub shift: [f32; 3],
    /// Points the bone at something.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aim: Option<Aim>,
    /// Another bone whose own turn, away from how it rests, this one takes over by `share`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub follow: String,
    /// How much of the turn of `follow` it takes: 0.5 half of it, -1 the opposite.
    pub share: f32,
    /// How much of all this shows, 0 to 1.
    pub weight: f32,
    /// Seconds to get most of the way to a new `weight` or `aim`.
    pub ease_time: f32,
    /// How much shows now, and how it is turned to aim. Kept by the engine.
    #[serde(skip_serializing_if = "is_zero")]
    pub shown: f32,
    #[serde(skip_serializing_if = "is_still")]
    pub aimed: [f32; 4],
}

impl Default for BoneControl {
    fn default() -> Self {
        BoneControl {
            bone: String::new(),
            turn_deg: [0.0; 3],
            shift: [0.0; 3],
            aim: None,
            follow: String::new(),
            share: 1.0,
            weight: 1.0,
            ease_time: 0.15,
            shown: 0.0,
            aimed: [0.0; 4],
        }
    }
}

/// What a [`BoneControl`] points at.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Aim {
    /// Name of the entity to point at. Empty: `point`.
    pub target: String,
    /// Where: a place in the world, or with a `target` an offset from it in its own space.
    pub point: [f32; 3],
    /// Which way of the figure's, as it rests, is brought to point there: ahead by default.
    pub axis: [f32; 3],
    /// The furthest it turns from how the clip has it, in degrees.
    pub max_deg: f32,
}

impl Default for Aim {
    fn default() -> Self {
        Aim { target: String::new(), point: [0.0; 3], axis: [0.0, 0.0, -1.0], max_deg: 90.0 }
    }
}

/// Where the aims of each figure's controls are, in its own space.
pub(crate) type Aims = std::collections::BTreeMap<EntityId, Vec<Result<Option<Vec3>, String>>>;

/// Looks up where every control aims, before anything is posed.
pub(crate) fn aims(world: &World) -> Aims {
    let of = |c: &BoneControl| {
        let Some(aim) = &c.aim else { return Ok(None) };
        let point = Vec3::from_array(aim.point);
        if aim.target.is_empty() {
            return Ok(Some(point));
        }
        let e = world.find(&aim.target).ok_or_else(|| format!("no entity {:?} to aim at", aim.target))?;
        if !world.has::<velay_core::Transform>(e) {
            return Err(format!("{:?} has no Transform to aim at", aim.target));
        }
        Ok(Some(velay_core::global_transform(world, e).transform_point3(point)))
    };
    (world.view::<BoneControls>().iter())
        .map(|(e, b)| {
            let back = velay_core::global_transform(world, e).inverse();
            let own = |p: Vec3| Some(back.transform_point3(p)).filter(|p| p.is_finite());
            (e, b.controls.iter().map(|c| of(c).map(|p| p.and_then(own))).collect())
        })
        .collect()
}

/// How bone `i` is turned from how it rests, in the figure's space.
fn from_rest(model: &[Mat4], rest: &[Mat4], i: usize) -> Quat {
    turned(&model[i]) * turned(&rest[i]).inverse()
}

impl BoneControls {
    /// Works every control over `pose`.
    pub(crate) fn work(
        &mut self,
        pose: &mut LocalPose,
        skel: &Skeleton,
        aims: &[Result<Option<Vec3>, String>],
        dt: f32,
    ) {
        self.error = None;
        let rest = LocalPose::rest(skel);
        let rests = rest.model_matrices(skel);
        let mut model = pose.model_matrices(skel);
        for (k, c) in self.controls.iter_mut().enumerate() {
            if c.bone.is_empty() {
                continue;
            }
            let named = |n: &str| {
                find(skel, n).ok_or_else(|| {
                    let all: Vec<_> = skel.bones.iter().map(|b| b.name.as_str()).collect();
                    format!("no bone {n:?}; this rig has {all:?}")
                })
            };
            let from = if c.follow.is_empty() { Ok(None) } else { named(&c.follow).map(Some) };
            let (i, from) = match named(&c.bone).and_then(|i| Ok((i, from?))) {
                Ok(x) => x,
                Err(e) => {
                    self.error = Some(e);
                    continue;
                }
            };
            let goal = match aims.get(k) {
                Some(Ok(p)) => *p,
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    None
                }
                None => None,
            };
            let want = if c.weight.is_finite() { c.weight.clamp(0.0, 1.0) } else { 0.0 };
            c.shown += (want - c.shown) * ease(dt, c.ease_time);
            if (want - c.shown).abs() < 1e-4 {
                c.shown = want;
            }
            let shown = c.shown;
            let part = |q: Quat| {
                let q = if q.w < 0.0 { -q } else { q };
                Quat::IDENTITY.slerp(q, shown).normalize()
            };
            if let Some(f) = from {
                // Turned as that one is in its own place, which is what a twist or a wag is.
                let own = pose.rotations[f] * rest.rotations[f].inverse();
                let own = if own.w < 0.0 { -own } else { own };
                let share = if c.share.is_finite() { c.share.clamp(-4.0, 4.0) } else { 0.0 };
                let (axis, angle) = own.to_axis_angle();
                pose.rotations[i] = (part(Quat::from_axis_angle(axis, angle * share)) * pose.rotations[i]).normalize();
                model = pose.model_matrices(skel);
            }
            let to = c.aim.as_ref().map_or(Quat::IDENTITY, |aim| {
                let at = model[i].w_axis.truncate();
                let way = goal.map_or(Vec3::ZERO, |g| (g - at).normalize_or_zero());
                let is = from_rest(&model, &rests, i) * Vec3::from_array(aim.axis).normalize_or(Vec3::NEG_Z);
                if way == Vec3::ZERO || !is.is_finite() {
                    return Quat::IDENTITY;
                }
                let turn = Quat::from_rotation_arc(is, way);
                let (axis, angle) = turn.to_axis_angle();
                Quat::from_axis_angle(axis, angle.min(aim.max_deg.clamp(0.0, 180.0).to_radians()))
            });
            let had = Quat::from_array(c.aimed);
            let had = if had.length_squared() > 0.5 { had.normalize() } else { Quat::IDENTITY };
            let to = if had.dot(to) < 0.0 { -to } else { to };
            let now = if had.angle_between(to) < 1e-4 { to } else { had.slerp(to, ease(dt, c.ease_time)).normalize() };
            c.aimed = now.to_array();
            let [x, y, z] = c.turn_deg.map(|d| if d.is_finite() { d.to_radians() } else { 0.0 });
            let turn = part(Quat::from_euler(EulerRot::YXZ, y, x, z)) * part(now);
            if turn.angle_between(Quat::IDENTITY) > 1e-5 {
                turn_bone(pose, skel, &mut model, i, turn);
            }
            let shift = Vec3::from_array(c.shift) * shown;
            if shift != Vec3::ZERO && shift.is_finite() {
                let parent = skel.bones[i].parent.map_or(Mat4::IDENTITY, |p| model[p as usize]);
                pose.translations[i] += parent.inverse().transform_vector3(shift);
                model = pose.model_matrices(skel);
            }
        }
    }
}
