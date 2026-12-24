//! Clips over clips ([`AnimationLayers`]), clips placed on a map ([`BlendSpace`]), a change of clip
//! that keeps its momentum ([`PoseCarry`]), and the travel in a clip ([`RootMotion`]).

use crate::animator::RigData;
use crate::clip::{Clip, LocalPose};
use crate::limbs::{ease, find};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::mesh::Skeleton;
use velay_core::{Component, Pose};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Clips played over the one an `Animator` plays: a wave with the right arm while walking, a
/// breath added to everything. `{"AnimationLayers": {"layers": [{"clip": "wave", "bones":
/// ["shoulder_r"]}]}}`. Later layers lie over earlier ones.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AnimationLayers {
    pub layers: Vec<AnimationLayer>,
    /// Why a layer isn't playing, if something is wrong (no such clip or bone).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for AnimationLayers {
    const NAME: &'static str = "AnimationLayers";
}

/// One clip of [`AnimationLayers`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct AnimationLayer {
    /// The clip to play.
    pub clip: String,
    /// The bones it moves, each with everything below it: `["spine"]` is the upper body,
    /// `["shoulder_r"]` the right arm. Empty is the whole figure.
    pub bones: Vec<String>,
    /// How much of it shows, 0 to 1. It eases there.
    pub weight: f32,
    /// Add the clip's movement (from its first frame) to the pose below instead of replacing it: a
    /// flinch, a lean, a breath on top of whatever happens.
    pub additive: bool,
    /// Playback rate.
    pub speed: f32,
    /// Seconds to come in and go out.
    pub fade: f32,
    /// Whether the clip starts again when it ends. Unset, as the clip itself says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// Stay in the last frame of a clip that doesn't loop. Otherwise it fades out as it ends.
    pub hold: bool,
    /// Seconds into the clip. Set it to 0 to play it again.
    pub time: f32,
    /// How much shows now. Kept by the engine.
    #[serde(skip_serializing_if = "is_zero")]
    pub shown: f32,
    /// A clip that doesn't loop has reached its end. Kept by the engine.
    pub finished: bool,
}

impl Default for AnimationLayer {
    fn default() -> Self {
        AnimationLayer {
            clip: String::new(),
            bones: Vec::new(),
            weight: 1.0,
            additive: false,
            speed: 1.0,
            fade: 0.2,
            looping: None,
            hold: false,
            time: 0.0,
            shown: 0.0,
            finished: false,
        }
    }
}

/// Whether each bone is one of `names` or below one.
fn covered(skel: &Skeleton, names: &[String]) -> Result<Vec<bool>, String> {
    if names.is_empty() {
        return Ok(vec![true; skel.bones.len()]);
    }
    let mut out = vec![false; skel.bones.len()];
    for n in names {
        let i = find(skel, n).ok_or_else(|| {
            format!("no bone {n:?}; this rig has {:?}", skel.bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>())
        })?;
        out[i] = true;
    }
    for (i, b) in skel.bones.iter().enumerate() {
        if b.parent.is_some_and(|p| out[p as usize]) {
            out[i] = true;
        }
    }
    Ok(out)
}

fn slerp(a: Quat, b: Quat, t: f32) -> Quat {
    a.slerp(if a.dot(b) < 0.0 { -b } else { b }, t).normalize()
}

impl AnimationLayers {
    /// Moves every layer on by `dt` and lays it over `pose`.
    pub(crate) fn play(&mut self, rig: &RigData, pose: &mut LocalPose, dt: f32) {
        self.error = None;
        for l in &mut self.layers {
            if l.clip.is_empty() {
                continue;
            }
            let (clip, mask) = match rig.named(&l.clip).and_then(|c| Ok((c, covered(&rig.skeleton, &l.bones)?))) {
                Ok(x) => x,
                Err(e) => {
                    self.error = Some(e);
                    continue;
                }
            };
            let loops = clip.loops(l.looping);
            l.time += dt * l.speed;
            l.finished = !loops && l.time >= clip.duration;
            // A short clip comes in over its first third and goes over its last, or it would be
            // leaving before it was there.
            let once = clip.duration / l.speed.abs().max(1e-3);
            let fade = if loops || l.hold { l.fade } else { l.fade.min(once / 3.0) };
            let ending = !loops && !l.hold && l.time >= clip.duration - fade * l.speed.abs();
            let want = if ending { 0.0 } else { l.weight.clamp(0.0, 1.0) };
            let step = if fade <= 1e-3 { 1.0 } else { dt / fade };
            l.shown += (want - l.shown).clamp(-step, step);
            if l.shown <= 0.0 {
                continue;
            }
            let w = l.shown * l.shown * (3.0 - 2.0 * l.shown);
            let over = clip.sample(&rig.skeleton, clip.moment(l.time, loops));
            let from = l.additive.then(|| clip.sample(&rig.skeleton, 0.0));
            for i in (0..mask.len()).filter(|i| mask[*i]) {
                let (r, t) = (over.rotations[i], over.translations[i]);
                match &from {
                    Some(f) => {
                        let more = slerp(Quat::IDENTITY, f.rotations[i].inverse() * r, w);
                        pose.rotations[i] = (pose.rotations[i] * more).normalize();
                        pose.translations[i] += (t - f.translations[i]) * w;
                    }
                    None => {
                        pose.rotations[i] = slerp(pose.rotations[i], r, w);
                        pose.translations[i] = pose.translations[i].lerp(t, w);
                    }
                }
            }
        }
    }
}

/// Clips placed on a map, shown in shares by how near the point `at` is to each: walks and runs in
/// eight directions by the way the figure moves, aiming high, level and low by the angle. All are
/// played at the same part of their length, so steps stay in step. While it has clips it takes the
/// place of the `Animator`'s own.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BlendSpace {
    /// The clips and where on the map each stands. For one dimension leave the second number 0.
    pub clips: Vec<BlendPoint>,
    /// Where on the map to be: set it as the game goes.
    pub at: [f32; 2],
    /// Seconds to get most of the way to a new `at`; 0 is at once.
    pub ease_time: f32,
    /// Where on the map it is now. Kept by the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub now: Option<[f32; 2]>,
    /// How far through the clips it is, 0 to 1. Kept by the engine.
    #[serde(skip_serializing_if = "is_zero")]
    pub phase: f32,
}

impl Component for BlendSpace {
    const NAME: &'static str = "BlendSpace";
}

/// One clip of a [`BlendSpace`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BlendPoint {
    pub clip: String,
    /// Where on the map this clip is shown alone.
    pub at: [f32; 2],
}

/// The share each of `points` has at `p`: alone at its own place, and falling to nothing at any
/// other's (gradient bands, after Johansen's "Automated Semi-Procedural Animation").
pub(crate) fn shares(points: &[Vec2], p: Vec2) -> Vec<f32> {
    let mut w: Vec<f32> = points
        .iter()
        .enumerate()
        .map(|(i, a)| {
            points.iter().enumerate().filter(|(j, _)| *j != i).fold(1.0f32, |least, (_, b)| {
                let way = *b - *a;
                let far = way.length_squared();
                if far < 1e-12 { least } else { least.min(1.0 - (p - *a).dot(way) / far) }
            })
        })
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    let all: f32 = w.iter().sum();
    if all > 1e-6 {
        w.iter_mut().for_each(|v| *v /= all);
    } else if let Some(first) = w.first_mut() {
        *first = 1.0;
    }
    w
}

impl BlendSpace {
    /// Moves on by `dt` at playback rate `speed` and gives the pose there, and how far its clips
    /// travelled over the ground on the way.
    pub(crate) fn play(&mut self, rig: &RigData, dt: f32, speed: f32) -> Result<(LocalPose, Vec3), String> {
        let clips = self.clips.iter().map(|c| rig.named(&c.clip)).collect::<Result<Vec<&Clip>, _>>()?;
        let want = Vec2::from_array(self.at);
        let now = self.now.map_or(want, Vec2::from_array);
        let now = now.lerp(want, ease(dt, self.ease_time));
        self.now = Some(now.to_array());
        let points: Vec<Vec2> = self.clips.iter().map(|c| Vec2::from_array(c.at)).collect();
        let w = shares(&points, now);
        let length: f32 = clips.iter().zip(&w).map(|(c, w)| c.duration * w).sum();
        let (from, to) = (self.phase, self.phase + dt * speed / length.max(1e-3));
        self.phase = to.rem_euclid(1.0);
        let mut gone = Vec3::ZERO;
        let mut out: Option<LocalPose> = None;
        let mut had = 0.0;
        for (c, w) in clips.iter().zip(&w).filter(|(_, w)| **w > 0.0) {
            let pose = c.sample(&rig.skeleton, c.moment(self.phase * c.duration, true));
            gone += travel(c, &rig.skeleton, from * c.duration, to * c.duration, true) * *w;
            had += w;
            out = Some(match out {
                Some(o) => o.blend(&pose, w / had),
                None => pose,
            });
        }
        out.map(|o| (o, gone)).ok_or_else(|| "the blend space has no clips".into())
    }
}

/// What is left of the pose a figure had when its clip changed. The change happens at once and the
/// difference dies away, so an animation can be cut short at any moment without a jump. Put there
/// by `AnimationStates` (or a game: set `over` together with a new `Animator.clip`) and removed by
/// the engine when it is used up.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PoseCarry {
    /// Seconds in which the difference dies away.
    pub over: f32,
    /// Seconds since the change. Kept by the engine.
    pub since: f32,
    /// How each bone was turned from where the new clip has it. Kept by the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub turns: Vec<[f32; 4]>,
    /// How far each bone was moved from there. Kept by the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub moves: Vec<[f32; 3]>,
}

impl Component for PoseCarry {
    const NAME: &'static str = "PoseCarry";
}

/// The local pose that skinning matrices were made from.
pub(crate) fn unskinned(pose: &Pose, skel: &Skeleton) -> Option<LocalPose> {
    if pose.joints.len() != skel.bones.len() {
        return None;
    }
    let model: Vec<Mat4> = pose
        .joints
        .iter()
        .zip(&skel.bones)
        .map(|(j, b)| Mat4::from_cols_array(j) * Mat4::from_cols_array(&b.inverse_bind).inverse())
        .collect();
    let mut out = LocalPose::rest(skel);
    for (i, b) in skel.bones.iter().enumerate() {
        let local = b.parent.map_or(model[i], |p| model[p as usize].inverse() * model[i]);
        let (_, r, t) = local.to_scale_rotation_translation();
        if !r.is_finite() || !t.is_finite() {
            return None;
        }
        (out.rotations[i], out.translations[i]) = (r.normalize(), t);
    }
    Some(out)
}

impl PoseCarry {
    /// Lays what is left of the old pose over the new; `last` is the pose shown last tick. False
    /// when nothing is left.
    pub(crate) fn carry(&mut self, pose: &mut LocalPose, last: Option<LocalPose>, dt: f32) -> bool {
        if self.turns.len() != pose.rotations.len() || self.moves.len() != pose.rotations.len() {
            let Some(last) = last.filter(|l| l.rotations.len() == pose.rotations.len()) else { return false };
            self.since = 0.0;
            self.turns =
                last.rotations.iter().zip(&pose.rotations).map(|(a, b)| (b.inverse() * *a).to_array()).collect();
            self.moves = last.translations.iter().zip(&pose.translations).map(|(a, b)| (*a - *b).to_array()).collect();
        }
        self.since += dt;
        let t = self.since / self.over.max(1e-3);
        if t >= 1.0 {
            return false;
        }
        let left = 1.0 - t * t * (3.0 - 2.0 * t);
        for i in 0..pose.rotations.len() {
            let turn = slerp(Quat::IDENTITY, Quat::from_array(self.turns[i]).normalize(), left);
            pose.rotations[i] = (pose.rotations[i] * turn).normalize();
            pose.translations[i] += Vec3::from_array(self.moves[i]) * left;
        }
        true
    }
}

/// The entity goes where its clip walks: the travel of the clip's hips over the ground moves the
/// entity instead of sliding the figure away from it, so a lunge covers exactly the ground it was
/// animated to. Clips made to run on the spot move it at their own speed. A `CharacterController`
/// is moved through its collisions; anything else by its `Transform`. The standard game does the
/// moving, and leaves the choice of walk and run to the game for such an entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RootMotion {
    pub enabled: bool,
    /// Bend the travel so that the entity is at a place at a moment of the clip: hands on the ledge
    /// as the climb takes hold of it, whatever distance it was started from. Gone once its moment is
    /// past or its clip is left.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warp: Option<Warp>,
    /// How fast the clip travels now, in the entity's own space, in m/s. Kept by the engine.
    #[serde(skip_serializing_if = "is_still")]
    pub velocity: [f32; 3],
    /// How far the clip still travels until `warp.by`, in the entity's own space. Kept by the
    /// engine.
    #[serde(skip_serializing_if = "is_still")]
    pub ahead: [f32; 3],
    /// Seconds until the warp's moment: 0 on the tick that reaches it, none without a warp or while
    /// the clip stands still. Kept by the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub left: Option<f32>,
}

/// Where a [`RootMotion`] has to be, and when.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Warp {
    /// The place, in the world.
    pub point: [f32; 3],
    /// The moment of the clip, in seconds from its start.
    pub by: f32,
    /// The clip it belongs to. Unset, the one that is playing, or being faded to, when it is given.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub clip: String,
}

fn is_still(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

impl Component for RootMotion {
    const NAME: &'static str = "RootMotion";
}

impl Default for RootMotion {
    fn default() -> Self {
        RootMotion { enabled: true, warp: None, velocity: [0.0; 3], ahead: [0.0; 3], left: None }
    }
}

/// The bone nothing holds: the hips, in a humanoid.
pub(crate) fn root_bone(skel: &Skeleton) -> usize {
    skel.bones.iter().position(|b| b.parent.is_none()).unwrap_or(0)
}

/// How far over the ground the root of `clip` has gone from the start of it to `t`, laps counted.
fn gone(clip: &Clip, skel: &Skeleton, t: f32, loops: bool) -> Vec3 {
    let root = root_bone(skel);
    let last = clip.duration * (1.0 - 1e-6);
    let at = |t: f32| clip.sample(skel, t.min(last)).translations[root];
    let laps = if loops && clip.duration > 0.0 { (t / clip.duration).floor() } else { 0.0 };
    let start = at(0.0);
    let own = at(clip.moment(t, loops)) - start + (at(last) - start) * laps;
    let marched = if loops { t } else { t.clamp(0.0, clip.duration) };
    own.with_y(0.0) + Vec3::NEG_Z * clip.speed * marched
}

/// How far `clip` travels between two moments of it, played over and over if it `loops`.
pub(crate) fn travel(clip: &Clip, skel: &Skeleton, from: f32, to: f32, loops: bool) -> Vec3 {
    gone(clip, skel, to, loops) - gone(clip, skel, from, loops)
}
