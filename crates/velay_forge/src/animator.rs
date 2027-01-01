//! The animation runtime: an [`Animator`] component plays clips from a character's `.glb` and
//! writes the [`Pose`] component (skinning matrices) every tick.
//!
//! Games call [`setup`] when building a world and [`add_systems`] when building a schedule.
//! Agents drive characters through ops: `{"Animator": {"clip": "walk"}}` cuts to a clip,
//! `{"Animator": {"blend_to": "idle", "blend_time": 0.3}}` cross-fades. A clip's bones are
//! sampled on the skeleton from the entity's own mesh asset (or `rig`), so any forged
//! character works without configuration.
//!
//! Gaits: `mix` blends a second travel clip into the one playing (a jog is part walk, part run).
//! Both are read at the same point of their stride, so the legs never cancel out. The standard
//! game's locomotion sets it from ground speed. Heads: [`HeadLook`] turns the neck and head toward
//! something, over whatever clip is playing.
//!
//! Faces: when the rig has blend shapes, the same system eases the entity's [`Expression`]
//! (`{"Expression": {"weights": {"smile": 0.7}}}`), adds blinks and speech, and writes
//! [`MorphWeights`] for the renderer, the way it writes [`Pose`] for skinning.

use crate::clip::{Clip, LocalPose};
use crate::controls::{self, BoneControls};
use crate::dangle::{BoneSprings, Ragdoll};
use crate::glb::read_glb;
use crate::layered::{self, AnimationLayers, BlendSpace, PoseCarry, RootMotion};
use crate::limbs::{FootPlant, Reach, Touch};
use crate::matching::{self, MotionMatch, MovesKept};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use velay_core::mesh::Skeleton;
use velay_core::{Component, EntityId, MeshRenderer, MeshSource, MorphWeights, Pose, Schedule, Time, World, exact};

fn one() -> f32 {
    1.0
}
fn quarter() -> f32 {
    0.25
}
fn yes() -> bool {
    true
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Plays animation clips on a skinned character.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Animator {
    /// The clip playing now, e.g. `"idle"`, `"walk"`. Setting it cuts immediately.
    pub clip: String,
    /// Playback rate (1 = authored speed). Locomotion clips move the body at `clip speed × speed`.
    #[serde(default = "one")]
    pub speed: f32,
    /// Seconds into `clip`.
    pub time: f32,
    /// A clip to cross-fade into; cleared (and `clip` replaced) when the fade completes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend_to: Option<String>,
    /// Cross-fade length in seconds.
    #[serde(default = "quarter")]
    pub blend_time: f32,
    /// Seconds into the current cross-fade.
    pub blend_elapsed: f32,
    /// Seconds into `blend_to`.
    pub blend_clip_time: f32,
    /// `.glb` whose skeleton and clips to use; defaults to the entity's `MeshRenderer` asset,
    /// then to the standard forge humanoid.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rig: Option<String>,
    /// Another `.glb` whose clips this figure can play too, whatever skeleton they were made for:
    /// a Mixamo download, another character. Bones are matched by name. The figure's own clip wins
    /// where both have one of a name. Files from other tools don't say which clips loop: see
    /// `looping`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clips: Option<String>,
    /// Whether the clip starts again when it ends. Unset, as the clip itself says; one from another
    /// tool says nothing and plays once, so set it for a walk or an idle.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// A second looping travel clip blended into the one playing at the same point of its stride,
    /// e.g. `clip` "walk" with `mix` "run" at `mix_weight` 0.4 for a jog. It applies to clips
    /// with a ground speed (walk, run); an idle being faded from or to plays as it is. Past half,
    /// the two swap, so `clip` always names the one that shows most.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mix: Option<String>,
    /// How much of `mix` shows, 0..1.
    #[serde(skip_serializing_if = "is_zero")]
    pub mix_weight: f32,
    /// Pause without losing the pose.
    #[serde(default = "yes")]
    pub playing: bool,
    /// Set when a non-looping clip has reached its end (e.g. a turn finished).
    pub finished: bool,
    /// Why nothing is playing, if something is wrong (unknown clip, unreadable rig).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Default for Animator {
    fn default() -> Self {
        Animator {
            clip: "idle".into(),
            speed: 1.0,
            time: 0.0,
            blend_to: None,
            blend_time: 0.25,
            blend_elapsed: 0.0,
            blend_clip_time: 0.0,
            rig: None,
            clips: None,
            looping: None,
            mix: None,
            mix_weight: 0.0,
            playing: true,
            finished: false,
            error: None,
        }
    }
}

impl Component for Animator {
    const NAME: &'static str = "Animator";
}

fn tenth3() -> f32 {
    0.3
}

/// A face's expression: target blend-shape weights by name, which the animation system eases
/// toward and writes as [`MorphWeights`]. Agents set it with ops, e.g.
/// `{"Expression": {"weights": {"wonder": 0.8}}}`; an empty map is the neutral face.
///
/// Forged humanoids have `blink`, `smile`, `wonder`, `sorrow`, `speak_a`, `speak_o` and
/// `look_down`. Unknown names are ignored (the rig lists what it has).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Expression {
    /// Target weight 0..1 per blend shape.
    pub weights: BTreeMap<String, f32>,
    /// Seconds to ease most of the way to a new expression.
    #[serde(default = "tenth3")]
    pub blend_time: f32,
    /// Blink now and then on its own (deterministic, a few times a minute).
    #[serde(default = "yes")]
    pub blink: bool,
    /// Move the mouth through speech shapes (pair with the `talk` clip for the body).
    pub talking: bool,
}

impl Default for Expression {
    fn default() -> Self {
        Expression { weights: BTreeMap::new(), blend_time: 0.3, blink: true, talking: false }
    }
}

impl Component for Expression {
    const NAME: &'static str = "Expression";
}

/// Turns a character's neck and head toward something, over whatever clip is playing. The body
/// stays as it is (to turn the whole entity use `LookAt`). Set it with ops, e.g.
/// `{"HeadLook": {"target": "mira"}}`; clear `target` (or set `weight` 0) and the head eases back.
///
/// The head turns only as far as a neck does. Something too far behind isn't followed at all:
/// the head returns to the clip's own pose rather than straining at its limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct HeadLook {
    /// Name of the entity to look at. Empty: nothing, unless `point` is set.
    pub target: String,
    /// A world point to look at instead of an entity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point: Option<[f32; 3]>,
    /// Point offset from the target's origin, in metres. Unset, an animated character is looked at
    /// in the face and anything else at its origin.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f32; 3]>,
    /// How much of the turn is made, 0..1.
    pub weight: f32,
    /// Furthest the head turns to either side of the chest, in degrees.
    pub max_yaw_deg: f32,
    /// Furthest it tips up or down, in degrees.
    pub max_pitch_deg: f32,
    /// Seconds to get most of the way to a new target (0 snaps).
    pub ease_time: f32,
    /// The turn added to the clip now, `[yaw, pitch]` in degrees (written by the animation system).
    #[serde(skip_serializing_if = "is_still")]
    pub turned: [f32; 2],
    /// Why it isn't looking, if something is wrong (no such entity, no head bone).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn is_still(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

impl Default for HeadLook {
    fn default() -> Self {
        HeadLook {
            target: String::new(),
            point: None,
            offset: None,
            weight: 1.0,
            max_yaw_deg: 70.0,
            max_pitch_deg: 35.0,
            ease_time: 0.35,
            turned: [0.0; 2],
            error: None,
        }
    }
}

impl Component for HeadLook {
    const NAME: &'static str = "HeadLook";
}

/// How far past `max_yaw_deg` a target may go before the head gives up on it, in degrees.
const GIVE_UP_DEG: f32 = 35.0;
/// The neck's share of the turn; the head makes the rest.
const NECK_SHARE: f32 = 0.4;
/// Eye height above the head bone's joint as a share of the head joint's height above the ground,
/// so a look meets the eyes and not the base of the skull (0.075 m on a 1.78 m figure).
const EYES_ABOVE_HEAD: f32 = 0.047;

/// Yaw (left positive, about +Y) and pitch (up positive) of a direction, from -Z forward.
fn yaw_pitch(d: Vec3) -> (f32, f32) {
    (exact::atan2(-d.x, -d.z), exact::atan2(d.y, (d.x * d.x + d.z * d.z).sqrt()))
}

/// Turns the neck and head of `pose` toward `target` (a point in the figure's own space; `None`
/// eases back to the clip) and writes the eased turn to `look.turned`.
fn turn_head(look: &mut HeadLook, target: Option<Vec3>, skel: &Skeleton, pose: &mut LocalPose, dt: f32) {
    let find = |n: &str| skel.bones.iter().position(|b| b.name == n);
    let (Some(neck), Some(head)) = (find("neck"), find("head")) else {
        look.error = Some("this rig has no neck and head bones".into());
        return;
    };
    let rotation = |m: &Mat4| m.to_scale_rotation_translation().1;
    let model = pose.model_matrices(skel);
    let chest = skel.bones[neck].parent.map(|p| rotation(&model[p as usize])).unwrap_or(Quat::IDENTITY);
    // Where the clip has the head pointing, in the chest's space: the turn is added to it, so a
    // nod or a sway in the clip still shows.
    let (yaw0, pitch0) = yaw_pitch(chest.inverse() * rotation(&model[head]) * Vec3::NEG_Z);
    let mut want = Vec3::ZERO;
    if let Some(t) = target {
        let at = model[head].w_axis.truncate();
        let to = chest.inverse() * (t - at - Vec3::Y * at.y * EYES_ABOVE_HEAD);
        let (yaw, pitch) = yaw_pitch(to);
        let (my, mp) =
            (look.max_yaw_deg.clamp(0.0, 120.0).to_radians(), look.max_pitch_deg.clamp(0.0, 80.0).to_radians());
        if to.length_squared() > 1e-6 && yaw.abs() <= my + GIVE_UP_DEG.to_radians() {
            want =
                Vec3::new(yaw.clamp(-my, my) - yaw0, pitch.clamp(-mp, mp) - pitch0, 0.0) * look.weight.clamp(0.0, 1.0);
        }
    }
    let a = if look.ease_time <= 1e-3 { 1.0 } else { 1.0 - exact::exp(-3.0 * dt / look.ease_time) };
    let from = Vec3::new(look.turned[0].to_radians(), look.turned[1].to_radians(), 0.0);
    let mut now = from + (want - from) * a;
    if want == Vec3::ZERO && now.abs().max_element() < 1e-3 {
        now = Vec3::ZERO;
    }
    look.turned = [now.x.to_degrees(), now.y.to_degrees()];
    if now == Vec3::ZERO {
        return;
    }
    let aim = |yaw: f32, pitch: f32| Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let turn = aim(yaw0 + now.x, pitch0 + now.y) * aim(yaw0, pitch0).inverse();
    let part = Quat::IDENTITY.slerp(turn, NECK_SHARE);
    // The neck hangs off the chest, so its share applies directly; the head's is brought into the
    // turned neck's space. Together they make exactly `turn`.
    let n = part * pose.rotations[neck];
    pose.rotations[neck] = n.normalize();
    pose.rotations[head] = (n.inverse() * (turn * part.inverse()) * n * pose.rotations[head]).normalize();
}

/// One tick of the face: ease the base toward the expression, then layer the automatic blink
/// and speech on top. Deterministic in `(tick, entity)`.
fn face_weights(
    names: &[String],
    expr: Option<&Expression>,
    prev: Option<&MorphWeights>,
    dt: f32,
    tick: u64,
    entity: u64,
) -> MorphWeights {
    let neutral = Expression::default();
    let x = expr.unwrap_or(&neutral);
    let n = names.len();
    let mut base: Vec<f32> = prev.filter(|p| p.base.len() == n).map(|p| p.base.clone()).unwrap_or_else(|| vec![0.0; n]);
    // Exponential ease: about 95% of the way in `blend_time`.
    let a = if x.blend_time <= 1e-3 { 1.0 } else { 1.0 - exact::exp(-3.0 * dt / x.blend_time) };
    for (i, name) in names.iter().enumerate() {
        let target = x.weights.get(name).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        base[i] += (target - base[i]) * a;
    }
    let mut weights = base.clone();
    let t = tick as f32 * dt;
    let idx = |s: &str| names.iter().position(|nm| nm == s);
    if x.blink
        && let Some(b) = idx("blink")
    {
        // A blink every 3-6 s (each entity on its own rhythm), 0.16 s long.
        let period = 3.0 + 3.0 * crate::noise::unit(crate::noise::hash(entity as u32 ^ 0xb11c));
        let phase = (t + period * crate::noise::unit(crate::noise::hash(entity as u32 ^ 0x5eed))) % period;
        let w = if phase < 0.16 { (phase / 0.16 * std::f32::consts::PI).sin() } else { 0.0 };
        weights[b] = weights[b].max(w);
    }
    if x.talking {
        // Syllables at about 5 per second, alternating open and rounded vowels.
        let s = t * 5.2;
        let open = (s * std::f32::consts::PI).sin().abs();
        let round = ((s * 0.5 + 0.3) * std::f32::consts::PI).sin().max(0.0);
        if let Some(i) = idx("speak_a") {
            weights[i] = (weights[i] + open * (1.0 - round) * 0.8).min(1.0);
        }
        if let Some(i) = idx("speak_o") {
            weights[i] = (weights[i] + open * round * 0.7).min(1.0);
        }
    }
    MorphWeights { weights, names: names.to_vec(), base }
}

/// A skeleton and the clips that drive it.
#[derive(Debug)]
pub struct RigData {
    pub skeleton: Skeleton,
    pub clips: Vec<Clip>,
    /// Blend shape names, in the mesh's morph target order (`extras.targetNames`).
    pub morph_targets: Vec<String>,
}

impl RigData {
    pub fn clip(&self, name: &str) -> Option<&Clip> {
        self.clips.iter().find(|c| c.name == name)
    }

    /// The clip of that name, or an error that lists the ones there are.
    pub(crate) fn named(&self, name: &str) -> Result<&Clip, String> {
        self.clip(name).ok_or_else(|| {
            let all: Vec<_> = self.clips.iter().map(|c| c.name.as_str()).collect();
            format!("no clip {name:?}; this rig has {all:?}")
        })
    }
}

/// The standard humanoid's rig and clips (default proportions), built once.
pub fn standard_rig() -> Arc<RigData> {
    static STD: OnceLock<Arc<RigData>> = OnceLock::new();
    STD.get_or_init(|| {
        let p: crate::humanoid::HumanoidParams =
            serde_json::from_value(serde_json::json!({"name": "standard"})).unwrap();
        let rig = crate::humanoid::Rig::new(&p);
        let skeleton = rig.skeleton();
        let clips = crate::motion::standard_clips(&rig, &skeleton, &p.motion);
        Arc::new(RigData {
            skeleton,
            clips,
            morph_targets: crate::face::MORPHS.iter().map(|s| s.to_string()).collect(),
        })
    })
    .clone()
}

struct Loaded {
    data: Result<Arc<RigData>, String>,
    modified: Option<std::time::SystemTime>,
}

/// Resource caching rigs loaded from `.glb` files, keyed by project path.
#[derive(Default)]
pub struct AnimationLibrary {
    /// The project folder asset paths resolve against.
    pub asset_root: Option<PathBuf>,
    rigs: BTreeMap<String, Loaded>,
    /// Rigs with another file's clips made to fit them, by both paths (the standard rig's is
    /// empty), with the two they were made from.
    fitted: BTreeMap<(String, String), Fitted>,
    /// Clips laid out for [`MotionMatch`] to look through.
    moves: MovesKept,
}

/// A rig with another's clips, and the two it was made from.
struct Fitted {
    from: [Arc<RigData>; 2],
    data: Result<Arc<RigData>, String>,
}

impl AnimationLibrary {
    pub fn new(asset_root: Option<PathBuf>) -> Self {
        AnimationLibrary { asset_root, ..Default::default() }
    }

    /// The rig at a project path, loading (or reloading after the file changed) as needed.
    pub fn rig(&mut self, path: &str, recheck: bool) -> Result<Arc<RigData>, String> {
        let full = match &self.asset_root {
            Some(r) => r.join(path),
            None => Path::new(path).to_path_buf(),
        };
        let stale = match self.rigs.get(path) {
            None => true,
            Some(l) => recheck && std::fs::metadata(&full).and_then(|m| m.modified()).ok() != l.modified,
        };
        if stale {
            let modified = std::fs::metadata(&full).and_then(|m| m.modified()).ok();
            let data = std::fs::read(&full)
                .map_err(|e| format!("cannot read rig {path:?}: {e}"))
                .and_then(|b| read_glb(&b).map_err(|e| format!("{path:?} is not a readable glb: {e}")))
                .and_then(|g| match g.skeleton {
                    Some(skeleton) => {
                        Ok(Arc::new(RigData { skeleton, clips: g.clips, morph_targets: g.morph_targets }))
                    }
                    None => Err(format!("{path:?} has no skeleton (forge it with forge.humanoid)")),
                });
            self.rigs.insert(path.to_string(), Loaded { data, modified });
        }
        self.rigs[path].data.clone()
    }

    /// `rig` (loaded from `path`) able to play the clips of the file `clips` as well.
    fn with_clips(
        &mut self,
        path: &str,
        rig: Arc<RigData>,
        clips: &str,
        recheck: bool,
    ) -> Result<Arc<RigData>, String> {
        let other = self.rig(clips, recheck)?;
        let key = (path.to_string(), clips.to_string());
        let kept = self.fitted.get(&key).filter(|f| Arc::ptr_eq(&f.from[0], &rig) && Arc::ptr_eq(&f.from[1], &other));
        if let Some(f) = kept {
            return f.data.clone();
        }
        let data = crate::retarget::with_clips_of(&rig, &other).map(Arc::new);
        self.fitted.insert(key, Fitted { from: [rig, other], data: data.clone() });
        data
    }
}

/// Registers the [`Animator`] component and the animation library. `asset_root` is the project
/// folder (`assets/...` paths resolve against it).
pub fn setup(world: &mut World) {
    setup_with_assets(world, None)
}

/// [`setup`] with the project folder that rig paths resolve against.
pub fn setup_with_assets(world: &mut World, asset_root: Option<PathBuf>) {
    world.register::<Animator>();
    world.register::<Expression>();
    world.register::<HeadLook>();
    world.register::<MorphWeights>();
    register_moves(world);
    if world.resource::<AnimationLibrary>().is_none() || asset_root.is_some() {
        world.insert_resource(AnimationLibrary::new(asset_root));
    }
}

/// Registers what moves a figure beyond its clip.
fn register_moves(world: &mut World) {
    world.register::<AnimationLayers>();
    world.register::<BlendSpace>();
    world.register::<PoseCarry>();
    world.register::<RootMotion>();
    world.register::<FootPlant>();
    world.register::<Reach>();
    world.register::<MotionMatch>();
    world.register::<BoneControls>();
    world.register::<BoneSprings>();
    world.register::<Ragdoll>();
    world.register::<crate::Worn>();
}

/// Adds the animation system (`forge.animate`) to a schedule. Run it after gameplay systems
/// that pick clips and before rendering.
pub fn add_systems(schedule: &mut Schedule) {
    schedule.add("forge.animate", animate);
}

fn sample(rig: &RigData, name: &str, t: f32, looping: Option<bool>) -> Result<(LocalPose, bool), String> {
    let c = rig.named(name)?;
    let loops = c.loops(looping);
    // (A clip that loops by itself wraps by itself.)
    let at = if loops && !c.looping { c.moment(t, true) } else { t };
    let mut pose = c.sample(&rig.skeleton, at);
    if !loops && c.looping {
        pose = c.sample(&rig.skeleton, c.moment(t, false).min(c.duration * (1.0 - 1e-6)));
    }
    Ok((pose, !loops && t >= c.duration))
}

/// A travel clip and the one mixed into it, when both loop and cover ground.
fn gaits<'a>(rig: &'a RigData, name: &str, mix: Option<&str>) -> Option<(&'a Clip, &'a Clip)> {
    let travels = |c: &&Clip| c.looping && c.speed > 0.0 && c.duration > 0.0;
    let (a, b) = (rig.clip(name).filter(travels)?, rig.clip(mix?).filter(travels)?);
    (a.name != b.name).then_some((a, b))
}

/// How much clip time (of `a`) passes per second at playback speed 1 when `b` shows by `w`: the
/// two share one stride, whose length and period lie between theirs, and it is played at the
/// rate that covers the ground at the blended speed.
fn mixed_rate(a: &Clip, b: &Clip, w: f32) -> f32 {
    let mix = |x: f32, y: f32| x + (y - x) * w;
    let stride = mix(a.speed * a.duration, b.speed * b.duration);
    mix(a.speed, b.speed) / stride * a.duration
}

/// The world-space point a [`HeadLook`] is aimed at, or why there is none.
fn look_point(
    look: &HeadLook,
    world: &World,
    global: impl Fn(EntityId) -> Option<Mat4>,
    faces: &BTreeMap<EntityId, Vec3>,
) -> Result<Option<Vec3>, String> {
    if look.target.is_empty() {
        return Ok(look.point.map(Vec3::from_array));
    }
    let e = world.find(&look.target).ok_or_else(|| format!("no entity {:?} to look at", look.target))?;
    let m = global(e).ok_or_else(|| format!("{:?} has no Transform to look at", look.target))?;
    Ok(Some(match (look.offset, faces.get(&e)) {
        (Some(o), _) => m.w_axis.truncate() + Vec3::from_array(o),
        (None, Some(f)) => m.transform_point3(*f),
        (None, None) => m.w_axis.truncate(),
    }))
}

/// Advances every [`Animator`] by one tick and writes its entity's [`Pose`].
pub fn animate(world: &mut World) {
    // (A hit stop holds every figure in the pose it was struck in.)
    if !world.is_registered(Animator::NAME) || velay_core::held_still(world) {
        return;
    }
    // Worlds set up before faces existed still get expressions.
    if !world.is_registered(MorphWeights::NAME) {
        world.register::<MorphWeights>();
    }
    if !world.is_registered(Expression::NAME) {
        world.register::<Expression>();
    }
    if !world.is_registered(HeadLook::NAME) {
        world.register::<HeadLook>();
    }
    if !world.is_registered(Ragdoll::NAME) {
        register_moves(world);
    }
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let mut lib = world.take_resource::<AnimationLibrary>().unwrap_or_default();
    // Look for changed files about once a second, not every tick.
    let recheck = tick.is_multiple_of(60);
    let looks = look_points(world, &mut lib, recheck);
    let touch = world.resource::<Touch>().copied();
    // Where the figures that touch the world stand in it.
    let (plants, reaches) = (world.view::<FootPlant>(), world.view::<Reach>());
    let (springs, dolls) = (world.view::<BoneSprings>(), world.view::<Ragdoll>());
    let (matches, handled) = (world.view::<MotionMatch>(), world.view::<BoneControls>());
    let figures = (plants.entities().iter().chain(reaches.entities()).chain(springs.entities()))
        .chain(dolls.entities())
        .chain(matches.entities())
        .chain(handled.entities());
    let globals: BTreeMap<EntityId, Mat4> = figures.map(|e| (*e, velay_core::global_transform(world, *e))).collect();
    drop((plants, reaches, springs, dolls, matches, handled));
    let goals = reach_goals(world);
    lib.moves.sweep();
    let aims = controls::aims(world);
    let mut used_up = Vec::new();
    {
        let mut anims = world.view_mut::<Animator>();
        let mut heads = world.view_mut::<HeadLook>();
        let meshes = world.view::<MeshRenderer>();
        let mut poses = world.view_mut::<Pose>();
        let exprs = world.view::<Expression>();
        let mut morphs = world.view_mut::<MorphWeights>();
        let mut layers = world.view_mut::<AnimationLayers>();
        let mut spaces = world.view_mut::<BlendSpace>();
        let mut carries = world.view_mut::<PoseCarry>();
        let mut roots = world.view_mut::<RootMotion>();
        let mut plants = world.view_mut::<FootPlant>();
        let mut reaches = world.view_mut::<Reach>();
        let mut matches = world.view_mut::<MotionMatch>();
        let mut handled = world.view_mut::<BoneControls>();
        let mut springs = world.view_mut::<BoneSprings>();
        let mut dolls = world.view_mut::<Ragdoll>();
        for (e, a) in anims.iter_mut() {
            // Whatever keeps the figure from playing keeps it from travelling.
            if let Some(r) = roots.get_mut(e) {
                (r.velocity, r.ahead, r.left) = ([0.0; 3], [0.0; 3], None);
            }
            let rig = match rig_of(a, meshes.get(e), &mut lib, recheck) {
                Ok(r) => r,
                Err(err) => {
                    a.error = Some(err);
                    continue;
                }
            };
            // What it plays may be chosen for it.
            let moves = matches.get_mut(e).filter(|m| m.enabled).and_then(|m| match lib.moves.of(&rig, &m.clips) {
                Ok(moves) => {
                    m.error = None;
                    let own = globals.get(&e).map_or(Quat::IDENTITY, |g| g.to_scale_rotation_translation().1);
                    if m.choose(&moves, &rig, a, own, dt) && poses.contains(e) {
                        carries.insert(e, matching::carried(m));
                    }
                    Some(moves)
                }
                Err(err) => {
                    m.error = Some(err);
                    None
                }
            });
            swap_gaits(&rig, a);
            let w = a.mix_weight.clamp(0.0, 1.0);
            let rate = |name: &str| gaits(&rig, name, a.mix.as_deref()).map_or(1.0, |(x, y)| mixed_rate(x, y, w));
            let before = (a.time, a.blend_clip_time);
            if a.playing {
                let clip_rate = rate(&a.clip);
                let next_rate = a.blend_to.as_deref().map(rate);
                a.time += dt * a.speed * clip_rate;
                if let Some(r) = next_rate {
                    a.blend_elapsed += dt;
                    a.blend_clip_time += dt * a.speed * r;
                }
            }
            let (mix, asked) = (a.mix.clone(), a.looping);
            let looping = |name: &str| moves.as_ref().and_then(|m| m.loops(name)).or(asked);
            let sample = |rig: &RigData, name: &str, t: f32| -> Result<(LocalPose, bool), String> {
                let (pose, done) = sample(rig, name, t, looping(name))?;
                Ok(match gaits(rig, name, mix.as_deref()) {
                    // The same point of the stride in both.
                    Some((x, y)) if w > 0.0 => {
                        (pose.blend(&y.sample(&rig.skeleton, t / x.duration * y.duration), w), done)
                    }
                    _ => (pose, done),
                })
            };
            let (mut pose, done) = match sample(&rig, &a.clip, a.time) {
                Ok(x) => x,
                // (A turret with no clips at all is still worked by hand.)
                Err(_) if rig.clips.is_empty() && handled.contains(e) => (LocalPose::rest(&rig.skeleton), false),
                Err(err) => {
                    a.error = Some(err);
                    continue;
                }
            };
            a.finished = done;
            a.error = None;
            let root_at = layered::root_bone(&rig.skeleton);
            if let Some(m) = &moves {
                m.stand_still(&a.clip, a.time, &mut pose, root_at);
            }
            // How far the clips themselves travelled this tick, in the shares they show in.
            let root = roots.get_mut(e).filter(|r| r.enabled);
            let went = |name: &str, from: f32, to: f32| match (&root, rig.clip(name)) {
                (Some(_), Some(_)) if moves.as_ref().is_some_and(|m| m.travel(name, from, to).is_some()) => {
                    moves.as_ref().and_then(|m| m.travel(name, from, to)).unwrap_or_default()
                }
                (Some(_), Some(c)) => {
                    let own = layered::travel(c, &rig.skeleton, from, to, c.loops(looping(name)));
                    match gaits(&rig, name, mix.as_deref()) {
                        // Part of a stride of each, for a part of both strides.
                        Some((x, y)) if w > 0.0 => {
                            let k = y.duration / x.duration;
                            own.lerp(layered::travel(y, &rig.skeleton, from * k, to * k, true), w)
                        }
                        _ => own,
                    }
                }
                _ => Vec3::ZERO,
            };
            let mut travelled = went(&a.clip, before.0, a.time);
            // Where a warp has to be, by the clock of the clip it belongs to.
            let mut ahead = Vec3::ZERO;
            let mut warp = None;
            if let Some(r) = &root
                && let Some(to) = &r.warp
            {
                let showing = a.blend_to.as_ref().unwrap_or(&a.clip);
                let of = if to.clip.is_empty() { showing } else { &to.clip };
                let clock = match (&a.blend_to, *of == a.clip) {
                    (Some(b), _) if b == of => Some((before.1, a.blend_clip_time)),
                    (_, true) => Some((before.0, a.time)),
                    _ => None,
                };
                // Its moment past, or its clip gone, it is done with.
                warp = clock.filter(|c| c.0 < to.by).map(|(_, now)| {
                    ahead = went(of, now, to.by.max(now));
                    let left = if a.playing && a.speed > 0.0 { Some((to.by - now).max(0.0) / a.speed) } else { None };
                    (of.clone(), left)
                });
            }
            if let Some(next) = a.blend_to.clone() {
                match sample(&rig, &next, a.blend_clip_time) {
                    Ok((mut to, _)) => {
                        if let Some(m) = &moves {
                            m.stand_still(&next, a.blend_clip_time, &mut to, root_at);
                        }
                        let w = (a.blend_elapsed / a.blend_time.max(1e-3)).clamp(0.0, 1.0);
                        let share = w * w * (3.0 - 2.0 * w);
                        travelled = travelled.lerp(went(&next, before.1, a.blend_clip_time), share);
                        pose = pose.blend(&to, share);
                        if w >= 1.0 {
                            a.clip = next;
                            a.time = a.blend_clip_time;
                            a.blend_to = None;
                            a.blend_elapsed = 0.0;
                            a.blend_clip_time = 0.0;
                            a.finished = false;
                        }
                    }
                    Err(err) => {
                        a.error = Some(err);
                        a.blend_to = None;
                    }
                }
            }
            if let Some(space) = spaces.get_mut(e).filter(|s| !s.clips.is_empty()) {
                match space.play(&rig, if a.playing { dt } else { 0.0 }, a.speed) {
                    Ok((p, gone)) => (pose, travelled) = (p, gone),
                    Err(err) => a.error = Some(err),
                }
                ahead = Vec3::ZERO;
            }
            if let Some(root) = root {
                match (warp, &mut root.warp) {
                    (Some((clip, left)), Some(to)) => (to.clip, root.left) = (clip, left),
                    _ => root.warp = None,
                }
                (root.velocity, root.ahead) = ((travelled / dt.max(1e-6)).to_array(), ahead.to_array());
                // What the entity travels, the figure in it doesn't.
                let hips = layered::root_bone(&rig.skeleton);
                let rest = rig.skeleton.bones[hips].rest.translation;
                pose.translations[hips] = pose.translations[hips].with_x(rest.x).with_z(rest.z);
            }
            if let Some(l) = layers.get_mut(e) {
                l.play(&rig, &mut pose, if a.playing { dt } else { 0.0 });
            }
            if let Some(b) = handled.get_mut(e) {
                b.work(&mut pose, &rig.skeleton, aims.get(&e).map_or(&[], |a| a), dt);
            }
            if let Some(look) = heads.get_mut(e) {
                look.error = None;
                let target = match looks.get(&e) {
                    Some(Ok(p)) => *p,
                    Some(Err(err)) => {
                        look.error = Some(err.clone());
                        None
                    }
                    None => None,
                };
                turn_head(look, target, &rig.skeleton, &mut pose, dt);
            }
            let own = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            let skel = &rig.skeleton;
            let push = |from: Vec3, at: Vec3, radius: f32| touch.and_then(|t| (t.push)(world, e, from, at, radius));
            // What was on screen last tick, for what goes on from there.
            let last = || poses.get(e).and_then(|p| layered::unskinned(p, skel));
            // (One that its muscles hold up stands on its feet.)
            let limp = dolls.get(e).is_some_and(|d| d.limp && d.hold < 0.4);
            if let Some(r) = reaches.get_mut(e) {
                r.reach(&mut pose, skel, goals.get(&e).unwrap_or(&BTreeMap::new()), dt);
            }
            if let (Some(f), Some(t)) = (plants.get_mut(e).filter(|_| !limp), touch) {
                f.plant(&mut pose, skel, own, |at, dir, far| (t.ray)(world, e, at, dir, far), dt);
            }
            // What springs swing by themselves isn't carried: they go on from where they are.
            let unsprung = carries.get(e).and_then(|_| last()).map(|mut l| {
                if let Some(s) = springs.get(e) {
                    for (i, _) in s.chain_of(skel).iter().enumerate().filter(|(_, c)| c.is_some()) {
                        (l.rotations[i], l.translations[i]) = (pose.rotations[i], pose.translations[i]);
                    }
                }
                l
            });
            if let Some(c) = carries.get_mut(e)
                && !c.carry(&mut pose, unsprung, dt)
            {
                used_up.push(e);
            }
            if let Some(s) = springs.get_mut(e) {
                s.swing(&mut pose, skel, own, push, dt);
            }
            if let Some(d) = dolls.get_mut(e) {
                d.fall(&mut pose, skel, own, last, push, dt);
            }
            let joints: Vec<[f32; 16]> = pose.skin_matrices(&rig.skeleton).iter().map(Mat4::to_cols_array).collect();
            poses.insert(e, Pose { joints });
            if !rig.morph_targets.is_empty() {
                let prev = morphs.get(e).cloned();
                let mw = face_weights(&rig.morph_targets, exprs.get(e), prev.as_ref(), dt, tick, e.0);
                morphs.insert(e, mw);
            }
        }
    }
    for e in used_up {
        world.remove::<PoseCarry>(e);
    }
    crate::worn::wear(world, &mut lib, recheck);
    world.insert_resource(lib);
}

/// Where every limb of every [`Reach`] goes, in its own figure's space.
fn reach_goals(world: &World) -> BTreeMap<EntityId, BTreeMap<String, Result<Option<Vec3>, String>>> {
    let goal = |limb: &crate::limbs::ReachFor| {
        if limb.target.is_empty() {
            return Ok(limb.point.map(Vec3::from_array));
        }
        let e = world.find(&limb.target).ok_or_else(|| format!("no entity {:?} to reach for", limb.target))?;
        if !world.has::<velay_core::Transform>(e) {
            return Err(format!("{:?} has no Transform to reach for", limb.target));
        }
        Ok(Some(velay_core::global_transform(world, e).transform_point3(Vec3::from_array(limb.offset))))
    };
    let reaches = world.view::<Reach>();
    reaches
        .iter()
        .map(|(e, r)| {
            let back = velay_core::global_transform(world, e).inverse();
            let own = |g: Result<Option<Vec3>, String>| g.map(|g| g.map(|g| back.transform_point3(g)));
            (e, r.limbs.iter().map(|(name, limb)| (name.clone(), own(goal(limb)))).collect())
        })
        .collect()
}

/// The rig an [`Animator`] plays on: its own `rig`, its entity's `.glb`, or the standard one.
fn rig_of(
    a: &Animator,
    mesh: Option<&MeshRenderer>,
    lib: &mut AnimationLibrary,
    recheck: bool,
) -> Result<Arc<RigData>, String> {
    let path = a.rig.as_deref().or(match mesh.map(|m| &m.mesh) {
        Some(MeshSource::Asset { asset }) if asset.ends_with(".glb") => Some(asset.as_str()),
        _ => None,
    });
    let rig = match path {
        Some(p) => lib.rig(p, recheck)?,
        None => standard_rig(),
    };
    match &a.clips {
        Some(c) => lib.with_clips(path.unwrap_or(""), rig, c, recheck),
        None => Ok(rig),
    }
}

/// Keeps `clip` (or the clip being faded to) naming the gait that shows most: past half, it and
/// `mix` change places at the same point of the stride, which leaves the pose exactly as it was.
/// On a rig whose clips can't be mixed (no authored speeds) it cross-fades instead.
fn swap_gaits(rig: &RigData, a: &mut Animator) {
    if a.mix_weight <= 0.5 {
        return;
    }
    let Some(mix) = a.mix.clone() else { return };
    let to = a.blend_to.clone();
    let (into_next, name) = match &to {
        Some(n) if gaits(rig, n, Some(&mix)).is_some() => (true, n.clone()),
        _ => (false, a.clip.clone()),
    };
    match gaits(rig, &name, Some(&mix)) {
        Some((x, y)) => {
            let k = y.duration / x.duration;
            if into_next {
                a.blend_to = Some(mix);
                a.blend_clip_time *= k;
            } else {
                a.clip = mix;
                a.time *= k;
            }
            a.mix = Some(name);
            a.mix_weight = 1.0 - a.mix_weight.min(1.0);
        }
        None if to.is_none() && a.clip != mix && rig.clip(&mix).is_some() => {
            a.blend_to = Some(mix);
            a.mix = None;
            a.mix_weight = 0.0;
        }
        None => {}
    }
}

/// Where every [`HeadLook`] is aimed, in its own figure's space, before anything is posed.
fn look_points(
    world: &World,
    lib: &mut AnimationLibrary,
    recheck: bool,
) -> BTreeMap<EntityId, Result<Option<Vec3>, String>> {
    let heads = world.view::<HeadLook>();
    if heads.is_empty() {
        return BTreeMap::new();
    }
    let globals = velay_core::global_transforms(world);
    let anims = world.view::<Animator>();
    let meshes = world.view::<MeshRenderer>();
    // The eyes of each animated character somebody looks at, in its own space.
    let mut faces = BTreeMap::new();
    for look in heads.values().iter().filter(|l| l.offset.is_none() && !l.target.is_empty()) {
        if let Some(e) = world.find(&look.target)
            && let Some(a) = anims.get(e)
            && let Ok(rig) = rig_of(a, meshes.get(e), lib, recheck)
            && let Some(h) = rig.skeleton.bones.iter().position(|b| b.name == "head")
        {
            let at = LocalPose::rest(&rig.skeleton).model_matrices(&rig.skeleton)[h].w_axis.truncate();
            faces.insert(e, at + Vec3::Y * at.y * EYES_ABOVE_HEAD);
        }
    }
    heads
        .iter()
        .map(|(e, look)| {
            let own = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            let p = look_point(look, world, |t| globals.get(&t).copied(), &faces)
                .map(|p| p.map(|p| own.inverse().transform_point3(p)));
            (e, p)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::{Op, OpLog};

    fn world() -> (World, Schedule) {
        let mut w = World::new();
        setup(&mut w);
        let mut s = Schedule::new();
        add_systems(&mut s);
        (w, s)
    }

    #[test]
    fn plays_and_crossfades_on_the_standard_rig() {
        let (mut w, mut s) = world();
        let ops: Vec<Op> = serde_json::from_value(serde_json::json!([
            {"op": "spawn", "name": "a", "components": {"Animator": {"clip": "walk"}}}
        ]))
        .unwrap();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        let e = w.find("a").unwrap();
        s.run_ticks(&mut w, 10);
        let pose = w.get::<Pose>(e).unwrap();
        assert_eq!(pose.joints.len(), crate::humanoid::BONES.len());
        let a = w.get::<Animator>(e).unwrap();
        assert!((a.time - 10.0 / 60.0).abs() < 1e-4);
        assert!(a.error.is_none());

        // Cross-fade to idle over 0.25 s.
        let mut a2 = a.clone();
        a2.blend_to = Some("idle".into());
        w.insert(e, a2);
        s.run_ticks(&mut w, 20);
        let a = w.get::<Animator>(e).unwrap();
        assert_eq!(a.clip, "idle");
        assert!(a.blend_to.is_none());

        // Unknown clips are reported, not fatal.
        let mut bad = a.clone();
        bad.clip = "moonwalk".into();
        w.insert(e, bad);
        s.step(&mut w);
        assert!(w.get::<Animator>(e).unwrap().error.unwrap().contains("walk"));
    }

    fn spawn(w: &mut World, ops: serde_json::Value) {
        let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
        velay_core::ops::apply_batch(w, &ops).unwrap();
    }

    /// The furthest any joint's matrix moves between two poses.
    fn jump(a: &Pose, b: &Pose) -> f32 {
        a.joints.iter().flatten().zip(b.joints.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn mixed_gaits_share_a_stride_and_swap_without_a_jump() {
        let rig = standard_rig();
        let (walk, run) = (rig.clip("walk").unwrap(), rig.clip("run").unwrap());
        // A blend covers ground at the blended speed: one stride per period.
        for w in [0.0, 0.3, 0.5, 1.0] {
            let stride = walk.speed * walk.duration * (1.0 - w) + run.speed * run.duration * w;
            let period = walk.duration / mixed_rate(walk, run, w);
            let v = walk.speed * (1.0 - w) + run.speed * w;
            assert!((stride / period - v).abs() < 1e-3, "at {w}: {} m/s, not {v}", stride / period);
        }
        // Sweeping the weight across the half: the clips change places, the pose doesn't notice.
        let (mut w, mut s) = world();
        spawn(
            &mut w,
            serde_json::json!([{"op": "spawn", "name": "hero", "components":
            {"Animator": {"clip": "walk", "mix": "run", "mix_weight": 0.0}}}]),
        );
        let e = w.find("hero").unwrap();
        s.run_ticks(&mut w, 20);
        let (mut last, mut worst_near, mut worst_at_swap) = (w.get::<Pose>(e).unwrap(), 0.0f32, 0.0f32);
        let mut part = 0.0f32;
        while part < 1.0 {
            part = (part + 0.01).min(1.0);
            let mut a = w.get::<Animator>(e).unwrap();
            let was = a.clip.clone();
            a.mix_weight = if a.clip == "walk" { part } else { 1.0 - part };
            w.insert(e, a);
            s.step(&mut w);
            let (now, pose) = (w.get::<Animator>(e).unwrap(), w.get::<Pose>(e).unwrap());
            let d = jump(&last, &pose);
            if now.clip != was {
                worst_at_swap = d
            } else {
                worst_near = worst_near.max(d)
            }
            last = pose;
        }
        assert_eq!(w.get::<Animator>(e).unwrap().clip, "run");
        assert!(worst_at_swap > 0.0 && worst_at_swap <= worst_near * 1.05, "{worst_at_swap} vs {worst_near}");
    }

    /// Where the hero's head points, in degrees off the direction from its eyes to `at`.
    fn off_target(w: &World, e: EntityId, at: Vec3) -> f32 {
        let rig = standard_rig();
        let i = crate::humanoid::bone("head");
        let bind = Mat4::from_cols_array(&rig.skeleton.bones[i].inverse_bind).inverse();
        let m = Mat4::from_cols_array(&w.get::<Pose>(e).unwrap().joints[i]) * bind;
        let own = w.get::<velay_core::Transform>(e).unwrap().matrix();
        let head = m.w_axis.truncate();
        let eyes = own.transform_point3(head + Vec3::Y * head.y * EYES_ABOVE_HEAD);
        let fwd = own.transform_vector3(m.transform_vector3(Vec3::NEG_Z)).normalize();
        fwd.angle_between(at - eyes).to_degrees()
    }

    #[test]
    fn head_look_faces_its_target_within_a_necks_reach() {
        let (mut w, mut s) = world();
        w.register::<velay_core::Transform>();
        // The figure itself is turned and scaled, so a target handled in the wrong space shows.
        spawn(
            &mut w,
            serde_json::json!([
                {"op": "spawn", "name": "hero", "components": {"Transform": {"translation": [2, 0, 1],
                    "rotation": [0, 90, 0], "scale": [1.2, 1.2, 1.2]},
                    "Animator": {"clip": "walk"}, "HeadLook": {"target": "lamp"}}},
                {"op": "spawn", "name": "lamp", "components": {"Transform": {"translation": [-2, 2.6, -1.5]}}}
            ]),
        );
        let e = w.find("hero").unwrap();
        s.run_ticks(&mut w, 120);
        assert!(w.get::<HeadLook>(e).unwrap().error.is_none());
        let lamp = Vec3::new(-2.0, 2.6, -1.5);
        assert!(off_target(&w, e, lamp) < 3.0, "looks {} degrees off", off_target(&w, e, lamp));

        // Straight behind it: it gives up and eases back to the clip, to the bit.
        let l = w.find("lamp").unwrap();
        w.insert(l, velay_core::Transform::from_xyz(8.0, 2.0, 1.0));
        s.run_ticks(&mut w, 180);
        assert_eq!(w.get::<HeadLook>(e).unwrap().turned, [0.0; 2]);

        // At the edge of its reach it stops at the limit.
        let mut look = w.get::<HeadLook>(e).unwrap();
        look.max_yaw_deg = 20.0;
        w.insert(e, look);
        w.insert(l, velay_core::Transform::from_xyz(-1.0, 2.1, -1.5));
        s.run_ticks(&mut w, 180);
        assert!(w.get::<HeadLook>(e).unwrap().turned[0].abs() < 32.0);
        assert!(off_target(&w, e, Vec3::new(-1.0, 2.1, -1.5)) > 10.0);

        // A missing target is reported.
        let mut look = w.get::<HeadLook>(e).unwrap();
        look.target = "nobody".into();
        w.insert(e, look);
        s.step(&mut w);
        assert!(w.get::<HeadLook>(e).unwrap().error.unwrap().contains("nobody"));
    }

    #[test]
    fn two_characters_meet_each_others_eyes() {
        let (mut w, mut s) = world();
        w.register::<velay_core::Transform>();
        spawn(
            &mut w,
            serde_json::json!([
                {"op": "spawn", "name": "hero", "components": {"Transform": {}, "Animator": {}, "HeadLook": {"target": "mira"}}},
                {"op": "spawn", "name": "mira", "components": {"Transform": {"translation": [0.8, 0, -1.5], "scale": [0.8, 0.8, 0.8]}, "Animator": {}}}
            ]),
        );
        s.run_ticks(&mut w, 120);
        let e = w.find("hero").unwrap();
        // Mira's eyes: 0.8 of the standard figure's, not her feet at y 0.
        let eyes = Vec3::new(0.8, 0.8 * 1.605 * (1.0 + EYES_ABOVE_HEAD), -1.5);
        assert!(off_target(&w, e, eyes) < 3.0, "{} degrees off", off_target(&w, e, eyes));
    }

    #[test]
    fn expressions_ease_into_morph_weights_with_blinks_and_speech() {
        let (mut w, mut s) = world();
        let ops: Vec<Op> = serde_json::from_value(serde_json::json!([
            {"op": "spawn", "name": "hero", "components": {"Animator": {"clip": "idle"}, "Expression": {"weights": {"smile": 1.0}, "blend_time": 0.2}}}
        ]))
        .unwrap();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        let e = w.find("hero").unwrap();
        s.run_ticks(&mut w, 3);
        let early = w.get::<MorphWeights>(e).unwrap();
        assert_eq!(early.names, crate::face::MORPHS);
        let smile = early.names.iter().position(|n| n == "smile").unwrap();
        assert!(early.weights[smile] > 0.0 && early.weights[smile] < 0.8, "eases in: {}", early.weights[smile]);
        // Over six seconds: the smile settles and at least one blink happens.
        let blink = 0;
        let mut blinked = false;
        for _ in 0..360 {
            s.step(&mut w);
            blinked |= w.get::<MorphWeights>(e).unwrap().weights[blink] > 0.9;
        }
        assert!(w.get::<MorphWeights>(e).unwrap().weights[smile] > 0.99);
        assert!(blinked);
        // Talking opens the mouth.
        let mut x = w.get::<Expression>(e).unwrap();
        x.talking = true;
        w.insert(e, x);
        let speak = crate::face::MORPHS.iter().position(|n| *n == "speak_a").unwrap();
        let mut opened = 0.0f32;
        for _ in 0..30 {
            s.step(&mut w);
            opened = opened.max(w.get::<MorphWeights>(e).unwrap().weights[speak]);
        }
        assert!(opened > 0.4);
    }

    #[test]
    fn non_looping_clips_finish() {
        let (mut w, mut s) = world();
        let e = w.spawn();
        w.insert(e, Animator { clip: "turn_left".into(), ..Default::default() });
        s.run_ticks(&mut w, 30);
        assert!(!w.get::<Animator>(e).unwrap().finished);
        s.run_ticks(&mut w, 60);
        assert!(w.get::<Animator>(e).unwrap().finished);
    }

    #[test]
    fn drives_a_forged_character_from_its_glb() {
        let root = std::env::temp_dir().join(format!("velay_anim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut log = OpLog::new(World::new());
        let mut f = crate::Forge::default();
        use velay_core::Extension;
        f.call(
            velay_core::ExtContext { project_root: Some(&root), trunk: &mut log },
            "forge.humanoid",
            serde_json::json!({"name": "mira", "sex": "female", "detail": "low", "triangle_budget": 4000, "textures": false,
                               "motion": {"clips": ["idle", "walk"]}, "spawn": {"name": "mira"}}),
        )
        .unwrap();
        let mut w = log.world.clone();
        setup_with_assets(&mut w, Some(root.clone()));
        let mut s = Schedule::new();
        add_systems(&mut s);
        let e = w.find("mira").unwrap();
        s.run_ticks(&mut w, 3);
        let a = w.get::<Animator>(e).unwrap();
        assert!(a.error.is_none(), "{:?}", a.error);
        assert_eq!(w.get::<Pose>(e).unwrap().joints.len(), crate::humanoid::BONES.len());
        let _ = std::fs::remove_dir_all(root);
    }
}
