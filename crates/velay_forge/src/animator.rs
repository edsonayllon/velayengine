//! The animation runtime: an [`Animator`] component plays clips from a character's `.glb` and
//! writes the [`Pose`] component (skinning matrices) every tick.
//!
//! Games call [`setup`] when building a world and [`add_systems`] when building a schedule.
//! Agents drive characters through ops: `{"Animator": {"clip": "walk"}}` cuts to a clip,
//! `{"Animator": {"blend_to": "idle", "blend_time": 0.3}}` cross-fades. A clip's bones are
//! sampled on the skeleton from the entity's own mesh asset (or `rig`), so any forged
//! character works without configuration.
//!
//! Faces: when the rig has blend shapes, the same system eases the entity's [`Expression`]
//! (`{"Expression": {"weights": {"smile": 0.7}}}`), adds blinks and speech, and writes
//! [`MorphWeights`] for the renderer, the way it writes [`Pose`] for skinning.

use crate::clip::{Clip, LocalPose};
use crate::glb::read_glb;
use glam::Mat4;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use velay_core::mesh::Skeleton;
use velay_core::{Component, MeshRenderer, MeshSource, MorphWeights, Pose, Schedule, Time, World};

fn one() -> f32 {
    1.0
}
fn quarter() -> f32 {
    0.25
}
fn yes() -> bool {
    true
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
    let a = if x.blend_time <= 1e-3 { 1.0 } else { 1.0 - (-3.0 * dt / x.blend_time).exp() };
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
    world.register::<MorphWeights>();
    if world.resource::<AnimationLibrary>().is_none() || asset_root.is_some() {
        world.insert_resource(AnimationLibrary::new(asset_root));
    }
}

/// Adds the animation system (`forge.animate`) to a schedule. Run it after gameplay systems
/// that pick clips and before rendering.
pub fn add_systems(schedule: &mut Schedule) {
    schedule.add("forge.animate", animate);
}

fn sample(rig: &RigData, name: &str, t: f32) -> Result<(LocalPose, bool), String> {
    let c = rig.clip(name).ok_or_else(|| {
        format!("no clip {name:?}; this rig has {:?}", rig.clips.iter().map(|c| c.name.as_str()).collect::<Vec<_>>())
    })?;
    let done = !c.looping && t >= c.duration;
    Ok((c.sample(&rig.skeleton, t), done))
}

/// Advances every [`Animator`] by one tick and writes its entity's [`Pose`].
pub fn animate(world: &mut World) {
    if !world.is_registered(Animator::NAME) {
        return;
    }
    // Worlds set up before faces existed still get expressions.
    if !world.is_registered(MorphWeights::NAME) {
        world.register::<MorphWeights>();
    }
    if !world.is_registered(Expression::NAME) {
        world.register::<Expression>();
    }
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let mut lib = world.take_resource::<AnimationLibrary>().unwrap_or_default();
    // Look for changed files about once a second, not every tick.
    let recheck = tick.is_multiple_of(60);
    {
        let mut anims = world.view_mut::<Animator>();
        let meshes = world.view::<MeshRenderer>();
        let mut poses = world.view_mut::<Pose>();
        let exprs = world.view::<Expression>();
        let mut morphs = world.view_mut::<MorphWeights>();
        for (e, a) in anims.iter_mut() {
            let path = a.rig.clone().or_else(|| match meshes.get(e).map(|m| &m.mesh) {
                Some(MeshSource::Asset { asset }) if asset.ends_with(".glb") => Some(asset.clone()),
                _ => None,
            });
            let rig = match &path {
                Some(p) => match lib.rig(p, recheck) {
                    Ok(r) => r,
                    Err(err) => {
                        a.error = Some(err);
                        continue;
                    }
                },
                None => standard_rig(),
            };
            if a.playing {
                a.time += dt * a.speed;
                if a.blend_to.is_some() {
                    a.blend_elapsed += dt;
                    a.blend_clip_time += dt * a.speed;
                }
            }
            let (mut pose, done) = match sample(&rig, &a.clip, a.time) {
                Ok(x) => x,
                Err(err) => {
                    a.error = Some(err);
                    continue;
                }
            };
            a.finished = done;
            a.error = None;
            if let Some(next) = a.blend_to.clone() {
                match sample(&rig, &next, a.blend_clip_time) {
                    Ok((to, _)) => {
                        let w = (a.blend_elapsed / a.blend_time.max(1e-3)).clamp(0.0, 1.0);
                        pose = pose.blend(&to, w * w * (3.0 - 2.0 * w));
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
            let joints: Vec<[f32; 16]> = pose.skin_matrices(&rig.skeleton).iter().map(Mat4::to_cols_array).collect();
            poses.insert(e, Pose { joints });
            if !rig.morph_targets.is_empty() {
                let prev = morphs.get(e).cloned();
                let mw = face_weights(&rig.morph_targets, exprs.get(e), prev.as_ref(), dt, tick, e.0);
                morphs.insert(e, mw);
            }
        }
    }
    world.insert_resource(lib);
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
