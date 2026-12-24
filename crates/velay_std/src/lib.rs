//! The standard game: what every Velay project runs when it has no Rust code of its own, and
//! what game crates build on. Shared by the editor runtime (`velay play`, the dev server) and
//! the exported player, so a game behaves the same in both.
//!
//! It is `velay_sim` (physics, character control, behaviours, audio) plus forged-character
//! animation (`velay_forge`'s `Animator`), with locomotion clips picked from how fast each
//! animated entity actually moves (players, NPCs on waypoints, scripted walkers alike).

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::{AssetRoot, Component, EntityId, Game, Parent, Schedule, Time, Transform, World};

/// The standard game. Game crates wrap its `setup` and `schedule` to add their own systems.
pub const fn standard_game() -> Game {
    Game { name: "velay", setup, schedule }
}

/// Registers every standard component. Hosts insert [`AssetRoot`] first so forged rigs load.
pub fn setup(world: &mut World) {
    velay_ai::setup(world);
    velay_sim::setup(world);
    world.keep_on_rollback::<LocomotionState>();
    world.register::<Locomotion>();
    let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
    velay_forge::setup_with_assets(world, root);
}

/// The standard systems, in order: simulation, locomotion clip choice, then animation.
pub fn schedule() -> Schedule {
    let mut s = velay_sim::schedule();
    velay_ai::add_systems(&mut s);
    s.add("velay.locomotion", locomotion);
    velay_lang::add_systems(&mut s);
    velay_forge::add_systems(&mut s);
    s
}

/// Tunes [`locomotion`] for one animated entity. Optional: every entity with an `Animator` gets
/// idle/walk/run from how fast it actually moves; add this to change the speeds, turn it to face
/// where it walks, or switch it off.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Locomotion {
    /// `false` leaves the Animator alone (the game drives its clips).
    pub enabled: bool,
    /// Ground speed (m/s) the walk clip is authored at; playback scales around it.
    pub walk_speed: f32,
    /// Ground speed (m/s) the run clip is authored at.
    pub run_speed: f32,
    /// Turn to face the direction of travel (for things moved by scripts or physics; a
    /// `CharacterController` and `Waypoints {face_direction}` already turn their entity).
    pub face_movement: bool,
    /// How quickly it turns toward its travel (higher = snappier, 0 = instantly).
    pub turn_smoothing: f32,
}
impl Component for Locomotion {
    const NAME: &'static str = "Locomotion";
}

impl Default for Locomotion {
    fn default() -> Self {
        Locomotion { enabled: true, walk_speed: WALK, run_speed: RUN, face_movement: false, turn_smoothing: 8.0 }
    }
}

/// Speeds the forge authors its walk and run clips at, m/s.
const WALK: f32 = 1.25;
const RUN: f32 = 3.2;
/// Below this smoothed ground speed (m/s) a character idles.
const IDLE_BELOW: f32 = 0.15;
/// Moves faster than this (m/s) in one tick are teleports, not walking.
const TELEPORT: f32 = 30.0;

/// Where each animated entity was last tick and its smoothed ground speed. Runtime only: a new
/// session starts every entity at rest, which is deterministic because sessions always start
/// from a saved world.
#[derive(Clone, Default)]
struct LocomotionState(BTreeMap<EntityId, (Vec3, f32)>);

/// Plays idle, walk, run or a blend of walk and run on every entity with an `Animator`, from how fast it actually moves
/// over the ground: a `CharacterController`, `Waypoints`, a scripted mover, physics, anything.
/// Playback is scaled so feet don't slide. Entities whose agent set a non-locomotion clip (a
/// gesture) are left alone, and so are entities with `Locomotion {enabled: false}`.
pub fn locomotion(world: &mut World) {
    // Held still by a hit stop, nothing covers ground; that isn't standing about.
    if velay_core::held_still(world) {
        return;
    }
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0).max(1e-6);
    let mut state = world.take_resource::<LocomotionState>().unwrap_or_default();
    let mut ids: Vec<EntityId> = world.view::<velay_forge::Animator>().entities().to_vec();
    ids.sort_unstable();
    let globals = {
        let parents = world.view::<Parent>();
        ids.iter().any(|&e| parents.contains(e))
    }
    .then(|| velay_core::global_transforms(world));
    {
        let mut animators = world.view_mut::<velay_forge::Animator>();
        let configs = world.view::<Locomotion>();
        let chars = world.view::<velay_sim::CharacterState>();
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let mut seen = BTreeMap::new();
        for e in ids {
            let cfg = configs.get(e).cloned().unwrap_or_default();
            let Some(t) = transforms.get(e).copied() else { continue };
            let at = match &globals {
                Some(g) if parents.contains(e) => g.get(&e).map(|m| m.w_axis.truncate()).unwrap_or(t.translation),
                _ => t.translation,
            };
            let (last, mut speed) = state.0.get(&e).copied().unwrap_or((at, 0.0));
            let step = Vec3::new(at.x - last.x, 0.0, at.z - last.z);
            let mut v = step.length() / dt;
            if v > TELEPORT {
                v = 0.0;
                speed = 0.0;
            }
            // A character's own velocity answers on the tick it starts or stops; displacement
            // covers scripted moves of the same entity (a cutscene walking the player).
            let st = chars.get(e);
            if let Some(st) = st {
                v = v.max(glam::Vec2::new(st.velocity[0], st.velocity[2]).length());
            }
            speed += (v - speed) * (8.0 * dt).min(1.0);
            seen.insert(e, (at, speed));
            if !cfg.enabled {
                continue;
            }
            if cfg.face_movement && v > IDLE_BELOW && !parents.contains(e) {
                let target = Quat::from_rotation_y(velay_core::exact::atan2(-step.x, -step.z));
                let k = if cfg.turn_smoothing <= 0.0 {
                    1.0
                } else {
                    1.0 - velay_core::exact::exp(-cfg.turn_smoothing * dt)
                };
                if let Some(tm) = transforms.get_mut(e) {
                    tm.rotation = tm.rotation.slerp(target, k).normalize();
                }
            }
            let a = animators.get_mut(e).expect("listed animator");
            let current = a.blend_to.as_deref().unwrap_or(&a.clip);
            if !matches!(current, "idle" | "walk" | "run") {
                continue;
            }
            let (walk, run) = (cfg.walk_speed.max(0.01), cfg.run_speed.max(0.02));
            let airborne = st.is_some_and(|s| !s.grounded);
            if airborne || speed < IDLE_BELOW {
                if current != "idle" {
                    a.blend_to = Some("idle".into());
                }
                a.speed = 1.0;
                if a.clip == "idle" {
                    (a.mix, a.mix_weight) = (None, 0.0);
                }
                continue;
            }
            // Between a walk and a run it plays some of each, by how fast it goes, so speeding up
            // is one motion instead of a switch. Outside them the nearer clip plays faster or
            // slower.
            let part_run = ((speed - walk) / (run - walk).max(0.01)).clamp(0.0, 1.0);
            let running = current == "run" || (current == "idle" && part_run > 0.5);
            if current == "idle" {
                a.blend_to = Some(if running { "run" } else { "walk" }.into());
            }
            a.mix_weight = if running { 1.0 - part_run } else { part_run };
            a.mix = (a.mix_weight > 0.0).then(|| if running { "walk" } else { "run" }.into());
            a.speed = (speed / speed.clamp(walk, run.max(walk))).clamp(0.5, 1.8);
        }
        state.0 = seen;
    }
    world.insert_resource(state);
}
