//! Footsteps ([`Footsteps`]): when a foot comes down, and on what ([`Underfoot`]).

use crate::physics::PhysicsState;
use crate::util::{sorted, world_pose};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::{Component, EntityId, Parent, Time, Transform, Treads, World, place_of};

/// What the ground is made of, for [`Footsteps`]. Put it on the entity with the collider, or on
/// any entity above it (one on a building covers its floors).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Underfoot {
    /// `wood`, `metal`, `grass`, `gravel`, `sand`, `snow`, `water`, `carpet`, or any name of the
    /// game's own that `Footsteps.surfaces` lists.
    pub surface: String,
}
impl Component for Underfoot {
    const NAME: &'static str = "Underfoot";
}

/// Steps heard as this entity walks. Each time a foot comes down a `footstep` event is emitted
/// ({surface, foot, speed, landing}) and a step sounds for the ground it is on ([`Underfoot`]). Works for a
/// `CharacterController` and for anything else that moves over colliders; the entity's origin
/// should be at the feet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Footsteps {
    /// Meters between steps at a walk. Steps lengthen with speed, as people's do.
    pub stride: f32,
    /// Sound files for each surface, one picked at random each step. The name `""` is any other
    /// ground. A surface with no files here gets a step made for it, so nothing needs recording
    /// to begin with.
    pub surfaces: BTreeMap<String, Vec<String>>,
    /// Volume at a walk; running is louder. 0 emits the events and plays nothing.
    pub volume: f32,
    /// How much the pitch differs from step to step: 0.08 is up to 8% either way.
    pub vary: f32,
    /// Distance in meters at which the steps can no longer be heard.
    pub max_distance: f32,
    /// The group in `AudioMix` they belong to.
    pub bus: String,
    /// How far along the next step is, 0 to 1. Kept by the engine.
    pub along: f32,
    /// How many steps have been taken. Kept by the engine.
    pub taken: u32,
    /// Seconds off the ground. Kept by the engine.
    pub air: f32,
    /// Where the entity was last tick, seen from the ground it stood on (`ground`), so a passenger
    /// who stands still on a moving deck takes no steps. Kept by the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<[f32; 3]>,
    /// The entity it stood on last tick. Kept by the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ground: Option<EntityId>,
}
impl Component for Footsteps {
    const NAME: &'static str = "Footsteps";
}

impl Default for Footsteps {
    fn default() -> Self {
        Footsteps {
            stride: 0.75,
            surfaces: BTreeMap::new(),
            volume: 0.5,
            vary: 0.08,
            max_distance: 25.0,
            bus: String::new(),
            along: 0.0,
            taken: 0,
            air: 0.0,
            last: None,
            ground: None,
        }
    }
}

/// The speed `stride` is given for, in m/s.
const WALK: f32 = 1.4;
/// Faster than this in one tick is a teleport, not a walk (m/s).
const TOO_FAST: f32 = 60.0;
/// A fall shorter than this many seconds is a step down, not a landing.
const FALL: f32 = 0.25;

/// Whether `e` is `of` or hangs below it.
pub(crate) fn within(world: &World, mut e: EntityId, of: EntityId) -> bool {
    // Bounded, so a loop of parents can't hang the tick.
    for _ in 0..64 {
        if e == of {
            return true;
        }
        match world.get::<Parent>(e) {
            Some(p) => e = p.entity,
            None => return false,
        }
    }
    false
}

/// What `ground` is made of: its own [`Underfoot`], or the nearest one above it.
fn surface_of(world: &World, mut ground: EntityId) -> String {
    for _ in 0..64 {
        if let Some(u) = world.get::<Underfoot>(ground) {
            return u.surface.clone();
        }
        match world.get::<Parent>(ground) {
            Some(p) => ground = p.entity,
            None => break,
        }
    }
    String::new()
}

/// System: counts each walker's strides and emits `footstep` events.
pub fn footsteps(world: &mut World) {
    if world.view::<Footsteps>().is_empty() {
        return;
    }
    let dt = world.resource::<velay_core::Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0).max(1e-6);
    let mut events = Vec::new();
    let all = {
        let v = world.view::<Footsteps>();
        sorted(&v).into_iter().map(|e| (e, v.get(e).unwrap().clone())).collect::<Vec<_>>()
    };
    for (e, mut f) in all {
        let at = world_pose(&world.view::<Transform>(), &world.view::<Parent>(), e).translation;
        // The ground straight below, however the entity comes to be standing on it.
        let ground = world.resource::<PhysicsState>().and_then(|p| {
            p.first_hit(at + Vec3::Y * 0.4, Vec3::NEG_Y, 0.8, &|h| {
                !within(world, h, e) && !world.has::<crate::CharacterController>(h)
            })
        });
        let ground = ground.map(|(g, _)| g);
        let place = ground.map(|g| {
            let p = world_pose(&world.view::<Transform>(), &world.view::<Parent>(), g);
            (p.rotation, p.rotation.inverse() * (at - p.translation))
        });
        let last = std::mem::replace(&mut f.last, place.map(|(_, p)| p.to_array()));
        let same = std::mem::replace(&mut f.ground, ground) == ground;
        // The tick it comes onto other ground there is nothing to measure from, and it goes on as
        // fast as it went.
        let speed = match (place, last) {
            (Some((turned, now)), Some(last)) if same => {
                (turned * (now - Vec3::from_array(last))).with_y(0.0).length() / dt
            }
            _ => 0.0,
        };
        let standing = ground.is_some() && world.get::<crate::CharacterState>(e).is_none_or(|s| s.grounded);
        if !standing {
            f.air += dt;
            world.insert(e, f);
            continue;
        }
        let landing = std::mem::take(&mut f.air) >= FALL;
        if speed < TOO_FAST {
            // People double their stride for four times the speed.
            let stride = f.stride.max(0.05) * (speed / WALK).sqrt().clamp(0.7, 3.0);
            f.along += speed * dt / stride;
        }
        if landing || f.along >= 1.0 {
            f.along = if landing { 0.0 } else { f.along.fract() };
            f.taken = f.taken.wrapping_add(1);
            let foot = if f.taken % 2 == 1 { "left" } else { "right" };
            events.push((
                e,
                serde_json::json!({"surface": surface_of(world, ground.unwrap()), "foot": foot, "speed": speed, "landing": landing}),
            ));
        } else if same && speed < 0.05 {
            // Standing still, the next walk starts with half a stride, not with what was left.
            f.along = 0.5;
        }
        world.insert(e, f);
    }
    for (e, data) in events {
        crate::events::emit(world, "footstep", Some(e), data);
    }
}

/// Most places a [`Treads`] remembers.
const TRACK: usize = 96;

/// System: keeps the track of what presses plants down ([`Treads`]), which the renderer bends them by.
pub fn treads(world: &mut World) {
    let mut all: Vec<EntityId> = world.view::<Treads>().entities().to_vec();
    if all.is_empty() {
        return;
    }
    all.sort_unstable();
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    for e in all {
        let Some(mut t) = world.get::<Treads>(e) else { continue };
        let at = place_of(world, e).w_axis.truncate();
        let before = t.trail.clone();
        t.trail.iter_mut().for_each(|p| p[3] += dt);
        t.trail.retain(|p| p[3] < t.recover);
        // A place every so often as it goes.
        let far = t.trail.last().map_or(f32::MAX, |p| at.distance(Vec3::new(p[0], p[1], p[2])));
        // (Places further apart than this would leave grass standing between them.)
        let apart = t.radius.max(0.05) * if t.trail.len() > TRACK / 2 { 1.5 } else { 1.0 };
        if far > apart && t.recover > 0.0 {
            t.trail.push([at.x, at.y, at.z, 0.0]);
        } else if let Some(p) = t.trail.last_mut() {
            // It hasn't left there yet.
            p[3] = 0.0;
        }
        // A track too long to keep rises sooner at its far end, and never all at once.
        let over = t.trail.len().saturating_sub(TRACK - 8);
        t.trail.drain(..t.trail.len().saturating_sub(TRACK * 2));
        let over = over.min(t.trail.len());
        for (k, p) in t.trail.iter_mut().take(over).enumerate() {
            p[3] += (t.recover - p[3]) * (0.03 * (over - k) as f32).min(0.3) + dt;
        }
        if t.trail != before {
            world.insert(e, t);
        }
    }
}
