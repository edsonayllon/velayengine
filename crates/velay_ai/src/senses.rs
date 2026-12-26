//! What a character notices: sight with a cone and walls in the way, hearing, and a memory of
//! where it last saw someone.

use crate::nav::heading;
use crate::{NavAgent, dt, find, place, sorted};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::json;
use velay_core::exact;
use velay_core::{Component, EntityId, Parent, Tags, World};
use velay_sim::{CharacterState, PhysicsState, emit};

/// Lets this entity notice others: it sees those in front of it with nothing solid between, and
/// hears those who move fast nearby and any `noise` event (`{radius, at}`, emitted by the game:
/// a shot, a thrown bottle). What it knows is in `Awareness`.
///
/// Events: `spotted` and `lost` (with `other`), and `heard`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Senses {
    /// Names or tags of those it looks for.
    pub notices: Vec<String>,
    /// How far it sees, in metres. 0 is blind.
    pub sight: f32,
    /// How wide it sees, in degrees, about its forward (-Z).
    pub fov_deg: f32,
    /// Its eyes above its origin, in metres.
    pub eye_height: f32,
    /// How far off it hears someone run (5 m/s); slower is quieter, in proportion. 0 is deaf.
    pub hearing: f32,
    /// It notices anyone in the open this near, whichever way it faces.
    pub close: f32,
    /// How long someone must be in view before it is sure (and `spotted` is sent).
    pub notice_seconds: f32,
    /// How long it remembers someone out of sight.
    pub memory_seconds: f32,
}
impl Component for Senses {
    const NAME: &'static str = "Senses";
}
impl Default for Senses {
    fn default() -> Self {
        Senses {
            notices: vec!["player".into()],
            sight: 15.0,
            fov_deg: 110.0,
            eye_height: 1.6,
            hearing: 8.0,
            close: 1.5,
            notice_seconds: 0.3,
            memory_seconds: 8.0,
        }
    }
}

/// What an entity with `Senses` knows, written by the sim.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Awareness {
    /// Whom it has noticed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<EntityId>,
    /// It is sure of the target (it has been in view long enough).
    pub spotted: bool,
    /// The target is in view now.
    pub visible: bool,
    /// How sure it is, 0 to 1.
    pub certainty: f32,
    /// Where the target was last seen.
    pub at: [f32; 3],
    /// Seconds since it was.
    pub unseen: f32,
    /// Where the last noise came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise: Option<[f32; 3]>,
    /// Seconds since that noise.
    pub quiet: f32,
    /// Noises made since it last listened.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<[f32; 3]>,
}
impl Component for Awareness {
    const NAME: &'static str = "Awareness";
}

/// The speed, in m/s, at which someone is heard from `Senses::hearing` away.
const LOUD: f32 = 5.0;

/// System: updates every entity's `Awareness`.
pub fn sense(world: &mut World) {
    if world.view::<Senses>().is_empty() || velay_core::held_still(world) {
        return;
    }
    let dt = dt(world);
    let mut events = Vec::new();
    let ids = sorted(&world.view::<Senses>());
    for e in ids {
        let s = world.get::<Senses>(e).unwrap();
        let mut a = world.get::<Awareness>(e).unwrap_or_default();
        let was = a.clone();
        let (_, turn, at) = place(world, e);
        let eye = at + Vec3::Y * s.eye_height;
        let ahead = heading(turn);

        let mut seen: Option<(f32, EntityId, Vec3)> = None;
        for other in noticed(world, &s.notices, e) {
            let there = place(world, other).2;
            let d = there.distance(at);
            let speed = velocity(world, other);
            if s.hearing > 0.0 && d <= s.hearing * (speed / LOUD).min(1.5) && speed > 0.5 {
                a.pending.push(there.to_array());
            }
            if d > s.sight.max(0.0) || (seen.is_some_and(|(n, ..)| d >= n) && a.target != Some(other)) {
                continue;
            }
            let to = Vec2::new(there.x - at.x, there.z - at.z);
            let off = (exact::atan2(-to.x, -to.y) - ahead + std::f32::consts::PI * 3.0)
                .rem_euclid(std::f32::consts::TAU)
                - std::f32::consts::PI;
            if d > s.close && off.abs().to_degrees() > s.fov_deg * 0.5 {
                continue;
            }
            // Its head or its middle.
            if ![1.5, 0.8].iter().any(|h| in_view(world, e, other, eye, there + Vec3::Y * *h)) {
                continue;
            }
            // Whoever it is already after keeps its attention while in view.
            let d = if a.target == Some(other) { -1.0 } else { d };
            if seen.is_none_or(|(n, ..)| d < n) {
                seen = Some((d, other, there));
            }
        }

        if let Some((_, other, there)) = seen {
            if a.target != Some(other) {
                (a.target, a.spotted, a.certainty) = (Some(other), false, 0.0);
            }
            (a.visible, a.unseen, a.at) = (true, 0.0, there.to_array());
            let near = there.distance(at) <= s.close;
            a.certainty = if near { 1.0 } else { (a.certainty + dt / s.notice_seconds.max(dt)).min(1.0) };
            if a.certainty >= 1.0 && !a.spotted {
                a.spotted = true;
                events.push((e, "spotted", json!({"other": world.name(other), "other_id": other, "at": a.at})));
            }
        } else if let Some(t) = a.target {
            a.visible = false;
            a.unseen += dt;
            if !a.spotted {
                a.certainty = (a.certainty - dt / s.notice_seconds.max(dt)).max(0.0);
            }
            let forgotten = if a.spotted { a.unseen > s.memory_seconds } else { a.certainty <= 0.0 };
            if forgotten || !world.contains(t) {
                if a.spotted {
                    events.push((e, "lost", json!({"other": world.name(t), "other_id": t, "at": a.at})));
                }
                (a.target, a.spotted, a.certainty) = (None, false, 0.0);
            }
        }

        a.quiet += dt;
        if let Some(n) = std::mem::take(&mut a.pending).pop() {
            // One noise after another is one thing heard.
            if a.noise.is_none() || a.quiet > 2.0 {
                events.push((e, "heard", json!({"at": n})));
            }
            (a.noise, a.quiet) = (Some(n), 0.0);
        } else if a.noise.is_some() && a.quiet > s.memory_seconds {
            a.noise = None;
        }
        if a.noise.is_none() {
            a.quiet = 0.0;
        }
        if a != was || !world.has::<Awareness>(e) {
            world.insert(e, a);
        }
    }
    for (e, kind, data) in events {
        emit(world, kind, Some(e), data);
    }
}

/// Whoever goes by one of these names or tags, in id order.
fn noticed(world: &World, names: &[String], me: EntityId) -> Vec<EntityId> {
    let mut out: Vec<EntityId> = names.iter().filter_map(|n| find(world, n)).collect();
    let tags = world.view::<Tags>();
    out.extend(tags.iter().filter(|(_, t)| t.0.iter().any(|t| names.contains(t))).map(|(e, _)| e));
    out.retain(|&e| e != me);
    out.sort_unstable();
    out.dedup();
    out
}

fn velocity(world: &World, e: EntityId) -> f32 {
    if let Some(s) = world.view::<CharacterState>().get(e) {
        return Vec2::new(s.velocity[0], s.velocity[2]).length();
    }
    if let Some(s) = world.view::<crate::NavState>().get(e) {
        return Vec2::from_array(s.velocity).length();
    }
    world.view::<velay_sim::Velocity>().get(e).map_or(0.0, |v| Vec3::from_array(v.linear).length())
}

/// Whether nothing solid stands between an eye and a place on `other`. Fellow agents don't
/// hide anyone: a crowd sees over its own shoulders.
fn in_view(world: &World, me: EntityId, other: EntityId, eye: Vec3, at: Vec3) -> bool {
    use velay_sim::rapier3d::prelude::{Collider, ColliderHandle, QueryFilter, Ray};
    let Some(physics) = world.resource::<PhysicsState>() else { return true };
    let way = at - eye;
    let far = way.length();
    if far < 1e-3 {
        return true;
    }
    let (parents, agents) = (world.view::<Parent>(), world.view::<NavAgent>());
    let through = |_: ColliderHandle, c: &Collider| {
        let mut e = EntityId(c.user_data as u64);
        for _ in 0..64 {
            if e == me || e == other || agents.contains(e) {
                return false;
            }
            match parents.get(e) {
                Some(p) if p.entity != e => e = p.entity,
                _ => break,
            }
        }
        true
    };
    let v = |v: Vec3| velay_sim::rapier3d::math::Vector::new(v.x, v.y, v.z);
    let filter = QueryFilter::new().exclude_sensors().predicate(&through);
    physics.rapier.query_pipeline_with_filter(filter).cast_ray(&Ray::new(v(eye), v(way / far)), far, true).is_none()
}

/// Hands each listener the noises of this tick that reach it.
pub(crate) fn hear(world: &mut World, noises: &[(Option<EntityId>, Vec3, f32)]) {
    if noises.is_empty() {
        return;
    }
    let ids = sorted(&world.view::<Senses>());
    for e in ids {
        if world.view::<Senses>().get(e).is_none_or(|s| s.hearing <= 0.0) {
            continue;
        }
        let at = place(world, e).2;
        let near: Vec<[f32; 3]> = noises
            .iter()
            .filter(|(by, from, radius)| *by != Some(e) && from.distance(at) <= *radius)
            .map(|(_, from, _)| from.to_array())
            .collect();
        if !near.is_empty() {
            let mut a = world.get::<Awareness>(e).unwrap_or_default();
            a.pending.extend(near);
            world.insert(e, a);
        }
    }
}
