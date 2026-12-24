//! Character AI for Velay games, all of it components an agent sets through ops: characters that
//! find their way ([`NavAgent`]), notice things ([`Senses`]) and decide what to do ([`Brain`]).
//!
//! | Component | Purpose |
//! |---|---|
//! | [`NavAgent`] | walks to a target or a place, around walls and each other |
//! | [`NavState`] | what the agent is doing, its path and how far is left; written by the sim |
//! | [`NavArea`] | ground to avoid or that is shut (mud, fire, a closed door) |
//! | [`NavLink`] | a leap where the ground doesn't join |
//! | [`Senses`] | sight with a cone and walls in the way, hearing, memory |
//! | [`Awareness`] | whom it has noticed and where they were last; written by the sim |
//! | [`Brain`] | a behavior tree, as data |
//! | [`BrainState`] | what the tree is doing and what it remembers; written by the sim |
//!
//! The navigation mesh ([`NavMap`]) makes itself from the world's solid, still colliders, tile by
//! tile as paths need it, and follows changes. Everything is deterministic, and all progress is in
//! components, so a saved, copied or rewound world carries on as it would have.
//!
//! [`Ai`] is the `ai.*` engine methods: a map of where characters can go.

pub mod agent;
mod avoid;
pub mod brain;
pub mod nav;
pub mod senses;
mod tile;
mod tool;

pub use agent::{NavAgent, NavOrder, NavState, NavStatus};
pub use brain::{Brain, BrainState, Node};
pub use nav::{NavArea, NavLink, NavMap, Path, PathPoint, Profile};
pub use senses::{Awareness, Senses};
pub use tool::Ai;

use glam::{Quat, Vec3};
use velay_core::storage::SparseSet;
use velay_core::{EntityId, Parent, Schedule, Time, Transform, World};

/// Registers the AI components. Safe to call more than once.
pub fn setup(world: &mut World) {
    world.register::<NavAgent>();
    world.register::<NavState>();
    world.register::<NavArea>();
    world.register::<NavLink>();
    world.register::<Senses>();
    world.register::<Awareness>();
    world.register::<Brain>();
    world.register::<BrainState>();
    // Known by the stamps of a world, which count on from another point when it goes back. (The
    // `NavMap` compares what it was made from, and mends itself.)
    world.keep_on_rollback::<brain::Trees>();
}

/// Adds the AI's systems to a schedule that has `velay_sim`'s:
///
/// 1. `ai.senses`, `ai.think` and `ai.navigate`, between `physics.sync` and
///    `physics.characters`: they see this tick's colliders, and characters move by them at once
/// 2. `ai.turn`, after `physics.characters`
/// 3. `ai.listen`, last of all: keeps the tick's events that brains and ears wait for, for the
///    next tick
pub fn add_systems(schedule: &mut Schedule) {
    schedule
        .add_before("physics.characters", "ai.senses", senses::sense)
        .add_before("physics.characters", "ai.think", brain::think)
        .add_before("physics.characters", "ai.navigate", agent::navigate)
        .add_after("physics.characters", "ai.turn", agent::turn)
        .add_last("ai.listen", brain::listen);
}

fn dt(world: &World) -> f32 {
    world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0)
}

/// The entities of a storage in id order, whatever order they were added in.
fn sorted<T>(s: &SparseSet<T>) -> Vec<EntityId> {
    let mut v = s.entities().to_vec();
    v.sort_unstable();
    v
}

/// An entity by its name, or by its id as text.
fn find(world: &World, name: &str) -> Option<EntityId> {
    if name.is_empty() {
        return None;
    }
    world.find(name).or_else(|| name.parse().ok().map(EntityId).filter(|&e| world.contains(e)))
}

/// An entity's scale, rotation and position in the world.
fn place(world: &World, e: EntityId) -> (Vec3, Quat, Vec3) {
    let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
    let own = transforms.get(e).copied().unwrap_or_default();
    if !parents.contains(e) {
        return (own.scale, own.rotation, own.translation);
    }
    let mut m = own.matrix();
    let mut at = e;
    for _ in 0..64 {
        let Some(p) = parents.get(at).map(|p| p.entity).filter(|&p| p != at) else { break };
        m = transforms.get(p).map(|t| t.matrix()).unwrap_or_default() * m;
        at = p;
    }
    let (s, r, t) = m.to_scale_rotation_translation();
    (s, r.normalize(), t)
}

/// Puts an entity somewhere in the world, whatever its parent.
fn put(world: &mut World, e: EntityId, at: Vec3, rotation: Option<Quat>) {
    let parent = world.view::<Parent>().get(e).map(|p| p.entity).filter(|&p| p != e);
    let up = parent.map(|p| {
        let (s, r, t) = place(world, p);
        (glam::Mat4::from_scale_rotation_translation(s, r, t), r)
    });
    let mut transforms = world.view_mut::<Transform>();
    let Some(t) = transforms.get_mut(e) else { return };
    t.translation = up.map_or(at, |(m, _)| m.inverse().transform_point3(at));
    if let Some(r) = rotation {
        t.rotation = up.map_or(r, |(_, p)| (p.inverse() * r).normalize());
    }
}
