//! Copying the running physics, so that a rollback carries on exactly where it was.
//!
//! Rebuilding rapier from the components (as a cloned world does) gives nearly the same motion, not
//! the same one: what is asleep, what touches what and how hard it pressed last tick would be gone.

use super::PhysicsState;
use rapier3d::prelude::{CCDSolver, CollisionPipeline, PhysicsPipeline, PhysicsWorld};

impl Clone for PhysicsState {
    fn clone(&self) -> PhysicsState {
        // Every field is named, here and below, so that adding one makes whoever adds it decide.
        let PhysicsState { rapier, bodies, softs, statics, inside, before, knocks, asset_stamps } = self;
        PhysicsState {
            rapier: copy(rapier),
            bodies: bodies.clone(),
            softs: softs.clone(),
            statics: statics.clone(),
            inside: inside.clone(),
            before: before.clone(),
            knocks: knocks.clone(),
            asset_stamps: asset_stamps.clone(),
        }
    }
}

fn copy(w: &PhysicsWorld) -> PhysicsWorld {
    PhysicsWorld {
        gravity: w.gravity,
        integration_parameters: w.integration_parameters,
        islands: w.islands.clone(),
        broad_phase: w.broad_phase.clone(),
        narrow_phase: w.narrow_phase.clone(),
        bodies: w.bodies.clone(),
        colliders: w.colliders.clone(),
        impulse_joints: w.impulse_joints.clone(),
        multibody_joints: w.multibody_joints.clone(),
        soft_bodies: w.soft_bodies.clone(),
        // Workspaces: rapier fills them afresh each step.
        physics_pipeline: PhysicsPipeline::new(),
        collision_pipeline: CollisionPipeline::new(),
        ccd_solver: CCDSolver::new(),
    }
}
