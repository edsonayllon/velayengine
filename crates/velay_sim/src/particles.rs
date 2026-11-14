//! The simulation's one job for [`ParticleEmitter`]: run each emitter's clock. Particles
//! themselves keep no state (the renderer places them from the emitter and its age), so there
//! is nothing else to step.

use velay_core::{ParticleEmitter, Time, World};

/// Advances [`ParticleEmitter::age`] by the tick. The clock lives in the component, not in the
/// world's time, so it reaches everything that draws the world: captures and viewers get copies
/// of the components, and those copies carry no resources.
pub fn particles(world: &mut World) {
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let mut emitters = world.view_mut::<ParticleEmitter>();
    for e in crate::util::sorted(&emitters) {
        emitters.get_mut(e).unwrap().age += dt;
    }
}
