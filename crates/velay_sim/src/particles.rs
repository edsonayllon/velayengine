//! The simulation's one job for [`ParticleEmitter`]: note when each emitter started. Particles
//! themselves keep no state (the renderer places them from the emitter and the time), so there
//! is nothing else to step.

use velay_core::{ParticleEmitter, Time, World};

/// Stamps [`ParticleEmitter::born`] on emitters that have none: new ones, and bursts cleared to
/// play again.
pub fn particles(world: &mut World) {
    let now = world.resource::<Time>().map(|t| t.elapsed).unwrap_or(0.0);
    let mut emitters = world.view_mut::<ParticleEmitter>();
    for e in crate::util::sorted(&emitters) {
        let p = emitters.get_mut(e).unwrap();
        if p.born.is_none() {
            p.born = Some(now);
        }
    }
}
