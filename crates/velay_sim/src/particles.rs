//! The simulation's one job for [`ParticleEmitter`]: run each emitter's clock. Particles
//! themselves keep no state (the renderer places them from the emitter and its age), so there
//! is nothing else to step. And for [`Trail`]: keep where each has been.

use velay_core::glam::Vec3;
use velay_core::{EntityId, ParticleEmitter, Time, Trail, World, place_of};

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

/// Keeps where each [`Trail`] has been, and lets go of what is older than it lasts.
pub fn trails(world: &mut World) {
    let mut all: Vec<EntityId> = world.view::<Trail>().entities().to_vec();
    if all.is_empty() {
        return;
    }
    all.sort_unstable();
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    for e in all {
        let Some(mut t) = world.get::<Trail>(e) else { continue };
        let place = place_of(world, e);
        let (at, edge) = (place.w_axis.truncate(), place.transform_point3(Vec3::from_array(t.edge)));
        let before = t.points.clone();
        t.points.iter_mut().for_each(|p| p[6] += dt);
        t.points.retain(|p| p[6] < t.seconds);
        if t.on && t.seconds > 0.0 && at.is_finite() && edge.is_finite() {
            // The last point goes with the entity; one is left behind each time it has gone far enough from the one
            // before, which is less far the shorter the ribbon lasts, so that it never runs out of points.
            let far =
                |p: &[f32; 7]| at.distance(Vec3::new(p[0], p[1], p[2])).max(edge.distance(Vec3::new(p[3], p[4], p[5])));
            // After a while off it starts afresh, not from where it was.
            if t.points.last().is_some_and(|p| p[6] > dt * 1.5) {
                t.points.clear();
            }
            let now = [at.x, at.y, at.z, edge.x, edge.y, edge.z, 0.0];
            let n = t.points.len();
            let held =
                n >= 2 && (far(&t.points[n - 2]) < 0.02 || t.points[n - 2][6] < t.seconds / (Trail::MOST - 8) as f32);
            if held {
                t.points[n - 1] = now;
            } else if n == 0 || far(&t.points[n - 1]) > 0.0 {
                t.points.push(now);
            } else {
                t.points[n - 1] = now;
            }
            let over = t.points.len().saturating_sub(Trail::MOST);
            t.points.drain(..over);
        }
        if t.points != before {
            world.insert(e, t);
        }
    }
}
