//! What makes a blow land: the view shaking ([`CameraShake`]) and the world holding still for an
//! instant ([`HitStop`]).

use crate::util::sorted;
use glam::Vec3;
use velay_core::{CameraShake, Environment, HitStop, Sway, Time, World, held_still};

/// Makes `system` stand still while the world is held.
pub(crate) fn unless_held(system: fn(&mut World)) -> impl FnMut(&mut World) + Send + Sync + 'static {
    move |world| {
        if !held_still(world) {
            system(world)
        }
    }
}

/// System: counts down every [`HitStop`]. Runs first, so one set at any point of a tick holds the
/// ticks after it, as many as its length comes to.
pub fn hit_stop(world: &mut World) {
    if world.view::<HitStop>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let mut stops = world.view_mut::<HitStop>();
    for e in sorted(&stops) {
        let h = stops.get_mut(e).unwrap();
        // (A hair over nothing, so 0.05 s is 3 ticks of a 60th and not 4.)
        let holding = h.seconds > dt * 0.01;
        let left = if holding { (h.seconds - dt).max(0.0) } else { 0.0 };
        if (holding, left) != (h.holding, h.seconds) {
            (h.holding, h.seconds) = (holding, left);
        }
    }
}

/// Smooth noise in -1..1 along `t`, a different run of it for each `seed`.
fn noise(seed: u32, t: f32) -> f32 {
    let at = |i: i32| {
        let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed.wrapping_mul(0x85EB_CA77);
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let i = t.floor();
    let f = t - i;
    let (a, b) = (at(i as i32), at(i as i32 + 1));
    a + (b - a) * f * f * (3.0 - 2.0 * f)
}

/// System: shakes the view by each [`CameraShake`]'s trauma, and lets it die away.
pub fn camera_shake(world: &mut World) {
    if world.view::<CameraShake>().is_empty() {
        return;
    }
    let Time { dt, elapsed, .. } = world.resource::<Time>().copied().unwrap_or_default();
    let mut shakes = world.view_mut::<CameraShake>();
    for e in sorted(&shakes) {
        let s = shakes.get(e).unwrap();
        let trauma = s.trauma.clamp(0.0, 1.0);
        let still = s.turn_deg == [0.0; 3] && s.offset == [0.0; 3];
        if trauma <= 0.0 && still {
            continue;
        }
        let s = shakes.get_mut(e).unwrap();
        let force = trauma * trauma * s.strength.max(0.0);
        // A swing over and back is two of the noise's steps.
        let t = (elapsed * s.frequency.max(0.0) as f64 * 2.0) as f32;
        let swing = |k: u32| Vec3::new(noise(k, t), noise(k + 1, t), noise(k + 2, t));
        s.turn_deg = (swing(1) * force * s.max_turn_deg).to_array();
        s.offset = (swing(4) * force * s.max_move).to_array();
        s.trauma = (trauma - s.decay.max(0.0) * dt).max(0.0);
        if force <= 0.0 {
            (s.turn_deg, s.offset) = ([0.0; 3], [0.0; 3]);
        }
    }
}

/// System: runs the wind's clock (`Wind::clock`) while it blows on something that sways. It lives in the
/// component so that captures and viewers, which get copies of components alone, see the wind too;
/// and it stands still when it moves nothing, so a still view stays one.
pub fn wind(world: &mut World) {
    if world.view::<Sway>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let mut envs = world.view_mut::<Environment>();
    for e in sorted(&envs) {
        if envs.get(e).is_some_and(|v| v.wind.strength > 0.0 && v.wind.speed > 0.0) {
            let w = &mut envs.get_mut(e).unwrap().wind;
            w.clock += dt * w.speed;
        }
    }
}
