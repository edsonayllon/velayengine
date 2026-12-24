//! What makes a blow land: the view shaking ([`CameraShake`]) and the world holding still for an
//! instant ([`HitStop`]).

use crate::util::{find, sorted, world_pose};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use velay_core::{
    CameraShake, Component, Environment, HitStop, Parent, Sway, Time, Transform, WaterBody, World, held_still,
};

/// Squash and stretch: the entity stretches as it leaps, flattens as it lands, and springs back,
/// keeping its volume. Put it on what is drawn, as a child of the body that moves (it writes the
/// entity's scale, which a collider on the same entity would follow), with its origin at the feet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Squash {
    /// How strongly motion shows: 0 not at all, 1 lively, 2 a cartoon.
    pub amount: f32,
    /// Wobbles a second: 3 jelly, 8 a tight rubber ball.
    pub frequency_hz: f32,
    /// How soon the wobble dies: 0.1 long, 1 none.
    pub damping: f32,
    /// The most it stretches or flattens, as a share of its height.
    pub limit: f32,
    /// Name of the entity whose motion drives it ("" for the entity itself, which moves with its
    /// parent).
    pub of: String,
    /// Set this to push it once, whatever it is doing: -0.3 flattens it (a button pressed, a
    /// hit), 0.3 stretches it. The sim clears it.
    pub kick: f32,
    /// How stretched it is now, as a share of its height (written by the sim).
    pub stretch: f32,
    /// How fast that changes (written by the sim).
    pub speed: f32,
    /// Its scale at rest, captured from the Transform on the first tick. Clear it to re-capture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rest: Option<[f32; 3]>,
    /// Its height in the world last tick, and how fast that changed (written by the sim).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seen: Option<[f32; 2]>,
}
impl Component for Squash {
    const NAME: &'static str = "Squash";
}
impl Default for Squash {
    fn default() -> Self {
        Squash {
            amount: 1.0,
            frequency_hz: 5.0,
            damping: 0.3,
            limit: 0.4,
            of: String::new(),
            kick: 0.0,
            stretch: 0.0,
            speed: 0.0,
            rest: None,
            seen: None,
        }
    }
}

/// System: springs every [`Squash`]. Runs after everything has moved.
pub fn squash(world: &mut World) {
    if world.view::<Squash>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let ids = sorted(&world.view::<Squash>());
    for e in ids {
        let mut s = world.get::<Squash>(e).unwrap();
        let before = s.clone();
        let from = if s.of.is_empty() { Some(e) } else { find(world, &s.of) };
        let Some(mut t) = world.get::<Transform>(e) else { continue };
        let Some(from) = from else { continue };
        let y = world_pose(&world.view::<Transform>(), &world.view::<Parent>(), from).translation.y;
        let [old_y, old_rise] = s.seen.unwrap_or([y, 0.0]);
        let mut rise = (y - old_y) / dt;
        // Put somewhere else, not moved there: no speed, and no blow either.
        let put = rise.abs() > 60.0;
        if put {
            rise = 0.0;
        }
        s.seen = Some([y, rise]);
        // A sudden change of speed is a blow (gravity's own pull isn't): stopping a fall flattens
        // it, being thrown up stretches it.
        let blow = if put { 0.0 } else { rise - old_rise };
        let amount = s.amount.max(0.0);
        if blow > 1.0 {
            s.speed += blow.min(15.0) * amount * if old_rise < -0.5 { -1.0 } else { 0.7 };
        }
        s.stretch += std::mem::take(&mut s.kick);
        let limit = s.limit.clamp(0.0, 0.9);
        let goal = (rise.abs() * 0.01 * amount).min(0.12);
        let w = s.frequency_hz.max(0.1) * std::f32::consts::TAU;
        // Small steps keep a stiff spring steady at any tick rate.
        let steps = (w * dt * 4.0).ceil().clamp(1.0, 32.0);
        let h = dt / steps;
        for _ in 0..steps as u32 {
            s.speed += ((goal - s.stretch) * w * w - 2.0 * s.damping.max(0.0) * w * s.speed) * h;
            s.stretch += s.speed * h;
        }
        if s.stretch.abs() > limit {
            (s.stretch, s.speed) = (s.stretch.clamp(-limit, limit), 0.0);
        }
        if (s.stretch - goal).abs() < 1e-4 && s.speed.abs() < 1e-3 {
            (s.stretch, s.speed) = (goal, 0.0);
        }
        let rest = *s.rest.get_or_insert(t.scale.to_array());
        let tall = 1.0 + s.stretch;
        let wide = 1.0 / tall.sqrt();
        let scale = Vec3::from_array(rest) * Vec3::new(wide, tall, wide);
        if scale != t.scale {
            t.scale = scale;
            world.insert(e, t);
        }
        if s != before {
            world.insert(e, s);
        }
    }
}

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

/// System: runs each body of water's clock (`WaterBody::clock`), which lives there as the wind's does.
pub fn water(world: &mut World) {
    if world.view::<WaterBody>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt) as f64;
    let mut waters = world.view_mut::<WaterBody>();
    for e in sorted(&waters) {
        if waters.get(e).is_some_and(|w| w.visible && w.speed > 0.0) {
            let w = waters.get_mut(e).unwrap();
            w.clock += dt * w.speed as f64;
        }
    }
}

/// System: runs the wind's clock (`Wind::clock`) while it blows on something that sways or a cloth. It lives in the
/// component so that captures and viewers, which get copies of components alone, see the wind too;
/// and it stands still when it moves nothing, so a still view stays one.
pub fn wind(world: &mut World) {
    if world.view::<Sway>().is_empty() && world.view::<velay_core::Cloth>().is_empty() {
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
