//! The weather turning ([`Weather`]): what falls lies or dries, the wind carries the clouds on, and
//! lightning strikes.

use crate::events::emit;
use crate::util::{sorted, world_pose};
use serde_json::json;
use velay_core::{Environment, Parent, Time, Transform, Weather, World, exact};

/// Metres sound goes in a second.
const SOUND: f32 = 340.0;
/// How near and how far lightning strikes, in metres.
const STRIKES: (f32, f32) = (400.0, 4000.0);

/// System: moves each [`Weather`] on by a tick. Its clocks live in the component, as the wind's
/// does, and none of it reads anything but the component and the tick, so a run plays back the same.
pub fn weather(world: &mut World) {
    if world.view::<Weather>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let wind = world.view::<Environment>().values().first().map(|e| e.wind.clone()).unwrap_or_default();
    let all: Vec<_> = {
        let view = world.view::<Weather>();
        sorted(&view).into_iter().map(|e| (e, view.get(e).unwrap().clone())).collect()
    };
    for (e, mut w) in all {
        let mut said = Vec::new();
        if let Some(next) = w.next {
            // An even way there: the share of what is left that this tick is.
            w.now = w.now.toward(&next, if w.seconds > dt { dt / w.seconds } else { 1.0 });
            w.seconds = (w.seconds - dt).max(0.0);
            if w.seconds == 0.0 {
                w.next = None;
                said.push(("weather_turned", json!({})));
            }
        }
        w.clock += dt as f64;
        let blown = w.wind(&wind);
        w.drift = [w.drift[0] + (blown[0] * dt) as f64, w.drift[1] + (blown[1] * dt) as f64];

        let (rain, snow) = (w.now.rain.clamp(0.0, 1.0), w.now.snow.clamp(0.0, 1.0));
        let pace = dt / w.settle.max(0.01);
        // A drizzle soaks the ground too, only slower, and it never gets past damp.
        let soaks = (rain * 2.0).min(1.0);
        w.wet = if w.wet < soaks { (w.wet + rain * pace).min(soaks) } else { (w.wet - pace * 0.25).max(soaks) };
        w.lying = if snow > 0.0 { (w.lying + snow * pace).min(1.0) } else { (w.lying - rain * pace * 0.25).max(0.0) };

        // A flash flickers out in about a third of a second.
        w.flash *= exact::exp(-dt * 9.0);
        if w.flash < 0.01 {
            w.flash = 0.0;
        }
        for t in &mut w.thunder {
            *t -= dt;
        }
        let heard = w.thunder.iter().filter(|t| **t <= 0.0).count();
        w.thunder.retain(|t| *t > 0.0);
        said.extend((0..heard).map(|_| ("thunder", json!({}))));
        let roll = Rolls(w.clock.to_bits() ^ e.0);
        if w.now.lightning > 0.0 && roll.at(0) < w.now.lightning / 60.0 * dt {
            let distance = STRIKES.0 + (STRIKES.1 - STRIKES.0) * roll.at(1);
            let way = roll.at(2) * std::f32::consts::TAU;
            let (x, z) = (exact::cos(way), exact::sin(way));
            let from = {
                let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
                let at = world_pose(&transforms, &parents, e).translation;
                [at.x, at.z]
            };
            w.strike = [from[0] + x * distance, from[1] + z * distance];
            w.flash = 1.0;
            w.thunder.push(distance / SOUND);
            said.push(("lightning", json!({"distance": distance, "at": w.strike})));
        }
        world.insert(e, w);
        for (kind, data) in said {
            emit(world, kind, Some(e), data);
        }
    }
}

/// Even numbers from 0 to 1 that follow from a seed.
struct Rolls(u64);

impl Rolls {
    fn at(&self, i: u64) -> f32 {
        // (SplitMix64.)
        let mut z = self.0.wrapping_add((i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}
