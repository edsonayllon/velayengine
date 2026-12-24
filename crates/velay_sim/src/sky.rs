//! The day passing: [`TimeOfDay`].

use crate::util::sorted;
use velay_core::{Air, Atmosphere, Environment, Light, Time, TimeOfDay, Transform, World};

/// The air worked out for an atmosphere, kept while the atmosphere stays as it is.
struct WorkedAir(Atmosphere, Air);

/// System: moves each [`TimeOfDay`]'s clock on, and gives its light the place, colour and strength
/// of the sun (or the moon) at that hour. The renderer works the same light out from the hour, so
/// a world that hasn't ticked looks right too; this keeps the components true for whatever else
/// reads them.
pub fn time_of_day(world: &mut World) {
    if world.view::<TimeOfDay>().is_empty() {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let atmosphere = world.view::<Environment>().values().first().and_then(|e| e.atmosphere).unwrap_or_default();
    let key = |a: &Atmosphere| (a.haze, a.air, a.altitude);
    if world.resource::<WorkedAir>().is_none_or(|w| key(&w.0) != key(&atmosphere)) {
        world.insert_resource(WorkedAir(atmosphere, Air::new(&atmosphere)));
    }
    let lit: Vec<_> = {
        let air = &world.resource::<WorkedAir>().unwrap().1;
        let days = world.view::<TimeOfDay>();
        sorted(&days)
            .into_iter()
            .map(|e| {
                let mut day = *days.get(e).unwrap();
                day.hour = (day.hour + day.hours_per_second * dt).rem_euclid(24.0);
                (e, day, day.light(atmosphere.sun, air))
            })
            .collect()
    };
    for (e, day, light) in lit {
        if world.get::<TimeOfDay>(e).as_deref() != Some(&day) {
            world.insert(e, day);
        }
        let rotation = TimeOfDay::rotation(light.to_light);
        let mut at = world.get::<Transform>(e).map(|t| *t).unwrap_or_default();
        if at.rotation != rotation {
            at.rotation = rotation;
            world.insert(e, at);
        }
        let Some(mut l) = world.get::<Light>(e).map(|l| (*l).clone()) else { continue };
        if (l.color, l.intensity) != (light.color.to_array(), light.intensity) {
            (l.color, l.intensity) = (light.color.to_array(), light.intensity);
            world.insert(e, l);
        }
    }
}
