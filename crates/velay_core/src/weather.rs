//! The weather over the whole world: clouds with a depth, rain, snow, fog, gusts, lightning and the
//! shimmer of hot ground.

use crate::component::Component;
use serde::{Deserialize, Serialize};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_one(v: &f32) -> bool {
    *v == 1.0
}
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}
fn is_unmoved(v: &[f64; 2]) -> bool {
    *v == [0.0; 2]
}
fn is_origin(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

/// The weather. Put it on one entity: every outdoor surface then gets wet, whitens and is shaded by
/// passing clouds by itself, and what stands under a roof stays dry.
///
/// Set `now` for weather that is there at once. To let it turn, set `next` and `seconds`: `now` moves
/// there evenly, `next` is taken away and a `weather_turned` event says it has arrived.
///
/// An orthographic camera, a passthrough headset and a view with Gaussian splats show none of the
/// sky's part of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Weather {
    pub now: Conditions,
    /// What it is turning into. None (default): it stays as it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<Conditions>,
    /// How many seconds are left until `now` is `next`. 0 is at once.
    #[serde(skip_serializing_if = "is_zero")]
    pub seconds: f32,
    /// How high the clouds' flat undersides are (world y, metres).
    pub cloud_base: f32,
    /// How tall they grow, in metres: 300 a flat sheet, 900 fair-weather heaps, 3000 towers.
    pub cloud_depth: f32,
    /// How wide a cloud and the gap beside it are, in metres.
    pub cloud_breadth: f32,
    /// How thick they are to light: 1 (default) is a white heap with a grey underside, 0.05 a veil the
    /// sun shines through.
    #[serde(skip_serializing_if = "is_one")]
    pub cloud_density: f32,
    /// How many seconds a downpour takes to soak the ground, or heavy snow to cover it. Drying, and
    /// rain washing snow away, take four times as long.
    pub settle: f32,
    /// How wet the ground is, 0 to 1. Rain raises it and dry weather lets it dry, or set it.
    #[serde(skip_serializing_if = "is_zero")]
    pub wet: f32,
    /// How much snow lies, 0 to 1 (all white). It stays until it rains, or set it.
    #[serde(skip_serializing_if = "is_zero")]
    pub lying: f32,
    /// How long the weather has gone on, in seconds. The simulation runs it, and what follows.
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub clock: f64,
    /// How far the wind has blown since then, along x and z (metres, near the ground).
    #[serde(skip_serializing_if = "is_unmoved")]
    pub drift: [f64; 2],
    /// How brightly the last lightning still lights the sky, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub flash: f32,
    /// Where it struck, along x and z (world, metres).
    #[serde(skip_serializing_if = "is_origin")]
    pub strike: [f32; 2],
    /// The seconds until each flash that has been seen is heard.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub thunder: Vec<f32>,
}

/// One kind of weather. All 0 is a clear, still day.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Conditions {
    /// How much of the sky clouds cover: 0 none, 0.4 fair, 0.7 mostly cloudy, 1 overcast.
    pub clouds: f32,
    /// 0 to 1: 0.1 a drizzle, 0.4 rain, 1 a downpour. It falls whatever `clouds` says.
    #[serde(skip_serializing_if = "is_zero")]
    pub rain: f32,
    /// 0 to 1: 0.2 a few flakes, 1 thick snow.
    #[serde(skip_serializing_if = "is_zero")]
    pub snow: f32,
    /// 0 to 1, on top of the `Environment`'s own fog and in its colour: 0.3 haze, 1 dense (what is
    /// a hundred metres off is lost).
    #[serde(skip_serializing_if = "is_zero")]
    pub fog: f32,
    /// How much harder it blows than `Environment.wind` says: 1 twice as hard, 3 a storm. Moves the
    /// clouds, slants the rain and bends what has a `Sway`.
    #[serde(skip_serializing_if = "is_zero")]
    pub gusts: f32,
    /// Flashes of lightning a minute. Each emits `lightning` with its `distance` in metres, and
    /// `thunder` when the sound would arrive, both on this entity: an `AudioSource` here with
    /// `play_on_event: "thunder"` is a storm.
    #[serde(skip_serializing_if = "is_zero")]
    pub lightning: f32,
    /// How much hot ground makes the distance shimmer, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub heat: f32,
}

impl Default for Weather {
    fn default() -> Self {
        Weather {
            now: Conditions { clouds: 0.4, ..Default::default() },
            next: None,
            seconds: 0.0,
            cloud_base: 1200.0,
            cloud_depth: 900.0,
            cloud_breadth: 2500.0,
            cloud_density: 1.0,
            settle: 30.0,
            wet: 0.0,
            lying: 0.0,
            clock: 0.0,
            drift: [0.0; 2],
            flash: 0.0,
            strike: [0.0; 2],
            thunder: Vec::new(),
        }
    }
}

impl Component for Weather {
    const NAME: &'static str = "Weather";
}

impl Conditions {
    /// This with every share of `to` in it, 0 none and 1 all.
    pub fn toward(&self, to: &Conditions, share: f32) -> Conditions {
        let mix = |a: f32, b: f32| if share >= 1.0 { b } else { a + (b - a) * share };
        Conditions {
            clouds: mix(self.clouds, to.clouds),
            rain: mix(self.rain, to.rain),
            snow: mix(self.snow, to.snow),
            fog: mix(self.fog, to.fog),
            gusts: mix(self.gusts, to.gusts),
            lightning: mix(self.lightning, to.lightning),
            heat: mix(self.heat, to.heat),
        }
    }
}

impl Weather {
    /// How closed the sky is, 0 (open: the sun is only hidden by one cloud at a time) to 1 (all grey).
    pub fn overcast(&self) -> f32 {
        let c = ((self.now.clouds - 0.55) / 0.4).clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c) * self.opacity()
    }

    /// How much light a cloud keeps back, 0 to 1: by how thick and how tall it is.
    pub fn opacity(&self) -> f32 {
        1.0 - (-0.011 * self.cloud_density.max(0.0) * self.cloud_depth.max(0.0)).exp()
    }

    /// How fast the wind near the ground carries rain, snow and clouds, in metres a second along x
    /// and z.
    pub fn wind(&self, wind: &crate::Wind) -> [f32; 2] {
        // A light breeze is some 3 m/s.
        let speed = 3.0 * wind.strength.max(0.0) * wind.speed.max(0.0) * (1.0 + self.now.gusts.max(0.0));
        let way = wind.heading_deg.to_radians();
        let (x, z) = (crate::exact::cos(way), crate::exact::sin(way));
        [x * speed, z * speed]
    }
}
