//! Open water ([`WaterBody`]): a pool, a lake, a river, the sea.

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
fn is_still(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// Water with a depth: level at the entity's origin, over whatever stands under it. The renderer
/// moves its surface in waves, bends the view through it, takes the light out of what lies deep,
/// draws foam where waves break and along the shore, throws the sun's caustics on the bottom, and
/// shows the world from under it when the camera dives. It needs no mesh: put a floor, a beach or
/// nothing under it. (`Reflection` is the plainer thing, a mirror laid on a flat mesh.)
///
/// Only the drawing moves: nothing floats on it by itself, and a tap finds what is under it.
/// Particles and splats under its surface don't show through it from above. Up to
/// four to a picture; it is left out of an orthographic view and a passthrough headset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct WaterBody {
    /// Metres along the entity's x and z, its origin in the middle. `[0, 0]` reaches the horizon.
    pub size: [f32; 2],
    pub waves: Waves,
    /// What deep water looks like by daylight, linear RGB. The colours it has least of are the
    /// ones it takes first out of what is seen through it.
    pub color: [f32; 3],
    /// How far one sees through it, in metres: 1 a pond, 6 (default) a lake, 25 a clear sea.
    pub clarity: f32,
    /// How many metres of it there are under its surface, for a camera down there. 0 (default) has no end;
    /// give it where the camera can also go under the bottom, as in a room below a pool.
    #[serde(skip_serializing_if = "is_zero")]
    pub depth: f32,
    /// How much it bends the view through it, 0 (not at all) to 1 (as water does).
    #[serde(skip_serializing_if = "is_one")]
    pub refraction: f32,
    /// The small ripples on it, 0 (glass) to about 1 (a breeze).
    pub ripples: f32,
    /// White water where waves break and where it meets something, 0 to 1.
    pub foam: f32,
    /// Lines of foam that roll in over the shallows, 0 (none) to 1: for a beach.
    #[serde(skip_serializing_if = "is_zero")]
    pub shore: f32,
    /// The net of sunlight on what lies under it, 0 to 1.
    pub caustics: f32,
    /// Which way and how fast its ripples and foam are carried, along the world's x and z in
    /// metres a second: a river's current.
    #[serde(skip_serializing_if = "is_still")]
    pub flow: [f32; 2],
    /// A picture of the current, a project path, laid over the whole `size`: red is the way along
    /// the entity's x and green along its z, half (128) standing still and 255 one metre a second
    /// times `flow_speed`. Water turns round a rock or an outer bend by it. Added to `flow`. Left
    /// out where `size` has no end.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub flow_map: String,
    /// Metres a second at the strongest `flow_map` can show.
    #[serde(skip_serializing_if = "is_one")]
    pub flow_speed: f32,
    /// How fast all of it moves against real water. 0 holds it still.
    #[serde(skip_serializing_if = "is_one")]
    pub speed: f32,
    /// How long it has moved, in seconds times `speed`. The simulation runs it.
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub clock: f64,
    pub visible: bool,
}

impl Default for WaterBody {
    fn default() -> Self {
        WaterBody {
            size: [20.0, 20.0],
            waves: Waves::default(),
            color: [0.015, 0.09, 0.12],
            clarity: 6.0,
            depth: 0.0,
            refraction: 1.0,
            ripples: 0.4,
            foam: 0.5,
            shore: 0.0,
            caustics: 0.6,
            flow: [0.0; 2],
            flow_map: String::new(),
            flow_speed: 1.0,
            speed: 1.0,
            clock: 0.0,
            visible: true,
        }
    }
}

impl Component for WaterBody {
    const NAME: &'static str = "WaterBody";
}

/// The waves on a [`WaterBody`]. They run at the speed real ones of their length do.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Waves {
    /// Metres from trough to crest of the highest: 0.05 a pool, 0.3 a lake, 2 the open sea. 0 is
    /// flat.
    pub height: f32,
    /// Metres from crest to crest of the longest. Waves higher than a seventh of it break.
    pub length: f32,
    /// Where they run to, in degrees about y: 0 is toward +x, 90 toward +z (as `Wind`).
    #[serde(skip_serializing_if = "is_zero")]
    pub heading_deg: f32,
    /// How sharp their crests are, 0 (round swell) to 1 (peaked, about to break).
    pub choppy: f32,
    /// A whole sea of them, thousands of waves worked out from how wind raises water, instead of
    /// the eight a pool or lake makes do with. It costs the processor more.
    #[serde(skip_serializing_if = "is_false")]
    pub sea: bool,
}

impl Default for Waves {
    fn default() -> Self {
        Waves { height: 0.1, length: 4.0, heading_deg: 0.0, choppy: 0.5, sea: false }
    }
}
