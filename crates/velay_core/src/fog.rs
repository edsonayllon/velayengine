//! Air that light shines in: [`LitFog`] over the whole world and [`FogVolume`] in one place.

use crate::component::Component;
use serde::{Deserialize, Serialize};

/// Fog that is lit as things are ([`crate::Environment::lit_fog`]): the sun falls through it in shafts
/// past whatever casts a shadow, lamps glow in it and spots draw their cones, coloured light colours
/// it. `Environment::fog_density` only fades the distance into one colour, and both may be used.
///
/// The air in front of the camera is divided into a grid of 160 cells across and 64 deep, finer near
/// the camera, so its cost hardly depends on the size of the picture. Lamps are kept back only by the
/// shadows they cast (`Light::cast_shadows`, `Environment::lamp_shadows`): one without shines through
/// walls. Particles are drawn over it. Not in orthographic views, over passthrough, on a planar
/// mirror's picture, from under water or in a world with splats.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LitFog {
    /// How much a metre of it hides: 0.005 a clear evening's haze, 0.02 (default) a misty morning, 0.1
    /// thick fog. 0 leaves only the world's [`FogVolume`]s.
    pub density: f32,
    /// The colour it scatters light with.
    pub color: [f32; 3],
    /// The height (world y, metres) it lies up to at its full density, when `falloff` thins it above.
    pub base: f32,
    /// How many metres up it thins to a third over. 0 (default): the same at every height.
    pub falloff: f32,
    /// How much more light it throws onward than back, 0 (every way alike) to 0.9: at 0.6 (default) it
    /// glows looking toward a light and is pale looking away.
    pub onward: f32,
    /// How strongly the light of the sky, or the baked light of [`crate::LightProbes`], fills it.
    /// Indoors with no baked light, about 0.1: the sky doesn't reach in there.
    pub ambient: f32,
    /// How strongly the sun and moon light it, and the lamps.
    pub sun: f32,
    pub lamps: f32,
    /// How broken into drifting clouds it is: 0 (default) even, 1 clear air between them.
    pub patches: f32,
    /// How broad one of those is, in metres.
    pub breadth: f32,
    /// Where they drift, in metres a second along x and z. While they do every frame is drawn afresh.
    pub drift: [f32; 2],
    /// How far from the camera it is worked out, in metres; past that it gets no thicker. The shorter,
    /// the finer: 20 for a room, 80 (default) for a street.
    pub reach: f32,
}

impl Default for LitFog {
    fn default() -> Self {
        LitFog {
            density: 0.02,
            color: [1.0; 3],
            base: 0.0,
            falloff: 0.0,
            onward: 0.6,
            ambient: 1.0,
            sun: 1.0,
            lamps: 1.0,
            patches: 0.0,
            breadth: 8.0,
            drift: [0.3, 0.1],
            reach: 80.0,
        }
    }
}

/// The outline of a [`FogVolume`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FogShape {
    #[default]
    Box,
    /// The largest ellipsoid in the box.
    Round,
}

/// Fog in one place, lit as [`LitFog`] is and on top of it: steam over a grate, a swamp's green breath,
/// smoke under a ceiling, a glowing haze round a portal. It fills a box round its entity, turned and
/// scaled with it, and works with or without `Environment::lit_fog`, whose other settings it shares.
/// The 16 nearest the camera are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FogVolume {
    /// How large the box is, in metres.
    pub size: [f32; 3],
    pub shape: FogShape,
    /// How much a metre of it hides, in its middle. Below 0 it thins the fog that is there: a clear room
    /// in a foggy street.
    pub density: f32,
    /// How much of the way from its middle to its edge it thins out over, 0 to 1.
    pub soft: f32,
    pub color: [f32; 3],
    /// Light it gives off itself, as bright as a surface with this `emissive` where it is too thick to
    /// see through.
    #[serde(skip_serializing_if = "is_black")]
    pub glow: [f32; 3],
    #[serde(skip_serializing_if = "is_shown")]
    pub visible: bool,
}
impl Component for FogVolume {
    const NAME: &'static str = "FogVolume";
}

fn is_black(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}
fn is_shown(v: &bool) -> bool {
    *v
}

impl Default for FogVolume {
    fn default() -> Self {
        FogVolume {
            size: [4.0, 2.0, 4.0],
            shape: FogShape::Box,
            density: 0.3,
            soft: 0.5,
            color: [1.0; 3],
            glow: [0.0; 3],
            visible: true,
        }
    }
}
