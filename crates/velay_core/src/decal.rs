//! [`Decal`]: pictures laid onto whatever surfaces they touch.

use crate::builtin::Material;
use crate::component::Component;
use serde::{Deserialize, Serialize};

/// The outline of a [`Decal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecalShape {
    /// Its whole box.
    #[default]
    Rect,
    /// The largest ellipse in it: a stain, a puddle, a scorch mark, with no picture needed.
    Round,
}

/// A picture laid onto the surfaces it touches: a stain, a crack, a poster, moss, a bullet hole, road
/// paint, blood. It is thrown along its entity's -Y from a box round the entity, so one that isn't
/// turned lies on the ground as a `plane` would, and one turned 90 degrees about X goes on a wall that
/// faces +Z. It follows the shape under it, round corners and over bumps, and is lit as a part of it.
///
/// It lies on meshes (primitives, models, built geometry), [`crate::Terrain`] and [`crate::Road`],
/// also while they move past it; not on skinned figures, cloth, scattered plants or splats, nor on
/// what is cut out (`alpha_cutoff`) or fading (`opacity` below 1). A click on it lands on what is under
/// it. What it is thrown on is clipped to the box on the CPU when either changes, so hundreds that stay put cost
/// little more than their pixels. Give one that hangs on something moving a `Parent`, and `on`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Decal {
    /// How large it is across and along (the entity's x and z), in metres.
    pub size: [f32; 2],
    /// How far above and below the entity it reaches for a surface, in metres, both together. Keep it
    /// thin, or it goes through to what is behind.
    pub depth: f32,
    /// What it is made of. The alpha of `texture`, `base_color` and `tint`, times `opacity`, says how
    /// much it covers, evenly blended; `emissive` glows by as much.
    pub material: Material,
    pub shape: DecalShape,
    /// How much of the way from its middle to its edge it fades out over, 0 (default, a clean edge)
    /// to 1.
    #[serde(skip_serializing_if = "is_nothing")]
    pub soft: f32,
    /// Surfaces that lean further than this from facing it are left bare, in degrees: 75 by default,
    /// so a stain on a floor doesn't smear down the side of a step.
    pub max_angle: f32,
    /// The name of the one entity it lies on, with what hangs from that. Empty (default): everything.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub on: String,
    /// Where decals overlap, the higher goes on top.
    #[serde(skip_serializing_if = "is_first")]
    pub order: i32,
    #[serde(skip_serializing_if = "is_shown")]
    pub visible: bool,
}
impl Component for Decal {
    const NAME: &'static str = "Decal";
}

fn is_nothing(v: &f32) -> bool {
    *v == 0.0
}
fn is_first(v: &i32) -> bool {
    *v == 0
}
fn is_shown(v: &bool) -> bool {
    *v
}

impl Default for Decal {
    fn default() -> Self {
        Decal {
            size: [1.0; 2],
            depth: 0.5,
            material: Material::default(),
            shape: DecalShape::default(),
            soft: 0.0,
            max_angle: 75.0,
            on: String::new(),
            order: 0,
            visible: true,
        }
    }
}
