//! What lies on and in a material beyond colour, roughness and metal ([`Surface`]): a coat of
//! lacquer, the sheen of cloth, brushed metal, a soap film, a leaf's glow, wet, snow and wear.

use serde::{Deserialize, Serialize};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_black(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

/// The finer make-up of a material (`Material::surface`). Every part is off by default; name only
/// what the material has. On a mesh asset it is laid over the asset's own materials, which are
/// kept (as with `tint`), so `{"surface": {"wet": 0.8}}` rains on a finished model.
///
/// A material with a surface also keeps the light that bounces about inside rough metal (which a
/// plain one loses, going too dark) and steadies the glitter of fine bumps far away.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Surface {
    /// A clear lacquer over everything, 0 to 1: car paint, varnished wood, a glazed pot.
    #[serde(skip_serializing_if = "is_zero")]
    pub coat: f32,
    /// How rough the lacquer is.
    #[serde(skip_serializing_if = "is_zero")]
    pub coat_roughness: f32,
    /// The colour of a soft glow at grazing angles, linear RGB, as velvet and other cloth have.
    #[serde(skip_serializing_if = "is_black")]
    pub sheen: [f32; 3],
    /// How wide the sheen spreads: 0.2 satin, 0.5 velvet, 0.9 dusty wool.
    #[serde(skip_serializing_if = "is_half")]
    pub sheen_roughness: f32,
    /// Stretches highlights across the brushing, -1 to 1: brushed metal, hair, a record. The
    /// grain runs along the texture's u axis, turned by `grain_deg`; a negative value stretches
    /// them the other way.
    #[serde(skip_serializing_if = "is_zero")]
    pub anisotropy: f32,
    /// Turns the grain of `anisotropy`, in degrees.
    #[serde(skip_serializing_if = "is_zero")]
    pub grain_deg: f32,
    /// A thin film that colours reflections by the angle, 0 to 1: soap, oil on water, a beetle.
    #[serde(skip_serializing_if = "is_zero")]
    pub film: f32,
    /// How thick that film is, in nanometres (100 to 1000): each thickness has its own colours.
    #[serde(skip_serializing_if = "is_film_nm")]
    pub film_nm: f32,
    /// The colour of light that comes through from behind, linear RGB: a leaf against the sun,
    /// paper, a lampshade, an ear. For thin things; both faces of a leaf card light up.
    #[serde(skip_serializing_if = "is_black")]
    pub translucent: [f32; 3],
    /// How wet it is, 0 to 1: darker and shinier.
    #[serde(skip_serializing_if = "is_zero")]
    pub wet: f32,
    /// Standing water on level ground, 0 to 1: puddles that grow and join as it rises.
    #[serde(skip_serializing_if = "is_zero")]
    pub puddles: f32,
    /// Something lying on it: snow, moss, dust, sand.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cover: Option<Cover>,
    /// Paint rubbed off along the edges, showing what is underneath.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wear: Option<Wear>,
    /// Dirt gathered in the hollows, 0 to 1. The hollows come from the model's baked occlusion.
    #[serde(skip_serializing_if = "is_zero")]
    pub grime: f32,
    /// The colour of the dirt, linear RGB.
    #[serde(skip_serializing_if = "is_dirt")]
    pub grime_color: [f32; 3],
    /// Bumps from a height map.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relief: Option<Relief>,
    /// Above 0, the maps are laid on from the three sides of the world instead of by the mesh's
    /// own texture coordinates, repeating every this many metres: rocks, cliffs, terrain and
    /// anything without good coordinates. The pattern stays put in the world, so leave it off
    /// what moves.
    #[serde(skip_serializing_if = "is_zero")]
    pub triplanar: f32,
    /// Breaks up a repeating texture, 0 or 1 (off or on): the maps are laid in patches, each
    /// shifted, and blended. For ground seen from afar. It reads each map three times.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub untile: bool,
}

const FILM_NM: f32 = 400.0;
const DIRT: [f32; 3] = [0.09, 0.07, 0.05];

fn is_half(v: &f32) -> bool {
    *v == 0.5
}
fn is_film_nm(v: &f32) -> bool {
    *v == FILM_NM
}
fn is_dirt(v: &[f32; 3]) -> bool {
    *v == DIRT
}

impl Default for Surface {
    fn default() -> Self {
        Surface {
            coat: 0.0,
            coat_roughness: 0.0,
            sheen: [0.0; 3],
            sheen_roughness: 0.5,
            anisotropy: 0.0,
            grain_deg: 0.0,
            film: 0.0,
            film_nm: FILM_NM,
            translucent: [0.0; 3],
            wet: 0.0,
            puddles: 0.0,
            cover: None,
            wear: None,
            grime: 0.0,
            grime_color: DIRT,
            relief: None,
            triplanar: 0.0,
            untile: false,
        }
    }
}

/// Something that has settled on a surface from above ([`Surface::cover`]). It thickens with
/// `amount` from the level parts outward, with a ragged edge fixed in the world. Raise `amount`
/// over time and snow falls, or moss grows. The defaults are snow; moss is about
/// `{"color": [0.06, 0.11, 0.02], "roughness": 0.95, "slope": 0.6, "breadth": 0.4}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Cover {
    /// 0 none, 1 everything that faces up enough for it.
    pub amount: f32,
    /// Linear RGB.
    pub color: [f32; 3],
    pub roughness: f32,
    /// How steep a face it still lies on: 0 level ground only, 1 right up to walls.
    pub slope: f32,
    /// The size of its patches, in metres.
    pub breadth: f32,
}

impl Default for Cover {
    fn default() -> Self {
        Cover { amount: 0.7, color: [0.86, 0.89, 0.94], roughness: 0.75, slope: 0.4, breadth: 0.6 }
    }
}

/// Wear along a model's outer edges ([`Surface::wear`]): bare metal through paint, pale wood
/// through varnish. The edges are found from how the surface bends on screen, so the model needs
/// rounded or bevelled ones: a cube's perfectly sharp edge has nothing to find.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Wear {
    /// 0 none, 1 worn well back from every edge.
    pub amount: f32,
    /// What shows through, linear RGB.
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for Wear {
    fn default() -> Self {
        Wear { amount: 0.6, color: [0.56, 0.55, 0.53], metallic: 1.0, roughness: 0.4 }
    }
}

/// Bumps read from a height map ([`Surface::relief`]): white high, black low. Tiled finely over a
/// material it is a detail map, the pores and grain seen up close; with `depth` the bumps also
/// shift against each other as the eye moves, as bricks and cobbles do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Relief {
    /// The height map's project path; its red channel is read.
    pub map: String,
    /// How many times it repeats for each repeat of the material's own texture.
    pub tiles: f32,
    /// How strongly the bumps bend the light, about 0 to 2.
    pub bump: f32,
    /// How deep the hollows look, as a share of one repeat of the map (parallax occlusion
    /// mapping): 0 (default) only shades the bumps; 0.03 to 0.08 gives brick joints depth. The
    /// outline of the mesh stays flat. It needs texture coordinates, so not with `triplanar`.
    #[serde(skip_serializing_if = "is_zero")]
    pub depth: f32,
}

impl Default for Relief {
    fn default() -> Self {
        Relief { map: String::new(), tiles: 1.0, bump: 1.0, depth: 0.0 }
    }
}
