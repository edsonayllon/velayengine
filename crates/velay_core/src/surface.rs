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
    /// Clear, so that what is behind it shows through, bent ([`Glass`]): `{}` is window glass.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glass: Option<Glass>,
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
    /// How far the sun's light is kept out of the hollows too fine for its shadow map, 0 to 1: pores,
    /// pebbles, the weave of a cloth. They come from the material's occlusion map, and the lower the sun the
    /// more they hold. What they mirror goes by the same map: a polished hollow still gleams looked straight
    /// into, and is dark seen from the side.
    #[serde(skip_serializing_if = "is_zero")]
    pub micro_shadow: f32,
    /// Makes a ball an eye that looks along its own +z ([`Eye`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eye: Option<Eye>,
    /// Metres up from the `Terrain` it stands on over which it takes on the ground's colour and lie, with a ragged
    /// edge: a boulder, a root or an old wall then grows out of the land and doesn't just stand on it. About
    /// 0.3 for stones; 0 (default) is off. It goes by the first terrain in the world, and by none else.
    #[serde(skip_serializing_if = "is_zero")]
    pub into_ground: f32,
    /// The colours at the mesh's vertices (a file's `COLOR_0`, or `MeshGeometry.colors`) don't colour it but say
    /// where what lies on it goes, 0 to 1: red how much of `cover`, green of `wear` and `grime`, blue of `wet` and
    /// `puddles`. Paint them in any modelling tool, or work them out.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub corners_place: bool,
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
            glass: None,
            wet: 0.0,
            puddles: 0.0,
            cover: None,
            wear: None,
            grime: 0.0,
            grime_color: DIRT,
            relief: None,
            micro_shadow: 0.0,
            eye: None,
            into_ground: 0.0,
            corners_place: false,
            triplanar: 0.0,
            untile: false,
        }
    }
}

/// Clear stuff ([`Surface::glass`]): window glass, a bottle, ice, a lens, a jelly. The material's
/// `base_color` tints what is seen through it, `frost` blurs that, and it mirrors as any smooth thing
/// does. (The material's `roughness` is that of what isn't clear of it.) With `coat` or `film` it is lacquered, or a soap
/// bubble.
///
/// What shows through is looked up in the finished picture of everything that isn't clear, so a clear
/// thing doesn't show another behind it, nor water in front of it, and near the picture's edge it can
/// show only what the picture holds. It casts no shadow once it is more than half clear. Particles are
/// drawn over it. Over passthrough it is a stipple instead, and a planar mirror leaves it out.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Glass {
    /// How clear it is, 0 to 1: the rest is a solid of its colour, as in milk glass.
    pub clear: f32,
    /// How strongly it bends light (its index of refraction): 1 not at all, 1.33 water, 1.5 (default)
    /// glass, 2.4 diamond. The more, the more it mirrors too.
    pub bend: f32,
    /// How far light goes through it, in metres: how much what is behind it is shifted. Little for a
    /// pane (0.01, the default) or a bubble (0), about its breadth for a solid ball.
    pub thickness: f32,
    /// How rough it is, 0 to 1: 0 (the default) polished, 0.3 a bathroom window, 0.6 thick ice.
    #[serde(skip_serializing_if = "is_zero")]
    pub frost: f32,
    /// How far it spreads colours apart, 0 to 1: crystal, a prism.
    #[serde(skip_serializing_if = "is_zero")]
    pub rainbow: f32,
}

impl Default for Glass {
    fn default() -> Self {
        Glass { clear: 1.0, bend: 1.5, thickness: 0.01, frost: 0.0, rainbow: 0.0 }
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
    /// With a `relief` map: 1 settles in its hollows first and on its tops last (snow between cobbles,
    /// sand in a wall's joints), -1 on its tops first. 0 (default) takes no notice of it.
    #[serde(skip_serializing_if = "is_zero")]
    pub hollows: f32,
}

/// The eye of a person or a beast ([`Surface::eye`]), painted on a ball: a white (the material's own
/// colour and texture) round an iris that lies under a clear, bulging cornea, so that it shifts and gleams as
/// the eye turns. Turn the ball and it looks another way; patch `pupil` and it opens in the dark.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Eye {
    /// The iris, linear RGB.
    pub color: [f32; 3],
    /// How broad the iris is, as a share of the ball: 0.5 a person's, 0.9 a dog's or a bird's.
    pub iris: f32,
    /// How broad the pupil is, as a share of the iris: 0.2 in the sun, 0.4 (default), 0.8 in the dark.
    pub pupil: f32,
    /// A cat's slit instead of a round pupil, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub slit: f32,
    /// How red the white is towards its edges, 0 to 1: tired, crying.
    #[serde(skip_serializing_if = "is_zero")]
    pub red: f32,
}

impl Default for Eye {
    fn default() -> Self {
        Eye { color: [0.11, 0.2, 0.3], iris: 0.5, pupil: 0.4, slit: 0.0, red: 0.0 }
    }
}

impl Default for Cover {
    fn default() -> Self {
        Cover { amount: 0.7, color: [0.86, 0.89, 0.94], roughness: 0.75, slope: 0.4, breadth: 0.6, hollows: 0.0 }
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
