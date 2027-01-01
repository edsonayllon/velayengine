//! Components every Velay world understands. Every field has a default, so an agent can write
//! `{"Transform": {"translation": [0, 1, 0]}}` and leave out the rest.

use crate::component::Component;
use crate::entity::EntityId;
use crate::world::World;
use glam::{EulerRot, Mat4, Quat, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

pub(crate) fn register_builtins(w: &mut World) {
    w.register::<Transform>();
    w.register::<Parent>();
    w.register::<MeshRenderer>();
    w.register::<MeshGeometry>();
    w.register::<Light>();
    w.register::<FigureLight>();
    w.register::<Camera>();
    w.register::<Environment>();
    w.register::<Tags>();
    w.register::<Pose>();
    w.register::<MorphWeights>();
    w.register::<Splat>();
    w.register::<ParticleEmitter>();
    w.register::<Sprite>();
    w.register::<UiText>();
    w.register::<UiPanel>();
    w.register::<UiImage>();
    w.register::<UiButton>();
    w.register::<crate::Language>();
    w.register::<crate::UiTranslate>();
    w.register::<UiScroll>();
    w.register::<UiFocusScope>();
    w.register::<UiKeep>();
    w.register::<NoPick>();
    w.register::<PatternSpace>();
    w.register::<UiWorld>();
    w.register::<UiPin>();
    w.register::<UiTextField>();
    w.register::<Store>();
    w.register::<UiStack>();
    w.register::<UiSlider>();
    w.register::<Auth>();
    w.register::<CloudSave>();
    w.register::<Net>();
    w.register::<LocalSave>();
    w.register::<UiSettings>();
    w.register::<Reflection>();
    w.register::<LightProbes>();
    w.register::<LightMap>();
    w.register::<LightPortal>();
    w.register::<ReflectionProbe>();
    w.register::<crate::water::WaterBody>();
    w.register::<crate::weather::Weather>();
    w.register::<crate::Cloth>();
    w.register::<crate::Decal>();
    w.register::<crate::FogVolume>();
    crate::flow::register(w);
    w.register::<crate::Trail>();
    w.register::<crate::DrawDistance>();
    w.register::<crate::Billboard>();
    w.register::<crate::Impostor>();
    w.register::<crate::Displace>();
    w.register::<crate::Trim>();
    w.register::<crate::Terrain>();
    w.register::<crate::Spline>();
    w.register::<crate::Road>();
    w.register::<crate::Scatter>();
    w.register::<crate::Layout>();
    w.register::<crate::FromLayout>();
    w.register::<Sway>();
    w.register::<Treads>();
    w.register::<CameraShake>();
    w.register::<HitStop>();
    w.register::<crate::TimeOfDay>();
    w.register::<crate::approve::Approved>();
}

macro_rules! component {
    ($t:ty, $name:literal) => {
        impl Component for $t {
            const NAME: &'static str = $name;
        }
    };
}

// ----- Transform -----

/// Position, rotation and scale relative to the parent (or the world if there is none).
///
/// `rotation` accepts a quaternion `[x, y, z, w]` or Euler angles in degrees `[pitch, yaw, roll]`
/// (applied yaw, then pitch, then roll). It is always written back as a quaternion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Transform {
    #[schemars(with = "[f32; 3]")]
    pub translation: Vec3,
    #[serde(with = "rotation_serde")]
    #[schemars(with = "Vec<f32>", description = "quaternion [x,y,z,w] or Euler degrees [pitch,yaw,roll]")]
    pub rotation: Quat,
    #[serde(with = "scale_serde")]
    #[schemars(with = "Vec<f32>", description = "[x,y,z] or a single uniform number")]
    pub scale: Vec3,
}
component!(Transform, "Transform");

impl Default for Transform {
    fn default() -> Self {
        Transform { translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE }
    }
}

impl Transform {
    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Transform { translation: Vec3::new(x, y, z), ..Default::default() }
    }

    pub fn with_scale(mut self, s: Vec3) -> Self {
        self.scale = s;
        self
    }

    pub fn with_rotation(mut self, r: Quat) -> Self {
        self.rotation = r;
        self
    }

    /// Rotates so that -Z points at `target`, the camera and light convention.
    pub fn looking_at(mut self, target: Vec3, up: Vec3) -> Self {
        self.rotation = look_rotation(target - self.translation, up);
        self
    }

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }
}

/// The rotation that turns -Z toward `dir`.
pub fn look_rotation(dir: Vec3, up: Vec3) -> Quat {
    let f = dir.normalize_or(Vec3::NEG_Z);
    let up = if f.cross(up).length_squared() < 1e-6 { Vec3::Z } else { up };
    let r = f.cross(up).normalize();
    let u = r.cross(f);
    Quat::from_mat3(&glam::Mat3::from_cols(r, u, -f)).normalize()
}

mod rotation_serde {
    use super::*;
    use serde::{Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(q: &Quat, s: S) -> Result<S::Ok, S::Error> {
        q.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Quat, D::Error> {
        let v: Vec<f32> = Vec::deserialize(d)?;
        match v.as_slice() {
            [x, y, z, w] => Ok(Quat::from_xyzw(*x, *y, *z, *w).normalize()),
            [pitch, yaw, roll] => {
                Ok(Quat::from_euler(EulerRot::YXZ, yaw.to_radians(), pitch.to_radians(), roll.to_radians()))
            }
            _ => Err(D::Error::custom("rotation must be [x,y,z,w] or [pitch,yaw,roll] degrees")),
        }
    }
}

mod scale_serde {
    use super::*;
    use serde::{Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum S {
            One(f32),
            Three([f32; 3]),
        }
        match S::deserialize(d) {
            Ok(S::One(f)) => Ok(Vec3::splat(f)),
            Ok(S::Three(a)) => Ok(Vec3::from_array(a)),
            Err(_) => Err(D::Error::custom("scale must be a number or [x,y,z]")),
        }
    }
}

// ----- Hierarchy -----

/// Makes this entity's transform relative to another entity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Parent {
    pub entity: EntityId,
}
component!(Parent, "Parent");

/// World-space matrices for every entity with a [`Transform`], following [`Parent`] links.
/// Cycles and missing parents fall back to the entity's local transform.
pub fn global_transforms(world: &World) -> FxHashMap<EntityId, Mat4> {
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let mut out: FxHashMap<EntityId, Mat4> = FxHashMap::default();
    out.reserve(transforms.len());
    fn resolve(
        e: EntityId,
        depth: u32,
        transforms: &crate::storage::SparseSet<Transform>,
        parents: &crate::storage::SparseSet<Parent>,
        out: &mut FxHashMap<EntityId, Mat4>,
    ) -> Mat4 {
        if let Some(m) = out.get(&e) {
            return *m;
        }
        let local = transforms.get(e).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY);
        let m = match parents.get(e) {
            Some(p) if depth < 64 && p.entity != e => resolve(p.entity, depth + 1, transforms, parents, out) * local,
            _ => local,
        };
        out.insert(e, m);
        m
    }
    for &e in transforms.entities() {
        resolve(e, 0, &transforms, &parents, &mut out);
    }
    out
}

/// One entity's matrix of [`global_transforms`], for a few entities of a world without working out
/// every other's.
pub fn global_transform(world: &World, e: EntityId) -> Mat4 {
    let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
    let local = |e| transforms.get(e).map_or(Mat4::IDENTITY, |t| t.matrix());
    let (mut at, mut m) = (e, local(e));
    // (Bounded, in case of a ring of parents.)
    for _ in 0..64 {
        let Some(p) = parents.get(at).filter(|p| p.entity != at) else { break };
        at = p.entity;
        m = local(at) * m;
    }
    m
}

// ----- Rendering -----

/// Built-in shapes. Dimensions are in meters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum Primitive {
    Cube {
        #[serde(default = "one3")]
        size: [f32; 3],
    },
    Sphere {
        #[serde(default = "half")]
        radius: f32,
    },
    Plane {
        #[serde(default = "ten2")]
        size: [f32; 2],
    },
    Capsule {
        #[serde(default = "quarter")]
        radius: f32,
        #[serde(default = "one")]
        height: f32,
    },
    Cylinder {
        #[serde(default = "half")]
        radius: f32,
        #[serde(default = "one")]
        height: f32,
    },
    Cone {
        #[serde(default = "half")]
        radius: f32,
        #[serde(default = "one")]
        height: f32,
    },
    Torus {
        #[serde(default = "half")]
        radius: f32,
        #[serde(default = "tube")]
        tube: f32,
    },
}

fn one() -> f32 {
    1.0
}
fn half() -> f32 {
    0.5
}
fn quarter() -> f32 {
    0.25
}
fn tube() -> f32 {
    0.15
}
fn one3() -> [f32; 3] {
    [1.0; 3]
}
fn ten2() -> [f32; 2] {
    [10.0; 2]
}

/// Where a mesh comes from: `{"shape": "cube", "size": [1, 1, 1]}` (a [`Primitive`]) or
/// `{"asset": "assets/hero.glb"}`.
#[derive(Clone, Debug, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum MeshSource {
    Primitive(Primitive),
    /// A mesh asset: a path in the project (`assets/hero.glb`) or a forge content hash (`forge:ab12…`).
    Asset {
        asset: String,
    },
}

/// By hand rather than `untagged`, so a wrong shape says what a right one looks like (an
/// untagged enum only reports "did not match any variant").
impl<'de> Deserialize<'de> for MeshSource {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        const FORMS: &str = "a mesh is {\"shape\": \"cube\"|\"sphere\"|\"plane\"|\"capsule\"|\"cylinder\"|\"cone\"|\"torus\", ...size fields} or {\"asset\": \"assets/x.glb\"}";
        let v = serde_json::Value::deserialize(d)?;
        if let Some(asset) = v.get("asset") {
            let asset = asset.as_str().ok_or_else(|| D::Error::custom("mesh \"asset\" must be a string path"))?;
            return Ok(MeshSource::Asset { asset: asset.into() });
        }
        if v.get("shape").is_some() {
            return Primitive::deserialize(v)
                .map(MeshSource::Primitive)
                .map_err(|e| D::Error::custom(format!("{e} ({FORMS})")));
        }
        Err(D::Error::custom(format!("got {v}; {FORMS}")))
    }
}

impl Default for MeshSource {
    fn default() -> Self {
        MeshSource::Primitive(Primitive::Cube { size: one3() })
    }
}

/// A physically based material. Colors are linear RGB(A) in 0..1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Material {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// Ignore lighting; draw `base_color` (plus `emissive`) as is. Unlit colours above 1 clip
    /// to white after tone mapping; for a glow that keeps its hue, use a lit material with a
    /// modest `emissive`.
    pub unlit: bool,
    /// Lit as a painting: three flat tones by how each part faces the sun (lit, halftone,
    /// shade) with crisp edges between them, and the sun's shadow taking the shade tone, so
    /// light and shade fall as shapes. For stylised props and clouds; on a model it applies to
    /// every part.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub painted: bool,
    /// Optional base-color texture (project path or forge hash). One too large to hold whole goes through
    /// `picture.cut` first, and its `.mosaic` file is named here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture: Option<String>,
    /// Multiplies the base color (linear RGBA). On a mesh asset, a material whose fields are all
    /// default except `tint` and `emissive` keeps the asset's own per-part materials (textures
    /// included), multiplies their colours by `tint` and adds `emissive` as a glow (so eyes, lips,
    /// hair and a painted face stay distinct); setting any other field replaces every part's
    /// material with this one (the override rule).
    #[serde(skip_serializing_if = "is_white")]
    pub tint: [f32; 4],
    /// Above 0, this mesh is a shadow catcher: it is not drawn itself, only the sun's shadows
    /// that fall on it, darkening whatever was drawn there at this strength (0..1; about 0.5
    /// reads well). Put it on the collider of a Gaussian-splat world, which can't receive light,
    /// so figures cast shadows on the painted ground, or behind an object that stands over a UI
    /// backdrop or the room in passthrough, which the shadow then darkens. It casts no shadow of
    /// its own.
    #[serde(skip_serializing_if = "is_zero")]
    pub shadow_catcher: f32,
    /// Texels whose alpha (texture alpha × `base_color` alpha) is below this are cut out, not
    /// drawn: a playing card's rounded corners, a leaf card. 0 (default) keeps every texel; 0.5
    /// suits most cut-outs. Picking cuts the same holes (shadows stay whole for now).
    #[serde(skip_serializing_if = "is_zero")]
    pub alpha_cutoff: f32,
    /// Veins running through the material (marble, veined stone). The pattern is solid: it is
    /// laid out in world space and each surface shows the slice of it that it cuts, so veins
    /// line up from one object to the next and carry on across a freshly cut face. A block made
    /// of many pieces reads as one stone. Things that move swim through the pattern, so leave
    /// it off them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub veins: Option<Veins>,
    /// How much of the surface is drawn, 1 (all of it, the default) down to 0 (none): below 1
    /// it thins out to an even stipple that shows what is behind it, so things can fade in and
    /// out, or stand as a faint presence, with no sorting and at no extra cost. A surface below
    /// full opacity casts no shadow.
    #[serde(skip_serializing_if = "is_one")]
    pub opacity: f32,
    /// Drawn as a see-through silhouette instead of a solid surface: a fill laid over what is
    /// behind it and an outline along its edges, as a headset draws a tracked hand over the
    /// real one (see [`Silhouette`]). Only its nearest surface shows; it is lit by nothing and
    /// casts no shadow.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette: Option<Silhouette>,
    /// The finer make-up of the material: lacquer, cloth sheen, brushing, a soap film, light
    /// through a leaf, wet, snow and moss, wear, dirt and bumps ([`crate::Surface`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<Box<crate::Surface>>,
}

/// A see-through silhouette ([`Material::silhouette`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Silhouette {
    /// The fill: linear RGB, and how much it covers what is behind it (alpha, 0 = clear). It is
    /// shaded by how squarely the surface faces the eye, so a see-through solid keeps its form.
    pub fill: [f32; 4],
    /// The outline: linear RGB, and how strongly it shows.
    pub outline: [f32; 4],
    /// How wide the outline is, 0..1: the share of the surface turning away from the eye that it
    /// covers (0.3 is a fine line along a finger).
    pub outline_width: f32,
}

impl Default for Silhouette {
    fn default() -> Self {
        Silhouette { fill: [0.0, 0.0, 0.0, 0.5], outline: [1.0, 1.0, 1.0, 0.9], outline_width: 0.3 }
    }
}

/// The veining of a [`Material`]: thin wandering lines in one colour over the base colour, with
/// a faint clouding of the stone between them. The pattern is solid and fixed in the world, unless
/// a [`PatternSpace`] carries it along with something that moves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Veins {
    /// The colour of the veins (linear RGB).
    pub color: [f32; 3],
    /// How strongly the veins show, 0..1.
    pub amount: f32,
    /// The spacing of the main veins, in metres.
    pub scale: f32,
    /// Drawn as broad, soft-edged patches instead of lines: drifts of colour across a surface,
    /// such as the dry, yellower grass and the deeper green that mottle a hillside. `color` then
    /// multiplies the surface where the patches lie (above 1 lightens it), and `scale` is about
    /// the breadth of one patch, in metres. The pattern is solid and laid out in world space, as
    /// the veins are.
    pub patches: bool,
}

impl Default for Veins {
    fn default() -> Self {
        Veins { color: [0.32, 0.35, 0.38], amount: 0.6, scale: 1.0, patches: false }
    }
}

fn is_white(c: &[f32; 4]) -> bool {
    *c == [1.0; 4]
}

impl Default for Material {
    fn default() -> Self {
        Material {
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.6,
            emissive: [0.0; 3],
            unlit: false,
            painted: false,
            shadow_catcher: 0.0,
            texture: None,
            tint: [1.0; 4],
            alpha_cutoff: 0.0,
            veins: None,
            opacity: 1.0,
            silhouette: None,
            surface: None,
        }
    }
}

impl Material {
    pub fn color(r: f32, g: f32, b: f32) -> Self {
        Material { base_color: [r, g, b, 1.0], ..Default::default() }
    }

    /// True when only `tint` differs from the default: on an asset, the asset's own materials
    /// are kept and tinted instead of replaced.
    pub fn is_tint_only(&self) -> bool {
        Material { tint: [1.0; 4], ..self.clone() } == Material::default()
    }

    /// True when only `tint`, `emissive` and `surface` differ from the default: on an asset, the
    /// asset's own materials are kept, tinted, given this emissive on top (see `tint`) and
    /// this surface over them.
    pub fn keeps_asset_materials(&self) -> bool {
        Material { tint: [1.0; 4], emissive: [0.0; 3], surface: None, ..self.clone() } == Material::default()
    }
}

/// Draws a mesh at this entity's transform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MeshRenderer {
    pub mesh: MeshSource,
    pub material: Material,
    pub cast_shadows: bool,
    pub visible: bool,
}
component!(MeshRenderer, "MeshRenderer");

/// The entity is drawn but never picked: pointers and raycasts (`velay_sim::pick`) pass through
/// its mesh, or its world-space panel (`UiWorld`), as if it weren't there (the studio's
/// click-to-select still sees it). For what shows where a pointer goes, or labels something,
/// rather than something to point at: an XR hand's beam and the cursor ring at its end (without
/// it, the beam blocks its own press on a world panel), a label floating by a controller, a hover
/// glow, a selection outline.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NoPick {}
component!(NoPick, "NoPick");

/// Solid patterns ([`Material::veins`], `patches` too) on this entity, and on everything parented
/// under it, are laid out in this entity's own space instead of the world's: they are measured in
/// its units and move, turn and scale with it. For an object built of many parts that is picked
/// up or turned as one (a block of stone in a headset player's hand): the veins still run from
/// part to part, and stay in the stone as it moves. The nearest one up the chain of [`Parent`]s
/// counts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PatternSpace {}
component!(PatternSpace, "PatternSpace");

/// Geometry built by game code, for shapes no primitive or asset file has: a surface grown from
/// the game's own state (a carved block, a terrain, a ribbon). An entity with this and a
/// `MeshRenderer` draws this geometry in place of the renderer's `mesh`, with its material.
/// Bump `version` whenever the arrays change; the renderer uploads the geometry again only then.
/// It casts and receives shadows like any static mesh. Picking and physics colliders don't see
/// it: test against the game's own state instead. (What the simulation builds, a cloth, a soft body or
/// the pieces of something broken, they do see.)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MeshGeometry {
    /// Vertex positions in the entity's local space, metres.
    pub positions: Vec<[f32; 3]>,
    /// One unit normal per vertex. Vertices without one face up.
    pub normals: Vec<[f32; 3]>,
    /// One texture coordinate per vertex (may be empty: all zero).
    pub uvs: Vec<[f32; 2]>,
    /// One colour per vertex, linear RGB (may be empty: all white), spread evenly between them. The material's
    /// own is multiplied by it, or with `Surface.corners_place` it says where what lies on the surface goes.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<[f32; 3]>,
    /// Triangles, three vertex indices each, counter-clockwise seen from outside.
    pub indices: Vec<u32>,
    /// Changes whenever the geometry does.
    pub version: u64,
    /// Above 0 the normals are worked out from the faces, and `normals` isn't read: faces that meet at less
    /// than this many degrees make a round surface, sharper edges stay edges, and broad faces count for more than
    /// narrow ones, so a bevelled block is flat with soft edges. 40 is right for most things.
    #[serde(skip_serializing_if = "is_zero")]
    pub smooth_deg: f32,
}
component!(MeshGeometry, "MeshGeometry");

impl Default for MeshRenderer {
    fn default() -> Self {
        MeshRenderer { mesh: MeshSource::default(), material: Material::default(), cast_shadows: true, visible: true }
    }
}

impl MeshRenderer {
    pub fn new(shape: Primitive, material: Material) -> Self {
        MeshRenderer { mesh: MeshSource::Primitive(shape), material, ..Default::default() }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    /// Like the sun: parallel rays along the entity's -Z.
    #[default]
    Directional,
    Point,
    /// A cone along the entity's -Z.
    Spot,
    /// A glowing rectangle, `Light::size` wide and tall, shining along the entity's -Z: a window,
    /// a softbox, a screen, a strip of tube light. Its highlights have its shape, and it lights
    /// softly from all its area: its shadows are sharp where things touch and widen with distance.
    /// The light itself isn't drawn; put an emissive mesh there.
    Rect,
}

/// What a [`Light::intensity`] is counted in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LightUnit {
    /// The engine's own scale (see `Light::intensity`).
    #[default]
    Scene,
    /// The light falling on a surface that faces it: noon sun 100 000, an overcast day 10 000, a
    /// full moon 0.25. For a point, spot or rectangle, measured a metre away.
    Lux,
    /// The light it gives out in all: a candle 12, a 60 W bulb 800, a car's headlamp 1500.
    Lumen,
    /// Its strength in the direction it shines.
    Candela,
    /// How bright its face looks (rectangles; elsewhere read as candela): a phone 500, a
    /// window onto daylight 5000.
    Nit,
}

fn is_scene(u: &LightUnit) -> bool {
    *u == LightUnit::Scene
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Light {
    pub kind: LightKind,
    /// Linear RGB.
    pub color: [f32; 3],
    /// Directional: lux-like scale (3 is a bright sun). Point/spot: candela-like scale. Rect: how
    /// bright its face is, as an emissive surface's colour is. Or real units, with `unit`.
    pub intensity: f32,
    /// What `intensity` is counted in. Real units go with a camera that exposes like a real one
    /// (`Camera::cine` with `expose`), and a light given in them falls off with the exact square of
    /// the distance; a scene-scale one eases off within the first metre.
    #[serde(skip_serializing_if = "is_scene")]
    pub unit: LightUnit,
    /// Its colour temperature in kelvin, multiplied with `color` (set that to white): 1900 a
    /// candle, 2700 a warm bulb, 4000 an office, 5500 noon, 6500 white, 10000 open shade.
    /// 0 (default) is `color` alone.
    #[serde(skip_serializing_if = "is_zero")]
    pub kelvin: f32,
    /// Point/spot falloff distance in meters.
    pub range: f32,
    /// Spot cone half-angle in degrees.
    pub spot_angle_deg: f32,
    /// Whether things block this light. The first directional light always gets its shadows; of
    /// the point and spot lights, those that matter most to the view do, up to
    /// [`Environment::lamp_shadows`]. A glowing or unlit mesh around the lamp (its globe, its
    /// flame) and the lamp's own mesh never block it.
    pub cast_shadows: bool,
    /// Directional only: size of the sun disc drawn in the sky (1 = the default, about 2
    /// degrees across; 0 hides the disc and its halo).
    #[serde(skip_serializing_if = "is_one")]
    pub disc: f32,
    /// Rect only: its width and height in metres.
    #[serde(skip_serializing_if = "is_one2")]
    pub size: [f32; 2],
    /// Point, spot and rect: a photometric profile, an `.ies` file (project path) as lamp makers
    /// publish them. It shapes the light by direction; `intensity` stays the strength.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub profile: String,
    /// A picture the light shines through (a cookie, or gobo), a project path: a window's bars, a
    /// slide, the dapple under a tree. A spot throws it over its cone, a point light all round
    /// (as a panorama) and a directional light repeats it over the ground every `cookie_size`
    /// metres, which is also how clouds shade a landscape.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub cookie: String,
    /// Directional only: how many metres one repeat of `cookie` covers.
    #[serde(skip_serializing_if = "is_cookie_size")]
    pub cookie_size: f32,
    /// Directional only: how fast `cookie` drifts over the ground, along x and z in metres a
    /// second (cloud shadows: 3 to 10).
    #[serde(skip_serializing_if = "is_zero2")]
    pub cookie_drift: [f32; 2],
    /// Directional only: how wide the light stands in the sky, in degrees. Above 0 its shadows are
    /// sharp where a thing meets the ground and soften with the distance from what casts them: 0.5
    /// is the real sun, 2 a hazy one, 5 to 10 a bright overcast. 0 (default) softens every shadow
    /// alike, which costs less. It needs `Environment::soft_shadows`.
    #[serde(skip_serializing_if = "is_zero")]
    pub width_deg: f32,
}
component!(Light, "Light");

const COOKIE_SIZE: f32 = 10.0;

fn is_cookie_size(v: &f32) -> bool {
    *v == COOKIE_SIZE
}
fn is_one2(v: &[f32; 2]) -> bool {
    *v == [1.0; 2]
}

impl Light {
    /// The light's colour, linear RGB, with its temperature worked in.
    pub fn tint(&self) -> [f32; 3] {
        if self.kelvin <= 0.0 {
            return self.color;
        }
        let k = crate::kelvin_rgb(self.kelvin);
        std::array::from_fn(|c| self.color[c] * k[c])
    }

    /// Its strength on the engine's own scale, whatever `unit` it is given in.
    pub fn strength(&self) -> f32 {
        use std::f32::consts::PI;
        let v = self.intensity;
        if self.unit == LightUnit::Scene {
            return v;
        }
        let area = (self.size[0] * self.size[1]).max(1e-6);
        let real = match (self.kind, self.unit) {
            // The flux of a face that glows evenly over a half sphere is pi times its area.
            (LightKind::Rect, LightUnit::Lumen) => v / (PI * area),
            (LightKind::Rect, LightUnit::Candela | LightUnit::Lux) => v / area,
            (LightKind::Point, LightUnit::Lumen) => v / (4.0 * PI),
            (LightKind::Spot, LightUnit::Lumen) => {
                v / (2.0 * PI * (1.0 - self.spot_angle_deg.to_radians().cos())).max(1e-4)
            }
            _ => v,
        };
        real / crate::UNIT_NITS
    }
}

fn is_one(v: &f32) -> bool {
    *v == 1.0
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

impl Default for Light {
    fn default() -> Self {
        Light {
            kind: LightKind::Directional,
            color: [1.0, 0.96, 0.9],
            intensity: 3.0,
            range: 10.0,
            spot_angle_deg: 30.0,
            cast_shadows: true,
            disc: 1.0,
            unit: LightUnit::Scene,
            kelvin: 0.0,
            size: [1.0; 2],
            profile: String::new(),
            cookie: String::new(),
            cookie_size: COOKIE_SIZE,
            cookie_drift: [0.0; 2],
            width_deg: 0.0,
        }
    }
}

/// Painter's light on one figure: a warm key and a rim that light only this entity's mesh, the
/// way a Baroque painter models a body out of a dark ground whatever the room is doing.
///
/// **Renderer contract:** both lights are directional and unshadowed, placed per view relative to
/// the camera. The key comes from `key_side_deg` off the camera's line (on the side the sun is
/// on, so it stays motivated; right when there is no sun), raised `key_height_deg`. The rim comes
/// from behind on the other side, raised `rim_height_deg`. They add to the sun and lights, the
/// figure's ambient is scaled by `fill`, and nothing else in the world receives any of it. Render-only: the simulation never reads it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FigureLight {
    /// Key intensity (linear, like `Light.intensity`). 0 turns the key off.
    pub key: f32,
    /// Key colour, linear RGB.
    pub key_color: [f32; 3],
    /// Degrees the key swings off the camera's line toward the sun's side.
    pub key_side_deg: f32,
    /// Degrees the key is raised above the horizon.
    pub key_height_deg: f32,
    /// Rim intensity. 0 turns the rim off.
    pub rim: f32,
    /// Rim colour, linear RGB.
    pub rim_color: [f32; 3],
    /// Degrees the rim is raised above the horizon.
    pub rim_height_deg: f32,
    /// How much of the world's ambient light reaches the figure (0..1). Below 1 the shadow side
    /// falls toward the dark ground, so the body is modeled by the key instead of filled flat.
    pub fill: f32,
}
component!(FigureLight, "FigureLight");

impl Default for FigureLight {
    fn default() -> Self {
        // A high, warm side key (Caravaggio's window) and a softer warm rim to part the figure
        // from the ground. Never cold: the art direction keeps shadows and light warm.
        FigureLight {
            key: 2.2,
            key_color: [1.0, 0.84, 0.66],
            key_side_deg: 72.0,
            key_height_deg: 40.0,
            rim: 2.0,
            rim_color: [1.0, 0.84, 0.62],
            rim_height_deg: 20.0,
            fill: 0.5,
        }
    }
}

/// A camera looking along its entity's -Z. The renderer uses the first active camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Camera {
    /// The vertical field of view of a perspective camera, in degrees. Unused while
    /// `ortho_height` is above 0.
    pub fov_y_deg: f32,
    /// Above 0, the camera is orthographic, for 2D games and plans: the screen's height shows
    /// this many world units, however far away things are, and nothing shrinks with distance.
    /// Look along -Z (the default rotation) for a 2D world in the XY plane with +Y up: at
    /// `ortho_height: 720` on a 1280x720 screen one world unit is one pixel, and the camera's
    /// `Transform.translation` is the world point at the middle of the screen. Halve it to zoom
    /// in 2x; move the camera to scroll. 0 (the default) is a perspective camera.
    ///
    /// Meshes, sun shadows, sprites, pinned UI and picking all follow it. Contact shadows
    /// (`Environment.ssao`) and Gaussian splats are perspective only and are left out.
    #[serde(skip_serializing_if = "is_zero")]
    pub ortho_height: f32,
    pub near: f32,
    pub far: f32,
    pub active: bool,
    /// Moves the picture across the screen without turning the camera (a lens shift), in
    /// normalized device units: x right, y up, 1 = half the screen. `[-0.3, 0]` centres what the
    /// camera looks at 30% of the half-width left of the middle, with no perspective skew: a
    /// board beside a side panel. Picking, pinned UI and `view.inspect` follow it.
    #[serde(skip_serializing_if = "is_zero2")]
    pub shift: [f32; 2],
    /// Frames the camera's picture in a rectangle of the screen, `[x, y, width, height]` in UI
    /// units from the top-left (720 to the screen's height, as screen UI is placed): what the
    /// camera looks at is centred in the rectangle, and `fov_y_deg` spans its shorter side. A 3D
    /// board beside a column of UI goes in the box the layout left for it, whatever the window's
    /// shape. All zero (the default) is the whole screen, with `fov_y_deg` its height. Picking,
    /// pinned UI and `view.inspect` follow it.
    #[serde(skip_serializing_if = "is_zero4")]
    pub frame: [f32; 4],
    /// A lens that holds its subject sharp and lets what lies behind it go soft (off by
    /// default; see [`DepthOfField`]).
    #[serde(skip_serializing_if = "DepthOfField::is_off")]
    pub depth_of_field: DepthOfField,
    /// The camera in a photographer's terms: focal length, sensor, aperture, shutter and ISO,
    /// from which its field of view, depth of field and exposure follow (see [`crate::Cine`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cine: Option<crate::Cine>,
}
component!(Camera, "Camera");

/// A camera lens focused on a subject ([`Camera::depth_of_field`]): everything from the camera
/// to the far side of the subject is drawn sharp, and what lies behind it is blurred, more the
/// further back it is, the way a portrait lens leaves a background. Small bright things back
/// there (lamps, glints, a low sun through leaves) spread into soft discs of light, which
/// photographers call bokeh. It quiets a background so the eye rests on the subject.
///
/// Only what is behind the subject blurs. What stands in front of it stays sharp, so nothing
/// ever softens the subject's own edges. Perspective cameras only; it is left out of mixed
/// reality and of the channel views. Sprites and screen UI are drawn sharp.
///
/// In a headset both eyes have it, focused as this says. `blur` is a share of an eye's picture,
/// which takes in about 100 degrees: for the softness a screen's narrower view has, make it
/// smaller by the ratio of the two views' half-angle tangents. It costs each eye its passes, so
/// ask for few `samples` there.
///
/// Particles ([`ParticleEmitter`]) behind the subject are blurred too, each by its own distance:
/// a far spark is spread into a disc and dimmed to give the same light. A few small bright
/// particles drifting far behind the subject (pollen, fireflies, embers) are how a scene with
/// no lamps in it gets bokeh. Something out of focus in front of such a particle dims its disc
/// as it covers it; something in focus cuts it cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct DepthOfField {
    /// How wide a point of light at the horizon is spread, as a share of the picture's height:
    /// the strength of the blur. 0 (the default) is off; 0.02 is a gentle softening, 0.05 a
    /// strong one. Being a share of the picture, it looks the same at every resolution.
    pub blur: f32,
    /// How far in front of the camera the subject is, in metres: usually the distance to what
    /// the camera looks at, kept up to date as the camera moves.
    pub distance: f32,
    /// How far behind `distance` things stay sharp, in metres: the subject's depth (about its
    /// radius). Past that the blur grows smoothly: something twice as far away as the end of
    /// the sharp zone gets half of `blur`, and the horizon gets all of it.
    pub depth: f32,
    /// How many samples each blurred pixel's disc is drawn with. 0 (the default) is the finest
    /// the engine has (48); 24 costs half as much for the disc and leaves a bright lamp's disc a
    /// little rough at its rim, which a small or weak device may well prefer. Kept between 8
    /// and 64.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub samples: u32,
}

impl Default for DepthOfField {
    fn default() -> Self {
        DepthOfField { blur: 0.0, distance: 10.0, depth: 1.0, samples: 0 }
    }
}

impl DepthOfField {
    /// Whether these settings blur nothing.
    pub fn is_off(&self) -> bool {
        self.blur <= 0.0
    }

    /// The distance in front of the camera at which the blur begins, in metres.
    pub fn sharp_to(&self) -> f32 {
        (self.distance + self.depth).max(1e-3)
    }

    /// How blurred something `z` metres in front of the camera is drawn: the width of the disc
    /// one of its points is spread into, as a share of the picture's height. 0 up to the far
    /// side of the subject, rising towards `blur` at the horizon, as a real lens's does.
    pub fn blur_at(&self, z: f32) -> f32 {
        if self.is_off() || z <= 0.0 {
            return 0.0;
        }
        self.blur.min(MAX_BLUR) * (1.0 - self.sharp_to() / z).clamp(0.0, 1.0)
    }
}

/// The widest [`DepthOfField::blur`] that is drawn, as a share of the picture's height: wider
/// discs than this would show the samples they are made from.
pub const MAX_BLUR: f32 = 0.06;

impl Camera {
    /// The vertical field of view in degrees: `cine`'s, where there is one.
    pub fn fov_y(&self) -> f32 {
        self.cine.map_or(self.fov_y_deg, |c| c.fov_y_deg())
    }

    /// The lens's focus: `cine`'s aperture and focus distance, where there is one.
    pub fn focus(&self) -> DepthOfField {
        match self.cine {
            Some(c) => DepthOfField { blur: c.blur(), distance: c.focus, ..self.depth_of_field },
            None => self.depth_of_field,
        }
    }

    /// What the camera's own settings multiply the scene's light by (1 without `cine`'s `expose`).
    pub fn exposure(&self) -> f32 {
        self.cine.filter(|c| c.expose).map_or(1.0, |c| c.exposure())
    }

    /// The lens for a screen `aspect` (width over height): the vertical field of view of the
    /// whole screen in radians, and the lens shift in normalized device units, with
    /// [`Camera::frame`] worked in.
    pub fn lens(&self, aspect: f32) -> (f32, [f32; 2]) {
        lens(self.fov_y(), self.shift, self.frame, aspect)
    }

    /// The projection for a screen `aspect` (width over height), with [`Camera::shift`] and
    /// [`Camera::frame`] worked in: what the renderer, pinned UI and picking all use.
    pub fn projection(&self, aspect: f32) -> glam::Mat4 {
        projection(self.fov_y(), self.ortho_height, self.shift, self.frame, self.near, self.far, aspect)
    }
}

/// The world height an orthographic camera shows on the whole screen, and its lens shift in
/// normalized device units, with a frame worked in (as [`lens`] does for a field of view):
/// `ortho_height` spans the frame's shorter side.
pub fn ortho_lens(ortho_height: f32, shift: [f32; 2], frame: [f32; 4], aspect: f32) -> (f32, [f32; 2]) {
    let [x, y, w, h] = frame;
    if w <= 0.0 || h <= 0.0 {
        return (ortho_height, shift);
    }
    let (sh, sw) = (720.0, 720.0 * aspect.max(1e-3));
    let (cx, cy) = (x + w * 0.5, y + h * 0.5);
    (ortho_height * sh / w.min(h), [shift[0] + (cx - sw * 0.5) / (sw * 0.5), shift[1] - (cy - sh * 0.5) / (sh * 0.5)])
}

/// [`Camera::projection`] for a lens held elsewhere (a renderer's view): depth 0 at `near`, 1 at
/// `far`. Orthographic when `ortho_height` is above 0, else perspective.
pub fn projection(
    fov_y_deg: f32,
    ortho_height: f32,
    shift: [f32; 2],
    frame: [f32; 4],
    near: f32,
    far: f32,
    aspect: f32,
) -> glam::Mat4 {
    let (p, shift) = if ortho_height > 0.0 {
        let (height, shift) = ortho_lens(ortho_height, shift, frame, aspect);
        let (hw, hh) = (height * 0.5 * aspect, height * 0.5);
        (glam::camera::rh::proj::directx::orthographic(-hw, hw, -hh, hh, near, far), shift)
    } else {
        let (fov, shift) = lens(fov_y_deg, shift, frame, aspect);
        (glam::camera::rh::proj::directx::perspective(fov, aspect, near, far), shift)
    };
    if shift == [0.0, 0.0] {
        return p;
    }
    glam::Mat4::from_translation(glam::Vec3::new(shift[0], shift[1], 0.0)) * p
}

/// [`Camera::lens`] for a field of view, shift and frame held elsewhere (a renderer's view).
pub fn lens(fov_y_deg: f32, shift: [f32; 2], frame: [f32; 4], aspect: f32) -> (f32, [f32; 2]) {
    let fov = fov_y_deg.to_radians();
    let [x, y, w, h] = frame;
    if w <= 0.0 || h <= 0.0 {
        return (fov, shift);
    }
    // The screen in UI units.
    let (sh, sw) = (720.0, 720.0 * aspect.max(1e-3));
    // The focal length at which the frame's shorter side spans the field of view.
    let focal = w.min(h) * 0.5 / (fov * 0.5).tan().max(1e-4);
    let full = 2.0 * (sh * 0.5 / focal).atan();
    let (cx, cy) = (x + w * 0.5, y + h * 0.5);
    (full, [shift[0] + (cx - sw * 0.5) / (sw * 0.5), shift[1] - (cy - sh * 0.5) / (sh * 0.5)])
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            fov_y_deg: 55.0,
            ortho_height: 0.0,
            near: 0.05,
            far: 500.0,
            active: true,
            shift: [0.0; 2],
            frame: [0.0; 4],
            depth_of_field: DepthOfField::default(),
            cine: None,
        }
    }
}

/// Sky, ambient light, fog and post-processing for the whole world. Put it on one entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Environment {
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub ground: [f32; 3],
    pub ambient_intensity: f32,
    pub fog_color: [f32; 3],
    /// Exponential fog density per meter (0 disables fog).
    pub fog_density: f32,
    /// How many metres up the fog thins out over: above `fog_base` it is down to a third this far
    /// up, a seventh at twice as far. 0 (default) is the same fog at every height. 1 to 3 lays a
    /// mist along the ground, 20 fills a valley. The sky is then fogged too, thickest at the
    /// horizon, as it isn't with even fog.
    #[serde(skip_serializing_if = "is_zero")]
    pub fog_falloff: f32,
    /// The height (world y, metres) the fog lies up to at its full `fog_density`, when
    /// `fog_falloff` thins it above.
    #[serde(skip_serializing_if = "is_zero")]
    pub fog_base: f32,
    /// How strongly the sun lights the air, 0 (off) to about 1: shafts of light between trees or
    /// through a window, wherever something casts a shadow through it. Strongest looking toward
    /// the sun, and thinner above ground fog (`fog_falloff`). It needs a sun that casts shadows
    /// from shadow maps (not `ray_tracing.shadows`) and a perspective camera, and costs a pass
    /// over the screen at half its size. 0.2 to 0.4 is a hazy morning.
    #[serde(skip_serializing_if = "is_zero")]
    pub light_shafts: f32,
    /// Fog that light shines in: shafts of sun, the glow round a lamp, the cone of a spot
    /// ([`crate::LitFog`]). `{}` turns it on; a [`crate::FogVolume`] is fog in one place. None (default): no
    /// such fog.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lit_fog: Option<crate::LitFog>,
    /// Mist lying on the ground in drifting banks ([`Mist`]). None (default): no mist.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mist: Option<Mist>,
    /// The wind that moves what has a [`Sway`].
    #[serde(skip_serializing_if = "Wind::is_default")]
    pub wind: Wind,
    pub exposure: f32,
    /// 0 = photographic; 1 = full painterly (the NPR look).
    pub painterly: f32,
    /// How much light scatters into a glow around bright areas (energy-conserving mix, 0..1).
    pub bloom: f32,
    /// Darkening toward the frame corners, 0 (none) to 1 (strong).
    pub vignette: f32,
    /// Ambient (fill) light colour, linear RGB. When unset, ambient comes from the sky colours
    /// (zenith above, ground below); when set, it comes from this colour instead, so a turquoise
    /// sky no longer turns shadows turquoise. Scaled by `ambient_intensity`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ambient_color: Option<[f32; 3]>,
    /// With `ambient_color` set: how much of the sky still mixes into the ambient (0 = none,
    /// 1 = all sky, as if `ambient_color` were unset).
    #[serde(skip_serializing_if = "is_zero")]
    pub ambient_sky_mix: f32,
    /// An optional third sky colour between `sky_horizon` and `sky_zenith`, purest at
    /// `sky_band_height`. Lets a warm band sit low under a cool ceiling without the two mixing
    /// to grey.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sky_band: Option<[f32; 3]>,
    /// Elevation (0 = horizon, 1 = straight up, as the sine of the angle) where the sky is
    /// halfway from horizon to zenith, or where `sky_band` is purest. Lower values keep the
    /// horizon colour in a thinner band. Default 0.315 (the original gradient).
    #[serde(skip_serializing_if = "is_default_band")]
    pub sky_band_height: f32,
    /// How far bloom spreads, 0..1: 1 uses every blur level (wide glow), small values keep only
    /// the tight levels so small bright things glow without becoming large discs.
    #[serde(skip_serializing_if = "is_one")]
    pub bloom_radius: f32,
    /// Scene brightness (linear, before exposure) below which nothing blooms. 0 (default) blooms
    /// the whole image as a soft, energy-conserving mix; above 0, only light brighter than this
    /// (with a soft knee) glows and is added on top.
    #[serde(skip_serializing_if = "is_zero")]
    pub bloom_threshold: f32,
    /// A colour grade on the finished image: white balance, lift/gamma/gain, saturation and the
    /// painter's warm darks.
    #[serde(skip_serializing_if = "Grade::is_neutral")]
    pub grade: Grade,
    /// Screen-space ambient occlusion strength, 0 (off) to 1: contact shadows where separate
    /// objects meet (a figure's feet on the ground, a pot against a wall). Each asset's own
    /// creases come from its baked AO; this adds the ones between assets.
    #[serde(skip_serializing_if = "is_zero")]
    pub ssao: f32,
    /// How far (metres) SSAO looks for occluders: the size of the contact shadows.
    #[serde(skip_serializing_if = "is_default_ssao_radius")]
    pub ssao_radius: f32,
    /// Light worked out from what is on the screen: finer occlusion than `ssao`, light thrown from
    /// one surface onto the next, and the small shadows shadow maps miss ([`NearLight`]). `{}` turns
    /// it on, in place of `ssao`. None (default): off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub near_light: Option<NearLight>,
    /// The soft shade figures throw on what is near them, where no lamp or sun does it ([`FigureShade`]): a
    /// walker in an overcast street, or in the shadow of a house, stands on the ground instead of floating over
    /// it. `{}` turns it on. None (default): off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub figure_shade: Option<FigureShade>,
    /// Light that goes from surface to surface as the game runs, with nothing baked ([`LiveLight`]):
    /// a sunlit floor lights the ceiling, a red wall its corner, a shut door darkens the room. `{}`
    /// turns it on. None (default): off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_light: Option<LiveLight>,
    /// Mixed reality: no sky, and the frame's alpha shows where nothing was drawn, so the real
    /// room (an XR headset's passthrough camera) shows behind the game. Painterly is off in this
    /// mode. Captures come back with transparent backgrounds.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub passthrough: bool,
    /// Light traced with rays against the scene's real geometry, on GPUs that can (off by
    /// default; see [`RayTracing`]). Elsewhere the world draws as it does without it.
    #[serde(skip_serializing_if = "RayTracing::is_default")]
    pub ray_tracing: RayTracing,
    /// The share of the screen's width and height the 3D scene is drawn at (0.25 to 1; 1 is
    /// every pixel). Below 1 the scene is drawn smaller and scaled up, while the screen UI stays
    /// at full sharpness: the first thing to lower where a device can't hold its frame rate,
    /// since a phone's screen has several times the pixels its GPU can light well. 0.7 halves
    /// the pixels and is hard to tell from 1 on a phone held at arm's length.
    #[serde(skip_serializing_if = "is_one")]
    pub render_scale: f32,
    /// With `render_scale` below 1 (or `frame_ms`), scales the scene up along its edges instead of across them, so
    /// that they stay thin and whole, then sharpens it by this much: 0.5 is a good start, 0 to 1. Nearer to
    /// the full-size picture than plain scaling by about a tenth, for two more passes over it. With `temporal`, which builds
    /// the picture up over frames instead, it does nothing. None (default): scaled up plainly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharp_scale: Option<f32>,
    /// The time a frame may take on the GPU, in milliseconds (13 leaves some to spare at 60 a second). When
    /// frames take longer the scene is drawn smaller, step by step down to half of `render_scale`, and larger
    /// again once there is time. 0 (default) leaves the size alone. Captures and headsets are always drawn at
    /// `render_scale`, and so is everything on a device that can't time its frames.
    #[serde(skip_serializing_if = "is_zero")]
    pub frame_ms: f32,
    /// The sun's shadow edges filtered wide and smooth (16 reads of the shadow map per pixel).
    /// Off, they are filtered with 4: a little harder at the edge and much cheaper, for devices
    /// where every pixel counts. No effect on shadows that are ray traced.
    #[serde(skip_serializing_if = "is_true")]
    pub soft_shadows: bool,
    /// How many point and spot lights may cast shadows at once (default 4, at most 24): those
    /// with `Light::cast_shadows` that matter most to the view. The rest light through walls. A
    /// point light draws up to six shadow maps and a spot one, 24 in all, but only again when
    /// something that casts into them moves; each also costs every pixel it lights a few reads.
    /// 0 turns them off, for a device that can't afford them.
    #[serde(skip_serializing_if = "is_four")]
    pub lamp_shadows: u32,
    /// Samples a pixel for smoothing the edges of the 3D scene: 4 (the default), 2 or 1 (none).
    /// Fewer cost less wherever many small triangles meet, which on a phone is most of a detailed
    /// scene's cost, and leave edges rougher; a `render_scale` below 1 softens them again. Other
    /// values count as 4, and 2 falls back to 4 on a device that can't do it.
    #[serde(skip_serializing_if = "is_four")]
    pub edge_samples: u32,
    /// With one sample a pixel (`edge_samples` 1), the edges are smoothed after the scene is drawn
    /// instead (default on): a filter in the tone-mapping pass finds each edge in the image and
    /// blends across it, as the samples' average would have. It costs a fraction of what a second
    /// sample does: on an iPhone 17 Pro two samples cost the main pass 2.3 to 2.5 times one, far
    /// beyond what the extra edge pixels explain (2026-12-19), while the filter adds no pass of
    /// its own. Off, a one-sample frame keeps its hard edges. No effect with 2 or 4 samples.
    #[serde(skip_serializing_if = "is_true")]
    pub edge_filter: bool,
    /// Smooth those edges by their shape instead (off by default): each jagged edge is followed to where it turns,
    /// and its pixels get the share of both sides that the slanting line it stands for would have given them. Long,
    /// nearly level edges come out straight where `edge_filter` leaves steps, and lettering and patterns stay
    /// sharper. Three passes of its own. Where `edge_filter` has no effect this has none either: with 2 or 4
    /// samples, and under `temporal`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fine_edges: bool,
    /// A frame that would draw the same scene from the same place as the frame before copies the
    /// one it drew instead, and draws only what lies over it: particles, sprites and the UI.
    /// The picture is the same to the pixel, and a still view costs the GPU a fraction (on a
    /// phone, most of a puzzle's frames, and most of its heat). Off, every frame draws the whole
    /// scene: for tools that measure what a frame costs while the view moves.
    #[serde(skip_serializing_if = "is_true")]
    pub still_frames: bool,
    /// Leaves out what stands wholly behind something else: the largest things in view are drawn first in
    /// depth alone, and the GPU then makes its own list of what can be seen past them. The picture is the
    /// same. For towns, interiors and anywhere walls or hills hide many detailed things; where little is
    /// hidden it costs a little more than it saves (the stats of `view.capture` say how many things
    /// were `hidden`). No effect on a GPU that can't draw from a list of its own making.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub hide_covered: bool,
    /// Draws finely made models (from files, with parts of more than about 6,000 triangles) cluster by cluster, each
    /// patch only as finely as the screen can show by `lod_pixels`: a cliff or a statue of millions of triangles is
    /// fine at one's feet and coarse at its far end, and what of it is out of view, turned away or (with
    /// `hide_covered`) behind something isn't drawn. Each such model is worked out in the background when it first
    /// shows, a few seconds for millions of triangles, and drawn as before until then. Figures, things that bend or
    /// change shape and what the rays of `ray_tracing` meet keep their levels, as everything does on a web page.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fine_models: bool,
    /// The sun's shadows as sharp as the picture, near and far: a leaf's by one's feet and a tower's on the horizon,
    /// where the usual maps blur both. Only what the picture shows is drawn of them, and again only where something
    /// that casts has moved, so it suits a large still world best; each thing that bends or sways is drawn into them
    /// every frame. For a sun that holds still: while it moves (`TimeOfDay`) the usual maps serve alone, as they do
    /// where `ray_tracing` finds the sun's shadow, in a headset, and on a GPU that can't read two more pictures. Takes
    /// 64 MB there.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sharp_shadows: bool,
    /// The most memory the pictures of materials may take on the GPU, in megabytes (0: no limit, every
    /// picture held whole). Each is then held only as fine as its nearest pixel shows, so the picture on
    /// screen is the same while there is room. Finer levels are read from the files again as the camera
    /// comes near, away from the frame while a game runs; where the memory runs short, what is out of view
    /// and what is largest is held coarser. For large worlds with many or large pictures. What the UI
    /// and sprites show is held whole and not counted. (A web page has nowhere else to read: there a
    /// picture is read within the frame, one at a time.)
    #[serde(skip_serializing_if = "is_zero")]
    pub texture_memory_mb: f32,
    /// The most memory the models read from files may take on the GPU while nothing in the world names them, in
    /// megabytes, all such models counted (0: no limit, one read stays). Past it those not seen the longest are let go, and read
    /// again if they come back: for a wide world whose squares come and go (`LevelInstance`), 200 to 1000.
    #[serde(skip_serializing_if = "is_zero")]
    pub model_memory_mb: f32,
    /// How far a distant model's surface may stray from its full shape, in pixels, before it is
    /// drawn with more triangles. Models from files get coarser levels when they load, and each
    /// is drawn at the coarsest one whose difference stays under this. 0 always draws every
    /// triangle; 1 to 2 saves more where triangles are the cost.
    #[serde(skip_serializing_if = "is_lod_default")]
    pub lod_pixels: f32,
    /// Passthrough only, on a headset whose cameras the game may read: the real room blurred
    /// away from a point of focus, as a camera's shallow depth of field does (see [`RoomBlur`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub room_blur: Option<RoomBlur>,
    /// A sky worked out from the air and where the sun stands, in place of the sky colours
    /// ([`crate::Atmosphere`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub atmosphere: Option<crate::Atmosphere>,
    /// A photographed sky, in place of the sky colours and of `atmosphere` ([`crate::Hdri`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hdri: Option<crate::Hdri>,
    /// Polished surfaces mirror what is on the screen, as it stands this frame and moving things
    /// too: 0 is off, 1 mirrors them in full. It takes the place of a baked room's reflections
    /// ([`ReflectionProbe`]) and the sky's wherever it finds something, and only finds what the
    /// picture shows: nothing past its edges, nor the back of a thing. Costs drawing the scene's
    /// surfaces once more. Surfaces rougher than about 0.6 are left out, and so is a world with
    /// splats, and a mesh with a [`Reflection`] of its own.
    #[serde(skip_serializing_if = "is_nothing")]
    pub screen_reflections: f32,
    /// Those reflections as a surface really gathers them (off by default): each pixel looks a way of its own,
    /// drawn from all the ways a surface as rough as it is mirrors, and neighbours share what they find. Rough floors
    /// (up to 0.9, where the plain ones end at 0.6) show what stands on them drawn out and sharp where it touches,
    /// and rays miss nothing thin and go as far as the picture does. A fine grain is left on rough surfaces, which
    /// `temporal` smooths away. Costs more than the plain ones. No effect without `screen_reflections`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub scattered_reflections: bool,
    /// How far light travels under skin before it comes out again, in metres: a person's is about 0.012. 0 (the
    /// default) is off. The light on everything whose material says it is skin (`extras.subsurface` in a model file,
    /// which the humanoids made here have) is spread by this much, red the farthest: shadows end in red, and pores and
    /// wrinkles are soft where the shine on them stays sharp. Costs drawing the skin once more and two passes over
    /// it. Seen from so far that it is under a pixel, nothing changes.
    #[serde(skip_serializing_if = "is_nothing")]
    pub skin_scatter: f32,
    /// Frames laid over the ones before them, for smooth edges and a steady picture, and for
    /// drawing a small scene large ([`Temporal`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporal: Option<Temporal>,
    /// Blurs what moves across the picture, and the whole of it as the camera turns, as a camera's
    /// open shutter does: the share of each frame the shutter is open for. 0 is off, 0.5 is what
    /// films use, 1 smears each frame into the next. Particles and splats blur only as the camera
    /// moves. Left out in a headset, where it sickens. (`view.record` shows it, each picture
    /// blurred by a tick's worth of what moved since the one before; a single capture stands alone,
    /// and is sharp.)
    #[serde(skip_serializing_if = "is_nothing")]
    pub motion_blur: f32,
    /// The tone curve, colour table, adapting exposure, grain and lens ([`crate::Film`]).
    #[serde(skip_serializing_if = "crate::Film::is_default")]
    pub film: crate::Film,
}

/// Temporal anti-aliasing ([`Environment::temporal`]): each frame is drawn from a slightly
/// different place within the pixel and laid over the ones before it, which follow what they show
/// as it moves. Edges come out smooth, and fine glints, thin wires and distant leaves stop
/// crawling, which `edge_samples` alone can't do. It goes well with `edge_samples` 1, which makes
/// it cheaper than the default 4.
///
/// With [`Environment::render_scale`] below 1 it also builds the picture back up to full size from
/// the frames' different places: 0.67 draws under half the pixels and looks close to all of them.
///
/// Very quick things may leave a faint trail. Left out in a headset, in passthrough and behind a
/// UI backdrop. A capture draws its picture 8 times or more, so it shows the finished edges.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Temporal {
    /// How much of the frames before is kept while things move, 0 to 0.98: higher is smoother and
    /// steadier, lower follows change sooner.
    pub keep: f32,
}

impl Default for Temporal {
    fn default() -> Self {
        Temporal { keep: 0.9 }
    }
}

/// What surfaces near each other do to each other's light ([`Environment::near_light`]), worked out
/// from the picture and its depth at half size.
///
/// Corners and the undersides of things darken only as far as their light came from all round: a sunlit
/// or lamplit surface isn't greyed, as [`Environment::ssao`] would. What is left comes from the side
/// that is open, and what stands in the way throws its own light: a red wall warms the floor beside
/// it, a lit floor its ceiling. It knows only what the picture shows: what is off its edge or hidden
/// throws nothing. Not over passthrough or a UI backdrop, and not on a planar mirror's picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NearLight {
    /// How strongly surfaces shade each other from the light all round, 0 to 1.
    pub occlusion: f32,
    /// How far, in metres, a surface looks for others: a fifth of the room's size suits most.
    pub radius: f32,
    /// How much light they throw on each other: 0 none, 1 as much as they do, more for effect.
    pub bounce: f32,
    /// How strong the sun's small shadows are, 0 to 1: under a cup, a door handle, a blade of grass,
    /// where shadow maps are too coarse. For a sun that casts shadows.
    pub contact: f32,
    /// How long those are at most, in metres.
    pub contact_length: f32,
}

impl Default for NearLight {
    fn default() -> Self {
        NearLight { occlusion: 1.0, radius: 1.5, bounce: 1.0, contact: 1.0, contact_length: 0.25 }
    }
}

/// How figures shade what is near them ([`Environment::figure_shade`]). Every skinned mesh is taken for a capsule to a
/// bone, and covers that much of what the ground, a wall or another figure gets its light from all round
/// from, seen or not. Direct light keeps its own shadows. The 16 figures nearest the camera throw it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FigureShade {
    /// How dark it is, 0 to 1 (as it is).
    pub strength: f32,
    /// How far from a figure it reaches, in metres.
    pub reach: f32,
}

impl Default for FigureShade {
    fn default() -> Self {
        FigureShade { strength: 1.0, reach: 1.5 }
    }
}

/// Bounced light that is worked out while the game runs ([`Environment::live_light`]).
///
/// What the sun, the lamps, the sky and glowing surfaces throw from one surface to the next, any number of
/// times over, for everything within reach of the camera, whatever moves: doors, characters, a torch, the
/// time of day. There is nothing to bake, and it takes the place of any [`LightProbes`]. A change shows at
/// once and is all there within a second, and once nothing changes it costs nothing.
///
/// The scene is held as blocks an eighth of `spacing` wide, so light comes in through openings that wide
/// or wider, and walls thinner than that still keep it out. Past `reach` surfaces go back to the
/// light of the sky, so an interior should lie well within it. Cost and memory go up steeply as `reach` over `spacing`
/// does: 16 over 2 takes about 50 MB; 16 over 4 about 7, for a phone.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LiveLight {
    /// Scales the light (1 = as it is).
    pub intensity: f32,
    /// How far from the camera it goes, in metres, to each side; about half as far up and down. At most 12
    /// times `spacing`.
    pub reach: f32,
    /// Metres between the places light is gathered at: about half a room's height for rooms, more for
    /// open ground.
    pub spacing: f32,
    /// The middle of what is lit, for a game that stays in one place or is seen from far off. None: about the
    /// camera.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center: Option<[f32; 3]>,
}

impl Default for LiveLight {
    fn default() -> Self {
        LiveLight { intensity: 1.0, reach: 16.0, spacing: 2.0, center: None }
    }
}

/// The room out of focus ([`Environment::room_blur`]): sharp around `focus`, blurred further out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RoomBlur {
    /// The world point the eyes are on (metres).
    pub focus: [f32; 3],
    /// How far around `focus` stays sharp (metres): the room is clear within the angle this
    /// subtends at the eyes, and blurs out from there.
    pub radius: f32,
}

impl Default for RoomBlur {
    fn default() -> Self {
        RoomBlur { focus: [0.0; 3], radius: 0.3 }
    }
}

/// Mist on the ground ([`Environment::mist`]), as forms over grass and water on a clear, still
/// night: a shallow layer in the low ground, in banks with clear air between them, thin looking
/// down through it and thick looking across. It takes the sun's colour where the sun reaches it
/// (most of all looking toward a low sun) and the sky's in the shade. What stands taller rises
/// out of it. It comes on top of `fog_density`, the haze of the whole air.
///
/// It is drawn over the finished scene, the lens included, at a quarter of the frame's size, so
/// it costs little and drifts over a still view without the view being drawn again
/// (`still_frames`). Mirrors don't show it, and neither do orthographic views and
/// `passthrough`. A headset draws it for each eye.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Mist {
    /// How much a metre of it hides, where it is thickest: 0.05 a veil, 0.3 a bank that swallows
    /// what stands in it.
    pub density: f32,
    /// The height (world y, metres) it lies on: the low ground's, or the water's. Lower than
    /// this it is at its thickest.
    pub base: f32,
    /// How deep it lies, in metres: about knee to head height, 0.5 to 2.
    pub depth: f32,
    /// How broken it is: 0 an even sheet, 1 (default) separate banks with clear ground between.
    pub patches: f32,
    /// How broad a bank is, in metres.
    pub breadth: f32,
    /// Where it drifts to and how fast, along x and z, in metres a second. A still morning's air
    /// moves 0.1 to 0.5. The banks change shape as they go; at `[0, 0]` nothing moves.
    pub drift: [f32; 2],
    /// What it multiplies the light it scatters by. White (default) is mist.
    pub color: [f32; 3],
    /// Keeps it off a subject: the middle (x and z) of a round, how far out the mist begins, and
    /// how far out it is full, in metres.
    pub clear: [f32; 4],
    /// The entity whose ground it lies on, for a world that is itself turned or moved (a scene
    /// swung round a player who stands still): `base`, `clear` and `drift` are then in that
    /// entity's space, and it lies level there. Its scale isn't taken.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub space: Option<EntityId>,
}

impl Default for Mist {
    fn default() -> Self {
        Mist {
            density: 0.12,
            base: 0.0,
            depth: 1.0,
            patches: 1.0,
            breadth: 12.0,
            drift: [0.25, 0.1],
            color: [1.0; 3],
            clear: [0.0; 4],
            space: None,
        }
    }
}

/// The wind over the whole scene ([`Environment::wind`]). It moves only what has a [`Sway`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Wind {
    /// How hard it blows: 1 (default) moves each plant by its own `Sway::amount`, 0 is still air.
    /// While anything sways every frame is drawn afresh, where a still view costs next to nothing
    /// (`still_frames`), so ease this to 0 when a game on a phone is left alone.
    pub strength: f32,
    /// Where it blows to, in degrees about y: 0 is toward +x, 90 toward +z.
    pub heading_deg: f32,
    /// How fast the gusts come (1 = a light breeze).
    pub speed: f32,
    /// How long it has blown, in seconds times `speed`. The simulation runs it, only while the wind
    /// blows on something that sways.
    #[serde(skip_serializing_if = "is_zero")]
    pub clock: f32,
}

impl Default for Wind {
    fn default() -> Self {
        Wind { strength: 1.0, heading_deg: 0.0, speed: 1.0, clock: 0.0 }
    }
}

impl Wind {
    fn is_default(&self) -> bool {
        *self == Wind::default()
    }
}

/// Lets the wind ([`Environment::wind`]) move this entity's mesh: grass, a tree, a hanging vine,
/// a flag of ivy. The mesh stays put at the height of the entity's origin and leans further the
/// farther a part is above it (or below, for what hangs), in gusts that cross the scene. Its
/// shadow moves with it. Only the drawing moves: colliders, and entities parented to it, don't.
/// The mesh needs vertices along its height to bend (a plain cylinder has them at its ends alone).
/// Give trees, tufts and shrubs each their own entity, or one mesh for a flat lawn of them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Sway {
    /// How far the far end leans at the strongest of a gust, as a share of its height: 0.03 a
    /// tree, 0.08 a shrub, 0.2 long grass.
    pub amount: f32,
    /// How much single leaves tremble on top of that, 0 to 1. 0 for trunks and grass blades.
    pub flutter: f32,
    /// The height (metres) over which the lean builds up to `amount`. 0 (default) takes the
    /// mesh's own, from its origin.
    pub height: f32,
    /// Lets each branch and each leaf swing by itself about where it hangs, a leaf along with its branch, quicker
    /// the shorter it is: 1 is natural, 2 a storm. They must be pieces of the mesh of their own that touch or poke
    /// into what carries them, as leaf cards and most trees' branches do; a mesh in one piece only leans. 0
    /// (default): the whole plant leans as one.
    #[serde(skip_serializing_if = "is_zero")]
    pub branches: f32,
}

impl Default for Sway {
    fn default() -> Self {
        Sway { amount: 0.06, flutter: 0.3, height: 0.0, branches: 0.0 }
    }
}
component!(Sway, "Sway");

/// Presses aside what has a [`Sway`] as it goes through: put it on a character, a beast or a cart, and grass
/// and ferns bend away from it, lie down along its track, and rise again. Each plant leans as one, so give
/// tufts their own entity or set them out with a `Scatter`, not one mesh for a whole lawn. What stands more than
/// a few times `radius` tall gives less, and trees not at all.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Treads {
    /// Metres about the entity's origin (its feet) that it presses down.
    pub radius: f32,
    /// Seconds until what it trod on stands again.
    pub recover: f32,
    /// Where it went lately: x, y, z and how many seconds ago. The engine keeps it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trail: Vec<[f32; 4]>,
}

impl Default for Treads {
    fn default() -> Self {
        Treads { radius: 0.45, recover: 3.0, trail: Vec::new() }
    }
}
component!(Treads, "Treads");

/// Shakes the picture of the camera it is on: a blow landing, a heavy door, a distant quake. The
/// game adds to `trauma` when something happens (0.3 a knock, 0.6 a hit, 1 an explosion) and the
/// simulation lets it die away; the shaking goes as its square, so it ends softly. Only the
/// picture moves: the camera's `Transform` stays where the game put it, so following and aiming go
/// on undisturbed. (A tap is read against the camera at rest, so while the view shakes it lands off
/// by as much as the picture is.) A headset never shakes its view, which would make people ill.
/// Offer a setting that lowers `strength`, since some people can't bear it on a screen either.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct CameraShake {
    /// How shaken the view is, 0 to 1.
    pub trauma: f32,
    /// How much `trauma` drains away each second.
    pub decay: f32,
    /// Scales all of it: 0 turns shaking off.
    pub strength: f32,
    /// The most it turns (degrees) and moves (metres), at a trauma of 1.
    pub max_turn_deg: f32,
    /// See `max_turn_deg`.
    pub max_move: f32,
    /// How quickly it shakes, in swings a second.
    pub frequency: f32,
    /// Where the picture is off to this tick: turned about the view's own x, y and z (degrees),
    /// and moved along them (metres). Written by the simulation.
    #[serde(skip_serializing_if = "is_origin")]
    pub turn_deg: [f32; 3],
    #[serde(skip_serializing_if = "is_origin")]
    pub offset: [f32; 3],
}

impl Default for CameraShake {
    fn default() -> Self {
        CameraShake {
            trauma: 0.0,
            decay: 1.4,
            strength: 1.0,
            max_turn_deg: 2.5,
            max_move: 0.12,
            frequency: 14.0,
            turn_deg: [0.0; 3],
            offset: [0.0; 3],
        }
    }
}
component!(CameraShake, "CameraShake");

/// Holds the world still for an instant, so a blow is felt: 0.05 a light hit, 0.1 a heavy one,
/// 0.2 the last. Set `seconds` (on any entity) when it lands. Until it has run down, physics,
/// characters, animation, particles, timers, wind and following cameras stand still; the UI, sound,
/// a [`CameraShake`] and the game's own systems go on. A game's system that moves things asks
/// [`held_still`] first. A jump asked for meanwhile is remembered.
/// (`Bob` is placed by the world's clock, which runs on, so it takes up a little further along.)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct HitStop {
    /// How much longer to hold. Set again before it runs out, the new value stands.
    pub seconds: f32,
    /// The world is held this tick. Written by the simulation.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub holding: bool,
}
component!(HitStop, "HitStop");

/// Whether a [`HitStop`] holds the world still this tick.
pub fn held_still(world: &World) -> bool {
    world.view::<HitStop>().values().iter().any(|h| h.holding)
}

fn is_origin(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

/// Baked bounce light over a box: light that has come off the lawn onto the wall, a red carpet's
/// glow on the ceiling, the dark at the back of a cave. Without it every surface gets the same
/// soft light from the sky, wherever it stands.
///
/// Add it to an entity, then call `light.bake`, which works the light out from the scene as it
/// stands and writes the file `asset` names. Everything in the box is lit by it, what moves
/// included; bake again after changing the scene, the sun or the sky. Things that will move
/// should not be baked in: skinned meshes, dynamic bodies and characters never are, nor is
/// anything tagged `no_bake`. The first of these in a world whose box holds the camera is used,
/// or else the first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LightProbes {
    /// The box to bake, in metres, centred on the entity (it isn't turned or scaled). [0, 0, 0]
    /// takes in the whole scene. Past the box, surfaces go back to the light of the sky.
    pub size: [f32; 3],
    /// Metres between probes. About half a room's height catches a room's light; 4 or more does
    /// for open ground.
    pub spacing: f32,
    /// The baked light, a project path. `light.bake` writes it and fills this in.
    pub asset: String,
    /// Scales the light (1 = as baked).
    pub intensity: f32,
}

impl Default for LightProbes {
    fn default() -> Self {
        LightProbes { size: [0.0; 3], spacing: 2.0, asset: String::new(), intensity: 1.0 }
    }
}
component!(LightProbes, "LightProbes");

/// A picture of the bounce light on a thing that stands still, laid over it finer than [`LightProbes`] can
/// tell: the dark under a shelf and in the corner of a room, the red a carpet throws on the foot of a wall.
///
/// Add it to an entity with a `MeshRenderer` (a shape or a `.glb`), then call `light.bake`, which works the
/// light out from the scene as it stands, writes the file `asset` names and lays the mesh out flat by itself. It
/// takes the place of `LightProbes` and of the sky's light on this entity; what moves is still lit by those.
/// The sun and the lamps shine on it live, as on anything. Bake again after moving or reshaping it, or
/// changing what is round it. Not for a mesh that bends, a `Scatter`, or one with colours at its vertices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LightMap {
    /// Texels to a metre. 8 shows the dark under a table; 2 or less does for the walls of a hall. Fewer are
    /// used where the picture would grow past 2048 across.
    pub texels: f32,
    /// The baked light, a project path. `light.bake` writes it and fills this in.
    pub asset: String,
    /// Scales the light (1 = as baked). Each change lays the picture out anew: not one to animate.
    pub intensity: f32,
}

impl Default for LightMap {
    fn default() -> Self {
        LightMap { texels: 8.0, asset: String::new(), intensity: 1.0 }
    }
}
component!(LightMap, "LightMap");

/// An opening that lets the sky's light into a room: a window or a doorway, lying in the entity's x and y.
///
/// Only the bakes look at it (`light.bake`, `reflection.bake`). Few of a room's rays find a small window, and the
/// light they bring is blotched; with one of these in each, every place they come to asks the window itself
/// how much sky it sees. It brings no light of its own, and one that is walled up brings none at all.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LightPortal {
    /// The opening's width and height in metres (scaled with the entity). No larger than the hole in the wall.
    pub size: [f32; 2],
}

impl Default for LightPortal {
    fn default() -> Self {
        LightPortal { size: [1.0, 1.0] }
    }
}
component!(LightPortal, "LightPortal");

/// A room as its polished surfaces mirror it: a marble floor shows the walls and lamps around it,
/// where without this it mirrors the open sky, indoors as out.
///
/// Add it to an entity in the middle of the room, at about eye height, set `size` to the room, then
/// call `reflection.bake`, which looks around from there and writes the file `asset` names. Every
/// surface in the box mirrors it, blurred as rough as the surface is. Each reflection is placed as
/// if what it shows stood on the box's sides, so it is exact for walls there and near enough for
/// furniture. It is baked: things that move aren't in it (as `light.bake` leaves them out), and it
/// is baked again after changing the room or its light. A frame uses the four whose boxes are
/// nearest the camera; where they overlap, the smallest is seen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ReflectionProbe {
    /// The room's width, height and depth in metres, centred on the entity (the box isn't turned or
    /// scaled). Bake again after changing it or moving the entity.
    pub size: [f32; 3],
    /// Metres past the box's sides over which its reflections give way to the sky's.
    pub fade: f32,
    /// The baked reflections, a project path. `reflection.bake` writes it and fills this in.
    pub asset: String,
    /// Scales the light (1 = as baked; 0 turns it off).
    pub intensity: f32,
}

impl Default for ReflectionProbe {
    fn default() -> Self {
        ReflectionProbe { size: [6.0, 3.0, 6.0], fade: 0.5, asset: String::new(), intensity: 1.0 }
    }
}
component!(ReflectionProbe, "ReflectionProbe");

/// Ray-traced light ([`Environment::ray_tracing`]). Rays are cast per pixel against the meshes
/// that cast shadows, so shadows meet their casters exactly at any distance and scale, soften
/// with distance from the caster, and occlusion reaches into every gap. It needs a GPU with ray
/// queries (Apple silicon Macs, recent iPhones and iPads, ray-tracing desktop cards); without one
/// these settings change nothing and the sun's shadow maps and `ssao` are used as before.
/// Skinned, morphing and cut-out meshes keep casting through the shadow maps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RayTracing {
    /// Trace the sun's shadows instead of reading shadow maps.
    pub shadows: bool,
    /// The sun's apparent width in degrees: how soft its shadows get away from their casters.
    /// The real sun is 0.53; 0 gives hard edges.
    pub sun_size_deg: f32,
    /// Rays per pixel for the sun's shadow, 1..=16. More rays smooth the soft edge and cost
    /// more; a hard-edged sun (`sun_size_deg` 0) needs only 1.
    pub shadow_rays: u32,
    /// Traced ambient occlusion, 0 (off) to 1: how much the ambient light dims where nearby
    /// geometry blocks the sky (corners, gaps, the foot of a wall).
    pub ao: f32,
    /// How far (metres) occlusion rays look for geometry.
    pub ao_radius: f32,
    /// Rays per pixel for ambient occlusion, 1..=16.
    pub ao_rays: u32,
    /// Traced reflections, 0 (off) to 1: how much of what stands around them polished surfaces mirror, in the
    /// picture or not. With `screen_reflections` too, a ray first looks for what the picture shows (figures that
    /// move among it) and is traced only where that says nothing: past the picture's edges, behind things, on their
    /// far sides; how strong they are is then that setting's to say. Where it meets nothing at all the baked room ([`ReflectionProbe`]) or the sky stays. What it meets
    /// is lit by the sun, the lamps and the light around it, with pictures 64 pixels wide and no bumps. Figures,
    /// cut-outs, glass and what sways are met by no ray. One ray a pixel, by the surface's roughness up to 0.9, whose
    /// grain on rough surfaces `temporal` smooths away. `resolution` doesn't change it.
    pub reflections: f32,
    /// Light that things throw on each other as the game runs, 0 (off) to 1: a red wall reddens the floor by it, a
    /// room is lit by the patch of sun on its floor, and what glows lights what is round it. Rays gather it, so it
    /// needs no boxes, no baking and no lamps of its own, and dims corners and the foot of a wall by itself (`ao` is
    /// left out with it). One bounce, and as many as there are with [`Environment::live_light`] or baked light,
    /// which light what the rays meet. It is spread over the frames before: light that changes takes a few tenths of
    /// a second to come through. Figures, cut-outs, glass and what sways throw none back.
    pub bounce: f32,
    /// Trace the shadows of lamps: every one of them that casts any (up to the 1024 a frame can hold, where shadow
    /// maps serve 24), soft for a glowing rectangle, each pixel asking after one lamp a frame, the likelier the more
    /// light it gives there. Figures go on casting by the maps.
    pub lamps: bool,
    /// The share of the screen's resolution light is traced at, 0.25..=1. At the default 0.5
    /// it is traced for every second pixel each way and smoothed: a quarter of the rays, which
    /// is what keeps it fast on a phone, with soft edges that come out clean. At 1 every pixel
    /// is traced: the sharpest contact edges, at up to four times the cost.
    pub resolution: f32,
    /// Finds `shadows` and `ao` by distance fields instead of rays: `never` (default), `without_rays` on devices whose
    /// cards trace none, which otherwise have neither, or `always`, to look the same everywhere. For each mesh it is
    /// worked out how far its surface is from every point of a grid over it, 40 cells along its longest side, in the
    /// background; until that is done, and for what has no such grid (figures, cut-outs, glass, what sways, terrain,
    /// generated geometry, meshes over some 20 metres that aren't boxes), the shadow maps serve. What is thinner than a
    /// cell casts a little wide. Four `shadow_rays` give as smooth an edge as sixteen traced ones.
    #[serde(skip_serializing_if = "FieldUse::is_never")]
    pub fields: FieldUse,
}

/// When distance fields find what blocks the light ([`RayTracing::fields`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldUse {
    #[default]
    Never,
    WithoutRays,
    Always,
}

impl FieldUse {
    fn is_never(&self) -> bool {
        *self == FieldUse::Never
    }
}

impl Default for RayTracing {
    fn default() -> Self {
        RayTracing {
            shadows: false,
            sun_size_deg: 1.0,
            shadow_rays: 4,
            ao: 0.0,
            ao_radius: 1.0,
            ao_rays: 4,
            reflections: 0.0,
            bounce: 0.0,
            lamps: false,
            resolution: 0.5,
            fields: FieldUse::Never,
        }
    }
}

impl RayTracing {
    fn is_default(&self) -> bool {
        *self == RayTracing::default()
    }

    /// Whether anything is traced with these settings.
    pub fn active(&self) -> bool {
        self.shadows || self.ao > 0.0 || self.reflections > 0.0 || self.bounce > 0.0 || self.lamps
    }
}

fn is_default_ssao_radius(v: &f32) -> bool {
    *v == 0.5
}
component!(Environment, "Environment");

/// A colour grade, applied after tone mapping (in display values, 0..1). The default changes
/// nothing except the warm darks, which follow `painterly` as they always have.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Grade {
    /// White balance, -1..1: positive warms (redder, less blue), negative cools.
    pub temperature: f32,
    /// -1..1: positive toward magenta, negative toward green.
    pub tint: f32,
    /// Raises (or with negatives, crushes) the darks per channel, about -0.1..0.1.
    pub lift: [f32; 3],
    /// Midtones per channel: above 1 brightens them, below 1 darkens (1 = none).
    pub gamma: [f32; 3],
    /// Multiplies the highlights per channel (1 = none).
    pub gain: [f32; 3],
    /// 1 unchanged, 0 grey, above 1 richer colour.
    pub saturation: f32,
    /// How far the darks shift toward warm umber, 0..1 (an umber ground showing through the
    /// paint). Unset: 0.7 × `painterly`, the painterly pass's own shift.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warm_darks: Option<f32>,
}

impl Default for Grade {
    fn default() -> Self {
        Grade {
            temperature: 0.0,
            tint: 0.0,
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            saturation: 1.0,
            warm_darks: None,
        }
    }
}

impl Grade {
    /// True for the default grade (so saved worlds don't grow a block that changes nothing).
    pub fn is_neutral(&self) -> bool {
        *self == Grade::default()
    }
}

fn is_default_band(v: &f32) -> bool {
    *v == DEFAULT_SKY_BAND_HEIGHT
}

/// The sky elevation where the default gradient is halfway from horizon to zenith.
pub const DEFAULT_SKY_BAND_HEIGHT: f32 = 0.315;

impl Default for Environment {
    fn default() -> Self {
        Environment {
            sky_zenith: [0.22, 0.42, 0.78],
            sky_horizon: [0.72, 0.80, 0.90],
            ground: [0.28, 0.25, 0.22],
            ambient_intensity: 0.6,
            fog_color: [0.72, 0.80, 0.90],
            fog_density: 0.0,
            fog_falloff: 0.0,
            fog_base: 0.0,
            light_shafts: 0.0,
            mist: None,
            wind: Wind::default(),
            exposure: 1.0,
            painterly: 0.0,
            bloom: 0.04,
            vignette: 0.0,
            ambient_color: None,
            ambient_sky_mix: 0.0,
            sky_band: None,
            sky_band_height: DEFAULT_SKY_BAND_HEIGHT,
            bloom_radius: 1.0,
            bloom_threshold: 0.0,
            grade: Grade::default(),
            ssao: 0.0,
            ssao_radius: 0.5,
            near_light: None,
            figure_shade: None,
            live_light: None,
            lit_fog: None,
            passthrough: false,
            ray_tracing: RayTracing::default(),
            render_scale: 1.0,
            sharp_scale: None,
            frame_ms: 0.0,
            soft_shadows: true,
            lamp_shadows: 4,
            edge_samples: 4,
            still_frames: true,
            hide_covered: false,
            fine_models: false,
            sharp_shadows: false,
            texture_memory_mb: 0.0,
            model_memory_mb: 0.0,
            lod_pixels: DEFAULT_LOD_PIXELS,
            edge_filter: true,
            fine_edges: false,
            room_blur: None,
            atmosphere: None,
            hdri: None,
            screen_reflections: 0.0,
            scattered_reflections: false,
            skin_scatter: 0.0,
            temporal: None,
            motion_blur: 0.0,
            film: crate::Film::default(),
        }
    }
}

/// [`Environment::lod_pixels`] unless a world says otherwise: under a pixel, so it doesn't show.
const DEFAULT_LOD_PIXELS: f32 = 0.6;
fn is_lod_default(v: &f32) -> bool {
    *v == DEFAULT_LOD_PIXELS
}

fn is_nothing(v: &f32) -> bool {
    *v == 0.0
}
fn is_true(v: &bool) -> bool {
    *v
}
fn is_four(v: &u32) -> bool {
    *v == 4
}

/// Free-form labels, for queries like "every entity tagged `enemy`".
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct Tags(pub Vec<String>);
component!(Tags, "Tags");

/// Skinning matrices for a skinned mesh on this entity, one per skeleton bone, column-major:
/// `bone_model_space_pose * inverse_bind`. Animation systems write it each tick; the renderer
/// reads it. With no `Pose`, skinned meshes draw in their rest pose.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Pose {
    pub joints: Vec<[f32; 16]>,
}
component!(Pose, "Pose");

/// Blend shape (morph target) weights for the entity's mesh. The forge's animation system writes
/// it from the entity's `Expression`, the way it writes [`Pose`] for skinning.
///
/// **Renderer contract:** `weights[i]` is the weight of the mesh's morph target `i`, in the
/// order of the glTF mesh's `extras.targetNames` (`names` repeats them). Before skinning, each
/// vertex is displaced by `Σ weights[i] × POSITION delta of target i` (and NORMAL deltas when the
/// file has them; deltas are in the bind pose's mesh space, as glTF specifies). Missing or extra
/// entries count as 0, and with no `MorphWeights` the mesh draws with all weights 0 (the glTF
/// default `mesh.weights`). Like `Pose`, it is derived state: the renderer reads it and never
/// writes it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct MorphWeights {
    /// Weight per morph target, in the mesh's target order.
    pub weights: Vec<f32>,
    /// Target names, in the same order (informational; the renderer goes by index).
    pub names: Vec<String>,
    /// The eased expression before blinks and speech are layered on (animation state).
    pub base: Vec<f32>,
}
component!(MorphWeights, "MorphWeights");

/// A 3D Gaussian splat cloud placed by this entity's transform: a standard 3DGS `.ply` or a
/// Niantic `.spz` (a project path, like mesh assets). Splats carry their own baked lighting, are
/// sorted by depth every frame the view changes, and are hidden behind meshes in front of them.
///
/// Files keep their own axes: 3DGS training output is usually y-down, so a rotation of
/// `[180, 0, 0]` (or `[0, 0, 180]`) on the entity stands it upright.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Splat {
    pub asset: String,
    /// Multiplies every splat's opacity (0..1).
    pub opacity: f32,
    pub visible: bool,
    /// Show the splats' own colours (default). A captured or generated splat world is a finished
    /// picture, so its colours are undone through the frame's exposure and tone curve and come
    /// out as they were painted; bloom, vignette, the painterly pass and what `Environment::film`
    /// lays over the picture (its colour table, `auto_exposure`) still apply. Off: the colours are
    /// scene light like a mesh's, and exposure and tone mapping change them.
    pub true_color: bool,
}
component!(Splat, "Splat");

impl Default for Splat {
    fn default() -> Self {
        Splat { asset: String::new(), opacity: 1.0, visible: true, true_color: true }
    }
}

/// Where an emitter's particles are born, in the emitter's own space ([`ParticleEmitter::shape`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EmitShape {
    /// At the emitter's origin.
    #[default]
    Point,
    /// Anywhere on a flat disc of `radius` on the emitter's XZ plane.
    Disc,
    /// On the XZ plane between `inner_radius` and `radius`.
    Ring,
    /// Along the emitter's X axis, `radius` either side of its origin: a row of jets along a
    /// pool's side, a line of rain.
    Line,
}

/// How an emitter's particles set off ([`ParticleEmitter::velocity`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EmitVelocity {
    /// Within `spread_deg` of `direction`, at `speed`.
    #[default]
    Cone,
    /// Outward from the emitter's Y axis at `speed`, and upward at `lift`: what air does when it
    /// is driven down onto the ground and spreads.
    Radial,
}

/// How particles are laid over the picture ([`ParticleEmitter::blend`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticleBlend {
    /// Covers what is behind it: dust, smoke, spray.
    #[default]
    Alpha,
    /// Adds its light to what is behind it: sparks, fire, glints.
    Additive,
}

/// A cloud of soft particles (dust, smoke, spray, sparks) at this entity's transform.
///
/// Particles keep no state. Where each one is, how big and how faint, is worked out on the GPU
/// from this component alone (`age` is its clock, advanced by the simulation), so a world with
/// emitters still steps, hashes, saves and replays exactly as one without, and a capture of the
/// same tick is always the same picture, in a window, a capture or a viewer.
/// The cost of that: the cloud belongs to its emitter. Moving the emitter moves every particle
/// with it, and changing `speed`, `wind` or `drag` moves the ones already in the air, so change
/// them gradually. `intensity` is the field to animate: it thins or fills the cloud without
/// re-timing anything.
///
/// `shape` and `direction` are in the emitter's space (its rotation turns them, its scale sizes
/// the shape); `gravity` and `wind` are in the world's. Particles are hidden behind meshes in
/// front of them and fade where they meet a surface (`soft`). They cast no shadows, but for `solid` ones.
///
/// A flame: `{"max": 60, "lifetime": 0.9, "shape": "disc", "radius": 0.15, "gravity": [0, 3, 0], "lit": false,
/// "blend": "additive", "swirl": {"speed": 0.5, "size": 0.4}, "over_life": [{"at": 0, "size": 0.1, "color": [6, 3, 1,
/// 0.6]}, {"at": 0.4, "size": 0.35, "color": [5, 1.2, 0.2, 0.5]}, {"at": 1, "size": 0.1, "color": [1, 0.1, 0, 0]}]}`.
/// Sparks that bounce: `{"burst": true, "gravity": [0, -9.8, 0], "drag": 0.2, "floor": {"height": 0.02}, "stretch":
/// 0.03, "speed": [2, 5], "size": [0.03, 0.02], "lit": false, "color": [8, 4, 1, 1], "color_end": [4, 0.6, 0.1, 1]}`.
///
/// Dust driven outward along the ground by air coming down, in a 6 m circle:
/// `{"max": 900, "lifetime": 2.8, "shape": "ring", "inner_radius": 1.5, "radius": 6, "velocity":
/// "radial", "speed": [6, 12], "lift": [0.5, 3], "drag": 1.2, "gravity": [0, -0.6, 0], "size":
/// [0.8, 3.5], "color": [0.62, 0.52, 0.4, 0.5], "color_end": [0.7, 0.62, 0.5, 0]}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ParticleEmitter {
    /// How many particles the cloud holds at full `intensity` (at most 4096).
    pub max: u32,
    /// Seconds a particle lasts.
    pub lifetime: f32,
    /// How much shorter a particle's life may be, as a share of `lifetime` (0..1).
    pub lifetime_jitter: f32,
    /// The share of the cloud that is alive, 0..1.
    pub intensity: f32,
    /// All particles are born together when `age` is 0 and the cloud plays once (a puff, a
    /// spark shower), instead of being born one after another for as long as the emitter lives.
    pub burst: bool,
    pub shape: EmitShape,
    /// The disc's radius, or the ring's outer radius, in metres.
    pub radius: f32,
    /// The ring's inner radius.
    pub inner_radius: f32,
    pub velocity: EmitVelocity,
    /// The cone's axis, in the emitter's space.
    pub direction: [f32; 3],
    /// The cone's half angle in degrees (180 = every direction).
    pub spread_deg: f32,
    /// Starting speed, between these two, in metres per second.
    pub speed: [f32; 2],
    /// `radial` only: starting upward speed, between these two.
    pub lift: [f32; 2],
    /// World-space acceleration, metres per second squared. Dust and smoke want far less than
    /// 9.8, or a little upward.
    pub gravity: [f32; 3],
    /// How quickly the air stops a particle (per second). 0 = none: particles fly on.
    pub drag: f32,
    /// World-space wind, metres per second: what particles drift at once drag has slowed them.
    pub wind: [f32; 3],
    /// A particle's width in metres when born and when it dies, give or take a third.
    pub size: [f32; 2],
    /// Colour (linear RGB) and opacity when born.
    pub color: [f32; 4],
    /// Colour and opacity at the end of life. Particles also fade in and out at both ends.
    pub color_end: [f32; 4],
    /// Metres over which a particle fades out where it meets a surface, so its flat card
    /// doesn't show as a hard line on the ground.
    pub soft: f32,
    /// Lit by the sun and the sky like a surface (dust, smoke). Off: `color` is the light the
    /// particle gives out itself (sparks, fire).
    pub lit: bool,
    pub blend: ParticleBlend,
    /// Changes which way each particle goes: two emitters with different seeds don't mirror
    /// each other.
    pub seed: u32,
    pub visible: bool,
    /// Seconds the emitter has been running: the cloud's clock. The simulation advances it every
    /// tick; set it to 0 to play a `burst` again. A world that isn't running shows the cloud as
    /// it is at this age (0 = nothing in the air yet), so set a few seconds to look at one.
    pub age: f32,
    /// Seconds of its own motion each particle is drawn stretched over, trailing behind it
    /// along the way it is going: a streak, as water in a jet or rain reads, rather than a dot.
    /// 0 (the default) draws round cards.
    pub stretch: f32,
    /// Nozzles: particles leave from this many points evenly spaced round a ring's outer edge
    /// (or a disc's), or along a line, each slot always from the same one, so a nozzle's
    /// particles follow one another along one path. A radial emitter's `spread_deg` is then how
    /// far each may stray from straight out. 0 (the default): from anywhere on the shape.
    pub jets: u32,
    /// The share of its life over which a particle fades in, and the share over which it fades
    /// out. Default `[0.1, 0.34]`; water lands whole: `[0, 0.03]`.
    pub fade: [f32; 2],
    /// Water thrown from nozzles, moving as water does ([`Water`]): a glassy column that breaks
    /// into drops, drag on each drop by its size, and splashes where they fall into a pool.
    /// `drag` and `size[1]` are then not used; give `stretch` as the camera's shutter (about
    /// 1/60 s) for the drops' streaks.
    pub water: Option<Water>,
    /// A picture on each particle, or a sheet of them that plays, instead of a soft puff.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub picture: Option<crate::ParticlePicture>,
    /// Size and colour at moments of a life, in order, at most 8: used instead of `size`, `color` and `color_end`
    /// when there are any. (`fade` still fades both ends.)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub over_life: Vec<crate::LifeKey>,
    /// Eddies in the air that carry the particles about.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swirl: Option<crate::Swirl>,
    /// Places that draw them in, push them off or send them round, at most 4.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pulls: Vec<crate::Pull>,
    /// A level floor they land on and bounce from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floor: Option<crate::ParticleFloor>,
    /// Each bursts into more on its way: a firework.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<crate::Split>,
    /// The entity on whose surface they are born, anywhere on it and straight out of it give or take `spread_deg`,
    /// instead of at `shape`: something burning, dissolving, shedding dust; a terrain, all over. (This emitter's own name
    /// works too. A figure gives them off as it stands in its file, not as it is posed.) Then `velocity`, `direction`,
    /// `lift` and `jets` aren't used, and `speed` is metres per second whatever the scale of either.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub surface_of: String,
    /// The particles are copies of this entity's own mesh, lit and shadowed like anything else, which then isn't drawn
    /// where the entity stands: chips, shells, coins, leaves. `size` scales the mesh as it stands (so `[1, 1]` leaves it
    /// as large, give or take a third), colours come from its material, and at most 1024 are drawn. For looks only:
    /// nothing can touch them.
    #[serde(skip_serializing_if = "is_false")]
    pub solid: bool,
    /// The most a particle turns each second, either way, in degrees. 0 stands each upright: flames, signs. Not
    /// given, cards turn slowly and solid ones tumble, each from a way of its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spin_deg: Option<f32>,
}

/// How a [`ParticleEmitter`]'s water moves: real water's numbers, in metres and seconds.
///
/// Each jet stays one unbroken column for its breakup length, which grows with its speed and
/// bore (turbulent, a fountain's: L/D = 8.51 We^0.32; laminar: 13 sqrt We), then breaks into
/// drops about the bore across, some much smaller. Air slows each drop toward its own falling
/// speed (a 2 mm drop 6.5 m/s, a 0.3 mm one 1.2 m/s) and the wind: big drops fall through,
/// small ones hang as mist and drift. A drop that reaches `surface` is gone into it, or (a
/// `splash` share) throws up a splash droplet that falls back in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Water {
    /// The nozzle's bore, metres.
    pub nozzle: f32,
    /// A smooth laminar jet (a glass rod of water that holds far longer) rather than a
    /// fountain's ordinary turbulent one.
    pub laminar: bool,
    /// World height of the pool the drops fall into. None: they fall until their life ends.
    pub surface: Option<f32>,
    /// The share of drops landing in the pool that throw up a splash droplet.
    pub splash: f32,
    /// World units per metre, when the world isn't built in metres.
    pub scale: f32,
}

impl Default for Water {
    fn default() -> Self {
        Water { nozzle: 0.01, laminar: false, surface: None, splash: 0.4, scale: 1.0 }
    }
}
component!(ParticleEmitter, "ParticleEmitter");

impl ParticleEmitter {
    /// The most particles one emitter draws.
    pub const MAX: u32 = 4096;
}

impl Default for ParticleEmitter {
    fn default() -> Self {
        ParticleEmitter {
            max: 256,
            lifetime: 2.0,
            lifetime_jitter: 0.3,
            intensity: 1.0,
            burst: false,
            shape: EmitShape::Point,
            radius: 1.0,
            inner_radius: 0.0,
            velocity: EmitVelocity::Cone,
            direction: [0.0, 1.0, 0.0],
            spread_deg: 25.0,
            speed: [1.0, 2.0],
            lift: [0.0, 1.0],
            gravity: [0.0, -0.5, 0.0],
            drag: 1.0,
            wind: [0.0; 3],
            size: [0.3, 1.2],
            color: [0.7, 0.66, 0.6, 0.5],
            color_end: [0.7, 0.66, 0.6, 0.0],
            soft: 0.5,
            lit: true,
            blend: ParticleBlend::Alpha,
            seed: 1,
            visible: true,
            age: 0.0,
            stretch: 0.0,
            jets: 0,
            fade: [0.1, 0.34],
            water: None,
            picture: None,
            over_life: Vec::new(),
            swirl: None,
            pulls: Vec::new(),
            floor: None,
            split: None,
            surface_of: String::new(),
            solid: false,
            spin_deg: None,
        }
    }
}

/// Turns this entity's mesh (usually a `plane` primitive: a pool, a lake, a polished floor) into a
/// planar mirror. The renderer draws the scene mirrored across the mesh's top surface (the
/// entity's local XZ plane at the mesh's highest local Y; +Y is the normal) into a smaller texture and lays it over the surface with a Fresnel
/// falloff and a gentle ripple. The `MeshRenderer` material is what shows where the reflection
/// is faint (looking straight down). One reflecting surface per frame: the first one found.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Reflection {
    /// How much of the reflection shows, 0..1 (at grazing angles; less looking straight down).
    pub strength: f32,
    /// Ripple distortion, 0 (a still mirror) to about 1 (wind on water).
    pub ripple: f32,
    /// Size of the mirrored image as a fraction of the screen (0.25..1; 0.5 = half resolution).
    pub resolution: f32,
    /// Samples a pixel for smoothing the mirrored image's edges: 4, 2 or 1, or 0 (the default)
    /// for the scene's own (`Environment::edge_samples`). The mirrored image is small, rippled
    /// and faint, so its edges show little, while its triangles are small enough on it that the
    /// samples cost more there than anywhere: 1 is the setting for a device short of time.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub edge_samples: u32,
    pub visible: bool,
}
component!(Reflection, "Reflection");

impl Default for Reflection {
    fn default() -> Self {
        Reflection { strength: 0.85, ripple: 0.3, resolution: 0.5, edge_samples: 0, visible: true }
    }
}

// ----- Screen-space UI -----
//
// UI is drawn by the renderer over the finished frame (after tone mapping), in the window and in
// captures alike. Layout is in UI units: 1 unit is 1/720 of the screen height, so a layout reads
// the same at 540p, 720p, 4K or on a high-DPI window, while text is rasterized at the real pixel
// size and stays crisp. +x is right, +y is down. Colours are display (sRGB) values, as in CSS.
//
// An element with a `Parent` that is itself a UI element is placed inside the parent's rectangle
// instead of the screen, inherits its opacity and visibility, and draws on top of it.

/// Where an element sits in its container (the screen, or its UI parent). The same point of the
/// element is pinned there: `bottom` centres the element's bottom edge on the container's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UiAnchor {
    TopLeft,
    Top,
    TopRight,
    Left,
    #[default]
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl UiAnchor {
    /// The anchor as a fraction of the container: (0, 0) top-left to (1, 1) bottom-right.
    pub fn fraction(self) -> [f32; 2] {
        match self {
            UiAnchor::TopLeft => [0.0, 0.0],
            UiAnchor::Top => [0.5, 0.0],
            UiAnchor::TopRight => [1.0, 0.0],
            UiAnchor::Left => [0.0, 0.5],
            UiAnchor::Center => [0.5, 0.5],
            UiAnchor::Right => [1.0, 0.5],
            UiAnchor::BottomLeft => [0.0, 1.0],
            UiAnchor::Bottom => [0.5, 1.0],
            UiAnchor::BottomRight => [1.0, 1.0],
        }
    }
}

/// Horizontal alignment of each line inside a text block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UiAlign {
    Left,
    #[default]
    Center,
    Right,
}

/// A line or block of text on screen: subtitles, prompts, title cards, the date.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiText {
    /// The text; `\n` breaks lines.
    pub text: String,
    /// `"serif"` (EB Garamond), `"sans"` (Lato), `"inter"` (with `"inter-light"` and
    /// `"inter-medium"`; a neutral sans drawn for interfaces), or a project path to a
    /// `.ttf`/`.otf`. A variable font takes its axes after `#`:
    /// `"assets/fonts/Jost.ttf#wght=500"`, `"assets/fonts/Fraunces.ttf#wght=700,opsz=36,SOFT=100"`.
    pub font: String,
    /// Font size (em height) in UI units (1/720 of the screen height).
    pub font_size: f32,
    /// Display RGBA (sRGB, 0..1).
    pub color: [f32; 4],
    pub align: UiAlign,
    pub anchor: UiAnchor,
    /// Moves the element from its anchor, in UI units (+y down).
    pub offset: [f32; 2],
    /// Wraps words onto new lines past this width in UI units (0 = no wrapping). Centred text
    /// wraps into even lines (no lone last word) unless `fill_lines` is set.
    pub max_width: f32,
    /// Line spacing as a multiple of `font_size`.
    pub line_height: f32,
    /// At most this many lines (0 = no limit): the last one kept ends in "…" when the text
    /// runs on. With `max_lines: 1` and a `max_width`, a long name in a list row stays on its row.
    pub max_lines: u32,
    /// With a `max_width`: one line, scaled down until it fits that width, instead of
    /// wrapping (a headline on a narrow screen).
    pub shrink: bool,
    /// Multiplies the colour's alpha, 0..1: animate it to fade a card in and out.
    pub opacity: f32,
    /// Strength of a soft dark drop shadow behind the glyphs, 0..1 (0 = none). Keeps text
    /// readable over a bright frame.
    pub shadow: f32,
    /// Draw order: higher draws on top. Children draw above their parent.
    pub z: i32,
    pub visible: bool,
    /// Turns the text about the centre of its block, in degrees clockwise (a stamp, a heading
    /// set at a jaunty angle). Only how it's drawn: layout and hit testing keep the unturned box.
    #[serde(skip_serializing_if = "is_zero")]
    pub rotation: f32,
    /// Wraps centred text as a paragraph is set: each line takes every word that fits before
    /// the next begins, so the first lines run the full `max_width` and the last is whatever
    /// is left. Off (the default), centred text is wrapped into even lines instead. Text
    /// aligned left or right always wraps this way.
    #[serde(skip_serializing_if = "is_false")]
    pub fill_lines: bool,
    /// Stem darkening, 0..1 (0, the default: the glyphs as the font draws them). Small text
    /// whose strokes are only a pixel or two wide reads thin, most of all on a panel in a
    /// headset, where it is also minified; this deepens each glyph's antialiased edge, as
    /// FreeType's stem darkening does, so the strokes carry more ink without blurring. At 1 a
    /// half-covered pixel is drawn about 90% covered; the stems' solid cores don't change.
    #[serde(skip_serializing_if = "is_zero")]
    pub weight: f32,
}
component!(UiText, "UiText");

fn is_false(v: &bool) -> bool {
    !*v
}

impl Default for UiText {
    fn default() -> Self {
        UiText {
            text: String::new(),
            font: "sans".into(),
            font_size: 28.0,
            color: [1.0, 1.0, 1.0, 1.0],
            align: UiAlign::Center,
            anchor: UiAnchor::Center,
            offset: [0.0; 2],
            max_width: 0.0,
            line_height: 1.25,
            max_lines: 0,
            shrink: false,
            opacity: 1.0,
            shadow: 0.0,
            z: 0,
            visible: true,
            rotation: 0.0,
            fill_lines: false,
            weight: 0.0,
        }
    }
}

/// A filled (optionally rounded and bordered) rectangle: a dialogue box, a letterbox bar, a
/// full-screen fade. UI children are laid out inside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiPanel {
    pub anchor: UiAnchor,
    pub offset: [f32; 2],
    /// Width and height in UI units. 0 on an axis fills the container on that axis (`[0, 0]`
    /// covers the whole screen).
    pub size: [f32; 2],
    /// Display RGBA (sRGB, 0..1).
    pub color: [f32; 4],
    /// Corner radius in UI units.
    pub corner_radius: f32,
    /// Each corner's own radius in UI units: top left, top right, bottom right, bottom left.
    /// All zero (the default) uses `corner_radius` for every corner. A tag with a round end is
    /// `[h/2, 6, 6, h/2]`.
    pub corner_radii: [f32; 4],
    /// Border width in UI units (0 = none), drawn inside the edge.
    pub border_width: f32,
    pub border_color: [f32; 4],
    /// Multiplies alpha for the panel and everything inside it.
    pub opacity: f32,
    /// Draw order: higher draws on top. A screen element with no UI parent and a negative `z`
    /// is a backdrop: it and everything inside it draw behind the 3D world instead of over it
    /// (paper behind a board, a painted sky behind a model), and the world's own sky isn't drawn.
    pub z: i32,
    pub visible: bool,
    /// A watercolor wash over the fill, 0..1 (0 = flat): pigment pooling at the edge, soft
    /// blotches, paper grain and a brushed outline, drawn on the GPU.
    #[serde(skip_serializing_if = "is_zero")]
    pub wash: f32,
    /// Draws the panel as a luminous orb instead of a box, 0..1 (0 = off; higher is livelier):
    /// two wavering rings in a soft halo, tinted by `color` with rings in `border_color`. The
    /// rings fill the middle of the panel; the rest of the panel is room for the halo. Drawn on
    /// the GPU.
    #[serde(skip_serializing_if = "is_zero")]
    pub orb: f32,
    /// The orb's animation time in seconds. Whoever animates it advances this; the renderer
    /// reads no clock, so a frame is the same wherever it is drawn.
    #[serde(skip_serializing_if = "is_zero")]
    pub orb_time: f32,
    /// How much the orb's rings turn, 0..1 (0 = they only waver).
    #[serde(skip_serializing_if = "is_zero")]
    pub orb_swirl: f32,
    /// How far the orb's two rings are turned in 3D, in radians, each about its own axis in the
    /// screen's plane (the axes cross at right angles): a wheel within a wheel. 0 and every
    /// multiple of π show them flat. Whoever animates it advances this smoothly; the rings follow
    /// it directly.
    #[serde(skip_serializing_if = "is_zero")]
    pub orb_turn: f32,
    /// A hard shadow under the panel (no blur, like a plate printed slightly off register):
    /// its colour (alpha 0 = none) and how far it's offset, in UI units (+y down).
    #[serde(skip_serializing_if = "is_clear")]
    pub shadow_color: [f32; 4],
    pub shadow_offset: [f32; 2],
    /// A picture over the fill (paper, cloth), under the panel's text, clipped to its corners.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub texture: String,
    /// How many UI units the texture spans, so its grain is the same size on every panel that
    /// shares it (0 stretches it over the panel).
    #[serde(skip_serializing_if = "is_zero")]
    pub texture_span: f32,
    /// Draws the outline by hand, 0..1 (0 = ruled): the edge wavers like a line from a felt pen
    /// and the border's weight breathes a little, the same way every frame. Each panel wavers
    /// differently, so a grid of tiles doesn't repeat. The shadow and texture follow the same
    /// edge. Layout and hit testing keep the ruled box.
    #[serde(skip_serializing_if = "is_zero")]
    pub sketch: f32,
    /// Breaks the border into dashes: the length of a dash and of the gap after it, in UI units
    /// along the outline (`[0, 0]` = a solid line). The pattern is fitted so it closes evenly.
    #[serde(skip_serializing_if = "is_zero2")]
    pub border_dash: [f32; 2],
    /// How the panel's colour meets what is under it: `""` (the default) lays it over;
    /// `"multiply"` darkens what's there by it, like a wash of pigment on paper (white changes
    /// nothing); `"add"` adds it as light, like a glow on slate (black changes nothing);
    /// `"screen"` lightens what's there toward it without ever passing white, like chalk dust
    /// or a pale glaze on a dark ground (black changes nothing). Alpha and `opacity` scale the
    /// effect. Text and pictures on the panel are laid over as usual.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub blend: String,
    /// Turns the panel about its centre, in degrees clockwise, with its own text and picture.
    /// Only how it's drawn: layout, its children and hit testing keep the unturned box.
    #[serde(skip_serializing_if = "is_zero")]
    pub rotation: f32,
    /// Lets the fill run like wet paint, 0..1 (0 = a clean edge): the outline wanders in broad
    /// lobes and frays into overlapping, feathered layers, as a wash dries on paper. The paint
    /// keeps to the panel's box, so the body is drawn inset by up to 14% of the shorter side
    /// and its edge runs out from there: size the panel that much larger than the area to
    /// cover. With `wash`, pigment gathers in a thin tide line along the frayed edge.
    #[serde(skip_serializing_if = "is_zero")]
    pub bleed: f32,
    /// The tooth of the surface under the fill, 0..1 (0 = smooth), without a picture: a fine
    /// grain that shades the colour a little lighter and darker, and scattered specks, like
    /// paper, slate or cut stone. Its scale is fixed in UI units, so it matches across panels.
    #[serde(skip_serializing_if = "is_zero")]
    pub grain: f32,
    /// With `bleed`: how crisply the wash dries, 0..1. At 0 its edge feathers out over a wide
    /// band, as ink spreading into wet paper. At 1 it is a hand-painted watercolor edge: ragged
    /// within a few pixels, a tide line just inside it where the pigment pooled as it dried,
    /// and an outline that bites in more than it bulges out, so the wash keeps inside the shape
    /// it was painted in.
    #[serde(skip_serializing_if = "is_zero")]
    pub crisp: f32,
    /// Clouds the fill like polished stone, 0..1 (0 = flat): folded layers that sink darker
    /// and rise paler, with fine banding where they turn.
    #[serde(skip_serializing_if = "is_zero")]
    pub cloud: f32,
    /// Lets what's under the panel show through pits and drag marks, 0..1 (0 = solid), like
    /// chalk on slate or a brush running dry. On a `stroke` the marks run along the line.
    #[serde(skip_serializing_if = "is_zero")]
    pub dry: f32,
    /// Draws the panel as one stroke of a pen, brush or chalk along its longer side, instead of
    /// a box: a line this many UI units thick (0 = a box). The rest of the shorter side is room
    /// for the line to wander: `sketch` is how much of it the line uses (0 = ruled), its weight
    /// swelling and easing as it goes. A border is drawn along both sides of the line.
    #[serde(skip_serializing_if = "is_zero")]
    pub stroke: f32,
    /// Draws veins across the panel instead of filling it: a line this many UI units thick at
    /// its widest (0 = a box) that wanders from one edge to another, swelling and pinching, with
    /// two finer branches: a crack in stone, a pale vein, a mended seam. `wash` softens it,
    /// as a vein seen inside the stone. A border is drawn along both sides of the vein.
    #[serde(skip_serializing_if = "is_zero")]
    pub veins: f32,
    /// What `sketch`, `bleed`, `grain`, `cloud`, `dry`, `stroke` and `veins` are drawn from
    /// (0 = from the entity, so each panel differs): panels with the same seed and size are
    /// painted alike, whatever they are and whenever they were spawned. Never from the clock: a
    /// panel paints the same every frame.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub seed: u32,
    /// Draws the panel as liquid, 0..1 (0 = a flat box). Clear, it is glass: it softens what is
    /// behind it, bends it at the edge, and tints it with `color`, whose alpha is how much it
    /// hides (keep it high where words sit). With `liquid_metal` it is polished gold. Its edge
    /// is a hairline in `border_color`, or gold (`gild`). It is still: nothing moves unless
    /// `liquid_flow` does. `wash`, `sketch`, `border_dash` and the painted fills don't apply.
    /// What is behind is seen through a panel on the screen; in a `UiKeep` or on a world-space
    /// panel the body is only as clear as `color`.
    #[serde(skip_serializing_if = "is_zero")]
    pub liquid: f32,
    /// How much of the body is polished gold, 0..1.
    #[serde(skip_serializing_if = "is_zero")]
    pub liquid_metal: f32,
    /// How calm and bright the gold lies away from its edge, 0..1, so dark words read on it.
    #[serde(skip_serializing_if = "is_zero")]
    pub liquid_calm: f32,
    /// Where the gold's slow swell has got to. Whoever animates it moves this; the renderer reads
    /// no clock.
    #[serde(skip_serializing_if = "is_zero")]
    pub liquid_flow: f32,
    /// With `liquid`: how much of the edge (`border_width` thick) is polished gold, 0..1, over
    /// `border_color`. With a clear `color` the panel is a gold frame round what's behind it.
    #[serde(skip_serializing_if = "is_zero")]
    pub gild: f32,
}
component!(UiPanel, "UiPanel");

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero2(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

fn is_zero4(v: &[f32; 4]) -> bool {
    *v == [0.0; 4]
}

impl UiImage {
    /// The part of the texture shown, as `[u0, v0, u1, v1]` (the whole of it without a region).
    pub fn uv(&self) -> [f32; 4] {
        let [x, y, w, h] = self.region;
        if w <= 0.0 || h <= 0.0 { [0.0, 0.0, 1.0, 1.0] } else { [x, y, x + w, y + h] }
    }

    /// The part of the mask laid over the picture, as `[u0, v0, u1, v1]`, while the picture is
    /// being revealed through one (`None` with no mask, or once `reach` is 1).
    pub fn mask_uv(&self) -> Option<[f32; 4]> {
        if self.mask.is_empty() || self.reach >= 1.0 {
            return None;
        }
        let [x, y, w, h] = self.mask_region;
        Some(if w <= 0.0 || h <= 0.0 { [0.0, 0.0, 1.0, 1.0] } else { [x, y, x + w, y + h] })
    }
}

fn is_clear(c: &[f32; 4]) -> bool {
    c[3] <= 0.0
}

impl Default for UiPanel {
    fn default() -> Self {
        UiPanel {
            anchor: UiAnchor::Center,
            offset: [0.0; 2],
            size: [200.0, 100.0],
            color: [0.0, 0.0, 0.0, 0.6],
            corner_radius: 0.0,
            corner_radii: [0.0; 4],
            border_width: 0.0,
            border_color: [1.0, 1.0, 1.0, 1.0],
            opacity: 1.0,
            z: 0,
            visible: true,
            wash: 0.0,
            orb: 0.0,
            orb_time: 0.0,
            orb_swirl: 0.0,
            orb_turn: 0.0,
            shadow_color: [0.0; 4],
            shadow_offset: [3.0, 4.0],
            texture: String::new(),
            texture_span: 0.0,
            sketch: 0.0,
            border_dash: [0.0; 2],
            blend: String::new(),
            rotation: 0.0,
            bleed: 0.0,
            grain: 0.0,
            crisp: 0.0,
            cloud: 0.0,
            dry: 0.0,
            stroke: 0.0,
            veins: 0.0,
            seed: 0,
            liquid: 0.0,
            liquid_metal: 0.0,
            liquid_calm: 0.0,
            liquid_flow: 0.0,
            gild: 0.0,
        }
    }
}

/// A flat picture in the world, for 2D games: a character, a tile, a bullet, a card on a table.
/// It is drawn at its entity's `Transform`, facing the camera, in exact colours (no lighting,
/// no tone mapping), over the 3D scene and under the screen UI (`UiPanel`, `UiText`...). A
/// screen backdrop (a root `UiPanel` or `UiImage` with a negative `z`) is drawn behind it.
///
/// With an orthographic camera (`Camera.ortho_height`) a world unit is a fixed number of
/// pixels: at `ortho_height: 720` on a 720-pixel-tall screen, a sprite at translation
/// `[x, y, 0]` with `size: [0, 0]` shows each texel as one pixel, `x` to the right and `y` up
/// from the camera. `Transform.rotation`'s Z turns it and `Transform.scale` stretches it (a
/// negative scale mirrors it); `Parent` carries it with another entity, `Tween` moves it.
///
/// Draw order is `layer` (higher on top); within a layer, what is farther from the camera is
/// drawn first, then the lower entity id. Taps land on the topmost sprite under the pointer (a
/// `tap` event named after its entity), ahead of meshes. A sheet of frames is one texture with
/// `rect` picking the frame; `SpriteAnimation` steps through frames over time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Sprite {
    /// The picture: a project image path (`assets/hero.png`) or forge hash. Empty draws a
    /// plain rectangle in `tint` (give it a `size`).
    pub texture: String,
    /// The part of the texture shown, `[x, y, width, height]` in texels from its top-left: a
    /// frame of a sprite sheet, a tile of a tileset. All zero (the default) shows the whole
    /// texture.
    #[serde(skip_serializing_if = "is_zero4")]
    pub rect: [f32; 4],
    /// Width and height in world units, before `Transform.scale`. 0 on one axis keeps the
    /// picture's shape from the other; both 0 (the default) is one world unit per texel of
    /// what is shown.
    pub size: [f32; 2],
    /// The point of the picture that sits at the entity's position, as fractions from its
    /// left and bottom edges: `[0.5, 0.5]` (the default) its middle, `[0.5, 0]` the middle of
    /// its bottom edge (a character standing on its feet), `[0, 1]` its top-left corner. It
    /// turns about this point.
    pub pivot: [f32; 2],
    /// Mirrors the picture left to right (`[true, false]`: a character facing the other way)
    /// or top to bottom.
    pub flip: [bool; 2],
    /// Multiplies the picture (display RGBA); the alpha fades it.
    pub tint: [f32; 4],
    /// Draw order: higher layers are drawn over lower ones (background 0, characters 10,
    /// effects 20).
    pub layer: i32,
    pub visible: bool,
    /// How an enlarged picture is sampled. `false` (the default) keeps each texel a crisp
    /// square, as pixel art wants; `true` blends between texels, for painted or photographic
    /// art shown larger than it was drawn. Pictures shown smaller are averaged either way.
    pub smooth: bool,
}
component!(Sprite, "Sprite");

impl Default for Sprite {
    fn default() -> Self {
        Sprite {
            texture: String::new(),
            rect: [0.0; 4],
            size: [0.0; 2],
            pivot: [0.5, 0.5],
            flip: [false; 2],
            tint: [1.0; 4],
            layer: 0,
            visible: true,
            smooth: false,
        }
    }
}

impl Sprite {
    /// The texels shown, `[x, y, width, height]`, for a texture of `texture_size` pixels: `rect`
    /// kept inside the texture, or the whole of it.
    pub fn texels(&self, texture_size: (u32, u32)) -> [f32; 4] {
        let (tw, th) = (texture_size.0.max(1) as f32, texture_size.1.max(1) as f32);
        let [x, y, w, h] = self.rect;
        if w <= 0.0 || h <= 0.0 {
            return [0.0, 0.0, tw, th];
        }
        let (x, y) = (x.clamp(0.0, tw), y.clamp(0.0, th));
        [x, y, w.min(tw - x), h.min(th - y)]
    }

    /// Width and height in world units before the entity's scale, for a texture of
    /// `texture_size` pixels (see `size`).
    pub fn world_size(&self, texture_size: (u32, u32)) -> [f32; 2] {
        let [_, _, tw, th] = self.texels(texture_size);
        let (tw, th) = (tw.max(1e-6), th.max(1e-6));
        match self.size {
            [w, h] if w > 0.0 && h > 0.0 => [w, h],
            [w, _] if w > 0.0 => [w, w * th / tw],
            [_, h] if h > 0.0 => [h * tw / th, h],
            _ => [tw, th],
        }
    }
}

/// A picture on screen (a project image path or forge hash), stretched to `size`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiImage {
    pub texture: String,
    pub anchor: UiAnchor,
    pub offset: [f32; 2],
    /// Width and height in UI units. 0 on an axis keeps the image's aspect from the other axis
    /// (both 0: the image's own pixel size, in UI units).
    pub size: [f32; 2],
    /// Multiplies the image (display RGBA).
    pub tint: [f32; 4],
    /// Rounds the image's corners, in UI units (0 = square).
    pub corner_radius: f32,
    pub opacity: f32,
    pub z: i32,
    pub visible: bool,
    /// Turns the picture about its centre, in degrees clockwise (a fanned hand of cards). Only
    /// how it's drawn: layout and hit testing keep the unturned box.
    #[serde(skip_serializing_if = "is_zero")]
    pub rotation: f32,
    /// Shows only part of the texture: `[x, y, width, height]` as fractions of it, from its
    /// top-left (a glyph in an atlas, a frame of a sprite sheet). All zero (the default) shows
    /// the whole picture. A size left at 0 takes the region's aspect and pixel size.
    #[serde(skip_serializing_if = "is_zero4")]
    pub region: [f32; 4],
    /// Reveals the picture through a mask: a second texture (a project image path) whose red
    /// channel says, pixel by pixel, when that part of the picture appears, from 0 (first) to 1
    /// (last; 255 in an 8-bit file). The picture shows where the mask is at most `reach`, with
    /// a soft edge 1/64 wide, so raising `reach` from 0 to 1 plays the reveal: a digit written
    /// stroke by stroke (the mask holds how far along its strokes the pen reaches each pixel),
    /// a wipe (a gradient), a fuse burning down. Empty (the default) shows the whole picture.
    /// The mask is laid over the same box as the picture and turns with it. It is loaded as
    /// soon as it is named, whatever `reach` is: name it ahead of the reveal (on any picture,
    /// shown or hidden) and the first frame of the reveal won't wait on the file.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub mask: String,
    /// The part of the mask that lies over the picture, `[x, y, width, height]` as fractions of
    /// the mask from its top-left, as `region` is for the texture (a mask atlas laid out like
    /// the picture's). All zero (the default) uses the whole mask.
    #[serde(skip_serializing_if = "is_zero4")]
    pub mask_region: [f32; 4],
    /// How far the reveal has got, 0..1: 0 shows nothing (but what the mask marks 0), 1 (the
    /// default) the whole picture, as if it had no mask. Whoever animates it advances it; the
    /// renderer reads no clock. Leave it at 1 once the reveal is done, so the picture costs
    /// what an unmasked one does.
    #[serde(skip_serializing_if = "is_one")]
    pub reach: f32,
    /// A second tint the picture shades into across its box, from `tint` at the top-left
    /// corner to this at the bottom-right (display RGBA): gilt lettering lit from above, a
    /// ribbon running into shade. All zero (the default) is `tint` throughout.
    #[serde(skip_serializing_if = "is_zero4")]
    pub tint_to: [f32; 4],
    /// Softens and spreads the picture by about this many UI units (0 = sharp): a blurred
    /// copy to lay under the sharp one, tinted, as a glow, a bruise or a soft shadow. Five
    /// taps of the picture's smaller levels: cheap, and good up to about a tenth of its size.
    #[serde(skip_serializing_if = "is_zero")]
    pub soften: f32,
}
component!(UiImage, "UiImage");

impl Default for UiImage {
    fn default() -> Self {
        UiImage {
            texture: String::new(),
            anchor: UiAnchor::Center,
            offset: [0.0; 2],
            size: [0.0; 2],
            tint: [1.0; 4],
            corner_radius: 0.0,
            opacity: 1.0,
            z: 0,
            visible: true,
            rotation: 0.0,
            region: [0.0; 4],
            mask: String::new(),
            mask_region: [0.0; 4],
            reach: 1.0,
            tint_to: [0.0; 4],
            soften: 0.0,
        }
    }
}

/// Stacks a UI element's children top to bottom, like a column of paragraphs: each visible
/// child starts below the one before it (in spawn order), at that one's measured height, so
/// text that wraps onto more lines pushes what follows down. A child's own `offset` still
/// applies (its vertical part is space before it); `gap` is added between children. Put it on a
/// `UiScroll` panel for a long page (credits, rules, a changelog).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiStack {
    /// Space between children, in UI units.
    pub gap: f32,
    /// The element is as tall as what it stacks (its `size[1]` is ignored), like a Godot
    /// container: a plate whose paragraphs wrap more on a narrow screen grows to hold them.
    /// Stacks nest: a fitted plate can stack a fitted column of text and a button.
    pub fit: bool,
}
component!(UiStack, "UiStack");

/// A slider on a UI element (its track, usually a `UiPanel`): pressing or dragging along the
/// track sets `value` (0 at the left edge, 1 at the right) and emits `ui_slide {action, value}`.
/// The sim writes `value`; the game draws the fill and the knob from it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiSlider {
    pub value: f32,
    /// What it sets, e.g. `"volume:music"`; sent in `ui_slide`.
    pub action: String,
}
component!(UiSlider, "UiSlider");

impl Default for UiSlider {
    fn default() -> Self {
        UiSlider { value: 0.5, action: String::new() }
    }
}

/// Makes a UI element (usually a `UiPanel`) clickable and focusable. A tap or click on it, or
/// `ui_confirm` while it has focus, emits a `ui_click` event carrying `action`. `hovered`,
/// `pressed` and `focused` are written by the sim each tick, so game code and agents can read
/// them (and style the button); setting them by hand has no lasting effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiButton {
    /// What the click means to the game, e.g. `"play"` or `"level:12"`; sent in `ui_click`.
    pub action: String,
    /// What a screen reader says for it. Empty (the default) reads the text on or inside the
    /// button; set it where that isn't enough: a button that is only a picture, or a bare number.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// It is the chosen one of its kind (a tab, a cell, a swatch): a screen reader says so.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub selected: bool,
    /// What else can be done with it, for a player whose screen reader lists it as this button's
    /// actions; choosing one is a `ui_click` with that action and `via: "reader"`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<UiChoice>,
    /// The action chosen from `choices`, written by the host and taken by the sim on its next tick.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub chosen: String,
    /// Disabled buttons don't click or take focus.
    pub enabled: bool,
    /// Pad and keyboard navigation (`ui_up/down/left/right`) can move focus here.
    pub focusable: bool,
    /// A ring drawn around the button while it has focus (display RGBA). Alpha 0 hides it.
    pub focus_color: [f32; 4],
    /// The ring's width in UI units, drawn outside the button's edge.
    pub focus_width: f32,
    /// A pointer is over it (written by the sim).
    pub hovered: bool,
    /// A pointer is pressing it (written by the sim).
    pub pressed: bool,
    /// It has pad/keyboard focus (written by the sim; at most one button at a time).
    pub focused: bool,
}
component!(UiButton, "UiButton");

/// One more thing a [`UiButton`] can do ([`UiButton::choices`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiChoice {
    /// What the screen reader calls it, e.g. `"Open the map"`.
    pub label: String,
    /// The `ui_click` action it sends.
    pub action: String,
}

impl Default for UiButton {
    fn default() -> Self {
        UiButton {
            action: String::new(),
            label: String::new(),
            selected: false,
            choices: Vec::new(),
            chosen: String::new(),
            enabled: true,
            focusable: true,
            focus_color: [1.0, 0.85, 0.35, 1.0],
            focus_width: 3.0,
            hovered: false,
            pressed: false,
            focused: false,
        }
    }
}

/// Keeps pad and keyboard focus inside this element while it is on show: a dialog over a
/// screen. While any visible element has one, navigation moves only among the buttons under
/// the topmost of them, and focus that is elsewhere moves in. Pointers are unaffected.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiFocusScope {}
component!(UiFocusScope, "UiFocusScope");

/// Keeps a UI element (a `UiPanel`, `UiImage` or `UiText`) and everything inside it as a
/// picture of their own: drawn once, drawn again only when something in that subtree changes,
/// and otherwise laid down as a single quad where the element sits. For a part that is costly
/// to paint and seldom changes under parts that change often: a painted board under its
/// pieces, a long page of text behind a cursor. What is drawn over it afterwards, `multiply`
/// and `add` panels included, blends against it as before. It works on the screen and inside a
/// `UiWorld` panel.
///
/// The picture is the element's own box: what its children draw outside that box is cut off.
/// Blends inside it meet only what is inside it, so give it an opaque ground if its children
/// multiply or add. A `UiKeep` inside another is drawn as part of the outer one. Moving the
/// element by whole pixels, or fading what it sits in, does not draw it again.
///
/// It costs GPU memory: 4 bytes a pixel of the element's box (4 MB for a 1024 x 1024 face),
/// held while the component is there. It is laid down texel for pixel into whatever it is part
/// of, so it needs no smaller levels of its own: inside a `UiWorld` panel it is in the panel's
/// texture before that texture's levels are made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiKeep {}
component!(UiKeep, "UiKeep");

/// Makes a `UiPanel` a scrolling viewport: its UI children are shifted by `offset` and clipped
/// to the panel. Dragging inside it, the wheel, or moving focus to a child out of view scrolls
/// it; the sim keeps `offset` within the children's extent. Under a finger, a
/// pen or an XR ray it moves as a list on a phone does: a flick leaves it gliding to a stop, a touch catches it, and past its ends it
/// stretches (`offset` a little below 0 or over the extent) and springs back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiScroll {
    /// How far the content is scrolled, in UI units (+y shows content further down).
    pub offset: [f32; 2],
    pub horizontal: bool,
    pub vertical: bool,
}
component!(UiScroll, "UiScroll");

impl Default for UiScroll {
    fn default() -> Self {
        UiScroll { offset: [0.0; 2], horizontal: false, vertical: true }
    }
}

/// A box the player types into (a table code, a name). Put it on an entity with a `UiPanel` (the
/// box) and a `UiText` (what it shows: the sim writes the value there, or the placeholder, with a
/// caret while focused). A tap focuses it and a tap elsewhere lets go; typed text arrives through
/// `Input.text`, Backspace (`key_backspace`) deletes, and Enter emits `ui_submit
/// {action, value}`. Every change emits `ui_text {value}`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiTextField {
    pub value: String,
    /// Shown, dimmed, while the value is empty.
    pub placeholder: String,
    /// The most characters it takes (0 = no limit).
    pub max_len: u32,
    /// `""` takes anything; `upper` uppercases letters; `alnum` keeps letters and digits;
    /// `upper_alnum` both; `name` keeps letters, digits, spaces, `.`, `-` and `_`.
    pub filter: String,
    /// Sent with `ui_submit` when Enter is pressed.
    pub submit_action: String,
    /// Has the keyboard (written by the sim; at most one field at a time).
    pub focused: bool,
}
component!(UiTextField, "UiTextField");

impl UiTextField {
    /// `s` with this field's filter applied.
    pub fn filtered(&self, s: &str) -> String {
        s.chars()
            .filter(|c| !c.is_control())
            .filter(|c| match self.filter.as_str() {
                "alnum" | "upper_alnum" => c.is_alphanumeric(),
                "name" => c.is_alphanumeric() || matches!(c, ' ' | '.' | '-' | '_'),
                _ => true,
            })
            .map(|c| if self.filter.starts_with("upper") { c.to_ascii_uppercase() } else { c })
            .collect()
    }
}

/// Pins a screen UI element to a place in the world: a name plate over a seat, a label over a
/// pile of chips. On a root UI element (one with no UI parent) it replaces the screen as the
/// element's container with the point where the world position lands on screen (through the
/// active camera), so the element's `anchor` and `offset` place it around that point (`center`
/// centres it on the point). Behind the camera it is hidden. Layout, drawing, hit testing and
/// `view.inspect` all use the same projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiPin {
    /// World position, or an offset from `entity`'s world position when it is set.
    pub point: [f32; 3],
    /// Follow this entity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<EntityId>,
    /// Slide the element back inside the screen (this many UI units from the edge) when its
    /// point would put it partly off: a name plate for a seat at the screen's edge. Negative
    /// (the default) lets it go off.
    #[serde(default = "no_margin", skip_serializing_if = "is_no_margin")]
    pub keep_on_screen: f32,
}
component!(UiPin, "UiPin");

fn no_margin() -> f32 {
    -1.0
}

impl Default for UiPin {
    fn default() -> Self {
        UiPin { point: [0.0; 3], entity: None, keep_on_screen: -1.0 }
    }
}

fn is_no_margin(v: &f32) -> bool {
    *v < 0.0
}

/// A UI panel standing in the world (XR menus, signs, in-world screens). Its UI children
/// (`UiPanel`, `UiText`, `UiImage`, `UiButton`, `UiScroll` entities whose `Parent` is this
/// entity) are laid out like a small screen of their own, 720 UI units tall, and drawn onto a
/// rectangle at this entity's `Transform`, facing its +Z. Pointers (XR aim rays and screen taps)
/// press its buttons where the ray meets it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiWorld {
    /// Width and height in metres.
    pub size: [f32; 2],
    /// Texture pixels per metre (sharpness; default 1024).
    pub pixels_per_metre: f32,
    pub visible: bool,
    /// Multiplies the whole panel as it's drawn in the world (linear RGBA): shade a face of a
    /// turning object by how it meets the light, or fade a sign out, without drawing its UI
    /// again.
    #[serde(skip_serializing_if = "is_white")]
    pub tint: [f32; 4],
    /// `""`: a panel of its own. `"multiply"` or `"add"`: a layer of its parent panel (whose
    /// `UiWorld` it hangs under, at the same size): not drawn in the world nor pressed by
    /// pointers, its picture is multiplied into, or added onto, the parent's as the parent is
    /// drawn. Give it a backing that changes nothing (white to multiply, black to add) and put
    /// on it what changes often over a picture that doesn't: a highlight over a painted board
    /// is drawn again alone, at its own size, and the board stays as it was.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub blend: String,
}
component!(UiWorld, "UiWorld");

impl Default for UiWorld {
    fn default() -> Self {
        UiWorld { size: [1.0, 0.5625], pixels_per_metre: 1024.0, visible: true, tint: [1.0; 4], blend: String::new() }
    }
}

impl UiWorld {
    /// The panel's texture size in pixels (each side 16..=4096).
    pub fn pixels(&self) -> (u32, u32) {
        let px = |m: f32| ((m.max(0.01) * self.pixels_per_metre.max(1.0)).round() as u32).clamp(16, 4096);
        (px(self.size[0]), px(self.size[1]))
    }
}

/// A product the store sells.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct StoreProduct {
    /// The store's product id, e.g. `"com.example.game.unlock"`.
    pub id: String,
    pub title: String,
    /// The price as the store shows it (localized by the real store), e.g. `"$2.99"`.
    pub price: String,
    /// `non_consumable` (an unlock), `consumable`, or `subscription`.
    pub kind: String,
}

/// A request from the game to the store.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StoreRequest {
    /// Buy a product (by id).
    Purchase(String),
    /// Restore what the player already owns (the "Restore purchases" button).
    Restore,
    /// Refresh the product list (titles and localized prices).
    Products,
    /// Done with a purchase (by `StorePending.transaction`): the game's server has checked its
    /// receipt and granted it. Until then the store keeps re-delivering it (a consumable's
    /// Gems aren't lost if the app quits between paying and crediting).
    Finish(String),
}

/// A purchase the game hasn't finished: what its server needs to check it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct StorePending {
    /// The store's transaction id; [`StoreRequest::Finish`] takes it.
    pub transaction: String,
    pub product: String,
    /// What a server verifies: StoreKit 2's signed transaction (JWS) on Apple, the purchase id
    /// on Quest, `test:<product>:<transaction>` from the test store.
    pub receipt: String,
    /// Which store: `app_store`, `meta`, `test`.
    pub store: String,
}

/// In-app purchases, as data. Put it on one entity (named `store` by convention). The game
/// appends to `requests`; the platform's store (StoreKit 2 on Apple, the Meta Platform SDK on
/// Quest, Steam) answers them, fills `products` and `owned`, and emits `purchase` and
/// `restored` events. With `test: true` a deterministic store answers inside the simulation,
/// so playtests cover buying and restoring exactly as players do.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Store {
    pub products: Vec<StoreProduct>,
    /// Product ids the player owns (written by the store).
    pub owned: Vec<String>,
    /// Waiting for the store (the game appends; the store clears).
    pub requests: Vec<StoreRequest>,
    /// The last result, e.g. `"purchased com.x.unlock"` or `"cancelled com.x.unlock"`.
    pub status: String,
    /// Answer requests with the built-in test store (no real money; deterministic).
    pub test: bool,
    /// Test store: purchases of these product ids are cancelled, as if the player backed out.
    pub test_cancel: Vec<String>,
    /// Consumable purchases waiting for [`StoreRequest::Finish`] (written by the store). The
    /// game sends each `receipt` to its server, which grants the purchase, then finishes it.
    pub pending: Vec<StorePending>,
    /// Test store: purchases so far (numbers its transactions, deterministically).
    pub test_bought: u32,
    /// The platform's store has said what the player owns at least once this run (written by
    /// the store). Until it has, an empty `owned` only means "not known yet": a game that
    /// remembers a purchase should keep it. Once it has, a product missing from `owned` is not
    /// owned (never bought, or refunded).
    pub listed: bool,
    /// Whose store the platform has (written by the store, a test one included): `meta` on a
    /// Quest, `app_store` on Apple devices; empty where there is none. A game whose products
    /// go by other ids in each store lists the ones this store sells.
    pub platform: String,
    /// The player's id in the platform's store, as that store scopes it to this app (Meta's
    /// app-scoped user id on a Quest), once the store has said who is playing (written by the
    /// store); empty where there is none or it isn't known yet. It is for support and
    /// data-deletion requests, not a sign-in: a game shows it to a player who asks.
    pub user: String,
}
component!(Store, "Store");

impl Store {
    /// Whether the player owns a product.
    pub fn owns(&self, id: &str) -> bool {
        self.owned.iter().any(|o| o == id)
    }
}

/// Platform sign-in, as data. Put it on one entity (named `auth` by convention). The host lists
/// what this device can sign in with (`providers`: `apple` and `game_center` on Apple devices,
/// `steam` under Steam); the game appends a provider to `requests` (a "Sign in with Apple"
/// button); the host runs the platform's sign-in and emits `signed_in`
/// `{provider, ok, credential, error}`. The credential is what the game's server checks: Apple's
/// identity token `{token}`, Game Center's identity signature `{player_id, game_player_id,
/// bundle_id, public_key_url, signature, salt, timestamp}`, Steam's session ticket `{token}`
/// (hex). It is only in the event, never kept in the world. With `test: true` a deterministic
/// provider answers inside the simulation (`{token: "test:<provider>"}`), so playtests cover it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Auth {
    /// What this device can sign in with (written by the host; the test provider keeps what the
    /// game listed).
    pub providers: Vec<String>,
    /// Sign-ins asked for, by provider (the game appends; the host clears).
    pub requests: Vec<String>,
    /// The last result: `signed_in apple`, `failed apple: <why>`.
    pub status: String,
    /// Answer with the built-in test provider (no account, deterministic credentials).
    pub test: bool,
}
component!(Auth, "Auth");

/// Small save data synced across the player's devices (iCloud key-value storage on Apple). The
/// host writes remote changes in and pushes local ones out; without a cloud it simply stays in
/// the save. Keep it small (iCloud allows 1 MB in total).
///
/// Bytes, which JSON has no value for, are `{"$data": "<base64>"}`: what another build of the
/// game stored as `Data` arrives that way, and such a value is stored as `Data`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct CloudSave {
    pub values: std::collections::BTreeMap<String, serde_json::Value>,
}
component!(CloudSave, "CloudSave");

/// Save data kept on this device only (settings, a device id, a session token): the host loads
/// it from disk before the first tick and writes it back whenever it changes. Unlike
/// [`CloudSave`] it never leaves the device. Loading arrives as an op, so recordings replay it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LocalSave {
    pub values: std::collections::BTreeMap<String, serde_json::Value>,
    /// Set by the host once it has loaded what was on disk (nothing to load counts too), so the
    /// game knows a missing value really is missing.
    pub loaded: bool,
    /// A random id the host makes once per install and keeps with the save (a device id for
    /// guest sign-in, a seed). The simulation has no entropy of its own, by design.
    pub install_id: String,
    /// Keys the host keeps as files of their own, each holding its value as text (a value that
    /// isn't a string is written as JSON), instead of inside the one save file: the files an
    /// earlier build of the game wrote, another engine's, read and written in place so either
    /// build opens the other's save. A write goes through `<name>.tmp` and keeps the file it
    /// replaces as `<name>.bak`; removing the key deletes all three. Not on the web, where
    /// every value stays in the one save. Set before the load (in the game's setup).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// The save's folder within the platform's data folder (`/` between parts), when it isn't
    /// the game's name: where that earlier build kept its files. `""` is the data folder itself
    /// (an Android app's own files). Set before the load.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    /// For each of `files`, the copy its last write replaced (`<name>.bak`), as the load found
    /// it: what a game reads when the file itself is missing or broken. The host never writes it.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub backups: std::collections::BTreeMap<String, String>,
    /// Keys kept in the platform's own preferences (Apple's `UserDefaults`), under the same
    /// names, instead of in the save file: the settings an earlier, native build of the game
    /// kept there, read and written in place. Removing the key removes the preference. Bytes are
    /// as in [`CloudSave`]. On a platform without preferences they stay in the save file. Set
    /// before the load.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub preferences: Vec<String>,
}
component!(LocalSave, "LocalSave");

/// A request from the game to the network, by the id the game chose for it. Ids are the game's
/// own: a reply carries the same id, and a socket keeps its id until it closes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NetRequest {
    /// One HTTP request. `method` is `GET`, `POST`, `PUT` or `DELETE`; `body` is sent as is.
    Http {
        id: String,
        #[serde(default = "get_method")]
        method: String,
        url: String,
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        headers: std::collections::BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        body: String,
        /// Save the response's bytes to this key (`user://cosmetics/x.zip`) instead of returning
        /// them as text: downloads, binary or large. The reply's `saved` names it.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        save_to: String,
        /// With `save_to`: the SHA-256 (hex) the bytes must have; a mismatch is an error and
        /// nothing is kept.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        sha256: String,
        /// With `save_to`: unpack the zip beside it (its paths under the zip's folder) and
        /// remove the zip.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        unzip: bool,
    },
    /// Opens a WebSocket (`ws://` or `wss://`).
    Open { id: String, url: String },
    /// Sends one text frame on an open socket.
    Send { id: String, text: String },
    /// Closes a socket.
    Close { id: String },
}

fn get_method() -> String {
    "GET".into()
}

/// What came back from the network.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NetReply {
    /// An HTTP request finished. `status` is 0 when no response arrived; `error` then says why
    /// (`"timed out"`, `"connection refused"`, ...). Non-2xx responses keep their body.
    Http {
        id: String,
        status: u16,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        body: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        error: String,
        /// The key the bytes were saved under (`save_to` requests), once saved and checked.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        saved: String,
    },
    /// A socket finished its handshake.
    Opened { id: String },
    /// A text frame arrived on a socket.
    Message { id: String, text: String },
    /// A socket closed (or never opened: `code` 0 and `reason` say why).
    Closed {
        id: String,
        code: u16,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reason: String,
    },
}

/// The network, as data: HTTP requests and WebSockets. Put it on one entity (named `net` by
/// convention). The game appends to `requests`; the host (`velay_net`) does the I/O off the
/// simulation and appends what came back to `inbox` between ticks, as ops, so a recorded session
/// replays the same replies on the same ticks. The game takes replies out of `inbox` (clearing
/// what it handled). The simulation itself never touches a socket or reads a clock.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Net {
    /// Waiting for the host (the game appends; the host clears).
    pub requests: Vec<NetRequest>,
    /// Replies not yet handled (the host appends; the game clears).
    pub inbox: Vec<NetReply>,
    /// Sockets that are open now, by id (written by the host).
    pub open: Vec<String>,
}
component!(Net, "Net");

impl Net {
    /// Queues a request.
    pub fn request(&mut self, r: NetRequest) {
        self.requests.push(r);
    }

    /// Takes every reply out of the inbox.
    pub fn take_inbox(&mut self) -> Vec<NetReply> {
        std::mem::take(&mut self.inbox)
    }

    /// Whether socket `id` is open.
    pub fn is_open(&self, id: &str) -> bool {
        self.open.iter().any(|o| o == id)
    }
}

/// Player-facing UI settings, on one entity. The host fills `text_scale` from the system's text
/// size (Dynamic Type on Apple), so layouts are laid out, drawn and checked at the size the player
/// reads; `haptics` turns button feedback on or off.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct UiSettings {
    /// Multiplies every `UiText.font_size` (1 = the designed size; iOS's largest accessibility
    /// size is about 3.1).
    pub text_scale: f32,
    /// Buttons tap the device's haptics when pressed (where there are any). A game's own
    /// `haptic {style, intensity}` events are its own to hold back.
    pub haptics: bool,
    /// How many UI units tall the screen is. At the default, 720, screen UI is as large a part
    /// of any screen, which on a tall phone makes it too large; a game that keeps its UI one
    /// size to the eye sets this from [`crate::HostState::screen_points`]. World panels
    /// ([`UiWorld`]) and [`Camera::frame`] stay at 720.
    pub ui_height: f32,
}
component!(UiSettings, "UiSettings");

impl Default for UiSettings {
    fn default() -> Self {
        UiSettings { text_scale: 1.0, haptics: true, ui_height: 720.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tint_and_emissive_keep_asset_materials() {
        let glow = Material { tint: [1.0, 0.8, 0.5, 1.0], emissive: [0.1, 0.05, 0.0], ..Default::default() };
        assert!(glow.keeps_asset_materials() && !glow.is_tint_only());
        let replaced = Material { base_color: [1.0, 0.6, 0.2, 1.0], ..glow.clone() };
        assert!(!replaced.keeps_asset_materials(), "any other field is the override rule");
        assert!(Material::default().keeps_asset_materials());
    }

    #[test]
    fn a_particle_emitter_fills_in_what_is_left_out() {
        let p: ParticleEmitter =
            serde_json::from_value(serde_json::json!({"shape": "ring", "velocity": "radial", "blend": "additive"}))
                .unwrap();
        assert_eq!((p.shape, p.velocity, p.blend), (EmitShape::Ring, EmitVelocity::Radial, ParticleBlend::Additive));
        assert_eq!(p.max, ParticleEmitter::default().max);
        assert!(p.visible && p.age == 0.0);
        let back: ParticleEmitter = serde_json::from_value(serde_json::to_value(&p).unwrap()).unwrap();
        assert_eq!(back, p);
    }
}
