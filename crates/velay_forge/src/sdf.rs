//! Signed distance fields: the JSON node tree agents write, compiled to a fast evaluator.
//!
//! Distances are in meters, negative inside. Primitives are centred on the origin; place them
//! with `transform`. Combining nodes take a smoothing radius `k` (0 = hard CSG), which is what
//! makes organic forms — a smooth union of capsules reads as a limb, not a pile of sausages.

use crate::noise::fbm3;
use anyhow::{Result, bail};
use glam::{EulerRot, Quat, Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

/// Surface appearance attached to a node; applies to the node's whole subtree unless a
/// descendant sets its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialSpec {
    /// Linear RGB(A) in 0..1.
    pub color: Vec<f32>,
    pub roughness: f32,
    pub metallic: f32,
    /// Material name in the output file (parts with the same name share a glTF material).
    pub name: Option<String>,
    /// A painterly texture for this material: `forge.texture` params (`{"preset": "wool"}`) or
    /// a project PNG path. When set, the texture supplies the color.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture: Option<serde_json::Value>,
    /// Light scattered under the surface, 0..1: skin's soft, warm terminator. Written to the
    /// glTF material as `extras.subsurface`, which the renderer reads.
    #[serde(skip_serializing_if = "is_zero")]
    pub subsurface: f32,
    /// Light the surface gives out of its own (linear RGB, may exceed 1 for a glow the bloom
    /// spreads): a lamp's glass, a glowing sphere. Written as the glTF `emissiveFactor`.
    #[serde(skip_serializing_if = "is_dark")]
    pub emissive: [f32; 3],
    /// Texels whose alpha is below this are cut out (glTF `alphaMode: MASK`): cards of leaves
    /// and flowers. 0 (the default) is opaque.
    #[serde(skip_serializing_if = "is_zero")]
    pub alpha_cutoff: f32,
    /// Coats over the base, bottom to top, each where its mask says (cavities, edges, tops,
    /// noise). Baked into the part's maps, so they need an `sdf` part.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<crate::layers::Layer>,
    /// A starting look (`stone`, `earth`, `bark`, `grass`, `skin`, `linen`): its colour,
    /// roughness and layers fill in what this spec leaves at the defaults.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
}

fn is_zero(x: &f32) -> bool {
    *x == 0.0
}

fn is_dark(c: &[f32; 3]) -> bool {
    *c == [0.0; 3]
}

impl Default for MaterialSpec {
    fn default() -> Self {
        MaterialSpec {
            color: vec![0.7, 0.66, 0.6],
            roughness: 0.7,
            metallic: 0.0,
            name: None,
            texture: None,
            subsurface: 0.0,
            emissive: [0.0; 3],
            alpha_cutoff: 0.0,
            layers: Vec::new(),
            preset: None,
        }
    }
}

impl MaterialSpec {
    pub fn rgb(&self) -> Vec3 {
        Vec3::new(
            self.color.first().copied().unwrap_or(0.7),
            self.color.get(1).copied().unwrap_or(0.66),
            self.color.get(2).copied().unwrap_or(0.6),
        )
    }
}

fn v3(a: [f32; 3]) -> Vec3 {
    Vec3::from_array(a)
}
fn d_half() -> f32 {
    0.5
}
fn d_quarter() -> f32 {
    0.25
}
fn d_one() -> f32 {
    1.0
}
fn d_size() -> [f32; 3] {
    [1.0; 3]
}
fn d_radii() -> [f32; 3] {
    [0.5, 0.3, 0.3]
}
fn d_a() -> [f32; 3] {
    [0.0, -0.5, 0.0]
}
fn d_b() -> [f32; 3] {
    [0.0, 0.5, 0.0]
}
fn d_round() -> f32 {
    0.05
}
fn d_tube() -> f32 {
    0.15
}
fn d_octaves() -> u32 {
    3
}
fn d_freq() -> f32 {
    4.0
}
fn d_amp() -> f32 {
    0.02
}
fn d_detail_amp() -> f32 {
    0.004
}
fn d_detail_freq() -> f32 {
    12.0
}
fn d_octaves4() -> u32 {
    4
}
fn d_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
fn d_detail_width() -> f32 {
    0.08
}

/// The shapes a `detail` node cuts or raises.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pattern {
    /// Rolling fractal bumps (worn stone, plaster, skin texture).
    #[default]
    Fbm,
    /// Sharp raised crests (veins, weathered ridges).
    Ridged,
    /// Grooves along the borders of irregular cells (cracks, cobble and flagstone joints).
    Cells,
    /// Long marks along `axis` (chisel and brush strokes, adze marks).
    Strokes,
    /// Fine, tightly packed crests along `axis` (wood grain, linen, bark fibre).
    Fibers,
    /// Small scattered pits (pores, pitted stone).
    Pores,
}

/// A compiled `detail` node.
#[derive(Clone, Debug)]
pub struct Detail {
    pub child: Box<Sdf>,
    pub pattern: Pattern,
    pub amp: f32,
    pub freq: f32,
    pub octaves: u32,
    pub seed: u32,
    pub axis: Vec3,
    pub width: f32,
}

impl Detail {
    /// The pattern's height at `p`: about -1..1 for bumps, -1..0 for cuts (0 is the surface).
    pub fn height(&self, p: Vec3) -> f32 {
        let q = p * self.freq;
        // Grain patterns squash space along the axis so features run long that way.
        let along = |stretch: f32| q - self.axis * q.dot(self.axis) * (1.0 - 1.0 / stretch);
        let smooth = |e0: f32, e1: f32, x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let w = self.width.clamp(0.005, 1.0);
        match self.pattern {
            Pattern::Fbm => fbm3(q, self.octaves, self.seed),
            Pattern::Ridged => crate::noise::ridged3(q, self.octaves, self.seed) * 2.0 - 1.0,
            Pattern::Cells => {
                // A wavering crack network: the cell borders, warped a little by noise so they
                // don't read as straight Voronoi edges, plus a faint texture on the faces.
                let warp = Vec3::new(
                    fbm3(q * 0.7, 2, self.seed ^ 11),
                    fbm3(q * 0.7, 2, self.seed ^ 23),
                    fbm3(q * 0.7, 2, self.seed ^ 37),
                ) * 0.25;
                let (f1, f2) = crate::noise::worley3(q + warp, self.seed);
                smooth(0.0, w, f2 - f1) - 1.0 + 0.12 * fbm3(q * 3.0, self.octaves.min(3), self.seed ^ 5)
            }
            Pattern::Strokes => fbm3(along(6.0), self.octaves, self.seed),
            Pattern::Fibers => crate::noise::ridged3(along(24.0), self.octaves, self.seed) * 2.0 - 1.0,
            Pattern::Pores => {
                let (f1, _) = crate::noise::worley3(q * 3.0, self.seed);
                smooth(0.0, w * 3.0, f1) - 1.0
            }
        }
    }
}

/// One node of an SDF tree, as agents write it: `{"type": "sphere", "radius": 0.5}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    #[serde(flatten)]
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<MaterialSpec>,
}

/// Node kinds. Primitives are centred on the origin, Y up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Kind {
    Sphere {
        #[serde(default = "d_half")]
        radius: f32,
    },
    Box {
        #[serde(default = "d_size")]
        size: [f32; 3],
    },
    RoundBox {
        #[serde(default = "d_size")]
        size: [f32; 3],
        #[serde(default = "d_round")]
        radius: f32,
    },
    /// A capsule from `a` to `b`; with `radius_b` it tapers (a rounded cone), which is the
    /// workhorse for limbs, horns and stems.
    Capsule {
        #[serde(default = "d_a")]
        a: [f32; 3],
        #[serde(default = "d_b")]
        b: [f32; 3],
        #[serde(default = "d_quarter")]
        radius: f32,
        #[serde(default)]
        radius_b: Option<f32>,
    },
    Cylinder {
        #[serde(default = "d_half")]
        radius: f32,
        #[serde(default = "d_one")]
        height: f32,
    },
    /// Base (radius) at y = -height/2, tip at +height/2.
    Cone {
        #[serde(default = "d_half")]
        radius: f32,
        #[serde(default = "d_one")]
        height: f32,
    },
    /// In the XZ plane.
    Torus {
        #[serde(default = "d_half")]
        radius: f32,
        #[serde(default = "d_tube")]
        tube: f32,
    },
    Ellipsoid {
        #[serde(default = "d_radii")]
        radii: [f32; 3],
    },
    Union {
        children: Vec<Node>,
        #[serde(default)]
        k: f32,
    },
    /// The first child minus all the others.
    Subtract {
        children: Vec<Node>,
        #[serde(default)]
        k: f32,
    },
    Intersect {
        children: Vec<Node>,
        #[serde(default)]
        k: f32,
    },
    /// Moves, rotates (Euler degrees `[pitch, yaw, roll]`, like `Transform`) and uniformly
    /// scales its child.
    Transform {
        child: Box<Node>,
        #[serde(default)]
        translate: [f32; 3],
        #[serde(default)]
        rotate: [f32; 3],
        #[serde(default = "d_one")]
        scale: f32,
    },
    /// Reflects space across a plane through the origin: the child's +axis half shows on both
    /// sides. Model one side of a symmetric object.
    Mirror {
        child: Box<Node>,
        #[serde(default = "d_axis")]
        axis: String,
    },
    /// Repeats the child `count` times around the Y axis (flutes, petals, spokes, a ring of
    /// stones). Model one copy on the +Z side; the copies are its rotations.
    Polar { child: Box<Node>, count: u32 },
    /// Twists around Y.
    Twist { child: Box<Node>, degrees_per_meter: f32 },
    /// Bends the XY plane around Z (the child's +Y curls toward -X for positive rates).
    Bend { child: Box<Node>, degrees_per_meter: f32 },
    /// Displaces the surface with fractal noise.
    Noise {
        child: Box<Node>,
        #[serde(default = "d_amp")]
        amplitude: f32,
        #[serde(default = "d_freq")]
        frequency: f32,
        #[serde(default = "d_octaves")]
        octaves: u32,
        #[serde(default)]
        seed: u32,
    },
    /// Surface detail finer than the mesh: raises (positive `amplitude`, metres) or cuts into the
    /// child's surface with a pattern. The mesher ignores it; the bake writes it into the normal,
    /// AO and curvature maps, so a 2 cm voxel grid can carry 1 mm cracks.
    Detail {
        child: Box<Node>,
        #[serde(default)]
        pattern: Pattern,
        #[serde(default = "d_detail_amp")]
        amplitude: f32,
        /// Features per metre.
        #[serde(default = "d_detail_freq")]
        frequency: f32,
        #[serde(default = "d_octaves4")]
        octaves: u32,
        #[serde(default)]
        seed: u32,
        /// The direction `strokes` and `fibers` run along.
        #[serde(default = "d_up")]
        grain: [f32; 3],
        /// `cells`: crack width and `pores`: pit size, as a share of a cell (0..1).
        #[serde(default = "d_detail_width")]
        width: f32,
    },
    /// Inflates (positive) or shrinks the child.
    Round { child: Box<Node>, radius: f32 },
    /// A hollow skin of the child's surface.
    Shell { child: Box<Node>, thickness: f32 },
    /// A field defined in code by the forge itself (hair locks, hairlines). Not part of the
    /// JSON format agents write, so it is never serialized.
    #[serde(skip)]
    Field(Field),
}

/// A signed distance function written in Rust, with the bounds and steepness the mesher needs.
#[derive(Clone)]
pub struct Field {
    pub f: std::sync::Arc<dyn Fn(Vec3) -> f32 + Send + Sync>,
    /// Conservative bounds of the surface.
    pub lo: Vec3,
    pub hi: Vec3,
    /// How much the function can over-estimate distance (1 = exact).
    pub lipschitz: f32,
}

impl Field {
    pub fn new(lo: Vec3, hi: Vec3, lipschitz: f32, f: impl Fn(Vec3) -> f32 + Send + Sync + 'static) -> Field {
        Field { f: std::sync::Arc::new(f), lo, hi, lipschitz: lipschitz.max(1.0) }
    }
}

impl std::fmt::Debug for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Field({:?}..{:?})", self.lo, self.hi)
    }
}

impl PartialEq for Field {
    fn eq(&self, other: &Field) -> bool {
        std::sync::Arc::ptr_eq(&self.f, &other.f)
    }
}

fn d_axis() -> String {
    "x".into()
}

/// A material as evaluated at a point: blended appearance plus the dominant material id.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surf {
    pub color: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub id: u16,
}

impl Surf {
    fn mix(a: Surf, b: Surf, t: f32) -> Surf {
        Surf {
            color: a.color.lerp(b.color, t),
            roughness: a.roughness + (b.roughness - a.roughness) * t,
            metallic: a.metallic + (b.metallic - a.metallic) * t,
            id: if t < 0.5 { a.id } else { b.id },
        }
    }
}

/// A compiled SDF ready to evaluate.
#[derive(Clone, Debug)]
pub enum Sdf {
    Sphere(f32),
    Box(Vec3),
    RoundBox(Vec3, f32),
    Capsule {
        a: Vec3,
        b: Vec3,
        ra: f32,
        rb: f32,
    },
    Cylinder {
        r: f32,
        h: f32,
    },
    Cone {
        r: f32,
        h: f32,
    },
    Torus {
        big: f32,
        small: f32,
    },
    Ellipsoid(Vec3),
    /// Children, smoothing radius, and each child's bounds (for skipping far children).
    Union(Vec<Sdf>, f32, Vec<(Vec3, Vec3, f32)>),
    Subtract(Vec<Sdf>, f32),
    Intersect(Vec<Sdf>, f32),
    Transform {
        child: Box<Sdf>,
        inv_rot: Quat,
        rot: Quat,
        translate: Vec3,
        scale: f32,
    },
    Mirror(Box<Sdf>, usize),
    /// Child and the angle of one sector (2π / count).
    Polar(Box<Sdf>, f32),
    Twist(Box<Sdf>, f32),
    Bend(Box<Sdf>, f32),
    Noise {
        child: Box<Sdf>,
        amp: f32,
        freq: f32,
        octaves: u32,
        seed: u32,
    },
    Round(Box<Sdf>, f32),
    Shell(Box<Sdf>, f32),
    Material(Box<Sdf>, u16),
    Detail(Detail),
    Field(Field),
}

/// A compiled tree plus the material table its ids index.
#[derive(Clone, Debug)]
pub struct Compiled {
    pub sdf: Sdf,
    pub materials: Vec<MaterialSpec>,
}

impl Compiled {
    /// Compiles a node tree; `default` is used where no node sets a material.
    pub fn new(node: &Node, default: MaterialSpec) -> Result<Compiled> {
        let mut materials = vec![default];
        let sdf = compile(node, &mut materials, 0)?;
        Ok(Compiled { sdf, materials })
    }

    pub fn surf(&self, id: u16) -> Surf {
        let m = &self.materials[id as usize];
        Surf { color: m.rgb(), roughness: m.roughness, metallic: m.metallic, id }
    }

    /// Distance and blended material at `p`.
    pub fn sample(&self, p: Vec3) -> (f32, Surf) {
        self.sdf.surface(p, self, self.surf(0))
    }
}

fn compile(n: &Node, mats: &mut Vec<MaterialSpec>, depth: u32) -> Result<Sdf> {
    if depth > 64 {
        bail!("SDF tree is deeper than 64 levels");
    }
    let kids = |c: &[Node], mats: &mut Vec<MaterialSpec>| -> Result<Vec<Sdf>> {
        if c.is_empty() {
            bail!("union/subtract/intersect need at least one child in \"children\"");
        }
        c.iter().map(|x| compile(x, mats, depth + 1)).collect()
    };
    let pos = |v: f32, what: &str| -> Result<f32> {
        if !(v.is_finite() && v > 0.0) {
            bail!("{what} must be a positive number, got {v}");
        }
        Ok(v)
    };
    let s = match &n.kind {
        Kind::Sphere { radius } => Sdf::Sphere(pos(*radius, "sphere.radius")?),
        Kind::Box { size } => Sdf::Box(v3(*size) * 0.5),
        Kind::RoundBox { size, radius } => {
            let r = radius.max(0.0);
            Sdf::RoundBox((v3(*size) * 0.5 - Vec3::splat(r)).max(Vec3::ZERO), r)
        }
        Kind::Capsule { a, b, radius, radius_b } => Sdf::Capsule {
            a: v3(*a),
            b: v3(*b),
            ra: pos(*radius, "capsule.radius")?,
            rb: radius_b.unwrap_or(*radius).max(1e-4),
        },
        Kind::Cylinder { radius, height } => Sdf::Cylinder { r: pos(*radius, "cylinder.radius")?, h: height * 0.5 },
        Kind::Cone { radius, height } => Sdf::Cone { r: pos(*radius, "cone.radius")?, h: pos(*height, "cone.height")? },
        Kind::Torus { radius, tube } => Sdf::Torus { big: *radius, small: pos(*tube, "torus.tube")? },
        Kind::Ellipsoid { radii } => Sdf::Ellipsoid(v3(*radii).max(Vec3::splat(1e-4))),
        Kind::Union { children, k } => {
            let c = kids(children, mats)?;
            let b = c
                .iter()
                .map(|x| {
                    let (lo, hi) = x.bounds();
                    (lo, hi, x.lipschitz())
                })
                .collect();
            Sdf::Union(c, k.max(0.0), b)
        }
        Kind::Subtract { children, k } => Sdf::Subtract(kids(children, mats)?, k.max(0.0)),
        Kind::Intersect { children, k } => Sdf::Intersect(kids(children, mats)?, k.max(0.0)),
        Kind::Transform { child, translate, rotate, scale } => {
            let rot =
                Quat::from_euler(EulerRot::YXZ, rotate[1].to_radians(), rotate[0].to_radians(), rotate[2].to_radians());
            Sdf::Transform {
                child: Box::new(compile(child, mats, depth + 1)?),
                inv_rot: rot.inverse(),
                rot,
                translate: v3(*translate),
                scale: pos(*scale, "transform.scale")?,
            }
        }
        Kind::Mirror { child, axis } => {
            let a = match axis.as_str() {
                "x" | "X" => 0,
                "y" | "Y" => 1,
                "z" | "Z" => 2,
                other => bail!("mirror.axis must be \"x\", \"y\" or \"z\", got {other:?}"),
            };
            Sdf::Mirror(Box::new(compile(child, mats, depth + 1)?), a)
        }
        Kind::Polar { child, count } => {
            if *count == 0 || *count > 1024 {
                bail!("polar.count must be 1..1024, got {count}");
            }
            Sdf::Polar(Box::new(compile(child, mats, depth + 1)?), std::f32::consts::TAU / *count as f32)
        }
        Kind::Twist { child, degrees_per_meter } => {
            Sdf::Twist(Box::new(compile(child, mats, depth + 1)?), degrees_per_meter.to_radians())
        }
        Kind::Bend { child, degrees_per_meter } => {
            Sdf::Bend(Box::new(compile(child, mats, depth + 1)?), degrees_per_meter.to_radians())
        }
        Kind::Noise { child, amplitude, frequency, octaves, seed } => Sdf::Noise {
            child: Box::new(compile(child, mats, depth + 1)?),
            amp: *amplitude,
            freq: *frequency,
            octaves: (*octaves).clamp(1, 8),
            seed: *seed,
        },
        Kind::Detail { child, pattern, amplitude, frequency, octaves, seed, grain, width } => Sdf::Detail(Detail {
            child: Box::new(compile(child, mats, depth + 1)?),
            pattern: *pattern,
            amp: *amplitude,
            freq: pos(*frequency, "detail.frequency")?,
            octaves: (*octaves).clamp(1, 8),
            seed: *seed,
            axis: v3(*grain).normalize_or(Vec3::Y),
            width: *width,
        }),
        Kind::Round { child, radius } => Sdf::Round(Box::new(compile(child, mats, depth + 1)?), *radius),
        Kind::Shell { child, thickness } => {
            Sdf::Shell(Box::new(compile(child, mats, depth + 1)?), pos(*thickness, "shell.thickness")? * 0.5)
        }
        Kind::Field(f) => Sdf::Field(f.clone()),
    };
    Ok(match &n.material {
        Some(m) => {
            mats.push(m.clone());
            Sdf::Material(Box::new(s), (mats.len() - 1) as u16)
        }
        None => s,
    })
}

/// Polynomial smooth minimum; returns the distance and the blend toward `b` (0..1).
#[inline]
pub fn smin(a: f32, b: f32, k: f32) -> (f32, f32) {
    if k <= 0.0 {
        return if a <= b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
    (a + (b - a) * h - k * h * (1.0 - h), h)
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k).0
}

impl Sdf {
    /// Signed distance at `p` of the meshed shape: `detail` nodes left out (they are baked into
    /// maps, finer than any voxel).
    pub fn dist(&self, p: Vec3) -> f32 {
        self.eval(p, false)
    }

    /// Signed distance at `p` of the full shape, `detail` included: what bakes sample.
    pub fn fine(&self, p: Vec3) -> f32 {
        self.eval(p, true)
    }

    /// How far the fine surface can stand off the meshed one: the largest `detail` amplitude,
    /// scaled by the transforms above it (0 without detail).
    pub fn detail_reach(&self) -> f32 {
        match self {
            Sdf::Detail(d) => (d.amp.abs() * 1.15).max(d.child.detail_reach()),
            Sdf::Transform { child, scale, .. } => child.detail_reach() * scale,
            Sdf::Union(c, _, _) | Sdf::Subtract(c, _) | Sdf::Intersect(c, _) => {
                c.iter().map(Sdf::detail_reach).fold(0.0, f32::max)
            }
            Sdf::Mirror(child, _)
            | Sdf::Polar(child, _)
            | Sdf::Twist(child, _)
            | Sdf::Bend(child, _)
            | Sdf::Noise { child, .. }
            | Sdf::Round(child, _)
            | Sdf::Shell(child, _)
            | Sdf::Material(child, _) => child.detail_reach(),
            _ => 0.0,
        }
    }

    /// Whether any `detail` node is in the tree (such parts are baked by default).
    pub fn has_detail(&self) -> bool {
        match self {
            Sdf::Detail { .. } => true,
            Sdf::Union(c, _, _) | Sdf::Subtract(c, _) | Sdf::Intersect(c, _) => c.iter().any(Sdf::has_detail),
            Sdf::Transform { child, .. }
            | Sdf::Mirror(child, _)
            | Sdf::Polar(child, _)
            | Sdf::Twist(child, _)
            | Sdf::Bend(child, _)
            | Sdf::Noise { child, .. }
            | Sdf::Round(child, _)
            | Sdf::Shell(child, _)
            | Sdf::Material(child, _) => child.has_detail(),
            _ => false,
        }
    }

    fn eval(&self, p: Vec3, fine: bool) -> f32 {
        match self {
            Sdf::Sphere(r) => p.length() - r,
            Sdf::Box(h) => {
                let q = p.abs() - *h;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            }
            Sdf::RoundBox(h, r) => {
                let q = p.abs() - *h;
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - r
            }
            Sdf::Capsule { a, b, ra, rb } => round_cone(p, *a, *b, *ra, *rb),
            Sdf::Cylinder { r, h } => {
                let d = Vec2::new(p.xz().length() - r, p.y.abs() - h);
                d.max_element().min(0.0) + d.max(Vec2::ZERO).length()
            }
            Sdf::Cone { r, h } => cone(p, *r, *h),
            Sdf::Torus { big, small } => Vec2::new(p.xz().length() - big, p.y).length() - small,
            Sdf::Ellipsoid(r) => {
                // Bounded approximation (iq): exact on the axes, good enough near the surface.
                let k0 = (p / *r).length();
                let k1 = (p / (*r * *r)).length();
                if k1 < 1e-9 { -r.min_element() } else { k0 * (k0 - 1.0) / k1 }
            }
            Sdf::Union(c, k, b) => {
                let mut d = c[0].eval(p, fine);
                for (x, (lo, hi, l)) in c[1..].iter().zip(&b[1..]) {
                    // A child whose bounds are farther than d + k cannot change the result.
                    if aabb_dist(p, *lo, *hi) / l >= d + k {
                        continue;
                    }
                    d = smin(d, x.eval(p, fine), *k).0;
                }
                d
            }
            Sdf::Subtract(c, k) => {
                let mut d = c[0].eval(p, fine);
                for x in &c[1..] {
                    d = smax(d, -x.eval(p, fine), *k);
                }
                d
            }
            Sdf::Intersect(c, k) => {
                let mut d = c[0].eval(p, fine);
                for x in &c[1..] {
                    d = smax(d, x.eval(p, fine), *k);
                }
                d
            }
            Sdf::Transform { child, inv_rot, translate, scale, .. } => {
                child.eval(*inv_rot * (p - *translate) / *scale, fine) * scale
            }
            Sdf::Mirror(c, axis) => {
                let mut q = p;
                q[*axis] = q[*axis].abs();
                c.eval(q, fine)
            }
            Sdf::Polar(c, sector) => c.eval(polar(p, *sector), fine),
            Sdf::Twist(c, rate) => c.eval(twist(p, *rate), fine),
            Sdf::Bend(c, rate) => c.eval(bend(p, *rate), fine),
            Sdf::Noise { child, amp, freq, octaves, seed } => {
                child.eval(p, fine) + amp * fbm3(p * *freq, *octaves, *seed)
            }
            Sdf::Round(c, r) => c.eval(p, fine) - r,
            Sdf::Shell(c, t) => c.eval(p, fine).abs() - t,
            Sdf::Material(c, _) => c.eval(p, fine),
            Sdf::Detail(d) => {
                let base = d.child.eval(p, fine);
                if fine { base - d.amp * d.height(p) } else { base }
            }
            Sdf::Field(f) => (f.f)(p),
        }
    }

    /// Distance plus the blended material at `p`; `inherited` is the enclosing material.
    pub fn surface(&self, p: Vec3, c: &Compiled, inherited: Surf) -> (f32, Surf) {
        match self {
            Sdf::Material(child, id) => child.surface(p, c, c.surf(*id)),
            Sdf::Union(ch, k, b) => {
                let (mut d, mut s) = ch[0].surface(p, c, inherited);
                for (x, (lo, hi, l)) in ch[1..].iter().zip(&b[1..]) {
                    if aabb_dist(p, *lo, *hi) / l >= d + k {
                        continue;
                    }
                    let (d2, s2) = x.surface(p, c, inherited);
                    // Blend only within the smoothing band; hard unions take the nearer.
                    let (nd, t) = smin(d, d2, *k);
                    s = Surf::mix(s, s2, t);
                    d = nd;
                }
                (d, s)
            }
            Sdf::Subtract(ch, _) | Sdf::Intersect(ch, _) => {
                let (_, s) = ch[0].surface(p, c, inherited);
                (self.dist(p), s)
            }
            Sdf::Transform { child, inv_rot, translate, scale, .. } => {
                let (d, s) = child.surface(*inv_rot * (p - *translate) / *scale, c, inherited);
                (d * scale, s)
            }
            Sdf::Mirror(ch, axis) => {
                let mut q = p;
                q[*axis] = q[*axis].abs();
                ch.surface(q, c, inherited)
            }
            Sdf::Polar(ch, sector) => ch.surface(polar(p, *sector), c, inherited),
            Sdf::Twist(ch, rate) => ch.surface(twist(p, *rate), c, inherited),
            Sdf::Bend(ch, rate) => ch.surface(bend(p, *rate), c, inherited),
            Sdf::Noise { child, .. } | Sdf::Round(child, _) | Sdf::Shell(child, _) => {
                let (_, s) = child.surface(p, c, inherited);
                (self.dist(p), s)
            }
            Sdf::Detail(d) => d.child.surface(p, c, inherited),
            _ => (self.dist(p), inherited),
        }
    }

    /// A conservative axis-aligned bound of the surface.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        match self {
            Sdf::Sphere(r) => (Vec3::splat(-r), Vec3::splat(*r)),
            Sdf::Box(h) => (-*h, *h),
            Sdf::RoundBox(h, r) => (-*h - Vec3::splat(*r), *h + Vec3::splat(*r)),
            Sdf::Capsule { a, b, ra, rb } => {
                let r = Vec3::splat(ra.max(*rb));
                (a.min(*b) - r, a.max(*b) + r)
            }
            Sdf::Cylinder { r, h } => (Vec3::new(-r, -h, -r), Vec3::new(*r, *h, *r)),
            Sdf::Cone { r, h } => (Vec3::new(-r, -h * 0.5, -r), Vec3::new(*r, h * 0.5, *r)),
            Sdf::Torus { big, small } => {
                let e = big + small;
                (Vec3::new(-e, -small, -e), Vec3::new(e, *small, e))
            }
            Sdf::Ellipsoid(r) => (-*r, *r),
            Sdf::Union(c, k, _) => {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for x in c {
                    let (a, b) = x.bounds();
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
                (lo - Vec3::splat(*k * 0.25), hi + Vec3::splat(*k * 0.25))
            }
            Sdf::Subtract(c, _) => c[0].bounds(),
            Sdf::Intersect(c, _) => {
                let (mut lo, mut hi) = c[0].bounds();
                for x in &c[1..] {
                    let (a, b) = x.bounds();
                    lo = lo.max(a);
                    hi = hi.min(b);
                }
                (lo, hi.max(lo))
            }
            Sdf::Transform { child, rot, translate, scale, .. } => {
                let (a, b) = child.bounds();
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for i in 0..8 {
                    let corner = Vec3::new(
                        if i & 1 == 0 { a.x } else { b.x },
                        if i & 2 == 0 { a.y } else { b.y },
                        if i & 4 == 0 { a.z } else { b.z },
                    );
                    let w = *rot * (corner * *scale) + *translate;
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
                (lo, hi)
            }
            Sdf::Mirror(c, axis) => {
                let (mut lo, mut hi) = c.bounds();
                let m = lo[*axis].abs().max(hi[*axis].abs());
                lo[*axis] = -m;
                hi[*axis] = m;
                (lo, hi)
            }
            Sdf::Polar(c, _) => {
                // Every copy sits within the child's reach from the axis.
                let (a, b) = c.bounds();
                let r = Vec2::new(a.x.abs().max(b.x.abs()), a.z.abs().max(b.z.abs())).length();
                (Vec3::new(-r, a.y, -r), Vec3::new(r, b.y, r))
            }
            Sdf::Twist(c, _) | Sdf::Bend(c, _) => {
                // Deformations move points around: bound by the child's bounding sphere.
                let (a, b) = c.bounds();
                let r = a.abs().max(b.abs()).length();
                (Vec3::splat(-r), Vec3::splat(r))
            }
            Sdf::Noise { child, amp, .. } => {
                let (a, b) = child.bounds();
                (a - Vec3::splat(amp.abs()), b + Vec3::splat(amp.abs()))
            }
            Sdf::Round(c, r) => {
                let (a, b) = c.bounds();
                (a - Vec3::splat(r.max(0.0)), b + Vec3::splat(r.max(0.0)))
            }
            Sdf::Shell(c, t) => {
                let (a, b) = c.bounds();
                (a - Vec3::splat(*t), b + Vec3::splat(*t))
            }
            Sdf::Material(c, _) => c.bounds(),
            Sdf::Detail(d) => {
                let (a, b) = d.child.bounds();
                (a - Vec3::splat(d.amp.abs()), b + Vec3::splat(d.amp.abs()))
            }
            Sdf::Field(f) => (f.lo, f.hi),
        }
    }

    /// How much a distance can over-estimate the true distance (1 = exact). Noise and
    /// deformations make fields steeper than 1, and the mesher widens its search accordingly.
    pub fn lipschitz(&self) -> f32 {
        match self {
            Sdf::Union(c, _, _) | Sdf::Subtract(c, _) | Sdf::Intersect(c, _) => {
                c.iter().map(Sdf::lipschitz).fold(1.0, f32::max)
            }
            Sdf::Transform { child, .. }
            | Sdf::Mirror(child, _)
            | Sdf::Polar(child, _)
            | Sdf::Round(child, _)
            | Sdf::Shell(child, _)
            | Sdf::Material(child, _) => child.lipschitz(),
            Sdf::Detail(d) => d.child.lipschitz(),
            Sdf::Twist(c, rate) | Sdf::Bend(c, rate) => {
                let (a, b) = c.bounds();
                let r = a.abs().max(b.abs()).length();
                c.lipschitz() * (1.0 + rate.abs() * r)
            }
            Sdf::Noise { child, amp, freq, .. } => child.lipschitz() + amp.abs() * freq * 2.0,
            Sdf::Ellipsoid(r) => (r.max_element() / r.min_element()).sqrt(),
            Sdf::Field(f) => f.lipschitz,
            _ => 1.0,
        }
    }
}

/// Distance from `p` to an axis-aligned box (0 inside).
#[inline]
fn aabb_dist(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    (lo - p).max(p - hi).max(Vec3::ZERO).length()
}

/// Folds `p` into the sector around +Z that is `sector` radians wide (polar repetition).
fn polar(p: Vec3, sector: f32) -> Vec3 {
    let a = p.x.atan2(p.z);
    let k = (a / sector).round();
    let (s, c) = (-k * sector).sin_cos();
    // Rotate about Y by -k sectors: the nearest copy's frame.
    Vec3::new(c * p.x + s * p.z, p.y, -s * p.x + c * p.z)
}

fn twist(p: Vec3, rate: f32) -> Vec3 {
    let a = -rate * p.y;
    let (s, c) = a.sin_cos();
    Vec3::new(c * p.x - s * p.z, p.y, s * p.x + c * p.z)
}

fn bend(p: Vec3, rate: f32) -> Vec3 {
    let a = -rate * p.y;
    let (s, c) = a.sin_cos();
    Vec3::new(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
}

/// Rounded cone between two points (iq's exact formulation).
fn round_cone(p: Vec3, a: Vec3, b: Vec3, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.dot(ba);
    if l2 < 1e-12 {
        return (p - a).length() - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let xv = pa * l2 - ba * y;
    let x2 = xv.dot(xv);
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = rr.signum() * rr * rr * x2;
    if z.signum() * a2 * z2 > k {
        return (x2 + z2).sqrt() * il2 - r2;
    }
    if y.signum() * a2 * y2 < k {
        return (x2 + y2).sqrt() * il2 - r1;
    }
    ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
}

/// Capped cone, base radius `r` at y = -h/2, tip at +h/2.
fn cone(p: Vec3, r: f32, h: f32) -> f32 {
    let q = Vec2::new(p.xz().length(), p.y + h * 0.5);
    // Distance to the triangle (0,0)-(r,0)-(0,h) in (radius, height) space.
    let tip = Vec2::new(0.0, h);
    let base = Vec2::new(r, 0.0);
    let e = base - tip;
    let w = q - tip;
    let t = (w.dot(e) / e.dot(e)).clamp(0.0, 1.0);
    let d_side = (w - e * t).length();
    let d_base = if q.x <= r { q.y.abs() } else { (q - base).length() };
    let d = d_side.min(d_base);
    let inside = q.y >= 0.0 && q.y <= h && q.x <= r * (1.0 - q.y / h);
    if inside { -d } else { d }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn compile_json(v: serde_json::Value) -> Compiled {
        Compiled::new(&serde_json::from_value(v).unwrap(), MaterialSpec::default()).unwrap()
    }

    #[test]
    fn primitives_have_correct_distances() {
        let s = compile_json(json!({"type": "sphere", "radius": 1.0}));
        assert!((s.sdf.dist(Vec3::new(2.0, 0.0, 0.0)) - 1.0).abs() < 1e-6);
        let b = compile_json(json!({"type": "box", "size": [2, 2, 2]}));
        assert!((b.sdf.dist(Vec3::new(0.0, 3.0, 0.0)) - 2.0).abs() < 1e-6);
        let c = compile_json(json!({"type": "cone", "radius": 1.0, "height": 2.0}));
        assert!(c.sdf.dist(Vec3::new(0.0, 0.0, 0.0)) < 0.0);
        assert!(c.sdf.dist(Vec3::new(0.0, 1.5, 0.0)) > 0.0);
        let cap =
            compile_json(json!({"type": "capsule", "a": [0, 0, 0], "b": [0, 1, 0], "radius": 0.2, "radius_b": 0.1}));
        assert!((cap.sdf.dist(Vec3::new(0.5, 0.0, 0.0)) - 0.3).abs() < 1e-3);
        assert!((cap.sdf.dist(Vec3::new(0.0, 1.5, 0.0)) - 0.4).abs() < 1e-3);
    }

    #[test]
    fn materials_follow_the_nearer_child() {
        let c = compile_json(json!({"type": "union", "k": 0.0, "children": [
            {"type": "sphere", "radius": 0.5, "material": {"color": [1, 0, 0]}},
            {"type": "transform", "translate": [2, 0, 0], "child": {"type": "sphere", "radius": 0.5, "material": {"color": [0, 0, 1]}}}
        ]}));
        assert_eq!(c.sample(Vec3::new(-0.5, 0.0, 0.0)).1.color, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(c.sample(Vec3::new(2.5, 0.0, 0.0)).1.color, Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn bad_trees_explain_themselves() {
        let n: Node = serde_json::from_value(json!({"type": "union", "children": []})).unwrap();
        assert!(Compiled::new(&n, MaterialSpec::default()).unwrap_err().to_string().contains("children"));
        let n: Node =
            serde_json::from_value(json!({"type": "mirror", "axis": "w", "child": {"type": "sphere"}})).unwrap();
        assert!(Compiled::new(&n, MaterialSpec::default()).is_err());
    }
}
