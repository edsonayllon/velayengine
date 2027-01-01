//! Baked indirect light: a grid of probes ([`LightProbes`]), each holding the light that arrives
//! at its place from every direction after bouncing about the scene.
//!
//! The bake runs on the CPU, so it needs no GPU and gives the same file on every machine: rays
//! from each probe find the scene's own surfaces with their colours and textures, each lit by
//! the sun, the lamps and the sky past whatever stands between, and carried on for a few
//! bounces. What a probe keeps is four numbers a colour channel (the first two bands of
//! spherical harmonics, already turned into the light a surface facing each way receives), so
//! drawing with them costs a pixel three texture reads.

use crate::assets::{self, ModelData};
use crate::ibl::f16;
use crate::masks::Mask;
use crate::sky_image::Sky;
use anyhow::{Context, Result, bail};
use glam::{Mat3, Mat4, Vec3};
use rustc_hash::FxHashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;
use velay_core::{
    EntityId, Environment, Light, LightKind, LightProbes, Material, MeshGeometry, MeshRenderer, MeshSource,
    MorphWeights, Pose, Viewer, World, global_transforms,
};

const MAGIC: &[u8; 8] = b"VPROBES1";
/// The most probes one grid may have, and the most along one side.
const MAX_PROBES: usize = 64 * 1024;
const MAX_SIDE: u32 = 96;
/// Brighter than this, a single bounced path counts as this much: a tiny lamp hit by one ray in a
/// thousand would otherwise leave a bright speck.
pub(crate) const FIREFLY: f32 = 12.0;

/// How a bake is run.
#[derive(Clone, Copy, Debug)]
pub struct BakeSettings {
    /// Rays from each probe.
    pub rays: u32,
    /// How many surfaces light may bounce off on its way (1: only light straight off a lit surface).
    pub bounces: u32,
}

impl Default for BakeSettings {
    fn default() -> Self {
        BakeSettings { rays: 512, bounces: 3 }
    }
}

/// Baked probes over a box.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeGrid {
    /// The first probe's place; the last stands at `min + size`.
    pub min: Vec3,
    /// The box the probes span, in metres.
    pub size: Vec3,
    /// How many probes stand along x, y and z.
    pub counts: [u32; 3],
    /// Per probe (x fastest, then y, then z) and colour channel: the light from +x, +y and +z,
    /// and the even part. A surface facing `n` receives `dot(xyz, n) + w`.
    pub light: Vec<[[f32; 4]; 3]>,
    /// Probes that stood inside something, filled in from their neighbours.
    pub buried: usize,
}

impl ProbeGrid {
    /// The light a surface at `p` facing `n` receives, read between the probes as the shader does.
    pub fn at(&self, p: Vec3, n: Vec3) -> Vec3 {
        let last = Vec3::new(self.counts[0] as f32, self.counts[1] as f32, self.counts[2] as f32) - 1.0;
        let g = ((p - self.min) / self.size.max(Vec3::splat(1e-6))).clamp(Vec3::ZERO, Vec3::ONE) * last;
        let base = g.floor().min(last - 1.0).max(Vec3::ZERO);
        let f = g - base;
        let mut out = Vec3::ZERO;
        for k in 0..8 {
            let o = Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2 & 1) as f32);
            let w = (o * f + (1.0 - o) * (1.0 - f)).element_product();
            let c = (base + o).min(last);
            let l = &self.light[self.index(c.x as u32, c.y as u32, c.z as u32)];
            for ch in 0..3 {
                out[ch] += w * (l[ch][0] * n.x + l[ch][1] * n.y + l[ch][2] * n.z + l[ch][3]);
            }
        }
        out.max(Vec3::ZERO)
    }

    fn index(&self, x: u32, y: u32, z: u32) -> usize {
        (x + self.counts[0] * (y + self.counts[1] * z)) as usize
    }

    /// The file `light.bake` writes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for v in self.min.to_array().into_iter().chain(self.size.to_array()) {
            out.extend(v.to_le_bytes());
        }
        for v in self.counts {
            out.extend(v.to_le_bytes());
        }
        for v in self.light.iter().flatten().flatten() {
            out.extend(v.to_le_bytes());
        }
        out
    }

    /// Reads [`ProbeGrid::to_bytes`] back.
    pub fn from_bytes(b: &[u8]) -> Result<ProbeGrid> {
        if b.get(..8) != Some(MAGIC) {
            bail!("not a baked light file (light.bake writes them)");
        }
        let word =
            |i: usize| b.get(8 + i * 4..12 + i * 4).map(|w| [w[0], w[1], w[2], w[3]]).context("the file is cut short");
        let f = |i: usize| word(i).map(f32::from_le_bytes);
        let min = Vec3::new(f(0)?, f(1)?, f(2)?);
        let size = Vec3::new(f(3)?, f(4)?, f(5)?);
        let counts = [u32::from_le_bytes(word(6)?), u32::from_le_bytes(word(7)?), u32::from_le_bytes(word(8)?)];
        if counts.iter().any(|&c| c == 0 || c > MAX_SIDE) {
            bail!("a grid of {counts:?} probes");
        }
        let n = counts.iter().product::<u32>() as usize;
        if b.len() != 8 + (9 + n * 12) * 4 {
            bail!("{} bytes for {n} probes: the file is cut short", b.len());
        }
        let mut light = vec![[[0.0; 4]; 3]; n];
        for (i, v) in light.iter_mut().flatten().flatten().enumerate() {
            *v = f(9 + i)?;
        }
        Ok(ProbeGrid { min, size, counts, light, buried: 0 })
    }
}

// ----- the scene, for rays -----

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const NONE: Bounds = Bounds { lo: Vec3::INFINITY, hi: Vec3::NEG_INFINITY };
    fn with(self, p: Vec3) -> Bounds {
        Bounds { lo: self.lo.min(p), hi: self.hi.max(p) }
    }
    fn join(self, b: Bounds) -> Bounds {
        Bounds { lo: self.lo.min(b.lo), hi: self.hi.max(b.hi) }
    }
    /// Where a ray enters, if it does before `max`.
    fn enter(&self, o: Vec3, inv: Vec3, max: f32) -> Option<f32> {
        let (a, b) = ((self.lo - o) * inv, (self.hi - o) * inv);
        let near = a.min(b).max_element().max(0.0);
        let far = a.max(b).min_element().min(max);
        (near <= far).then_some(near)
    }
}

struct Node {
    bounds: Bounds,
    /// A leaf's items (`start`, `count`), or with `count` 0 the first of two children side by side.
    start: u32,
    count: u32,
}

/// A bounding volume hierarchy over anything with bounds.
struct Bvh {
    nodes: Vec<Node>,
    items: Vec<u32>,
}

impl Bvh {
    fn new(bounds: &[Bounds]) -> Bvh {
        let mut items: Vec<u32> = (0..bounds.len() as u32).collect();
        let all = |items: &[u32]| items.iter().fold(Bounds::NONE, |b, &i| b.join(bounds[i as usize]));
        let mut nodes = vec![Node { bounds: all(&items), start: 0, count: items.len() as u32 }];
        let mut todo = vec![0usize];
        while let Some(n) = todo.pop() {
            let (start, count) = (nodes[n].start as usize, nodes[n].count as usize);
            if count <= 4 {
                continue;
            }
            let span = nodes[n].bounds.hi - nodes[n].bounds.lo;
            let axis = if span.x >= span.y && span.x >= span.z {
                0
            } else if span.y >= span.z {
                1
            } else {
                2
            };
            let mid = |i: u32| bounds[i as usize].lo[axis] + bounds[i as usize].hi[axis];
            let half = count / 2;
            items[start..start + count]
                .select_nth_unstable_by(half, |&a, &b| mid(a).total_cmp(&mid(b)).then(a.cmp(&b)));
            let left = nodes.len();
            for (s, c) in [(start, half), (start + half, count - half)] {
                nodes.push(Node { bounds: all(&items[s..s + c]), start: s as u32, count: c as u32 });
            }
            (nodes[n].start, nodes[n].count) = (left as u32, 0);
            todo.extend([left, left + 1]);
        }
        Bvh { nodes, items }
    }

    /// Calls `hit(item, nearest so far)` for the items a ray may meet, which returns the new
    /// nearest distance.
    fn walk(&self, o: Vec3, d: Vec3, mut max: f32, mut hit: impl FnMut(u32, f32) -> f32) {
        if self.items.is_empty() {
            return;
        }
        let inv = d.recip();
        let mut stack = [0u32; 64];
        let mut depth = 1;
        while depth > 0 {
            depth -= 1;
            let n = &self.nodes[stack[depth] as usize];
            if n.bounds.enter(o, inv, max).is_none() {
                continue;
            }
            if n.count > 0 {
                for &i in &self.items[n.start as usize..(n.start + n.count) as usize] {
                    max = hit(i, max);
                }
            } else {
                // The nearer child is looked at first.
                let (a, b) = (n.start, n.start + 1);
                let t = |i: u32| self.nodes[i as usize].bounds.enter(o, inv, max).unwrap_or(f32::INFINITY);
                let (near, far) = if t(a) <= t(b) { (a, b) } else { (b, a) };
                stack[depth] = far;
                stack[depth + 1] = near;
                depth += 2;
            }
        }
    }
}

/// One part of a model: its triangles and what they look like.
pub(crate) struct Part {
    pub model: usize,
    pub part: usize,
    /// Which of the scene's `images` are its model's.
    images: usize,
    bvh: Bvh,
}

/// How a surface looks to a ray.
#[derive(Clone, Copy)]
pub(crate) struct Look {
    pub color: Vec3,
    alpha: f32,
    cutoff: f32,
    pub emissive: Vec3,
    pub unlit: bool,
    /// The colours at its vertices count (`MeshData::colors`).
    tinted: bool,
    /// The base colour's picture: one of the model's own, or one of the scene's.
    picture: Picture,
}

#[derive(Clone, Copy)]
enum Picture {
    None,
    Model(usize),
    Scene(usize),
}

pub(crate) struct Instance {
    pub part: usize,
    pub to_world: Mat4,
    to_model: Mat4,
    normals: Mat3,
    pub look: Look,
    pub finish: Finish,
}

/// What an eye sees of a surface beyond its colour (path.rs); the bake spreads all light alike.
#[derive(Clone, Copy)]
pub(crate) struct Finish {
    pub entity: EntityId,
    pub rough: f32,
    pub metal: f32,
    pub normal_scale: f32,
    /// The model's pictures of its bumps, of its occlusion, roughness and metal, and of its glow.
    pub normal: Option<usize>,
    pub orm: Option<usize>,
    pub glow: Option<usize>,
    /// The part of its glow that picture says nothing of.
    pub added: Vec3,
    /// Clear glass, and how much of its tint each face of it gives: half, or all where there is only one.
    pub glass: Option<velay_core::Glass>,
    pub each: f32,
    pub opacity: f32,
    pub casts: bool,
    /// It glows or isn't lit, and what a lamp must stand within to shine through it (`LampCaster::Glows`).
    pub shell: Option<(Vec3, f32)>,
}

pub(crate) struct Lamp {
    /// Its light: what it is a part of doesn't stand in its way.
    pub entity: EntityId,
    pub pos: Vec3,
    pub dir: Vec3,
    /// Cosine of a spot's half-angle; below -1 for a point light.
    pub cone: f32,
    pub range: f32,
    pub color: Vec3,
    /// Added to the squared distance (`GpuLight::shape`).
    pub ease: f32,
    /// A piece of a glowing face, which shines less the more it is seen from the side.
    pub face: bool,
    /// How wide and high that piece is.
    pub face_size: glam::Vec2,
    /// Its right, and what its files leave of it (`light_mask` in scene.wgsl).
    pub right: Vec3,
    profile: Option<Arc<Mask>>,
    cookie: Option<Arc<Mask>>,
}

impl Lamp {
    /// What its profile and cookie leave of it on its way out along `out`.
    pub fn mask(&self, out: Vec3) -> Vec3 {
        if self.profile.is_none() && self.cookie.is_none() {
            return Vec3::ONE;
        }
        let (ahead, right) = (out.dot(self.dir), out.dot(self.right));
        let up = out.dot(self.right.cross(self.dir));
        let mut kept = Vec3::ONE;
        if let Some(m) = &self.profile {
            let down = ahead.clamp(-1.0, 1.0).acos() / PI;
            kept *= m.at(down.clamp(0.002, 0.998), right.atan2(-up) / TAU + 0.5);
        }
        if let Some(m) = &self.cookie {
            let (u, v) = if self.cone < -1.5 {
                (right.atan2(ahead) / TAU + 0.5, up.clamp(-1.0, 1.0).acos() / PI)
            } else {
                let c = self.cone.clamp(0.05, 0.9999);
                let wide = ahead.max(1e-3) * (1.0 - c * c).sqrt() / c;
                (right / wide * 0.5 + 0.5, -up / wide * 0.5 + 0.5)
            };
            kept *= m.at(u.clamp(0.002, 0.998), v.clamp(0.002, 0.998));
        }
        kept
    }
}

/// The sun's cookie, laid over the level ground (`sun_mask` in scene.wgsl).
pub(crate) struct SunMask {
    mask: Mask,
    size: f32,
    /// What it lets through on the whole, for one that drifts: baked light can't follow it.
    mean: Option<Vec3>,
    /// How far it has drifted by now.
    drifted: glam::Vec2,
}

impl SunMask {
    pub fn at(&self, p: Vec3, dir: Vec3) -> Vec3 {
        self.mean.unwrap_or_else(|| {
            let k = p.y / dir.y.min(-0.05);
            let at = (glam::Vec2::new(p.x - dir.x * k, p.z - dir.z * k) - self.drifted) / self.size;
            self.mask.at(at.x, at.y)
        })
    }
}

pub(crate) struct Scene {
    /// (Without their pictures, which are in `images`: one figure in fifty poses has its pictures once.)
    pub models: Vec<ModelData>,
    images: Vec<Vec<assets::AssetImage>>,
    pictures: Vec<image::RgbaImage>,
    pub parts: Vec<Part>,
    pub instances: Vec<Instance>,
    top: Bvh,
    bounds: Bounds,
    pub sun: Option<(Vec3, Vec3)>,
    /// The tangent of half the sun's width.
    pub sun_wide: f32,
    pub sun_mask: Option<SunMask>,
    /// The weather over it, for an eye.
    pub clouds: Option<crate::weather::Now>,
    pub lamps: Vec<Lamp>,
    pub sky: Sky,
    ambient: Option<(Vec3, f32)>,
    ambient_intensity: f32,
    /// Those whose material has more to it than a path sees.
    pub simplified: Vec<EntityId>,
    /// The openings that the sky is looked for in ([`velay_core::LightPortal`]).
    portals: Vec<Portal>,
}

/// An opening the sky's light comes in by: its middle, half its sides, the way it faces and its area.
struct Portal {
    at: Vec3,
    half: [Vec3; 2],
    way: Vec3,
    area: f32,
}

impl Portal {
    /// How likely the way `d` from `o` was to be picked among all the places of it, a steradian: 0 past its sides.
    fn odds(&self, o: Vec3, d: Vec3) -> f32 {
        let slant = d.dot(self.way);
        if slant.abs() < 1e-5 {
            return 0.0;
        }
        let t = (self.at - o).dot(self.way) / slant;
        let p = o + d * t - self.at;
        let inside = self.half.iter().all(|h| p.dot(*h).abs() <= h.length_squared());
        if t > 0.0 && inside { t * t / (slant.abs() * self.area) } else { 0.0 }
    }
}

pub(crate) struct Hit {
    pub t: f32,
    pub instance: usize,
    pub normal: Vec3,
    color: Vec3,
    /// The ray came from behind the surface, by the way it is smoothed.
    pub behind: bool,
    /// The triangle's own normal, on the side the ray came from, and whether that is its back.
    pub face: Vec3,
    pub back: bool,
    /// Which triangle of its part, and where on it.
    pub triangle: u32,
    pub u: f32,
    pub v: f32,
}

fn linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

impl Scene {
    /// The scene as the bake sees it: what stands still, and spreads light.
    pub fn new(world: &World, root: Option<&Path>, skip: &dyn Fn(EntityId) -> bool) -> Result<Scene> {
        Scene::gather(world, root, skip, None)
    }

    /// The scene as `viewer` sees it, with all that moves where it is now.
    pub fn for_eye(world: &World, root: Option<&Path>, viewer: Viewer) -> Result<Scene> {
        Scene::gather(world, root, &|_| false, Some(viewer))
    }

    fn gather(
        world: &World,
        root: Option<&Path>,
        skip: &dyn Fn(EntityId) -> bool,
        viewer: Option<Viewer>,
    ) -> Result<Scene> {
        let env = world.view::<Environment>().values().first().cloned().unwrap_or_default();
        let at = global_transforms(world);
        let mut s = Scene {
            models: Vec::new(),
            images: Vec::new(),
            pictures: Vec::new(),
            parts: Vec::new(),
            instances: Vec::new(),
            top: Bvh::new(&[]),
            bounds: Bounds::NONE,
            sun: None,
            sun_wide: 0.0,
            sun_mask: None,
            clouds: None,
            lamps: Vec::new(),
            sky: Sky::Colors(crate::ibl::SkyColors::of(&env)),
            ambient: env.ambient_color.map(|c| (c.into(), env.ambient_sky_mix.clamp(0.0, 1.0))),
            ambient_intensity: env.ambient_intensity,
            simplified: Vec::new(),
            portals: Vec::new(),
        };
        for (e, p) in world.view::<velay_core::LightPortal>().iter() {
            let m = at.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            let half = [m.x_axis.truncate() * (p.size[0] * 0.5), m.y_axis.truncate() * (p.size[1] * 0.5)];
            let across = half[0].cross(half[1]);
            let area = across.length() * 4.0;
            if area > 1e-8 && area.is_finite() {
                s.portals.push(Portal { at: m.w_axis.truncate(), half, way: across.normalize(), area });
            }
        }
        let mut to_sun = None;
        for (e, l) in world.view::<Light>().iter() {
            let m = at.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            let (_, rot, pos) = m.to_scale_rotation_translation();
            let mut dir = (rot * Vec3::NEG_Z).normalize();
            let mut strength = l.strength();
            let mut color = Vec3::from_array(l.tint());
            if l.kind == LightKind::Directional
                && let Some(day) = world.get::<velay_core::TimeOfDay>(e)
            {
                let a = env.atmosphere.unwrap_or_default();
                let lit = day.light(a.sun, &velay_core::Air::new(&a));
                (dir, color, strength) = (-lit.to_light, lit.color, lit.intensity);
                to_sun.get_or_insert((lit.to_sun, lit.moon));
            }
            color *= strength;
            // One below nothing is off too, as it is on the screen.
            if strength <= 0.0 || color == Vec3::ZERO {
                continue;
            }
            let mask = |asset: &str, profile| -> Result<Option<Mask>> {
                Mask::read(root, asset, profile).with_context(|| format!("the bake can't use the light's {asset}"))
            };
            let right = (rot * Vec3::X).normalize();
            match l.kind {
                LightKind::Directional if s.sun.is_none() => {
                    s.sun = Some((dir, color));
                    s.sun_wide = (l.width_deg.clamp(0.0, 30.0) * 0.5).to_radians().tan();
                    let size = l.cookie_size.max(0.01);
                    let seconds = world.resource::<velay_core::Time>().map_or(0.0, |t| t.elapsed);
                    let drifted = l.cookie_drift.map(|v| (v as f64 * seconds).rem_euclid(size as f64) as f32);
                    s.sun_mask = mask(&l.cookie, false)?.map(|mask| SunMask {
                        mean: (viewer.is_none() && l.cookie_drift != [0.0; 2]).then(|| mask.mean()),
                        mask,
                        size,
                        drifted: drifted.into(),
                    });
                }
                LightKind::Rect if l.range > 0.0 => {
                    let profile = mask(&l.profile, true)?.map(Arc::new);
                    let [w, h] = l.size;
                    if viewer.is_some() {
                        // An eye's paths each go to a place of their own on it.
                        s.lamps.push(Lamp {
                            entity: e,
                            pos,
                            dir,
                            cone: -2.0,
                            range: l.range,
                            color: color * (w * h),
                            ease: 1e-3,
                            face: true,
                            face_size: l.size.into(),
                            right,
                            profile,
                            cookie: None,
                        });
                        continue;
                    }
                    for (x, y) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                        s.lamps.push(Lamp {
                            entity: e,
                            pos: pos + rot * Vec3::new(x * w, y * h, 0.0),
                            dir,
                            cone: -2.0,
                            range: l.range,
                            color: color * (w * h * 0.25),
                            ease: w * h * 0.25 / std::f32::consts::PI,
                            face: true,
                            face_size: glam::Vec2::ZERO,
                            right,
                            profile: profile.clone(),
                            cookie: None,
                        });
                    }
                }
                LightKind::Point | LightKind::Spot if l.range > 0.0 => s.lamps.push(Lamp {
                    entity: e,
                    pos,
                    dir,
                    cone: if l.kind == LightKind::Spot { l.spot_angle_deg.to_radians().cos() } else { -2.0 },
                    range: l.range,
                    color,
                    ease: if l.unit == velay_core::LightUnit::Scene { 1.0 } else { 1e-4 },
                    face: false,
                    face_size: glam::Vec2::ZERO,
                    right,
                    profile: mask(&l.profile, true)?.map(Arc::new),
                    cookie: mask(&l.cookie, false)?.map(Arc::new),
                }),
                _ => {}
            }
        }

        s.sky = Sky::of(&env, to_sun.or(s.sun.map(|(dir, _)| (-dir, 0.0))), root)?;

        let geometry = world.view::<MeshGeometry>();
        let mut loaded: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        let mut pictures: FxHashMap<String, usize> = FxHashMap::default();
        // Models that are there in several poses, as their files have them, and where their pictures are.
        let mut files: FxHashMap<String, (ModelData, usize)> = FxHashMap::default();
        let mut boxes = Vec::new();
        let bare = crate::land::without_renderer(world);
        let (ranges, parents) = (world.view::<velay_core::DrawDistance>(), world.view::<velay_core::Parent>());
        let billboards = world.view::<velay_core::Billboard>();
        let scatters = world.view::<velay_core::Scatter>();
        let mirrored = world.view::<velay_core::Reflection>();
        let (poses, morphs) = (world.view::<Pose>(), world.view::<MorphWeights>());
        let cards = world.view::<velay_core::Impostor>();
        for (e, r) in world.view::<MeshRenderer>().iter().chain(bare.iter().map(|(e, r)| (*e, r))) {
            let m = &r.material;
            if !r.visible
                || m.shadow_catcher > 0.0
                || m.silhouette.is_some()
                || skip(e)
                || velay_core::throws_solids(world, e)
            {
                continue;
            }
            // Light goes through glass, as it does in the picture; of a thing's versions the one seen from
            // near by is the thing; and what turns to the camera stands no one way.
            let clear = m.surface.as_ref().and_then(|s| s.glass).is_some_and(|g| g.clear > 0.5 && !m.unlit);
            let stand_in = velay_core::draw_ranges(e, &ranges, &parents).any(|(range, _)| range.from > 0.0);
            if viewer.is_none() && (clear || stand_in || billboards.contains(e) || m.opacity < 1.0)
                || cards.contains(e)
                || m.opacity <= 0.0
            {
                continue;
            }
            let own = geometry.get(e);
            // (A cloth or a liquid in a world that hasn't run.)
            let first = if own.is_none() { velay_core::laid_out_at_first(world, e) } else { None };
            // A terrain or a road is a model or several of its own.
            // (One mesh shaped alike by one height map is the same wherever it stands.)
            let shaped = crate::land::shaped(world, e);
            let alike = shaped.as_ref().map(|(d, m)| format!("raised {d:?} {m:?}"));
            let land = match &alike {
                Some(k) if loaded.contains_key(k) => Some(Vec::new()),
                _ => crate::land::models(world, e, root),
            };
            // One that a renderer's plain shape was made into has no material of its own.
            let plain = matches!(shaped, Some((_, MeshSource::Primitive(_))));
            let (made, from_land) = (land.is_some(), land.is_some() && !plain);
            let (key, from_file) = match (&own, &r.mesh) {
                _ if first.is_some() => (format!("entity {}", e.0), false),
                (Some(_), _) => (format!("entity {}", e.0), false),
                (None, MeshSource::Asset { asset }) => (asset.clone(), true),
                (None, MeshSource::Primitive(p)) => (format!("{p:?}"), false),
            };
            let key = if made { alike.unwrap_or_else(|| format!("land {}", e.0)) } else { key };
            // What an eye sees of a figure is the pose it is in.
            let posed = viewer.is_some() && !made && (poses.contains(e) || morphs.contains(e));
            let file = key.clone();
            let key = if posed { format!("posed {} {key}", e.0) } else { key };
            if !loaded.contains_key(&key) {
                let one = || -> Result<ModelData> {
                    Ok(match (own, &r.mesh) {
                        _ if first.is_some() => ModelData::from_mesh(first.as_deref().unwrap()),
                        (Some(g), _) => {
                            let mesh = velay_core::mesh::MeshData {
                                positions: g.positions.clone(),
                                normals: g.normals.clone(),
                                uvs: g.uvs.clone(),
                                colors: if g.colors.len() == g.positions.len() { g.colors.clone() } else { Vec::new() },
                                indices: g.indices.clone(),
                                ..Default::default()
                            };
                            // (Smoothed as the renderer has it.)
                            ModelData::from_mesh(&if g.smooth_deg > 0.0 { mesh.shaded(g.smooth_deg) } else { mesh })
                        }
                        (None, MeshSource::Asset { asset }) => {
                            assets::load_gltf(&velay_assets::resolve(root, asset))
                                .with_context(|| format!("the bake can't read {asset}"))?
                        }
                        (None, MeshSource::Primitive(p)) => {
                            ModelData::from_mesh(&velay_core::mesh::MeshData::from_primitive(p))
                        }
                    })
                };
                let mut taken = |mut m: ModelData| {
                    s.images.push(std::mem::take(&mut m.images));
                    (m, s.images.len() - 1)
                };
                let models: Vec<(ModelData, usize)> = match land {
                    Some(l) => l.into_iter().map(taken).collect(),
                    None if posed => {
                        if !files.contains_key(&file) {
                            files.insert(file.clone(), taken(one()?));
                        }
                        vec![files[&file].clone()]
                    }
                    None => vec![taken(one()?)],
                };
                let pose =
                    |(m, i)| (if viewer.is_some() { assets::posed(m, poses.get(e), morphs.get(e)) } else { m }, i);
                let mut ids = Vec::new();
                for (model, images) in models.into_iter().map(pose) {
                    let model_id = s.models.len();
                    for (pi, part) in model.parts.iter().enumerate() {
                        // A skinned part moves: it takes this light and doesn't shape it.
                        if part.mesh.is_skinned() {
                            continue;
                        }
                        let tris: Vec<Bounds> = part
                            .mesh
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|t| {
                                t.iter().fold(Bounds::NONE, |b, &i| b.with(part.mesh.positions[i as usize].into()))
                            })
                            .collect();
                        if tris.is_empty() {
                            continue;
                        }
                        ids.push(s.parts.len());
                        s.parts.push(Part { model: model_id, part: pi, images, bvh: Bvh::new(&tris) });
                    }
                    s.models.push(model);
                }
                loaded.insert(key.clone(), ids);
            }
            let plain = |f: &velay_core::Surface| {
                velay_core::Surface { glass: None, ..f.clone() } == velay_core::Surface::default()
            };
            if m.painted || m.veins.is_some() || m.surface.as_ref().is_some_and(|f| !plain(f)) {
                s.simplified.push(e);
            }
            let whole = at.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            let places = velay_core::scattered(world, e);
            for place in places.as_ref().map_or(&[Mat4::IDENTITY][..], |p| &p[..]) {
                let mut to_world = whole * *place;
                if let Some(v) = &viewer {
                    if let Some(b) = billboards.get(e) {
                        let own = world.get::<velay_core::Transform>(e).unwrap_or_default().rotation;
                        to_world = v.turned(to_world, own, b);
                    }
                    let far = |from: EntityId| {
                        let at = if from == e { to_world } else { at.get(&from).copied().unwrap_or(to_world) };
                        v.distance(at.w_axis.truncate())
                    };
                    let shown = velay_core::draw_ranges(e, &ranges, &parents);
                    let reach = scatters.get(e).map_or(0.0, |s| s.reach);
                    if !shown.into_iter().all(|(r, from)| r.at(far(from)).mostly()) || reach > 0.0 && far(e) > reach {
                        continue;
                    }
                }
                if to_world.determinant().abs() < 1e-12 {
                    continue;
                }
                let to_model = to_world.inverse();
                let normals = Mat3::from_mat4(to_model).transpose();
                for &p in &loaded[&key] {
                    let mut look =
                        s.look(m, (from_file || from_land) && m.keeps_asset_materials(), p, root, &mut pictures)?;
                    // (A material put in place of a file's own brings its own colour, all over.)
                    look.tinted = !(from_file || from_land) || m.keeps_asset_materials();
                    look.tinted &= !m.surface.as_ref().is_some_and(|s| s.corners_place);
                    let b = s.parts[p].bvh.nodes[0].bounds;
                    let mut world_box = Bounds::NONE;
                    for k in 0..8 {
                        let c = Vec3::new(
                            if k & 1 == 0 { b.lo.x } else { b.hi.x },
                            if k & 2 == 0 { b.lo.y } else { b.hi.y },
                            if k & 4 == 0 { b.lo.z } else { b.hi.z },
                        );
                        world_box = world_box.with(to_world.transform_point3(c));
                    }
                    s.bounds = s.bounds.join(world_box);
                    boxes.push(world_box);
                    let part = &s.models[s.parts[p].model].parts[s.parts[p].part].material;
                    let (own, thin) =
                        ((from_file || from_land) && m.keeps_asset_materials(), (b.hi - b.lo).min_element() <= 1e-5);
                    let glows = look.unlit || look.emissive.max_element() > 0.0;
                    let finish = Finish {
                        shell: glows.then(|| {
                            ((world_box.lo + world_box.hi) * 0.5, (world_box.hi - world_box.lo).length() * 0.5)
                        }),
                        entity: e,
                        rough: match mirrored.get(e) {
                            Some(r) if r.visible => 0.02,
                            _ if own => part.roughness,
                            _ => m.roughness,
                        },
                        metal: if own { part.metallic } else { m.metallic },
                        normal_scale: part.normal_scale,
                        normal: part.normal_texture,
                        orm: part.orm_texture.filter(|_| own),
                        glow: part.emissive_texture.filter(|_| own),
                        added: if own { Vec3::from_array(m.emissive) } else { Vec3::ZERO },
                        glass: m.surface.as_ref().and_then(|s| s.glass).filter(|g| g.clear > 0.0 && !m.unlit),
                        each: if thin { 1.0 } else { 0.5 },
                        opacity: m.opacity,
                        casts: r.cast_shadows,
                    };
                    s.instances.push(Instance { part: p, to_world, to_model, normals, look, finish });
                }
            }
        }
        s.top = Bvh::new(&boxes);
        Ok(s)
    }

    /// The material a part is drawn with, by the renderer's own rule for overrides.
    fn look(
        &mut self,
        m: &Material,
        own: bool,
        part: usize,
        root: Option<&Path>,
        pictures: &mut FxHashMap<String, usize>,
    ) -> Result<Look> {
        let p = &self.models[self.parts[part].model].parts[self.parts[part].part].material;
        let tint = Vec3::new(m.tint[0], m.tint[1], m.tint[2]);
        let glow = Vec3::from_array(m.emissive);
        if own {
            return Ok(Look {
                color: Vec3::new(p.base_color[0], p.base_color[1], p.base_color[2]) * tint,
                alpha: p.base_color[3] * m.tint[3],
                cutoff: p.alpha_cutoff,
                emissive: Vec3::from_array(p.emissive) + glow,
                unlit: p.unlit,
                tinted: false,
                picture: p.texture.map_or(Picture::None, Picture::Model),
            });
        }
        let cutoff = m.alpha_cutoff.max(p.alpha_cutoff);
        let picture = match &m.texture {
            None => p.texture.map_or(Picture::None, Picture::Model),
            Some(t) => Picture::Scene(match pictures.get(t) {
                Some(&i) => i,
                None => {
                    self.pictures.push(assets::load_image(&velay_assets::resolve(root, t))?);
                    pictures.insert(t.clone(), self.pictures.len() - 1);
                    self.pictures.len() - 1
                }
            }),
        };
        Ok(Look {
            color: Vec3::new(m.base_color[0], m.base_color[1], m.base_color[2]) * tint,
            alpha: m.base_color[3] * m.tint[3],
            cutoff,
            emissive: glow,
            unlit: m.unlit,
            tinted: false,
            picture,
        })
    }

    /// The nearest surface a ray meets before `max`. Cut-out texels let it through.
    pub fn hit(&self, o: Vec3, d: Vec3, max: f32) -> Option<Hit> {
        let mut best: Option<(f32, usize, u32, f32, f32)> = None;
        self.top.walk(o, d, max, |i, mut nearest| {
            let inst = &self.instances[i as usize];
            let part = &self.parts[inst.part];
            let mesh = &self.models[part.model].parts[part.part].mesh;
            // Not normalized, so distances along it stay the world's.
            let (mo, md) = (inst.to_model.transform_point3(o), inst.to_model.transform_vector3(d));
            part.bvh.walk(mo, md, nearest, |t, near| {
                let [a, b, c] = std::array::from_fn(|k| {
                    Vec3::from_array(mesh.positions[mesh.indices[t as usize * 3 + k] as usize])
                });
                let (e1, e2) = (b - a, c - a);
                let p = md.cross(e2);
                let det = e1.dot(p);
                if det.abs() < 1e-14 {
                    return near;
                }
                let s = mo - a;
                let u = s.dot(p) / det;
                let q = s.cross(e1);
                let v = md.dot(q) / det;
                let dist = e2.dot(q) / det;
                if u < 0.0 || v < 0.0 || u + v > 1.0 || dist <= 0.0 || dist >= near {
                    return near;
                }
                if inst.look.cutoff > 0.0 && self.texel(inst, mesh, t, u, v).1 < inst.look.cutoff {
                    return near;
                }
                nearest = dist;
                best = Some((dist, i as usize, t, u, v));
                dist
            });
            nearest
        });
        let (t, i, tri, u, v) = best?;
        let inst = &self.instances[i];
        let part = &self.parts[inst.part];
        let mesh = &self.models[part.model].parts[part.part].mesh;
        let [a, b, c] = std::array::from_fn(|k| mesh.indices[tri as usize * 3 + k] as usize);
        let flat = |i: usize| Vec3::from_array(mesh.positions[i]);
        let face = (flat(b) - flat(a)).cross(flat(c) - flat(a));
        let n = |i: usize| mesh.normals.get(i).map_or(face, |n| Vec3::from_array(*n));
        let smooth = n(a) * (1.0 - u - v) + n(b) * u + n(c) * v;
        let mut normal = (inst.normals * smooth).normalize_or(Vec3::Y);
        let behind = normal.dot(d) > 0.0;
        if behind {
            normal = -normal;
        }
        let mut face = (inst.normals * face).normalize_or(normal);
        let back = face.dot(d) > 0.0;
        if back {
            face = -face;
        }
        let color = self.texel(inst, mesh, tri, u, v).0;
        Some(Hit { face, back, t, instance: i, normal, color, behind, triangle: tri, u, v })
    }

    /// The picture of a surface's colour, if it has one.
    pub fn picture(&self, inst: &Instance) -> Option<&image::RgbaImage> {
        match inst.look.picture {
            Picture::None => None,
            Picture::Model(i) => Some(&self.images[self.parts[inst.part].images][i].pixels),
            Picture::Scene(i) => Some(&self.pictures[i]),
        }
    }

    /// The colour its vertices give a point of triangle `t`.
    pub fn tint(&self, inst: &Instance, mesh: &velay_core::mesh::MeshData, t: u32, u: f32, v: f32) -> Vec3 {
        if !inst.look.tinted || mesh.colors.len() != mesh.positions.len() {
            return Vec3::ONE;
        }
        let [a, b, c] = std::array::from_fn(|k| Vec3::from(mesh.colors[mesh.indices[t as usize * 3 + k] as usize]));
        (a * (1.0 - u - v) + b * u + c * v).clamp(Vec3::ZERO, Vec3::ONE)
    }

    /// The colour its vertices give a surface where a ray met it.
    pub fn tint_at(&self, h: &Hit) -> Vec3 {
        let inst = &self.instances[h.instance];
        let part = &self.parts[inst.part];
        self.tint(inst, &self.models[part.model].parts[part.part].mesh, h.triangle, h.u, h.v)
    }

    /// One of the model's own pictures.
    pub fn image(&self, part: &Part, i: usize) -> &image::RgbaImage {
        &self.images[part.images][i].pixels
    }

    /// A surface's colour and alpha at a point of triangle `t`.
    fn texel(&self, inst: &Instance, mesh: &velay_core::mesh::MeshData, t: u32, u: f32, v: f32) -> (Vec3, f32) {
        let l = &inst.look;
        let tinted = l.color * self.tint(inst, mesh, t, u, v);
        let Some(img) = self.picture(inst) else { return (tinted, l.alpha) };
        let uv = |k: usize| mesh.uvs.get(mesh.indices[t as usize * 3 + k] as usize).copied().unwrap_or([0.0; 2]);
        let (a, b, c) = (uv(0), uv(1), uv(2));
        let at = |k: usize| a[k] * (1.0 - u - v) + b[k] * u + c[k] * v;
        let (w, h) = img.dimensions();
        let px = |t: f32, n: u32| ((t.rem_euclid(1.0) * n as f32) as u32).min(n - 1);
        let p = img.get_pixel(px(at(0), w), px(at(1), h)).0;
        (tinted * Vec3::new(linear(p[0]), linear(p[1]), linear(p[2])), l.alpha * p[3] as f32 / 255.0)
    }

    fn blocked(&self, o: Vec3, d: Vec3, max: f32) -> bool {
        // What glows (a lamp's globe) lets its own lamp's light out.
        let mut from = o;
        let mut left = max;
        for _ in 0..4 {
            match self.hit(from, d, left) {
                None => return false,
                Some(h) => {
                    let l = &self.instances[h.instance].look;
                    if !l.unlit && l.emissive == Vec3::ZERO {
                        return true;
                    }
                    from += d * (h.t + 1e-3);
                    left -= h.t + 1e-3;
                    if left <= 0.0 {
                        return false;
                    }
                }
            }
        }
        false
    }

    /// The light of the open sky from direction `d`, as the scene shader's ambient has it.
    pub fn open(&self, d: Vec3) -> Vec3 {
        let sky = self.sky.at(d);
        let c = match self.ambient {
            Some((own, share)) => (own * (0.55 + 0.45 * (d.y * 0.5 + 0.5))).lerp(sky, share),
            None => sky,
        };
        c * self.ambient_intensity
    }

    /// The light that reaches a surface straight from the sun and the lamps, over pi (so a
    /// white surface shows this much).
    fn direct(&self, p: Vec3, n: Vec3) -> Vec3 {
        let o = p + n * 2e-3;
        let mut sum = Vec3::ZERO;
        if let Some((dir, color)) = self.sun {
            let nl = -n.dot(dir);
            if nl > 0.0 && !self.blocked(o, -dir, 1e4) {
                sum += color * nl * self.sun_mask.as_ref().map_or(Vec3::ONE, |m| m.at(p, dir));
            }
        }
        for l in &self.lamps {
            let to = l.pos - p;
            let d2 = to.length_squared();
            if d2 >= l.range * l.range {
                continue;
            }
            let d = d2.sqrt().max(1e-4);
            let dir = to / d;
            let nl = n.dot(dir);
            if nl <= 0.0 {
                continue;
            }
            // As `point_light` in scene.wgsl.
            let q = d2 / (l.range * l.range);
            let mut k = (1.0 - q * q).powi(2) / (d2 + l.ease);
            if l.face {
                k *= (-dir.dot(l.dir)).max(0.0);
            }
            if l.cone > -1.5 {
                let edge = ((-dir.dot(l.dir) - l.cone) / ((1.0 - l.cone) * 0.2).max(1e-5)).clamp(0.0, 1.0);
                k *= edge * edge * (3.0 - 2.0 * edge);
            }
            if k > 1e-5 && !self.blocked(o, dir, d - 4e-3) {
                sum += l.color * (nl * k) * l.mask(-dir);
            }
        }
        sum / std::f32::consts::PI
    }

    /// The sky's light that a surface facing `n` gets through the portals, each asked at a place of its own, over pi.
    ///
    /// A ray that leaves the surface by chance may find the same sky. Each of the two counts by how likely it was
    /// to (Veach's balance heuristic), so that together they bring it once.
    pub fn through_portals(&self, o: Vec3, n: Vec3, rng: &mut u32) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for p in &self.portals {
            let (a, b) = (random(rng) * 2.0 - 1.0, random(rng) * 2.0 - 1.0);
            let d = (p.at + p.half[0] * a + p.half[1] * b - o).normalize_or_zero();
            let c = n.dot(d);
            if c > 0.0 && p.odds(o, d) > 0.0 && self.hit(o, d, 1e5).is_none() {
                sum += self.open(d) * (c / PI / (c / PI + self.odds(o, d)));
            }
        }
        sum
    }

    fn odds(&self, o: Vec3, d: Vec3) -> f32 {
        self.portals.iter().map(|p| p.odds(o, d)).sum()
    }

    /// The light arriving from direction `d`, and whether the first thing it met was the back of
    /// a solid surface (the start is inside something). `from` is the way the surface faces that it left as a
    /// matt one spreads light, if it did: what [`Scene::through_portals`] brings there isn't brought twice.
    pub fn trace(&self, mut o: Vec3, mut d: Vec3, bounces: u32, mut from: Option<Vec3>, rng: &mut u32) -> (Vec3, bool) {
        let (mut sum, mut through, mut inside) = (Vec3::ZERO, Vec3::ONE, false);
        for bounce in 0..=bounces {
            let Some(h) = self.hit(o, d, 1e5) else {
                let own = from.map_or(1.0, |n| match self.odds(o, d) {
                    0.0 => 1.0,
                    odds => {
                        let c = n.dot(d).max(0.0) / PI;
                        c / (c + odds)
                    }
                });
                sum += through * self.open(d) * own;
                break;
            };
            let look = &self.instances[h.instance].look;
            if bounce == 0 {
                inside = h.behind && look.cutoff <= 0.0;
            }
            sum += through * look.emissive;
            if look.unlit {
                sum += through * h.color;
                break;
            }
            // A metal gives back what it mirrors; here that counts as spread, like the rest.
            through *= h.color.clamp(Vec3::ZERO, Vec3::splat(0.95));
            let p = o + d * h.t;
            sum += through * (self.direct(p, h.normal) + self.through_portals(p + h.normal * 2e-3, h.normal, rng));
            if bounce == bounces || through.max_element() < 0.01 {
                break;
            }
            // On in a direction spread about the normal as a matt surface spreads light.
            let (a, b) = (random(rng), random(rng));
            let (z, turn) = (1.0 - 2.0 * a, std::f32::consts::TAU * b);
            let r = (1.0 - z * z).max(0.0).sqrt();
            d = (h.normal + Vec3::new(r * turn.cos(), r * turn.sin(), z) * 0.999).normalize();
            o = p + h.normal * 2e-3;
            from = Some(h.normal);
        }
        let top = sum.max_element();
        (if top > FIREFLY { sum * (FIREFLY / top) } else { sum }, inside)
    }
}

/// The next of a fixed sequence of numbers in 0..1 (PCG).
pub(crate) fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((*state >> ((*state >> 28) + 4)) ^ *state).wrapping_mul(277_803_737);
    ((w >> 22) ^ w) as f32 / 4_294_967_296.0
}

/// Bakes the light of `world` for `volume`, whose box is centred on `center`. Entities `skip`
/// says so of (things that move) neither block nor colour the light; skinned meshes never do.
pub fn bake(
    world: &World,
    root: Option<&Path>,
    volume: &LightProbes,
    center: Vec3,
    settings: BakeSettings,
    skip: &dyn Fn(EntityId) -> bool,
) -> Result<ProbeGrid> {
    let scene = Scene::new(world, root, skip)?;
    if scene.instances.is_empty() {
        bail!("nothing to bake: no visible, unmoving meshes in the world");
    }
    let mut size = Vec3::from_array(volume.size);
    let mut min = center - size * 0.5;
    if size.min_element() <= 0.0 {
        // The whole scene, and a little over its top for what walks about on it.
        (min, size) = (scene.bounds.lo, scene.bounds.hi - scene.bounds.lo + Vec3::Y * 2.0);
    }
    if volume.spacing.is_nan() || volume.spacing <= 0.0 {
        bail!("LightProbes.spacing is {}: metres between probes, above 0", volume.spacing);
    }
    let counts = size.to_array().map(|s| ((s / volume.spacing).ceil() as u32 + 1).max(2));
    let n: usize = counts.iter().map(|&c| c as usize).product();
    if n > MAX_PROBES || counts.iter().any(|&c| c > MAX_SIDE) {
        bail!(
            "{} x {} x {} probes for a box of {:.0} x {:.0} x {:.0} m: at most {MAX_SIDE} a side and {MAX_PROBES} in all. \
             Raise LightProbes.spacing (now {}) or set size to the part of the scene that is played in",
            counts[0],
            counts[1],
            counts[2],
            size.x,
            size.y,
            size.z,
            volume.spacing
        );
    }
    let mut grid = ProbeGrid { min, size, counts, light: vec![[[0.0; 4]; 3]; n], buried: 0 };
    let step = size / Vec3::new(counts[0] as f32 - 1.0, counts[1] as f32 - 1.0, counts[2] as f32 - 1.0);
    // The same directions from every probe (spread evenly over the sphere), so neighbours differ
    // by what they see and not by chance.
    let rays = settings.rays.clamp(16, 1 << 16);
    let dirs: Vec<Vec3> = (0..rays)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f32 + 1.0) / rays as f32;
            let r = (1.0 - z * z).sqrt();
            let turn = i as f32 * 2.399_963_1;
            Vec3::new(r * turn.cos(), z, r * turn.sin())
        })
        .collect();
    let mut buried = vec![false; n];
    let one = |i: usize, out: &mut [[f32; 4]; 3], buried: &mut bool| {
        let (x, y) = (i as u32 % counts[0], i as u32 / counts[0] % counts[1]);
        let z = i as u32 / (counts[0] * counts[1]);
        let p = min + step * Vec3::new(x as f32, y as f32, z as f32);
        let mut rng = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37;
        let mut backs = 0;
        let (mut even, mut along) = (Vec3::ZERO, [Vec3::ZERO; 3]);
        for d in &dirs {
            let (l, inside) = scene.trace(p, *d, settings.bounces.clamp(1, 16), None, &mut rng);
            backs += inside as u32;
            even += l;
            for (a, sum) in along.iter_mut().enumerate() {
                *sum += l * d[a];
            }
        }
        *buried = backs * 4 > rays;
        // Light spread over the sphere, gathered by a surface facing n: mean(L) + 2 mean(L d) . n.
        let k = 1.0 / rays as f32;
        for (c, o) in out.iter_mut().enumerate() {
            *o = [2.0 * k * along[0][c], 2.0 * k * along[1][c], 2.0 * k * along[2][c], k * even[c]];
        }
    };
    #[cfg(target_arch = "wasm32")]
    for (i, (l, b)) in grid.light.iter_mut().zip(&mut buried).enumerate() {
        one(i, l, b);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Each probe is worked out on its own, so the split between threads changes nothing.
        const CHUNK: usize = 16;
        let work = std::sync::Mutex::new(grid.light.chunks_mut(CHUNK).zip(buried.chunks_mut(CHUNK)).enumerate());
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(|| {
                    loop {
                        let next = work.lock().unwrap().next();
                        let Some((c, (light, bad))) = next else { break };
                        for (k, (l, b)) in light.iter_mut().zip(bad).enumerate() {
                            one(c * CHUNK + k, l, b);
                        }
                    }
                });
            }
        });
    }
    fill_buried(&mut grid, buried);
    Ok(grid)
}

/// A probe inside a wall or under the ground is black, and would darken what stands near it: it
/// takes the mean of its neighbours in the open, from the nearest in.
fn fill_buried(grid: &mut ProbeGrid, mut buried: Vec<bool>) {
    grid.buried = buried.iter().filter(|b| **b).count();
    if grid.buried == buried.len() {
        return;
    }
    let [cx, cy, cz] = grid.counts;
    while buried.iter().any(|b| *b) {
        let was = buried.clone();
        let from = grid.light.clone();
        for z in 0..cz {
            for y in 0..cy {
                for x in 0..cx {
                    let i = grid.index(x, y, z);
                    if !was[i] {
                        continue;
                    }
                    let (mut sum, mut n) = ([[0.0f32; 4]; 3], 0.0);
                    for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                        let (a, b, c) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                        if a < 0 || b < 0 || c < 0 || a >= cx as i32 || b >= cy as i32 || c >= cz as i32 {
                            continue;
                        }
                        let j = grid.index(a as u32, b as u32, c as u32);
                        if !was[j] {
                            n += 1.0;
                            for (s, v) in sum.iter_mut().flatten().zip(from[j].iter().flatten()) {
                                *s += v;
                            }
                        }
                    }
                    if n > 0.0 {
                        grid.light[i] = sum.map(|c| c.map(|v| v / n));
                        buried[i] = false;
                    }
                }
            }
        }
    }
}

// ----- drawing -----

/// The probes a frame is lit by, on the GPU: a small 3D texture a colour channel.
pub(crate) struct ProbeMaps {
    pub views: [wgpu::TextureView; 3],
    /// The file and time these were read from; none for the blank ones.
    key: Option<(String, Option<std::time::SystemTime>)>,
    /// Goes up whenever the light changes.
    pub epoch: u32,
    /// The box and counts, or why there are none.
    pub grid: Option<(Vec3, Vec3, [u32; 3])>,
    pub error: Option<String>,
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, grid: Option<&ProbeGrid>) -> [wgpu::TextureView; 3] {
    let counts = grid.map_or([1; 3], |g| g.counts);
    std::array::from_fn(|c| {
        let size = wgpu::Extent3d { width: counts[0], height: counts[1], depth_or_array_layers: counts[2] };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light probes"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if let Some(g) = grid {
            let texels: Vec<u16> = g.light.iter().flat_map(|l| l[c].map(f16)).collect();
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(counts[0] * 8),
                    rows_per_image: Some(counts[1]),
                },
                size,
            );
        }
        tex.create_view(&Default::default())
    })
}

impl ProbeMaps {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> ProbeMaps {
        ProbeMaps { views: upload(device, queue, None), key: None, epoch: 0, grid: None, error: None }
    }

    /// Reads `asset` if it isn't what is held (or its file changed). True when the textures are new.
    pub fn load(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, root: Option<&Path>, asset: &str) -> bool {
        let same = self.key.as_ref().is_some_and(|k| k.0 == asset);
        if same && !velay_assets::watching_files() {
            return false;
        }
        let path = velay_assets::resolve(root, asset);
        let key = (asset.to_string(), velay_assets::file_stamp(&path));
        if self.key.as_ref() == Some(&key) {
            return false;
        }
        let read = velay_assets::read(&path).map_err(anyhow::Error::from).and_then(|b| ProbeGrid::from_bytes(&b));
        self.epoch += 1;
        // A file on its way (the web fetches) is asked for again.
        self.key = Some(key);
        match read {
            Ok(g) => {
                self.views = upload(device, queue, Some(&g));
                self.grid = Some((g.min, g.size, g.counts));
                self.error = None;
            }
            Err(e) => {
                let error = format!("{asset}: {e:#}");
                log::warn!("light probes {error}");
                self.views = upload(device, queue, None);
                self.grid = None;
                self.error = Some(error);
            }
        }
        true
    }
}
