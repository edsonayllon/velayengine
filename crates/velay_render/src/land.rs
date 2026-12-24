//! Terrains and roads as models: each piece of ground and each road gets a mesh and a picture of
//! its own, made when it changes and shared by whatever looks alike.

use crate::assets::{AssetImage, AssetMaterial, ModelData, ModelPart, load_image};
use crate::resources::Resources;
use glam::{Mat4, Vec2, Vec3, Vec4};
use image::{Rgba, RgbaImage};
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::Hasher;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use velay_core::mesh::MeshData;
use velay_core::noise::noise;
use velay_core::spline::Laid;
use velay_core::{EntityId, Ground, MeshRenderer, MiddleLine, Paint, Road, Terrain, World};
use web_time::Instant;

/// The share of a piece's picture that shows the ground round it, on each side, so that its smaller
/// levels don't bring in the opposite edge.
const MARGIN: f32 = 1.0 / 16.0;
/// What covers the ground is looked up at every so many texels, and evened between.
const COARSE: usize = 4;

/// How often the pictures land is made with are looked at again.
const LOOK: Duration = Duration::from_millis(500);

/// What was drawn for an entity, and what it was made of.
struct Drawn {
    of: Of,
    /// When each picture it is made with was last written; none for one that isn't there (yet).
    pictures: Vec<Option<SystemTime>>,
    /// When those were last looked at.
    looked: Instant,
    keys: Arc<[String]>,
    seen: bool,
}

enum Of {
    Ground(Arc<Ground>),
    Road(Arc<Laid>, Road),
}

/// The models of every terrain and road in the world.
#[derive(Default)]
pub(crate) struct Lands {
    drawn: FxHashMap<EntityId, Drawn>,
    /// How many of them use each model.
    users: FxHashMap<String, u32>,
}

/// The entities that are drawn though they have no `MeshRenderer`, each with one to draw it by.
pub(crate) fn without_renderer(world: &World) -> Vec<(EntityId, MeshRenderer)> {
    let own = world.view::<MeshRenderer>();
    let terrains = world.view::<Terrain>();
    let roads = world.view::<Road>();
    let cloths = world.view::<velay_core::Cloth>();
    let mut out: Vec<EntityId> = terrains
        .entities()
        .iter()
        .chain(roads.entities())
        .chain(cloths.entities())
        .copied()
        .filter(|e| !own.contains(*e))
        .collect();
    out.sort_unstable();
    out.dedup();
    out.into_iter().map(|e| (e, MeshRenderer::default())).collect()
}

/// The same land without a GPU: its meshes and pictures, for the bake of light.
pub(crate) fn models(world: &World, e: EntityId, root: Option<&std::path::Path>) -> Option<Vec<ModelData>> {
    if let Some(t) = world.get::<Terrain>(e) {
        let g = if t.visible { velay_core::ground(world, e)? } else { return Some(Vec::new()) };
        let pieces = g.pieces();
        let pictures = Pictures::of(&g.covers, root);
        return Some(pieces.iter().map(|p| piece(&g, p, 64, &pictures)).collect());
    }
    let own = world.get::<Road>(e)?;
    if !own.visible {
        return Some(Vec::new());
    }
    velay_core::road(world, e).map(|laid| vec![road(&laid, &own, root)])
}

impl Lands {
    /// Call before a frame's entities are gone through, and [`Lands::sweep`] after.
    pub fn begin(&mut self) {
        for d in self.drawn.values_mut() {
            d.seen = false;
        }
    }

    /// The models that draw entity `e` where it is a terrain or a road, made now if it has changed.
    pub fn models_of(
        &mut self,
        res: &mut Resources,
        gpu: (&wgpu::Device, &wgpu::Queue),
        world: &World,
        e: EntityId,
    ) -> Option<Arc<[String]>> {
        let of = if let Some(t) = world.get::<Terrain>(e) {
            if !t.visible {
                return Some(Arc::new([]));
            }
            Of::Ground(velay_core::ground(world, e)?)
        } else {
            let own = world.get::<Road>(e)?;
            if !own.visible {
                return Some(Arc::new([]));
            }
            match velay_core::road(world, e) {
                Some(laid) => Of::Road(laid, own),
                None => return Some(Arc::new([])),
            }
        };
        let root = res.resolve("");
        let textures: Vec<&str> = match &of {
            Of::Ground(g) => g.covers.iter().map(|c| c.texture.as_str()).collect(),
            Of::Road(_, r) => vec![&r.texture],
        };
        let textures: Vec<&str> = textures.into_iter().filter(|t| !t.is_empty()).collect();
        let stamps = || -> Vec<Option<SystemTime>> {
            textures.iter().map(|t| velay_assets::file_stamp(&velay_assets::resolve(Some(&root), t))).collect()
        };
        if let Some(d) = self.drawn.get_mut(&e) {
            d.seen = true;
            if d.of.same(&of) {
                // On the web a picture arrives after the land it is for; anywhere it may be painted over.
                let wait = !velay_assets::watching_files() && d.pictures.iter().all(Option::is_some);
                if textures.is_empty() || wait || d.looked.elapsed() < LOOK {
                    return Some(d.keys.clone());
                }
                d.looked = Instant::now();
                if d.pictures == stamps() {
                    return Some(d.keys.clone());
                }
            }
        }
        // Pictures are read as any other is, so that one that isn't there is told of.
        for t in &textures {
            res.material_texture_for(gpu.0, gpu.1, t);
        }
        let pictures = stamps();
        let made = of.make(&|key| res.has_asset(key), Some(&root), &pictures);
        let keys: Arc<[String]> = made.iter().map(|(k, _)| k.clone()).collect();
        for (key, data) in made {
            *self.users.entry(key.clone()).or_insert(0) += 1;
            if let Some(data) = data.filter(|_| !res.has_asset(&key)) {
                res.register_model(gpu.0, gpu.1, &key, &data);
            }
        }
        if let Some(old) =
            self.drawn.insert(e, Drawn { of, pictures, looked: Instant::now(), keys: keys.clone(), seen: true })
        {
            self.release(res, &old.keys);
        }
        Some(keys)
    }

    /// Lets go of what no entity drew this frame.
    pub fn sweep(&mut self, res: &mut Resources) {
        let gone: Vec<EntityId> = self.drawn.iter().filter(|(_, d)| !d.seen).map(|(e, _)| *e).collect();
        for e in gone {
            if let Some(d) = self.drawn.remove(&e) {
                self.release(res, &d.keys);
            }
        }
    }

    fn release(&mut self, res: &mut Resources, keys: &[String]) {
        for k in keys {
            if let Some(n) = self.users.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    self.users.remove(k);
                    res.unregister(k);
                }
            }
        }
    }
}

impl Of {
    fn same(&self, other: &Of) -> bool {
        match (self, other) {
            (Of::Ground(a), Of::Ground(b)) => Arc::ptr_eq(a, b),
            (Of::Road(a, x), Of::Road(b, y)) => Arc::ptr_eq(a, b) && x == y,
            _ => false,
        }
    }

    /// The keys of its models, with those there is no model for yet (`has`).
    fn make(
        &self,
        has: &dyn Fn(&str) -> bool,
        root: Option<&std::path::Path>,
        stamps: &[Option<SystemTime>],
    ) -> Vec<(String, Option<ModelData>)> {
        match self {
            Of::Road(laid, own) => {
                let mut h = FxHasher::default();
                h.write(bytemuck::cast_slice(&laid.mesh.positions));
                h.write(format!("{own:?}{stamps:?}").as_bytes());
                let key = format!("land:road:{:016x}", h.finish());
                let data = (!has(&key)).then(|| road(laid, own, root));
                vec![(key, data)]
            }
            Of::Ground(g) => {
                let pieces = g.pieces();
                // Finer where there is less of it: all its pictures together stay under 64 MB.
                let texels = match pieces.len() {
                    0..=36 => 512,
                    37..=144 => 256,
                    _ => 128,
                };
                let covers = format!("{:?}{stamps:?}", g.covers);
                let keys: Vec<String> = pieces.iter().map(|p| piece_key(g, p, texels, &covers)).collect();
                let pictures = Pictures::of(&g.covers, root);
                let wanted: Vec<usize> = (0..pieces.len()).filter(|i| !has(&keys[*i])).collect();
                let mut made = side_by_side(&wanted, |i| piece(g, &pieces[*i], texels, &pictures)).into_iter();
                let mut wanted = wanted.into_iter().peekable();
                keys.into_iter()
                    .enumerate()
                    .map(|(i, k)| (k, wanted.next_if_eq(&i).and_then(|_| made.next())))
                    .collect()
            }
        }
    }
}

/// The ground under things that are blended into it (`Surface::into_ground`): for each place one stands at, its
/// heights and colours in a small square, as the shader reads them.
#[derive(Default)]
pub(crate) struct Settled {
    /// This frame's ground, looked up when first asked for.
    now: Option<Option<Lies>>,
    /// The one the squares were made for.
    was: Option<Lies>,
    /// What each entity's things stood at, in the order they are drawn, and what is under them there.
    under: FxHashMap<EntityId, (bool, Vec<Under>)>,
}

/// Where a thing stood, and what is under it there: nothing past the ground's edge.
type Under = (Vec4, Option<[[f32; 16]; 2]>);

struct Lies {
    ground: Arc<Ground>,
    place: Mat4,
    /// The mean colour of each of its covers.
    colors: Vec<Vec3>,
    tint: Vec3,
}

impl Lies {
    fn find(world: &World, root: Option<&std::path::Path>, was: Option<&Lies>) -> Option<Lies> {
        let t = velay_core::terrain_named(world, "")?;
        let ground = velay_core::ground(world, t)?;
        let tint = world.get::<MeshRenderer>(t).map_or(Vec3::ONE, |r| {
            let own = !r.material.keeps_asset_materials();
            Vec3::from_slice(&r.material.tint) * if own { Vec3::from_slice(&r.material.base_color) } else { Vec3::ONE }
        });
        let colors = match was.filter(|w| Arc::ptr_eq(&w.ground, &ground)) {
            Some(w) => w.colors.clone(),
            None => (Pictures::of(&ground.covers, root).0.iter())
                .map(|(paint, picture)| {
                    let mean = picture.as_ref().filter(|p| !p.texels.is_empty()).map_or(Vec3::ONE, |p| {
                        p.texels.iter().map(|t| Vec3::from(*t)).sum::<Vec3>() / p.texels.len() as f32
                    });
                    Vec3::from(paint.color) * mean
                })
                .collect(),
        };
        Some(Lies { ground, place: velay_core::place_of(world, t), colors, tint })
    }

    /// What lies under a thing in the ball `at`, in the world.
    fn under(&self, at: Vec4) -> Option<[[f32; 16]; 2]> {
        let (g, into) = (&self.ground, self.place.inverse());
        let half = Vec2::from(g.size) * 0.5;
        let own = |p: Vec3| into.transform_point3(p);
        let middle = own(at.truncate());
        if middle.x.abs() > half.x || middle.z.abs() > half.y {
            return None;
        }
        let r = at.w.max(0.05);
        let (mut heights, mut colors, mut shares) = ([0.0f32; 9], [[0.0f32; 4]; 4], Vec::new());
        for (k, h) in heights.iter_mut().enumerate() {
            let q = own(at.truncate() + Vec3::new((k % 3) as f32 - 1.0, 0.0, (k / 3) as f32 - 1.0) * r);
            let (x, z) = (q.x.clamp(-half.x, half.x), q.z.clamp(-half.y, half.y));
            *h = self.place.transform_point3(Vec3::new(x, g.height(x, z)?, z)).y;
            if k % 3 != 1 && k / 3 != 1 {
                g.covered(x, z, &mut shares);
                let seed = |k: usize| (k as u32 * 7).wrapping_add(g.seed());
                let c: Vec3 = (shares.iter().zip(&self.colors).enumerate())
                    .map(|(k, (s, c))| *c * *s * broad(seed(k), Vec2::new(x, z)))
                    .sum();
                colors[k / 3 / 2 * 2 + k % 3 / 2] = (c * self.tint).extend(0.95).to_array();
            }
        }
        let mut first = [0.0; 16];
        first[..3].copy_from_slice(&[at.x - r, at.z - r, 1.0 / r]);
        first[4..13].copy_from_slice(&heights);
        Some([first, bytemuck::cast(colors)])
    }
}

impl Settled {
    /// Call before a frame's entities are gone through, and [`Settled::sweep`] after.
    pub fn begin(&mut self) {
        self.now = None;
        for u in self.under.values_mut() {
            u.0 = false;
        }
    }

    /// What is under the `nth` thing of `e`, which fills the ball `at`.
    pub fn under(
        &mut self,
        world: &World,
        root: impl FnOnce() -> std::path::PathBuf,
        (e, nth): (EntityId, usize),
        at: Vec4,
    ) -> Option<[[f32; 16]; 2]> {
        if self.now.is_none() {
            let now = Lies::find(world, Some(&root()), self.was.as_ref());
            let same = |a: &Lies, b: &Lies| Arc::ptr_eq(&a.ground, &b.ground) && a.place == b.place && a.tint == b.tint;
            if !matches!((&now, &self.was), (Some(a), Some(b)) if same(a, b)) {
                self.under.clear();
            }
            self.was = None;
            self.now = Some(now);
        }
        let lies = self.now.as_ref()?.as_ref()?;
        let (seen, all) = self.under.entry(e).or_default();
        *seen = true;
        if all.len() <= nth {
            all.resize(nth + 1, (Vec4::NAN, None));
        }
        if all[nth].0 != at {
            all[nth] = (at, lies.under(at));
        }
        all[nth].1
    }

    pub fn sweep(&mut self) {
        self.under.retain(|_, u| u.0);
        if let Some(now) = self.now.take() {
            self.was = now;
        } else {
            self.was = None;
        }
    }
}

/// How the light and dark of a cover go over the ground from afar.
fn broad(seed: u32, p: Vec2) -> f32 {
    1.0 + 0.16 * noise(seed ^ 0x11, p.x / 9.0, p.y / 9.0)
}

/// Does `work` for each of `items`, several at a time.
#[cfg(not(target_arch = "wasm32"))]
fn side_by_side<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let lanes = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let each = items.len().div_ceil(lanes).max(1);
    std::thread::scope(|s| {
        let lanes: Vec<_> = items
            .chunks(each)
            .map(|c| {
                let work = &work;
                s.spawn(move || c.iter().map(work).collect::<Vec<R>>())
            })
            .collect();
        lanes.into_iter().flat_map(|l| l.join().expect("a piece of ground could not be made")).collect()
    })
}

#[cfg(target_arch = "wasm32")]
fn side_by_side<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    items.iter().map(work).collect()
}

/// By what a piece shows: its heights and paint, those just round it, where it is, and its covers.
fn piece_key(g: &Ground, [cols, rows]: &[Range<usize>; 2], texels: usize, covers: &str) -> String {
    let mut h = FxHasher::default();
    for v in [g.cols, g.rows, cols.start, rows.start, texels, g.seed() as usize] {
        h.write_usize(v);
    }
    h.write(bytemuck::cast_slice(&g.size));
    h.write(covers.as_bytes());
    let wide = |r: &Range<usize>, n: usize| r.start.saturating_sub(6)..(r.end + 6).min(n);
    for row in wide(rows, g.rows) {
        let span = wide(cols, g.cols);
        let span = row * g.cols + span.start..row * g.cols + span.end;
        h.write(bytemuck::cast_slice(&g.heights[span.clone()]));
        if !g.firm.is_empty() {
            h.write(bytemuck::cast_slice(&g.firm[span.clone()]));
        }
        for p in g.painted.iter().flatten() {
            h.write(bytemuck::cast_slice(&p[span.clone()]));
        }
    }
    format!("land:{:016x}", h.finish())
}

/// The covers of a ground, each with its picture in linear light.
struct Pictures<'a>(Vec<(&'a Paint, Option<Picture>)>);

struct Picture {
    size: [usize; 2],
    texels: Vec<[f32; 3]>,
}

fn linear(v: u8) -> f32 {
    let v = v as f32 / 255.0;
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let v = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0 + 0.5) as u8
}

impl Picture {
    fn read(path: &str, root: Option<&std::path::Path>) -> Option<Picture> {
        if path.is_empty() {
            return None;
        }
        let img = load_image(&velay_assets::resolve(root, path)).map_err(|e| log::warn!("{e:#}")).ok()?;
        let table: [f32; 256] = std::array::from_fn(|i| linear(i as u8));
        Some(Picture {
            size: [img.width() as usize, img.height() as usize],
            texels: img.pixels().map(|p| [0, 1, 2].map(|c| table[p[c] as usize])).collect(),
        })
    }

    /// Its colour over a square `span` of it across round `at`, both in repeats.
    fn at(&self, at: Vec2, span: f32) -> [f32; 3] {
        let [w, h] = self.size;
        let wrap = |v: f32, n: usize| (v.rem_euclid(1.0) * n as f32) as usize % n;
        // Texels of the ground are larger than its own: the mean of a few, or it would sparkle.
        let n = ((span * w.max(h) as f32).ceil() as usize).clamp(1, 6);
        let mut sum = [0.0; 3];
        for i in 0..n * n {
            let off = Vec2::new((i % n) as f32 + 0.5, (i / n) as f32 + 0.5) / n as f32 - 0.5;
            let p = at + off * span;
            let t = self.texels[wrap(p.y, h) * w + wrap(p.x, w)];
            (0..3).for_each(|c| sum[c] += t[c]);
        }
        sum.map(|v| v / (n * n) as f32)
    }
}

impl<'a> Pictures<'a> {
    fn of(covers: &'a [Paint], root: Option<&std::path::Path>) -> Pictures<'a> {
        Pictures(covers.iter().map(|c| (c, Picture::read(&c.texture, root))).collect())
    }
}

fn model(mesh: MeshData, fixed: Vec<bool>, picture: RgbaImage, roughness: f32) -> ModelData {
    ModelData {
        parts: vec![ModelPart {
            mesh,
            material: AssetMaterial { texture: Some(0), roughness, ..Default::default() },
            morph_positions: Vec::new(),
            morph_normals: Vec::new(),
            fixed,
        }],
        skeleton: None,
        images: vec![AssetImage { pixels: picture, linear: false, recipe: None }],
    }
}

fn piece(g: &Ground, at: &[Range<usize>; 2], texels: usize, pictures: &Pictures) -> ModelData {
    let mesh = g.piece(at, MARGIN);
    let cell = Vec2::new(g.size[0] / (g.cols - 1) as f32, g.size[1] / (g.rows - 1) as f32);
    let from = Vec2::new(at[0].start as f32, at[1].start as f32) * cell - Vec2::from(g.size) * 0.5;
    let size = Vec2::new((at[0].len() - 1) as f32, (at[1].len() - 1) as f32) * cell;
    let place = |x: f32, y: f32| from + (Vec2::new(x, y) / texels as f32 - MARGIN) / (1.0 - 2.0 * MARGIN) * size;
    // Metres a texel is across.
    let fine = size.max_element() / texels as f32 / (1.0 - 2.0 * MARGIN);

    let n = pictures.0.len();
    let wide = texels / COARSE + 1;
    let mut shares = vec![0.0f32; wide * wide * n];
    let mut one = Vec::new();
    for (i, out) in shares.chunks_mut(n.max(1)).enumerate() {
        let p = place((i % wide * COARSE) as f32, (i / wide * COARSE) as f32);
        g.covered(p.x, p.y, &mut one);
        out.copy_from_slice(&one);
    }
    let seed = g.seed();
    let picture = RgbaImage::from_fn(texels as u32, texels as u32, |x, y| {
        let p = place(x as f32 + 0.5, y as f32 + 0.5);
        let (cx, cy) = (x as usize / COARSE, y as usize / COARSE);
        let f = |v: u32| ((v as usize % COARSE) as f32 + 0.5) / COARSE as f32;
        let (fx, fy) = (f(x), f(y));
        let share = |k: usize| {
            let at = |i: usize, j: usize| shares[((cy + j) * wide + cx + i) * n + k];
            (at(0, 0) * (1.0 - fx) + at(1, 0) * fx) * (1.0 - fy) + (at(0, 1) * (1.0 - fx) + at(1, 1) * fx) * fy
        };
        let mut c = [0.0f32; 3];
        for (k, (paint, picture)) in pictures.0.iter().enumerate() {
            let s = share(k);
            if s <= 0.0 {
                continue;
            }
            let tile = paint.tile.max(0.01);
            let own = picture.as_ref().map_or([1.0; 3], |t| t.at(p / tile, fine / tile));
            // No ground is one even colour, near or from afar.
            let grain = if picture.is_some() { 0.1 } else { 0.3 };
            let k = (k as u32 * 7).wrapping_add(seed);
            let light = broad(k, p)
                + grain * noise(k ^ 0x12, p.x * 1.3, p.y * 1.3)
                + if fine < 0.12 { grain * noise(k ^ 0x13, p.x * 4.1, p.y * 4.1) } else { 0.0 };
            (0..3).for_each(|i| c[i] += s * paint.color[i] * own[i] * light);
        }
        let [r, g, b] = c.map(srgb);
        Rgba([r, g, b, 255])
    });
    // From afar, too, the ground stays under the road that is cut into it.
    let under = |[row, col]: [usize; 2]| g.firm.get(row * g.cols + col).is_some_and(|f| *f > 0.3);
    let fixed = at[1].clone().flat_map(|r| at[0].clone().map(move |c| [r, c])).map(under).collect();
    model(mesh, fixed, picture, 0.95)
}

fn road(laid: &Laid, own: &Road, root: Option<&std::path::Path>) -> ModelData {
    // The picture covers so many widths of the road along it that a dash and a gap fit.
    let width = own.width.max(0.01);
    let repeats = if own.lines.is_some() { (9.0 / width).round().clamp(1.0, 8.0) } else { 1.0 };
    let mut mesh = laid.mesh.clone();
    // A road that comes round has to end where the picture does.
    let ends = laid.line.length() / width / repeats;
    let stretch = if laid.line.closed && ends > 0.0 { ends.round().max(1.0) / ends } else { 1.0 };
    for uv in &mut mesh.uvs {
        uv[1] *= stretch / repeats;
    }
    let across = 256u32;
    let along = (across * repeats as u32).next_power_of_two().min(1024);
    let own_picture = Picture::read(&own.texture, root);
    let metres = Vec2::new(width / across as f32, width * repeats / along as f32);
    let picture = RgbaImage::from_fn(across, along, |x, y| {
        let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * metres;
        let mut c = match &own_picture {
            Some(t) => t.at(p / width, metres.x / width),
            None => {
                let grit = noise(5, x as f32 + 0.5, y as f32 + 0.5);
                own.color.map(|v| v * (1.0 + 0.12 * grit))
            }
        };
        if let Some(l) = &own.lines {
            let from_middle = p.x - width * 0.5;
            let half = l.width.max(0.0) * 0.5;
            let dash = p.y < width * repeats / 3.0;
            let middle = match l.middle {
                MiddleLine::None => false,
                MiddleLine::Solid => from_middle.abs() < half,
                MiddleLine::Dashed => dash && from_middle.abs() < half,
                MiddleLine::Double => (from_middle.abs() - half * 2.0).abs() < half,
            };
            // A hand's breadth in from the edge.
            let side = l.edges && (width * 0.5 - from_middle.abs() - 0.15 - half).abs() < half;
            if middle || side {
                c = l.color;
            }
        }
        let [r, g, b] = c.map(srgb);
        Rgba([r, g, b, 255])
    });
    let fixed = vec![true; mesh.positions.len()];
    model(mesh, fixed, picture, 0.88)
}
