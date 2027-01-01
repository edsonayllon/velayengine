//! Terrains and roads as models: each piece of ground and each road gets a mesh and a picture of
//! its own, made when it changes and shared by whatever looks alike. So does a mesh that a height map shapes
//! (`Displace`).

use crate::assets::{AssetImage, AssetMaterial, ModelData, ModelPart, load_image};
use crate::lightmap::LightMapFile;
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
use velay_core::{
    Displace, EntityId, Ground, LightMap, MeshRenderer, MeshSource, MiddleLine, Paint, Road, Terrain, Trim, World,
};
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
    /// The key of one that couldn't be made, which is told of under it.
    failed: Option<String>,
    seen: bool,
    /// Its pieces with finer pictures, as they are made.
    finer: Option<Finer>,
}

/// A piece made away from the frame: which, its key and the model.
type Made = (usize, String, ModelData);
type Finer = std::sync::mpsc::Receiver<Made>;

/// Texels along the picture of a piece that stands in for a finer one.
const FIRST: usize = 64;
/// How many finer pieces a frame takes in.
const A_FRAME: usize = 2;

impl Drawn {
    /// Its models: none for a mesh that couldn't be shaped, which is then drawn as it is.
    fn models(&self) -> Option<Arc<[String]>> {
        (!self.keys.is_empty() || !matches!(self.of, Of::Raised(..) | Of::Lit(..) | Of::Swings(..)))
            .then(|| self.keys.clone())
    }
}

/// What changes a renderer's mesh before it is drawn.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shape {
    trim: Option<Trim>,
    displace: Option<Displace>,
}

impl Shape {
    /// The height map, if there is one.
    fn map(&self) -> &str {
        self.displace.as_ref().map_or("", |d| &d.map)
    }

    /// What of it is told of when it can't be done.
    fn what(&self) -> &'static str {
        if self.displace.is_some() { "Displace" } else { "Trim" }
    }
}

enum Of {
    Ground(Arc<Ground>),
    Road(Arc<Laid>, Road),
    /// (The last is the mesh itself, where a game registered it.)
    Raised(Shape, MeshSource, Option<Arc<MeshData>>),
    /// (The same.)
    Lit(LightMap, MeshSource, Option<Arc<MeshData>>),
    /// A plant whose branches swing (`Sway::branches`).
    Swings(MeshSource, Option<Arc<MeshData>>),
}

/// The models of every terrain and road in the world.
#[derive(Default)]
pub(crate) struct Lands {
    drawn: FxHashMap<EntityId, Drawn>,
    /// How many of them use each model.
    users: FxHashMap<String, u32>,
    /// The frame is a picture to keep: everything in it is as fine as it gets, however long that takes.
    pub at_once: bool,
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
    let Some(own) = world.get::<Road>(e) else {
        let (d, mesh) = shaped(world, e)?;
        return raised(&d, &mesh, None, root).ok().map(|m| vec![m]);
    };
    if !own.visible {
        return Some(Vec::new());
    }
    velay_core::road(world, e).map(|laid| vec![road(&laid, &own, root)])
}

/// What a `Trim` or a `Displace` on entity `e` is there for: the mesh its renderer draws, unless something else shapes
/// it.
pub(crate) fn shaped(world: &World, e: EntityId) -> Option<(Shape, MeshSource)> {
    let d = Shape { trim: world.get::<Trim>(e), displace: world.get::<Displace>(e) };
    if d.trim.is_none() && d.displace.is_none() {
        return None;
    }
    let own = world.has::<velay_core::MeshGeometry>(e)
        || world.has::<velay_core::Cloth>(e)
        || world.has::<velay_core::Liquid>(e);
    if own || world.has::<Terrain>(e) || world.has::<Road>(e) {
        return None;
    }
    Some((d, world.get::<MeshRenderer>(e)?.mesh))
}

/// The model of a `MeshRenderer`'s mesh, as it is.
pub(crate) fn plain(
    mesh: &MeshSource,
    own: Option<&MeshData>,
    root: Option<&std::path::Path>,
) -> anyhow::Result<ModelData> {
    Ok(match (own, mesh) {
        (Some(m), _) => ModelData::from_mesh(m),
        (_, MeshSource::Asset { asset }) => crate::resources::load_model_file(&velay_assets::resolve(root, asset))?,
        (_, MeshSource::Primitive(p)) => ModelData::from_mesh(&MeshData::from_primitive(p)),
    })
}

/// The light baked onto entity `e`, if its mesh is one that light can lie on, and that mesh.
fn lit(world: &World, e: EntityId) -> Option<(LightMap, MeshSource)> {
    let map = world.get::<LightMap>(e).filter(|m| !m.asset.is_empty())?;
    let own = world.has::<velay_core::MeshGeometry>(e)
        || world.has::<velay_core::Cloth>(e)
        || world.has::<velay_core::Liquid>(e);
    Some((map, world.get::<MeshRenderer>(e).filter(|_| !own)?.mesh))
}

/// The mesh of entity `e`, if its branches are to swing by themselves.
fn swings(world: &World, e: EntityId) -> Option<MeshSource> {
    world.get::<velay_core::Sway>(e).filter(|s| s.branches > 0.0 && s.amount > 0.0)?;
    let own = world.has::<velay_core::MeshGeometry>(e)
        || world.has::<velay_core::Cloth>(e)
        || world.has::<velay_core::Liquid>(e);
    Some(world.get::<MeshRenderer>(e).filter(|_| !own)?.mesh)
}

/// `mesh` with what its branches and leaves turn about, where it has any.
fn swinging(mesh: &MeshSource, own: Option<&MeshData>, root: Option<&std::path::Path>) -> anyhow::Result<ModelData> {
    let mut model = plain(mesh, own, root)?;
    let stiff = model.parts.iter().all(|p| !p.mesh.is_skinned() && p.morph_positions.is_empty());
    let meshes: Vec<&MeshData> = model.parts.iter().map(|p| &p.mesh).collect();
    let swing = if stiff { crate::swing::pieces(&meshes) } else { None };
    model.swing = swing;
    Ok(model)
}

/// `mesh` cut as the light baked onto it lies, with that light.
fn lighted(
    map: &LightMap,
    mesh: &MeshSource,
    own: Option<&MeshData>,
    root: Option<&std::path::Path>,
) -> anyhow::Result<ModelData> {
    use anyhow::Context;
    let mut model = plain(mesh, own, root)?;
    let file = velay_assets::read(&velay_assets::resolve(root, &map.asset))
        .with_context(|| format!("can't read {}", map.asset))?;
    Arc::new(LightMapFile::from_bytes(&file).with_context(|| map.asset.clone())?).lay(&mut model)?;
    model.light_scale = if map.intensity.is_finite() { map.intensity.max(0.0) } else { 1.0 };
    Ok(model)
}

/// `mesh` as `d` shapes it. `own` is the mesh itself where a game registered it.
fn raised(
    d: &Shape,
    mesh: &MeshSource,
    own: Option<&MeshData>,
    root: Option<&std::path::Path>,
) -> anyhow::Result<ModelData> {
    let mut model = plain(mesh, own, root)?;
    let map = match d.map() {
        "" => None,
        map => Some(load_image(&velay_assets::resolve(root, map))?),
    };
    let high = |uv: Vec2| map.as_ref().map_or(0.0, |m| crate::path::read(m, uv)[0]);
    let mut stiff: Vec<&mut ModelPart> =
        model.parts.iter_mut().filter(|p| !p.mesh.is_skinned() && p.morph_positions.is_empty()).collect();
    let bumps: Vec<bool> = stiff.iter().map(|p| !p.mesh.tangents.is_empty()).collect();
    let mut meshes: Vec<&mut MeshData> = stiff.iter_mut().map(|p| &mut p.mesh).collect();
    if let Some(t) = &d.trim {
        meshes.iter_mut().for_each(|m| t.lay(m));
    }
    if let Some(d) = &d.displace {
        d.shape(&mut meshes, map.is_some().then_some(&high as &dyn Fn(Vec2) -> f32));
    }
    for (part, bumps) in stiff.into_iter().zip(bumps) {
        if bumps {
            part.mesh.tangents = velay_assets::generate_tangents(&part.mesh);
        }
        // (Which said of the old vertices which may not go.)
        part.fixed.clear();
    }
    Ok(model)
}

/// When the files a shaped mesh is made of were last written.
fn written(d: &Shape, mesh: &MeshSource, own: bool, res: &Resources) -> Vec<Option<SystemTime>> {
    let stamp = |key: &str| velay_assets::file_stamp(&res.resolve(key));
    let map = (!d.map().is_empty()).then(|| stamp(d.map()));
    let file = match mesh {
        MeshSource::Asset { asset } if !own => Some(stamp(asset)),
        _ => None,
    };
    map.into_iter().chain(file).collect()
}

fn raised_key(d: &Shape, mesh: &MeshSource, own: Option<&MeshData>, stamps: &[Option<SystemTime>]) -> String {
    made_key("raised", d, mesh, own, stamps)
}

/// What the model made of `mesh` by `d` is kept under.
fn made_key(
    how: &str,
    d: &impl std::fmt::Debug,
    mesh: &MeshSource,
    own: Option<&MeshData>,
    stamps: &[Option<SystemTime>],
) -> String {
    let mut h = FxHasher::default();
    h.write(format!("{d:?}{mesh:?}{stamps:?}").as_bytes());
    if let Some(m) = own {
        h.write(bytemuck::cast_slice(&m.positions));
        h.write(bytemuck::cast_slice(&m.indices));
        h.write(bytemuck::cast_slice(&m.normals));
        h.write(bytemuck::cast_slice(&m.uvs));
        h.write(bytemuck::cast_slice(&m.colors));
    }
    format!("land:{how}:{:016x}", h.finish())
}

/// The triangles entity `e` is drawn with, where a `Trim` or a `Displace` shapes it, for what lies on them.
pub(crate) fn raised_triangles(world: &World, e: EntityId, res: &Resources) -> Option<Arc<MeshData>> {
    let (d, mesh) = shaped(world, e)?;
    let own = registered(&mesh, res);
    let key = raised_key(&d, &mesh, own.as_deref(), &written(&d, &mesh, own.is_some(), res));
    let mut kept = res.raised.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, m)) = kept.iter().find(|(k, _)| *k == key) {
        return Some(m.clone());
    }
    let model = raised(&d, &mesh, own.as_deref(), Some(&res.resolve(""))).ok()?;
    let mut all = MeshData::default();
    for p in model.parts.iter().filter(|p| !p.mesh.is_skinned()) {
        all.append(&p.mesh);
    }
    let all = Arc::new(all);
    if kept.len() >= 8 {
        kept.remove(0);
    }
    kept.push((key, all.clone()));
    Some(all)
}

fn registered(mesh: &MeshSource, res: &Resources) -> Option<Arc<MeshData>> {
    match mesh {
        MeshSource::Asset { asset } => res.registered(asset).cloned(),
        _ => None,
    }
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
        } else if let Some((d, mesh)) = shaped(world, e) {
            let own = registered(&mesh, res);
            Of::Raised(d, mesh, own)
        } else if let Some((map, mesh)) = lit(world, e).filter(|_| !world.has::<Road>(e)) {
            let own = registered(&mesh, res);
            Of::Lit(map, mesh, own)
        } else if let Some(mesh) = swings(world, e).filter(|_| !world.has::<Road>(e)) {
            let own = registered(&mesh, res);
            Of::Swings(mesh, own)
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
            Of::Raised(d, MeshSource::Asset { asset }, None) => vec![d.map(), asset],
            Of::Raised(d, ..) => vec![d.map()],
            Of::Lit(l, MeshSource::Asset { asset }, None) => vec![&l.asset, asset],
            Of::Lit(l, ..) => vec![&l.asset],
            Of::Swings(MeshSource::Asset { asset }, None) => vec![asset],
            Of::Swings(..) => vec![],
        };
        let textures: Vec<&str> = textures.into_iter().filter(|t| !t.is_empty()).collect();
        let stamps = || -> Vec<Option<SystemTime>> {
            textures.iter().map(|t| velay_assets::file_stamp(&velay_assets::resolve(Some(&root), t))).collect()
        };
        self.refine(res, gpu, e);
        if let Some(d) = self.drawn.get_mut(&e) {
            d.seen = true;
            if d.of.same(&of) {
                // On the web a picture arrives after the land it is for; anywhere it may be painted over.
                let wait = !velay_assets::watching_files() && d.pictures.iter().all(Option::is_some);
                if textures.is_empty() || wait || d.looked.elapsed() < LOOK {
                    return d.models();
                }
                d.looked = Instant::now();
                if d.pictures == stamps() {
                    return d.models();
                }
            }
        }
        // Pictures are read as any other is, so that one that isn't there is told of.
        match &of {
            Of::Raised(d, mesh, _) => {
                if !d.map().is_empty() {
                    res.material_texture_for(gpu.0, gpu.1, d.map());
                }
                // One that isn't there (yet) is drawn as it would be without this: not at all, or plain.
                if textures.iter().any(|t| !res.is_there(t)) || res.model_for(gpu.0, gpu.1, mesh).is_none() {
                    return None;
                }
            }
            Of::Lit(_, mesh, _) => {
                if !textures.iter().skip(1).all(|t| res.is_there(t)) || res.model_for(gpu.0, gpu.1, mesh).is_none() {
                    return None;
                }
            }
            Of::Swings(mesh, _) => {
                if !textures.iter().all(|t| res.is_there(t)) || res.model_for(gpu.0, gpu.1, mesh).is_none() {
                    return None;
                }
            }
            _ => textures.iter().for_each(|t| {
                res.material_texture_for(gpu.0, gpu.1, t);
            }),
        }
        let pictures = stamps();
        // A square of a land comes in while the game runs: with small pictures first, made in a moment, and fine ones
        // as they are ready. (What is there from the start is worth waiting for.)
        let later = match &of {
            Of::Ground(g) if res.streaming.in_background && !self.at_once && g.is_from_file() => {
                finer(g, &root, &pictures, &|key| res.has_asset(key))
            }
            _ => None,
        };
        let first = later.is_some().then_some(FIRST);
        let (made, failed) = match &of {
            Of::Raised(..) | Of::Lit(..) | Of::Swings(..) => {
                let (key, data, what) = match &of {
                    Of::Lit(l, mesh, own) => {
                        let key = made_key("lit", l, mesh, own.as_deref(), &pictures);
                        let data = (!res.has_asset(&key)).then(|| lighted(l, mesh, own.as_deref(), Some(&root)));
                        (key, data, "LightMap")
                    }
                    Of::Swings(mesh, own) => {
                        let key = made_key("swings", &"", mesh, own.as_deref(), &pictures);
                        let data = (!res.has_asset(&key)).then(|| swinging(mesh, own.as_deref(), Some(&root)));
                        (key, data, "Sway")
                    }
                    Of::Raised(d, mesh, own) => {
                        let key = raised_key(d, mesh, own.as_deref(), &pictures);
                        let data = (!res.has_asset(&key)).then(|| raised(d, mesh, own.as_deref(), Some(&root)));
                        (key, data, d.what())
                    }
                    _ => unreachable!(),
                };
                match data.transpose() {
                    Ok(data) => (vec![(key, data)], None),
                    Err(why) => {
                        res.tell(&key, format!("{what}: {why:#}"));
                        // The last one that could be made stays; without one it is drawn plain.
                        let old = self.drawn.get(&e).map_or(Vec::new(), |d| d.keys.to_vec());
                        (old.into_iter().map(|k| (k, None)).collect(), Some(key))
                    }
                }
            }
            _ => (of.make(&|key| res.has_asset(key), Some(&root), &pictures, first), None),
        };
        // A file's materials count as they do in the file; what has none is as its renderer says.
        let (file, own) = match &of {
            Of::Raised(_, MeshSource::Asset { asset }, None)
            | Of::Lit(_, MeshSource::Asset { asset }, None)
            | Of::Swings(MeshSource::Asset { asset }, None) => (Some(res.resolve(asset)), true),
            Of::Raised(..) | Of::Lit(..) | Of::Swings(..) => (None, false),
            _ => (None, true),
        };
        let keys: Arc<[String]> = made.iter().map(|(k, _)| k.clone()).collect();
        for (key, data) in made {
            *self.users.entry(key.clone()).or_insert(0) += 1;
            if let Some(data) = data.filter(|_| !res.has_asset(&key)) {
                res.register_model(gpu.0, gpu.1, &key, &data, file.as_deref(), own);
            }
        }
        if let Some(k) = &failed {
            *self.users.entry(k.clone()).or_insert(0) += 1;
        }
        let new = Drawn { of, pictures, looked: Instant::now(), keys: keys.clone(), failed, seen: true, finer: later };
        if let Some(old) = self.drawn.insert(e, new) {
            self.release(res, &old);
        }
        self.drawn[&e].models()
    }

    /// How many grounds are still waiting for finer pieces.
    pub fn waiting(&self) -> u32 {
        self.drawn.values().filter(|d| d.finer.is_some()).count() as u32
    }

    /// Takes in the finer pieces of `e` that are ready, a few at a time.
    fn refine(&mut self, res: &mut Resources, gpu: (&wgpu::Device, &wgpu::Queue), e: EntityId) {
        let Some(d) = self.drawn.get_mut(&e) else { return };
        let Some(finer) = &d.finer else { return };
        let mut ready: Vec<Made> = Vec::new();
        while self.at_once || ready.len() < A_FRAME {
            let next = match self.at_once {
                true => finer.recv().map_err(|_| std::sync::mpsc::TryRecvError::Disconnected),
                false => finer.try_recv(),
            };
            match next {
                Ok(m) => ready.push(m),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    d.finer = None;
                    break;
                }
            }
        }
        if ready.is_empty() {
            return;
        }
        let mut keys = d.keys.to_vec();
        let mut old = Vec::new();
        for (i, key, data) in ready {
            *self.users.entry(key.clone()).or_insert(0) += 1;
            if !res.has_asset(&key) {
                res.register_model(gpu.0, gpu.1, &key, &data, None, true);
            }
            old.push(std::mem::replace(&mut keys[i], key));
        }
        d.keys = keys.into();
        for k in &old {
            self.let_go(res, k);
        }
    }

    /// Lets go of what no entity drew this frame.
    pub fn sweep(&mut self, res: &mut Resources) {
        let gone: Vec<EntityId> = self.drawn.iter().filter(|(_, d)| !d.seen).map(|(e, _)| *e).collect();
        for e in gone {
            if let Some(d) = self.drawn.remove(&e) {
                self.release(res, &d);
            }
        }
    }

    fn release(&mut self, res: &mut Resources, was: &Drawn) {
        for k in was.keys.iter().chain(&was.failed) {
            self.let_go(res, k);
        }
    }

    fn let_go(&mut self, res: &mut Resources, k: &str) {
        if let Some(n) = self.users.get_mut(k) {
            *n -= 1;
            if *n == 0 {
                self.users.remove(k);
                res.unregister(k);
            }
        }
    }
}

impl Of {
    fn same(&self, other: &Of) -> bool {
        let alike = |own: &Option<Arc<MeshData>>, other: &Option<Arc<MeshData>>| match (own, other) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        match (self, other) {
            (Of::Ground(a), Of::Ground(b)) => Arc::ptr_eq(a, b),
            (Of::Road(a, x), Of::Road(b, y)) => Arc::ptr_eq(a, b) && x == y,
            (Of::Raised(d, m, own), Of::Raised(e, n, other)) => alike(own, other) && d == e && m == n,
            (Of::Lit(d, m, own), Of::Lit(e, n, other)) => alike(own, other) && d == e && m == n,
            (Of::Swings(m, own), Of::Swings(n, other)) => alike(own, other) && m == n,
            _ => false,
        }
    }

    /// The keys of its models, with those there is no model for yet (`has`). `texels` is how large the pictures of a
    /// ground's pieces are; by itself, as fine as there is room for.
    fn make(
        &self,
        has: &dyn Fn(&str) -> bool,
        root: Option<&std::path::Path>,
        stamps: &[Option<SystemTime>],
        texels: Option<usize>,
    ) -> Vec<(String, Option<ModelData>)> {
        match self {
            Of::Raised(..) | Of::Lit(..) | Of::Swings(..) => Vec::new(),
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
                let texels = texels.unwrap_or(fine_texels(pieces.len()));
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

/// How many texels along the picture of each of so many pieces is. Finer where there is less of it: all the
/// pictures of a ground together stay under 64 MB.
fn fine_texels(pieces: usize) -> usize {
    match pieces {
        0..=36 => 512,
        37..=144 => 256,
        _ => 128,
    }
}

/// Starts making the pieces of `g` with their fine pictures, one after the other, away from the frame. `None` where
/// there is a model for each already (`has`), or no thread to do it on.
#[cfg(not(target_arch = "wasm32"))]
fn finer(
    g: &Arc<Ground>,
    root: &std::path::Path,
    stamps: &[Option<SystemTime>],
    has: &dyn Fn(&str) -> bool,
) -> Option<Finer> {
    let pieces = g.pieces();
    let texels = fine_texels(pieces.len());
    let covers = format!("{:?}{stamps:?}", g.covers);
    let keys: Vec<String> = pieces.iter().map(|p| piece_key(g, p, texels, &covers)).collect();
    if keys.iter().all(|k| has(k)) {
        return None;
    }
    let (tell, made) = std::sync::mpsc::channel();
    let (g, root) = (g.clone(), root.to_path_buf());
    let run = move || {
        let pictures = Pictures::of(&g.covers, Some(&root));
        for (i, (p, key)) in pieces.iter().zip(keys).enumerate() {
            // (It has gone again, or changed.)
            if tell.send((i, key, piece(&g, p, texels, &pictures))).is_err() {
                break;
            }
        }
    };
    std::thread::Builder::new().name("velay ground".into()).spawn(run).ok()?;
    Some(made)
}

#[cfg(target_arch = "wasm32")]
fn finer(_: &Arc<Ground>, _: &std::path::Path, _: &[Option<SystemTime>], _: &dyn Fn(&str) -> bool) -> Option<Finer> {
    None
}

/// The ground under things that are blended into it (`Surface::into_ground`): for each place one stands at, its
/// heights and colours at the points of a square, as `ground_node` in scene.wgsl reads them.
///
/// They go into the joint buffer after everything else, a table of which instance stands on which first. They
/// change with every step of the camera, so nothing that asks what the scene is made of should look at them.
#[derive(Default)]
pub(crate) struct Settled {
    /// This frame's ground, looked up when first asked for.
    now: Option<Vec<Lies>>,
    /// The last asked for, which `under` was made for.
    was: Vec<Lies>,
    colors: Vec<Colors>,
    /// What each entity's things stood at, in the order they are drawn, and what is under them there.
    under: FxHashMap<EntityId, (bool, Vec<Under>)>,
    /// This frame's squares, and the instances that stand on each, by its place in `blocks` + 1.
    blocks: Vec<[f32; 16]>,
    pub stands: Vec<(u32, u32)>,
}

/// Where a thing stood, and what is under it there: nothing past the ground's edge.
type Under = (Vec4, Option<Box<[[f32; 16]]>>);

/// The mean colour of each of a ground's covers.
#[derive(Default)]
struct Colors {
    of: Vec<Paint>,
    /// When their pictures were last written, and when that was last looked at.
    pictures: Vec<Option<SystemTime>>,
    looked: Option<Instant>,
    colors: Arc<[Vec3]>,
}

impl Colors {
    fn get(&mut self, covers: &[Paint], root: &std::path::Path) -> Arc<[Vec3]> {
        let same = self.looked.is_some() && self.of == covers;
        if same && self.looked.is_some_and(|l| l.elapsed() < LOOK) {
            return self.colors.clone();
        }
        self.looked = Some(Instant::now());
        let pictures: Vec<_> = (covers.iter().filter(|c| !c.texture.is_empty()))
            .map(|c| velay_assets::file_stamp(&velay_assets::resolve(Some(root), &c.texture)))
            .collect();
        if !same || self.pictures != pictures {
            let mean = |t: &[[f32; 3]]| t.iter().map(|t| Vec3::from(*t)).sum::<Vec3>() / t.len() as f32;
            self.colors = (Pictures::of(covers, Some(root)).0.iter())
                .map(|(paint, picture)| {
                    let picture = picture.as_ref().filter(|p| !p.texels.is_empty());
                    Vec3::from(paint.color) * picture.map_or(Vec3::ONE, |p| mean(&p.texels))
                })
                .collect();
            (self.of, self.pictures) = (covers.to_vec(), pictures);
        }
        self.colors.clone()
    }
}

struct Lies {
    ground: Arc<Ground>,
    place: Mat4,
    /// Metres between the points its heights are known at.
    fine: f32,
    colors: Arc<[Vec3]>,
    tint: Vec3,
}

impl Lies {
    /// Every ground things may stand on, in the order of their entities.
    fn all(world: &World, root: &std::path::Path, colors: &mut Vec<Colors>) -> Vec<Lies> {
        let terrains = world.view::<Terrain>();
        let mut all: Vec<EntityId> = terrains.iter().filter(|(_, t)| !t.backdrop).map(|(e, _)| e).collect();
        all.sort_unstable();
        colors.resize_with(all.len().max(colors.len()), Colors::default);
        all.into_iter().zip(colors).filter_map(|(t, c)| Lies::of(world, t, root, c)).collect()
    }

    fn of(world: &World, t: EntityId, root: &std::path::Path, colors: &mut Colors) -> Option<Lies> {
        let ground = velay_core::ground(world, t)?;
        let tint = world.get::<MeshRenderer>(t).map_or(Vec3::ONE, |r| {
            let own = !r.material.keeps_asset_materials();
            Vec3::from_slice(&r.material.tint) * if own { Vec3::from_slice(&r.material.base_color) } else { Vec3::ONE }
        });
        let place = velay_core::place_of(world, t);
        // (Scaled away to nothing there is no way back into its own space.)
        if !place.inverse().is_finite() {
            return None;
        }
        let fine = world.get::<Terrain>(t)?.spacing * place.x_axis.truncate().length();
        let colors = colors.get(&ground.covers, root);
        Some(Lies { ground, place, fine: if fine > 0.05 { fine } else { 0.05 }, colors, tint })
    }

    fn same(&self, other: &Lies) -> bool {
        Arc::ptr_eq(&self.ground, &other.ground)
            && Arc::ptr_eq(&self.colors, &other.colors)
            && (self.place, self.fine, self.tint) == (other.place, other.fine, other.tint)
    }

    /// What lies under a thing in the ball `at`, in the world: x and z of the square's corner, points in a metre and
    /// points along a side; then the points, two to a vector, each a height and a colour.
    fn under(&self, at: Vec4) -> Option<Box<[[f32; 16]]>> {
        let (g, into) = (&self.ground, self.place.inverse());
        let half = Vec2::from(g.size) * 0.5;
        let own = |p: Vec3| into.transform_point3(p);
        let middle = own(at.truncate());
        if middle.x.abs() > half.x || middle.z.abs() > half.y {
            return None;
        }
        // As close together as the ground's own points are, or a long wall would leave the ground between two;
        // but no more of them than 33 by 33.
        let r = at.w.max(0.05);
        let along = (2.0 * r / self.fine).ceil().clamp(2.0, 32.0) as usize + 1;
        let step = 2.0 * r / (along - 1) as f32;
        let mut shares = Vec::new();
        let mut out = vec![[0.0f32; 16]; (along * along + 2).div_ceil(8)].into_boxed_slice();
        let flat: &mut [[f32; 2]] = bytemuck::cast_slice_mut(&mut out);
        flat[0] = [at.x - r, at.z - r];
        flat[1] = [1.0 / step, along as f32];
        for (k, node) in flat[2..].iter_mut().take(along * along).enumerate() {
            let q = Vec3::new((k % along) as f32, 0.0, (k / along) as f32) * step - Vec3::new(r, 0.0, r);
            let q = own(at.truncate() + q);
            let (x, z) = (q.x.clamp(-half.x, half.x), q.z.clamp(-half.y, half.y));
            let height = self.place.transform_point3(Vec3::new(x, g.height(x, z)?, z)).y;
            g.covered(x, z, &mut shares);
            let seed = |k: usize| (k as u32 * 7).wrapping_add(g.seed());
            let c: Vec3 = (shares.iter().zip(self.colors.iter()).enumerate())
                .map(|(k, (s, c))| *c * *s * broad(seed(k), g.in_the_land(Vec2::new(x, z))))
                .sum();
            // (Its square root, which goes round in steps too small to see, in one whole number.)
            let c = ((c * self.tint).clamp(Vec3::ZERO, Vec3::ONE).powf(0.5) * 255.0).round();
            *node = [height, c.x * 65536.0 + c.y * 256.0 + c.z];
        }
        Some(out)
    }
}

impl Settled {
    /// The most matrices a frame's squares take (8 MB): what comes after isn't blended.
    const MOST: usize = 1 << 17;

    /// Call before a frame's entities are gone through, and [`Settled::finish`] after.
    pub fn begin(&mut self) {
        self.now = None;
        self.blocks.clear();
        self.stands.clear();
        for u in self.under.values_mut() {
            u.0 = false;
        }
    }

    /// The square under the `nth` thing of `e`, which fills the ball `at`: what goes into `stands` for each of its
    /// instances, or 0 where nothing is under it. It takes on `share` (0 to 1) as much of it as it would close by.
    pub fn under(
        &mut self,
        world: &World,
        root: impl FnOnce() -> std::path::PathBuf,
        (e, nth): (EntityId, usize),
        at: Vec4,
        share: f32,
    ) -> u32 {
        if self.now.is_none() {
            let now = Lies::all(world, &root(), &mut self.colors);
            if now.len() != self.was.len() || now.iter().zip(&self.was).any(|(a, b)| !a.same(b)) {
                self.under.clear();
            }
            self.now = Some(now);
        }
        let Some(lies) = self.now.as_ref().filter(|l| !l.is_empty()) else { return 0 };
        let (seen, all) = self.under.entry(e).or_default();
        *seen = true;
        if all.len() <= nth {
            all.resize(nth + 1, (Vec4::NAN, None));
        }
        if all[nth].0 != at {
            all[nth] = (at, lies.iter().find_map(|l| l.under(at)));
        }
        let Some(square) = all[nth].1.as_ref().filter(|s| self.blocks.len() + s.len() <= Self::MOST) else { return 0 };
        let first = self.blocks.len();
        self.blocks.extend_from_slice(square);
        // (With the points along a side: a whole number and half of this.)
        self.blocks[first][3] += share.clamp(0.0, 1.0) * 0.499;
        first as u32 + 1
    }

    /// Puts this frame's squares after `joints`, for so many instances: where the table is, 0 for none.
    pub fn finish(&mut self, joints: &mut Vec<[f32; 16]>, instances: usize) -> usize {
        self.under.retain(|_, u| u.0);
        if let Some(now) = self.now.take() {
            self.was = now;
        }
        if self.stands.is_empty() {
            return 0;
        }
        let (table, rows) = (joints.len(), instances.div_ceil(16));
        joints.resize(table + rows, [0.0; 16]);
        for (instance, square) in &self.stands {
            joints[table + *instance as usize / 16][*instance as usize % 16] = (rows as u32 + square - 1) as f32;
        }
        joints.extend_from_slice(&self.blocks);
        table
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
    let land = g.in_the_land(Vec2::ZERO);
    if land != Vec2::ZERO {
        h.write(bytemuck::bytes_of(&land.to_array()));
    }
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
struct Pictures<'a>(Vec<(&'a Paint, Option<Arc<Picture>>)>);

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

    /// As [`Picture::read`], or the one read before: the squares of a land are covered alike. The last few are kept.
    fn kept(path: &str, root: Option<&std::path::Path>) -> Option<Arc<Picture>> {
        type Kept = (std::path::PathBuf, Option<SystemTime>, Arc<Picture>);
        static KEPT: std::sync::Mutex<Vec<Kept>> = std::sync::Mutex::new(Vec::new());
        if path.is_empty() {
            return None;
        }
        let lock = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let file = velay_assets::resolve(root, path);
        let stamp = velay_assets::file_stamp(&file);
        if let Some((.., p)) = lock().iter().find(|(f, s, _)| *f == file && *s == stamp) {
            return Some(p.clone());
        }
        let read = Arc::new(Picture::read(path, root)?);
        let mut kept = lock();
        kept.retain(|(f, ..)| *f != file);
        if kept.len() >= 6 {
            kept.remove(0);
        }
        kept.push((file, stamp, read.clone()));
        Some(read)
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
        Pictures(covers.iter().map(|c| (c, Picture::kept(&c.texture, root))).collect())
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
            light_at: Vec::new(),
        }],
        light: None,
        light_scale: 1.0,
        swing: None,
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
        let p = g.in_the_land(p);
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

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::Transform;

    #[test]
    fn the_ground_under_a_long_wall_is_known_all_along_it() {
        let mut w = World::new();
        let (t, wall) = (w.spawn(), w.spawn());
        let hills = vec![velay_core::Hills { height: 6.0, breadth: 12.0, ..Default::default() }];
        w.insert(t, Terrain { size: [80.0; 2], hills, ..Default::default() });
        w.insert(t, Transform { translation: Vec3::new(3.0, 5.0, 0.0), ..Default::default() });
        let g = velay_core::ground(&w, t).unwrap();
        let mut s = Settled::default();
        s.begin();
        let under = |s: &mut Settled, at: Vec4| s.under(&w, std::path::PathBuf::new, (wall, 0), at, 0.5);
        let first = under(&mut s, Vec4::new(-4.0, 6.0, 2.0, 12.0));
        assert_eq!((first, under(&mut s, Vec4::new(90.0, 6.0, 2.0, 12.0))), (1, 0), "past the edge there is none");
        let flat: &[[f32; 2]] = bytemuck::cast_slice(&s.blocks);
        let ([x, z], [fine, along]) = (flat[0], flat[1]);
        assert_eq!((x, z, along.floor()), (-16.0, -10.0, 25.0));
        assert!((along.fract() * 2.0 - 0.5).abs() < 0.01 && (1.0 / fine - 1.0).abs() < 1e-4);
        // A pace and a half from any point of it the ground is what the points round it say.
        for k in 0..23 {
            let node = |k: usize| flat[2 + 12 * 25 + k][0];
            let real = g.height(x + k as f32 + 0.5 - 3.0, 2.0).unwrap() + 5.0;
            assert!(((node(k) + node(k + 1)) * 0.5 - real).abs() < 0.15, "{k}");
        }
        // They come after the joints: which instance stands on which, then the squares.
        s.stands.push((17, first));
        let mut joints = vec![[1.0; 16]; 5];
        assert_eq!(s.finish(&mut joints, 20), 5);
        assert_eq!((joints[5][1], joints[6][1], joints[7]), (0.0, 2.0, s.blocks[0]));
        // Nothing near it for a frame, and it is still known what the covers look like.
        s.begin();
        assert_eq!(s.finish(&mut Vec::new(), 20), 0);
        assert!(!s.was.is_empty() && !s.colors[0].colors.is_empty());
    }
}
