//! Finely made models (`Environment::fine_models`): each drawn only as finely as the screen can show, part by part.
//!
//! A level of detail (lod.rs) is chosen for a whole thing, by its nearest point, so a cliff that begins at one's feet
//! is drawn in full to its far end. Here a model is cut, once and away from the frame, into clusters of up to
//! [`TRIANGLES`]; neighbouring ones are joined, simplified together and cut again, until a few are left. Where
//! they are joined their edges stay as they are, so finer and coarser ones fit together without a gap. A frame walks
//! down that tree ([`Mesh::pick`]) to the coarsest clusters that stray less than the error that shows, leaves out the
//! ones out of view and those turned away, and the GPU copies their triangles into one list of indices
//! (fine.wgsl). With `Environment::hide_covered` it also takes out the clusters behind something else.
//!
//! The choice depends on the view alone, as a level's does, and what casts the sun's shadow is chosen the same way: a
//! surface that strayed from its own shadow's would be spotted with it.

// (On the web nothing is cut, and what looks through it goes unused.)
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use crate::lod::LodView;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use rustc_hash::FxHashMap;
use std::path::PathBuf;

/// The most triangles a cluster has.
pub(crate) const TRIANGLES: usize = 128;
/// A part with fewer isn't worth cutting, and a level with fewer is drawn as it is: many of them in one draw.
pub(crate) const WORTH: u32 = 6_000;
/// The most triangles all the lists of a frame may have: past it everything is chosen coarser.
const MOST_TRIANGLES: usize = 10_000_000;
/// Pixels that they may stray before it is given up to fit them all in.
const COARSEST: f32 = 1e4;
/// Frames a model that nothing shows is kept for.
const KEPT: u64 = 600;
/// Groups of a dispatch along x, which devices take no more than 65,535 of.
const ROW: u32 = 32_768;
/// Bytes between two runs' uniforms.
const STRIDE: u64 = 256;

/// A sphere about some clusters, and how far what was made of them strays from the full surface.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    center: Vec3,
    radius: f32,
    error: f32,
}

#[derive(Debug)]
struct Cluster {
    center: Vec3,
    radius: f32,
    /// The way its triangles face, and the cosine past which, seen from there, all are turned away (over 1: never).
    axis: Vec3,
    cutoff: f32,
    first: u32,
    triangles: u32,
    /// The group it was made of by simplifying, if it isn't of the full surface.
    from: Option<u32>,
}

#[derive(Debug)]
enum Below {
    Nodes(std::ops::Range<u32>),
    Group(u32),
}

/// A part of a model, cut into clusters at every fineness.
#[derive(Debug)]
pub(crate) struct Mesh {
    clusters: Vec<Cluster>,
    /// What each group of clusters strays when simplified, and which are in it.
    groups: Vec<(Bounds, std::ops::Range<u32>)>,
    /// Trees over the groups, the first [`Self::roots`] of them the roots.
    nodes: Vec<(Bounds, Below)>,
    roots: u32,
    /// The clusters' corners, by the part's own vertices.
    corners: Vec<u32>,
}

/// What a cluster must be in to be drawn in a list.
pub(crate) enum Within<'a> {
    /// The camera's view, which sees no surface from behind.
    View(&'a [Vec4; 6]),
    /// Whatever else knows a sphere by.
    Some(&'a dyn Fn(Vec3, f32) -> bool),
}

impl Mesh {
    #[cfg(not(target_arch = "wasm32"))]
    fn of(m: &velay_core::mesh::MeshData, fixed: &[bool]) -> Option<Mesh> {
        let n = m.positions.len();
        if m.indices.len() / 3 < WORTH as usize || m.indices.iter().any(|&i| i as usize >= n) {
            return None;
        }
        // What is to hold up as well as the outline: normals, colours by how different they look (as in lod.rs), and,
        // only to know where its pictures have a seam, its places on them.
        let (colored, pictured) = (m.colors.len() == n, m.uvs.len() == n);
        let told: Vec<[f32; 8]> = (0..n)
            .map(|i| {
                let d = m.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let c = if colored { m.colors[i].map(|v| v.clamp(0.0, 1.0).sqrt()) } else { [0.0; 3] };
                let at = if pictured { m.uvs[i] } else { [0.0; 2] };
                [d[0], d[1], d[2], c[0], c[1], c[2], at[0], at[1]]
            })
            .collect();
        let weights = [0.3, 0.3, 0.3, 0.6, 0.6, 0.6];
        let locks: Vec<meshopt::SimplifyVertex> = (0..n)
            .map(|i| match fixed.get(i) {
                Some(true) => meshopt::SimplifyVertex::Lock,
                _ => meshopt::SimplifyVertex::empty(),
            })
            .collect();
        let at = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&m.positions), 12, 0).ok()?;
        let source = meshopt::ClodMesh {
            vertex_attributes: told.as_flattened(),
            vertex_attributes_stride: std::mem::size_of::<[f32; 8]>(),
            vertex_lock: Some(&locks),
            attribute_weights: &weights,
            attribute_protect_mask: if pictured { 0b1100_0000 } else { 0 },
            ..meshopt::ClodMesh::new(&m.indices, &at)
        };
        // (A surface cut loose, as the sloppy way leaves it, would show holes.)
        let config = meshopt::ClodConfig { simplify_fallback_sloppy: false, ..meshopt::clod_default_config(TRIANGLES) };
        let bounds =
            |b: &meshopt::ClodBounds| Bounds { center: Vec3::from_array(b.center), radius: b.radius, error: b.error };
        let (mut clusters, mut groups, mut made) = (Vec::new(), Vec::new(), Vec::new());
        let mut corners: Vec<u32> = Vec::new();
        meshopt::clod_build(config, &source, |group, of| {
            let first = clusters.len() as u32;
            for c in of {
                let b = meshopt::compute_cluster_bounds(c.indices, &at);
                clusters.push(Cluster {
                    center: Vec3::from_array(b.center),
                    radius: b.radius,
                    axis: Vec3::from_array(b.cone_axis),
                    cutoff: b.cone_cutoff,
                    first: corners.len() as u32,
                    triangles: c.indices.len() as u32 / 3,
                    from: u32::try_from(c.refined).ok(),
                });
                corners.extend_from_slice(c.indices);
            }
            groups.push((bounds(&group.simplified), first..clusters.len() as u32));
            made.push(group);
            made.len() as i32 - 1
        });
        let roots = made.iter().map(|g| g.depth + 1).max()? as usize;
        let nodes = meshopt::clod_build_hierarchy(&made, 8, roots)
            .iter()
            .map(|n| {
                let below = match u32::try_from(n.group) {
                    Ok(g) => Below::Group(g),
                    Err(_) => Below::Nodes(n.child_offset..n.child_offset + n.child_count),
                };
                (bounds(&n.bounds), below)
            })
            .collect();
        Some(Mesh { clusters, groups, nodes, roots: roots as u32, corners })
    }

    /// (What cuts them isn't there on the web.)
    #[cfg(target_arch = "wasm32")]
    fn of(_: &velay_core::mesh::MeshData, _: &[bool]) -> Option<Mesh> {
        None
    }

    /// The clusters that `lod` sees no difference by, of a thing placed by `world`, that are `within`.
    fn pick(&self, world: &Mat4, lod: &LodView, within: &Within<'_>, out: &mut Vec<u32>) {
        let scale = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.truncate().length());
        let scale = scale[0].max(scale[1]).max(scale[2]);
        let shows = |b: &Bounds| b.error * scale > lod.unseen(world.transform_point3(b.center), b.radius * scale);
        let inside = |center: Vec3, radius: f32| {
            let (c, r) = (world.transform_point3(center), radius * scale);
            match within {
                Within::View(planes) => crate::shadow::sphere_in_frustum(planes, c, r),
                Within::Some(f) => f(c, r),
            }
        };
        // Where it is seen from in its own space, which side a triangle shows being the same there. (Not of a
        // mirrored one, whose triangles are turned over, nor with two eyes.)
        let back = world.inverse();
        let from = (matches!(within, Within::View(_)) && lod.pad <= 0.0 && world.determinant() > 0.0).then(|| {
            if lod.ortho {
                (Vec3::ZERO, back.transform_vector3(lod.forward).normalize_or_zero())
            } else {
                (back.transform_point3(lod.eye), Vec3::ZERO)
            }
        });
        let turned_away = |c: &Cluster| {
            let Some((eye, along)) = from else { return false };
            if lod.ortho {
                return along.dot(c.axis) >= c.cutoff && c.cutoff < 1.0;
            }
            let to = c.center - eye;
            to.dot(c.axis) >= c.cutoff * to.length() + c.radius
        };
        let mut left: Vec<u32> = (0..self.roots).rev().collect();
        while let Some(at) = left.pop() {
            let (bounds, below) = &self.nodes[at as usize];
            if !shows(bounds) || !inside(bounds.center, bounds.radius) {
                continue;
            }
            match below {
                Below::Nodes(n) => left.extend(n.clone().rev()),
                Below::Group(g) => out.extend(self.groups[*g as usize].1.clone().filter(|&k| {
                    let c = &self.clusters[k as usize];
                    let fine_enough = c.from.is_none_or(|f| !shows(&self.groups[f as usize].0));
                    fine_enough && inside(c.center, c.radius) && !turned_away(c)
                })),
            }
        }
    }
}

/// A model as [`Fine`] holds it: each of its parts, where it was worth it.
struct Model {
    parts: Vec<Option<(Mesh, wgpu::Buffer)>>,
}

enum State {
    Asked,
    Made(Model),
}

/// What a model is cut from: its file, and how many corners each of its parts has on the GPU.
struct Ask {
    made: u64,
    path: PathBuf,
    parts: Vec<u32>,
}

type Cut = Vec<Option<Mesh>>;

struct Worker {
    asks: std::sync::mpsc::Sender<Ask>,
    cut: std::sync::mpsc::Receiver<(u64, Cut)>,
}

/// An instance drawn by clusters, and which part of which model ([`crate::resources::GpuModel::made`]) it is.
#[derive(Clone, Copy)]
pub(crate) struct One {
    pub instance: u32,
    pub model: u64,
    pub part: u16,
}

/// What an instance has in the frame's indices: where it begins, how many, and a sum of which.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Laid {
    pub first: u32,
    pub count: u32,
    pub print: u64,
}

/// A cluster as fine.wgsl has it.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    sphere: [f32; 4],
    first: u32,
    to: u32,
    triangles: u32,
    _pad: u32,
}

/// Clusters one after the other in the rows that are of one part, and whether the camera sees by them.
struct Run {
    model: u64,
    part: u16,
    rows: std::ops::Range<u32>,
    seen: bool,
}

struct Passes {
    layout: wgpu::BindGroupLayout,
    lay: wgpu::ComputePipeline,
    hide: wgpu::ComputePipeline,
    cull: wgpu::Buffer,
    runs: wgpu::Buffer,
    rows: wgpu::Buffer,
    /// Stands in where no depth is known.
    none: wgpu::TextureView,
}

pub(crate) struct Fine {
    models: FxHashMap<u64, (State, u64)>,
    frame: u64,
    worker: Option<Worker>,
    passes: Option<Passes>,
    /// The frame's indices, for the draws.
    corners: wgpu::Buffer,
    /// This frame's.
    rows: Vec<Row>,
    runs: Vec<Run>,
    laid: Vec<Laid>,
    triangles: usize,
    most: usize,
}

fn cut(ask: &Ask) -> Cut {
    let Ok(model) = crate::resources::load_model_file(&ask.path) else { return Vec::new() };
    // (Read again, it may be another: changed since.)
    let same = model.parts.len() == ask.parts.len()
        && model.parts.iter().zip(&ask.parts).all(|(p, n)| p.mesh.indices.len() as u32 == *n);
    if !same {
        return Vec::new();
    }
    let whole = |p: &crate::assets::ModelPart| !p.mesh.is_skinned() && p.morph_positions.is_empty();
    model.parts.iter().map(|p| if whole(p) { Mesh::of(&p.mesh, &p.fixed) } else { None }).collect()
}

fn corners(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fine corners"),
        size: bytes.max(256),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDEX,
        mapped_at_creation: false,
    })
}

impl Fine {
    /// Whether this GPU can lay down its own indices.
    pub fn works(gpu: &crate::Gpu) -> bool {
        !cfg!(target_arch = "wasm32")
            && gpu.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
    }

    pub fn new(device: &wgpu::Device) -> Fine {
        let limits = device.limits();
        let most = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) as usize / 12;
        Fine {
            models: FxHashMap::default(),
            frame: 0,
            worker: None,
            passes: None,
            corners: corners(device, 0),
            rows: Vec::new(),
            runs: Vec::new(),
            laid: Vec::new(),
            triangles: 0,
            most: most.min(MOST_TRIANGLES),
        }
    }

    /// A new frame: forgets the last one's lists, and the models nothing has shown for a while.
    pub fn begin(&mut self) {
        self.frame += 1;
        let now = self.frame;
        self.models.retain(|_, (state, seen)| matches!(state, State::Asked) || now - *seen < KEPT);
        self.clear();
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.runs.clear();
        self.laid.clear();
        self.triangles = 0;
    }

    /// Whether part `part` of the model `made`, read from `path`, with so many corners in each of its `parts`, can be
    /// drawn by clusters now. It is cut when first asked for, and `at_once` waits for it.
    pub fn has(
        &mut self,
        device: &wgpu::Device,
        (made, part): (u64, u16),
        file: impl FnOnce() -> (PathBuf, Vec<u32>),
        at_once: bool,
    ) -> bool {
        if !self.models.contains_key(&made) {
            self.models.insert(made, (State::Asked, self.frame));
            let (path, parts) = file();
            if let Err(ask) = self.send(Ask { made, path, parts }) {
                let parts = cut(&ask);
                self.keep(device, made, parts);
            }
        }
        while matches!(self.models[&made].0, State::Asked) {
            let Some(worker) = &self.worker else { break };
            let told = if at_once { worker.cut.recv().ok() } else { worker.cut.try_recv().ok() };
            match told {
                Some((made, parts)) => self.keep(device, made, parts),
                // (Should what cuts them have come to grief, they are drawn as they are.)
                None if at_once => self.keep(device, made, Vec::new()),
                None => break,
            }
        }
        let (state, seen) = self.models.get_mut(&made).unwrap();
        *seen = self.frame;
        matches!(state, State::Made(m) if m.parts.get(part as usize).is_some_and(|p| p.is_some()))
    }

    fn keep(&mut self, device: &wgpu::Device, made: u64, parts: Cut) {
        let upload = |mut mesh: Mesh| {
            use wgpu::util::DeviceExt;
            let contents = std::mem::take(&mut mesh.corners);
            let fits = contents.len() * 4 <= device.limits().max_storage_buffer_binding_size as usize;
            fits.then(|| {
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fine model"),
                    contents: bytemuck::cast_slice(&contents),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                (mesh, buffer)
            })
        };
        let model = Model { parts: parts.into_iter().map(|p| p.and_then(upload)).collect() };
        self.models.insert(made, (State::Made(model), self.frame));
    }

    fn send(&mut self, ask: Ask) -> Result<(), Ask> {
        if self.worker.is_none() {
            let (asks, asked) = std::sync::mpsc::channel::<Ask>();
            let (tell, told) = std::sync::mpsc::channel();
            let run = move || {
                while let Ok(a) = asked.recv() {
                    if tell.send((a.made, cut(&a))).is_err() {
                        break;
                    }
                }
            };
            if std::thread::Builder::new().name("velay fine".into()).spawn(run).is_err() {
                return Err(ask);
            }
            self.worker = Some(Worker { asks, cut: told });
        }
        match &self.worker {
            Some(w) => w.asks.send(ask).map_err(|e| e.0),
            None => Err(ask),
        }
    }

    /// Chooses what is drawn in each of `lists`: things, and what of them the list takes. The answer has one for each
    /// thing of each list, in order.
    pub fn choose(&mut self, lod: &LodView, lists: &[(Vec<(One, Mat4)>, Within<'_>)]) -> &[Laid] {
        let mut lod = *lod;
        loop {
            self.clear();
            // (When even the coarsest are too many, those that there is no room for are left out.)
            let last = lod.allowed > COARSEST;
            let mut picked = Vec::new();
            for (things, within) in lists {
                for (one, world) in things {
                    picked.clear();
                    let part = match self.models.get(&one.model) {
                        Some((State::Made(model), _)) => model.parts[one.part as usize].as_ref(),
                        _ => None,
                    };
                    let Some((mesh, _)) = part else {
                        self.laid.push(Laid::default());
                        continue;
                    };
                    mesh.pick(world, &lod, within, &mut picked);
                    let (row, first) = (self.rows.len() as u32, self.triangles as u32 * 3);
                    let scale = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.truncate().length());
                    let scale = scale[0].max(scale[1]).max(scale[2]);
                    let mut print = rustc_hash::FxHasher::default();
                    for &k in &picked {
                        let c = &mesh.clusters[k as usize];
                        if last && self.triangles + c.triangles as usize > self.most {
                            break;
                        }
                        std::hash::Hasher::write_u32(&mut print, k);
                        self.rows.push(Row {
                            sphere: world.transform_point3(c.center).extend(c.radius * scale).into(),
                            first: c.first,
                            to: self.triangles as u32 * 3,
                            triangles: c.triangles,
                            _pad: 0,
                        });
                        self.triangles += c.triangles as usize;
                    }
                    let (rows, seen) = (row..self.rows.len() as u32, matches!(within, Within::View(_)));
                    let count = self.triangles as u32 * 3 - first;
                    self.laid.push(Laid { first, count, print: std::hash::Hasher::finish(&print) });
                    match self.runs.last_mut() {
                        Some(r) if (r.model, r.part, r.seen) == (one.model, one.part, seen) => r.rows.end = rows.end,
                        _ => self.runs.push(Run { model: one.model, part: one.part, rows, seen }),
                    }
                }
            }
            if self.triangles <= self.most || last {
                break;
            }
            lod.allowed = lod.allowed.max(0.5) * 1.6;
        }
        self.runs.retain(|r| !r.rows.is_empty());
        &self.laid
    }

    /// The indices that [`Laid`] is of.
    pub fn corners(&self) -> &wgpu::Buffer {
        &self.corners
    }

    /// Lays down the frame's indices.
    pub fn lay(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.runs.is_empty() {
            return;
        }
        if self.corners.size() < self.triangles as u64 * 12 {
            let bytes = (self.triangles as u64 * 12).next_power_of_two();
            self.corners = corners(device, bytes.min(self.most as u64 * 12));
        }
        let mut p = self.passes.take().unwrap_or_else(|| Passes::new(device));
        let bytes = std::mem::size_of_val(&self.rows[..]) as u64;
        if p.rows.size() < bytes {
            p.rows = storage(device, bytes.next_power_of_two());
        }
        if p.runs.size() < self.runs.len() as u64 * STRIDE {
            p.runs = uniform(device, (self.runs.len() as u64 * STRIDE).next_power_of_two());
        }
        queue.write_buffer(&p.rows, 0, bytemuck::cast_slice(&self.rows));
        let mut runs = vec![[0u32; STRIDE as usize / 4]; self.runs.len()];
        for (to, r) in runs.iter_mut().zip(&self.runs) {
            to[..2].copy_from_slice(&[r.rows.start, r.rows.len() as u32]);
        }
        queue.write_buffer(&p.runs, 0, bytemuck::cast_slice(&runs));
        let mut pass =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fine"), timestamp_writes: None });
        pass.set_pipeline(&p.lay);
        for (k, r) in self.runs.iter().enumerate() {
            pass.set_bind_group(0, &self.group(device, &p, r, &p.none), &[(k as u64 * STRIDE) as u32]);
            let n = r.rows.len() as u32;
            pass.dispatch_workgroups(n.min(ROW), n.div_ceil(ROW), 1);
        }
        drop(pass);
        self.passes = Some(p);
    }

    /// Takes out what the camera can't see past `depths` (`CullPass::depths`), seen by `view_proj` at `size`.
    pub fn hide(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        depths: &wgpu::TextureView,
        view_proj: [[f32; 4]; 4],
        size: (u32, u32),
    ) {
        let Some(p) = self.passes.as_ref().filter(|_| self.runs.iter().any(|r| r.seen)) else { return };
        let (w, h) = (size.0 as f32, size.1 as f32);
        queue.write_buffer(&p.cull, 0, bytemuck::cast_slice(&view_proj));
        queue.write_buffer(&p.cull, 64, bytemuck::cast_slice(&[w, h, 1.0 / w, 1.0 / h]));
        let mut pass =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fine hide"), timestamp_writes: None });
        pass.set_pipeline(&p.hide);
        for (k, r) in self.runs.iter().enumerate().filter(|(_, r)| r.seen) {
            pass.set_bind_group(0, &self.group(device, p, r, depths), &[(k as u64 * STRIDE) as u32]);
            pass.dispatch_workgroups((r.rows.len() as u32).div_ceil(64), 1, 1);
        }
    }

    fn group(&self, device: &wgpu::Device, p: &Passes, r: &Run, depths: &wgpu::TextureView) -> wgpu::BindGroup {
        let own = match &self.models[&r.model].0 {
            State::Made(m) => &m.parts[r.part as usize].as_ref().expect("a part that was chosen of").1,
            State::Asked => unreachable!("chosen of a model that isn't cut"),
        };
        let run = wgpu::BufferBinding { buffer: &p.runs, offset: 0, size: wgpu::BufferSize::new(16) };
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fine"),
            layout: &p.layout,
            entries: &[
                entry(0, p.cull.as_entire_binding()),
                entry(1, wgpu::BindingResource::Buffer(run)),
                entry(2, p.rows.as_entire_binding()),
                entry(3, self.corners.as_entire_binding()),
                entry(4, own.as_entire_binding()),
                entry(5, wgpu::BindingResource::TextureView(depths)),
            ],
        })
    }
}

fn storage(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fine clusters"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fine runs"),
        size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Passes {
    fn new(device: &wgpu::Device) -> Passes {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer =
            |ty, has_dynamic_offset| wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None };
        let list = |read_only| buffer(wgpu::BufferBindingType::Storage { read_only }, false);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fine"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform, false)),
                entry(1, buffer(wgpu::BufferBindingType::Uniform, true)),
                entry(2, list(true)),
                entry(3, list(false)),
                entry(4, list(true)),
                entry(
                    5,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let source = format!(
            "const MOST_TRIANGLES = {TRIANGLES};\nconst ROW = {ROW}u;\n{}\n{}",
            include_str!("shaders/fine.wgsl"),
            include_str!("shaders/sight.wgsl")
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fine"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fine"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let none = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fine"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Passes {
            lay: pipeline("cs_lay"),
            hide: pipeline("cs_hide"),
            layout,
            cull: uniform(device, 80),
            runs: uniform(device, 16 * STRIDE),
            rows: storage(device, 1 << 16),
            none: none.create_view(&Default::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::mesh::MeshData;

    /// A closed bumpy ball of a metre, its points shared: about `n` by twice `n` squares.
    fn ball(n: u32) -> MeshData {
        let mut m = MeshData::default();
        let mut point = |p: Vec3| {
            let bump = 1.0 + 0.03 * (p.x * 9.0).sin() * (p.y * 7.0).cos() * (p.z * 8.0).sin();
            m.positions.push((p * bump).to_array());
            m.normals.push(p.to_array());
        };
        point(Vec3::Y);
        point(Vec3::NEG_Y);
        let w = n * 2;
        for i in 1..n {
            for j in 0..w {
                let (a, b) = [(i, n), (j, n)].map(|(k, n)| k as f32 / n as f32 * std::f32::consts::PI).into();
                point(Vec3::new(a.sin() * b.sin(), a.cos(), a.sin() * b.cos()));
            }
        }
        let at = |i: u32, j: u32| 2 + (i - 1) * w + j % w;
        for j in 0..w {
            m.indices.extend([0, at(1, j), at(1, j + 1), 1, at(n - 1, j + 1), at(n - 1, j)]);
            for i in 1..n - 1 {
                m.indices.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                m.indices.extend([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        m
    }

    fn lod(eye: Vec3, allowed: f32) -> LodView {
        let view = crate::View::look_at(eye, Vec3::ZERO, 50.0);
        LodView::new(&view, (1280, 720), allowed)
    }

    fn triangles(mesh: &Mesh, picked: &[u32]) -> Vec<[u32; 3]> {
        let of = |k: &u32| {
            let c = &mesh.clusters[*k as usize];
            &mesh.corners[c.first as usize..(c.first + c.triangles * 3) as usize]
        };
        picked.iter().flat_map(|k| of(k).as_chunks::<3>().0.iter().copied()).collect()
    }

    #[test]
    fn finer_and_coarser_clusters_leave_no_gap() {
        let m = ball(120);
        let mesh = Mesh::of(&m, &[]).unwrap();
        let all = Within::Some(&|_, _| true);
        let world = Mat4::from_rotation_y(0.4) * Mat4::from_scale(Vec3::new(1.0, 1.4, 1.0));
        let mut before = usize::MAX;
        // (Near enough for one side to want to be finer than the other.)
        for allowed in [0.0, 0.5, 2.0, 8.0, 40.0] {
            let mut picked = Vec::new();
            mesh.pick(&world, &lod(Vec3::new(0.0, 0.0, 3.4), allowed), &all, &mut picked);
            let found = triangles(&mesh, &picked);
            let mut edges = FxHashMap::<(u32, u32), i32>::default();
            for [a, b, c] in &found {
                for (a, b) in [(a, b), (b, c), (c, a)] {
                    *edges.entry((*a.min(b), *a.max(b))).or_default() += if a < b { 1 } else { -1 };
                }
            }
            assert!(edges.values().all(|n| *n == 0), "{allowed}: an edge with a triangle on one side alone");
            assert!(found.len() < before, "{allowed}: {} triangles, and {before} before", found.len());
            before = found.len();
            if allowed == 0.0 {
                let sorted = |mut t: Vec<[u32; 3]>| {
                    t.iter_mut().for_each(|t| t.sort_unstable());
                    t.sort_unstable();
                    t
                };
                assert!(sorted(found) == sorted(m.indices.as_chunks::<3>().0.to_vec()), "not the full surface");
            }
        }
        assert!(before < 3000, "{before}");
    }

    #[test]
    fn what_is_turned_away_or_out_of_view_is_left_out() {
        let m = ball(120);
        let mesh = Mesh::of(&m, &[]).unwrap();
        let world = Mat4::from_translation(Vec3::new(0.3, 0.0, 0.0)) * Mat4::from_scale(Vec3::new(1.0, 0.6, 1.0));
        for ortho in [0.0, 1.2] {
            let view =
                crate::View { ortho_height: ortho, ..crate::View::look_at(Vec3::new(0.4, 0.5, 2.0), Vec3::ZERO, 50.0) };
            let lod = LodView::new(&view, (800, 800), 0.0);
            let vp = view.proj_matrix(1.0) * view.view_matrix();
            let planes = crate::shadow::frustum_planes(vp);
            let mut picked = Vec::new();
            mesh.pick(&world, &lod, &Within::View(&planes), &mut picked);
            let kept: rustc_hash::FxHashSet<[u32; 3]> = triangles(&mesh, &picked).into_iter().collect();
            let mut all = Vec::new();
            mesh.pick(&world, &lod, &Within::Some(&|_, _| true), &mut all);
            let (mut shown, mut lost) = (0, 0);
            for t in triangles(&mesh, &all) {
                let p = t.map(|i| vp * world * Vec3::from_array(m.positions[i as usize]).extend(1.0));
                let q = p.map(|p| p.truncate() / p.w);
                let inside = q.iter().any(|q| q.x.abs() < 1.0 && q.y.abs() < 1.0);
                let facing = (q[1] - q[0]).truncate().perp_dot((q[2] - q[0]).truncate()) > 1e-7;
                if inside && facing {
                    shown += 1;
                    lost += !kept.contains(&t) as u32;
                }
            }
            assert!(shown > 1000 && lost == 0, "{lost} of {shown} that show aren't there");
            assert!(kept.len() < m.indices.len() / 3 * 3 / 4, "{} of {}", kept.len(), m.indices.len() / 3);
        }
    }
}
