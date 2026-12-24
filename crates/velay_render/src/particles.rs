//! Soft particles ([`ParticleEmitter`]): dust, smoke, spray, sparks.
//!
//! Each emitter is one instanced draw of camera-facing cards over the lit, resolved frame, after
//! contact shadows and before bloom and tone mapping, so dust takes the frame's exposure and
//! glow but is not multisampled (blending large cards four times over is the cost to avoid).
//! The cards read the main pass's depth to hide behind nearer surfaces and to fade where they
//! meet one. Nothing is kept per particle: the shader places each from its slot number and the
//! emitter, whose `age` is the cloud's clock.
//!
//! Under a camera with a depth of field, a particle behind the lens's subject is spread into a
//! disc as wide as the blur at its own distance, and dimmed so it gives the same light: a far
//! spark becomes a soft round of light, as a far lamp does (`dof.rs`).
//!
//! A [`Trail`]'s ribbon is drawn among them, by the same shader: its corners are worked out here.

use crate::decals::triangles_of;
use crate::flight::{Flight, KEYS, PULLS, SOLIDS, STEPS};
use crate::resources::Resources;
use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use rustc_hash::FxHashMap;
use std::sync::Arc;
use velay_core::{
    EmitShape, EmitVelocity, EntityId, MeshGeometry, MeshRenderer, MeshSource, ParticleBlend, ParticleEmitter,
    Primitive, Trail, World,
};

/// Emitters and trails drawn in one frame; any more are left out, farthest first.
pub(crate) const MAX_EMITTERS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmitterUniform {
    model: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_pos: [f32; 4],
    proj: [f32; 4],
    shape: [f32; 4],
    velocity: [f32; 4],
    direction: [f32; 4],
    gravity: [f32; 4],
    wind: [f32; 4],
    size: [f32; 4],
    color: [f32; 4],
    color_end: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient: [f32; 4],
    fog: [f32; 4],
    extra: [f32; 4],
    water: [f32; 4],
    water2: [f32; 4],
    sheet: [f32; 4],
    turns: [f32; 4],
    swirl: [f32; 4],
    landing: [f32; 4],
    split: [f32; 4],
    split2: [f32; 4],
    up: [f32; 4],
    pulls: [[f32; 4]; PULLS * 2],
    keys: [[f32; 4]; KEYS * 2],
}

/// A corner of a trail's ribbon: where it is, with how far across it is (-1 to 1), and its colour.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Corner {
    place: [f32; 4],
    color: [f32; 4],
}

/// An emitter to draw: where it is, and what it needs that isn't in it.
pub(crate) struct Cloud {
    pub model: Mat4,
    pub p: ParticleEmitter,
    /// The picture its particles show.
    pub picture: Option<wgpu::TextureView>,
    /// What they come off (`ParticleEmitter::surface_of`).
    pub surface: Option<Surface>,
}

/// A thing particles are born on.
#[derive(Clone)]
pub(crate) struct Surface {
    pub model: Mat4,
    /// Places on it and their normals ([`Births::on`]).
    pub births: Arc<Vec<[f32; 4]>>,
}

/// The places on meshes that particles are born at, kept while the meshes stay the same.
#[derive(Default)]
pub(crate) struct Births {
    kept: FxHashMap<EntityId, Kept>,
}

struct Kept {
    is: MeshIs,
    births: Arc<Vec<[f32; 4]>>,
    asked: bool,
}

/// What tells one mesh of an entity from the next.
#[derive(PartialEq)]
enum MeshIs {
    Shape(Primitive),
    /// Where the file's lies in memory: another place, another mesh.
    File(String, usize),
    /// `MeshGeometry::version`.
    Built(u64),
}

impl Births {
    /// Those on the entity emitter `p` names, if there is one with a mesh. It stands at `place`.
    pub fn of(
        &mut self,
        world: &World,
        p: &ParticleEmitter,
        res: &Resources,
        place: impl FnOnce(EntityId) -> Mat4,
    ) -> Option<Surface> {
        if p.surface_of.is_empty() {
            return None;
        }
        let e = world.find(&p.surface_of)?;
        let built = world.view::<MeshGeometry>().get(e).map(|g| MeshIs::Built(g.version));
        let mut read = None;
        let is = built.or_else(|| match world.view::<MeshRenderer>().get(e)?.mesh.clone() {
            MeshSource::Primitive(p) => Some(MeshIs::Shape(p)),
            MeshSource::Asset { asset } => {
                read = triangles_of(world, e, res);
                Some(MeshIs::File(asset, Arc::as_ptr(read.as_ref()?) as usize))
            }
        })?;
        let model = place(e);
        if let Some(k) = self.kept.get_mut(&e).filter(|k| k.is == is) {
            k.asked = true;
            return Some(Surface { model, births: k.births.clone() });
        }
        let births = Arc::new(crate::flight::births(&*read.or_else(|| triangles_of(world, e, res))?, 1024));
        self.kept.insert(e, Kept { is, births: births.clone(), asked: true });
        Some(Surface { model, births })
    }

    /// Lets go of what nothing asked for since the last time.
    pub fn sweep(&mut self) {
        self.kept.retain(|_, k| std::mem::take(&mut k.asked));
    }
}

/// Where each particle of a `ParticleEmitter::solid` stands in the world, by its slot: all zeros for one that isn't there.
pub(crate) fn solids(p: &ParticleEmitter, model: Mat4, surface: Option<&Surface>) -> Vec<Mat4> {
    if !p.visible || p.intensity <= 0.0 || p.lifetime <= 0.0 {
        return Vec::new();
    }
    let births = surface.map_or(&[][..], |s| &s.births[..]);
    let flight = Flight {
        p,
        model: surface.filter(|_| !births.is_empty()).map_or(model, |s| s.model),
        births,
        pulls: &pulls_of(p, &model),
        up: model.transform_vector3(Vec3::Y).normalize_or(Vec3::Y),
    };
    (0..p.max.min(SOLIDS)).map(|i| flight.stands(i).unwrap_or(Mat4::ZERO)).collect()
}

/// An emitter's pulls in the world's space, as `Flight::pulls` and the shader have them.
pub(crate) fn pulls_of(p: &ParticleEmitter, model: &Mat4) -> Vec<([f32; 4], [f32; 4])> {
    (p.pulls.iter().take(PULLS))
        .map(|q| {
            let at = model.transform_point3(Vec3::from_array(q.at));
            (at.extend(q.strength).into(), [q.whirl, 0.0, 0.0, q.reach.max(0.0)])
        })
        .collect()
}

/// One draw: its slot in the uniforms, and what it draws.
enum Draw {
    Cards { slot: u32, count: u32, picture: Option<wgpu::BindGroup> },
    Ribbon { slot: u32, corners: std::ops::Range<u32> },
}

/// The corners of trail `t`'s ribbon as a strip, seen from `eye`, or nothing where there is none.
fn ribbon(t: &Trail, eye: Vec3, into: &mut Vec<Corner>) {
    let n = t.points.len();
    if n < 2 || t.seconds <= 0.0 {
        return;
    }
    let sheet = t.edge != [0.0; 3];
    let at = |i: usize, k: usize| Vec3::new(t.points[i][k], t.points[i][k + 1], t.points[i][k + 2]);
    // A smooth line through the points, and how old each bit of it is.
    let curve = |i: usize, f: f32, k: usize| {
        let (a, b, c, d) = (at(i.saturating_sub(1), k), at(i, k), at((i + 1).min(n - 1), k), at((i + 2).min(n - 1), k));
        b + ((c - a) * f + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (f * f) + (b * 3.0 - a - c * 3.0 + d) * (f * f * f))
            * 0.5
    };
    let (color, end) = (Vec4::from(t.color), Vec4::from(t.color_end));
    let cuts = if n > 64 { 2 } else { 6 };
    let mut side = Vec3::ZERO;
    let steps = (n - 1) * cuts;
    for s in 0..=steps {
        let (i, f) = ((s / cuts).min(n - 2), if s == steps { 1.0 } else { (s % cuts) as f32 / cuts as f32 });
        let u = ((t.points[i][6] * (1.0 - f) + t.points[i + 1][6] * f) / t.seconds).clamp(0.0, 1.0);
        let here = curve(i, f, 0);
        let color = color.lerp(end, u).to_array();
        let (a, b) = if sheet {
            (here, curve(i, f, 3))
        } else {
            let along = curve(i, (f + 0.05).min(1.0), 0) - curve(i, (f - 0.05).max(0.0), 0);
            let across = along.cross(eye - here).normalize_or(side);
            // (Never turned over where the line doubles back.)
            side = if across.dot(side) < 0.0 { -across } else { across };
            let half = side * (t.width[0] + (t.width[1] - t.width[0]) * u) * 0.5;
            (here - half, here + half)
        };
        into.push(Corner { place: a.extend(-1.0).into(), color });
        into.push(Corner { place: b.extend(1.0).into(), color });
    }
}

/// The uniform's size rounded up to the alignment dynamic offsets need.
const STRIDE: u64 = (std::mem::size_of::<EmitterUniform>() as u64).div_ceil(256) * 256;

/// What every emitter in a frame shares: the camera and the light.
pub(crate) struct ParticleFrame {
    pub view_proj: Mat4,
    pub eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// The near plane; negative (minus the near plane) for an orthographic view, whose depth
    /// buffer is linear between near and far.
    pub near: f32,
    pub far: f32,
    /// The way the sun's light travels, and its colour times intensity (zero without a sun).
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    /// Sky light on a particle, already scaled by the ambient intensity.
    pub ambient: Vec3,
    pub fog_color: Vec3,
    pub fog_density: f32,
    /// The height the fog lies up to, and the metres it thins over (`Environment::fog_falloff`).
    pub mist: [f32; 2],
    /// The camera's depth of field: how far in front of the camera its blur begins (metres), and
    /// how wide a disc a point is spread into for every metre beyond that (metres). Zeros: no lens.
    pub lens: [f32; 2],
}

pub(crate) struct Particles {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    ribbons: wgpu::RenderPipeline,
    picture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Stands in where there is no picture.
    plain: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    depth: Option<wgpu::TextureView>,
    births: wgpu::Buffer,
    corners: wgpu::Buffer,
    /// This frame's draws, farthest first.
    draws: Vec<Draw>,
    staging: Vec<u8>,
}

impl Particles {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> Particles {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<EmitterUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    // The vertex stage reads it too, for how much of a blurred particle shows.
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let picture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle picture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles"),
            // The scene's depth is a multisampled texture unless edges are drawn with one sample.
            source: wgpu::ShaderSource::Wgsl(if multisampled {
                include_str!("shaders/particles.wgsl").into()
            } else {
                include_str!("shaders/particles.wgsl")
                    .replace("texture_depth_multisampled_2d", "texture_depth_2d")
                    .into()
            }),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles"),
            bind_group_layouts: &[Some(&layout), Some(&picture_layout)],
            immediate_size: 0,
        });
        let corner = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Corner>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
        };
        let made = |entry, buffers| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particles"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                // The depth is read in the shader: this pass draws on the resolved frame, which has none.
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let (pipeline, ribbons) = (made("vs_main", &[]), made("vs_ribbon", &[Some(corner)]));
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles"),
            size: STRIDE * MAX_EMITTERS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("particle picture"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let blank = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("no particle picture"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let plain = picture_group(device, &picture_layout, &blank.create_view(&Default::default()), &sampler);
        Particles {
            layout,
            pipeline,
            ribbons,
            picture_layout,
            sampler,
            plain,
            uniforms,
            bind_group: None,
            depth: None,
            births: buffer(device, wgpu::BufferUsages::STORAGE, 32),
            corners: buffer(device, wgpu::BufferUsages::VERTEX, 32),
            draws: Vec::new(),
            staging: Vec::new(),
        }
    }

    /// Binds the frame's depth (after the targets are made or resized).
    pub fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::TextureView) {
        self.depth = Some(depth.clone());
        self.bind(device);
    }

    fn bind(&mut self, device: &wgpu::Device) {
        let Some(depth) = &self.depth else { return };
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<EmitterUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: self.births.as_entire_binding() },
            ],
        }));
    }

    /// Readies this frame's emitters and trails (each trail with its place) and returns how many particle
    /// cards and ribbons will be drawn. Zero means the pass, and keeping the depth for it, can be skipped.
    pub fn prepare(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        f: &ParticleFrame,
        emitters: &[Cloud],
        trails: &[(Vec3, Trail)],
    ) -> u32 {
        self.draws.clear();
        self.staging.clear();
        // Farthest first: clouds blend over the ones behind them.
        let mut order: Vec<(f32, usize)> = emitters
            .iter()
            .enumerate()
            .filter(|(_, c)| c.p.visible && c.p.max > 0 && c.p.intensity > 0.0 && c.p.lifetime > 0.0)
            .map(|(i, c)| (c.model.w_axis.truncate().distance_squared(f.eye), i))
            // (The trails are numbered on from the emitters.)
            .chain(trails.iter().enumerate().map(|(i, t)| (t.0.distance_squared(f.eye), emitters.len() + i)))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if order.len() > MAX_EMITTERS {
            order.drain(..order.len() - MAX_EMITTERS);
        }
        let mut total = 0;
        let (mut corners, mut births): (Vec<Corner>, Vec<[f32; 4]>) = (Vec::new(), Vec::new());
        for (slot, &(_, i)) in order.iter().enumerate() {
            let slot = slot as u32;
            let Some(cloud) = emitters.get(i) else {
                let t = &trails[i - emitters.len()].1;
                let from = corners.len() as u32;
                ribbon(t, f.eye, &mut corners);
                let mut u = EmitterUniform::zeroed();
                u.view_proj = f.view_proj.to_cols_array_2d();
                (u.cam_right, u.cam_up) = (f.right.extend(0.0).into(), f.up.extend(0.0).into());
                (u.cam_pos, u.proj) = (f.eye.extend(0.0).into(), [f.near, f.far, 0.05, 1.0]);
                u.size[3] = if t.lit { 1.0 } else { 0.0 };
                u.sun_dir = f.sun_dir.extend(if t.glows { 1.0 } else { 0.0 }).into();
                (u.sun_color, u.ambient) = (f.sun_color.extend(0.0).into(), f.ambient.extend(0.0).into());
                u.fog = f.fog_color.extend(f.fog_density.max(0.0)).into();
                u.water2 = [0.0, 0.0, f.mist[0], f.mist[1]];
                self.stage(&u);
                self.draws.push(Draw::Ribbon { slot, corners: from..corners.len() as u32 });
                total += 1;
                continue;
            };
            let p = &cloud.p;
            let first_birth = births.len() as f32;
            let on = cloud.surface.as_ref().filter(|s| !s.births.is_empty());
            if let Some(s) = on {
                births.extend_from_slice(&s.births);
            }
            let model = on.map_or(&cloud.model, |s| &s.model);
            let (mut pulls, mut keys) = ([[0.0; 4]; PULLS * 2], [[0.0; 4]; KEYS * 2]);
            for (i, (a, b)) in pulls_of(p, &cloud.model).into_iter().enumerate() {
                (pulls[i * 2], pulls[i * 2 + 1]) = (a, b);
            }
            for (i, k) in p.over_life.iter().take(KEYS).enumerate() {
                (keys[i * 2], keys[i * 2 + 1]) = ([k.at, k.size, 0.0, 0.0], k.color);
            }
            let flown = p.swirl.is_some() || !p.pulls.is_empty() || p.floor.is_some() || p.split.is_some();
            let picture = cloud.picture.as_ref();
            let sheet = p.picture.clone().unwrap_or_default();
            let split = p.split.filter(|s| s.into > 1);
            let count = p.max.min(ParticleEmitter::MAX);
            let age = p.age;
            let radial = p.velocity == EmitVelocity::Radial && on.is_none();
            let u = EmitterUniform {
                model: model.to_cols_array_2d(),
                view_proj: f.view_proj.to_cols_array_2d(),
                cam_right: f.right.extend(age).into(),
                cam_up: f.up.extend(p.lifetime).into(),
                cam_pos: f.eye.extend(p.lifetime_jitter).into(),
                proj: [f.near, f.far, p.soft.max(1e-3), p.intensity.clamp(0.0, 1.0)],
                shape: [
                    match p.shape {
                        EmitShape::Point => 0.0,
                        EmitShape::Disc => 1.0,
                        EmitShape::Ring => 2.0,
                        EmitShape::Line => 3.0,
                    },
                    p.inner_radius.max(0.0),
                    p.radius.max(0.0),
                    if p.burst { 1.0 } else { 0.0 },
                ],
                velocity: [
                    if radial { 1.0 } else { 0.0 },
                    p.speed[0],
                    p.speed[1],
                    p.spread_deg.clamp(0.0, 180.0).to_radians(),
                ],
                // w: how many seconds of its motion each particle is stretched over (0: round).
                direction: if radial {
                    [p.lift[0], p.lift[1], 0.0, p.stretch.max(0.0)]
                } else {
                    [p.direction[0], p.direction[1], p.direction[2], p.stretch.max(0.0)]
                },
                gravity: [p.gravity[0], p.gravity[1], p.gravity[2], p.drag.max(0.0)],
                wind: [p.wind[0], p.wind[1], p.wind[2], (p.seed % 65_536) as f32],
                size: [p.size[0], p.size[1], count as f32, if p.lit { 1.0 } else { 0.0 }],
                color: p.color,
                color_end: p.color_end,
                sun_dir: f.sun_dir.extend(if p.blend == ParticleBlend::Additive { 1.0 } else { 0.0 }).into(),
                sun_color: f.sun_color.extend(f.lens[0]).into(),
                ambient: f.ambient.extend(f.lens[1]).into(),
                fog: f.fog_color.extend(f.fog_density.max(0.0)).into(),
                extra: [
                    if on.is_some() { 0.0 } else { p.jets.min(count) as f32 },
                    p.fade[0].clamp(0.0, 1.0),
                    p.fade[1].clamp(0.0, 1.0),
                    0.0,
                ],
                water: match &p.water {
                    Some(w) => [
                        w.nozzle.max(1e-4) * w.scale.max(1e-4),
                        w.surface.unwrap_or(0.0),
                        w.splash.clamp(0.0, 1.0),
                        w.scale.max(1e-4),
                    ],
                    None => [0.0; 4],
                },
                water2: match &p.water {
                    Some(w) => [
                        if w.laminar { 1.0 } else { 0.0 },
                        if w.surface.is_some() { 1.0 } else { 0.0 },
                        f.mist[0],
                        f.mist[1],
                    ],
                    None => [0.0, 0.0, f.mist[0], f.mist[1]],
                },
                sheet: [
                    sheet.across.clamp(1, 64) as f32,
                    sheet.down.clamp(1, 64) as f32,
                    sheet.frames_per_second.max(0.0),
                    if sheet.any_frame { 1.0 } else { 0.0 },
                ],
                turns: [
                    p.spin_deg.map_or(-1.0, |s| s.abs().to_radians()),
                    if picture.is_some() { 1.0 } else { 0.0 },
                    on.map_or(0.0, |s| (s.births.len() / 2) as f32),
                    first_birth,
                ],
                swirl: p.swirl.map_or([0.0; 4], |s| [s.speed, 1.0 / s.size.max(1e-3), s.change, 0.0]),
                landing: p
                    .floor
                    .map_or([0.0; 4], |l| [l.height, l.bounce.clamp(0.0, 1.0), l.grip.clamp(0.0, 1.0), 1.0]),
                split: split.map_or([1e9, 1.0, 1.0, 1.0], |s| {
                    let step = (s.at.clamp(0.0, 1.0) * STEPS).round();
                    [step, s.into.min(count) as f32, s.keep.clamp(0.0, 1.0), s.size.max(0.0)]
                }),
                split2: [
                    split.map_or(0.0, |s| s.speed[0]),
                    split.map_or(0.0, |s| s.speed[1]),
                    if flown { 1.0 } else { 0.0 },
                    p.over_life.len().min(KEYS) as f32,
                ],
                up: cloud.model.transform_vector3(Vec3::Y).normalize_or(Vec3::Y).extend(0.0).into(),
                pulls,
                keys,
            };
            let u =
                EmitterUniform { swirl: [u.swirl[0], u.swirl[1], u.swirl[2], p.pulls.len().min(PULLS) as f32], ..u };
            self.stage(&u);
            let picture = picture.map(|v| picture_group(device, &self.picture_layout, v, &self.sampler));
            self.draws.push(Draw::Cards { slot, count, picture });
            total += count;
        }
        if !self.staging.is_empty() {
            queue.write_buffer(&self.uniforms, 0, &self.staging);
        }
        if !corners.is_empty() {
            let bytes = std::mem::size_of_val(&corners[..]) as u64;
            if self.corners.size() < bytes {
                self.corners = buffer(device, wgpu::BufferUsages::VERTEX, bytes.next_power_of_two());
            }
            queue.write_buffer(&self.corners, 0, bytemuck::cast_slice(&corners));
        }
        if !births.is_empty() {
            let bytes = std::mem::size_of_val(&births[..]) as u64;
            if self.births.size() < bytes {
                self.births = buffer(device, wgpu::BufferUsages::STORAGE, bytes.next_power_of_two());
                self.bind(device);
            }
            queue.write_buffer(&self.births, 0, bytemuck::cast_slice(&births));
        }
        total
    }

    /// Puts `u` in the next slot.
    fn stage(&mut self, u: &EmitterUniform) {
        self.staging.extend_from_slice(bytemuck::bytes_of(u));
        self.staging.resize(self.staging.len().next_multiple_of(STRIDE as usize), 0);
    }

    /// Lays the lens's blur over `hdr` if it was left for this pass, then draws the frame's ground
    /// mist, if it has any, its smoke, and then the emitters readied by
    /// [`Particles::prepare`] over `hdr`.
    pub fn draw(
        &self,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        blurred: Option<&crate::dof::Dof>,
        mist: Option<&crate::mist::MistPass>,
        gas: Option<(&crate::gas::GasPass, wgpu::BindGroup)>,
        timer: &GpuTimer,
    ) {
        let bg = self.bind_group.as_ref().filter(|_| !self.draws.is_empty());
        if bg.is_none() && mist.is_none() && blurred.is_none() && gas.is_none() {
            return;
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("particles"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass("particles"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(d) = blurred {
            d.lay(&mut pass);
        }
        if let Some(m) = mist {
            m.lay(&mut pass);
        }
        if let Some((g, group)) = &gas {
            g.lay(&mut pass, group);
        }
        let Some(bg) = bg else { return };
        for draw in &self.draws {
            let (Draw::Cards { slot, .. } | Draw::Ribbon { slot, .. }) = draw;
            match draw {
                Draw::Cards { count, picture, .. } => {
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, bg, &[(*slot as u64 * STRIDE) as u32]);
                    pass.set_bind_group(1, picture.as_ref().unwrap_or(&self.plain), &[]);
                    pass.draw(0..4, 0..*count);
                }
                Draw::Ribbon { corners, .. } => {
                    pass.set_pipeline(&self.ribbons);
                    pass.set_bind_group(0, bg, &[(*slot as u64 * STRIDE) as u32]);
                    pass.set_bind_group(1, &self.plain, &[]);
                    pass.set_vertex_buffer(0, self.corners.slice(..));
                    pass.draw(corners.clone(), 0..1);
                }
            }
        }
    }
}

fn buffer(device: &wgpu::Device, usage: wgpu::BufferUsages, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("particles"),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn picture_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("particle picture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}
