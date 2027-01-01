//! How everything on the screen moved since the last frame, and what that is good for: frames laid
//! over each other for smooth edges and finer detail (`Environment::temporal`), and the blur of
//! what moves (`Environment::motion_blur`). With neither asked for, nothing here is made or run.

use crate::resources::{SkinVertex, Vertex};
use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use rustc_hash::FxHashMap;

const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The furthest a pixel is blurred to each side, as a share of the picture's height.
const LONGEST_BLUR: f32 = 1.0 / 27.0;
/// How many places within a pixel frames are taken from before they come round again.
const PLACES: u32 = 16;
/// [`Motion::was_index`] of an instance the last frame didn't have.
const NEW: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MotionUniform {
    view_proj: [[f32; 4]; 4],
    now: [[f32; 4]; 4],
    was: [[f32; 4]; 4],
    inv_now: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: [f32; 4],
    jitter: [f32; 4],
    lens: [f32; 4],
    blur: [f32; 4],
}

/// The camera a frame was drawn from, kept for the next.
#[derive(Clone, Copy)]
struct Seen {
    /// Without the nudge within a pixel.
    view_proj: Mat4,
    eye: Vec3,
    forward: Vec3,
    /// The world's clock, in seconds.
    at: f64,
}

/// A frame as the ones after it compare themselves with it.
#[derive(Default)]
struct Kept {
    /// `None`: there is no such frame.
    seen: Option<Seen>,
    /// Its instances and bones.
    buffers: [Option<wgpu::Buffer>; 2],
    bytes: [Vec<u8>; 2],
    /// Each entity's first instance, and how many followed it.
    slots: FxHashMap<u32, (u32, u32)>,
    /// What bends each instance ([`Frame::bent_by`]).
    bent_by: Vec<u32>,
    /// Which of its entity's each is ([`Frame::nth`]).
    nth: Vec<u32>,
}

/// What a frame asks of its motion.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Asked {
    /// Lay frames over each other, keeping this share of the ones before (`Temporal::keep`).
    pub keep: Option<f32>,
    /// `Environment::motion_blur`; 0 is off.
    pub blur: f32,
}

impl Asked {
    pub fn any(&self) -> bool {
        self.keep.is_some() || self.blur > 0.0
    }
}

/// This frame's camera and lens, for [`Motion::run`].
pub(crate) struct Frame<'a> {
    pub jittered: Mat4,
    pub view_proj: Mat4,
    pub eye: Vec3,
    pub forward: Vec3,
    pub at: f64,
    /// Below 0 for a view without perspective.
    pub near: f32,
    pub far: f32,
    pub exposure: f32,
    pub color: &'a wgpu::TextureView,
    /// The buffers the scene is drawn from: instances, draw list, bones and blend shapes.
    pub buffers: [&'a wgpu::Buffer; 4],
    /// This frame's instances and bones, as those buffers hold them.
    pub bytes: [&'a [u8]; 2],
    /// Whose each instance is. An entity's follow one another.
    pub entities: &'a [u32],
    /// Which of its entity's instances each is, rising; one that is left out this frame leaves a gap, so
    /// that the others are still known by theirs.
    pub nth: &'a [u32],
    /// For an instance that bones or blend shapes bend, its model plus one; 0 for a rigid one.
    pub bent_by: &'a [u32],
    /// How long a tick of the world is, where this is a capture: one drawn some ticks after the
    /// last is blurred by one tick's worth of what moved, as a player would see it.
    pub tick: Option<f32>,
}

struct Sized {
    /// The scene's size, and the finished picture's.
    size: (u32, u32),
    out: (u32, u32),
    /// A tile's side in the scene's pixels.
    tile: u32,
    motion: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// The frames so far, one read as the other is written.
    history: [wgpu::Texture; 2],
    tiles: [wgpu::TextureView; 2],
    resolved: wgpu::Texture,
}

/// A capture draws one picture several times from places within a pixel: which this is, of how many.
type Sub = Option<(u32, u32)>;

pub(crate) struct Motion {
    scene_layout: wgpu::BindGroupLayout,
    layout: wgpu::BindGroupLayout,
    /// Whole then cut, still then skinned; then the sky.
    drawn: [wgpu::RenderPipeline; 4],
    far: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
    tile: wgpu::RenderPipeline,
    around: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// The last frame, and the one that its motion was found from.
    latest: Kept,
    before: Kept,
    /// Where this frame's instances stood in `before`.
    was_index: Option<wgpu::Buffer>,
    index: Vec<u32>,
    /// `before` can be compared with this frame.
    follows: bool,
    /// This frame is the last one over again, drawn between two ticks of the world.
    again: bool,
    /// How much of what moved since `before` is blurred: 0 where no time passed.
    share: f32,
    /// The last frame shares nothing with this one: the history starts again.
    fresh: bool,
    /// Frames drawn since anything changed.
    settled: u32,
    count: u32,
    flip: usize,
    sub: Sub,
    sized: Option<Sized>,
}

/// Halton's sequence: places that fill a pixel evenly however many are taken.
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// common.wgsl's skinning and blend shapes again, reading the last frame's bones.
fn before(common: &str) -> String {
    let start = common.find("fn skin_matrix").expect("common.wgsl skins");
    let (skin, rest) = common[start..].split_once("struct Morphed {").expect("common.wgsl morphs");
    let morphs = &rest[rest.find("fn apply_morphs").expect("common.wgsl morphs")..];
    format!("{skin}\n{morphs}")
        .replace("fn ", "fn was_")
        .replace(" joints[", " was_joints[")
        .replace("(joints[", "(was_joints[")
}

/// How scene.wgsl reads the maps of a finer material, for its cut-outs to leave out the same pixels.
fn laid() -> &'static str {
    let scene = include_str!("shaders/scene.wgsl");
    let from = scene.find("struct Laid {").expect("scene.wgsl lays maps");
    let to = scene.find("// The relief's height").expect("scene.wgsl reads relief");
    &scene[from..to]
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    if !format.is_depth_stencil_format() {
        usage |= wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    }
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

impl Motion {
    pub fn new(
        device: &wgpu::Device,
        material: &wgpu::BindGroupLayout,
        hdr: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
    ) -> Motion {
        let common = include_str!("shaders/common.wgsl");
        let module = |label, source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let scene = module(
            "motion",
            format!("{common}\n{}\n{}\n{}", before(common), laid(), include_str!("shaders/motion.wgsl")),
        );
        let after = module("temporal", include_str!("shaders/temporal.wgsl").into());
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let (v, f) = (wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::FRAGMENT);
        let storage = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("motion"),
            entries: &[
                entry(0, v | f, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, v | f, storage),
                entry(2, v, storage),
                entry(3, v | f, storage),
                entry(6, v, storage),
                entry(7, v, storage),
                entry(8, v, storage),
                entry(9, v, storage),
            ],
        });
        let image = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let float = image(wgpu::TextureSampleType::Float { filterable: true });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("temporal"),
            entries: &[
                entry(0, f, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, f, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(2, f, float),
                entry(3, f, float),
                entry(4, f, float),
                entry(5, f, image(wgpu::TextureSampleType::Depth)),
            ],
        });
        let vertices = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &Vertex::ATTRIBUTES,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<SkinVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4],
            }),
        ];
        let pipeline = |module: &wgpu::ShaderModule,
                        groups: &[Option<&wgpu::BindGroupLayout>],
                        (vs, fs): (&str, &str),
                        buffers: usize,
                        format,
                        depth_compare: Option<wgpu::CompareFunction>| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(fs),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    buffers: &vertices[..buffers],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: (buffers > 0).then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: depth_compare.map(|c| wgpu::DepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(c),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets: &[Some(format)],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let less = Some(wgpu::CompareFunction::Less);
        let moving = |vs, fs, buffers| {
            pipeline(&scene, &[Some(&scene_layout), Some(material)], (vs, fs), buffers, MOTION_FORMAT.into(), less)
        };
        let flat = |fs, format: wgpu::TextureFormat| {
            pipeline(&after, &[Some(&layout)], ("vs_main", fs), 0, format.into(), None)
        };
        let uniform = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Motion {
            drawn: [
                moving("vs_motion", "fs_motion", 1),
                moving("vs_motion_skinned", "fs_motion", 2),
                moving("vs_motion", "fs_motion_cut", 1),
                moving("vs_motion_skinned", "fs_motion_cut", 2),
            ],
            far: pipeline(
                &scene,
                // (No material: a world of sky alone has none to bind.)
                &[Some(&scene_layout)],
                ("vs_far", "fs_far"),
                0,
                MOTION_FORMAT.into(),
                Some(wgpu::CompareFunction::LessEqual),
            ),
            resolve: flat("fs_resolve", hdr),
            tile: flat("fs_tile", MOTION_FORMAT),
            around: flat("fs_around", MOTION_FORMAT),
            blur: flat("fs_blur", hdr),
            uniform: uniform("motion", std::mem::size_of::<MotionUniform>() as u64),
            params: uniform("temporal", std::mem::size_of::<Params>() as u64),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("temporal"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            scene_layout,
            layout,
            latest: Kept::default(),
            before: Kept::default(),
            was_index: None,
            index: Vec::new(),
            follows: false,
            again: false,
            share: 0.0,
            fresh: true,
            settled: 0,
            count: 0,
            flip: 0,
            sub: None,
            sized: None,
        }
    }

    /// Makes the images for a scene of `size` finished at `out`. Returns the finished picture,
    /// which the tone mapping is to read in the scene's place.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        out: (u32, u32),
        hdr: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
    ) -> wgpu::TextureView {
        let tile = ((size.1 as f32 * LONGEST_BLUR).ceil() as u32).max(1);
        let tiles = (size.0.div_ceil(tile), size.1.div_ceil(tile));
        let make = |label, size, format| texture(device, label, size, format);
        let resolved = make("resolved", out, hdr);
        let finished = view(&resolved);
        // Frames laid over each other are of the finished size: a scene drawn a little smaller or larger
        // (`Environment::frame_ms`) goes on from them.
        let kept = self.sized.take().filter(|s| s.out == out && s.history[0].format() == hdr);
        self.fresh |= kept.is_none();
        self.sized = Some(Sized {
            size,
            out,
            tile,
            motion: view(&make("motion", size, MOTION_FORMAT)),
            depth: view(&make("motion depth", size, depth)),
            history: kept.map_or_else(|| [0, 1].map(|_| make("history", out, hdr)), |s| s.history),
            tiles: [
                view(&make("motion tiles", tiles, MOTION_FORMAT)),
                view(&make("motion tiles", tiles, MOTION_FORMAT)),
            ],
            resolved,
        });
        finished
    }

    /// Lets go of the images, several the size of the picture: nothing asks for motion now.
    pub fn release(&mut self) {
        self.sized = None;
        self.cut();
    }

    /// Forgets the frames so far: the next stands alone.
    pub fn forget(&mut self) {
        self.fresh = true;
        self.settled = 0;
    }

    /// The next frame follows none: it is of another world, or another shot.
    pub fn cut(&mut self) {
        self.latest.seen = None;
        self.forget();
    }

    /// The last frame's picture is shown again as it is, at `at` on the world's clock.
    pub fn rest(&mut self, at: f64) {
        if let Some(s) = &mut self.latest.seen {
            s.at = at;
        }
    }

    /// The next frame drawn is part `sub` of a captured picture. (`None`: a frame of its own.)
    pub fn set_sub(&mut self, sub: Sub) {
        self.sub = sub;
        if sub.is_some_and(|(i, _)| i == 0) {
            self.forget();
            self.count = 0;
        }
    }

    /// How many frames a still picture takes to be finished, at this scale of the scene.
    pub fn frames_for(size: (u32, u32), out: (u32, u32)) -> u32 {
        let finer = (out.0 as f32 / size.0.max(1) as f32).powi(2);
        ((8.0 * finer).ceil() as u32).clamp(8, 64)
    }

    /// Frames laid over each other so far.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// How far this frame is nudged within a pixel, in pixels (y down).
    pub fn nudge(&self) -> Vec2 {
        let around = match &self.sized {
            Some(s) => PLACES.max(Motion::frames_for(s.size, s.out)),
            None => PLACES,
        };
        let i = self.count % around + 1;
        Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)
    }

    /// Notes whether this frame's scene is the last one's, and says whether the still picture is
    /// finished, so that nothing needs drawing.
    pub fn settle(&mut self, same: bool) -> bool {
        self.settled = if same { self.settled + 1 } else { 0 };
        let Some(s) = &self.sized else { return false };
        // (Two frames to let go of what moved before.)
        self.sub.is_none() && !self.fresh && self.settled > 2 + 2 * Motion::frames_for(s.size, s.out)
    }

    /// Finds where each of this frame's instances stood in the last one, by its entity and its place
    /// among that entity's.
    fn follow(&mut self, f: &Frame) {
        if self.sub.is_some_and(|(i, _)| i > 0) {
            return; // the same picture as part 0
        }
        // A display faster than the world draws a tick more than once. Each time shows what moved in
        // that tick; compared with one another, every other frame would have no motion at all.
        self.again = self.latest.seen.is_some_and(|s| s.at == f.at && s.view_proj == f.view_proj)
            && self.latest.bent_by == f.bent_by
            && self.latest.bytes[0] == f.bytes[0]
            && self.latest.bytes[1] == f.bytes[1];
        if !self.again {
            std::mem::swap(&mut self.before, &mut self.latest);
        }
        let last = self.before.seen.filter(|s| {
            // A cut to another view, or to another time, has nothing before it.
            (0.0..=0.25).contains(&(f.at - s.at)) && s.eye.distance(f.eye) < 5.0 && s.forward.dot(f.forward) > 0.8
        });
        self.follows = last.is_some();
        if !self.again {
            self.fresh |= !self.follows;
            // What changes while the world's clock stands (an edit, a view turned by hand) has
            // moved for the frames laid over each other, but in no time there is to blur.
            let passed = last.map_or(0.0, |s| f.at - s.at);
            self.share = match f.tick {
                _ if passed <= 0.0 => 0.0,
                Some(tick) => (tick as f64 / passed).min(1.0) as f32,
                None => 1.0,
            };
        }
        self.index.clear();
        let mut slots: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        for (i, (e, bent)) in f.entities.iter().zip(f.bent_by).enumerate() {
            let slot = slots.entry(*e).or_insert((i as u32, 0));
            // (One that isn't next to its entity's others is a panel on it, and is new each time.)
            let beside = slot.0 + slot.1 == i as u32;
            slot.1 += beside as u32;
            let old = (self.before.slots.get(e).filter(|_| self.follows && beside))
                .and_then(|s| {
                    let nth = &self.before.nth[s.0 as usize..(s.0 + s.1) as usize];
                    // Mostly none was left out, before it or then.
                    let k = f.nth[i];
                    let guess = (nth.get(k as usize) == Some(&k)).then_some(k as usize);
                    guess.or_else(|| nth.binary_search(&k).ok()).map(|at| s.0 + at as u32)
                })
                // Bones are read by the model's own numbering: another's would be anyone's.
                .filter(|&o| self.before.bent_by[o as usize] == *bent);
            self.index.push(old.unwrap_or(NEW));
        }
        if !self.again {
            let k = &mut self.latest;
            k.slots = slots;
            k.bent_by.clear();
            k.bent_by.extend_from_slice(f.bent_by);
            k.nth.clear();
            k.nth.extend_from_slice(f.nth);
            for (kept, new) in k.bytes.iter_mut().zip(f.bytes) {
                kept.clear();
                kept.extend_from_slice(new);
            }
            k.seen = Some(Seen { view_proj: f.view_proj, eye: f.eye, forward: f.forward, at: f.at });
        }
    }

    /// Draws this frame's motion, then finishes the picture: `draw` draws the scene's meshes with
    /// the four pipelines it is given (whole and cut, still and skinned in turn).
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        asked: Asked,
        f: &Frame,
        nudge: Vec2,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>, &[wgpu::RenderPipeline; 4]),
    ) {
        self.follow(f);
        let last = self.before.seen.filter(|_| self.follows).map_or(f.view_proj, |s| s.view_proj);
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&MotionUniform {
                view_proj: f.jittered.to_cols_array_2d(),
                now: f.view_proj.to_cols_array_2d(),
                was: last.to_cols_array_2d(),
                inv_now: f.view_proj.inverse().to_cols_array_2d(),
            }),
        );
        let storage = |label, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(256).next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bytes = (self.index.len() * 4) as u64;
        if self.was_index.as_ref().is_none_or(|b| b.size() < bytes) {
            self.was_index = Some(storage("where instances were", bytes));
        }
        let was_index = self.was_index.as_ref().unwrap();
        queue.write_buffer(was_index, 0, bytemuck::cast_slice(&self.index));
        let [instances, list, joints, morphs] = f.buffers;
        let group = {
            let whole = |binding, b: &'_ wgpu::Buffer| (binding, b.clone());
            let bound = [
                whole(0, &self.uniform),
                whole(1, instances),
                whole(2, list),
                whole(3, joints),
                whole(6, morphs),
                whole(7, self.before.buffers[0].as_ref().unwrap_or(instances)),
                whole(8, self.before.buffers[1].as_ref().unwrap_or(joints)),
                whole(9, was_index),
            ];
            let entries: Vec<_> = bound
                .iter()
                .map(|(binding, b)| wgpu::BindGroupEntry { binding: *binding, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("motion"),
                layout: &self.scene_layout,
                entries: &entries,
            })
        };
        let s = self.sized.as_ref().expect("motion resized before it runs");
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("motion"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &s.motion,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("motion"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &group, &[]);
            draw(&mut pass, &self.drawn);
            pass.set_pipeline(&self.far);
            pass.draw(0..3, 0..1);
        }
        let still = self.sub.is_some() || self.settled > 1;
        let most = match (asked.keep, self.sub) {
            (_, Some(_)) => 1e3,
            _ if still => 2.0 * Motion::frames_for(s.size, s.out) as f32,
            (Some(keep), _) => {
                let k = keep.clamp(0.0, 0.98);
                k / (1.0 - k)
            }
            _ => 0.0,
        };
        let (w, h) = (s.size.0 as f32, s.size.1 as f32);
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                size: [w, h, s.out.0 as f32, s.out.1 as f32],
                jitter: [nudge.x, nudge.y, if still { 1.0 } else { self.again as u32 as f32 * 0.5 }, most],
                lens: [f.near, f.far, f.exposure.max(1e-4), if self.fresh { 1.0 } else { 0.0 }],
                blur: [asked.blur.clamp(0.0, 2.0) * self.share, s.tile as f32 * s.out.1 as f32 / h, s.tile as f32, 0.0],
            }),
        );
        let pass = |enc: &mut wgpu::CommandEncoder,
                    pipeline: &wgpu::RenderPipeline,
                    color: &wgpu::TextureView,
                    other: &wgpu::TextureView,
                    target: &wgpu::TextureView,
                    stage: &'static str| {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("temporal"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(color) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(other) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&s.motion) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&s.depth) },
                ],
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(stage),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass(stage),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        };
        let finished = view(&s.resolved);
        let [from, to] = [self.flip, 1 - self.flip].map(|i| view(&s.history[i]));
        if asked.keep.is_some() {
            pass(enc, &self.resolve, f.color, &from, &to, "temporal");
        }
        if asked.blur > 0.0 {
            let color = if asked.keep.is_some() { &to } else { f.color };
            pass(enc, &self.tile, color, &from, &s.tiles[0], "motion blur");
            pass(enc, &self.around, color, &s.tiles[0], &s.tiles[1], "motion blur");
            pass(enc, &self.blur, color, &s.tiles[1], &finished, "motion blur");
        } else {
            enc.copy_texture_to_texture(
                s.history[1 - self.flip].as_image_copy(),
                s.resolved.as_image_copy(),
                wgpu::Extent3d { width: s.out.0, height: s.out.1, depth_or_array_layers: 1 },
            );
        }
        self.flip = 1 - self.flip;
        self.count = self.count.wrapping_add(1);
        // (With no history kept, the one there is goes stale.)
        self.fresh = asked.keep.is_none();
        if self.again || self.sub.is_some_and(|(i, _)| i > 0) {
            return;
        }
        for (k, buf) in [instances, joints].into_iter().enumerate() {
            let used = f.bytes[k].len() as u64;
            let kept = &mut self.latest.buffers[k];
            if kept.as_ref().is_none_or(|b| b.size() < used) {
                *kept = Some(storage(["last instances", "last joints"][k], used));
            }
            if used > 0 {
                enc.copy_buffer_to_buffer(buf, 0, kept.as_ref().unwrap(), 0, used);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_frames_skinning_reads_only_its_own_bones() {
        let s = before(include_str!("shaders/common.wgsl"));
        assert!(s.contains("fn was_skin_matrix") && s.contains("fn was_apply_morphs"));
        let own = s.replace("was_joints[", "").replace("s.joints.", "");
        assert!(!own.contains("joints["), "{s}");
    }

    #[test]
    fn a_cut_out_finds_its_maps_as_the_scene_does() {
        assert!(laid().contains("fn laid_read") && laid().contains("fn hash2") && !laid().contains("<if"));
    }

    #[test]
    fn nudges_fill_a_pixel_evenly_around_its_middle() {
        let sum: Vec2 = (1..=PLACES).map(|i| Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)).sum();
        assert!((sum / PLACES as f32).length() < 0.06, "{sum}");
    }
}
