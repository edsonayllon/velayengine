//! Light that goes about the scene while the game runs (`Environment::live_light`): what the sun, the lamps,
//! the sky and glowing things throw from surface to surface, with nothing baked.
//!
//! The scene about the camera is drawn into a grid of small blocks (`live_fill.wgsl`). Each block's surfaces
//! are lit (`live.wgsl`), a coarse grid of probes sends rays through the blocks to see them
//! (`live_trace.wgsl`), and a finer grid of cells takes its light from the probes each can see
//! (`live_cells.wgsl`), which is what keeps a lit street out of a shut room. The cells are laid out as baked
//! probes are (`probes.rs`), so everything that reads those reads these. Light that has bounced lights the
//! blocks again the next time round.
//!
//! A quarter of it is done each frame, and nothing once the scene has been still for a while. A capture does
//! all of it, over and over, until the light has settled.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, UVec3, Vec3, Vec3Swizzles as _};
use velay_core::LiveLight;

use crate::resources::{SkinVertex, Vertex};
use crate::timing::GpuTimer;

/// Blocks between probes, and between cells.
const GAP: u32 = 8;
const CELL: u32 = 2;
/// The most probes along a side: 192 blocks.
const MOST: u32 = 24;
/// Frames after the last change until all that can be seen of it has settled.
const SETTLES: u32 = 240;
/// How often a capture goes round: light that has bounced more often than this is too little to see.
const ROUNDS: usize = 8;
/// `vec4f`s a probe takes (`PROBE` in live_trace.wgsl).
const PROBE: u64 = 13;
const STRIDE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    origin: [f32; 4],
    blocks: [u32; 4],
    probes: [u32; 4],
    cells: [u32; 4],
    probes_from: [i32; 4],
    cells_from: [i32; 4],
    how: [f32; 4],
    /// Of drawing the blocks: which axis along.
    axis: [u32; 4],
}

/// Where the grid lies and how fine it is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    /// Its lowest corner, in steps between probes.
    corner: IVec3,
    probes: UVec3,
    /// Metres between probes.
    gap: f32,
}

impl Place {
    fn of(l: &LiveLight, eye: Vec3, forward: Vec3, scene: (Vec3, Vec3), before: Option<Place>) -> Place {
        let gap = if l.spacing.is_finite() { l.spacing.clamp(0.25, 64.0) } else { 2.0 };
        let reach = if l.reach.is_finite() { l.reach.clamp(gap, gap * MOST as f32 * 0.5) } else { gap };
        let half = ((reach / gap).ceil() as u32).clamp(2, MOST / 2);
        let probes = UVec3::new(half * 2, (half + 1).next_multiple_of(2).max(4), half * 2);
        let center = match l.center {
            Some(c) => Vec3::from_array(c),
            // About the camera; or where it looks into the scene, from afar.
            None => {
                let inv = 1.0 / Vec3::select(forward.abs().cmplt(Vec3::splat(1e-6)), Vec3::splat(1e-6), forward);
                let (a, b) = ((scene.0 - eye) * inv, (scene.1 - eye) * inv);
                let (enter, leave) = (a.min(b).max_element(), a.max(b).min_element());
                let off = if enter < leave { enter.max(0.0) } else { 0.0 };
                eye + forward * (off + off.min(reach * 0.4))
            }
        };
        // (No farther out than the grid's whole numbers go.)
        let center = if center.is_finite() { center.clamp(Vec3::splat(-1e7), Vec3::splat(1e7)) } else { Vec3::ZERO };
        let at = center / gap;
        let mut middle = at.round();
        // It stays where it lies until the camera is well past half-way to the next step, so that a head's sway
        // doesn't have it go to and fro.
        if let Some(o) = before.filter(|o| o.probes == probes && o.gap == gap) {
            let old = (o.corner + probes.as_ivec3() / 2).as_vec3();
            middle = Vec3::select((at - old).abs().cmple(Vec3::splat(0.7)), old, middle);
        }
        Place { corner: middle.as_ivec3() - probes.as_ivec3() / 2, probes, gap }
    }

    fn block(&self) -> f32 {
        self.gap / GAP as f32
    }

    fn origin(&self) -> Vec3 {
        self.corner.as_vec3() * self.gap
    }

    fn blocks(&self) -> UVec3 {
        self.probes * GAP
    }

    fn cells(&self) -> UVec3 {
        self.blocks() / CELL
    }

    /// Lowest and highest corner, for what may be drawn into it.
    fn bounds(&self) -> (Vec3, Vec3) {
        (self.origin(), self.origin() + self.probes.as_vec3() * self.gap)
    }

    /// Whether they are of one size, so that one's buffers do for the other.
    fn like(&self, o: &Place) -> bool {
        self.probes == o.probes && self.gap == o.gap
    }
}

/// The grid's own memory, for one size of it.
struct Held {
    like: Place,
    /// The surfaces: those in use, and those being drawn.
    faces: [wgpu::Buffer; 2],
    solid: wgpu::Buffer,
    shine: wgpu::Buffer,
    /// What probes and cells hold: read from one, written to the other, turn about.
    probes: [wgpu::Buffer; 2],
    cells: [wgpu::Buffer; 2],
    out: [wgpu::TextureView; 3],
}

/// What a frame has to do.
#[derive(Clone, Debug, Default)]
struct Work {
    /// Axes to draw the blocks along, and where the grid drawn lies.
    axes: Vec<u32>,
    drawn: Option<Place>,
    /// They are all drawn, and put to use before the light is worked out.
    turn: bool,
    /// Rounds of light, each a uniform.
    rounds: Vec<Uniform>,
}

pub(crate) struct LivePass {
    fill_layout: wgpu::BindGroupLayout,
    /// By whether they are skinned and whether their vertices have colours.
    fill: [[wgpu::RenderPipeline; 2]; 2],
    /// Nothing is drawn into it: a pass has to have something.
    canvas: Option<(u32, wgpu::TextureView)>,
    /// Of making solid, shining, tracing and filling the cells.
    layouts: [wgpu::BindGroupLayout; 4],
    make_solid: wgpu::ComputePipeline,
    fill_cells: wgpu::ComputePipeline,
    /// Shining and tracing, for each choice of the scene shader's parts met.
    light: Vec<(u32, [wgpu::ComputePipeline; 2])>,
    uniform: wgpu::Buffer,
    held: Option<Held>,
    /// The grid in use, and the one being drawn with how far that has come.
    place: Option<Place>,
    building: Option<(Place, u32, Option<u64>)>,
    /// What the surfaces in use were drawn from, and what the light was last worked out from.
    shape: Option<u64>,
    lit_by: u64,
    /// Frames since something changed.
    quiet: u32,
    quarter: u32,
    /// Which of `Held::probes` and `Held::cells` is the last one's.
    last: usize,
    /// The state is what a capture made of just this.
    whole: Option<(u64, u64, Place)>,
    work: Work,
    /// Where the light of the frame lies.
    pub lies: Option<Lies>,
    /// Goes up with every change of the light, for whoever keeps a frame lit by it.
    pub epoch: u64,
}

/// Where the light lies, for the frame's uniform: the first cell's place, the box they span and what
/// `probe_light` in scene.wgsl is to take for the space between them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lies {
    pub min: Vec3,
    pub size: Vec3,
    pub gap: f32,
}

fn buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("live light"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn module(device: &wgpu::Device, source: String) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("live light"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: crate::kept::store(device).as_ref(),
    })
}

const COMMON: &str = include_str!("shaders/live_common.wgsl");
const WALK: &str = include_str!("shaders/live_walk.wgsl");

/// A bind group entry of a storage buffer.
fn storage(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Uniform>() as u64),
        },
        count: None,
    }
}

impl LivePass {
    /// Whether the GPU can do it: it writes to memory from a drawing pass.
    pub fn works(gpu: &crate::Gpu) -> bool {
        let can = gpu.adapter.get_downlevel_capabilities().flags;
        can.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE | wgpu::DownlevelFlags::COMPUTE_SHADERS)
            && gpu.device.limits().max_storage_buffers_per_shader_stage >= 7
            && gpu.device.limits().max_storage_textures_per_shader_stage >= 3
    }

    pub fn new(device: &wgpu::Device, material_layout: &wgpu::BindGroupLayout) -> LivePass {
        use wgpu::ShaderStages as S;
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("live light"), entries })
        };
        let fill_layout = layout(&[
            uniform(S::VERTEX_FRAGMENT),
            storage(1, S::VERTEX_FRAGMENT, true),
            storage(2, S::VERTEX, true),
            storage(3, S::VERTEX, true),
            storage(6, S::VERTEX, true),
            storage(9, S::FRAGMENT, false),
        ]);
        let c = S::COMPUTE;
        let out = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: c,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };
        let layouts = [
            layout(&[uniform(c), storage(1, c, true), storage(2, c, false)]),
            layout(&[uniform(c), storage(1, c, true), storage(2, c, true), storage(3, c, false)]),
            layout(&[
                uniform(c),
                storage(1, c, true),
                storage(2, c, true),
                storage(3, c, true),
                storage(4, c, true),
                storage(5, c, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: c,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
            ]),
            layout(&[
                uniform(c),
                storage(2, c, true),
                storage(4, c, true),
                storage(5, c, true),
                storage(6, c, false),
                out(7),
                out(8),
                out(9),
            ]),
        ];
        let own = |text: String| module(device, text.replace("@group(1)", "@group(0)"));
        let solid = own(format!("{COMMON}\n{}", include_str!("shaders/live_solid.wgsl")));
        let cells = own(format!("{COMMON}\n{WALK}\n{}", include_str!("shaders/live_cells.wgsl")));
        let drawn = module(
            device,
            format!("{}\n{COMMON}\n{}", include_str!("shaders/common.wgsl"), include_str!("shaders/live_fill.wgsl")),
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("live light"),
            bind_group_layouts: &[Some(&fill_layout), Some(material_layout)],
            immediate_size: 0,
        });
        let vertex = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Vertex::ATTRIBUTES,
        };
        let skin = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4],
        };
        let pipeline = |entry: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>], tinted: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &drawn,
                    entry_point: Some(entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &drawn,
                    entry_point: Some("fs_fill"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("tinted", tinted as u32 as f64)],
                        ..Default::default()
                    },
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        LivePass {
            fill: [
                [false, true].map(|t| pipeline("vs_fill", &[Some(vertex.clone())], t)),
                [false, true].map(|t| pipeline("vs_fill_skinned", &[Some(vertex.clone()), Some(skin.clone())], t)),
            ],
            fill_layout,
            canvas: None,
            make_solid: compute(device, &solid, &[Some(&layouts[0])], "cs_solid"),
            fill_cells: compute(device, &cells, &[Some(&layouts[3])], "cs_cells"),
            layouts,
            light: Vec::new(),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("live light"),
                size: STRIDE * (3 + ROUNDS as u64),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            held: None,
            place: None,
            building: None,
            shape: None,
            lit_by: 0,
            quiet: 0,
            quarter: 0,
            last: 0,
            whole: None,
            work: Work::default(),
            lies: None,
            epoch: 0,
        }
    }

    /// Nothing asks for it any more: the grid's memory, tens of megabytes, goes.
    pub fn rest(&mut self) {
        (self.held, self.canvas, self.lies) = (None, None, None);
        (self.place, self.building, self.shape, self.whole) = (None, None, None, None);
    }

    /// The light's textures, laid out as baked probes' are.
    pub fn views(&self) -> Option<&[wgpu::TextureView; 3]> {
        self.held.as_ref().map(|h| &h.out)
    }

    /// Says what this frame will do for a scene of this `shape` (its surfaces) and `lights`, `whole` at once
    /// for a capture. Returns whether [`LivePass::views`] are others now.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &mut self,
        device: &wgpu::Device,
        l: &LiveLight,
        (eye, forward): (Vec3, Vec3),
        scene: (Vec3, Vec3),
        shape: u64,
        lights: u64,
        whole: bool,
    ) -> bool {
        let want = Place::of(l, eye, forward, scene, self.building.map(|b| b.0).or(self.place).filter(|_| !whole));
        self.work = Work::default();
        let made = self.held.as_ref().is_none_or(|h| !h.like.like(&want));
        if made {
            self.held = Some(Held::new(device, want));
            (self.place, self.building, self.whole) = (None, None, None);
        }
        let round = |place: Place, from: Option<Place>, rate: f32, quarter: u32, all: bool| {
            let moved = from.map_or(IVec3::ZERO, |f| place.corner - f.corner);
            let probes = place.probes;
            let cells = place.cells();
            Uniform {
                origin: place.origin().extend(place.block()).into(),
                blocks: place.blocks().extend(quarter).into(),
                probes: probes.extend(all as u32).into(),
                cells: cells.extend(from.is_none() as u32).into(),
                probes_from: moved.extend(0).into(),
                cells_from: (moved * (GAP / CELL) as i32).extend((moved != IVec3::ZERO) as i32).into(),
                how: [rate, 1.0 / l.intensity.max(1e-3), 0.0, 0.0],
                axis: [0; 4],
            }
        };
        if whole {
            if self.whole != Some((shape, lights, want)) {
                self.work = Work {
                    axes: vec![0, 1, 2],
                    drawn: Some(want),
                    turn: true,
                    // (Each goes half as far again as it was told, to have the later bounces sooner.)
                    rounds: (0..ROUNDS)
                        .map(|k| {
                            let far = if k + 1 < ROUNDS { 1.5 } else { 1.0 };
                            round(want, (k > 0).then_some(want), far, 0, true)
                        })
                        .collect(),
                };
                (self.building, self.place, self.shape) = (None, Some(want), Some(shape));
                self.whole = Some((shape, lights, want));
                self.quiet = 0;
                self.epoch += 1;
            }
            self.lit_by = lights;
        } else {
            let was = self.place;
            // The blocks are drawn along one axis a frame, and used once all three are in.
            if self.building.is_none() && (was != Some(want) || self.shape != Some(shape)) {
                self.building = Some((want, 0, Some(shape)));
            }
            if let Some((place, done, of)) = self.building {
                self.work.drawn = Some(place);
                self.work.axes = if was.is_none() { vec![0, 1, 2] } else { vec![done] };
                self.work.turn = was.is_none() || done == 2;
                // (Were things elsewhere while one of them was drawn, they are drawn anew after this.)
                let of = of.filter(|&of| of == shape);
                self.building = Some((place, done + 1, of));
                if self.work.turn {
                    (self.building, self.place, self.shape) = (None, Some(place), of);
                }
            }
            let changed = self.work.drawn.is_some() || self.lit_by != lights;
            self.lit_by = lights;
            self.quiet = if changed { 0 } else { self.quiet.saturating_add(1) };
            if self.quiet < SETTLES
                && let Some(place) = self.place
            {
                self.quarter = (self.quarter + 1) % 4;
                self.work.rounds = vec![round(place, was, 0.35, self.quarter, was.is_none())];
                self.epoch += 1;
                self.whole = None;
            }
        }
        let place = self.place.unwrap_or(want);
        let block = place.block();
        self.lies = Some(Lies {
            min: place.origin() + block * 0.5,
            size: (place.cells().as_vec3() - 1.0) * (block * CELL as f32),
            // Read three quarters of a cell off a surface, and fading out over two past the last.
            gap: block * CELL as f32 * 0.75 / 0.35,
        });
        made
    }

    /// The box whose things are to be drawn this frame ([`LivePass::run`]), if any are.
    pub fn draws(&self) -> Option<(Vec3, Vec3)> {
        self.work.drawn.map(|p| p.bounds())
    }

    /// Makes the passes that take parts of the scene's shader, unless they are there. `parts` tells apart
    /// its variants; `air_layout` holds what they read of the frame.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        air_layout: &wgpu::BindGroupLayout,
        scene: impl Fn(&str) -> String,
    ) {
        if self.light.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let made = |own: &str, layout: usize, entry: &str| {
            // (The sky's picture isn't among what the air reads: it comes with the pass's own.)
            let text = scene(&format!("{COMMON}\n{WALK}\n{own}"));
            let module = module(device, text.replace("@group(0) @binding(7)", "@group(1) @binding(10)"));
            compute(device, &module, &[Some(air_layout), Some(&self.layouts[layout])], entry)
        };
        let light = [
            made(include_str!("shaders/live.wgsl"), 1, "cs_shine"),
            made(include_str!("shaders/live_trace.wgsl"), 2, "cs_trace"),
        ];
        self.light.push((parts, light));
    }

    /// Does what was planned. `draw` draws everything solid that touches the box, setting each pipeline it
    /// is given for plain and for skinned things; `scene` holds the instances, what to draw, the joints and
    /// the morph targets.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        parts: u32,
        (air, sky): (&wgpu::BindGroup, &wgpu::TextureView),
        scene: [&wgpu::Buffer; 4],
        timer: &GpuTimer,
        draw: impl Fn(&mut wgpu::RenderPass<'_>, &[[wgpu::RenderPipeline; 2]; 2]),
    ) {
        let work = std::mem::take(&mut self.work);
        let Some(held) = &mut self.held else { return };
        let slot = |k: usize| k as u64 * STRIDE;
        let own = |k: usize, u: &Uniform| queue.write_buffer(&self.uniform, slot(k), bytemuck::bytes_of(u));
        let uniform = wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<Uniform>() as u64),
            }),
        };
        fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        if let Some(place) = work.drawn {
            let blocks = place.blocks();
            let side = blocks.max_element() * 2;
            if self.canvas.as_ref().is_none_or(|c| c.0 != side) {
                let made = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("live light"),
                    size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                self.canvas = Some((side, made.create_view(&Default::default())));
            }
            let canvas = &self.canvas.as_ref().unwrap().1;
            let [instances, indices, joints, morphs] = scene;
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("live light"),
                layout: &self.fill_layout,
                entries: &[
                    uniform.clone(),
                    entry(1, instances),
                    entry(2, indices),
                    entry(3, joints),
                    entry(6, morphs),
                    entry(9, &held.faces[1]),
                ],
            });
            if work.axes[0] == 0 {
                enc.clear_buffer(&held.faces[1], 0, None);
            }
            for (k, &axis) in work.axes.iter().enumerate() {
                own(
                    k,
                    &Uniform {
                        origin: place.origin().extend(place.block()).into(),
                        blocks: blocks.extend(0).into(),
                        axis: [axis, 0, 0, 0],
                        ..Uniform::zeroed()
                    },
                );
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("live light"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: canvas,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: timer.pass("live light"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                // Twice as fine as the blocks, so that what is thinner than one still shows.
                let across = [blocks.yz(), blocks.zx(), blocks.xy()][axis as usize].as_vec2() * 2.0;
                pass.set_viewport(0.0, 0.0, across.x, across.y, 0.0, 1.0);
                pass.set_bind_group(0, &group, &[slot(k) as u32]);
                draw(&mut pass, &self.fill);
            }
        }
        if work.turn {
            held.faces.swap(0, 1);
        }
        let Some((_, light)) = self.light.iter().find(|(p, _)| *p == parts) else { return };
        if work.rounds.is_empty() {
            return;
        }
        let place = held.like;
        let group = |k: usize, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("live light"),
                layout: &self.layouts[k],
                entries,
            })
        };
        let solid = group(0, &[uniform.clone(), entry(1, &held.faces[0]), entry(2, &held.solid)]);
        let shine =
            group(1, &[uniform.clone(), entry(1, &held.faces[0]), entry(2, &held.solid), entry(3, &held.shine)]);
        let turns = [0, 1].map(|last: usize| {
            let trace = group(
                2,
                &[
                    uniform.clone(),
                    entry(1, &held.faces[0]),
                    entry(2, &held.solid),
                    entry(3, &held.shine),
                    entry(4, &held.probes[last]),
                    entry(5, &held.probes[1 - last]),
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(sky) },
                ],
            );
            let out = |k: usize| wgpu::BindGroupEntry {
                binding: 7 + k as u32,
                resource: wgpu::BindingResource::TextureView(&held.out[k]),
            };
            let cells = group(
                3,
                &[
                    uniform.clone(),
                    entry(2, &held.solid),
                    entry(4, &held.probes[1 - last]),
                    entry(5, &held.cells[last]),
                    entry(6, &held.cells[1 - last]),
                    out(0),
                    out(1),
                    out(2),
                ],
            );
            (trace, cells)
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("live light"),
            timestamp_writes: timer.compute_pass("live light"),
        });
        let groups = |n: UVec3| n.map(|v| v.div_ceil(4));
        for (k, u) in work.rounds.iter().enumerate() {
            own(3 + k, u);
            let at = [slot(3 + k) as u32];
            if k == 0 && work.turn {
                pass.set_pipeline(&self.make_solid);
                pass.set_bind_group(0, &solid, &at);
                let n = groups(place.blocks() / UVec3::new(4, 4, 2));
                pass.dispatch_workgroups(n.x, n.y, n.z);
            }
            // (As cs_shine takes its part.)
            let all = u.probes[3] == 1 || u.cells_from[3] == 1;
            pass.set_pipeline(&light[0]);
            pass.set_bind_group(0, air, &[]);
            pass.set_bind_group(1, &shine, &at);
            let n = groups(place.blocks() / UVec3::new(1, 1, if all { 1 } else { 4 }));
            pass.dispatch_workgroups(n.x, n.y, n.z);
            pass.set_pipeline(&light[1]);
            pass.set_bind_group(1, &turns[self.last].0, &at);
            let n = groups(place.probes);
            pass.dispatch_workgroups(n.x, n.y, n.z);
            pass.set_pipeline(&self.fill_cells);
            pass.set_bind_group(0, &turns[self.last].1, &at);
            let n = groups(place.cells());
            pass.dispatch_workgroups(n.x, n.y, n.z);
            self.last = 1 - self.last;
        }
    }
}

impl Held {
    fn new(device: &wgpu::Device, like: Place) -> Held {
        let blocks = like.blocks().as_u64vec3().element_product();
        let probes = like.probes.as_u64vec3().element_product();
        let cells = like.cells();
        let two = |size: u64| [buffer(device, size), buffer(device, size)];
        Held {
            like,
            // Two ways each may face, a word for the surface and one for its glow.
            faces: two(blocks * 2 * 8),
            solid: buffer(device, blocks / 32 * 4),
            shine: buffer(device, blocks * 2 * 4),
            probes: two(probes * PROBE * 16),
            cells: two(cells.as_u64vec3().element_product() * 3 * 8),
            out: [0; 3].map(|_: i32| {
                let made = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("live light"),
                    size: wgpu::Extent3d { width: cells.x, height: cells.y, depth_or_array_layers: cells.z },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                made.create_view(&Default::default())
            }),
        }
    }
}
