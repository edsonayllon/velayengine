//! Water with a depth ([`WaterBody`]). Its surface is drawn after the scene, from the scene's own
//! picture and depth: what lies under it is bent, dimmed and lit by its caustics, what stands
//! round it is mirrored. Then, if the camera is in the water, all it sees is seen through that
//! (`shaders/water.wgsl`).

use crate::ibl::f16;
use crate::sea::{N, Sea, gerstner};
use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec3Swizzles};
use velay_core::WaterBody;

/// The most of them a frame shows.
pub(crate) const MAX_BODIES: usize = 4;
/// Cells along a side of the mesh.
const CELLS: u32 = 192;
/// After this many seconds the ripples start again, where they were at the first.
const ROUND: f64 = 1024.0;
/// How far a surface without an end is drawn, in metres. (From a ship's height the last of it is
/// a hundredth of a degree under the horizon.)
const HORIZON: f32 = 20_000.0;

/// One body of water as the shader has it (`Body` in water.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct GpuBody {
    at: [f32; 4],
    turn: [f32; 4],
    color: [f32; 4],
    look: [f32; 4],
    flow: [f32; 4],
    grid: [f32; 4],
    sea: [f32; 4],
    lens: [f32; 4],
    under: [f32; 4],
    waves: [[f32; 4]; 8],
    phases: [[f32; 4]; 2],
}

struct Sized {
    size: (u32, u32),
    picture: wgpu::Texture,
    depth: wgpu::TextureView,
    /// `depth` for the depth pipelines to read, and where only the water is (made for the first
    /// splats before it).
    level_group: wgpu::BindGroup,
    only: Option<wgpu::TextureView>,
    /// For the surface, and for the view from under it (which reads the surface's depth).
    groups: [wgpu::BindGroup; 2],
}

/// What a frame's water is drawn with, besides the scene's own bindings.
pub(crate) struct WaterPass {
    layout: wgpu::BindGroupLayout,
    samples: u32,
    hdr: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    uniform: wgpu::Buffer,
    indices: wgpu::Buffer,
    samplers: [wgpu::Sampler; 2],
    seas: Vec<Sea>,
    sea_texture: wgpu::Texture,
    /// Stands in for the surface's depth while that is being drawn.
    no_depth: wgpu::TextureView,
    sized: Option<Sized>,
    /// The pipelines, by the parts of the scene's shader they have.
    pipes: Vec<(u32, [wgpu::RenderPipeline; 2])>,
    /// Lay the surface's depth over the scene's, and into a depth of its own (water_depth.wgsl).
    levels: Option<(wgpu::BindGroupLayout, [wgpu::RenderPipeline; 2])>,
    /// This frame's, and which of them the camera may be in.
    pub bodies: Vec<GpuBody>,
    in_it: Vec<bool>,
    /// The eye is under the mean level of one of them.
    under: bool,
}

/// The camera, as the water needs it.
pub(crate) struct WaterView {
    pub eye: Vec3,
    pub near: f32,
    pub far: f32,
}

fn sea_texture(device: &wgpu::Device, layers: u32) -> wgpu::Texture {
    let side = if layers == 0 { 1 } else { N as u32 };
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seas"),
        size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: layers.max(2) },
        mip_level_count: side.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Where a body of water lies, in the world's metres.
struct Footprint {
    at: Vec3,
    /// Its x axis on the ground.
    x: Vec2,
    /// Half its size along its own x and z.
    half: Vec2,
    endless: bool,
    /// The eye from its middle, along its own x and z.
    eye: Vec2,
}

impl Footprint {
    fn of(w: &WaterBody, m: &Mat4, eye: Vec3) -> Footprint {
        let (scale, turn, at) = m.to_scale_rotation_translation();
        let x = (turn * Vec3::X).xz().normalize_or(Vec2::X);
        let endless = w.size[0] <= 0.0 || w.size[1] <= 0.0;
        let half = if endless { Vec2::splat(1e9) } else { Vec2::from_array(w.size) * 0.5 * scale.abs().xz() };
        let off = (eye - at).xz();
        Footprint { at, x, half, endless, eye: Vec2::new(off.dot(x), off.dot(Vec2::new(-x.y, x.x))) }
    }
}

impl WaterPass {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
    ) -> WaterPass {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let image = |sample_type, view_dimension, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        };
        use wgpu::{TextureSampleType as T, TextureViewDimension as D};
        let float = T::Float { filterable: true };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bodies of water"),
            entries: &[
                entry(0, both, uniform),
                entry(1, fragment, image(float, D::D2, false)),
                entry(2, fragment, sampler),
                entry(3, fragment, image(T::Depth, D::D2, samples > 1)),
                entry(4, both, image(float, D::D2Array, false)),
                entry(5, both, sampler),
                entry(6, fragment, image(T::Depth, D::D2, false)),
            ],
        });
        let mut corners = Vec::with_capacity((CELLS * CELLS * 6) as usize);
        for y in 0..CELLS {
            for x in 0..CELLS {
                let i = y * (CELLS + 1) + x;
                corners.extend([i, i + CELLS + 1, i + 1, i + 1, i + CELLS + 1, i + CELLS + 2]);
            }
        }
        let indices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water mesh"),
            size: corners.len() as u64 * 4,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&indices, 0, bytemuck::cast_slice(&corners));
        let samplers = [wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::Repeat].map(|mode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("water"),
                address_mode_u: mode,
                address_mode_v: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        });
        WaterPass {
            layout,
            samples,
            hdr,
            depth_format,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bodies of water"),
                size: (std::mem::size_of::<GpuBody>() * MAX_BODIES) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            indices,
            samplers,
            seas: Vec::new(),
            sea_texture: sea_texture(device, 0),
            no_depth: depth_image(device, depth_format, (1, 1)),
            sized: None,
            pipes: Vec::new(),
            levels: None,
            bodies: Vec::new(),
            in_it: Vec::new(),
            under: false,
        }
    }

    /// The samples a pixel of the scenes it was made for.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Takes in this frame's water: each with where it stands and its `flow_map`'s layer of the
    /// light masks plus one. The nearest to the eye are kept.
    pub fn take(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        found: &[(WaterBody, Mat4, f32)],
        view: &WaterView,
    ) {
        self.bodies.clear();
        self.in_it.clear();
        self.under = false;
        let mut near: Vec<(f32, usize)> = Vec::new();
        for (i, (w, m, _)) in found.iter().enumerate() {
            let Footprint { half, eye, .. } = Footprint::of(w, m, view.eye);
            near.push(((eye.abs() - half).max(Vec2::ZERO).length(), i));
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MAX_BODIES);
        let mut tiles: Vec<[Vec<[f32; 4]>; 2]> = Vec::new();
        for (_, i) in near {
            let (w, m, map) = &found[i];
            let Footprint { at, x, half, endless, eye: under } = Footprint::of(w, m, view.eye);
            let waves = &w.waves;
            let length = waves.length.max(0.1);
            // The finest cells have a sixteenth of the longest wave each, and lie round the place
            // under the eye, stepping with it a cell at a time so the waves don't shimmer.
            let cell = (length / 16.0).max(0.02);
            let middle = (under / cell).round() * cell;
            let middle = middle.clamp(-half, half);
            let reach = (middle.abs() + half).max_element().min(HORIZON);
            let cell = cell.min(reach * 2.0 / CELLS as f32);
            let (list, sharp) = gerstner(waves, w.clock);
            let ([sea, layer, draw], high) = if waves.sea && waves.height > 0.0 {
                let k = tiles.len();
                if self.seas.get(k).is_none_or(|s| !s.is_of(waves)) {
                    self.seas.truncate(k);
                    self.seas.push(Sea::new(waves));
                }
                tiles.push(self.seas[k].at(w.clock));
                ([self.seas[k].side, k as f32 * 2.0, waves.choppy], waves.height)
            } else {
                ([0.0, 0.0, sharp], waves.height.max(0.0) * 0.5)
            };
            let [r, g, b] = w.color;
            self.bodies.push(GpuBody {
                at: at.extend(w.clock.rem_euclid(ROUND) as f32).into(),
                turn: [x.x, x.y, half.x, half.y],
                color: [r, g, b, w.clarity.max(0.05)],
                look: [w.refraction, w.foam, w.shore, w.caustics].map(|v| v.clamp(0.0, 1.0)),
                flow: [w.flow[0], w.flow[1], if endless { 0.0 } else { *map }, w.flow_speed],
                grid: [middle.x, middle.y, reach, cell],
                sea: [sea, layer, w.ripples.max(0.0), draw],
                lens: [view.near, view.far, high, length],
                under: [w.depth.max(0.0), 0.0, 0.0, 0.0],
                waves: list.map(|w| [w.way.x, w.way.y, w.k, w.high]),
                phases: [0, 4].map(|i| std::array::from_fn(|j| list[i + j].phase)),
            });
            // (The near plane's corners are up to twice as far as its middle.)
            let margin = view.near * 2.0;
            let within = (under.abs() - half).max_element() < margin;
            let above_bottom = w.depth <= 0.0 || view.eye.y > at.y - w.depth - margin;
            self.under |= (under.abs() - half).max_element() < 0.0
                && view.eye.y < at.y
                && (w.depth <= 0.0 || view.eye.y > at.y - w.depth);
            self.in_it.push(within && above_bottom && view.eye.y < at.y + high * 1.5 + margin);
        }
        self.seas.truncate(tiles.len());
        if !tiles.is_empty() {
            if (self.sea_texture.depth_or_array_layers() as usize) < tiles.len() * 2 || self.sea_texture.width() == 1 {
                self.sea_texture = sea_texture(device, tiles.len() as u32 * 2);
                self.sized = None;
            }
            for (layer, tile) in tiles.into_iter().flatten().enumerate() {
                self.write_sea(queue, layer as u32, tile);
            }
        }
        let mut all = [GpuBody::default(); MAX_BODIES];
        all[..self.bodies.len()].copy_from_slice(&self.bodies);
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&all));
    }

    /// Whether the camera is in one of them. (`in_it` says where it may be, waves and all.)
    pub fn holds_eye(&self) -> bool {
        self.under
    }

    /// Where the water is: the middle and level of each and how far down it goes (0 = to the bottom),
    /// then its x axis on the ground and half its size.
    pub fn footprints(&self) -> impl Iterator<Item = [[f32; 4]; 2]> {
        self.bodies.iter().map(|b| [[b.at[0], b.at[1], b.at[2], b.under[0]], b.turn])
    }

    /// Writes a layer of a sea and each of its halves.
    fn write_sea(&self, queue: &wgpu::Queue, layer: u32, mut texels: Vec<[f32; 4]>) {
        let mut side = N;
        for level in 0..self.sea_texture.mip_level_count() {
            if level > 0 {
                let from = texels;
                let wide = side;
                side /= 2;
                texels = (0..side * side)
                    .map(|i| {
                        let at = i / side * 2 * wide + i % side * 2;
                        std::array::from_fn(|c| {
                            (from[at][c] + from[at + 1][c] + from[at + wide][c] + from[at + wide + 1][c]) * 0.25
                        })
                    })
                    .collect();
            }
            let halves: Vec<u16> = texels.iter().flatten().map(|v| f16(*v)).collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.sea_texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&halves),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side as u32 * 8),
                    rows_per_image: Some(side as u32),
                },
                wgpu::Extent3d { width: side as u32, height: side as u32, depth_or_array_layers: 1 },
            );
        }
    }

    /// The scene's depth is another image now.
    pub fn forget_targets(&mut self) {
        self.sized = None;
    }

    /// Makes the pipelines from the scene's shader with this one after it, unless they are there.
    /// `parts` tells apart the variants of the scene's.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        frame_layout: &wgpu::BindGroupLayout,
        scene: impl FnOnce(&str) -> String,
    ) {
        if self.levels.is_none() {
            self.levels = Some(level_pipelines(device, self.depth_format, self.samples));
        }
        if self.pipes.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let own = include_str!("shaders/water.wgsl");
        let own = if self.samples > 1 {
            own.into()
        } else {
            own.replace("texture_depth_multisampled_2d", "texture_depth_2d")
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bodies of water"),
            source: wgpu::ShaderSource::Wgsl(scene(&own).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bodies of water"),
            bind_group_layouts: &[Some(frame_layout), Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = |vs: &str, fs: &str, depth_stencil| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.hdr,
                        blend: None,
                        write_mask: wgpu::ColorWrites::COLOR,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let nearest = wgpu::DepthStencilState {
            format: self.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let pipes = [pipeline("vs_body", "fs_body", Some(nearest)), pipeline("vs_under", "fs_under", None)];
        self.pipes.push((parts, pipes));
    }

    /// Draws the water over `hdr`, the lit scene, whose depth is `depth`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        parts: u32,
        frame: &wgpu::BindGroup,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        depth: &wgpu::TextureView,
        timer: &GpuTimer,
    ) {
        let Some((_, pipes)) = self.pipes.iter().find(|(p, _)| *p == parts) else { return };
        let size = (hdr.0.width(), hdr.0.height());
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.targets(device, size, depth));
        }
        let s = self.sized.as_ref().unwrap();
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        let color = Some(wgpu::RenderPassColorAttachment {
            view: hdr.1,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        });
        enc.copy_texture_to_texture(hdr.0.as_image_copy(), s.picture.as_image_copy(), whole);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bodies of water"),
                color_attachments: std::slice::from_ref(&color),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("water"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes[0]);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, &s.groups[0], &[]);
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..CELLS * CELLS * 6, 0, 0..self.bodies.len() as u32);
        }
        if self.in_it.contains(&true) {
            enc.copy_texture_to_texture(hdr.0.as_image_copy(), s.picture.as_image_copy(), whole);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("under water"),
                color_attachments: &[color],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("water"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes[1]);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, &s.groups[1], &[]);
            // Each finds out for every pixel whether that is in it.
            for k in (0..self.in_it.len()).filter(|k| self.in_it[*k]) {
                pass.draw(0..3, k as u32..k as u32 + 1);
            }
        }
        // What is drawn from here on finds the water where it is, not the bottom.
        let (_, [level, _]) = self.levels.as_ref().unwrap();
        lay(enc, "water into the depth", depth, wgpu::LoadOp::Load, level, &s.level_group);
    }

    /// Draws with `draw`, over `hdr`, what stands before the water and left no depth of its own.
    pub fn before(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let (Some(s), Some((_, [_, only]))) = (&mut self.sized, &self.levels) else { return };
        let depth = s.only.get_or_insert_with(|| depth_image(device, self.depth_format, s.size));
        lay(enc, "only the water", depth, wgpu::LoadOp::Clear(0.0), only, &s.level_group);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("before the water"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draw(&mut pass);
    }

    fn targets(&self, device: &wgpu::Device, size: (u32, u32), scene_depth: &wgpu::TextureView) -> Sized {
        let picture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene under water"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.hdr,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth = depth_image(device, self.depth_format, size);
        let scene = picture.create_view(&Default::default());
        let seas = self.sea_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let groups = [&self.no_depth, &depth].map(|own| {
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            let sampler = |binding, i: usize| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Sampler(&self.samplers[i]),
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bodies of water"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    view(1, &scene),
                    sampler(2, 0),
                    view(3, scene_depth),
                    view(4, &seas),
                    sampler(5, 1),
                    view(6, own),
                ],
            })
        });
        let level_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water depth"),
            layout: &self.levels.as_ref().unwrap().0,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth) }],
        });
        Sized { size, picture, depth, level_group, only: None, groups }
    }
}

/// Draws one of the depth pipelines over the whole of `onto`.
fn lay(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    onto: &wgpu::TextureView,
    load: wgpu::LoadOp<f32>,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: onto,
            depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

fn level_pipelines(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    samples: u32,
) -> (wgpu::BindGroupLayout, [wgpu::RenderPipeline; 2]) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("water depth"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water depth"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/water_depth.wgsl").into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("water depth"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    use wgpu::CompareFunction::{Always, LessEqual};
    let pipes = [("fs_level", LessEqual, samples), ("fs_only", Always, 1)].map(|(fs, compare, count)| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fs),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                targets: &[],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        })
    });
    (layout, pipes)
}

fn depth_image(device: &wgpu::Device, format: wgpu::TextureFormat, size: (u32, u32)) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("water depth"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
