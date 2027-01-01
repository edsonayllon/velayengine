//! The ID buffer: which entity covers each pixel, and where it was hit.
//!
//! An on-demand pass for picking and agent verification (`view.inspect`, occlusion checks). It
//! redraws the camera pass's culled draw list, through the same static and skinned vertex paths
//! and with the same alpha cutoff, into a single-sample entity-id target and a world-position
//! target. Nothing here runs unless a caller asks for ids: the pipelines and targets are made
//! on first use, and the lit frame never draws or reads them.
//!
//! What it leaves out: shadow-catcher surfaces (invisible receivers), the mirrored view, the
//! sky (id 0) and Gaussian splats (blended clouds with no per-pixel depth; they don't write ids,
//! so a splat world reads as 0 and doesn't occlude meshes).

use super::{DEPTH_FORMAT, Draw, InstanceData, Renderer, storage_entry, uniform_entry};
use crate::lod::LodView;
use crate::{Gpu, View, shadow};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use std::collections::BTreeMap;
use velay_core::{EntityId, World};

/// x the entity id's low 32 bits, y the triangle index within the drawn part.
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
/// xyz world position, w view depth.
const POS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// The lane of [`InstanceData`] that carries the entity id (`figure.w`), and the same place in
/// 32-bit words as id.wgsl reads it (`ID_WORD`, `INSTANCE_WORDS`).
const _: () = assert!(std::mem::size_of::<InstanceData>() == 40 * 4);

/// Stores an entity in an instance's spare lane. Only the low 32 bits fit: ids count up from 1,
/// so this is exact until a world has spawned 4 billion entities; past that, ids alias.
pub(super) fn entity_bits(e: EntityId) -> f32 {
    f32::from_bits(e.0 as u32)
}

/// Which entity covers each pixel of a capture, and where. Rows run top to bottom.
///
/// Ids are the low 32 bits of [`EntityId`] (ids count up from 1, so this is exact below 2³²);
/// 0 is nothing (the sky). Shadow catchers and splats never write ids (see
/// [`Renderer::capture_ids`]).
#[derive(Clone, Debug, PartialEq)]
pub struct IdBuffer {
    pub width: u32,
    pub height: u32,
    /// `width * height` entity ids, row-major from the top-left pixel; 0 = nothing.
    pub ids: Vec<u32>,
    /// Per pixel: xyz the world position of the visible surface, w its view depth (metres along
    /// the camera's forward axis). All zero where `ids` is 0.
    pub positions: Vec<[f32; 4]>,
    /// Per pixel: the index of the visible triangle within its mesh part as drawn (at its
    /// level of detail, see `Environment::lod_pixels`), counting from 0 for each instance. `None` when the GPU has no `primitive_index` support.
    pub primitives: Option<Vec<u32>>,
}

/// How much of the frame one entity covers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PixelStats {
    /// Pixels whose visible surface belongs to the entity.
    pub pixels: u32,
    /// Bounding box of those pixels, `[x0, y0, x1, y1]`, inclusive.
    pub bbox: [u32; 4],
}

impl IdBuffer {
    fn index(&self, x: u32, y: u32) -> Option<usize> {
        (x < self.width && y < self.height).then(|| (y * self.width + x) as usize)
    }

    /// The entity at pixel (`x`, `y`) from the top-left, or `None` for nothing or off-image.
    pub fn id_at(&self, x: u32, y: u32) -> Option<EntityId> {
        let id = self.ids[self.index(x, y)?];
        (id != 0).then_some(EntityId(id as u64))
    }

    /// The world position of the surface at pixel (`x`, `y`), if anything covers it.
    pub fn position_at(&self, x: u32, y: u32) -> Option<Vec3> {
        let i = self.index(x, y)?;
        (self.ids[i] != 0).then(|| Vec3::new(self.positions[i][0], self.positions[i][1], self.positions[i][2]))
    }

    /// The view depth (metres along the camera's forward axis) at pixel (`x`, `y`), if anything
    /// covers it.
    pub fn depth_at(&self, x: u32, y: u32) -> Option<f32> {
        let i = self.index(x, y)?;
        (self.ids[i] != 0).then_some(self.positions[i][3])
    }

    /// The triangle index at pixel (`x`, `y`) within its mesh part, when supported and covered.
    pub fn primitive_at(&self, x: u32, y: u32) -> Option<u32> {
        let i = self.index(x, y)?;
        if self.ids[i] == 0 {
            return None;
        }
        self.primitives.as_ref().map(|p| p[i])
    }

    /// Pixel count and bounding box per entity, ordered by id (deterministic).
    pub fn coverage(&self) -> BTreeMap<EntityId, PixelStats> {
        let mut out: BTreeMap<EntityId, PixelStats> = BTreeMap::new();
        for y in 0..self.height {
            let row = &self.ids[(y * self.width) as usize..((y + 1) * self.width) as usize];
            for (x, &id) in row.iter().enumerate() {
                if id == 0 {
                    continue;
                }
                let x = x as u32;
                let s = out.entry(EntityId(id as u64)).or_insert(PixelStats { pixels: 0, bbox: [x, y, x, y] });
                s.pixels += 1;
                s.bbox = [s.bbox[0].min(x), s.bbox[1].min(y), s.bbox[2].max(x), s.bbox[3].max(y)];
            }
        }
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdFrame {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    camera_fwd: [f32; 4],
}

struct IdTargets {
    size: (u32, u32),
    ids: wgpu::Texture,
    positions: wgpu::Texture,
    depth: wgpu::TextureView,
}

/// The ID pass's pipelines, targets and working lists, made on the first request.
pub(super) struct IdPass {
    layout: wgpu::BindGroupLayout,
    static_pipeline: wgpu::RenderPipeline,
    skinned_pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    /// Whether the shader writes `@builtin(primitive_index)`.
    primitives: bool,
    targets: Option<IdTargets>,
    indices: Vec<u32>,
    draws: Vec<Draw>,
}

impl IdPass {
    fn new(gpu: &Gpu, material_layout: &wgpu::BindGroupLayout) -> IdPass {
        let device = &gpu.device;
        let primitives = device.features().contains(wgpu::Features::PRIMITIVE_INDEX);
        let mut body = include_str!("../shaders/id.wgsl").to_string();
        let mut prefix = String::new();
        if primitives {
            prefix.push_str("enable primitive_index;\n");
            body = body.replace("/*PRIM_ARG*/", ", @builtin(primitive_index) prim: u32").replace("/*PRIM*/0u", "prim");
        }
        let source = format!("{prefix}{}\n{body}", include_str!("../shaders/common.wgsl"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ids"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let v = wgpu::ShaderStages::VERTEX;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ids"),
            entries: &[
                uniform_entry(0, vf, false),
                storage_entry(1, vf),
                storage_entry(2, v),
                storage_entry(3, v),
                storage_entry(6, v),
                storage_entry(9, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ids"),
            bind_group_layouts: &[Some(&layout), Some(material_layout)],
            immediate_size: 0,
        });
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<crate::resources::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 5 => Float32x4],
        };
        let skin_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<crate::resources::SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4],
        };
        let pipeline = |entry: &str, buffers: &[Option<wgpu::VertexBufferLayout<'_>>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                // Back faces culled, as in the lit pass, so a pick sees the faces it shows.
                primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_id"),
                    targets: &[Some(ID_FORMAT.into()), Some(POS_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let static_pipeline = pipeline("vs_id", &[Some(vertex_layout.clone())]);
        let skinned_pipeline = pipeline("vs_id_skinned", &[Some(vertex_layout), Some(skin_layout)]);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ids frame"),
            size: std::mem::size_of::<IdFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        IdPass {
            layout,
            static_pipeline,
            skinned_pipeline,
            uniform,
            primitives,
            targets: None,
            indices: Vec::new(),
            draws: Vec::new(),
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if self.targets.as_ref().is_some_and(|t| t.size == (w, h)) {
            return;
        }
        let tex = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let read = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        self.targets = Some(IdTargets {
            size: (w, h),
            ids: tex("ids", ID_FORMAT, read),
            positions: tex("id positions", POS_FORMAT, read),
            depth: tex("id depth", DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT)
                .create_view(&Default::default()),
        });
    }
}

impl Renderer {
    /// Which entity covers each pixel of `view` at `width` x `height`, and where: the ID buffer.
    ///
    /// Picks exactly what [`Renderer::capture`] draws at the same size: the camera pass's draw
    /// list after culling, with posed, skinned and morphed meshes where they are drawn and
    /// alpha-tested texels cut out as in the lit image. Shadow catchers don't pick (they are
    /// invisible receivers), and neither do Gaussian splats (they write no ids and hide nothing).
    ///
    /// With `solo`, only those entities are drawn, with nothing in front of them, so
    /// `1 - full.pixels / solo.pixels` is how much of an entity something else hides.
    ///
    /// Only gathers, culls and draws ids: no shadows, post, SSAO or UI. It leaves the lit render
    /// untouched (the next [`Renderer::render`] re-uploads everything it reads).
    pub fn capture_ids(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
        solo: Option<&[EntityId]>,
    ) -> Result<IdBuffer> {
        let (width, height) = (width.max(1), height.max(1));
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        // The levels of detail `render` draws at this size, or the ids wouldn't line up with it.
        let env = world.view::<velay_core::Environment>().values().first().cloned().unwrap_or_default();
        let scene_height = ((height as f32 * env.render_scale.clamp(0.25, 1.0)).round() as u32).max(1);
        let scene_width = ((width as f32 * env.render_scale.clamp(0.25, 1.0)).round() as u32).max(1);
        self.gather(gpu, world, None, LodView::new(view, (scene_width, scene_height), env.lod_pixels));
        self.res.settle_textures(&gpu.device, &gpu.queue, true);
        let aspect = width as f32 / height as f32;
        let view_proj = view.proj_matrix(aspect) * view.view_matrix();
        self.cull(&shadow::frustum_planes(view_proj), None, None, Vec4::ZERO);
        // The camera list is the only one the ID pass draws, so it is all that is reserved.
        self.reserve_buffers(&gpu.device, self.scratch.pass_indices[0].len());
        let s = &self.scratch;
        if !s.instances.is_empty() {
            gpu.queue.write_buffer(&self.instance_buf.buf, 0, bytemuck::cast_slice(&s.instances));
        }
        gpu.queue.write_buffer(&self.joint_buf.buf, 0, bytemuck::cast_slice(&s.joints));
        self.draw_ids(gpu, view, width, height, solo)
    }

    /// [`Renderer::capture`] and [`Renderer::capture_ids`] of the same frame, sharing one gather
    /// and cull: the image and the ID buffer line up pixel for pixel.
    pub fn capture_with_ids(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
        solo: Option<&[EntityId]>,
    ) -> Result<(image::RgbaImage, IdBuffer)> {
        let image = self.capture(gpu, world, view, width, height)?;
        // `render` left this frame's instances, joints and camera list in the GPU buffers.
        let ids = self.draw_ids(gpu, view, width.max(1), height.max(1), solo)?;
        Ok((image, ids))
    }

    /// Draws the gathered camera list (pass 0) into the ID targets and reads them back. Expects
    /// the instance and joint buffers to hold this gather; it writes its own draw indices.
    fn draw_ids(
        &mut self,
        gpu: &Gpu,
        view: &View,
        width: u32,
        height: u32,
        solo: Option<&[EntityId]>,
    ) -> Result<IdBuffer> {
        let device = &gpu.device;
        if self.ids.is_none() {
            self.ids = Some(IdPass::new(gpu, &self.res.material_layout));
        }
        let pass = self.ids.as_mut().expect("made above");
        pass.ensure_targets(device, width, height);

        // The camera list, narrowed to the solo entities (compared on the bits the pass stores).
        let s = &self.scratch;
        let mut solo_bits: Option<Vec<u32>> = solo.map(|ids| ids.iter().map(|e| e.0 as u32).collect());
        if let Some(b) = &mut solo_bits {
            b.sort_unstable();
        }
        pass.indices.clear();
        pass.draws.clear();
        for d in &s.pass_draws[0] {
            // A decal is a part of what it lies on, and hides nothing.
            if s.buckets[d.bucket as usize].laid > 0 {
                continue;
            }
            let first = pass.indices.len() as u32;
            let list = &s.pass_indices[0][d.first as usize..(d.first + d.count) as usize];
            match &solo_bits {
                None => pass.indices.extend_from_slice(list),
                Some(keep) => pass.indices.extend(
                    list.iter().filter(|&&i| keep.binary_search(&s.instances[i as usize].figure[3].to_bits()).is_ok()),
                ),
            }
            let count = pass.indices.len() as u32 - first;
            if count > 0 {
                pass.draws.push(Draw { bucket: d.bucket, first, count, clipped: false });
            }
        }
        // Ordered after any frame already submitted, so it never changes what that frame drew.
        if !pass.indices.is_empty() {
            gpu.queue.write_buffer(&self.index_buf.buf, 0, bytemuck::cast_slice(&pass.indices));
        }
        let aspect = width as f32 / height as f32;
        let frame = IdFrame {
            view_proj: (view.proj_matrix(aspect) * view.view_matrix()).to_cols_array_2d(),
            camera_pos: view.eye.extend(1.0).into(),
            camera_fwd: (view.rotation * Vec3::NEG_Z).extend(0.0).into(),
        };
        gpu.queue.write_buffer(&pass.uniform, 0, bytemuck::bytes_of(&frame));
        // Made per capture (cheap, and captures are rare): the storage buffers may have grown.
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ids"),
            layout: &pass.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pass.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.instance_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.index_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.joint_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.res.morph_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: self.instance_buf.buf.as_entire_binding() },
            ],
        });

        let targets = pass.targets.as_ref().expect("made above");
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ids") });
        {
            let ids_view = targets.ids.create_view(&Default::default());
            let pos_view = targets.positions.create_view(&Default::default());
            let clear = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ids"),
                color_attachments: &[clear(&ids_view), clear(&pos_view)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_bind_group(0, &bind_group, &[]);
            let mut skinned_bound: Option<bool> = None;
            let mut set_bound = u32::MAX;
            for d in &pass.draws {
                let b = &s.buckets[d.bucket as usize];
                if skinned_bound != Some(b.skinned) {
                    rp.set_pipeline(if b.skinned { &pass.skinned_pipeline } else { &pass.static_pipeline });
                    skinned_bound = Some(b.skinned);
                }
                // The base map, for the alpha cutoff.
                if set_bound != b.set {
                    rp.set_bind_group(1, self.res.set_bind_group(b.set), &[]);
                    set_bound = b.set;
                }
                super::draw_bucket(&mut rp, self.res.model(b.model), b, d.first, d.count);
            }
        }
        let ids_rb = Readback::copy(device, &mut enc, &targets.ids, 8, width, height);
        let pos_rb = Readback::copy(device, &mut enc, &targets.positions, 16, width, height);
        gpu.queue.submit([enc.finish()]);
        let id_bytes = ids_rb.read(device)?;
        let pos_bytes = pos_rb.read(device)?;

        let pairs: &[[u32; 2]] = bytemuck::cast_slice(&id_bytes);
        let ids = pairs.iter().map(|p| p[0]).collect();
        let primitives = pass.primitives.then(|| pairs.iter().map(|p| p[1]).collect());
        let positions = bytemuck::cast_slice::<u8, [f32; 4]>(&pos_bytes).to_vec();
        Ok(IdBuffer { width, height, ids, positions, primitives })
    }
}

/// A texture copied into a mappable buffer, rows padded to wgpu's copy alignment.
struct Readback {
    buf: wgpu::Buffer,
    row: u32,
    padded: u32,
    height: u32,
}

impl Readback {
    fn copy(
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        tex: &wgpu::Texture,
        texel: u32,
        width: u32,
        height: u32,
    ) -> Readback {
        let row = width * texel;
        let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ids readback"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        Readback { buf, row, padded, height }
    }

    /// Waits for the copy and returns the tightly packed rows.
    fn read(self, device: &wgpu::Device) -> Result<Vec<u8>> {
        let slice = self.buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        rx.recv()??;
        let data = slice.get_mapped_range()?;
        let mut out = Vec::with_capacity((self.row * self.height) as usize);
        for y in 0..self.height as usize {
            let start = y * self.padded as usize;
            out.extend_from_slice(&data[start..start + self.row as usize]);
        }
        drop(data);
        self.buf.unmap();
        Ok(out)
    }
}
