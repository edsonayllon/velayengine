//! Reflections of what is on the screen (`Environment::screen_reflections`): polished surfaces
//! mirror the things around them as they stand this frame, moving ones too. The scene's polished
//! surfaces are drawn once more, each pixel saying which way it mirrors and how strongly (the scene
//! shader's `gather` variant, so normal maps, puddles, varnish and the rest count as they do in the
//! picture); then a ray is followed across the picture's depth from each. Where it finds nothing,
//! the reflection stays what it was: a baked room's ([`crate::MirrorCube`]) or the sky's.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

/// The gathered images: the way each pixel mirrors and its roughness, how much it sends on, and
/// what it mirrors already.
pub(crate) const GATHERED: [wgpu::TextureFormat; 3] = [wgpu::TextureFormat::Rgba16Float; 3];
/// Levels of the picture's halves, for rough reflections.
const LEVELS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlanceUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    lens: [f32; 4],
}

/// This frame's camera, for [`Glance::run`].
pub(crate) struct GlanceView {
    pub view_proj: Mat4,
    /// The camera's place, or the way it looks if it has no perspective.
    pub eye: glam::Vec3,
    pub ortho: bool,
    pub near: f32,
    pub far: f32,
    /// The projection's y scale.
    pub p11: f32,
    pub strength: f32,
}

struct Sized {
    size: (u32, u32),
    gathered: [wgpu::TextureView; 3],
    depth: wgpu::TextureView,
    picture: wgpu::Texture,
    levels: Vec<wgpu::TextureView>,
    /// Reads each level but the last, to make the next.
    halves: Vec<wgpu::BindGroup>,
    group: wgpu::BindGroup,
}

pub(crate) struct Glance {
    half_layout: wgpu::BindGroupLayout,
    layout: wgpu::BindGroupLayout,
    half: wgpu::RenderPipeline,
    glance: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    hdr: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    sized: Option<Sized>,
}

impl Glance {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, depth_format: wgpu::TextureFormat) -> Glance {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("screen reflections"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/glance.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let image = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let float = image(wgpu::TextureSampleType::Float { filterable: true });
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let half_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("screen reflections, halving"),
            entries: &[entry(1, float), entry(2, sampler)],
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("screen reflections"),
            entries: &[
                entry(0, uniform),
                entry(1, float),
                entry(2, sampler),
                entry(3, image(wgpu::TextureSampleType::Depth)),
                entry(4, float),
                entry(5, float),
                entry(6, float),
            ],
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, fs: &str, target: wgpu::ColorTargetState| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(fs),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(target)],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let one = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        // What is added is the change: less than nothing where the thing met is darker than the sky.
        let change = wgpu::ColorTargetState {
            format: hdr,
            blend: Some(wgpu::BlendState { color: one, alpha: one }),
            write_mask: wgpu::ColorWrites::COLOR,
        };
        Glance {
            half: pipeline(&half_layout, "fs_half", hdr.into()),
            glance: pipeline(&layout, "fs_glance", change),
            half_layout,
            layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("screen reflections"),
                size: std::mem::size_of::<GlanceUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("screen reflections"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            hdr,
            depth_format,
            sized: None,
        }
    }

    /// Makes the images for a scene of `size`, unless they are there.
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.sized.as_ref().is_some_and(|s| s.size == size) {
            return;
        }
        let (drawn, read) = (wgpu::TextureUsages::RENDER_ATTACHMENT, wgpu::TextureUsages::TEXTURE_BINDING);
        let make = |label, format, levels, more| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: drawn | read | more,
                view_formats: &[],
            })
        };
        let gathered = GATHERED
            .map(|f| make("gathered reflections", f, 1, wgpu::TextureUsages::empty()).create_view(&Default::default()));
        let depth =
            make("gathered depth", self.depth_format, 1, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let count = LEVELS.min(32 - size.0.max(size.1).leading_zeros());
        let picture = make("picture to mirror", self.hdr, count, wgpu::TextureUsages::COPY_DST);
        let levels: Vec<wgpu::TextureView> = (0..count)
            .map(|l| {
                picture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let sampler = wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) };
        let halves = levels[..levels.len() - 1]
            .iter()
            .map(|l| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("screen reflections, halving"),
                    layout: &self.half_layout,
                    entries: &[view(1, l), sampler.clone()],
                })
            })
            .collect();
        let whole = picture.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("screen reflections"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                view(1, &whole),
                sampler.clone(),
                view(3, &depth),
                view(4, &gathered[0]),
                view(5, &gathered[1]),
                view(6, &gathered[2]),
            ],
        });
        self.sized = Some(Sized { size, gathered, depth, picture, levels, halves, group });
    }

    /// Lays the screen's own reflections into `hdr`, the lit scene. `draw` draws its surfaces with
    /// the scene shader's `gather` variant.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        v: &GlanceView,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let Some(s) = &self.sized else { return };
        let u = GlanceUniform {
            view_proj: v.view_proj.to_cols_array_2d(),
            inv_view_proj: v.view_proj.inverse().to_cols_array_2d(),
            eye: v.eye.extend(if v.ortho { 1.0 } else { 0.0 }).into(),
            lens: [v.near, v.far, v.strength, v.p11 * s.size.1 as f32 * 0.5],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let onto = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })
        };
        let empty = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gather reflections"),
                color_attachments: &s.gathered.each_ref().map(|g| onto(g, empty)),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("screen reflections"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw(&mut pass);
        }
        enc.copy_texture_to_texture(
            hdr.0.as_image_copy(),
            s.picture.as_image_copy(),
            wgpu::Extent3d { width: s.size.0, height: s.size.1, depth_or_array_layers: 1 },
        );
        let mut flat = |view, load, pipeline, group| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen reflections"),
                color_attachments: &[onto(view, load)],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("screen reflections"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        for (level, group) in s.levels[1..].iter().zip(&s.halves) {
            flat(level, empty, &self.half, group);
        }
        flat(hdr.1, wgpu::LoadOp::Load, &self.glance, &s.group);
    }
}
