//! Light shafts (`Environment::light_shafts`): the sun lighting the air, broken where something
//! throws its shadow through it. A pass at half the frame's size walks from the eye to what each
//! pixel shows, asking the sun's shadow maps at each step whether the air there is lit; a second
//! smooths that and adds it to the lit image. Off (the default), nothing runs.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};

/// How much light, and how far off what the pixel shows is.
const AIR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// What one run needs from the frame.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ShaftsUniform {
    pub inv_view_proj: [[f32; 4]; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    pub cascade_splits: [f32; 4],
    /// xyz the eye, w how many cascades there are
    pub eye: [f32; 4],
    /// xyz the way the camera looks, w how far to walk (metres)
    pub forward: [f32; 4],
    /// xyz the way the sun's light goes, w `Environment::light_shafts`
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    /// x the height ground fog lies up to, y the metres it thins over (0: the air is alike at
    /// every height)
    pub mist: [f32; 4],
}

struct Sized {
    air: wgpu::TextureView,
    march_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

pub(crate) struct Shafts {
    march_layout: wgpu::BindGroupLayout,
    apply_layout: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    apply: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    size: (u32, u32),
    sized: Option<Sized>,
}

impl Shafts {
    /// `multisampled`: the scene's depth holds several samples a pixel.
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> Shafts {
        let source = include_str!("shaders/shafts.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shafts"),
            source: wgpu::ShaderSource::Wgsl(if multisampled {
                source.into()
            } else {
                source.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()
            }),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type, view_dimension, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        };
        use wgpu::{TextureSampleType as T, TextureViewDimension as D};
        let depth = entry(0, texture(T::Depth, D::D2, multisampled));
        let uniform_entry = entry(
            1,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        );
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let march_layout = layout(
            "shafts",
            &[
                depth,
                uniform_entry,
                entry(2, texture(T::Depth, D::D2Array, false)),
                entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            ],
        );
        let apply_layout = layout(
            "shafts apply",
            &[depth, uniform_entry, entry(4, texture(T::Float { filterable: false }, D::D2, false))],
        );
        let pipeline = |layout: &wgpu::BindGroupLayout, name: &str, target: wgpu::ColorTargetState| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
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
                    entry_point: Some(name),
                    targets: &[Some(target)],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let march = pipeline(&march_layout, "fs_march", AIR_FORMAT.into());
        let add =
            |src, dst| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation: wgpu::BlendOperation::Add };
        let apply = pipeline(
            &apply_layout,
            "fs_apply",
            wgpu::ColorTargetState {
                format: hdr,
                blend: Some(wgpu::BlendState {
                    color: add(wgpu::BlendFactor::One, wgpu::BlendFactor::One),
                    alpha: add(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
                }),
                write_mask: wgpu::ColorWrites::ALL,
            },
        );
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shafts"),
            size: std::mem::size_of::<ShaftsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Shafts { march_layout, apply_layout, march, apply, uniform, size: (1, 1), sized: None }
    }

    /// The frame is now `w`×`h`: what was made for the last size is dropped, and made again when
    /// a frame next has shafts.
    pub fn resize(&mut self, w: u32, h: u32) {
        self.size = ((w / 2).max(1), (h / 2).max(1));
        self.sized = None;
    }

    /// Walks the air and adds its light to `hdr`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        shadows: (&wgpu::TextureView, &wgpu::Sampler),
        u: &ShaftsUniform,
        timer: &GpuTimer,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(u));
        let s = self.sized.get_or_insert_with(|| {
            let air = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("shafts"),
                    size: wgpu::Extent3d { width: self.size.0, height: self.size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: AIR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let depth = wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) };
            let uniform = wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() };
            let march_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shafts"),
                layout: &self.march_layout,
                entries: &[
                    depth.clone(),
                    uniform.clone(),
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(shadows.0) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(shadows.1) },
                ],
            });
            let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shafts apply"),
                layout: &self.apply_layout,
                entries: &[
                    depth,
                    uniform,
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&air) },
                ],
            });
            Sized { air, march_bg, apply_bg }
        });
        for (view, load, pipeline, bg) in [
            (&s.air, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), &self.march, &s.march_bg),
            (hdr, wgpu::LoadOp::Load, &self.apply, &s.apply_bg),
        ] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shafts"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("shafts"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
