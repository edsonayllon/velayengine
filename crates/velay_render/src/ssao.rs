//! Screen-space ambient occlusion (`Environment.ssao`): contact shadows where separate assets
//! meet, which no asset's baked AO can know about. It reads the main pass's depth, so it costs
//! something only when it is on: the depth is kept (instead of discarded) and two fullscreen
//! passes run, one at half resolution. Off (the default), nothing changes.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};

const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SsaoUniform {
    /// proj[0][0], proj[1][1], near, far.
    proj: [f32; 4],
    /// radius (m), strength (0..1).
    params: [f32; 4],
}

fn pass<'e>(
    enc: &'e mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    timer: &GpuTimer,
) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ssao"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: timer.pass("ssao"),
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// What one SSAO run needs from the frame.
pub(crate) struct SsaoParams {
    pub p00: f32,
    pub p11: f32,
    pub near: f32,
    pub far: f32,
    pub radius: f32,
    pub strength: f32,
}

struct Sized {
    ao: wgpu::TextureView,
    ao_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

pub(crate) struct Ssao {
    ao_layout: wgpu::BindGroupLayout,
    apply_layout: wgpu::BindGroupLayout,
    ao_pipeline: wgpu::RenderPipeline,
    apply_pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    sized: Option<Sized>,
}

impl Ssao {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> Ssao {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao"),
            // The scene's depth is a multisampled texture unless edges are drawn with one sample.
            source: wgpu::ShaderSource::Wgsl(
                if multisampled {
                    include_str!("shaders/ssao.wgsl").into()
                } else {
                    include_str!("shaders/ssao.wgsl").replace("texture_depth_multisampled_2d", "texture_depth_2d").into()
                },
            ),
        });
        let f = wgpu::ShaderStages::FRAGMENT;
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: f,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // The AO target can't be sampled in the pass that writes it: two layouts.
        let ao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
                uniform_entry,
            ],
        });
        let apply_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao apply"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: f,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str, target: wgpu::ColorTargetState| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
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
                    entry_point: Some(entry),
                    targets: &[Some(target)],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let ao_pipeline = pipeline(&ao_layout, "fs_ao", AO_FORMAT.into());
        // dst * src: the HDR image times the occlusion multiplier.
        let multiply = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Src,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let apply_pipeline = pipeline(
            &apply_layout,
            "fs_apply",
            wgpu::ColorTargetState { format: hdr, blend: Some(multiply), write_mask: wgpu::ColorWrites::ALL },
        );
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao"),
            size: std::mem::size_of::<SsaoUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssao"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ssao { ao_layout, apply_layout, ao_pipeline, apply_pipeline, uniform, sampler, sized: None }
    }

    /// (Re)creates the half-resolution AO target for a `w`×`h` frame whose depth is `depth`.
    pub fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::TextureView, w: u32, h: u32) {
        let (aw, ah) = ((w / 2).max(1), (h / 2).max(1));
        let ao = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ssao"),
                size: wgpu::Extent3d { width: aw, height: ah, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: AO_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let ao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao"),
            layout: &self.ao_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
            ],
        });
        let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao apply"),
            layout: &self.apply_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ao) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.sized = Some(Sized { ao, ao_bg, apply_bg });
    }

    /// Computes AO from the depth and multiplies it into `hdr`.
    pub fn run(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        p: &SsaoParams,
        timer: &GpuTimer,
    ) {
        let Some(s) = &self.sized else { return };
        let u = SsaoUniform {
            proj: [p.p00, p.p11, p.near, p.far],
            params: [p.radius.max(0.01), p.strength.clamp(0.0, 1.0), 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        {
            let mut ps = pass(enc, &s.ao, wgpu::LoadOp::Clear(wgpu::Color::WHITE), timer);
            ps.set_pipeline(&self.ao_pipeline);
            ps.set_bind_group(0, &s.ao_bg, &[]);
            ps.draw(0..3, 0..1);
        }
        let mut ps = pass(enc, hdr, wgpu::LoadOp::Load, timer);
        ps.set_pipeline(&self.apply_pipeline);
        ps.set_bind_group(0, &s.apply_bg, &[]);
        ps.draw(0..3, 0..1);
    }
}
