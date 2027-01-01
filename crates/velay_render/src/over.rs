//! Lays a picture made elsewhere (a traced one, path.rs) over the solid things of the scene as drawn, before
//! splats, silhouettes and shadow catchers, the weather, the lens and the interface.

use crate::path::Traced;
use wgpu::util::DeviceExt;

/// The picture on the GPU, and what draws it.
pub(crate) struct Over {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
}

impl Over {
    /// `keep` says which pixels stay as they are drawn, `into` the formats and samples of the pass it is drawn in.
    pub fn new(
        gpu: &crate::Gpu,
        into: (wgpu::TextureFormat, wgpu::TextureFormat, u32),
        t: &Traced,
        keep: impl Fn(usize) -> bool,
    ) -> Over {
        let device = &gpu.device;
        let (format, depth, samples) = into;
        let none = [0u16; 4];
        let texels: Vec<[u16; 4]> =
            (t.light.iter().enumerate()).map(|(i, c)| if keep(i) { none } else { c.map(crate::ibl::f16) }).collect();
        let texture = device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("traced"),
                size: wgpu::Extent3d { width: t.width, height: t.height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texels),
        );
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/over.wgsl"));
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("traced over"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_over"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_over"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("traced over"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        Over { pipeline, group }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
