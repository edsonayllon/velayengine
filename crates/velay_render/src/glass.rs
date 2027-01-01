//! Clear things (`Surface::glass`). They are drawn after the rest of the scene, over a copy of its
//! picture that they look things up in, bent: into an image of their own with the scene's own samples a
//! pixel, so their edges are as smooth as any, and that is laid over the picture. The scene's depth is
//! left as it was, so what flies behind a window, and the lens, still know what is out there. In a world
//! with nothing clear nothing of this is made.

use crate::timing::GpuTimer;

/// Most levels of the picture behind, each half the last: what frosted glass is looked up in.
const LEVELS: u32 = 8;

/// As mip.wgsl's own, but one glint past what a half float holds doesn't whiten all around it.
const HALVE: &str = "
@fragment
fn fs_halve(i: Out) -> @location(0) vec4f {
    return clamp(textureSampleLevel(tex, samp, i.uv, 0.0), vec4f(0.0), vec4f(6e4));
}
";

struct Sized {
    size: (u32, u32),
    behind: wgpu::Texture,
    /// Each level by itself, and what makes it from the one before.
    levels: Vec<(wgpu::TextureView, Option<wgpu::BindGroup>)>,
    group: wgpu::BindGroup,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    drawn: wgpu::TextureView,
    lay: wgpu::BindGroup,
}

pub(crate) struct GlassPass {
    hdr: wgpu::TextureFormat,
    sampler: wgpu::Sampler,
    halve: wgpu::RenderPipeline,
    lay: wgpu::RenderPipeline,
    sized: Option<Sized>,
}

/// What a clear thing's shader reads besides the scene's: the picture behind it (glass.rs).
pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry =
        |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("behind glass"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ],
    })
}

impl GlassPass {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, layout: &wgpu::BindGroupLayout) -> GlassPass {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("behind glass"),
            source: wgpu::ShaderSource::Wgsl(format!("{}{HALVE}", include_str!("shaders/mip.wgsl")).into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("behind glass"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let over =
            |src, dst| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation: wgpu::BlendOperation::Add };
        let pipeline = |entry, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("behind glass"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format: hdr, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        GlassPass {
            hdr,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("behind glass"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            halve: pipeline("fs_halve", None),
            // (Where glass covers part of a pixel its colour has been taken that much of. The picture's
            // alpha stays as it is.)
            lay: pipeline(
                "fs_main",
                Some(wgpu::BlendState {
                    color: over(wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha),
                    alpha: over(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
                }),
            ),
            sized: None,
        }
    }

    /// The scene's picture and depth are other images now, or nothing is clear any more.
    pub fn forget_targets(&mut self) {
        self.sized = None;
    }

    /// Draws the clear things with `draw` over `hdr`, the scene's picture, whose depth is `depth`. `msaa` is
    /// an image of as many samples as that has, free to be drawn into, where it has several. `draw` is
    /// given what they read of the picture, for bind group 2.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        layout: &wgpu::BindGroupLayout,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        depth: &wgpu::Texture,
        msaa: Option<&wgpu::TextureView>,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>, &wgpu::BindGroup),
    ) {
        let size = (hdr.0.width(), hdr.0.height());
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.targets(device, layout, size, depth));
        }
        let s = self.sized.as_ref().unwrap();
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(hdr.0.as_image_copy(), s.behind.as_image_copy(), whole);
        enc.copy_texture_to_texture(depth.as_image_copy(), s.depth.as_image_copy(), whole);
        let full = |enc: &mut wgpu::CommandEncoder, view, load, pipeline, group: &wgpu::BindGroup| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("behind glass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("glass"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        for (view, from) in &s.levels {
            if let Some(from) = from {
                full(enc, view, clear, &self.halve, from);
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa.unwrap_or(&s.drawn),
                    depth_slice: None,
                    resolve_target: msaa.map(|_| &s.drawn),
                    ops: wgpu::Operations {
                        load: clear,
                        store: if msaa.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("glass"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw(&mut pass, &s.group);
        }
        full(enc, hdr.1, wgpu::LoadOp::Load, &self.lay, &s.lay);
    }

    fn targets(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        size: (u32, u32),
        scene_depth: &wgpu::Texture,
    ) -> Sized {
        let image = |label, levels, samples, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: levels,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        use wgpu::TextureUsages as U;
        let count = LEVELS.min(size.0.max(size.1).ilog2() + 1);
        let read = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let behind = image("behind glass", count, 1, self.hdr, read | U::COPY_DST);
        let group = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("behind glass"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            })
        };
        let mut levels: Vec<(wgpu::TextureView, Option<wgpu::BindGroup>)> = Vec::new();
        for level in 0..count {
            let view = behind.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let from = levels.last().map(|(above, _)| group(above));
            levels.push((view, from));
        }
        let depth = image(
            "depth of glass",
            1,
            scene_depth.sample_count(),
            scene_depth.format(),
            U::RENDER_ATTACHMENT | U::COPY_DST,
        );
        let drawn = image("glass", 1, 1, self.hdr, read).create_view(&Default::default());
        Sized {
            size,
            group: group(&behind.create_view(&Default::default())),
            levels,
            behind,
            depth_view: depth.create_view(&Default::default()),
            depth,
            lay: group(&drawn),
            drawn,
        }
    }
}
