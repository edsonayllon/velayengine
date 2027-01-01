//! Light that travels under skin, over the picture (`Environment::skin_scatter`): what is skin
//! (`extras.subsurface` in a model file) is drawn once more, each pixel saying how much light falls on it, without what it
//! mirrors (the scene shader's `skin` variant); that light is spread, red the farthest, and its change laid into the
//! picture. So a nose's shadow ends in red and pores are soft, while the skin's own colour and its shine stay sharp.
//! (After Jimenez et al., Separable Subsurface Scattering, 2015, with a bell for each colour.) Off, nothing of it is
//! made.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};

/// Metres past which the light under anything's skin is not followed.
pub(crate) const MOST: f32 = 1.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SkinUniform {
    /// Near, far, 1 without perspective, pixels a metre spans one metre away.
    pub lens: [f32; 4],
    /// Metres the light goes.
    pub reach: [f32; 4],
}

struct Sized {
    size: (u32, u32),
    /// The light on it, its colour, and what of the light `fs_across` has spread.
    made: [wgpu::TextureView; 3],
    depth: wgpu::TextureView,
    groups: [wgpu::BindGroup; 2],
}

pub(crate) struct SkinPass {
    multisampled: bool,
    hdr: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    passes: [wgpu::RenderPipeline; 2],
    sized: Option<Sized>,
}

impl SkinPass {
    pub fn new(
        device: &wgpu::Device,
        hdr: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        multisampled: bool,
    ) -> SkinPass {
        let text = include_str!("shaders/skin.wgsl");
        let text =
            if multisampled { text.into() } else { text.replace("texture_depth_multisampled_2d", "texture_depth_2d") };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin"),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let image = |sample_type, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        };
        let float = image(wgpu::TextureSampleType::Float { filterable: true }, false);
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skin"),
            entries: &[
                entry(0, uniform),
                entry(1, float),
                entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(3, float),
                entry(4, image(wgpu::TextureSampleType::Depth, false)),
                entry(5, float),
                entry(6, image(wgpu::TextureSampleType::Depth, multisampled)),
            ],
        });
        let whole = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skin"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let one = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let change = wgpu::ColorTargetState {
            format: hdr,
            blend: Some(wgpu::BlendState { color: one, alpha: one }),
            write_mask: wgpu::ColorWrites::COLOR,
        };
        let passes =
            [("fs_across", hdr.into()), ("fs_down", change)].map(|(fs, target): (&str, wgpu::ColorTargetState)| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(fs),
                    layout: Some(&whole),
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
                    cache: crate::kept::store(device).as_ref(),
                })
            });
        SkinPass {
            multisampled,
            hdr,
            depth,
            layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("skin"),
                size: std::mem::size_of::<SkinUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("skin"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            passes,
            sized: None,
        }
    }

    /// Whether the scene's depth it reads has several samples a pixel.
    pub fn multisampled(&self) -> bool {
        self.multisampled
    }

    /// The scene's depth is another image now.
    pub fn forget_targets(&mut self) {
        self.sized = None;
    }

    /// Changes the light on the skin in `hdr`, the lit scene of `size`, whose depth is `scene_depth`. `draw` draws
    /// what is skin with the scene shader's `skin` variant.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        size: (u32, u32),
        scene_depth: &wgpu::TextureView,
        uniform: &SkinUniform,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.targets(device, size, scene_depth));
        }
        let s = self.sized.as_ref().unwrap();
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
                label: Some("light on skin"),
                color_attachments: &[onto(&s.made[0], empty), onto(&s.made[1], empty)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("skin"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            draw(&mut pass);
        }
        for (i, (view, load)) in [(&s.made[2], empty), (hdr, wgpu::LoadOp::Load)].into_iter().enumerate() {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("light under skin"),
                color_attachments: &[onto(view, load)],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("skin"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.passes[i]);
            pass.set_bind_group(0, &s.groups[i], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn targets(&self, device: &wgpu::Device, size: (u32, u32), scene_depth: &wgpu::TextureView) -> Sized {
        let image = |format| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("skin"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let made = [self.hdr; 3].map(image);
        let depth = image(self.depth);
        let groups = [&made[0], &made[2]].map(|light| {
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("skin"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    view(1, light),
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    view(3, &made[1]),
                    view(4, &depth),
                    view(5, &made[0]),
                    view(6, scene_depth),
                ],
            })
        });
        Sized { size, made, depth, groups }
    }
}
