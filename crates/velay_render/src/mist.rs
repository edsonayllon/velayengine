//! Ground mist (`Environment::mist`): banks of droplets lying in the low ground and drifting. One
//! pass at a quarter of the frame's size walks each pixel's way through the layer, a second
//! smooths that, a third softens it as the lens does what it lies among, and a fourth lays it over
//! the frame. It is drawn after the still scene is kept, as
//! particles are, so mist may drift over a view that otherwise costs next to nothing. Without
//! mist, nothing here is made or run.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};

/// How much the mist hides, how much sunlight it sends, and how far off what the pixel shows is.
const AIR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The walk's size: the frame's over this.
const SHARE: u32 = 4;

/// What one run needs from the frame (`Mist` in mist.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct MistUniform {
    pub inv_view_proj: [[f32; 4]; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    pub cascade_splits: [f32; 4],
    pub eye: [f32; 4],
    pub forward: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub ambient: [f32; 4],
    pub layer: [f32; 4],
    pub field: [f32; 4],
    pub clear: [f32; 4],
    /// x how far off the lens's blur begins, y its widest disc as a share of the picture's height
    /// (made pixels of the walk in [`MistPass::run`]).
    pub lens: [f32; 4],
    /// xy the camera's near and far planes
    pub planes: [f32; 4],
}

/// The frame's images the mist reads.
pub(crate) struct MistInputs<'a> {
    /// The frame's.
    pub size: (u32, u32),
    pub depth: &'a wgpu::TextureView,
    pub shadows: (&'a wgpu::TextureView, &'a wgpu::Sampler),
    pub noise: (&'a wgpu::TextureView, &'a wgpu::Sampler),
}

struct Sized {
    /// The depth these read. The frame's images are made anew when it changes size.
    depth: wgpu::TextureView,
    air: [wgpu::TextureView; 2],
    march: wgpu::BindGroup,
    smooth: wgpu::BindGroup,
    lens: wgpu::BindGroup,
    apply: wgpu::BindGroup,
}

pub(crate) struct MistPass {
    layouts: [wgpu::BindGroupLayout; 3],
    /// March, smooth, lens, apply.
    pipelines: [wgpu::RenderPipeline; 4],
    uniform: wgpu::Buffer,
    /// Blends the walk's pixels, held at the frame's edge.
    sampler: wgpu::Sampler,
    multisampled: bool,
    sized: Option<Sized>,
}

impl MistPass {
    /// `multisampled`: the scene's depth holds several samples a pixel.
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> MistPass {
        let source = include_str!("shaders/mist.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mist"),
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
        let uniform = entry(
            1,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        );
        let air = entry(6, texture(T::Float { filterable: true }, D::D2, false));
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let layouts = [
            layout(
                "mist",
                &[
                    depth,
                    uniform,
                    entry(2, texture(T::Depth, D::D2Array, false)),
                    entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                    entry(4, texture(T::Float { filterable: true }, D::D3, false)),
                    entry(5, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            ),
            layout("mist smooth", &[uniform, air]),
            layout(
                "mist apply",
                &[depth, uniform, entry(5, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)), air],
            ),
        ];
        let over = |src| wgpu::BlendComponent {
            src_factor: src,
            dst_factor: if src == wgpu::BlendFactor::One {
                wgpu::BlendFactor::OneMinusSrcAlpha
            } else {
                wgpu::BlendFactor::One
            },
            operation: wgpu::BlendOperation::Add,
        };
        let laid = wgpu::ColorTargetState {
            format: hdr,
            // The frame's own alpha is left as it is.
            blend: Some(wgpu::BlendState { color: over(wgpu::BlendFactor::One), alpha: over(wgpu::BlendFactor::Zero) }),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let pipelines = [
            ("fs_march", 0, AIR_FORMAT.into()),
            ("fs_smooth", 1, AIR_FORMAT.into()),
            ("fs_lens", 1, AIR_FORMAT.into()),
            ("fs_apply", 2, laid),
        ];
        let pipelines = pipelines.map(|(name, k, target): (_, usize, wgpu::ColorTargetState)| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&layouts[k])],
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
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mist"),
            size: std::mem::size_of::<MistUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mist"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        MistPass { layouts, pipelines, uniform, sampler, multisampled, sized: None }
    }

    /// Whether it reads a depth of several samples a pixel.
    pub fn multisampled(&self) -> bool {
        self.multisampled
    }

    /// Works out the mist, for [`MistPass::lay`] to draw.
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        from: &MistInputs,
        u: &MistUniform,
        timer: &GpuTimer,
    ) {
        let mut u = *u;
        if self.sized.as_ref().is_some_and(|s| s.depth != *from.depth) {
            self.sized = None;
        }
        let size = (from.size.0.div_ceil(SHARE).max(1), from.size.1.div_ceil(SHARE).max(1));
        u.lens[1] *= size.1 as f32;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let s = self.sized.get_or_insert_with(|| {
            let air = [(); 2].map(|_| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("mist"),
                        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: AIR_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            });
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            let sampler = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Sampler(v) };
            let uniform = wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() };
            let group = |k: usize, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mist"),
                    layout: &self.layouts[k],
                    entries,
                })
            };
            let march = group(
                0,
                &[
                    view(0, from.depth),
                    uniform.clone(),
                    view(2, from.shadows.0),
                    sampler(3, from.shadows.1),
                    view(4, from.noise.0),
                    sampler(5, from.noise.1),
                ],
            );
            let smooth = group(1, &[uniform.clone(), view(6, &air[0])]);
            let lens = group(1, &[uniform.clone(), view(6, &air[1])]);
            let apply = group(2, &[view(0, from.depth), uniform, sampler(5, &self.sampler), view(6, &air[0])]);
            Sized { depth: from.depth.clone(), air, march, smooth, lens, apply }
        });
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        for (view, pipeline, group) in [
            (&s.air[0], &self.pipelines[0], &s.march),
            (&s.air[1], &self.pipelines[1], &s.smooth),
            (&s.air[0], &self.pipelines[2], &s.lens),
        ] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mist"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: clear, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("mist"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Draws the mist over the lit frame, in the pass its particles are drawn in: a phone's GPU
    /// loads and stores the whole frame for every pass over it.
    pub fn lay(&self, pass: &mut wgpu::RenderPass) {
        if let Some(s) = &self.sized {
            pass.set_pipeline(&self.pipelines[3]);
            pass.set_bind_group(0, &s.apply, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
