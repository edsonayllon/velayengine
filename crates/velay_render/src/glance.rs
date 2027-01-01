//! Reflections of what is on the screen (`Environment::screen_reflections`): polished surfaces
//! mirror the things around them as they stand this frame, moving ones too. The scene's polished
//! surfaces are drawn once more, each pixel saying which way it mirrors and how strongly (the scene
//! shader's `gather` variant, so normal maps, puddles, varnish and the rest count as they do in the
//! picture); then a ray is followed across the picture's depth from each. Where it finds nothing,
//! the reflection stays what it was: a baked room's ([`crate::MirrorCube`]) or the sky's.
//!
//! With `Environment::scattered_reflections` each pixel's ray goes a way of its own, as the surface's roughness has
//! it, over a pyramid of the picture's nearest depths, and another pass gathers what the rays around a pixel found.
//!
//! With `RayTracing::reflections` a pass between the two traces the rays that found nothing on the screen through the
//! scene itself (shaders/glance_hits.wgsl).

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
    more: [f32; 4],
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
    /// Each pixel looks a way of its own, another one each frame: this is the frame's number. `None`: all look
    /// straight where they mirror.
    pub scattered: Option<u32>,
    /// The screen is looked over first (`Environment::screen_reflections`). Without it every ray is traced.
    pub on_screen: bool,
}

/// What the rays that leave the screen are traced with (`RayTracing::reflections`).
pub(crate) struct Traces<'a> {
    /// Which variant of the scene's shader.
    pub parts: u32,
    pub frame: &'a wgpu::BindGroup,
    pub met: &'a wgpu::BindGroup,
}

/// The passes of `scattered_reflections`.
struct Scattered {
    layout: wgpu::BindGroupLayout,
    nearest_first: wgpu::RenderPipeline,
    nearest: wgpu::RenderPipeline,
    look: wgpu::RenderPipeline,
    gather: wgpu::RenderPipeline,
    /// Traces what the screen didn't show, for each variant of the scene's shader met so far.
    traced: Vec<(u32, wgpu::RenderPipeline)>,
    sized: Option<ScatteredSized>,
}

/// Their images.
struct ScatteredSized {
    /// The nearest depths, each level of half as many squares as the last.
    nearest: Vec<wgpu::TextureView>,
    /// What each pixel's ray found, and the way it went.
    found: [wgpu::TextureView; 2],
    /// The same with what was traced, and what gathers that.
    traced: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    /// What makes each level but the first reads; then what the rays read, and what gathers them.
    groups: Vec<wgpu::BindGroup>,
}

/// What is added to the picture is the change: less than nothing where the thing met is darker than the sky.
fn change(hdr: wgpu::TextureFormat) -> Target {
    let one = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    Target {
        format: hdr,
        blend: Some(wgpu::BlendState { color: one, alpha: one }),
        write_mask: wgpu::ColorWrites::COLOR,
    }
}

/// Depths to compare: a colour format, for the levels to be drawn.
const NEAREST: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

impl Scattered {
    fn new(device: &wgpu::Device, shader: &wgpu::ShaderModule, first: &wgpu::BindGroupLayout, onto: Target) -> Self {
        let entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scattered reflections"),
            entries: &[entry(0), entry(1)],
        });
        let both = [Some(first), Some(&layout)];
        let found = onto.format;
        Scattered {
            nearest_first: pipeline(device, shader, &both[..1], "fs_nearest_first", &[Some(NEAREST.into())]),
            nearest: pipeline(device, shader, &both, "fs_nearest", &[Some(NEAREST.into())]),
            look: pipeline(device, shader, &both, "fs_scattered", &[Some(found.into()), Some(found.into())]),
            gather: pipeline(device, shader, &both, "fs_gathered", &[Some(onto)]),
            layout,
            traced: Vec::new(),
            sized: None,
        }
    }

    fn targets(
        &self,
        device: &wgpu::Device,
        size: (u32, u32),
        hdr: wgpu::TextureFormat,
        traces: bool,
    ) -> ScatteredSized {
        let image = |format, levels| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scattered reflections"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        // (Down to a square of 64 pixels: larger ones are seldom empty.)
        let levels = 7.min(32 - size.0.min(size.1).leading_zeros());
        let pyramid = image(NEAREST, levels);
        let nearest: Vec<_> = (0..levels)
            .map(|l| {
                pyramid.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let found = [(); 2].map(|_| image(hdr, 1).create_view(&Default::default()));
        let whole = pyramid.create_view(&Default::default());
        let group = |a: &wgpu::TextureView, b: &wgpu::TextureView| {
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scattered reflections"),
                layout: &self.layout,
                entries: &[view(0, a), view(1, b)],
            })
        };
        // (The first ones have no use for a second, and are given the first twice.)
        let mut groups: Vec<_> = nearest[..nearest.len() - 1].iter().map(|l| group(l, l)).collect();
        groups.extend([group(&whole, &whole), group(&found[0], &found[1])]);
        let traced = traces.then(|| {
            let view = image(hdr, 1).create_view(&Default::default());
            let gathers = group(&view, &found[1]);
            (view, gathers)
        });
        ScatteredSized { nearest, found, traced, groups }
    }
}

type Target = wgpu::ColorTargetState;

fn onto(view: &wgpu::TextureView, load: wgpu::LoadOp<wgpu::Color>) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
    })
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    fs: &str,
    targets: &[Option<Target>],
) -> wgpu::RenderPipeline {
    pipeline_from(device, shader, groups, ("vs_main", fs), targets)
}

fn pipeline_from(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    (vs, fs): (&str, &str),
    targets: &[Option<Target>],
) -> wgpu::RenderPipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(fs),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            targets,
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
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
    shader: wgpu::ShaderModule,
    scattered: Option<Scattered>,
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
        Glance {
            half: pipeline(device, &shader, &[Some(&half_layout)], "fs_half", &[Some(hdr.into())]),
            glance: pipeline(device, &shader, &[Some(&layout)], "fs_glance", &[Some(change(hdr))]),
            shader,
            scattered: None,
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

    /// Makes ready to trace what the screen doesn't show. `scene` makes the scene's shader with the text it is given
    /// after it, in the variant `parts`.
    pub fn prepare_traces(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        (frame, met): (&wgpu::BindGroupLayout, &wgpu::BindGroupLayout),
        scene: impl FnOnce(&str) -> String,
    ) {
        let scattered =
            self.scattered.get_or_insert_with(|| Scattered::new(device, &self.shader, &self.layout, change(self.hdr)));
        if scattered.traced.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("traced reflections"),
            source: wgpu::ShaderSource::Wgsl(
                scene(concat!(include_str!("shaders/hits.wgsl"), include_str!("shaders/glance_hits.wgsl"))).into(),
            ),
        });
        let groups = [Some(frame), Some(&self.layout), Some(&scattered.layout), Some(met)];
        let made = pipeline_from(device, &module, &groups, ("vs_met", "fs_met"), &[Some(self.hdr.into())]);
        scattered.traced.push((parts, made));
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
        if let Some(scattered) = &mut self.scattered {
            scattered.sized = None;
        }
        self.sized = Some(Sized { size, gathered, depth, picture, levels, halves, group });
    }

    /// Lays the screen's own reflections into `hdr`, the lit scene. `draw` draws its surfaces with
    /// the scene shader's `gather` variant.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        v: &GlanceView,
        traces: Option<Traces>,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let Some(s) = &self.sized else { return };
        if v.scattered.is_some() {
            let scattered = self
                .scattered
                .get_or_insert_with(|| Scattered::new(device, &self.shader, &self.layout, change(self.hdr)));
            if scattered.sized.as_ref().is_none_or(|s| s.traced.is_some() != traces.is_some()) {
                scattered.sized = Some(scattered.targets(device, s.size, self.hdr, traces.is_some()));
            }
        } else {
            self.scattered = None;
        }
        let u = GlanceUniform {
            view_proj: v.view_proj.to_cols_array_2d(),
            inv_view_proj: v.view_proj.inverse().to_cols_array_2d(),
            eye: v.eye.extend(if v.ortho { 1.0 } else { 0.0 }).into(),
            lens: [v.near, v.far, v.strength, v.p11 * s.size.1 as f32 * 0.5],
            more: [(v.scattered.unwrap_or(0) % 64) as f32, v.on_screen as u8 as f32, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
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
        let mut flat = |views: &[&wgpu::TextureView], load, pipeline, groups: &[&wgpu::BindGroup]| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen reflections"),
                color_attachments: &views.iter().map(|view| onto(view, load)).collect::<Vec<_>>(),
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("screen reflections"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            for (i, group) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, *group, &[]);
            }
            pass.draw(0..3, 0..1);
        };
        for (level, group) in s.levels[1..].iter().zip(&s.halves) {
            flat(&[level], empty, &self.half, &[group]);
        }
        let Some((way, to)) = self.scattered.as_ref().and_then(|w| Some((w, w.sized.as_ref()?))) else {
            flat(&[hdr.1], wgpu::LoadOp::Load, &self.glance, &[&s.group]);
            return;
        };
        let [making @ .., look, gather] = &to.groups[..] else { return };
        if v.on_screen {
            flat(&[&to.nearest[0]], empty, &way.nearest_first, &[&s.group]);
            for (level, group) in to.nearest[1..].iter().zip(making) {
                flat(&[level], empty, &way.nearest, &[&s.group, group]);
            }
        }
        flat(&to.found.each_ref(), empty, &way.look, &[&s.group, look]);
        let mut gather = gather;
        if let (Some(t), Some((view, gathers))) = (traces, &to.traced)
            && let Some((_, pipeline)) = way.traced.iter().find(|(p, _)| *p == t.parts)
        {
            flat(&[view], empty, pipeline, &[t.frame, &s.group, gather, t.met]);
            gather = gathers;
        }
        flat(&[hdr.1], wgpu::LoadOp::Load, &way.gather, &[&s.group, gather]);
    }
}
