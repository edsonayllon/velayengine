//! Light between near surfaces (`Environment::near_light`): occlusion by horizons with the way that is
//! left open, the light surfaces throw on each other, and the sun's small shadows, all from the scene's
//! picture and depth. Two passes at half size and one that adds the result to the picture. Off, nothing
//! of it is made.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use velay_core::NearLight;

/// What one run needs from the frame (`Near` in near_common.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct NearUniform {
    pub inv: [[f32; 4]; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub fwd: [f32; 4],
    pub more: [f32; 4],
}

impl NearUniform {
    /// `lens` and `turn` are the frame's projection and its view without where it is; `pixels` how many
    /// of them the picture is high.
    pub fn new(n: &NearLight, view: &crate::View, lens: glam::Mat4, pixels: u32) -> NearUniform {
        let turn = glam::Mat4::from_quat(view.rotation.inverse());
        let axis = |v: glam::Vec3, w: f32| (view.rotation * v).extend(w).into();
        let tidy = |v: f32, most: f32| if v.is_finite() { v.clamp(0.0, most) } else { 0.0 };
        NearUniform {
            inv: (lens * turn).inverse().to_cols_array_2d(),
            right: axis(glam::Vec3::X, tidy(n.occlusion, 1.0)),
            up: axis(glam::Vec3::Y, tidy(n.radius, 1000.0)),
            fwd: axis(glam::Vec3::NEG_Z, tidy(n.bounce, 10.0)),
            more: [
                tidy(n.contact, 1.0),
                tidy(n.contact_length, 100.0),
                lens.y_axis.y.abs() * pixels as f32 * 0.5,
                view.is_ortho() as u32 as f32,
            ],
        }
    }
}

struct Sized {
    size: (u32, u32),
    /// The scene's picture before any of it.
    before: wgpu::Texture,
    /// What `fs_near` makes, and the two that `fs_spread` does.
    made: [wgpu::TextureView; 3],
    /// What each pass reads.
    groups: [wgpu::BindGroup; 3],
}

pub(crate) struct NearPass {
    samples: u32,
    hdr: wgpu::TextureFormat,
    /// Of the first pass, and of the other two.
    layouts: [wgpu::BindGroupLayout; 2],
    uniform: wgpu::Buffer,
    /// The first pass, for each choice of the scene shader's parts met.
    first: Vec<(u32, wgpu::RenderPipeline)>,
    spread: wgpu::RenderPipeline,
    lay: wgpu::RenderPipeline,
    sized: Option<Sized>,
}

/// A shader of these passes for a depth of `samples` a pixel.
fn source(own: &str, samples: u32) -> String {
    let text = format!("{}\n{own}", include_str!("shaders/near_common.wgsl"));
    if samples > 1 { text } else { text.replace("texture_depth_multisampled_2d", "texture_depth_2d") }
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
    targets: &[Option<wgpu::ColorTargetState>],
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_near"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            targets,
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

impl NearPass {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, samples: u32) -> NearPass {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let picture = |binding| entry(binding, texture(wgpu::TextureSampleType::Float { filterable: true }, false));
        let depth = entry(1, texture(wgpu::TextureSampleType::Depth, samples > 1));
        let all = [entry(0, uniform), depth, picture(2), picture(3), picture(4)];
        let layouts = [3, 5].map(|n| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("near light"),
                entries: &all[..n],
            })
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("near light, laid"),
            source: wgpu::ShaderSource::Wgsl(
                source(include_str!("shaders/near_lay.wgsl"), samples).replace("@group(1)", "@group(0)").into(),
            ),
        });
        let sum = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let add = wgpu::ColorTargetState {
            format: hdr,
            blend: Some(wgpu::BlendState { color: sum, alpha: sum }),
            write_mask: wgpu::ColorWrites::COLOR,
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("near light"),
            size: std::mem::size_of::<NearUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        NearPass {
            samples,
            hdr,
            spread: pipeline(device, &module, &[Some(&layouts[1])], "fs_spread", &[Some(hdr.into()), Some(hdr.into())]),
            lay: pipeline(device, &module, &[Some(&layouts[1])], "fs_lay", &[Some(add)]),
            layouts,
            uniform,
            first: Vec::new(),
            sized: None,
        }
    }

    /// Samples a pixel of the depth it reads.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// The scene's picture and depth are other images now.
    pub fn forget_targets(&mut self) {
        self.sized = None;
    }

    /// Makes the first pass from the scene's shader with this one after it, unless it is there. `parts`
    /// tells apart the variants of the scene's.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        frame_layout: &wgpu::BindGroupLayout,
        scene: impl FnOnce(&str) -> String,
    ) {
        if self.first.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("near light"),
            source: wgpu::ShaderSource::Wgsl(scene(&source(include_str!("shaders/near.wgsl"), self.samples)).into()),
        });
        let groups = [Some(frame_layout), Some(&self.layouts[0])];
        self.first.push((parts, pipeline(device, &module, &groups, "fs_near", &[Some(self.hdr.into())])));
    }

    /// Changes the light in `hdr`, the lit scene, whose depth is `depth`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        parts: u32,
        frame: &wgpu::BindGroup,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        depth: &wgpu::TextureView,
        uniform: &NearUniform,
        timer: &GpuTimer,
    ) {
        let Some((_, first)) = self.first.iter().find(|(p, _)| *p == parts) else { return };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let size = (hdr.0.width(), hdr.0.height());
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.targets(device, size, depth));
        }
        let s = self.sized.as_ref().unwrap();
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(hdr.0.as_image_copy(), s.before.as_image_copy(), whole);
        let onto = [&s.made[..1], &s.made[1..], std::slice::from_ref(hdr.1)];
        for (i, pipeline) in [first, &self.spread, &self.lay].into_iter().enumerate() {
            let load = if i == 2 { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) };
            let onto: Vec<_> = onto[i]
                .iter()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    })
                })
                .collect();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("near light"),
                color_attachments: &onto,
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("near light"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            if i == 0 {
                pass.set_bind_group(0, frame, &[]);
            }
            pass.set_bind_group((i == 0) as u32, &s.groups[i], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn targets(&self, device: &wgpu::Device, size: (u32, u32), depth: &wgpu::TextureView) -> Sized {
        let image = |(width, height), usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("near light"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.hdr,
                usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let before = image(size, wgpu::TextureUsages::COPY_DST);
        let half = (size.0.div_ceil(2), size.1.div_ceil(2));
        let made =
            [(); 3].map(|_| image(half, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()));
        let picture = before.create_view(&Default::default());
        // (A pass that has no use for one of them is given the scene's picture in its place.)
        let groups =
            [(0, [&picture; 2]), (1, [&made[0], &picture]), (1, [&made[1], &made[2]])].map(|(layout, [a, b])| {
                let view =
                    |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
                let uniform = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
                let all = [uniform, view(1, depth), view(2, &picture), view(3, a), view(4, b)];
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("near light"),
                    layout: &self.layouts[layout],
                    entries: if layout == 0 { &all[..3] } else { &all },
                })
            });
        Sized { size, before, made, groups }
    }
}
