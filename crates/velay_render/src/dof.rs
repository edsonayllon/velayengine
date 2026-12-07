//! Depth of field (`Camera.depth_of_field`): the background behind the camera's subject blurred
//! into discs, as a lens does it. It reads the main pass's depth, so it costs something only
//! when it is on: the depth is kept (instead of discarded) and three fullscreen passes run, two
//! of them at half resolution. Off (the default), nothing changes.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};

const WORK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Samples in the disc each blurred pixel is averaged over. 16 leave a lamp's disc ragged and 32
/// a little rough at the rim; each 16 cost about a tenth of the effect's time, most of which is
/// keeping the depth and the three passes themselves.
const TAPS: usize = 48;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DofUniform {
    /// near, far, where the blur begins (m), the horizon's blur radius (full-size pixels).
    lens: [f32; 4],
}

/// What one run needs from the frame.
pub(crate) struct DofParams {
    pub near: f32,
    pub far: f32,
    pub lens: velay_core::DepthOfField,
}

struct Sized {
    height: u32,
    half: [wgpu::TextureView; 2],
    down_bg: wgpu::BindGroup,
    gather_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

pub(crate) struct Dof {
    layout: wgpu::BindGroupLayout,
    down: wgpu::RenderPipeline,
    gather: wgpu::RenderPipeline,
    apply: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    sized: Option<Sized>,
}

/// `TAPS` points spread evenly over the unit disc, as WGSL: a sunflower's spiral, each point
/// the golden angle round from the last and a little further out.
fn taps_wgsl() -> String {
    let points: Vec<String> = (0..TAPS)
        .map(|k| {
            let (a, r) = (k as f32 * 2.399_963_2, ((k as f32 + 0.5) / TAPS as f32).sqrt());
            format!("vec2f({:.5}, {:.5})", a.cos() * r, a.sin() * r)
        })
        .collect();
    format!("array<vec2f, {TAPS}>({})", points.join(", "))
}

/// The shader for a scene depth of `samples` samples a pixel.
fn source(samples: u32) -> String {
    let mut s = include_str!("shaders/dof.wgsl")
        .replace("const SAMPLES: i32 = 1;", &format!("const SAMPLES: i32 = {samples};"))
        .replace("const TAP_COUNT: i32 = 1;", &format!("const TAP_COUNT: i32 = {TAPS};"))
        .replace("array<vec2f, 1>(vec2f(0.0))", &taps_wgsl())
        // Evenly spread, each of the points has a `1 / TAPS` share of the disc's area.
        .replace("const TAP_GAP: f32 = 1.0;", &format!("const TAP_GAP: f32 = {:.5};", (std::f32::consts::PI / TAPS as f32).sqrt()));
    if samples <= 1 {
        // With one sample the depth is an ordinary texture, and the sample index reads as its mip.
        s = s.replace("texture_depth_multisampled_2d", "texture_depth_2d");
    }
    s
}

impl Dof {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, samples: u32) -> Dof {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof"),
            source: wgpu::ShaderSource::Wgsl(source(samples).into()),
        });
        let f = wgpu::ShaderStages::FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dof"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: f,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: samples > 1,
                    },
                    count: None,
                },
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
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dof"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, target: wgpu::ColorTargetState| {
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
        // The blurred image over the lit one by its alpha; the lit image's own alpha is kept.
        let over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof"),
            size: std::mem::size_of::<DofUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dof"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Dof {
            down: pipeline("fs_down", WORK_FORMAT.into()),
            gather: pipeline("fs_gather", WORK_FORMAT.into()),
            apply: pipeline(
                "fs_apply",
                wgpu::ColorTargetState { format: hdr, blend: Some(over), write_mask: wgpu::ColorWrites::ALL },
            ),
            layout,
            uniform,
            sampler,
            sized: None,
        }
    }

    /// (Re)creates the half-resolution work textures for a `w`×`h` frame whose lit image is
    /// `hdr` and whose depth is `depth`.
    pub fn resize(&mut self, device: &wgpu::Device, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, w: u32, h: u32) {
        let half = [0, 1].map(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("dof"),
                    size: wgpu::Extent3d { width: (w / 2).max(1), height: (h / 2).max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: WORK_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let bg = |color: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dof"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(color) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            })
        };
        self.sized =
            Some(Sized { height: h, down_bg: bg(hdr), gather_bg: bg(&half[0]), apply_bg: bg(&half[1]), half });
    }

    /// Blurs what lies behind the lens's subject in `hdr`, in place.
    pub fn run(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        p: &DofParams,
        timer: &GpuTimer,
    ) {
        let Some(s) = &self.sized else { return };
        // The lens gives the width of the horizon's disc as a share of the picture's height.
        let radius = 0.5 * p.lens.blur.min(velay_core::MAX_BLUR) * s.height as f32;
        let u = DofUniform { lens: [p.near, p.far, p.lens.sharp_to(), radius] };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let passes = [
            (&s.half[0], &self.down, &s.down_bg, false),
            (&s.half[1], &self.gather, &s.gather_bg, false),
            (hdr, &self.apply, &s.apply_bg, true),
        ];
        for (view, pipeline, bg, load) in passes {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dof"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if load { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("dof"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// The shader the host writes its numbers into is valid for every count of depth samples.
    #[test]
    fn every_variant_of_the_shader_is_valid() {
        for samples in [1, 2, 4] {
            let src = source(samples);
            assert!(src.contains(&format!("const TAP_COUNT: i32 = {TAPS};")) && !src.contains("array<vec2f, 1>"));
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{samples} samples: {e:?}"));
        }
    }
}
