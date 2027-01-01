//! Traced light (`Environment::ray_tracing`): by the card's rays where it has them, or by distance fields (fields.rs).
//!
//! [`SceneTlas`] is the scene rays are cast against. [`TracePass`] traces a frame's light once
//! per texel of a screen-sized target, or a smaller one (`RayTracing::resolution`), from a
//! depth-only drawing of the view at that size (which the renderer draws); then smooths it, and
//! the scene shader looks it up. Tracing in a pass of its own, and not from the scene shader's
//! pixels, is what makes it affordable: measured on Apple GPUs, ray queries inside the
//! multisampled scene pass cost several times as much for the same rays. The depth drawing
//! includes shadow catchers, which are otherwise drawn only by their own pipeline, so they read
//! this pass's light too. The scene shader still casts its own rays in the mirrored view.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

const TRACED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The scene rays are traced against: one instance per static shadow caster, rebuilt each frame
/// that traces.
pub(crate) struct SceneTlas {
    pub tlas: wgpu::Tlas,
    pub capacity: u32,
    /// Instances in the last build (`u32::MAX` before the first).
    pub live: u32,
}

impl SceneTlas {
    pub fn new(device: &wgpu::Device, capacity: u32) -> SceneTlas {
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("scene"),
            max_instances: capacity,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        // Not yet built: `live` differs from any real count, so the first frame builds it.
        SceneTlas { tlas, capacity, live: u32::MAX }
    }
}

/// What says whether light is blocked.
#[derive(Clone, Copy)]
pub(crate) enum Blockers<'a> {
    /// The card's rays.
    Rays(&'a SceneTlas),
    /// The distance fields' buffer.
    Fields(&'a wgpu::Buffer),
}

/// What one trace needs from the frame.
pub(crate) struct TraceParams {
    pub inv_view_proj: Mat4,
    pub camera: Vec3,
    /// The direction toward the sun, when its shadow is traced.
    pub to_sun: Option<Vec3>,
    /// Tangent of the sun's angular radius.
    pub sun_radius: f32,
    pub shadow_rays: u32,
    /// Occlusion reach in metres, when occlusion is traced.
    pub ao_radius: Option<f32>,
    pub ao_rays: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TraceUniform {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun: [f32; 4],
    params: [f32; 4],
    counts: [u32; 4],
}

struct Sized {
    size: (u32, u32),
    depth: wgpu::TextureView,
    /// The traced texels, before smoothing.
    raw: wgpu::TextureView,
    /// Smoothed: what the scene shader reads.
    out: wgpu::TextureView,
    blur_bg: wgpu::BindGroup,
}

/// The pipelines that trace one way.
struct Way {
    layout: wgpu::BindGroupLayout,
    trace: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
}

pub(crate) struct TracePass {
    /// By rays and by distance fields, each made when first used.
    ways: [Option<Way>; 2],
    blur_layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sized: Sized,
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None }
}

/// The entries both steps have: the numbers and the depth.
fn shared() -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        entry(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        ),
        entry(
            1,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        ),
    ]
}

impl Way {
    fn new(device: &wgpu::Device, blur_layout: &wgpu::BindGroupLayout, fields: bool) -> Way {
        let text = if fields {
            concat!(
                "@group(0) @binding(2) var<storage, read> fields: array<vec4u>;\n",
                include_str!("shaders/rt_core.wgsl"),
                include_str!("shaders/rt_field.wgsl"),
                include_str!("shaders/trace.wgsl")
            )
        } else {
            concat!(
                "enable wgpu_ray_query;\n@group(0) @binding(2) var scene_tlas: acceleration_structure;\n",
                include_str!("shaders/rt_core.wgsl"),
                include_str!("shaders/rt_rays.wgsl"),
                include_str!("shaders/trace.wgsl")
            )
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trace"),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        let looked_through = if fields {
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        } else {
            wgpu::BindingType::AccelerationStructure { vertex_return: false }
        };
        let [numbers, depth] = shared();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace"),
            entries: &[numbers, depth, entry(2, looked_through)],
        });
        let pipeline = |label, layout: &wgpu::BindGroupLayout, entry| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_screen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(TRACED_FORMAT.into())],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let trace = pipeline("trace", &layout, "fs_trace");
        let blur = pipeline("trace blur", blur_layout, "fs_blur");
        Way { layout, trace, blur }
    }
}

impl TracePass {
    pub fn new(device: &wgpu::Device) -> TracePass {
        let [numbers, depth] = shared();
        let traced = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace blur"),
            entries: &[numbers, depth, entry(3, traced)],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trace"),
            size: std::mem::size_of::<TraceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // A texel to bind until a frame traces this way.
        let sized = Self::targets(device, &blur_layout, &uniform, 1, 1);
        TracePass { ways: [None, None], blur_layout, uniform, sized }
    }

    fn targets(
        device: &wgpu::Device,
        blur_layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        w: u32,
        h: u32,
    ) -> Sized {
        let tex = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let depth = tex("trace depth", DEPTH_FORMAT);
        let raw = tex("traced", TRACED_FORMAT);
        let out = tex("traced, smoothed", TRACED_FORMAT);
        let blur_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trace blur"),
            layout: blur_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&raw) },
            ],
        });
        Sized { size: (w, h), depth, raw, out, blur_bg }
    }

    /// Sizes the targets to `w`×`h` texels. True if they were replaced: bind groups that hold
    /// [`TracePass::light`] or [`TracePass::depth`] must then be rebuilt.
    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) -> bool {
        if self.sized.size == (w, h) {
            return false;
        }
        self.sized = Self::targets(device, &self.blur_layout, &self.uniform, w, h);
        true
    }

    /// The depth target, which the renderer draws the camera's view into before [`TracePass::run`].
    pub fn depth(&self) -> &wgpu::TextureView {
        &self.sized.depth
    }

    /// The traced light, as the scene shader reads it (see rt.wgsl).
    pub fn light(&self) -> &wgpu::TextureView {
        &self.sized.out
    }

    /// Traces the frame's light from the depth drawn into [`TracePass::depth`], and smooths it.
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        scene: Blockers,
        p: &TraceParams,
        timer: &GpuTimer,
    ) {
        let way = self.ways[matches!(scene, Blockers::Fields(_)) as usize]
            .get_or_insert_with(|| Way::new(device, &self.blur_layout, matches!(scene, Blockers::Fields(_))));
        let s = &self.sized;
        let u = TraceUniform {
            inv_view_proj: p.inv_view_proj.to_cols_array_2d(),
            camera_pos: p.camera.extend(1.0).into(),
            sun: p.to_sun.map_or([0.0; 4], |l| l.extend(1.0).into()),
            params: [p.sun_radius, if p.ao_radius.is_some() { 1.0 } else { 0.0 }, p.ao_radius.unwrap_or(1.0), 0.0],
            counts: [p.shadow_rays, p.ao_rays, 0, 0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let blockers = match scene {
            Blockers::Rays(s) => s.tlas.as_binding(),
            Blockers::Fields(b) => b.as_entire_binding(),
        };
        // Made per frame: the scene is replaced whenever it outgrows its capacity.
        let trace_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trace"),
            layout: &way.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&s.depth) },
                wgpu::BindGroupEntry { binding: 2, resource: blockers },
            ],
        });
        for (target, pipeline, bg) in [(&s.raw, &way.trace, &trace_bg), (&s.out, &way.blur, &s.blur_bg)] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("trace"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("trace"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
