//! Light gathered by rays in a running game: what the things around throw onto each other (`RayTracing::bounce`) and
//! which lamps each place sees (`RayTracing::lamps`).
//!
//! From each texel of a target the size of the trace pass's, and from the same depth-only drawing of the view, a ray
//! goes some way of the half sphere over the surface, and what it meets is lit as the scene's own surfaces are
//! (hits.rs). Of all the lamps that reach the place one is drawn, each as likely as it is bright there, and asked
//! for its shadow: so a thousand of them cost little more than one. Where many stand behind something, some of the
//! draws are from the lamps that the places about it saw in the frame before. What so few rays say is mostly noise; it is laid
//! over what the frames before found at the same place, and blurred along the surface by as much as is still needed.
//! The scene shader then reads it (`rt_bounce` and `rt_lamps` in rt.wgsl).

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const WHICH: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// The most frames that are laid over each other.
const KEPT: u32 = 32;
/// Frames of a world where nothing moves until the last of them is shown as it is.
const SETTLED: u32 = 48;
/// The most times over that one frame gathers, and how far apart their uniforms lie.
const TIMES: u32 = 8;
const STRIDE: u64 = 256;
/// The texels between the taps of each of the blur's passes.
const STEPS: [i32; 4] = [1, 2, 4, 8];

/// What one frame asks of it.
pub(crate) struct CastView {
    pub view_proj: Mat4,
    pub eye: Vec3,
    /// How wide a pixel of the picture is a metre off.
    pub pixel: f32,
    pub bounce: bool,
    pub lamps: bool,
    /// How many lamps are past the first few (crowd.rs).
    pub crowd: u32,
    /// How often over it gathers in this frame, by how many rays a texel each time, and whether what the frames
    /// before gathered may be gone on with.
    pub times: u32,
    pub rays: u32,
    pub goes_on: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CastUniform {
    inv_view_proj: [[f32; 4]; 4],
    was_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    was_eye: [f32; 4],
    counts: [f32; 4],
    does: [f32; 4],
}

/// The light thrown back, the lamps' share, and how much they stray: x and y the mean of the squares of how bright
/// each was, z and w how far what is kept of them is likely off, squared.
type Both = [wgpu::TextureView; 3];

struct Sized {
    size: (u32, u32),
    /// What the rays found.
    found: Both,
    /// This frame's and the last one's, laid over each other, in turn.
    kept: [Both; 2],
    /// Which lamp each texel saw, in turn.
    seen: [wgpu::TextureView; 2],
    /// Between the blur's passes, and what it ends in.
    blurred: [Both; 2],
    /// For a frame that goes on from the second of the kept ones, and from the first.
    rays_groups: [wgpu::BindGroup; 2],
    depth_group: wgpu::BindGroup,
    /// What each of the two kept ones is made from, and then each blur's pass: the first reads either.
    keep: [wgpu::BindGroup; 2],
    first_blur: [wgpu::BindGroup; 2],
    blur: [wgpu::BindGroup; 2],
}

pub(crate) struct CastPass {
    rays_layout: wgpu::BindGroupLayout,
    depth_layout: wgpu::BindGroupLayout,
    both_layout: wgpu::BindGroupLayout,
    /// Casts the rays, for each variant of the scene's shader met so far.
    cast: Vec<(u32, wgpu::RenderPipeline)>,
    keep: wgpu::RenderPipeline,
    smooth: [wgpu::RenderPipeline; STEPS.len()],
    uniform: wgpu::Buffer,
    noise: wgpu::TextureView,
    sized: Option<Sized>,
    was: Option<(Mat4, Vec3)>,
    count: u32,
    calm: u32,
}

impl CastPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> CastPass {
        let f = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: f, ty, count: None };
        let image = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let float = image(wgpu::TextureSampleType::Float { filterable: false });
        let uniform = entry(
            0,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<CastUniform>() as u64),
            },
        );
        let depth = entry(1, image(wgpu::TextureSampleType::Depth));
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let rays_layout = layout(
            "cast rays",
            &[
                uniform,
                depth,
                entry(2, float),
                entry(3, float),
                entry(4, float),
                entry(5, image(wgpu::TextureSampleType::Uint)),
            ],
        );
        let depth_layout = layout("cast rays, smoothing", &[uniform, depth]);
        let both_layout = layout("cast light", &[0, 1, 2, 3, 4, 5].map(|k| entry(k, float)));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cast light, smoothing"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cast_smooth.wgsl").into()),
        });
        let groups = [Some(&depth_layout), Some(&both_layout)];
        let side = crate::blue::SIDE as u32;
        let size = wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 };
        let noise = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blue noise"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            noise.as_image_copy(),
            &crate::blue::noise(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side), rows_per_image: None },
            size,
        );
        CastPass {
            keep: pipeline(device, &shader, &groups, ("vs_main", "fs_keep"), &[], 3),
            smooth: STEPS
                .map(|s| pipeline(device, &shader, &groups, ("vs_main", "fs_smooth"), &[("APART", s as f64)], 3)),
            cast: Vec::new(),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cast rays"),
                size: TIMES as u64 * STRIDE,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            noise: noise.create_view(&Default::default()),
            rays_layout,
            depth_layout,
            both_layout,
            sized: None,
            was: None,
            count: 0,
            calm: 0,
        }
    }

    /// Makes the first pass from the scene's shader with this one after it, unless it is there. `parts` tells apart
    /// the variants of the scene's.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        (frame, met): (&wgpu::BindGroupLayout, &wgpu::BindGroupLayout),
        scene: impl FnOnce(&str) -> String,
    ) {
        if self.cast.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let own = concat!(include_str!("shaders/hits.wgsl"), include_str!("shaders/cast.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cast rays"),
            source: wgpu::ShaderSource::Wgsl(scene(own).into()),
        });
        let groups = [Some(frame), Some(&self.rays_layout), None, Some(met)];
        self.cast.push((parts, pipeline(device, &module, &groups, ("vs_cast", "fs_cast"), &[], 4)));
    }

    /// Makes the images for a target of `size` whose view is drawn into `depth`. True if they are new: bind groups
    /// that hold [`CastPass::light`] must then be made again.
    pub fn resize(&mut self, device: &wgpu::Device, size: (u32, u32), depth: &wgpu::TextureView) -> bool {
        if self.sized.as_ref().is_some_and(|s| s.size == size) {
            return false;
        }
        let image = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("cast light"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let both = || [FORMAT; 3].map(image);
        let seen = [WHICH; 2].map(image);
        let (found, kept, blurred) = (both(), [both(), both()], [both(), both()]);
        fn view(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let uniform = wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<CastUniform>() as u64),
            }),
        };
        let group = |layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cast light"), layout, entries })
        };
        let reads = |a: &Both, b: &Both| {
            let all = [&a[0], &a[1], &a[2], &b[0], &b[1], &b[2]];
            group(&self.both_layout, &[0, 1, 2, 3, 4, 5].map(|k| view(k, all[k as usize])))
        };
        self.sized = Some(Sized {
            size,
            rays_groups: [1, 0].map(|k| {
                let was: &Both = &kept[k];
                let entries = [
                    uniform.clone(),
                    view(1, depth),
                    view(2, &self.noise),
                    view(3, &was[0]),
                    view(4, &was[1]),
                    view(5, &seen[k]),
                ];
                group(&self.rays_layout, &entries)
            }),
            depth_group: group(&self.depth_layout, &[uniform, view(1, depth)]),
            keep: [reads(&found, &kept[1]), reads(&found, &kept[0])],
            // (The blur has no use for the second two.)
            first_blur: [reads(&kept[0], &found), reads(&kept[1], &found)],
            blur: [reads(&blurred[0], &found), reads(&blurred[1], &found)],
            found,
            kept,
            seen,
            blurred,
        });
        self.was = None;
        true
    }

    /// The smooth light, once there is some: what is thrown back, and the lamps' share.
    pub fn light(&self) -> Option<[&wgpu::TextureView; 2]> {
        self.sized.as_ref().map(|s| [&s.blurred[1][0], &s.blurred[1][1]])
    }

    /// Whether the picture of a world in which nothing has changed since the last frame (`same`) has all the light
    /// it is to have.
    pub fn settle(&mut self, same: bool) -> bool {
        self.calm = if same { self.calm + 1 } else { 0 };
        self.calm > SETTLED
    }

    /// Gathers the light for the view whose depth was drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        parts: u32,
        frame: &wgpu::BindGroup,
        met: &wgpu::BindGroup,
        v: &CastView,
        timer: &GpuTimer,
    ) {
        let (Some(s), Some((_, cast))) = (&self.sized, self.cast.iter().find(|(p, _)| *p == parts)) else { return };
        if !v.goes_on {
            (self.was, self.count) = (None, 0);
        }
        let flag = |on: bool| on as u8 as f32;
        let times = v.times.clamp(1, TIMES);
        for k in 0..times {
            // (After the first time the last camera is this one.)
            let was = if k == 0 { self.was } else { Some((v.view_proj, v.eye)) };
            let (was_vp, was_eye) = was.unwrap_or((v.view_proj, v.eye));
            let u = CastUniform {
                inv_view_proj: v.view_proj.inverse().to_cols_array_2d(),
                was_view_proj: was_vp.to_cols_array_2d(),
                eye: v.eye.extend(v.pixel).into(),
                was_eye: was_eye.extend(flag(was.is_some())).into(),
                counts: [((self.count + k) % 1024) as f32, v.rays as f32, KEPT as f32, 0.0],
                does: [flag(v.bounce), flag(v.lamps), v.crowd as f32, 0.0],
            };
            queue.write_buffer(&self.uniform, k as u64 * STRIDE, bytemuck::bytes_of(&u));
        }
        let mut flat = |onto: &[&wgpu::TextureView], pipeline, groups: &[(u32, &wgpu::BindGroup, &[u32])]| {
            let attach = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cast light"),
                color_attachments: &onto.iter().map(|v| attach(v)).collect::<Vec<_>>(),
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("cast light"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            for (at, group, from) in groups {
                pass.set_bind_group(*at, *group, from);
            }
            pass.draw(0..3, 0..1);
        };
        for k in 0..times {
            let (turn, at) = (((self.count + k) % 2) as usize, [k * STRIDE as u32]);
            let [bounce, lamps, strays] = &s.found;
            flat(
                &[bounce, lamps, strays, &s.seen[turn]],
                cast,
                &[(0, frame, &[]), (1, &s.rays_groups[turn], &at), (3, met, &[])],
            );
            flat(&s.kept[turn].each_ref(), &self.keep, &[(0, &s.depth_group, &at), (1, &s.keep[turn], &[])]);
        }
        let (turn, at) = (((self.count + times - 1) % 2) as usize, [(times - 1) * STRIDE as u32]);
        for (k, pipeline) in self.smooth.iter().enumerate() {
            let from = if k == 0 { &s.first_blur[turn] } else { &s.blur[(k + 1) % 2] };
            flat(&s.blurred[k % 2].each_ref(), pipeline, &[(0, &s.depth_group, &at), (1, from, &[])]);
        }
        self.was = Some((v.view_proj, v.eye));
        self.count += times;
    }
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    (vs, fs): (&str, &str),
    constants: &[(&str, f64)],
    targets: usize,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(fs),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(&layout),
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
            targets: &[FORMAT, FORMAT, FORMAT, WHICH].map(|f| Some(f.into()))[..targets],
            compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}
