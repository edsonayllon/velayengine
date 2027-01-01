//! Leaves out of the camera's draws what stands behind something else (`Environment::hide_covered`), and
//! has the GPU make its own list of what is left.
//!
//! The largest solid things in view are drawn first in depth alone. A compute pass halves that depth again
//! and again, keeping the farthest, looks every instance's box up in it, and writes the instances that can
//! be seen close together for indirect draws, whose counts it fills in. What it leaves out had no pixel of
//! the picture, so the picture is the same with it and without, whatever was drawn the frame before; and
//! the instances keep their order, so even two surfaces in one place come out alike.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::Vec4;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Things drawn first, at most, and triangles in them.
const MOST_COVERS: usize = 256;
const MOST_TRIANGLES: u32 = 400_000;
/// How large one has to look to be: its radius as a share of its distance.
const LEAST_COVER: f32 = 0.08;
/// `DrawIndexedIndirect` in bytes.
pub(crate) const ARGS: u64 = 20;

/// What the shader needs to know of a draw: the model's box (none, `lo` past `hi`, for one that changes
/// shape) and its part of the camera's list.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Drawn {
    pub lo: [f32; 3],
    pub first: u32,
    pub hi: [f32; 3],
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view_proj: [[f32; 4]; 4],
    size: [f32; 4],
    list: [u32; 4],
}

/// A thing that may hide others: how large it looks, its place in the camera's list, its draw and how many
/// triangles it has.
#[derive(Clone, Copy)]
pub(crate) struct Cover {
    pub looks: f32,
    pub at: u32,
    pub draw: u32,
    pub triangles: u32,
}

/// How large a sphere looks from `eye`: its radius as a share of its distance, without end from within.
pub(crate) fn looks(eye: glam::Vec3, ortho: Option<f32>, sphere: Vec4) -> f32 {
    match ortho {
        // (Against half the height that is seen.)
        Some(height) => sphere.w / (height * 0.5).max(1e-6),
        None => match eye.distance(sphere.truncate()) - sphere.w {
            d if d <= 0.0 => f32::INFINITY,
            d => sphere.w / d,
        },
    }
}

/// The ones worth drawing first, in the order of the camera's list.
pub(crate) fn covers(mut all: Vec<Cover>) -> Vec<Cover> {
    all.retain(|c| c.looks >= LEAST_COVER);
    all.sort_by(|a, b| b.looks.total_cmp(&a.looks).then(a.at.cmp(&b.at)));
    let mut triangles = 0;
    all.retain(|c| {
        let fits = triangles + c.triangles <= MOST_TRIANGLES;
        triangles += if fits { c.triangles } else { 0 };
        fits
    });
    all.truncate(MOST_COVERS);
    all.sort_by_key(|c| c.at);
    all
}

struct Sized {
    size: (u32, u32),
    depth: wgpu::TextureView,
    /// Every level, for the look.
    whole: wgpu::TextureView,
    /// What makes each level, and its size.
    levels: Vec<(wgpu::BindGroup, [u32; 2])>,
}

struct Buffer {
    buf: wgpu::Buffer,
    usage: wgpu::BufferUsages,
}

impl Buffer {
    fn new(device: &wgpu::Device, bytes: u64, usage: wgpu::BufferUsages) -> Buffer {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull"),
            size: bytes.next_power_of_two().max(256),
            usage,
            mapped_at_creation: false,
        });
        Buffer { buf, usage }
    }

    fn reserve(&mut self, device: &wgpu::Device, bytes: u64) {
        if self.buf.size() < bytes {
            *self = Buffer::new(device, bytes, self.usage);
        }
    }
}

const IDLE: u8 = 0;
const COMING: u8 = 1;
const HERE: u8 = 2;

pub(crate) struct CullPass {
    /// Samples a pixel of the covers' depth: the scene's, so that they hide just what they will.
    samples: u32,
    /// Draws them.
    pub cover: wgpu::RenderPipeline,
    depth_layout: wgpu::BindGroupLayout,
    first: wgpu::ComputePipeline,
    halve: wgpu::ComputePipeline,
    look_layout: wgpu::BindGroupLayout,
    /// Looking, adding up, counting, packing, and the draws' counts.
    steps: [wgpu::ComputePipeline; 5],
    uniform: wgpu::Buffer,
    spheres: Buffer,
    draws: Buffer,
    owners: Buffer,
    work: Buffer,
    args: Buffer,
    sized: Option<Sized>,
    /// How many things were left out: read back when the GPU is done, and the last known.
    back: wgpu::Buffer,
    state: Arc<AtomicU8>,
    asked: Option<u32>,
    copied: bool,
    hidden: u32,
}

/// What a frame has to be looked through.
pub(crate) struct Look<'a> {
    pub view_proj: [[f32; 4]; 4],
    /// The instances, the lists of them (which must have room for the camera's twice), and where the
    /// camera's begins and where what is seen of it goes.
    pub instances: &'a wgpu::Buffer,
    pub indices: &'a wgpu::Buffer,
    pub from: u32,
    pub to: u32,
    /// How many are in the camera's list.
    pub count: u32,
    pub spheres: &'a [Vec4],
    pub draws: &'a [Drawn],
    /// The indirect arguments of each draw, with no instances yet.
    pub args: &'a [[u32; 5]],
}

impl CullPass {
    /// Whether this GPU can take its draws from a list it makes itself.
    pub fn works(gpu: &crate::Gpu) -> bool {
        let flags = gpu.adapter.get_downlevel_capabilities().flags;
        gpu.device.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
            && flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION)
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// `cover` draws depth alone, with `samples` a pixel.
    pub fn new(device: &wgpu::Device, samples: u32, cover: wgpu::RenderPipeline) -> CullPass {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let texture = |sample_type, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let list = |read_only| buffer(wgpu::BufferBindingType::Storage { read_only });
        let far = wgpu::TextureSampleType::Float { filterable: false };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cull"), entries })
        };
        let depth_layout = layout(&[
            entry(0, texture(wgpu::TextureSampleType::Depth, samples > 1)),
            entry(1, texture(far, false)),
            entry(
                2,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::R32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            ),
        ]);
        let look_layout = layout(&[
            entry(0, buffer(wgpu::BufferBindingType::Uniform)),
            entry(1, list(true)),
            entry(4, list(true)),
            entry(5, list(false)),
            entry(7, list(true)),
            entry(8, list(false)),
            entry(9, list(false)),
            entry(10, texture(far, false)),
            entry(11, list(true)),
        ]);
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cull"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |module: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout, name: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let depth = include_str!("shaders/cull_depth.wgsl");
        let depth = if samples > 1 { depth.into() } else { depth.replace("depth_multisampled", "depth") };
        let depth = module(format!("const SAMPLES = {samples};\n{depth}"));
        let look = module(
            [
                include_str!("shaders/common.wgsl"),
                include_str!("shaders/sight.wgsl"),
                include_str!("shaders/cull.wgsl"),
            ]
            .join("\n"),
        );
        use wgpu::BufferUsages as U;
        let list = |usage| Buffer::new(device, 0, usage | U::STORAGE | U::COPY_DST);
        CullPass {
            samples,
            cover,
            first: pipeline(&depth, &depth_layout, "cs_first"),
            halve: pipeline(&depth, &depth_layout, "cs_halve"),
            steps: ["cs_look", "cs_add", "cs_count", "cs_pack", "cs_draws"].map(|n| pipeline(&look, &look_layout, n)),
            depth_layout,
            look_layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cull"),
                size: std::mem::size_of::<Uniform>() as u64,
                usage: U::UNIFORM | U::COPY_DST,
                mapped_at_creation: false,
            }),
            spheres: list(U::empty()),
            draws: list(U::empty()),
            owners: list(U::empty()),
            work: list(U::COPY_SRC),
            args: list(U::INDIRECT),
            sized: None,
            back: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cull"),
                size: 4,
                usage: U::MAP_READ | U::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(IDLE)),
            asked: None,
            copied: false,
            hidden: 0,
        }
    }

    /// Nothing asks for it any more: its pictures, as large as the screen, go.
    pub fn rest(&mut self) {
        self.sized = None;
    }

    /// The indirect arguments of the camera's draws, [`ARGS`] bytes each.
    pub fn args(&self) -> &wgpu::Buffer {
        &self.args.buf
    }

    /// Every level of this frame's depth of the covers.
    pub fn depths(&self) -> Option<&wgpu::TextureView> {
        self.sized.as_ref().map(|s| &s.whole)
    }

    /// Draws the covers with `draw` and works out what of `look` is left to see past them. Its shaders
    /// read and write what the frame's own draws read, so it comes before them all.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        look: &Look<'_>,
        timer: &GpuTimer,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.sized(device, size));
        }
        let n = look.count;
        self.spheres.reserve(device, std::mem::size_of_val(look.spheres) as u64);
        self.draws.reserve(device, std::mem::size_of_val(look.draws) as u64);
        self.args.reserve(device, std::mem::size_of_val(look.args) as u64);
        self.owners.reserve(device, n as u64 * 4);
        self.work.reserve(device, (2 * n as u64 + 2 + n as u64 / 64) * 4);
        let mut owners = Vec::with_capacity(n as usize);
        for (k, d) in look.draws.iter().enumerate() {
            debug_assert_eq!(owners.len(), d.first as usize);
            owners.extend(std::iter::repeat_n(k as u32, d.count as usize));
        }
        queue.write_buffer(&self.spheres.buf, 0, bytemuck::cast_slice(look.spheres));
        queue.write_buffer(&self.draws.buf, 0, bytemuck::cast_slice(look.draws));
        queue.write_buffer(&self.args.buf, 0, bytemuck::cast_slice(look.args));
        queue.write_buffer(&self.owners.buf, 0, bytemuck::cast_slice(&owners));
        let (w, h) = (size.0 as f32, size.1 as f32);
        let uniform = Uniform {
            view_proj: look.view_proj,
            size: [w, h, 1.0 / w, 1.0 / h],
            list: [look.from, n, look.to, look.draws.len() as u32],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));

        let s = self.sized.as_ref().unwrap();
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("covers"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.pass("cull"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.cover);
            draw(&mut pass);
        }
        fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull"),
            layout: &self.look_layout,
            entries: &[
                bind(0, &self.uniform),
                bind(1, look.instances),
                bind(4, &self.spheres.buf),
                bind(5, look.indices),
                bind(7, &self.owners.buf),
                bind(8, &self.work.buf),
                bind(9, &self.args.buf),
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&s.whole) },
                bind(11, &self.draws.buf),
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull"),
                timestamp_writes: timer.compute_pass("cull"),
            });
            for (k, (group, [w, h])) in s.levels.iter().enumerate() {
                pass.set_pipeline(if k == 0 { &self.first } else { &self.halve });
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            pass.set_bind_group(0, &group, &[]);
            let all = n / 64 + 1;
            for (step, groups) in self.steps.iter().zip([all, 1, all, all, look.draws.len().div_ceil(64) as u32]) {
                pass.set_pipeline(step);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        self.collect();
        self.copied = self.state.load(Ordering::Acquire) == IDLE;
        if self.copied {
            enc.copy_buffer_to_buffer(&self.work.buf, n as u64 * 8, &self.back, 0, 4);
            self.asked = Some(n);
        }
    }

    /// After the frame's submit: asks for how many were left out.
    pub fn submitted(&mut self) {
        if std::mem::take(&mut self.copied) {
            let state = self.state.clone();
            state.store(COMING, Ordering::Release);
            self.back.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { HERE } else { IDLE }, Ordering::Release);
            });
        }
    }

    fn collect(&mut self) {
        if self.state.load(Ordering::Acquire) == HERE {
            if let (Ok(seen), Some(n)) = (self.back.slice(..).get_mapped_range(), self.asked) {
                self.hidden = n.saturating_sub(u32::from_le_bytes([seen[0], seen[1], seen[2], seen[3]]));
            }
            self.back.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
    }

    /// How many things of the camera's list stood behind others, as last heard from the GPU; with `wait`,
    /// of the last frame.
    pub fn hidden(&mut self, device: &wgpu::Device, wait: bool) -> u32 {
        if wait && self.state.load(Ordering::Acquire) == COMING {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        self.collect();
        self.hidden
    }

    fn sized(&self, device: &wgpu::Device, size: (u32, u32)) -> Sized {
        use wgpu::TextureUsages as U;
        let image = |format, (width, height), mip_level_count, sample_count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("cull"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | U::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let depth = image(DEPTH, size, 1, self.samples, U::RENDER_ATTACHMENT).create_view(&Default::default());
        // (`cs_first` says why a power of two.)
        let [w, h] = [size.0, size.1].map(|n| 1u32 << n.max(1).ilog2());
        let count = w.max(h).ilog2() + 1;
        let far = image(wgpu::TextureFormat::R32Float, (w, h), count, 1, U::STORAGE_BINDING);
        let view = |level| {
            far.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        // The first level reads the depth alone, and has to be given another that it doesn't write.
        let none = image(wgpu::TextureFormat::R32Float, (1, 1), 1, 1, U::empty()).create_view(&Default::default());
        let levels = (0..count)
            .map(|k| {
                let finer = if k == 0 { none.clone() } else { view(k - 1) };
                let entry =
                    |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cull"),
                    layout: &self.depth_layout,
                    entries: &[entry(0, &depth), entry(1, &finer), entry(2, &view(k))],
                });
                (group, [w, h].map(|n| (n >> k).max(1)))
            })
            .collect();
        Sized { size, depth, whole: far.create_view(&Default::default()), levels }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn the_largest_things_are_drawn_first_and_only_so_many() {
        let near = looks(Vec3::ZERO, None, Vec4::new(0.0, 0.0, -5.0, 1.0));
        let far = looks(Vec3::ZERO, None, Vec4::new(0.0, 0.0, -50.0, 1.0));
        assert!(near > LEAST_COVER && far < LEAST_COVER);
        assert_eq!(looks(Vec3::ZERO, None, Vec4::new(0.0, 0.0, 0.5, 1.0)), f32::INFINITY);
        let all = (0..600).map(|at| Cover { looks: (at % 7) as f32, at, draw: 0, triangles: 10 }).collect();
        let few = covers(all);
        assert_eq!(few.len(), MOST_COVERS);
        assert!(few.iter().all(|c| c.looks >= 4.0) && few.is_sorted_by_key(|c| c.at));
        let heavy = |at, looks| Cover { looks, at, draw: 0, triangles: MOST_TRIANGLES - 5 };
        let light = Cover { looks: 0.1, at: 9, draw: 0, triangles: 5 };
        let few = covers(vec![heavy(0, 1.0), heavy(1, 2.0), light]);
        assert_eq!(few.iter().map(|c| c.at).collect::<Vec<_>>(), [1, 9], "what is too much is passed over");
    }
}
