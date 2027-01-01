//! Fog that light shines in (`Environment::lit_fog`, `FogVolume`): the air in front of the camera in a
//! grid of cells ("Volumetric Fog", Wronski 2014). One compute pass works out how thick each cell is
//! and what light it sends to the eye, a second adds them up from the eye outward, and a pass over the
//! picture looks up what lies before each pixel. Off, nothing of it is made.

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use velay_core::{FogShape, FogVolume, LitFog};

/// Cells along the longer side of the picture, and away from the eye. Matches fog.wgsl.
const ACROSS: u32 = 160;
const DEEP: u32 = 64;
/// Most volumes in one frame. Matches fog.wgsl.
const MOST: usize = 16;
const AIR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Volume {
    /// Rows of the matrix from the world into its box, whose sides are then at -1 and 1.
    into: [[f32; 4]; 3],
    /// w its density
    color: [f32; 4],
    /// w how much of it is edge, below 0 for a round one
    glow: [f32; 4],
}

/// What one run needs from the frame (`Fog` in fog.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct FogUniform {
    /// From the picture back to the world.
    inv: [[f32; 4]; 4],
    /// w how many volumes there are
    eye: [f32; 4],
    /// w how far it reaches
    fwd: [f32; 4],
    /// w the density
    color: [f32; 4],
    /// x base, y falloff, z onward, w ambient
    shape: [f32; 4],
    /// x sun, y lamps, z patches, w breadth
    light: [f32; 4],
    /// xy how far the patches have drifted, z how far they have changed
    drift: [f32; 4],
    volumes: [Volume; MOST],
}

impl FogUniform {
    /// `None` where there is no fog to draw. `volumes` with where each stands; `clock` in seconds.
    pub fn new(fog: Option<&LitFog>, volumes: &[(FogVolume, Mat4)], eye: Vec3, clock: f64) -> Option<FogUniform> {
        let tidy = |v: f32, most: f32| if v.is_finite() { v.clamp(0.0, most) } else { 0.0 };
        let color = |c: [f32; 3]| Vec3::from_array(c.map(|v| tidy(v, 6e4)));
        // (A world with nothing but volumes takes everything else from the defaults.)
        let f = fog.copied().unwrap_or(LitFog { density: 0.0, ..LitFog::default() });
        let mut near: Vec<(f32, Volume)> = volumes
            .iter()
            .filter(|(v, _)| v.visible && v.density != 0.0 && v.density.is_finite())
            .filter_map(|(v, at)| {
                let half = Vec3::from_array(v.size) * 0.5;
                let into = (*at * Mat4::from_scale(half)).inverse();
                if !into.is_finite() {
                    return None;
                }
                let r = into.transpose();
                let edge = tidy(v.soft, 1.0).max(1e-3);
                let round = v.shape == FogShape::Round;
                let volume = Volume {
                    into: [r.x_axis.into(), r.y_axis.into(), r.z_axis.into()],
                    color: color(v.color).extend(v.density.clamp(-100.0, 100.0)).into(),
                    glow: color(v.glow).extend(if round { -edge } else { edge }).into(),
                };
                // How far the eye is outside it: 0 in it, so one the camera stands in always counts.
                let nearest = at.transform_point3(into.transform_point3(eye).clamp(Vec3::NEG_ONE, Vec3::ONE) * half);
                Some((nearest.distance_squared(eye), volume))
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MOST);
        let density = tidy(f.density, 100.0);
        if density <= 0.0 && !near.iter().any(|(_, v)| v.color[3] > 0.0) {
            return None;
        }
        let mut held = [Volume::zeroed(); MOST];
        for (slot, (_, v)) in held.iter_mut().zip(&near) {
            *slot = *v;
        }
        let patches = tidy(f.patches, 1.0);
        let breadth = tidy(f.breadth, 1e4).max(0.1);
        let moved = |v: f32| if patches > 0.0 && v.is_finite() { (v as f64 * clock) as f32 } else { 0.0 };
        let (x, z) = (moved(f.drift[0]), moved(f.drift[1]));
        Some(FogUniform {
            inv: Mat4::IDENTITY.to_cols_array_2d(),
            eye: eye.extend(near.len() as f32).into(),
            fwd: [0.0, 0.0, -1.0, tidy(f.reach, 1e4).max(1.0)],
            color: color(f.color).extend(density).into(),
            shape: [
                if f.base.is_finite() { f.base } else { 0.0 },
                tidy(f.falloff, 1e6),
                tidy(f.onward, 0.9),
                tidy(f.ambient, 100.0),
            ],
            light: [tidy(f.sun, 100.0), tidy(f.lamps, 100.0), patches, breadth],
            // (The clouds are others by the time one has drifted about its own breadth.)
            drift: [x, z, x.hypot(z) / (breadth * 3.0), 0.0],
            volumes: held,
        })
    }

    /// Seen through `inv`, looking along `fwd`, no farther than `far`.
    pub fn seen(mut self, inv: [[f32; 4]; 4], fwd: Vec3, far: f32) -> FogUniform {
        self.inv = inv;
        self.fwd = fwd.extend(self.fwd[3].min(far)).into();
        self
    }
}

struct Sized {
    /// The depth these read. The frame's images are made anew when it changes size.
    depth: wgpu::TextureView,
    cells: [u32; 2],
    add: wgpu::BindGroup,
    fill: wgpu::BindGroup,
    before: wgpu::BindGroup,
    lay: wgpu::BindGroup,
}

pub(crate) struct FogPass {
    samples: u32,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Of filling, adding up and laying, and [`layout_before`].
    layouts: [wgpu::BindGroupLayout; 4],
    /// Filling, for each choice of the scene shader's parts met.
    fill: Vec<(u32, wgpu::ComputePipeline)>,
    add: wgpu::ComputePipeline,
    lay: wgpu::RenderPipeline,
    sized: Option<Sized>,
}

fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: groups,
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: crate::kept::store(device).as_ref(),
    })
}

/// What a shader reads to know how much of the fog is before a point (clear things, which are drawn after
/// the fog has been laid): scene.wgsl's `fog_before`.
pub(crate) fn layout_before(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry =
        |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fog before"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                2,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
            ),
            entry(4, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ],
    })
}

impl FogPass {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, samples: u32) -> FogPass {
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let texture = |sample_type, view_dimension, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        };
        use wgpu::{ShaderStages as S, TextureSampleType as T, TextureViewDimension as D};
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let made = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: AIR_FORMAT,
            view_dimension: D::D3,
        };
        let air = texture(T::Float { filterable: true }, D::D3, false);
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("fog"), entries })
        };
        let layouts = [
            layout(&[entry(0, S::COMPUTE, uniform), entry(1, S::COMPUTE, made)]),
            layout(&[entry(0, S::COMPUTE, uniform), entry(1, S::COMPUTE, made), entry(2, S::COMPUTE, air)]),
            layout(&[
                entry(0, S::FRAGMENT, uniform),
                entry(2, S::FRAGMENT, air),
                entry(3, S::FRAGMENT, texture(T::Depth, D::D2, samples > 1)),
                entry(4, S::FRAGMENT, sampler),
            ]),
            layout_before(device),
        ];
        let text = format!("{}\n{}", include_str!("shaders/fog_common.wgsl"), include_str!("shaders/fog_lay.wgsl"))
            .replace("@group(1)", "@group(0)");
        let text = if samples > 1 { text } else { text.replace("texture_depth_multisampled_2d", "texture_depth_2d") };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fog, laid"),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        let over =
            |src, dst| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation: wgpu::BlendOperation::Add };
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fog, laid"),
            bind_group_layouts: &[Some(&layouts[2])],
            immediate_size: 0,
        });
        let lay = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fog, laid"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_lay"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_lay"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    // Its light on top of what of the picture comes through; the picture's alpha stays.
                    blend: Some(wgpu::BlendState {
                        color: over(wgpu::BlendFactor::One, wgpu::BlendFactor::SrcAlpha),
                        alpha: over(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        });
        FogPass {
            samples,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fog"),
                size: std::mem::size_of::<FogUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("fog"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            add: compute(device, &module, &[Some(&layouts[1])], "cs_add"),
            lay,
            layouts,
            fill: Vec::new(),
            sized: None,
        }
    }

    /// The fog last laid, for bind group 3 of a shader that asks what is before a point ([`layout_before`]).
    pub fn before(&self) -> Option<&wgpu::BindGroup> {
        self.sized.as_ref().map(|s| &s.before)
    }

    /// Samples a pixel of the depth it reads.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// The picture's depth is another image now, or there is no fog any more.
    pub fn forget_targets(&mut self) {
        self.sized = None;
    }

    /// Makes the first pass from the scene's shader with this one after it, unless it is there. `parts`
    /// tells apart the variants of the scene's; `air_layout` holds what it reads of the frame.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        parts: u32,
        air_layout: &wgpu::BindGroupLayout,
        scene: impl FnOnce(&str) -> String,
    ) {
        if self.fill.iter().any(|(p, _)| *p == parts) {
            return;
        }
        let own = format!("{}\n{}", include_str!("shaders/fog_common.wgsl"), include_str!("shaders/fog.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fog"),
            source: wgpu::ShaderSource::Wgsl(scene(&own).into()),
        });
        let groups = [Some(air_layout), Some(&self.layouts[0])];
        self.fill.push((parts, compute(device, &module, &groups, "cs_fill")));
    }

    /// Lays the fog over `hdr`, a picture of `size`, whose depth is `depth`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        parts: u32,
        air: &wgpu::BindGroup,
        (hdr, size): (&wgpu::TextureView, (u32, u32)),
        depth: &wgpu::TextureView,
        uniform: &FogUniform,
        timer: &GpuTimer,
    ) {
        let Some((_, fill)) = self.fill.iter().find(|(p, _)| *p == parts) else { return };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let long = size.0.max(size.1).max(1);
        let cells = [size.0, size.1].map(|n| (n * ACROSS).div_ceil(long).max(1));
        if self.sized.as_ref().is_none_or(|s| s.depth != *depth || s.cells != cells) {
            self.sized = Some(self.sized(device, cells, depth));
        }
        let s = self.sized.as_ref().unwrap();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fog"),
                timestamp_writes: timer.compute_pass("fog"),
            });
            pass.set_pipeline(fill);
            pass.set_bind_group(0, air, &[]);
            pass.set_bind_group(1, &s.fill, &[]);
            pass.dispatch_workgroups(cells[0].div_ceil(4), cells[1].div_ceil(4), DEEP / 4);
            pass.set_pipeline(&self.add);
            pass.set_bind_group(0, &s.add, &[]);
            pass.dispatch_workgroups(cells[0].div_ceil(8), cells[1].div_ceil(8), 1);
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fog"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass("fog"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.lay);
        pass.set_bind_group(0, &s.lay, &[]);
        pass.draw(0..3, 0..1);
    }

    fn sized(&self, device: &wgpu::Device, cells: [u32; 2], depth: &wgpu::TextureView) -> Sized {
        let [air, sum] = [(); 2].map(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("fog"),
                    size: wgpu::Extent3d { width: cells[0], height: cells[1], depth_or_array_layers: DEEP },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: AIR_FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let uniform = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
        let sampler = wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.sampler) };
        let group = |k: usize, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fog"),
                layout: &self.layouts[k],
                entries,
            })
        };
        Sized {
            depth: depth.clone(),
            cells,
            fill: group(0, &[uniform.clone(), view(1, &air)]),
            add: group(1, &[uniform.clone(), view(1, &sum), view(2, &air)]),
            before: group(3, &[uniform.clone(), view(2, &sum), sampler.clone()]),
            lay: group(2, &[uniform, view(2, &sum), view(3, depth), sampler]),
        }
    }
}
