//! Soft particles ([`ParticleEmitter`]): dust, smoke, spray, sparks.
//!
//! Each emitter is one instanced draw of camera-facing cards over the lit, resolved frame, after
//! contact shadows and before bloom and tone mapping, so dust takes the frame's exposure and
//! glow but is not multisampled (blending large cards four times over is the cost to avoid).
//! The cards read the main pass's depth to hide behind nearer surfaces and to fade where they
//! meet one. Nothing is kept per particle: the shader places each from its slot number and the
//! emitter, whose `age` is the cloud's clock.
//!
//! Under a camera with a depth of field, a particle behind the lens's subject is spread into a
//! disc as wide as the blur at its own distance, and dimmed so it gives the same light: a far
//! spark becomes a soft round of light, as a far lamp does (`dof.rs`).

use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use velay_core::{EmitShape, EmitVelocity, ParticleBlend, ParticleEmitter};

/// Emitters drawn in one frame; any more are left out, farthest first.
pub(crate) const MAX_EMITTERS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmitterUniform {
    model: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_pos: [f32; 4],
    proj: [f32; 4],
    shape: [f32; 4],
    velocity: [f32; 4],
    direction: [f32; 4],
    gravity: [f32; 4],
    wind: [f32; 4],
    size: [f32; 4],
    color: [f32; 4],
    color_end: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient: [f32; 4],
    fog: [f32; 4],
    extra: [f32; 4],
    water: [f32; 4],
    water2: [f32; 4],
}

/// The uniform's size rounded up to the alignment dynamic offsets need.
const STRIDE: u64 = (std::mem::size_of::<EmitterUniform>() as u64).div_ceil(256) * 256;

/// What every emitter in a frame shares: the camera and the light.
pub(crate) struct ParticleFrame {
    pub view_proj: Mat4,
    pub eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// The near plane; negative (minus the near plane) for an orthographic view, whose depth
    /// buffer is linear between near and far.
    pub near: f32,
    pub far: f32,
    /// The way the sun's light travels, and its colour times intensity (zero without a sun).
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    /// Sky light on a particle, already scaled by the ambient intensity.
    pub ambient: Vec3,
    pub fog_color: Vec3,
    pub fog_density: f32,
    /// The height the fog lies up to, and the metres it thins over (`Environment::fog_falloff`).
    pub mist: [f32; 2],
    /// The camera's depth of field: how far in front of the camera its blur begins (metres), and
    /// how wide a disc a point is spread into for every metre beyond that (metres). Zeros: no lens.
    pub lens: [f32; 2],
}

pub(crate) struct Particles {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    /// This frame's draws: the emitter's slot in `uniforms` and how many cards it draws.
    draws: Vec<(u32, u32)>,
    staging: Vec<u8>,
}

impl Particles {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> Particles {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<EmitterUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    // The vertex stage reads it too, for how much of a blurred particle shows.
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled,
                    },
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles"),
            // The scene's depth is a multisampled texture unless edges are drawn with one sample.
            source: wgpu::ShaderSource::Wgsl(if multisampled {
                include_str!("shaders/particles.wgsl").into()
            } else {
                include_str!("shaders/particles.wgsl")
                    .replace("texture_depth_multisampled_2d", "texture_depth_2d")
                    .into()
            }),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
            // The depth is read in the shader: this pass draws on the resolved frame, which has none.
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles"),
            size: STRIDE * MAX_EMITTERS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Particles { layout, pipeline, uniforms, bind_group: None, draws: Vec::new(), staging: Vec::new() }
    }

    /// Binds the frame's depth (after the targets are made or resized).
    pub fn resize(&mut self, device: &wgpu::Device, depth: &wgpu::TextureView) {
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particles"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<EmitterUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
            ],
        }));
    }

    /// Readies this frame's emitters (each with its world matrix) and returns how many particle
    /// cards will be drawn. Zero means the pass, and keeping the depth for it, can be skipped.
    pub fn prepare(&mut self, queue: &wgpu::Queue, f: &ParticleFrame, emitters: &[(Mat4, ParticleEmitter)]) -> u32 {
        self.draws.clear();
        self.staging.clear();
        // Farthest first: clouds blend over the ones behind them.
        let mut order: Vec<(f32, usize)> = emitters
            .iter()
            .enumerate()
            .filter(|(_, (_, p))| p.visible && p.max > 0 && p.intensity > 0.0 && p.lifetime > 0.0)
            .map(|(i, (m, _))| (m.w_axis.truncate().distance_squared(f.eye), i))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if order.len() > MAX_EMITTERS {
            order.drain(..order.len() - MAX_EMITTERS);
        }
        let mut total = 0;
        for (slot, &(_, i)) in order.iter().enumerate() {
            let (model, p) = &emitters[i];
            let count = p.max.min(ParticleEmitter::MAX);
            let age = p.age;
            let radial = p.velocity == EmitVelocity::Radial;
            let u = EmitterUniform {
                model: model.to_cols_array_2d(),
                view_proj: f.view_proj.to_cols_array_2d(),
                cam_right: f.right.extend(age).into(),
                cam_up: f.up.extend(p.lifetime).into(),
                cam_pos: f.eye.extend(p.lifetime_jitter).into(),
                proj: [f.near, f.far, p.soft.max(1e-3), p.intensity.clamp(0.0, 1.0)],
                shape: [
                    match p.shape {
                        EmitShape::Point => 0.0,
                        EmitShape::Disc => 1.0,
                        EmitShape::Ring => 2.0,
                        EmitShape::Line => 3.0,
                    },
                    p.inner_radius.max(0.0),
                    p.radius.max(0.0),
                    if p.burst { 1.0 } else { 0.0 },
                ],
                velocity: [
                    if radial { 1.0 } else { 0.0 },
                    p.speed[0],
                    p.speed[1],
                    p.spread_deg.clamp(0.0, 180.0).to_radians(),
                ],
                // w: how many seconds of its motion each particle is stretched over (0: round).
                direction: if radial {
                    [p.lift[0], p.lift[1], 0.0, p.stretch.max(0.0)]
                } else {
                    [p.direction[0], p.direction[1], p.direction[2], p.stretch.max(0.0)]
                },
                gravity: [p.gravity[0], p.gravity[1], p.gravity[2], p.drag.max(0.0)],
                wind: [p.wind[0], p.wind[1], p.wind[2], (p.seed % 65_536) as f32],
                size: [p.size[0], p.size[1], count as f32, if p.lit { 1.0 } else { 0.0 }],
                color: p.color,
                color_end: p.color_end,
                sun_dir: f.sun_dir.extend(if p.blend == ParticleBlend::Additive { 1.0 } else { 0.0 }).into(),
                sun_color: f.sun_color.extend(f.lens[0]).into(),
                ambient: f.ambient.extend(f.lens[1]).into(),
                fog: f.fog_color.extend(f.fog_density.max(0.0)).into(),
                extra: [p.jets.min(count) as f32, p.fade[0].clamp(0.0, 1.0), p.fade[1].clamp(0.0, 1.0), 0.0],
                water: match &p.water {
                    Some(w) => [
                        w.nozzle.max(1e-4) * w.scale.max(1e-4),
                        w.surface.unwrap_or(0.0),
                        w.splash.clamp(0.0, 1.0),
                        w.scale.max(1e-4),
                    ],
                    None => [0.0; 4],
                },
                water2: match &p.water {
                    Some(w) => [
                        if w.laminar { 1.0 } else { 0.0 },
                        if w.surface.is_some() { 1.0 } else { 0.0 },
                        f.mist[0],
                        f.mist[1],
                    ],
                    None => [0.0, 0.0, f.mist[0], f.mist[1]],
                },
            };
            self.staging.extend_from_slice(bytemuck::bytes_of(&u));
            self.staging.resize((slot as u64 + 1) as usize * STRIDE as usize, 0);
            self.draws.push((slot as u32, count));
            total += count;
        }
        if !self.staging.is_empty() {
            queue.write_buffer(&self.uniforms, 0, &self.staging);
        }
        total
    }

    /// Lays the lens's blur over `hdr` if it was left for this pass, then draws the frame's ground
    /// mist, if it has any, its smoke, and then the emitters readied by
    /// [`Particles::prepare`] over `hdr`.
    pub fn draw(
        &self,
        enc: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        blurred: Option<&crate::dof::Dof>,
        mist: Option<&crate::mist::MistPass>,
        gas: Option<(&crate::gas::GasPass, wgpu::BindGroup)>,
        timer: &GpuTimer,
    ) {
        let bg = self.bind_group.as_ref().filter(|_| !self.draws.is_empty());
        if bg.is_none() && mist.is_none() && blurred.is_none() && gas.is_none() {
            return;
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("particles"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass("particles"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(d) = blurred {
            d.lay(&mut pass);
        }
        if let Some(m) = mist {
            m.lay(&mut pass);
        }
        if let Some((g, group)) = &gas {
            g.lay(&mut pass, group);
        }
        let Some(bg) = bg else { return };
        pass.set_pipeline(&self.pipeline);
        for &(slot, count) in &self.draws {
            pass.set_bind_group(0, bg, &[(slot as u64 * STRIDE) as u32]);
            pass.draw(0..4, 0..count);
        }
    }
}
