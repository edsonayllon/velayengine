//! Smoke and fire ([`Smoke`]), whose cells the simulation keeps in the world ([`SmokeState`]). Each is a
//! box drawn over the lit frame just before the particles; its pixels walk through a small 3D picture of what is in
//! the cells. How much light gets to each cell through the others is worked out here, on the CPU, when they
//! change: two sweeps over some thousands of cells.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use rustc_hash::FxHashMap;
use std::sync::Arc;
use velay_core::EntityId;
use velay_core::flow::{Smoke, SmokeState};

/// Most in one frame: the farthest are left out.
pub(crate) const MOST: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    out: [[f32; 4]; 4],
    into: [[f32; 4]; 4],
    cascade_vp: [[[f32; 4]; 4]; 4],
    cascade_splits: [f32; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient: [f32; 4],
    fire: [f32; 4],
    cells: [f32; 4],
    fog: [f32; 4],
    fog_shape: [f32; 4],
}

const STRIDE: u64 = (std::mem::size_of::<Uniform>() as u64).div_ceil(256) * 256;

/// What all of a frame's share.
pub(crate) struct GasFrame {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    pub cascade_splits: [f32; 4],
    /// w how many cascades there are
    pub eye: [f32; 4],
    pub forward: Vec3,
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub ambient: Vec3,
    pub fog: [f32; 4],
    pub mist: [f32; 2],
}

/// The picture of one, and what it was made of.
struct Made {
    air: Arc<Vec<u16>>,
    /// Toward the sun and up, in cells, and how much a cell hides.
    lit_by: [Vec3; 3],
    cells: [u32; 3],
    texture: wgpu::Texture,
    group: wgpu::BindGroup,
    seen: bool,
}

pub(crate) struct GasPass {
    multisampled: bool,
    layouts: [wgpu::BindGroupLayout; 2],
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    sampler: wgpu::Sampler,
    made: FxHashMap<EntityId, Made>,
    draws: Vec<EntityId>,
}

/// How much light gets to each cell from `toward` (in cells) through the others, where `hides` is how much a
/// full cell does on the way through it.
fn light(cells: [u32; 3], smoke: &[f32], toward: Vec3, hides: Vec3) -> Vec<f32> {
    let n = cells.map(|n| n as usize);
    let step = [1, n[0], n[0] * n[1]];
    let mut out = vec![1.0f32; smoke.len()];
    let size = toward.abs();
    let axis = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    if size[axis] <= 1e-6 {
        return out;
    }
    // Layer by layer from the lit side, each from the one before it: a slanted step to the next layer.
    let way = toward / size[axis];
    let thick = (way * hides).length();
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let up = toward[axis] > 0.0;
    for layer in 1..n[axis] {
        let k = if up { n[axis] - 1 - layer } else { layer };
        let before = if up { k + 1 } else { k - 1 };
        for b in 0..n[v] {
            for a in 0..n[u] {
                let (x, y) = (a as f32 + way[u], b as f32 + way[v]);
                let (fx, fy) = (x.floor(), y.floor());
                let (sx, sy) = (x - fx, y - fy);
                let mut sum = 0.0;
                for (dx, wx) in [(0.0, 1.0 - sx), (1.0, sx)] {
                    for (dy, wy) in [(0.0, 1.0 - sy), (1.0, sy)] {
                        let (qx, qy) = (fx + dx, fy + dy);
                        // From past the sides it comes unhindered.
                        let open = qx < 0.0 || qy < 0.0 || qx > n[u] as f32 - 1.0 || qy > n[v] as f32 - 1.0;
                        sum += wx
                            * wy
                            * if open {
                                1.0
                            } else {
                                let i = before * step[axis] + qx as usize * step[u] + qy as usize * step[v];
                                out[i] * (-smoke[i] * thick).exp()
                            };
                    }
                }
                out[k * step[axis] + a * step[u] + b * step[v]] = sum;
            }
        }
    }
    out
}

/// The picture of what is in the cells, four bytes each.
fn picture(cells: [u32; 3], air: &[u16], [sun, sky, hides]: [Vec3; 3]) -> Vec<u8> {
    let smoke: Vec<f32> = air.as_chunks::<5>().0.iter().map(|c| c[0] as f32 / 65535.0).collect();
    let sunlight = light(cells, &smoke, sun, hides);
    // (The sky's comes from all over: what is a little deep still has some.)
    let skylight = light(cells, &smoke, sky, hides * 0.5);
    let byte = |v: f32| (v * 255.0 + 0.5) as u8;
    let mut out = Vec::with_capacity(smoke.len() * 4);
    for (i, c) in air.as_chunks::<5>().0.iter().enumerate() {
        out.extend([byte(smoke[i].sqrt()), byte(c[1] as f32 / 65535.0), byte(sunlight[i]), byte(skylight[i])]);
    }
    out
}

impl GasPass {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat, multisampled: bool) -> GasPass {
        use wgpu::{ShaderStages as S, TextureSampleType as T, TextureViewDimension as D};
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let texture = |sample_type, view_dimension, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("smoke"), entries })
        };
        let layouts = [
            layout(&[
                entry(
                    0,
                    S::VERTEX_FRAGMENT,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Uniform>() as u64),
                    },
                ),
                entry(1, S::FRAGMENT, texture(T::Depth, D::D2, multisampled)),
                entry(2, S::FRAGMENT, texture(T::Depth, D::D2Array, false)),
                entry(3, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            ]),
            layout(&[
                entry(0, S::FRAGMENT, texture(T::Float { filterable: true }, D::D3, false)),
                entry(1, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ]),
        ];
        let text = include_str!("shaders/gas.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smoke"),
            source: wgpu::ShaderSource::Wgsl(if multisampled {
                text.into()
            } else {
                text.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()
            }),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smoke"),
            bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1])],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smoke"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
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
            cache: crate::kept::store(device).as_ref(),
        });
        GasPass {
            multisampled,
            layouts,
            pipeline,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("smoke"),
                size: STRIDE * MOST as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("smoke"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            made: FxHashMap::default(),
            draws: Vec::new(),
        }
    }

    pub fn multisampled(&self) -> bool {
        self.multisampled
    }

    /// Readies this frame's, each with where its entity stands, and returns how many will be drawn.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        f: &GasFrame,
        all: &[(EntityId, Mat4, Smoke, SmokeState)],
    ) -> u32 {
        self.draws.clear();
        self.made.values_mut().for_each(|m| m.seen = false);
        let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
        // Farthest first.
        let mut order: Vec<(f32, usize, Mat4)> = all
            .iter()
            .enumerate()
            .filter(|(_, (_, _, s, k))| s.visible && k.is_whole())
            .filter_map(|(i, (_, at, s, _))| {
                let size = Vec3::from_array(s.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 }));
                let out = *at * Mat4::from_translation(Vec3::new(-0.5, 0.0, -0.5) * size) * Mat4::from_scale(size);
                let into = out.inverse();
                into.is_finite().then(|| (out.transform_point3(Vec3::splat(0.5)).distance_squared(eye), i, out))
            })
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        order.drain(..order.len().saturating_sub(MOST));
        let mut bytes = Vec::with_capacity(order.len() * STRIDE as usize);
        for (_, i, out) in order {
            let (e, _, s, kept) = &all[i];
            let into = out.inverse();
            let cells = Vec3::from_array(kept.cells.map(|n| n as f32));
            // How far a cell reaches in the world each way, and which way in cells is toward the sun and up.
            let wide = Vec3::new(out.x_axis.length(), out.y_axis.length(), out.z_axis.length()) / cells;
            let hides = wide * s.thickness.max(0.0);
            let of = |v: Vec3| (into.transform_vector3(v) * cells).normalize_or_zero();
            let lit_by = [of(-f.sun_dir), of(Vec3::Y), hides];
            self.make(device, queue, *e, kept, lit_by);
            let color = Vec3::from_array(s.color).max(Vec3::ZERO);
            let u = Uniform {
                view_proj: f.view_proj,
                inv_view_proj: f.inv_view_proj,
                out: out.to_cols_array_2d(),
                into: into.to_cols_array_2d(),
                cascade_vp: f.cascade_vp,
                cascade_splits: f.cascade_splits,
                eye: f.eye,
                forward: f.forward.extend(out.determinant().signum()).into(),
                sun_dir: f.sun_dir.extend(0.0).into(),
                sun_color: (f.sun_color * color).extend(0.0).into(),
                ambient: (f.ambient * color).extend(0.0).into(),
                fire: [s.fire_color[0], s.fire_color[1], s.fire_color[2], s.fire.max(0.0)],
                cells: cells.extend(s.thickness.max(0.0)).into(),
                fog: f.fog,
                fog_shape: [f.mist[0], f.mist[1], 0.0, 0.0],
            };
            bytes.extend_from_slice(bytemuck::bytes_of(&u));
            bytes.resize((self.draws.len() + 1) * STRIDE as usize, 0);
            self.draws.push(*e);
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.uniforms, 0, &bytes);
        }
        self.made.retain(|_, m| m.seen);
        self.draws.len() as u32
    }

    fn make(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, e: EntityId, kept: &SmokeState, lit_by: [Vec3; 3]) {
        let old = self.made.remove(&e).filter(|m| m.cells == kept.cells);
        let size = wgpu::Extent3d { width: kept.cells[0], height: kept.cells[1], depth_or_array_layers: kept.cells[2] };
        let same = old.as_ref().is_some_and(|m| Arc::ptr_eq(&m.air, &kept.air.0) && m.lit_by == lit_by);
        let mut m = old.unwrap_or_else(|| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("smoke"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("smoke"),
                layout: &self.layouts[1],
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            Made { air: kept.air.0.clone(), lit_by, cells: kept.cells, texture, group, seen: true }
        });
        if !same {
            queue.write_texture(
                m.texture.as_image_copy(),
                &picture(kept.cells, &kept.air.0, lit_by),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: Some(size.height),
                },
                size,
            );
            (m.air, m.lit_by) = (kept.air.0.clone(), lit_by);
        }
        m.seen = true;
        self.made.insert(e, m);
    }

    /// What all of them read of the frame, for [`GasPass::lay`].
    pub fn group(
        &self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
        shadows: (&wgpu::TextureView, &wgpu::Sampler),
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke"),
            layout: &self.layouts[0],
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<Uniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(shadows.0) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(shadows.1) },
            ],
        })
    }

    /// Draws them in a pass over the lit frame.
    pub fn lay(&self, pass: &mut wgpu::RenderPass, group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        for (slot, e) in self.draws.iter().enumerate() {
            pass.set_bind_group(0, group, &[(slot as u64 * STRIDE) as u32]);
            pass.set_bind_group(1, &self.made[e].group, &[]);
            pass.draw(0..36, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cell in the middle keeps the light from what is behind it, and from nothing else.
    #[test]
    fn smoke_shades_what_is_behind_it() {
        let cells = [5, 6, 7];
        let at = |x: usize, y: usize, z: usize| x + 5 * (y + 6 * z);
        let mut smoke = vec![0.0; 5 * 6 * 7];
        smoke[at(2, 3, 3)] = 1.0;
        let down = light(cells, &smoke, Vec3::Y, Vec3::splat(2.0));
        assert!((down[at(2, 2, 3)] - (-2.0f32).exp()).abs() < 1e-5);
        assert!((down[at(2, 0, 3)] - (-2.0f32).exp()).abs() < 1e-5);
        assert_eq!((down[at(2, 3, 3)], down[at(2, 4, 3)], down[at(1, 2, 3)]), (1.0, 1.0, 1.0));
        // Slanted, its shadow falls to the side: light from +x and up.
        let slant = light(cells, &smoke, Vec3::new(1.0, 1.0, 0.0), Vec3::splat(2.0));
        assert!(slant[at(1, 2, 3)] < 0.1 && slant[at(2, 2, 3)] == 1.0);
    }
}
