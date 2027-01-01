//! Edges smoothed by their shape (`Environment::fine_edges`, after SMAA: Jimenez et al., 2012): each step of a
//! jagged edge is followed both ways to where it turns, which tells what slanting line it stands for, and the pixels
//! along it get the share of both sides that line would have given them. Two passes find that, each of them doing
//! nothing where there is no edge, and a third changes only the pixels at edges. Off, nothing of it is made.
//!
//! The shares are worked out where the original looks them up in a picture made beforehand, and its separate search
//! for diagonals is left out: lines near 45 degrees come out a little rougher than they could.

use crate::timing::GpuTimer;

struct Sized {
    size: (u32, u32),
    /// The picture before.
    before: wgpu::Texture,
    /// Where the edges are, and the shares.
    made: [wgpu::TextureView; 2],
    groups: [wgpu::BindGroup; 3],
}

pub(crate) struct FineEdges {
    hdr: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    exposure: wgpu::Buffer,
    passes: [wgpu::RenderPipeline; 3],
    sized: Option<Sized>,
}

const EDGES: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
const SHARES: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

impl FineEdges {
    pub fn new(device: &wgpu::Device, hdr: wgpu::TextureFormat) -> FineEdges {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fine edges"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/fine_edges.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let picture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fine edges"),
            entries: &[entry(0, uniform), entry(1, picture), entry(2, picture)],
        });
        let whole = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fine edges"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let colour = wgpu::ColorTargetState { format: hdr, blend: None, write_mask: wgpu::ColorWrites::COLOR };
        let passes = [("fs_edges", EDGES.into()), ("fs_shares", SHARES.into()), ("fs_blend", colour)].map(
            |(entry, target): (&str, wgpu::ColorTargetState)| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&whole),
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
                    cache: crate::kept::store(device).as_ref(),
                })
            },
        );
        FineEdges {
            hdr,
            layout,
            exposure: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fine edges"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            passes,
            sized: None,
        }
    }

    /// Smooths the edges of `hdr`, the finished scene before its tone curve. `exposure` is what it will be shown
    /// with, which decides how plain an edge is to the eye.
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        hdr: (&wgpu::Texture, &wgpu::TextureView),
        exposure: f32,
        timer: &GpuTimer,
    ) {
        queue.write_buffer(&self.exposure, 0, bytemuck::bytes_of(&[exposure.max(0.0), 0.0, 0.0, 0.0]));
        let size = (hdr.0.width(), hdr.0.height());
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.targets(device, size));
        }
        let s = self.sized.as_ref().unwrap();
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(hdr.0.as_image_copy(), s.before.as_image_copy(), whole);
        for (i, view) in [&s.made[0], &s.made[1], hdr.1].into_iter().enumerate() {
            let load = if i == 2 { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fine edges"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass("fine edges"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.passes[i]);
            pass.set_bind_group(0, &s.groups[i], &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn targets(&self, device: &wgpu::Device, size: (u32, u32)) -> Sized {
        let image = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fine edges"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let before = image(self.hdr, wgpu::TextureUsages::COPY_DST);
        let made =
            [EDGES, SHARES].map(|f| image(f, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()));
        let picture = before.create_view(&Default::default());
        // (The first two read one picture each, and are given it twice.)
        let groups = [[&picture; 2], [&made[0]; 2], [&picture, &made[1]]].map(|[a, b]| {
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fine edges"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.exposure.as_entire_binding() },
                    view(1, a),
                    view(2, b),
                ],
            })
        });
        Sized { size, before, made, groups }
    }
}
