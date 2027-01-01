//! What a ray meets in a running game (`RayTracing::reflections`). A ray query says which triangle of which thing it
//! hit; the shader (shaders/hits.wgsl) needs to know how that triangle looks. Devices without textures and buffers
//! picked by number can't reach every mesh's own, so [`HitBook`] keeps what rays need of all of them in one place:
//! each traced mesh's normals, texture coordinates and colours in one buffer, and a small copy of each picture in
//! one array. The rest of a material is in the frame's instances, which every pass can read.

use crate::resources::{Resources, WHITE};
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

/// A copy's side in pixels, and how many halves of it there are.
const SIDE: u32 = 64;
const LEVELS: u32 = 7;
/// The most pictures every device's arrays hold.
const MOST_PICTURES: u32 = 256;
const PICTURE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Words a vertex takes in the book: its normal in one, its texture coordinates in two, its colour in one.
const WORDS: u64 = 4;
/// What the sun's and the occlusion's rays meet, and what reflections do: bits of an instance's mask.
pub(crate) const SHADES: u8 = 1;
pub(crate) const SHOWS: u8 = 2;
/// What the lamps' rays meet: what casts shadows, but not what glows, which would hide the lamp inside it.
pub(crate) const DIMS: u8 = 4;

/// One thing in the scene that rays are cast against.
#[derive(Clone, Copy)]
pub(crate) struct Traced {
    pub model: u32,
    /// Its place, three rows of four.
    pub rows: [f32; 12],
    /// [`SHADES`], [`SHOWS`] and [`DIMS`].
    pub mask: u8,
    /// Where its static parts begin in the list of [`HitPart`]s, and how many they are.
    pub first: u32,
    pub parts: u32,
}

/// One static part of it, as the shader reads it (`MetPart` in hits.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct HitPart {
    /// Which of the frame's instances it is.
    pub instance: u32,
    /// Its first vertex in the model, and then in the book.
    pub vertices: u32,
    /// Its first index, the same way.
    pub indices: u32,
    /// Its material set, and then its pictures' places in the array, one more than that: its colour's, and 65536
    /// times what it glows with. 0 is none.
    pub pictures: u32,
    /// How often its picture goes into one turn of its texture coordinates.
    pub tiles: f32,
    /// How many metres its texture coordinates take to go from 0 to 1.
    pub span: f32,
    /// 1 where its vertices' colours count.
    pub tinted: u32,
    pub _pad: u32,
}

/// Where a model's vertices and indices are in the book, in words.
#[derive(Clone, Copy)]
struct Place {
    at: Option<(u32, u32)>,
    /// The last frame it was asked for.
    seen: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Job {
    count: u32,
    to: u32,
    _pad: [u32; 2],
}

struct Pictures {
    array: wgpu::Texture,
    view: wgpu::TextureView,
    layers: u32,
    /// Which layer each texture's copy is, and the last frame it was asked for. By the texture itself: one that is
    /// read in finer, or another under the same number, is another.
    of: FxHashMap<wgpu::Texture, (u32, u64)>,
    free: Vec<u32>,
}

impl Pictures {
    fn new(device: &wgpu::Device, layers: u32) -> Pictures {
        let array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pictures for rays"),
            size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: layers },
            mip_level_count: LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PICTURE,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Pictures { array, view, layers, of: FxHashMap::default(), free: (0..layers).rev().collect() }
    }
}

pub(crate) struct HitBook {
    /// What the shader reads: the book, the parts, the pictures and their sampler.
    pub layout: wgpu::BindGroupLayout,
    job_layout: wgpu::BindGroupLayout,
    vertices: wgpu::ComputePipeline,
    indices: wgpu::ComputePipeline,
    shrink_layout: wgpu::BindGroupLayout,
    shrink: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    book: wgpu::Buffer,
    used: u64,
    places: FxHashMap<(u32, u64), Place>,
    parts: wgpu::Buffer,
    pictures: Pictures,
    frame: u64,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl HitBook {
    pub fn new(device: &wgpu::Device) -> HitBook {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("book for rays"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hit_book.wgsl").into()),
        });
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let image = |view_dimension| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension,
            multisampled: false,
        };
        let filtering = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let (c, f) = (wgpu::ShaderStages::COMPUTE, wgpu::ShaderStages::FRAGMENT);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("what rays meet"),
            entries: &[
                entry(0, f, storage(true)),
                entry(1, f, storage(true)),
                entry(2, f, image(wgpu::TextureViewDimension::D2Array)),
                entry(3, f, filtering),
            ],
        });
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let job_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("book for rays"),
            entries: &[entry(0, c, storage(true)), entry(1, c, storage(false)), entry(2, c, uniform)],
        });
        let shrink_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pictures for rays"),
            entries: &[entry(3, f, image(wgpu::TextureViewDimension::D2)), entry(4, f, filtering)],
        });
        let made_of = |group| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("book for rays"),
                bind_group_layouts: &[Some(group)],
                immediate_size: 0,
            })
        };
        let job = made_of(&job_layout);
        let compute = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&job),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let shrink = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pictures for rays"),
            layout: Some(&made_of(&shrink_layout)),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shrink"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_shrink"),
                targets: &[Some(PICTURE.into())],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        });
        HitBook {
            vertices: compute("cs_vertices"),
            indices: compute("cs_indices"),
            layout,
            job_layout,
            shrink_layout,
            shrink,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("pictures for rays"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            book: buffer(device, "book for rays", 1 << 20),
            used: 0,
            places: FxHashMap::default(),
            parts: buffer(device, "parts for rays", 1 << 12),
            pictures: Pictures::new(device, 16),
            frame: 0,
        }
    }

    /// Sees to it that everything in `traced` is in the book, and turns `parts` from what the model has them under
    /// into what the book does. What there is no room for loses its [`SHOWS`]: no reflection finds it.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        res: &Resources,
        traced: &mut [Traced],
        parts: &mut [HitPart],
    ) {
        self.frame += 1;
        self.find_places(device, queue, enc, res, traced);
        for t in traced.iter_mut().filter(|t| t.mask & SHOWS != 0) {
            let of = &mut parts[t.first as usize..][..t.parts as usize];
            match self.places.get(&(t.model, res.model(t.model).made)).and_then(|p| p.at) {
                Some((vertices, indices)) => {
                    for p in of {
                        p.vertices = vertices + p.vertices * WORDS as u32;
                        p.indices += indices;
                    }
                }
                None => t.mask &= !SHOWS,
            }
        }
        self.find_pictures(device, enc, res, parts);
        let bytes: &[u8] = bytemuck::cast_slice(parts);
        if bytes.len() as u64 > self.parts.size() {
            self.parts = buffer(device, "parts for rays", (bytes.len() as u64).next_power_of_two());
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.parts, 0, bytes);
        }
    }

    fn find_places(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        res: &Resources,
        traced: &[Traced],
    ) {
        let size = |model: u32| {
            let m = res.model(model);
            let stride = std::mem::size_of::<crate::resources::Vertex>() as u64;
            (m.vertices.size() / stride * WORDS, m.indices.size() / 4)
        };
        let most = device.limits().max_storage_buffer_binding_size.min(device.limits().max_buffer_size);
        let mut missing: Vec<(u32, u64)> = Vec::new();
        let mut last = None;
        for t in traced.iter().filter(|t| t.mask & SHOWS != 0) {
            let key = (t.model, res.model(t.model).made);
            if last.replace(key) == Some(key) {
                continue;
            }
            match self.places.get_mut(&key) {
                Some(place) => place.seen = self.frame,
                None => {
                    self.places.insert(key, Place { at: None, seen: self.frame });
                    missing.push(key);
                }
            }
        }
        let need = |of: &[(u32, u64)]| of.iter().map(|k| size(k.0)).map(|(v, i)| v + i).sum::<u64>();
        if !missing.is_empty() && self.used + need(&missing) > self.book.size() / 4 {
            // Written anew, without what is no longer there.
            self.places.retain(|_, p| p.seen == self.frame);
            missing = self.places.keys().copied().collect();
            missing.sort_unstable();
            self.used = 0;
            let need = need(&missing) * 4;
            if need > self.book.size() {
                self.book = buffer(device, "book for rays", (need + need / 2).next_multiple_of(4).min(most));
            }
        }
        for key in missing {
            let model = res.model(key.0);
            let (vertices, indices) = size(key.0);
            let fits = self.used + vertices + indices <= self.book.size() / 4
                && model.vertices.size().max(model.indices.size()) <= most;
            let at = fits.then(|| {
                let at = (self.used as u32, (self.used + vertices) as u32);
                self.write(device, queue, enc, (&self.vertices, &model.vertices), vertices / WORDS, at.0);
                self.write(device, queue, enc, (&self.indices, &model.indices), indices, at.1);
                self.used += vertices + indices;
                at
            });
            self.places.insert(key, Place { at, seen: self.frame });
        }
    }

    /// Writes `count` of a model's vertices or indices into the book.
    fn write(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        (pipeline, from): (&wgpu::ComputePipeline, &wgpu::Buffer),
        count: u64,
        to: u32,
    ) {
        let job = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("book for rays"),
            size: std::mem::size_of::<Job>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&job, 0, bytemuck::bytes_of(&Job { count: count as u32, to, _pad: [0; 2] }));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("book for rays"),
            layout: &self.job_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: from.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.book.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: job.as_entire_binding() },
            ],
        });
        // (Rows of as many groups as a device takes one way; `id_of` in the shader.)
        let groups = (count as u32).div_ceil(64);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
    }

    // (A texture is told from others by which it is, never by what is in it.)
    #[allow(clippy::mutable_key_type)]
    fn find_pictures(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        res: &Resources,
        parts: &mut [HitPart],
    ) {
        // The same few sets come again and again.
        let mut of_set: FxHashMap<u32, u32> = FxHashMap::default();
        let mut sets: Vec<u32> = parts.iter().map(|p| p.pictures).collect();
        sets.sort_unstable();
        sets.dedup();
        let shown = |set: u32| {
            let maps = res.set_maps(set);
            [maps[0], maps[3]].map(|id| (id != WHITE).then(|| res.texture(id)))
        };
        let wanted: rustc_hash::FxHashSet<_> =
            sets.iter().flat_map(|s| shown(*s)).flatten().map(|t| t.shows().clone()).collect();
        let (frame, pictures) = (self.frame, &mut self.pictures);
        for (texture, (_, seen)) in &mut pictures.of {
            if wanted.contains(texture) {
                *seen = frame;
            }
        }
        let free = &mut pictures.free;
        pictures.of.retain(|_, (layer, seen)| {
            let keep = *seen == frame;
            if !keep {
                free.push(*layer);
            }
            keep
        });
        let room = (wanted.len() as u32).min(MOST_PICTURES);
        if room > pictures.layers {
            *pictures = Pictures::new(device, room.next_power_of_two().min(MOST_PICTURES));
        }
        for set in sets {
            let mut packed = 0;
            for (k, texture) in shown(set).into_iter().enumerate() {
                let Some(texture) = texture else { continue };
                let layer = match pictures.of.get(texture.shows()) {
                    Some((layer, _)) => *layer,
                    None => {
                        let Some(layer) = pictures.free.pop() else { continue };
                        let shrink = (&self.shrink_layout, &self.shrink, &self.sampler);
                        copy(device, enc, shrink, &texture.view, (&pictures.array, layer));
                        pictures.of.insert(texture.shows().clone(), (layer, frame));
                        layer
                    }
                };
                packed |= (layer + 1) << (16 * k);
            }
            of_set.insert(set, packed);
        }
        for p in parts {
            p.pictures = of_set[&p.pictures];
        }
    }

    /// What the shader reads.
    pub fn group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("what rays meet"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.book.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.parts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.pictures.view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

/// The most groups a device takes one way.
const ROW: u32 = 65535;

/// Draws a small copy of a picture, and each half of it, into a layer of the array.
fn copy(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    (layout, pipeline, sampler): (&wgpu::BindGroupLayout, &wgpu::RenderPipeline, &wgpu::Sampler),
    from: &wgpu::TextureView,
    (array, layer): (&wgpu::Texture, u32),
) {
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pictures for rays"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(from) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    });
    for level in 0..LEVELS {
        let view = array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: level,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pictures for rays"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
