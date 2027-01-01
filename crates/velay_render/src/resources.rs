//! GPU-side meshes and textures: upload, caching by key, hot reload of files and the error list
//! the server reports to agents.

use crate::assets::{self, AssetMaterial, ModelData};
use crate::streaming::{Source, Streamed, Streaming};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
// The browser has no `std::time::Instant` (it panics); this is the same type natively.
use velay_core::mesh::MeshData;
use velay_core::{MeshSource, Primitive};
use web_time::Instant;
use wgpu::util::DeviceExt;

/// How often a cached file's modification time is checked. Agents rewrite forged assets in
/// place; a quarter second keeps edit-to-see fast without stat-ing files every frame.
const POLL: Duration = Duration::from_millis(250);
/// The error list stays short: it is for an agent to read, not a log.
const MAX_ERRORS: usize = 16;

/// The texture id that means "no texture" (a 1x1 white texel). It is also the neutral ORM and
/// emissive map: occlusion 1 and the material's own roughness, metallic and emissive factors.
pub(crate) const WHITE: u32 = 0;
/// A 1x1 flat tangent-space normal (linear), for parts with no normal map.
pub(crate) const FLAT_NORMAL: u32 = 1;
/// The material set of an untextured surface: white base, flat normal, white ORM and emissive.
pub(crate) const DEFAULT_SET: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// xyz along +U, w handedness (see `MeshData::tangents`).
    pub tangent: [f32; 4],
    /// Its colour (`MeshData::colors`): the root of each channel, 255 = 1, so that dark ones keep their steps.
    pub color: [u8; 4],
}

impl Vertex {
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 5 => Float32x4, 6 => Unorm8x4];

    /// Where it lies on the picture of the light baked onto it, in place of a colour: 16 bits each way.
    pub fn placed([u, v]: [u16; 2]) -> [u8; 4] {
        let ([a, b], [c, d]) = (u.to_be_bytes(), v.to_be_bytes());
        [a, b, c, d]
    }

    pub fn colored(c: [f32; 3]) -> [u8; 4] {
        let [r, g, b] = c.map(|v| (v.clamp(0.0, 1.0).sqrt() * 255.0).round() as u8);
        [r, g, b, 255]
    }
}

/// Per-vertex skin attributes, in a second vertex buffer so static meshes don't pay for them.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SkinVertex {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// A material resolved to GPU texture ids.
#[derive(Clone, Debug)]
pub(crate) struct PartMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub unlit: bool,
    pub alpha_cutoff: f32,
    pub texture: u32,
    /// Normal map texture id (`FLAT_NORMAL` when none) and its strength (0 when none).
    pub normal: u32,
    pub normal_scale: f32,
    /// The bind group of all four maps, with the ORM and emissive maps (or `WHITE`) that only it
    /// carries (see [`Resources::material_set`]).
    pub set: u32,
    /// Light scattered under the surface, 0..1 (skin).
    pub subsurface: f32,
    /// Its vertices have colours of their own.
    pub colored: bool,
}

/// The four maps a lit surface reads, by texture id: base colour, normal, ORM and emissive.
pub(crate) type Maps = [u32; 5];

pub(crate) struct GpuPart {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub skinned: bool,
    /// Some of this part's vertices have morph deltas (it reads `GpuModel::morph`).
    pub morphed: bool,
    pub material: PartMaterial,
    /// Its coarser versions, finest first: where each is in [`GpuModel::parts`], and how far it
    /// strays from this one in the model's units (see `lod`).
    pub levels: Vec<(u16, f32)>,
    /// How many of the model's units its texture coordinates take to go from 0 to 1 (`streaming::span`).
    pub span: f32,
}

/// Where a model's morph target deltas live in the shared morph buffer.
///
/// Layout: for target `t` and model vertex `v` in `first_vertex..first_vertex + vertex_count`,
/// the POSITION delta is vec4 `base + (t * vertex_count + v - first_vertex) * stride`, and the
/// NORMAL delta follows it when `stride` is 2. Only the vertex range of parts that have targets
/// is stored, so a body with a morphing face doesn't pay for its hands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MorphInfo {
    pub base: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub targets: u32,
    pub stride: u32,
    /// The longest position delta: how far a morph can move a vertex past the rest bounds.
    pub reach: f32,
    /// What is kept is where each vertex's branch and leaf turn instead (swing.rs), and there are no targets;
    /// `reach` is then how long the longest branch is.
    pub swings: bool,
}

/// Skeleton data the renderer needs per frame: the rest pose and per-bone bounds.
pub(crate) struct SkinInfo {
    pub rest_skin: Vec<Mat4>,
    pub spheres: Vec<(Vec3, f32)>,
    /// Its bones' parts as capsules (limbs.rs).
    pub limbs: Vec<crate::limbs::Limb>,
}

pub(crate) struct GpuModel {
    /// Told apart from whatever else had, or will have, the same id.
    pub made: u64,
    pub vertices: wgpu::Buffer,
    pub skin_vertices: Option<wgpu::Buffer>,
    pub indices: wgpu::Buffer,
    /// The model's parts, then every part's coarser levels: the same vertices and material, fewer
    /// triangles.
    pub parts: Vec<GpuPart>,
    /// How many of `parts` are the model itself; the rest are levels.
    pub full_parts: usize,
    /// Local bounds (rest pose for skinned models).
    pub bounds: (Vec3, Vec3),
    pub skin: Option<SkinInfo>,
    pub morph: Option<MorphInfo>,
    /// Loaded from a file, so its own materials apply when the `MeshRenderer` keeps the default.
    pub from_asset: bool,
    /// Embedded textures this model owns (freed with it).
    pub textures: Vec<u32>,
    /// A part of it has holes cut by its picture.
    pub cut_out: bool,
    /// The picture of the light baked onto it, one of those, which its vertices say their places on.
    pub light: Option<u32>,
    /// The model's static parts as ray-tracing geometry, on devices that trace rays. `None` for
    /// a model with nothing static in it or with a cut-out part (rays would hit the whole card,
    /// holes included); those cast through the shadow maps.
    pub blas: Option<wgpu::Blas>,
}

pub(crate) struct GpuTexture {
    /// This is the overview of a picture that is held in squares.
    mosaic: Option<Box<crate::mosaic::Whole>>,
    /// The texture alone with the material sampler (UI images, the mirrored view's layout).
    pub bind_group: wgpu::BindGroup,
    /// The texture with the pixel sampler: enlarged texels stay square and nothing wraps
    /// (sprites that aren't `smooth`).
    pub pixel_bind_group: wgpu::BindGroup,
    pub view: wgpu::TextureView,
    /// Width and height in pixels (of the uploaded image, before any downsampling for mips).
    pub size: (u32, u32),
    /// What `view` shows: the picture's levels from the finest held.
    texture: wgpu::Texture,
    /// For a picture that can be read from its file again, and so held in part.
    streamed: Option<Streamed>,
}

impl GpuTexture {
    /// The texture that `view` is of: another one when it is read in finer or coarser.
    pub fn shows(&self) -> &wgpu::Texture {
        &self.texture
    }
}

/// A texture a world-space UI panel is drawn into, with a full mip chain so the panel stays
/// clean when it is small or seen at an angle.
pub(crate) struct PanelTarget {
    /// Its slot in the texture list (sampled through every level).
    pub id: u32,
    pub size: (u32, u32),
    /// Each level alone in [`PanelTarget::UI_FORMAT`], to draw into: level 0 takes the UI, the
    /// rest are halved from above.
    levels: Vec<wgpu::TextureView>,
    /// Level `i` as a source, for drawing level `i + 1`.
    sources: Vec<wgpu::BindGroup>,
    /// The texture itself, for laying a redrawn part of the UI into level 0.
    texture: wgpu::Texture,
}

impl PanelTarget {
    /// The format a panel's UI is drawn in: its sRGB-encoded bytes as they are, so the UI pass
    /// encodes each colour itself and blending happens on encoded values, as on a 2D canvas in a
    /// browser or Godot. Blended in linear light (an sRGB view) a glyph's antialiased edge comes
    /// out lighter, and dark text on paper reads thin and grey. The scene and the mip levels
    /// read it the same way: the mip levels are halved on encoded values and the scene filters
    /// encoded values, decoding only the result (scene.wgsl `panel_sample`).
    pub const UI_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// The full-size level, which the panel's UI is drawn into, in [`PanelTarget::UI_FORMAT`].
    pub fn top(&self) -> &wgpu::TextureView {
        &self.levels[0]
    }

    /// The texture, whose level 0 a part of the UI drawn again is copied into.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
}

/// Identifies a built-in primitive without allocating.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PrimKey(u8, [u32; 3]);

pub(crate) fn prim_key(p: &Primitive) -> PrimKey {
    let b = |f: f32| f.to_bits();
    match *p {
        Primitive::Cube { size } => PrimKey(0, [b(size[0]), b(size[1]), b(size[2])]),
        Primitive::Sphere { radius } => PrimKey(1, [b(radius), 0, 0]),
        Primitive::Plane { size } => PrimKey(2, [b(size[0]), b(size[1]), 0]),
        Primitive::Capsule { radius, height } => PrimKey(3, [b(radius), b(height), 0]),
        Primitive::Cylinder { radius, height } => PrimKey(4, [b(radius), b(height), 0]),
        Primitive::Cone { radius, height } => PrimKey(5, [b(radius), b(height), 0]),
        Primitive::Torus { radius, tube } => PrimKey(6, [b(radius), b(tube), 0]),
    }
}

/// A file-backed (or registered) cache entry.
struct Slot {
    /// `None` for meshes registered in memory, which never reload.
    path: Option<PathBuf>,
    stamp: Option<SystemTime>,
    checked: Option<Instant>,
    id: Option<u32>,
    error: Option<String>,
    /// The frame it was last wanted in.
    asked: u64,
}

pub(crate) struct Resources {
    models: Vec<Option<GpuModel>>,
    free_models: Vec<u32>,
    /// Goes up whenever a model id comes to mean other geometry (a model added, replaced or
    /// dropped), for whoever keeps something drawn from models between frames.
    pub model_epoch: u64,
    /// Goes up whenever a texture, a material's set of maps or the morph targets change, for
    /// whoever keeps a frame drawn from them (`Renderer`'s still frame).
    pub content_epoch: u64,
    textures: Vec<Option<GpuTexture>>,
    free_textures: Vec<u32>,
    /// Render-target textures by key (world-space UI panels, keyed by entity).
    targets: FxHashMap<u64, PanelTarget>,
    /// Draws each mip level of a render target from the one above it.
    mip_pipeline: wgpu::RenderPipeline,
    /// Bilinear, clamped: the tap that halves a level.
    mip_sampler: wgpu::Sampler,
    prims: FxHashMap<PrimKey, u32>,
    assets: FxHashMap<String, Slot>,
    /// The triangles of the meshes games registered (`keep_registered`).
    registered: FxHashMap<String, std::sync::Arc<MeshData>>,
    /// The triangles of the last few meshes a height map shaped, for the decals on them.
    pub raised: std::sync::Mutex<Vec<(String, std::sync::Arc<MeshData>)>>,
    texture_files: FxHashMap<String, Slot>,
    /// When each file texture nothing names was first found so (`free_unnamed`).
    unnamed_since: FxHashMap<String, Instant>,
    /// Asset keys in the order their errors happened, so the list reads oldest to newest.
    error_order: Vec<(bool, String)>,
    pub texture_layout: wgpu::BindGroupLayout,
    /// Group 1 of the lit scene pipelines: base colour, sampler, normal, ORM, emissive.
    pub material_layout: wgpu::BindGroupLayout,
    /// Bind groups of every map combination in use, by id (`None` = free slot).
    sets: Vec<Option<(Maps, wgpu::BindGroup)>>,
    set_of: FxHashMap<Maps, u32>,
    free_sets: Vec<u32>,
    sampler: wgpu::Sampler,
    /// Nearest when enlarged, averaged when shrunk, clamped at the edges: pixel art.
    pixel_sampler: wgpu::Sampler,
    pub asset_root: Option<PathBuf>,
    /// Morph deltas of every model that has targets (see [`MorphInfo`]), by model id.
    morph_blocks: std::collections::BTreeMap<u32, Vec<[f32; 4]>>,
    /// All morph blocks packed into one storage buffer, rebuilt when a morphing model loads.
    pub morph_buf: wgpu::Buffer,
    /// Bumped whenever `morph_buf` is replaced, so bind groups that use it are rebuilt.
    pub morph_generation: u64,
    /// The device has ray queries: models get a [`GpuModel::blas`].
    ray_tracing: bool,
    /// How much of each picture is held.
    pub streaming: Streaming,
    /// Pictures made so far, which tells them apart.
    made: u64,
    /// Models read before they are wanted.
    pub ahead: crate::models::Ahead,
    /// Frames gathered so far.
    pub frame: u64,
}

impl Resources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Resources {
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        // Bindings 0 and 1 match `texture_layout`, so the water pass (which samples only
        // `base_tex`) can keep binding a single-texture group from the same shader.
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material maps"),
            entries: &[
                tex_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                tex_entry(5),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let pixel_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pixel"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mip"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mip.wgsl").into()),
        });
        let mip_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mip"),
            bind_group_layouts: &[Some(&texture_layout)],
            immediate_size: 0,
        });
        // A panel's levels, each halved from the one above on sRGB-encoded values
        // (`PanelTarget::UI_FORMAT`), as a 2D canvas shrinks.
        let mip_pipeline = {
            let format = PanelTarget::UI_FORMAT;
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mip"),
                layout: Some(&mip_layout),
                vertex: wgpu::VertexState {
                    module: &mip_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &mip_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        let mip_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mip"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut r = Resources {
            models: Vec::new(),
            free_models: Vec::new(),
            model_epoch: 0,
            streaming: Streaming::default(),
            made: 0,
            ahead: Default::default(),
            frame: 1,
            content_epoch: 0,
            textures: Vec::new(),
            free_textures: Vec::new(),
            targets: FxHashMap::default(),
            mip_pipeline,
            mip_sampler,
            prims: FxHashMap::default(),
            assets: FxHashMap::default(),
            registered: FxHashMap::default(),
            raised: Default::default(),
            texture_files: FxHashMap::default(),
            unnamed_since: FxHashMap::default(),
            error_order: Vec::new(),
            texture_layout,
            material_layout,
            sets: Vec::new(),
            set_of: FxHashMap::default(),
            free_sets: Vec::new(),
            pixel_sampler,
            sampler,
            asset_root: None,
            morph_blocks: Default::default(),
            morph_buf: morph_buffer(device, &[]),
            morph_generation: 0,
            ray_tracing: device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        };
        let white = image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]));
        let id = r.upload_texture(device, queue, &white, false, None);
        debug_assert_eq!(id, WHITE);
        let flat = image::RgbaImage::from_pixel(1, 1, image::Rgba([128, 128, 255, 255]));
        let id = r.upload_texture(device, queue, &flat, true, None);
        debug_assert_eq!(id, FLAT_NORMAL);
        let id = r.material_set(device, [WHITE, FLAT_NORMAL, WHITE, WHITE, WHITE]);
        debug_assert_eq!(id, DEFAULT_SET);
        r
    }

    /// Whether a set of material maps holds anything beyond the base colour's (a normal, an
    /// occlusion/roughness/metal or an emissive map): where it doesn't, the scene shader's
    /// variant that reads none of them draws the same picture.
    pub fn set_has_maps(&self, set: u32) -> bool {
        self.sets
            .get(set as usize)
            .and_then(|s| s.as_ref())
            .is_none_or(|(maps, _)| maps[1] != FLAT_NORMAL || maps[2] != WHITE || maps[3] != WHITE)
    }

    /// The textures of a material set.
    pub fn set_maps(&self, set: u32) -> Maps {
        self.sets.get(set as usize).and_then(|s| s.as_ref()).map_or([WHITE, FLAT_NORMAL, WHITE, WHITE, WHITE], |s| s.0)
    }

    /// The bind group id for a combination of maps, created on first use. Sets are dropped when
    /// any of their textures is freed, so an id never outlives what it binds.
    pub fn material_set(&mut self, device: &wgpu::Device, maps: Maps) -> u32 {
        if let Some(&id) = self.set_of.get(&maps) {
            return id;
        }
        let bg = self.set_group(device, maps);
        let id = match self.free_sets.pop() {
            Some(id) => {
                self.sets[id as usize] = Some((maps, bg));
                id
            }
            None => {
                self.sets.push(Some((maps, bg)));
                (self.sets.len() - 1) as u32
            }
        };
        self.set_of.insert(maps, id);
        self.content_epoch += 1;
        id
    }

    /// What a set of maps is drawn with.
    fn set_group(&self, device: &wgpu::Device, maps: Maps) -> wgpu::BindGroup {
        let view = |id: u32| &self.texture(id).view;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material maps"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view(maps[0])) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(view(maps[1])) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(view(maps[2])) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view(maps[3])) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(view(maps[4])) },
            ],
        })
    }

    /// The bind group of a material set (the default maps if the id went stale).
    pub fn set_bind_group(&self, id: u32) -> &wgpu::BindGroup {
        match self.sets.get(id as usize) {
            Some(Some((_, bg))) => bg,
            _ => &self.sets[DEFAULT_SET as usize].as_ref().expect("the default set is never freed").1,
        }
    }

    pub fn model(&self, id: u32) -> &GpuModel {
        self.models[id as usize].as_ref().expect("live model id")
    }

    /// A texture's bind group with the pixel sampler (`GpuTexture::pixel_bind_group`).
    fn pixel_group(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixel texture"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.pixel_sampler) },
            ],
        })
    }

    pub fn texture(&self, id: u32) -> &GpuTexture {
        self.textures
            .get(id as usize)
            .and_then(|t| t.as_ref())
            .unwrap_or_else(|| self.textures[WHITE as usize].as_ref().unwrap())
    }

    /// The large picture that a texture is the overview of.
    pub fn mosaic(&self, id: u32) -> Option<&crate::mosaic::Whole> {
        self.textures.get(id as usize)?.as_ref()?.mosaic.as_deref()
    }

    pub fn resolve(&self, key: &str) -> PathBuf {
        velay_assets::resolve(self.asset_root.as_deref(), key)
    }

    /// The model for a mesh source, loading or reloading it as needed. `None` means missing.
    pub fn model_for(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, src: &MeshSource) -> Option<u32> {
        match src {
            MeshSource::Primitive(p) => {
                let k = prim_key(p);
                if let Some(&id) = self.prims.get(&k) {
                    return Some(id);
                }
                let data = ModelData::from_mesh(&MeshData::from_primitive(p));
                let id = self.insert_model(device, queue, &data, false, None);
                self.prims.insert(k, id);
                Some(id)
            }
            MeshSource::Asset { asset } => self.asset_model(device, queue, asset),
        }
    }

    fn asset_model(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: &str) -> Option<u32> {
        let now = Instant::now();
        let frame = self.frame;
        if let Some(slot) = self.assets.get_mut(key) {
            slot.asked = frame;
            // A shipped game's files don't change: once read, a file isn't looked at again.
            let due = slot.path.is_some()
                && velay_assets::watching_files()
                && slot.checked.is_none_or(|t| now.duration_since(t) >= POLL);
            if !due {
                return slot.id;
            }
        }
        let path = match self.assets.get(key) {
            Some(slot) => slot.path.clone()?,
            None => self.resolve(key),
        };
        let stamp = velay_assets::file_stamp(&path);
        if let Some(slot) = self.assets.get_mut(key) {
            slot.checked = Some(now);
            if slot.stamp == stamp && (slot.id.is_some() || slot.error.is_some()) {
                return slot.id;
            }
        }
        // New, changed, appeared or vanished: (re)load.
        let result = if stamp.is_none() {
            Err(anyhow::anyhow!("asset file not found: {}", path.display()))
        } else {
            self.ahead.take(key, stamp).unwrap_or_else(|| load_model_file(&path))
        };
        let old = self.assets.get(key).and_then(|s| s.id);
        let (id, error) = match result {
            Ok(data) => {
                let id = match old {
                    Some(id) => {
                        self.replace_model(device, queue, id, &data, Some(&path));
                        id
                    }
                    None => self.insert_model(device, queue, &data, true, Some(&path)),
                };
                log::info!("loaded asset {key}");
                (Some(id), None)
            }
            // A broken edit keeps the last good version on screen; the error says why it's stale.
            Err(e) => (old, Some(format!("{key}: {e:#}"))),
        };
        self.set_error(false, key, error.is_some());
        self.assets.insert(
            key.to_string(),
            Slot { path: Some(path), stamp, checked: Some(now), id, error, asked: self.frame },
        );
        id
    }

    /// Registers an in-memory mesh under `key` (replacing any earlier one).
    pub fn register(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: &str, mesh: &MeshData) {
        let data = ModelData::from_mesh(mesh);
        let old = self.assets.get(key).and_then(|s| s.id);
        let id = match old {
            Some(id) => {
                self.replace_model(device, queue, id, &data, None);
                id
            }
            None => self.insert_model(device, queue, &data, false, None),
        };
        self.set_error(false, key, false);
        self.assets.insert(
            key.to_string(),
            Slot { path: None, stamp: None, checked: None, id: Some(id), error: None, asked: self.frame },
        );
    }

    /// Registers a model with materials and pictures of its own under `key`, as one from a file is.
    /// With the `file` its pictures are in they can be held in part. `own` says its materials count as a file's do.
    pub fn register_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &str,
        data: &ModelData,
        file: Option<&Path>,
        own: bool,
    ) {
        let id = self.insert_model(device, queue, data, true, file);
        if let Some(m) = &mut self.models[id as usize] {
            m.from_asset = own;
        }
        self.assets.insert(
            key.to_string(),
            Slot { path: None, stamp: None, checked: None, id: Some(id), error: None, asked: self.frame },
        );
    }

    /// Tells of `key`, which couldn't be made, among the asset errors until it is unregistered.
    pub fn tell(&mut self, key: &str, error: String) {
        self.assets.insert(
            key.to_string(),
            Slot { path: None, stamp: None, checked: None, id: None, error: Some(error), asked: self.frame },
        );
        self.set_error(false, key, true);
    }

    /// The triangles of the mesh a game registered under `key`.
    pub fn registered(&self, key: &str) -> Option<&std::sync::Arc<MeshData>> {
        self.registered.get(key)
    }

    /// Keeps the triangles of a mesh a game registers, for what is worked out from them (decals).
    pub fn keep_registered(&mut self, key: &str, mesh: &MeshData) {
        self.registered.insert(key.to_string(), std::sync::Arc::new(mesh.clone()));
    }

    /// Drops a mesh registered under `key` (see [`Resources::register`]) and frees what it held.
    pub fn unregister(&mut self, key: &str) {
        self.registered.remove(key);
        let Some(id) = self.assets.remove(key).and_then(|s| s.id) else { return };
        self.model_epoch += 1;
        if let Some(old) = self.models[id as usize].take() {
            for t in old.textures {
                self.free_texture(t);
            }
            self.free_models.push(id);
        }
    }

    /// Makes the next use of a file-backed asset check its file now instead of after the poll
    /// interval: for a caller that has just rewritten it and renders at once.
    pub fn refresh_asset(&mut self, key: &str) {
        if let Some(slot) = self.assets.get_mut(key) {
            slot.checked = None;
        }
    }

    /// Whether there is a model under `key`, and not only word that it couldn't be made.
    pub fn has_asset(&self, key: &str) -> bool {
        self.assets.get(key).is_some_and(|s| s.id.is_some())
    }

    /// Whether there is a file `key`, now.
    pub fn is_there(&self, key: &str) -> bool {
        velay_assets::file_stamp(&self.resolve(key)).is_some()
    }

    /// Pixel size of an already loaded texture file.
    pub fn texture_size(&self, key: &str) -> Option<(u32, u32)> {
        let id = self.texture_files.get(key)?.id?;
        self.textures.get(id as usize)?.as_ref().map(|t| t.size)
    }

    /// The texture for a project path, loading or reloading it as needed (white when missing), for
    /// whatever shows it: held whole.
    pub fn texture_for(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: &str) -> u32 {
        let id = self.texture_file(device, queue, key, key, false);
        let streamed = self.textures.get_mut(id as usize).and_then(|t| t.as_mut()?.streamed.as_mut());
        if let Some(s) = streamed.filter(|s| !s.whole || (s.top > 0 && !s.resting())) {
            s.whole = true;
            if s.top > 0 {
                let mut streaming = std::mem::take(&mut self.streaming);
                streaming.fetch(&mut Shelves { res: self, device, queue }, id);
                self.streaming = streaming;
            }
        }
        id
    }

    /// [`Resources::texture_for`] for the material of something in the world, which says how fine it needs
    /// it to be ([`Resources::ask`]).
    pub fn material_texture_for(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: &str) -> u32 {
        self.texture_file(device, queue, key, key, false)
    }

    /// Something in the world shows the maps of a set where a pixel is a `metres`th of what they span
    /// (`streaming::level_read`). Its bumps go round `tiles` times in that.
    pub fn ask(&mut self, set: u32, metres: f32, tiles: f32, pixels: f32, seen: bool) {
        for (i, id) in self.set_maps(set).into_iter().enumerate() {
            let metres = if i == 4 { metres / tiles } else { metres };
            if let Some(Some(t)) = self.textures.get_mut(id as usize)
                && let Some(s) = &mut t.streamed
            {
                self.streaming.ask(s, crate::streaming::level_read(t.size, metres, pixels), seen);
            }
        }
    }

    /// Holds what this frame asked for ([`Streaming::settle`]): `now`, whatever it takes, for a capture.
    pub fn settle_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, now: bool) {
        let mut streaming = std::mem::take(&mut self.streaming);
        streaming.settle(&mut Shelves { res: self, device, queue }, now);
        self.streaming = streaming;
    }

    /// [`Resources::texture_for`] for a `Sprite`: the same file, uploaded with the picture's
    /// colour carried into its clear texels (`bleed_into_clear`), so a sprite shown smaller or
    /// between pixels has no dark rim. It is a texture of its own: screen UI keeps the file as
    /// it is (`UiImage.soften` spreads a picture by those dark texels).
    pub fn sprite_texture_for(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, key: &str) -> u32 {
        self.texture_file(device, queue, &sprite_key(key), key, true)
    }

    /// Pixel size of a texture [`Resources::sprite_texture_for`] has loaded.
    pub fn sprite_texture_size(&self, key: &str) -> Option<(u32, u32)> {
        self.texture_size(&sprite_key(key))
    }

    /// Lets go of file textures nothing in the world has named for `keep`: `named` says whether
    /// a slot's key still is. One named again is read from its file again.
    pub fn free_unnamed(&mut self, keep: Duration, named: impl Fn(&str) -> bool) {
        let now = Instant::now();
        let mut gone = Vec::new();
        for (key, slot) in &self.texture_files {
            if slot.id.is_none() || named(key) {
                self.unnamed_since.remove(key);
            } else if now.duration_since(*self.unnamed_since.entry(key.clone()).or_insert(now)) >= keep {
                gone.push(key.clone());
            }
        }
        for key in gone {
            self.unnamed_since.remove(&key);
            if let Some(id) = self.texture_files.remove(&key).and_then(|s| s.id) {
                self.free_texture(id);
            }
        }
    }

    /// The models read from files: the key of each, its id and the frame it was last wanted in.
    pub fn file_slots(&self) -> impl Iterator<Item = (&str, u32, u64)> {
        self.assets.iter().filter(|(_, s)| s.path.is_some()).filter_map(|(k, s)| Some((k.as_str(), s.id?, s.asked)))
    }

    /// Bytes a texture takes on the GPU, about: four a texel, and its smaller levels.
    pub fn texture_bytes(&self, id: u32) -> u64 {
        let Some(Some(t)) = self.textures.get(id as usize) else { return 0 };
        let size = t.texture.size();
        (0..t.texture.mip_level_count())
            .map(|l| (size.width >> l).max(1) as u64 * (size.height >> l).max(1) as u64 * 4)
            .sum()
    }

    /// How many textures read from files are held.
    pub fn file_textures(&self) -> usize {
        self.texture_files.values().filter(|s| s.id.is_some()).count()
    }

    /// The slot a `Sprite`'s copy of the file at `key` is kept under.
    pub fn sprite_slot(key: &str) -> String {
        sprite_key(key)
    }

    /// The texture kept under `slot` for the file at project path `key`, loading or reloading
    /// it as needed (white when missing); `bleed` carries colour into its clear texels.
    fn texture_file(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &str,
        path_key: &str,
        bleed: bool,
    ) -> u32 {
        let key = slot;
        let now = Instant::now();
        if let Some(slot) = self.texture_files.get(key)
            && slot.checked.is_some_and(|t| !velay_assets::watching_files() || now.duration_since(t) < POLL)
        {
            return slot.id.unwrap_or(WHITE);
        }
        let path = self.resolve(path_key);
        let stamp = velay_assets::file_stamp(&path);
        if let Some(slot) = self.texture_files.get_mut(key) {
            slot.checked = Some(now);
            if slot.stamp == stamp && (slot.id.is_some() || slot.error.is_some()) {
                return slot.id.unwrap_or(WHITE);
            }
        }
        let old = self.texture_files.get(key).and_then(|s| s.id);
        let result = if stamp.is_none() {
            Err(anyhow::anyhow!("texture file not found: {}", path.display()))
        } else {
            assets::load_image(&path)
        };
        let (id, error) = match result {
            Ok(mut img) => {
                if let Some(old) = old {
                    self.free_texture(old);
                }
                if bleed {
                    bleed_into_clear(&mut img);
                }
                let source = (!bleed).then(|| Source::File(path.clone()));
                let id = self.upload_texture(device, queue, &img, false, source);
                if crate::mosaic_file::is_mosaic(&path)
                    && let Ok(mosaic) = crate::mosaic_file::Mosaic::open(&path)
                    && let Some(t) = &mut self.textures[id as usize]
                {
                    t.mosaic = Some(Box::new(crate::mosaic::Whole { path: path.clone(), mosaic, made: self.made }));
                }
                (Some(id), None)
            }
            Err(e) => (old, Some(format!("{path_key}: {e:#}"))),
        };
        self.set_error(true, key, error.is_some());
        self.texture_files.insert(
            key.to_string(),
            Slot { path: Some(path), stamp, checked: Some(now), id, error, asked: self.frame },
        );
        id.unwrap_or(WHITE)
    }

    fn set_error(&mut self, texture: bool, key: &str, failed: bool) {
        self.error_order.retain(|(t, k)| !(*t == texture && k == key));
        if failed {
            self.error_order.push((texture, key.to_string()));
            if self.error_order.len() > MAX_ERRORS {
                self.error_order.remove(0);
            }
        }
    }

    /// Current asset problems, oldest first, each naming the asset and the cause.
    pub fn errors(&self) -> Vec<String> {
        self.error_order
            .iter()
            .filter_map(|(t, k)| {
                let map = if *t { &self.texture_files } else { &self.assets };
                map.get(k).and_then(|s| s.error.clone())
            })
            .collect()
    }

    fn insert_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &ModelData,
        from_asset: bool,
        file: Option<&Path>,
    ) -> u32 {
        let (m, morphs) = self.upload_model(device, queue, data, from_asset, file);
        self.model_epoch += 1;
        let id = match self.free_models.pop() {
            Some(id) => {
                self.models[id as usize] = Some(m);
                id
            }
            None => {
                self.models.push(Some(m));
                (self.models.len() - 1) as u32
            }
        };
        self.set_morphs(device, id, morphs);
        id
    }

    /// Stores (or clears) a model's morph block and repacks the shared morph buffer. Only
    /// models with targets trigger a repack, and only when they load.
    fn set_morphs(&mut self, device: &wgpu::Device, id: u32, block: Vec<[f32; 4]>) {
        let had = if block.is_empty() {
            self.morph_blocks.remove(&id).is_some()
        } else {
            self.morph_blocks.insert(id, block);
            true
        };
        if !had {
            return;
        }
        let mut packed: Vec<[f32; 4]> = Vec::new();
        for (&mid, b) in &self.morph_blocks {
            if let Some(Some(m)) = self.models.get_mut(mid as usize)
                && let Some(info) = &mut m.morph
            {
                info.base = packed.len() as u32;
                packed.extend_from_slice(b);
            }
        }
        self.morph_buf = morph_buffer(device, &packed);
        self.morph_generation += 1;
        self.content_epoch += 1;
    }

    fn replace_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u32,
        data: &ModelData,
        file: Option<&Path>,
    ) {
        if let Some(old) = self.models[id as usize].take() {
            for t in old.textures {
                self.free_texture(t);
            }
            let (m, morphs) = self.upload_model(device, queue, data, old.from_asset, file);
            self.model_epoch += 1;
            self.models[id as usize] = Some(m);
            self.set_morphs(device, id, morphs);
        }
    }

    fn upload_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &ModelData,
        from_asset: bool,
        file: Option<&Path>,
    ) -> (GpuModel, Vec<[f32; 4]>) {
        let source = |img: &assets::AssetImage| Some(Source::Model(file?.to_path_buf(), img.recipe?));
        let textures: Vec<u32> = data
            .images
            .iter()
            .map(|img| self.upload_texture(device, queue, &img.pixels, img.linear, source(img)))
            .collect();
        let mut textures = textures;
        let light = data.light.as_ref().map(|l| self.upload_light(device, queue, l, data.light_scale));
        textures.extend(light);
        let mut verts: Vec<Vertex> = Vec::new();
        let mut skin_verts: Vec<SkinVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut parts = Vec::with_capacity(data.parts.len());
        let skel = data.skeleton.as_ref();
        let any_skinned = skel.is_some() && data.parts.iter().any(|p| !p.mesh.joints.is_empty());
        let rest_skin = skel.map(assets::rest_skin_matrices).unwrap_or_default();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        // Static parts for ray tracing: (first vertex, vertex count, first index, index count).
        let mut traced: Vec<[u32; 4]> = Vec::new();
        let mut cut_out = false;
        for part in &data.parts {
            let m = &part.mesh;
            let skinned = any_skinned && m.joints.len() == m.positions.len() && m.weights.len() == m.positions.len();
            let base_vertex = verts.len() as i32;
            let first_index = indices.len() as u32;
            let has_tangents = m.tangents.len() == m.positions.len();
            for i in 0..m.positions.len() {
                let p = Vec3::from_array(m.positions[i]);
                let placed = if skinned { assets::skin_point(&rest_skin, p, m.joints[i], m.weights[i]) } else { p };
                lo = lo.min(placed);
                hi = hi.max(placed);
                verts.push(Vertex {
                    pos: m.positions[i],
                    normal: m.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: m.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    // Unused without a normal map (the shader skips it), but kept valid.
                    tangent: if has_tangents { m.tangents[i] } else { [1.0, 0.0, 0.0, 1.0] },
                    color: match part.light_at.get(i) {
                        Some([u, v]) => Vertex::placed([*u, *v]),
                        None => m.colors.get(i).map_or([255; 4], |c| Vertex::colored(*c)),
                    },
                });
                if any_skinned {
                    skin_verts.push(if skinned {
                        SkinVertex { joints: m.joints[i], weights: m.weights[i] }
                    } else {
                        SkinVertex { joints: [0; 4], weights: [0.0; 4] }
                    });
                }
            }
            indices.extend_from_slice(&m.indices);
            let a: &AssetMaterial = &part.material;
            cut_out |= a.alpha_cutoff > 0.0;
            if !skinned && m.indices.len() >= 3 {
                traced.push([base_vertex as u32, m.positions.len() as u32, first_index, m.indices.len() as u32]);
            }
            let tex = |i: Option<usize>, none: u32| i.and_then(|i| textures.get(i).copied()).unwrap_or(none);
            let (texture, orm, emissive_map) =
                (tex(a.texture, WHITE), tex(a.orm_texture, WHITE), tex(a.emissive_texture, WHITE));
            // A normal map is only usable with tangents to read it by.
            let normal = if has_tangents { tex(a.normal_texture, FLAT_NORMAL) } else { FLAT_NORMAL };
            let set = self.material_set(device, [texture, normal, orm, emissive_map, light.unwrap_or(WHITE)]);
            parts.push(GpuPart {
                first_index,
                index_count: m.indices.len() as u32,
                base_vertex,
                skinned,
                morphed: !part.morph_positions.is_empty() || data.swing.is_some(),
                material: PartMaterial {
                    base_color: a.base_color,
                    metallic: a.metallic,
                    roughness: a.roughness,
                    emissive: a.emissive,
                    unlit: a.unlit,
                    alpha_cutoff: a.alpha_cutoff,
                    texture,
                    normal,
                    normal_scale: if normal == FLAT_NORMAL { 0.0 } else { a.normal_scale },
                    set,
                    subsurface: a.subsurface,
                    colored: m.colors.len() == m.positions.len() && !m.colors.is_empty(),
                },
                levels: Vec::new(),
                // (Of a skinned part, as it stands: its own points may be in any unit.)
                span: if skinned {
                    let stands = |v: &Vertex, s: &SkinVertex| {
                        assets::skin_point(&rest_skin, Vec3::from_array(v.pos), s.joints, s.weights).to_array()
                    };
                    let from = base_vertex as usize;
                    let stands: Vec<_> =
                        verts[from..].iter().zip(&skin_verts[from..]).map(|(v, s)| stands(v, s)).collect();
                    crate::streaming::span(&stands, &m.uvs, &m.indices)
                } else {
                    crate::streaming::span(&m.positions, &m.uvs, &m.indices)
                },
            });
        }
        // Levels of detail, for models from files: a mesh the game builds may change every frame,
        // and simplifying it each time would cost more than drawing it.
        let full_parts = parts.len();
        if from_asset {
            let meshes: Vec<(&MeshData, &[bool])> = data.parts.iter().map(|p| (&p.mesh, &p.fixed[..])).collect();
            for (pi, levels) in crate::lod::levels_of(&meshes).into_iter().enumerate() {
                for level in levels {
                    let Ok(at) = u16::try_from(parts.len()) else { break };
                    let full = &parts[pi];
                    let part = GpuPart {
                        first_index: indices.len() as u32,
                        index_count: level.indices.len() as u32,
                        base_vertex: full.base_vertex,
                        skinned: full.skinned,
                        morphed: full.morphed,
                        material: full.material.clone(),
                        levels: Vec::new(),
                        span: full.span,
                    };
                    indices.extend_from_slice(&level.indices);
                    parts.push(part);
                    parts[pi].levels.push((at, level.error));
                }
            }
        }
        if !lo.x.is_finite() {
            lo = Vec3::ZERO;
            hi = Vec3::ZERO;
        }
        // Empty buffers aren't allowed; a degenerate vertex keeps empty meshes valid.
        if verts.is_empty() {
            verts.push(Vertex {
                pos: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0; 2],
                tangent: [1.0, 0.0, 0.0, 1.0],
                color: [255; 4],
            });
        }
        if indices.is_empty() {
            indices.extend([0, 0, 0]);
        }
        let trace = self.ray_tracing && !cut_out && !traced.is_empty();
        // (Read once more for the book of what rays meet; hits.rs.)
        let traced_usage = if trace {
            wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE
        } else {
            wgpu::BufferUsages::empty()
        };
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX | traced_usage,
        });
        let skin_vertices = any_skinned.then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin vertices"),
                contents: bytemuck::cast_slice(&skin_verts),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX | traced_usage,
        });
        let blas = trace.then(|| build_blas(device, queue, &vertices, &index_buf, &traced));
        let skin = (any_skinned).then(|| SkinInfo {
            spheres: assets::bone_spheres(&data.parts, rest_skin.len()),
            limbs: crate::limbs::of_model(&data.parts, rest_skin.len()),
            rest_skin: rest_skin.clone(),
        });
        let (morph, block) = morph_block(data, &parts);
        let model = GpuModel {
            made: self.model_epoch + 1,
            vertices,
            skin_vertices,
            indices: index_buf,
            parts,
            full_parts,
            bounds: (lo, hi),
            skin,
            morph,
            from_asset,
            textures,
            cut_out,
            light,
            blas,
        };
        (model, block)
    }

    fn free_texture(&mut self, id: u32) {
        if id != WHITE
            && id != FLAT_NORMAL
            && (id as usize) < self.textures.len()
            && self.textures[id as usize].take().is_some()
        {
            self.content_epoch += 1;
            self.free_textures.push(id);
            // Sets that bind it go too; their ids are reused by whatever set comes next.
            for (sid, slot) in self.sets.iter_mut().enumerate() {
                if slot.as_ref().is_some_and(|(maps, _)| maps.contains(&id)) {
                    let (maps, _) = slot.take().unwrap();
                    self.set_of.remove(&maps);
                    self.free_sets.push(sid as u32);
                }
            }
        }
    }

    /// Uploads an image with a full mip chain. Colour (`linear: false`) is stored sRGB and
    /// filtered in linear light, so distant texels don't darken; data maps (normal, ORM) are
    /// stored and filtered as they are.
    /// A texture the renderer draws into (a world-space UI panel), kept per `key` and remade when
    /// its size changes. Returns its texture id, usable in material sets like any texture.
    pub fn render_target(&mut self, device: &wgpu::Device, key: u64, w: u32, h: u32) -> u32 {
        if let Some(t) = self.targets.get(&key)
            && t.size == (w, h)
        {
            return t.id;
        }
        let levels = 32 - w.max(h).max(1).leading_zeros();
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui panel"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // In the one format it is drawn and sampled in: stored as sRGB and seen through views of
            // this one, Metal's API validation stops the game in the iOS simulator (Xcode's Run
            // turns it on, and wgpu doesn't ask for `MTLTextureUsagePixelFormatView`).
            format: PanelTarget::UI_FORMAT,
            // COPY_DST: a change to part of the UI is drawn on its own and copied in.
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Sampled without sRGB decoding: the panel shader filters encoded values and decodes the
        // result (scene.wgsl `panel_sample`).
        let view = tex.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui panel"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let level_views: Vec<wgpu::TextureView> = (0..levels)
            .map(|l| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let sources = level_views[..level_views.len() - 1]
            .iter()
            .map(|v| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ui panel mip"),
                    layout: &self.texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(v) },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.mip_sampler),
                        },
                    ],
                })
            })
            .collect();
        // A resized panel gets a new slot: material sets built on the old view stay valid until
        // they're dropped with their buckets, so the old slot is not reused.
        let pixel_bind_group = self.pixel_group(device, &view);
        self.textures.push(Some(GpuTexture {
            bind_group,
            pixel_bind_group,
            view,
            size: (w, h),
            texture: tex.clone(),
            streamed: None,
            mosaic: None,
        }));
        let id = (self.textures.len() - 1) as u32;
        self.targets.insert(key, PanelTarget { id, size: (w, h), levels: level_views, sources, texture: tex });
        id
    }

    /// The render target made for `key` by [`Resources::render_target`].
    pub fn panel_target(&self, key: u64) -> Option<&PanelTarget> {
        self.targets.get(&key)
    }

    /// Fills a render target's smaller mip levels from the full-size one just drawn.
    /// Halves a panel's texture into its smaller levels, each from the one above, under the
    /// `dirty` parts alone (level 0 pixels: x, y, width, height); the rest of each level is kept.
    /// A level's texel averages the 2x2 above it, so the part to make again is each dirty part
    /// halved and rounded out, level after level. One pass a level, whatever the parts.
    pub fn build_mips(&self, enc: &mut wgpu::CommandEncoder, key: u64, dirty: &[[u32; 4]]) {
        let Some(t) = self.targets.get(&key) else { return };
        let whole = dirty.iter().any(|d| d[0] == 0 && d[1] == 0 && d[2] >= t.size.0 && d[3] >= t.size.1);
        // Each part's corners, carried down the levels.
        let mut parts: Vec<[u32; 4]> = dirty.iter().map(|d| [d[0], d[1], d[0] + d[2], d[1] + d[3]]).collect();
        for (i, source) in t.sources.iter().enumerate() {
            let level = i as u32 + 1;
            let (lw, lh) = ((t.size.0 >> level).max(1), (t.size.1 >> level).max(1));
            for p in &mut parts {
                *p = [p[0] / 2, p[1] / 2, p[2].div_ceil(2).min(lw), p[3].div_ceil(2).min(lh)];
            }
            parts.retain(|p| p[0] < p[2] && p[1] < p[3]);
            if parts.is_empty() {
                break;
            }
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui panel mip"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.levels[i + 1],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if whole { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.mip_pipeline);
            pass.set_bind_group(0, source, &[]);
            if whole {
                pass.draw(0..3, 0..1);
            } else {
                for p in &parts {
                    pass.set_scissor_rect(p[0], p[1], p[2] - p[0], p[3] - p[1]);
                    pass.draw(0..3, 0..1);
                }
            }
        }
    }

    pub fn upload_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &image::RgbaImage,
        linear: bool,
        source: Option<Source>,
    ) -> u32 {
        self.content_epoch += 1;
        let (w, h) = img.dimensions();
        let count = crate::streaming::levels_of((w, h));
        // The rest is kept at hand for the frame that is about to say how much of it it needs.
        let top = if self.streaming.on() && source.is_some() { crate::streaming::tail((w, h)) } else { 0 };
        let mut levels = crate::streaming::halved(img.clone(), linear, 0, count);
        let tex = self.material_texture(device, (w, h), top, linear);
        for (mip, level) in levels[top as usize..].iter().enumerate() {
            write_rows(queue, &tex, mip as u32, level, 0..level.height());
        }
        self.made += 1;
        let made = self.made;
        let streamed = source.map(|source| Streamed::new(source, linear, count, top, made));
        let id = self.keep_texture(device, tex, (w, h), streamed);
        if top > 0 {
            levels.truncate(top as usize);
            self.streaming.fresh.insert(id, levels);
        }
        id
    }

    /// Finds `texture` a place among the others: its id.
    fn keep_texture(
        &mut self,
        device: &wgpu::Device,
        texture: wgpu::Texture,
        size: (u32, u32),
        streamed: Option<Streamed>,
    ) -> u32 {
        let (view, bind_group, pixel_bind_group) = self.shown(device, &texture);
        let t = GpuTexture { bind_group, pixel_bind_group, view, size, texture, streamed, mosaic: None };
        match self.free_textures.pop() {
            Some(id) => {
                self.textures[id as usize] = Some(t);
                id
            }
            None => {
                self.textures.push(Some(t));
                (self.textures.len() - 1) as u32
            }
        }
    }

    /// The picture of the light baked onto a model, as it is drawn.
    fn upload_light(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        light: &crate::lightmap::LightMapFile,
        scale: f32,
    ) -> u32 {
        self.content_epoch += 1;
        let [width, height] = light.size;
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light map"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let rows = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 8), rows_per_image: None };
        queue.write_texture(tex.as_image_copy(), bytemuck::cast_slice(&light.texels_of(scale)), rows, size);
        self.made += 1;
        self.keep_texture(device, tex, (width, height), None)
    }

    /// An empty texture for the levels of a picture of `size` from `top` down.
    fn material_texture(&self, device: &wgpu::Device, size: (u32, u32), top: u32, linear: bool) -> wgpu::Texture {
        let (width, height) = crate::streaming::level_size(size, top);
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("material texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: crate::streaming::levels_of(size) - top,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if linear { wgpu::TextureFormat::Rgba8Unorm } else { wgpu::TextureFormat::Rgba8UnormSrgb },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// What a texture is drawn with.
    fn shown(
        &self,
        device: &wgpu::Device,
        tex: &wgpu::Texture,
    ) -> (wgpu::TextureView, wgpu::BindGroup, wgpu::BindGroup) {
        let view = tex.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material texture"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let pixel_bind_group = self.pixel_group(device, &view);
        (view, bind_group, pixel_bind_group)
    }
}

/// Sends some rows of one level of a picture.
fn write_rows(queue: &wgpu::Queue, to: &wgpu::Texture, mip: u32, img: &image::RgbaImage, rows: std::ops::Range<u32>) {
    let row = img.width() as usize * 4;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: to,
            mip_level: mip,
            origin: wgpu::Origin3d { x: 0, y: rows.start, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        &img.as_raw()[rows.start as usize * row..rows.end as usize * row],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: None },
        wgpu::Extent3d { width: img.width(), height: rows.len() as u32, depth_or_array_layers: 1 },
    );
}

/// The pictures held, for `streaming` to change.
struct Shelves<'a> {
    res: &'a mut Resources,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

impl crate::streaming::Shelf for Shelves<'_> {
    fn each(&mut self, f: &mut crate::streaming::Look<'_>) {
        for (id, t) in self.res.textures.iter_mut().enumerate() {
            if let Some(t) = t
                && let Some(s) = &mut t.streamed
            {
                f(id as u32, t.size, s);
            }
        }
    }

    fn one(&mut self, id: u32) -> Option<((u32, u32), &mut Streamed)> {
        let t = self.res.textures.get_mut(id as usize)?.as_mut()?;
        Some((t.size, t.streamed.as_mut()?))
    }

    fn make(&self, size: (u32, u32), top: u32, linear: bool) -> wgpu::Texture {
        self.res.material_texture(self.device, size, top, linear)
    }

    fn write(&self, to: &wgpu::Texture, mip: u32, img: &image::RgbaImage, rows: std::ops::Range<u32>) {
        write_rows(self.queue, to, mip, img, rows);
    }

    fn swap(&mut self, id: u32, top: u32, texture: wgpu::Texture) {
        let (view, bind_group, pixel_bind_group) = self.res.shown(self.device, &texture);
        let Some(Some(t)) = self.res.textures.get_mut(id as usize) else { return };
        let Some(s) = &mut t.streamed else { return };
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("picture") });
        // What both hold.
        for level in top.max(s.top)..s.levels {
            let (width, height) = crate::streaming::level_size(t.size, level);
            let at = |texture, mip_level| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            };
            enc.copy_texture_to_texture(
                at(&t.texture, level - s.top),
                at(&texture, level - top),
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }
        self.queue.submit([enc.finish()]);
        s.top = top;
        (t.view, t.bind_group, t.pixel_bind_group, t.texture) = (view, bind_group, pixel_bind_group, texture);
        // The sets it is in keep their ids.
        for i in 0..self.res.sets.len() {
            if let Some((maps, _)) = &self.res.sets[i]
                && maps.contains(&id)
            {
                let maps = *maps;
                self.res.sets[i] = Some((maps, self.res.set_group(self.device, maps)));
            }
        }
        self.res.content_epoch += 1;
    }

    fn failed(&mut self, id: u32, why: anyhow::Error) {
        if let Some((_, s)) = self.one(id) {
            s.rest();
            log::warn!("a picture stays coarse for now, as it couldn't be read again: {why:#}");
        }
    }
}

/// Half a picture's size, each texel the mean of four: of light, or of `linear` data as it is.
pub(crate) fn halve(img: &image::RgbaImage, linear: bool) -> image::RgbaImage {
    let (w, h) = img.dimensions();
    if linear {
        image::imageops::resize(img, (w / 2).max(1), (h / 2).max(1), image::imageops::FilterType::Triangle)
    } else {
        downsample_srgb(img)
    }
}

/// A model's morph deltas in the shared buffer's layout (see [`MorphInfo`]); `base` is filled in
/// when the buffer is packed.
/// Builds a model's ray-tracing geometry from its vertex and index buffers: one opaque triangle
/// geometry per static part, each `[first vertex, vertex count, first index, index count]`.
fn build_blas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    vertices: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    parts: &[[u32; 4]],
) -> wgpu::Blas {
    let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = parts
        .iter()
        .map(|p| wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: p[1],
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(p[3]),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        })
        .collect();
    let blas = device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some("model"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
    );
    let geometry = sizes
        .iter()
        .zip(parts)
        .map(|(size, p)| wgpu::BlasTriangleGeometry {
            size,
            vertex_buffer: vertices,
            first_vertex: p[0],
            vertex_stride: std::mem::size_of::<Vertex>() as u64,
            index_buffer: Some(indices),
            first_index: Some(p[2]),
            transform_buffer: None,
            transform_buffer_offset: None,
        })
        .collect();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("model blas") });
    enc.build_acceleration_structures(
        [&wgpu::BlasBuildEntry { blas: &blas, geometry: wgpu::BlasGeometries::TriangleGeometries(geometry) }],
        std::iter::empty(),
    );
    queue.submit([enc.finish()]);
    blas
}

fn morph_block(data: &ModelData, parts: &[GpuPart]) -> (Option<MorphInfo>, Vec<[f32; 4]>) {
    if let Some(swing) = &data.swing {
        let info = MorphInfo {
            base: 0,
            first_vertex: 0,
            vertex_count: swing.len() as u32 / 2,
            targets: 0,
            stride: 2,
            reach: swing.iter().map(|v| v[3]).fold(0.0, f32::max),
            swings: true,
        };
        return (Some(info), swing.clone());
    }
    let morphing = || data.parts.iter().zip(parts).filter(|(p, _)| !p.morph_positions.is_empty());
    let Some(first) = morphing().map(|(_, g)| g.base_vertex as u32).min() else { return (None, Vec::new()) };
    let end = morphing().map(|(p, g)| g.base_vertex as u32 + p.mesh.positions.len() as u32).max().unwrap_or(first);
    let targets = morphing().map(|(p, _)| p.morph_positions.len()).max().unwrap_or(0);
    let stride = if morphing().any(|(p, _)| !p.morph_normals.is_empty()) { 2 } else { 1 };
    let count = (end - first) as usize;
    let mut block = vec![[0.0f32; 4]; targets * count * stride];
    let mut reach = 0.0f32;
    for (p, g) in morphing() {
        let off = (g.base_vertex as u32 - first) as usize;
        for (t, deltas) in p.morph_positions.iter().enumerate() {
            for (v, d) in deltas.iter().enumerate() {
                block[(t * count + off + v) * stride] = [d[0], d[1], d[2], 0.0];
                reach = reach.max(Vec3::from_array(*d).length());
            }
        }
        if stride == 2 {
            for (t, deltas) in p.morph_normals.iter().enumerate() {
                for (v, d) in deltas.iter().enumerate() {
                    block[(t * count + off + v) * 2 + 1] = [d[0], d[1], d[2], 0.0];
                }
            }
        }
    }
    if block.is_empty() {
        return (None, Vec::new());
    }
    let info = MorphInfo {
        base: 0,
        first_vertex: first,
        vertex_count: count as u32,
        targets: targets as u32,
        stride: stride as u32,
        reach,
        swings: false,
    };
    (Some(info), block)
}

/// The shared morph delta buffer (one zero vec4 when no model has targets: bindings can't be empty).
fn morph_buffer(device: &wgpu::Device, data: &[[f32; 4]]) -> wgpu::Buffer {
    let zero = [[0.0f32; 4]];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("morph deltas"),
        contents: bytemuck::cast_slice(if data.is_empty() { &zero } else { data }),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

pub(crate) fn load_model_file(path: &Path) -> Result<ModelData> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "glb" | "gltf" => assets::load_gltf(path),
        _ => bail!("unsupported mesh asset type .{ext} (use .glb or .gltf)"),
    }
}

/// The slot a sprite's copy of a texture file is kept under (see `sprite_texture_for`): a name
/// no project path can be.
fn sprite_key(key: &str) -> String {
    format!("\u{0}sprite:{key}")
}

/// Gives the fully clear texels next to a picture the colour of the picture beside them (their
/// alpha stays 0, so they still show nothing). Files store clear texels as black; sampled between
/// texels or shrunk, that black would mix into the picture's rim as a dark outline. A few passes
/// carry the colour four texels out: enough for the blend at an edge and for a picture shown at
/// a quarter of its size (smaller still, the rim darkens a little again). An image with no clear texels, or
/// none beside painted ones, is left as it is.
fn bleed_into_clear(img: &mut image::RgbaImage) {
    let (w, h) = img.dimensions();
    if !img.pixels().any(|p| p[3] == 0) {
        return;
    }
    // Texels that have a colour to give: painted ones, then those filled in earlier passes.
    let mut known: Vec<bool> = img.pixels().map(|p| p[3] > 0).collect();
    for _ in 0..4 {
        let mut filled: Vec<(u32, u32, [u8; 3])> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if known[(y * w + x) as usize] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0
                        || ny < 0
                        || nx >= w as i32
                        || ny >= h as i32
                        || !known[(ny as u32 * w + nx as u32) as usize]
                    {
                        continue;
                    }
                    let p = img.get_pixel(nx as u32, ny as u32).0;
                    for c in 0..3 {
                        sum[c] += p[c] as u32;
                    }
                    n += 1;
                }
                if let Some(c) = sum[0].checked_div(n).zip(sum[1].checked_div(n)).zip(sum[2].checked_div(n)) {
                    filled.push((x, y, [c.0.0 as u8, c.0.1 as u8, c.1 as u8]));
                }
            }
        }
        if filled.is_empty() {
            break;
        }
        for (x, y, c) in filled {
            img.put_pixel(x, y, image::Rgba([c[0], c[1], c[2], 0]));
            known[(y * w + x) as usize] = true;
        }
    }
}

/// Halves an sRGB image with a 2x2 box filter in linear light.
fn downsample_srgb(img: &image::RgbaImage) -> image::RgbaImage {
    // Lookup tables: sRGB byte → linear, and linear (12-bit) → sRGB byte.
    static TABLES: std::sync::OnceLock<([f32; 256], Vec<u8>)> = std::sync::OnceLock::new();
    let (to_lin, to_srgb) = TABLES.get_or_init(|| {
        let mut a = [0.0f32; 256];
        for (i, v) in a.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        }
        let b = (0..4096)
            .map(|i| {
                let l = i as f32 / 4095.0;
                let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
                (s * 255.0 + 0.5) as u8
            })
            .collect();
        (a, b)
    });
    let (w, h) = img.dimensions();
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = image::RgbaImage::new(nw, nh);
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = [0.0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = img.get_pixel((x * 2 + dx).min(w - 1), (y * 2 + dy).min(h - 1)).0;
                for c in 0..3 {
                    acc[c] += to_lin[p[c] as usize];
                }
                acc[3] += p[3] as f32;
            }
            let px = [
                to_srgb[((acc[0] * 0.25) * 4095.0) as usize],
                to_srgb[((acc[1] * 0.25) * 4095.0) as usize],
                to_srgb[((acc[2] * 0.25) * 4095.0) as usize],
                (acc[3] * 0.25 + 0.5) as u8,
            ];
            out.put_pixel(x, y, image::Rgba(px));
        }
    }
    out
}
