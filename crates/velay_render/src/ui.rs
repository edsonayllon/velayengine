//! Screen-space UI: `UiPanel`, `UiImage` and `UiText` drawn over the finished frame.
//!
//! Layout runs on the CPU every frame (UI is small): each element is placed in its container (the
//! screen, or its UI parent's rectangle) in UI units of 1/720 of the screen height, then turned
//! into instanced quads. Glyphs are rasterized with `ab_glyph` at the exact pixel size into one
//! coverage atlas, so text is crisp at any resolution. Two OFL fonts are built in: EB Garamond
//! (`serif`) and Lato (`sans`); see `fonts/*-OFL.txt`.

use crate::Gpu;
use crate::resources::Resources;
use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;
use velay_core::{EntityId, UiAlign, UiButton, UiImage, UiPanel, UiText, World};
use velay_ui::ab_glyph::{Font, GlyphId, ScaleFont, point};
use velay_ui::{Fonts, TextBlock, px_scale};

const ATLAS: u32 = 2048;
/// Empty texels around each glyph in the atlas, so shadow blur and filtering never bleed.
const PAD: u32 = 6;
/// UI units per screen height.
pub const UI_HEIGHT: f32 = velay_ui::UI_HEIGHT;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Quad {
    rect: [f32; 4],
    uv: [f32; 4],
    color: [f32; 4],
    color2: [f32; 4],
    params: [f32; 4],
    /// Per-corner radii in pixels, or `NO_RADII` for the one radius in `params`.
    radii: [f32; 4],
    /// A hand-drawn outline and dashes (panels and their textures): x how far the edge wavers in
    /// pixels (the quad is grown by this much so the waver isn't cut off), y the waver's
    /// wavelength in pixels, z and w a dash and its gap in pixels along the outline. Zero for
    /// everything else.
    extra: [f32; 4],
    /// A panel's painted fill: bleed, grain, cloud and dry, each 0..1. Zero for everything else.
    paint: [f32; 4],
}

/// A quad that isn't sketched or dashed.
const NO_EXTRA: [f32; 4] = [0.0; 4];

/// A quad with a plain fill.
const NO_PAINT: [f32; 4] = [0.0; 4];

/// A panel's painted fill (see `Quad::paint`).
fn panel_paint(panel: &velay_core::UiPanel) -> [f32; 4] {
    [panel.bleed, panel.grain, panel.cloud, panel.dry].map(|v| v.clamp(0.0, 1.0))
}

/// What rides in a panel's `uv`: its seed, its blend, the pixels in a UI unit, and its line (a
/// stroke's weight in pixels, or a vein's, negated; a stroke wins when both are set).
fn panel_uv(panel: &velay_core::UiPanel, e: EntityId, blend: Blend, unit: f32) -> [f32; 4] {
    let line = if panel.stroke > 0.0 { panel.stroke * unit } else { -panel.veins.max(0.0) * unit };
    [paint_seed(panel, e), blend.flag(), unit, line]
}

/// The seed a panel is painted from: its own when it has one, else one from its entity. A whole
/// number under 4096, which f32 carries exactly.
fn paint_seed(panel: &velay_core::UiPanel, e: EntityId) -> f32 {
    if panel.seed == 0 { sketch_seed(e) } else { (panel.seed.wrapping_mul(2654435761) >> 20) as f32 }
}

/// A panel's hand-drawn outline and dashes, in pixels (see `Quad::extra`).
fn panel_extra(panel: &velay_core::UiPanel, unit: f32) -> [f32; 4] {
    let sketch = panel.sketch.clamp(0.0, 1.0);
    let [dash, gap] = panel.border_dash.map(|v| v.max(0.0) * unit);
    // At full strength the line strays 1.4 units either way over about 60 units of travel.
    [sketch * 1.4 * unit, 60.0 * unit, if dash > 0.0 && gap > 0.0 { dash } else { 0.0 }, gap]
}

/// A panel's rectangle grown by its outline's waver, so the shader has room to draw it.
fn grown(r: [f32; 4], extra: [f32; 4]) -> [f32; 4] {
    let m = extra[0];
    [r[0] - m, r[1] - m, r[2] + 2.0 * m, r[3] + 2.0 * m]
}

/// A different waver for each element: a seed from its id, small enough to stay exact in f32.
fn sketch_seed(e: EntityId) -> f32 {
    (e.0.wrapping_mul(2654435761) % 4096) as f32
}

/// A quad without per-corner radii.
const NO_RADII: [f32; 4] = [-1.0; 4];

/// A panel's per-corner radii in pixels, if it has them.
fn panel_radii(panel: &velay_core::UiPanel, unit: f32) -> [f32; 4] {
    if panel.corner_radii.iter().all(|r| *r <= 0.0) { NO_RADII } else { panel.corner_radii.map(|r| r.max(0.0) * unit) }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    screen: [f32; 2],
    encode_srgb: f32,
    atlas_size: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    font: u32,
    glyph: u16,
    /// Pixel size in quarter pixels.
    size: u32,
}

/// Where a glyph sits in the atlas, padded, and its offset from the pen position.
#[derive(Clone, Copy)]
struct AtlasGlyph {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    /// Padded top-left relative to the pen on the baseline, in pixels.
    left: f32,
    top: f32,
}

/// A shelf packer over the atlas.
struct Atlas {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    glyphs: FxHashMap<GlyphKey, Option<AtlasGlyph>>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    full: bool,
}

impl Atlas {
    fn clear(&mut self) {
        self.glyphs.clear();
        self.shelf_x = 0;
        self.shelf_y = 0;
        self.shelf_h = 0;
        self.full = false;
    }

    fn alloc(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w > ATLAS || h > ATLAS {
            return None;
        }
        if self.shelf_x + w > ATLAS {
            self.shelf_y += self.shelf_h;
            self.shelf_x = 0;
            self.shelf_h = 0;
        }
        if self.shelf_y + h > ATLAS {
            self.full = true;
            return None;
        }
        let at = (self.shelf_x, self.shelf_y);
        self.shelf_x += w;
        self.shelf_h = self.shelf_h.max(h);
        Some(at)
    }
}

pub(crate) struct UiPass {
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipelines: FxHashMap<(wgpu::TextureFormat, Blend), wgpu::RenderPipeline>,
    uniform: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    atlas: Atlas,
    fonts: Fonts,
    quads: Vec<Quad>,
    batches: Vec<Batch>,
    /// The clip rect of the element being drawn (scroll viewports), applied to its quads.
    clip: Option<[f32; 4]>,
    /// The blend of the quad being pushed.
    blend: Blend,
    /// What each world-space panel's texture was last drawn from (a hash of its quads), so a
    /// panel that hasn't changed isn't drawn again.
    panel_drawn: FxHashMap<u64, u64>,
    /// The quads last built for the screen's layers and for each panel, with what they were
    /// built from, so an unchanged UI is not laid out again.
    laid: FxHashMap<(Option<EntityId>, Layer), Laid>,
    /// Bumped when the glyph atlas starts over: quads built before it point at stale glyphs.
    atlas_epoch: u64,
    /// How many panels were drawn and how many were left as they were, since the last
    /// [`UiPass::take_panel_counts`].
    panels_redrawn: u32,
    panels_kept: u32,
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// How a quad's colour meets the target (`UiPanel.blend`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Blend {
    /// Laid over, premultiplied.
    #[default]
    Over,
    /// Target times colour: the shader hands over white where the quad isn't.
    Multiply,
    /// Target plus colour.
    Add,
    /// Target plus colour less their product: lightens, and never past white.
    Screen,
}

impl Blend {
    fn of(panel: &velay_core::UiPanel) -> Blend {
        match panel.blend.as_str() {
            "multiply" => Blend::Multiply,
            "add" => Blend::Add,
            "screen" => Blend::Screen,
            _ => Blend::Over,
        }
    }

    /// The flag the shader reads (a panel's `uv.y`).
    fn flag(self) -> f32 {
        match self {
            Blend::Over => 0.0,
            Blend::Multiply => 1.0,
            Blend::Add => 2.0,
            Blend::Screen => 3.0,
        }
    }

    fn state(self) -> wgpu::BlendState {
        use wgpu::{BlendComponent, BlendFactor as F, BlendOperation::Add};
        let c = |src_factor, dst_factor| BlendComponent { src_factor, dst_factor, operation: Add };
        // Multiply, add and screen leave the target's alpha as it was: they tint what is there.
        let keep_alpha = c(F::Zero, F::One);
        match self {
            Blend::Over => {
                let over = c(F::One, F::OneMinusSrcAlpha);
                wgpu::BlendState { color: over, alpha: over }
            }
            Blend::Multiply => wgpu::BlendState { color: c(F::Dst, F::Zero), alpha: keep_alpha },
            Blend::Add => wgpu::BlendState { color: c(F::One, F::One), alpha: keep_alpha },
            Blend::Screen => wgpu::BlendState { color: c(F::OneMinusDst, F::One), alpha: keep_alpha },
        }
    }
}

/// A layout kept from an earlier frame.
struct Laid {
    /// What it was built from ([`UiPass::ui_key`]).
    key: u64,
    built: web_time::Instant,
    quads: Vec<Quad>,
    batches: Vec<Batch>,
}

/// How long a kept layout is trusted. Pictures and fonts are read from files that can change
/// under a running game (hot reload) or arrive late (the web), and nothing in the world says
/// so; laying out again this often picks them up.
const LAID_FRESH: std::time::Duration = std::time::Duration::from_millis(500);

/// Which of the screen's UI a draw covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Layer {
    /// Everything (a world-space panel's own UI).
    All,
    /// Backdrops: root elements with a negative `z`, and what's inside them. Drawn before the
    /// 3D world.
    Behind,
    /// The rest, drawn over the finished frame.
    Front,
}

/// Whether the screen has a backdrop: a root panel or picture with a negative `z` that shows.
pub(crate) fn has_backdrop(world: &World) -> bool {
    let parents = world.view::<velay_core::Parent>();
    let panels = world.view::<UiPanel>();
    let images = world.view::<UiImage>();
    let is_ui = |e: EntityId| panels.contains(e) || images.contains(e) || world.has::<UiText>(e);
    let root = |e: EntityId| parents.get(e).is_none_or(|p| !is_ui(p.entity));
    panels.iter().any(|(e, p)| p.z < 0 && p.visible && root(e)) || images.iter().any(|(e, i)| i.z < 0 && i.visible && root(e))
}

/// A run of quads with one texture, one clip rect and one blend.
#[derive(Clone, Copy, PartialEq)]
struct Batch {
    blend: Blend,
    /// None = the glyph atlas.
    texture: Option<u32>,
    first: u32,
    count: u32,
    clip: Option<[f32; 4]>,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear(c: [f32; 4], opacity: f32) -> [f32; 4] {
    [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), (c[3] * opacity).clamp(0.0, 1.0)]
}

impl UiPass {
    pub fn new(device: &wgpu::Device, res: &Resources) -> UiPass {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui"),
            bind_group_layouts: &[Some(&layout), Some(&res.texture_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ui.wgsl").into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glyph atlas"),
            size: wgpu::Extent3d { width: ATLAS, height: ATLAS, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("glyph atlas"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view = texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glyph atlas"),
            layout: &res.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let capacity = 64 * std::mem::size_of::<Quad>() as u64;
        UiPass {
            pipeline_layout,
            shader,
            pipelines: FxHashMap::default(),
            uniform,
            uniform_bg,
            atlas: Atlas {
                texture,
                bind_group,
                glyphs: FxHashMap::default(),
                shelf_x: 0,
                shelf_y: 0,
                shelf_h: 0,
                full: false,
            },
            fonts: Fonts::default(),
            quads: Vec::new(),
            batches: Vec::new(),
            clip: None,
            blend: Blend::Over,
            panel_drawn: FxHashMap::default(),
            laid: FxHashMap::default(),
            atlas_epoch: 0,
            panels_redrawn: 0,
            panels_kept: 0,
            buffer: Self::make_buffer(device, capacity),
            capacity,
        }
    }

    fn make_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui quads"),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Fonts that failed to load, as `"<path>: <reason>"`.
    pub fn errors(&self) -> &[String] {
        self.fonts.errors()
    }

    fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, blend: Blend) -> wgpu::RenderPipeline {
        self.pipelines
            .entry((format, blend))
            .or_insert_with(|| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("ui"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.shader,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<Quad>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4],
                        })],
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend.state()),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            })
            .clone()
    }

    /// Rasterizes (or finds) a glyph in the atlas. `None` for empty glyphs or a full atlas.
    fn glyph(&mut self, queue: &wgpu::Queue, font: u32, id: GlyphId, px: f32) -> Option<AtlasGlyph> {
        let key = GlyphKey { font, glyph: id.0, size: (px * 4.0).round() as u32 };
        if let Some(g) = self.atlas.glyphs.get(&key) {
            return *g;
        }
        let f = self.fonts.get(font);
        let scale = px_scale(f, key.size as f32 / 4.0);
        let outlined = f.outline_glyph(id.with_scale_and_position(scale, point(0.0, 0.0)));
        let Some(outlined) = outlined else {
            self.atlas.glyphs.insert(key, None);
            return None;
        };
        let b = outlined.px_bounds();
        let (gw, gh) = (b.width() as u32, b.height() as u32);
        let (w, h) = (gw + PAD * 2, gh + PAD * 2);
        let (x, y) = self.atlas.alloc(w, h)?;
        let mut pixels = vec![0u8; (w * h) as usize];
        outlined.draw(|gx, gy, c| {
            let i = ((gy + PAD) * w + gx + PAD) as usize;
            if i < pixels.len() {
                pixels[i] = (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let g = AtlasGlyph { x, y, w, h, left: b.min.x - PAD as f32, top: b.min.y - PAD as f32 };
        self.atlas.glyphs.insert(key, Some(g));
        Some(g)
    }

    /// Lays the frame's UI out into quads. Returns false if the glyph atlas filled up mid-frame.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        panel: Option<EntityId>,
        layer: Layer,
        w: f32,
        h: f32,
    ) -> bool {
        self.quads.clear();
        self.batches.clear();
        self.clip = None;
        let texts = world.view::<UiText>();
        let panels = world.view::<UiPanel>();
        let images = world.view::<UiImage>();
        if texts.is_empty() && panels.is_empty() && images.is_empty() {
            return true;
        }
        // Load images first: their pixel size can decide their layout size.
        for (_, im) in images.iter() {
            if !im.texture.is_empty() {
                res.texture_for(&gpu.device, &gpu.queue, &im.texture);
            }
        }
        for (_, p) in panels.iter() {
            if !p.texture.is_empty() {
                res.texture_for(&gpu.device, &gpu.queue, &p.texture);
            }
        }
        self.fonts.root = res.asset_root.clone();
        let layout = {
            let res = &*res;
            match panel {
                Some(p) => velay_ui::layout_panel(world, p, &mut self.fonts, &mut |t| res.texture_size(t)),
                None => velay_ui::layout_world(world, &mut self.fonts, w, h, &mut |t| res.texture_size(t)),
            }
        };
        let buttons = world.view::<UiButton>();
        let unit = layout.unit;
        // Elements come parents first, so each one's layer is its parent's, and a root's is
        // decided by its own `z`.
        let mut behind: FxHashMap<EntityId, bool> = FxHashMap::default();
        for el in &layout.elements {
            let e = el.entity;
            if layer != Layer::All {
                let back = match el.parent.and_then(|p| behind.get(&p).copied()) {
                    Some(b) => b,
                    None => el.z < 0,
                };
                behind.insert(e, back);
                if back != (layer == Layer::Behind) {
                    continue;
                }
            }
            if !el.drawn() {
                continue;
            }
            self.clip = el.clip;
            let panel = panels.get(e);
            if let Some(panel) = panel
                && panel.shadow_color[3] > 0.0
                && panel.orb <= 0.0
            {
                // A hard shadow: the panel's shape, offset, in one flat colour.
                let [ox, oy] = panel.shadow_offset;
                let extra = [panel_extra(panel, unit)[0], panel_extra(panel, unit)[1], 0.0, 0.0];
                let r = grown(el.rect, extra);
                self.push(
                    None,
                    Quad {
                        rect: [r[0] + ox * unit, r[1] + oy * unit, r[2], r[3]],
                        // The shadow of a stroke or a vein is the same line.
                        uv: panel_uv(panel, e, Blend::Over, unit),
                        color: linear(panel.shadow_color, el.opacity),
                        color2: [0.0; 4],
                        params: [0.0, panel.corner_radius * unit, 0.0, 0.0],
                        radii: panel_radii(panel, unit),
                        extra,
                        paint: NO_PAINT,
                    },
                );
            }
            if let Some(panel) = panel {
                let color = linear(panel.color, el.opacity);
                let mut border = linear(panel.border_color, el.opacity);
                if panel.orb > 0.0 {
                    // The orb's rings are opaque, so their alpha carries the turn instead.
                    border[3] = panel.orb_turn.rem_euclid(std::f32::consts::TAU);
                }
                let extra = if panel.orb > 0.0 { NO_EXTRA } else { panel_extra(panel, unit) };
                let blend = if panel.orb > 0.0 { Blend::Over } else { Blend::of(panel) };
                self.blend = blend;
                self.push(
                    None,
                    Quad {
                        rect: grown(el.rect, extra),
                        // An orb paints itself.
                        uv: if panel.orb > 0.0 { [0.0, 0.0, unit, 0.0] } else { panel_uv(panel, e, blend, unit) },
                        color,
                        color2: border,
                        params: if panel.orb > 0.0 {
                            [4.0, panel.orb.clamp(0.0, 1.0), panel.orb_time, panel.orb_swirl.clamp(0.0, 1.0)]
                        } else {
                            [0.0, panel.corner_radius * unit, panel.border_width * unit, panel.wash.clamp(0.0, 1.0)]
                        },
                        radii: if panel.orb > 0.0 { NO_RADII } else { panel_radii(panel, unit) },
                        extra,
                        paint: if panel.orb > 0.0 { NO_PAINT } else { panel_paint(panel) },
                    },
                );
                self.blend = Blend::Over;
                if !panel.texture.is_empty() && panel.orb <= 0.0 {
                    // The texture over the fill: a crop of it as big as the panel when it has a
                    // span (the same grain on every panel), else stretched over it.
                    let id = res.texture_for(&gpu.device, &gpu.queue, &panel.texture);
                    let r = el.rect;
                    let uv = if panel.texture_span > 0.0 {
                        let span = panel.texture_span * unit;
                        [0.0, 0.0, (r[2] / span).min(1.0), (r[3] / span).min(1.0)]
                    } else {
                        [0.0, 0.0, 1.0, 1.0]
                    };
                    // The texture keeps the panel's hand-drawn edge (its seed rides in the second
                    // colour, since an image's uv is taken).
                    let extra = [extra[0], extra[1], 0.0, 0.0];
                    let m = extra[0];
                    let (du, dv) = ((uv[2] - uv[0]) * m / r[2].max(1.0), (uv[3] - uv[1]) * m / r[3].max(1.0));
                    self.push(
                        Some(id),
                        Quad {
                            rect: grown(r, extra),
                            uv: [uv[0] - du, uv[1] - dv, uv[2] + du, uv[3] + dv],
                            color: linear([1.0; 4], el.opacity),
                            color2: [0.0, paint_seed(panel, e), 0.0, 0.0],
                            params: [1.0, panel.corner_radius * unit, 0.0, 0.0],
                            radii: panel_radii(panel, unit),
                            extra,
                            paint: NO_PAINT,
                        },
                    );
                }
            }
            if let (Some(im), Some(rect)) = (images.get(e), el.image_rect) {
                let id = res.texture_for(&gpu.device, &gpu.queue, &im.texture);
                let alpha = if el.has_panel { el.opacity * im.opacity } else { el.opacity };
                self.push(
                    Some(id),
                    Quad {
                        rect,
                        uv: im.uv(),
                        color: linear(im.tint, alpha),
                        // Images carry their turn (radians) in the second colour.
                        color2: [im.rotation.to_radians(), 0.0, 0.0, 0.0],
                        params: [1.0, im.corner_radius * unit, 0.0, 0.0],
                        radii: NO_RADII,
                        extra: NO_EXTRA,
                        paint: NO_PAINT,
                    },
                );
            }
            if let (Some(t), Some(block), Some(rect)) = (texts.get(e), &el.text, el.text_rect)
                && t.visible
            {
                let alpha = if el.has_panel || el.has_image { el.opacity * t.opacity } else { el.opacity };
                if !self.text(gpu, block, rect, t, alpha) {
                    return false;
                }
            }
            if let Some(b) = buttons.get(e)
                && let Some(ring) = velay_ui::focus_ring(el, b, unit)
            {
                // A border-only rounded box just outside the button.
                let g = b.focus_width * unit;
                let radius = panel.map(|p| p.corner_radius * unit).unwrap_or(0.0) + g;
                self.push(
                    None,
                    Quad {
                        rect: ring,
                        uv: [0.0; 4],
                        color: [0.0; 4],
                        color2: linear(b.focus_color, el.opacity),
                        params: [0.0, radius, g, 0.0],
                        radii: panel.map(|p| panel_radii(p, unit)).filter(|r| r[0] >= 0.0).map(|r| r.map(|x| x + g)).unwrap_or(NO_RADII),
                        extra: NO_EXTRA,
                        paint: NO_PAINT,
                    },
                );
            }
        }
        true
    }

    /// Emits glyph quads (and shadows) for a laid-out text block inside `rect`.
    fn text(&mut self, gpu: &Gpu, block: &TextBlock, rect: [f32; 4], t: &UiText, alpha: f32) -> bool {
        let (font, px) = (block.font, block.px);
        let f = self.fonts.get(font).clone();
        let sf = f.as_scaled(px_scale(&f, px));
        let advance = t.line_height * px;
        let color = linear(t.color, alpha);
        let shadow = t.shadow.clamp(0.0, 1.0);
        let shadow_color = [0.0, 0.0, 0.0, (color[3] * shadow * 0.85).min(1.0)];
        let shadow_offset = (px * 0.05).max(1.0);
        let blur = (px * 0.12).clamp(1.5, PAD as f32);
        let inv = 1.0 / ATLAS as f32;
        let mut glyph_quads = Vec::new();
        for (li, line) in block.lines.iter().enumerate() {
            let x0 = match t.align {
                UiAlign::Left => rect[0],
                UiAlign::Center => rect[0] + (rect[2] - line.width) * 0.5,
                UiAlign::Right => rect[0] + rect[2] - line.width,
            };
            let baseline = (rect[1] + sf.ascent() + advance * li as f32).round();
            for &(id, x) in &line.glyphs {
                let Some(g) = self.glyph(&gpu.queue, font, id, px) else {
                    if self.atlas.full {
                        return false;
                    }
                    continue;
                };
                let gx = (x0 + x).round() + g.left;
                let gy = baseline + g.top;
                let uv = [g.x as f32 * inv, g.y as f32 * inv, (g.x + g.w) as f32 * inv, (g.y + g.h) as f32 * inv];
                glyph_quads.push(([gx, gy, g.w as f32, g.h as f32], uv));
            }
        }
        if shadow > 0.0 {
            for (r, uv) in &glyph_quads {
                let rect = [r[0] + shadow_offset, r[1] + shadow_offset, r[2], r[3]];
                self.push(
                    None,
                    Quad {
                        rect,
                        uv: *uv,
                        color: shadow_color,
                        color2: [0.0; 4],
                        params: [3.0, 0.0, 0.0, blur],
                        radii: NO_RADII,
                        extra: NO_EXTRA,
                        paint: NO_PAINT,
                    },
                );
            }
        }
        for (rect, uv) in glyph_quads {
            self.push(
                None,
                Quad { rect, uv, color, color2: [0.0; 4], params: [2.0, 0.0, 0.0, 0.0], radii: NO_RADII, extra: NO_EXTRA, paint: NO_PAINT },
            );
        }
        true
    }

    fn push(&mut self, texture: Option<u32>, q: Quad) {
        let n = self.quads.len() as u32;
        let clip = self.clip;
        let blend = self.blend;
        match self.batches.last_mut() {
            Some(b) if b.texture == texture && b.clip == clip && b.blend == blend => b.count += 1,
            _ => self.batches.push(Batch { blend, texture, first: n, count: 1, clip }),
        }
        self.quads.push(q);
    }

    /// Lays out and draws the world's screen UI over `target`. Does nothing when there is no UI.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        layer: Layer,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
    ) {
        self.prepare(gpu, res, world, None, layer, w as f32, h as f32);
        self.flush(gpu, res, enc, target, format, w, h, timer, "ui");
    }

    /// Quads and draw calls of the last layout drawn (the screen UI, right after its draw).
    pub fn screen_counts(&self) -> (u32, u32) {
        (self.quads.len() as u32, self.batches.len() as u32)
    }

    /// World-space panels drawn and left alone since the last call (for frame statistics).
    pub fn take_panel_counts(&mut self) -> (u32, u32) {
        let out = (self.panels_redrawn, self.panels_kept);
        self.panels_redrawn = 0;
        self.panels_kept = 0;
        out
    }

    /// Forgets what a panel's texture holds (it was recreated), so the next draw fills it.
    pub fn forget_panel(&mut self, panel: EntityId) {
        self.panel_drawn.remove(&panel.0);
    }

    /// What the quads just built would draw: their bytes, their batches' textures and clips, and
    /// the target's size. Two frames with the same signature draw the same picture.
    fn signature(&self, res: &Resources, w: u32, h: u32) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        (w, h).hash(&mut hasher);
        bytemuck::cast_slice::<Quad, u8>(&self.quads).hash(&mut hasher);
        for b in &self.batches {
            (b.first, b.count, b.blend).hash(&mut hasher);
            // A picture that finished loading keeps its place in the list but changes size.
            b.texture.map(|t| (t, res.texture(t).size)).hash(&mut hasher);
            b.clip.map(|c| c.map(f32::to_bits)).hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Draws a world-space panel's UI into its own texture, cleared to transparent first, and
    /// submits at once (the quad and uniform buffers are shared with the screen UI, so each
    /// panel goes to the GPU before the next one rewrites them). Returns false, having drawn
    /// nothing, when the panel would come out exactly as its texture already is.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_panel(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        panel: EntityId,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
    ) -> bool {
        // Nothing the panel is laid out from has changed since its texture was drawn: leave it,
        // without laying it out to find that out.
        let key = self.ui_key(world, Some(panel), Layer::All, w as f32, h as f32);
        if self.panel_drawn.contains_key(&panel.0)
            && self.laid.get(&(Some(panel), Layer::All)).is_some_and(|l| l.key == key && l.built.elapsed() < LAID_FRESH)
        {
            self.panels_kept += 1;
            return false;
        }
        self.prepare(gpu, res, world, Some(panel), Layer::All, w as f32, h as f32);
        let signature = self.signature(res, w, h);
        if self.panel_drawn.get(&panel.0) == Some(&signature) {
            self.panels_kept += 1;
            return false;
        }
        self.panel_drawn.insert(panel.0, signature);
        self.panels_redrawn += 1;
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui panel") });
        // An empty pass clears the texture even when the panel has no UI yet.
        drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui panel clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass("panels"),
            occlusion_query_set: None,
            multiview_mask: None,
        }));
        self.flush(gpu, res, &mut enc, target, format, w, h, timer, "panels");
        gpu.queue.submit([enc.finish()]);
        true
    }

    /// The quads for a layout: kept from last time when nothing it depends on has changed.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        panel: Option<EntityId>,
        layer: Layer,
        fw: f32,
        fh: f32,
    ) {
        let key = self.ui_key(world, panel, layer, fw, fh);
        if let Some(kept) = self.laid.get(&(panel, layer))
            && kept.key == key
            && kept.built.elapsed() < LAID_FRESH
        {
            // The same UI as last time: its quads, as they were.
            self.quads.clone_from(&kept.quads);
            self.batches.clone_from(&kept.batches);
            return;
        }
        self.build_fresh(gpu, res, world, panel, layer, fw, fh);
        // The key again: building can start the atlas over, which is part of it.
        let key = self.ui_key(world, panel, layer, fw, fh);
        let kept = Laid { key, built: web_time::Instant::now(), quads: self.quads.clone(), batches: self.batches.clone() };
        self.laid.insert((panel, layer), kept);
        // Panels that are gone leave their layouts behind; don't let them pile up.
        if self.laid.len() > 256 {
            self.laid.retain(|_, l| l.built.elapsed() < LAID_FRESH);
        }
    }

    /// What a layout depends on, folded into one number: the stamps of every UI component's
    /// storage (see `SparseSet::stamp`), the parts of buttons that are drawn, the target's size
    /// and the glyph atlas's epoch. Two frames with the same key lay out the same.
    fn ui_key(&self, world: &World, panel: Option<EntityId>, layer: Layer, fw: f32, fh: f32) -> u64 {
        use std::hash::{Hash, Hasher};
        use velay_core::{Parent, UiPin, UiScroll, UiSettings, UiStack, UiWorld};
        let mut h = rustc_hash::FxHasher::default();
        (panel, layer, fw.to_bits(), fh.to_bits(), self.atlas_epoch).hash(&mut h);
        (
            world.view::<UiPanel>().stamp(),
            world.view::<UiText>().stamp(),
            world.view::<UiImage>().stamp(),
            world.view::<UiScroll>().stamp(),
            world.view::<UiStack>().stamp(),
            world.view::<UiWorld>().stamp(),
            world.view::<Parent>().stamp(),
            world.view::<UiSettings>().stamp(),
        )
            .hash(&mut h);
        // Pinned elements follow the world: the camera and what they're pinned to.
        let pins = world.view::<UiPin>();
        pins.stamp().hash(&mut h);
        if !pins.is_empty() {
            (world.view::<velay_core::Transform>().stamp(), world.view::<velay_core::Camera>().stamp()).hash(&mut h);
        }
        // Buttons are written every tick (hover and press), so their stamp always moves; what
        // is drawn of them is the focus ring.
        for (e, b) in world.view::<UiButton>().iter() {
            (e, b.focused, b.enabled, b.focus_width.to_bits(), b.focus_color.map(f32::to_bits)).hash(&mut h);
        }
        h.finish()
    }

    /// Lays the UI out into quads, starting the glyph atlas over if it filled.
    #[allow(clippy::too_many_arguments)]
    fn build_fresh(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        panel: Option<EntityId>,
        layer: Layer,
        fw: f32,
        fh: f32,
    ) {
        if !self.build(gpu, res, world, panel, layer, fw, fh) {
            // The atlas filled: start it over with only this frame's glyphs. Panels drawn from
            // the old atlas keep their textures; they're drawn again when they next change.
            self.atlas.clear();
            self.atlas_epoch += 1;
            self.laid.clear();
            if !self.build(gpu, res, world, panel, layer, fw, fh) {
                log::warn!("UI text needs more glyphs than the atlas holds; some are skipped");
            }
        }
    }

    /// Draws the quads [`UiPass::prepare`] built.
    #[allow(clippy::too_many_arguments)]
    fn flush(
        &mut self,
        gpu: &Gpu,
        res: &Resources,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
        stage: &'static str,
    ) {
        let (fw, fh) = (w as f32, h as f32);
        if self.quads.is_empty() {
            return;
        }
        let device = &gpu.device;
        let bytes = (self.quads.len() * std::mem::size_of::<Quad>()) as u64;
        if bytes > self.capacity {
            self.capacity = bytes.next_power_of_two();
            self.buffer = Self::make_buffer(device, self.capacity);
        }
        gpu.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.quads));
        let u = Uniform {
            screen: [fw, fh],
            encode_srgb: if format.is_srgb() { 0.0 } else { 1.0 },
            atlas_size: ATLAS as f32,
        };
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let blends: Vec<Blend> = self.batches.iter().map(|b| b.blend).collect();
        let mut pipelines: FxHashMap<Blend, wgpu::RenderPipeline> = FxHashMap::default();
        for b in blends {
            if let std::collections::hash_map::Entry::Vacant(slot) = pipelines.entry(b) {
                slot.insert(self.pipeline(device, format, b));
            }
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass(stage),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        let mut bound: Option<Blend> = None;
        for b in &self.batches {
            if bound != Some(b.blend) {
                pass.set_pipeline(&pipelines[&b.blend]);
                bound = Some(b.blend);
            }
            // Scroll viewports clip their content with a scissor rect.
            let [x, y, sw, sh] = match b.clip {
                Some(c) => {
                    let x0 = c[0].max(0.0).floor() as u32;
                    let y0 = c[1].max(0.0).floor() as u32;
                    let x1 = ((c[0] + c[2]).ceil().max(0.0) as u32).min(w);
                    let y1 = ((c[1] + c[3]).ceil().max(0.0) as u32).min(h);
                    [x0.min(w), y0.min(h), x1.saturating_sub(x0), y1.saturating_sub(y0)]
                }
                None => [0, 0, w, h],
            };
            if sw == 0 || sh == 0 {
                continue;
            }
            pass.set_scissor_rect(x, y, sw, sh);
            let bg = match b.texture {
                None => &self.atlas.bind_group,
                Some(id) => &res.texture(id).bind_group,
            };
            pass.set_bind_group(1, bg, &[]);
            pass.draw(0..4, b.first..b.first + b.count);
        }
    }
}
