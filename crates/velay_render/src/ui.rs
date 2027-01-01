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
use std::sync::Arc;
use velay_core::{EntityId, UiAlign, UiButton, UiImage, UiKeep, UiPanel, UiText, World};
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
    /// A panel's painted fill: bleed, grain, cloud and dry, each 0..1. On a picture shown
    /// through a mask, the part of the mask laid over it (`u0, v0, u1, v1`). Zero for
    /// everything else.
    paint: [f32; 4],
    /// A turn about a point (`UiPanel.rotation`, `UiText.rotation`): the point in pixels, then
    /// the angle in radians, clockwise on screen. Zero for a quad that isn't turned.
    turn: [f32; 4],
}

/// A quad that isn't turned.
const NO_TURN: [f32; 4] = [0.0; 4];

/// The quad mode of a kept picture laid down where its element sits (see `ui.wgsl`).
const MODE_KEPT: f32 = 5.0;

/// The quad mode of a liquid panel (`UiPanel.liquid`).
const MODE_LIQUID: f32 = 6.0;

/// The most levels the frame under liquid panels is halved into: past this it is softer than
/// any of them shows it.
const LENS_LEVELS: u32 = 6;

/// `p` turned about `pivot` by `angle` radians, clockwise on screen (as the shader turns a quad).
fn turned(p: [f32; 2], pivot: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    let (x, y) = (p[0] - pivot[0], p[1] - pivot[1]);
    [pivot[0] + x * c - y * s, pivot[1] + x * s + y * c]
}

fn centre(r: [f32; 4]) -> [f32; 2] {
    [r[0] + r[2] * 0.5, r[1] + r[3] * 0.5]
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

/// Whether a panel's fill is painted from noise per pixel (stone, grain, bleeding, a dry
/// brush, a hand-drawn edge, a stroke or veins): tens of times a plain fill's cost, for a
/// picture that is the same every frame, so the renderer keeps it (`UiPass::prepare`). Not a
/// `wash`: its blotches are drawn from where it is on the screen, so a kept one that moved
/// would look unlike one drawn there.
fn paints_dearly(panel: &velay_core::UiPanel) -> bool {
    panel.orb <= 0.0
        && panel.liquid <= 0.0
        && panel.wash <= 0.0
        && (panel_paint(panel).iter().any(|v| *v > 0.0)
            || panel.sketch > 0.0
            || panel.stroke > 0.0
            || panel.veins > 0.0
            || panel.crisp > 0.0)
}

/// How long a fill the renderer kept by itself stays once it is no longer laid down.
const AUTO_KEPT_FOR: std::time::Duration = std::time::Duration::from_secs(3);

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
    /// Where the target's top-left pixel sits in what it is part of (a kept picture's corner;
    /// zero for the screen or a panel), so fills drawn from pixel positions come out the same
    /// kept or not.
    origin: [f32; 2],
    /// 1 when what is under the UI is bound where a mask goes, for liquid panels to bend.
    lens: f32,
    _pad: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    font: u32,
    glyph: u16,
    /// Pixel size in quarter pixels.
    size: u32,
    /// `UiText::weight` in sixteenths.
    weight: u8,
    /// How far right of a whole pixel it is drawn, in quarters: 0 but for glyphs that touch
    /// their neighbours ([`velay_ui::Glyph::touches`]).
    shift: u8,
}

/// A glyph pixel's coverage `c` drawn at stem-darkening `weight` (`UiText::weight`, 0..1):
/// `1 - (1 - c)^(1 + 2.32 weight)`, so 0 changes nothing, empty and full pixels stay so, and at
/// 1 a half-covered pixel draws 90% covered.
pub fn darkened(c: f32, weight: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if weight <= 0.0 {
        return c;
    }
    1.0 - (1.0 - c).powf(1.0 + 2.32 * weight.min(1.0))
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
    /// The screen UI's signature last frame, a layer each (a frame with a backdrop draws two),
    /// and whether the layer just drawn was the same.
    screen_signature: [u64; 3],
    screen_same: bool,
    /// Whether files a layout reads can change while the game runs (see [`LAID_FRESH`]).
    pub watch_files: bool,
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
    /// The mask of the quad being pushed (a picture being revealed).
    mask: Option<u32>,
    /// The turn of the quads being pushed (see `Quad::turn`).
    turn: [f32; 4],
    /// The next quad starts a batch of its own (the first of a kept picture).
    break_batch: bool,
    /// The kept pictures of the layout just built (`UiKeep`), each with its own quads.
    kept: Arc<Vec<KeptDraw>>,
    /// The picture each kept element was last drawn into.
    pictures: FxHashMap<EntityId, KeptPicture>,
    /// The `UiKeep` storage's stamp when pictures of elements no longer kept were last dropped.
    keep_stamp: u64,
    /// Clamped to the picture's edge, texel for pixel.
    kept_sampler: wgpu::Sampler,
    /// The frame under the screen's liquid panels, made when there first is one.
    lens: Option<Lens>,
    /// What each world-space panel's texture was last drawn from (a hash of its quads), so a
    /// panel that hasn't changed isn't drawn again.
    panel_drawn: FxHashMap<u64, u64>,
    /// Each panel's quads as last drawn (a hash of each, with the pixels it may touch), so a
    /// change to part of a panel draws that part again, not all of it.
    panel_quads: FxHashMap<u64, Vec<(u64, [f32; 4])>>,
    /// The same for each kept picture: a change inside one (a box's wash spreading on a board
    /// face) draws that part of the picture again, and that part of the panel.
    kept_quads: FxHashMap<EntityId, Vec<(u64, [f32; 4])>>,
    /// Where a part of a panel is drawn before it is copied in, kept and reused while it fits.
    scratch: Option<(wgpu::Texture, wgpu::TextureView, (u32, u32))>,
    /// The quads last built for the screen's layers and for each panel, with what they were
    /// built from, so an unchanged UI is not laid out again.
    laid: FxHashMap<(Option<EntityId>, Layer), Laid>,
    /// Bumped when the glyph atlas starts over: quads built before it point at stale glyphs.
    atlas_epoch: u64,
    /// The UI entities of each world-space panel (and of the screen, under `None`), in id
    /// order, and the key they were found under (`UiPass::ui_members`).
    members: Option<(u64, Members)>,
    /// How many panels were drawn and how many were left as they were, since the last
    /// [`UiPass::take_panel_counts`].
    panels_redrawn: u32,
    /// CPU time world-space panels drawn again took since the counts were last taken, in ms:
    /// laying them out (and finding nothing changed), and painting what changed.
    panel_layout_ms: f32,
    panel_paint_ms: f32,
    /// Of those, the ones drawn again only in the part that changed.
    panels_partial: u32,
    panels_kept: u32,
    /// Kept pictures painted since the count was last taken (`FrameStats::ui_pictures_painted`).
    pictures_painted: u32,
    /// Layouts built since the counts were last taken (`FrameStats::ui_layouts`).
    layouts: u32,
    buffer: wgpu::Buffer,
    capacity: u64,
}

/// What liquid panels show behind them: the frame, and the UI under the first of them, drawn here
/// instead of into the target (which can't be read), with smaller levels for softening it.
struct Lens {
    size: (u32, u32),
    format: wgpu::TextureFormat,
    /// Each level on its own, to draw into.
    levels: Vec<wgpu::TextureView>,
    /// What fills each level but the first: the one above it.
    halve: wgpu::RenderPipeline,
    from: Vec<wgpu::BindGroup>,
    /// All the levels, to sample.
    bind_group: wgpu::BindGroup,
}

/// Whether the screen has glass that shows, so the frame under it must be readable. Gold, solid
/// panels and bare gold frames show nothing through, so they don't cost the screen a second pass.
pub(crate) fn has_liquid(world: &World) -> bool {
    let clear = |p: &UiPanel| p.liquid_metal < 1.0 && p.color[3] > 0.0 && p.color[3] < 1.0;
    world
        .view::<UiPanel>()
        .iter()
        .any(|(_, p)| p.liquid > 0.0 && clear(p) && p.visible && p.opacity > 0.0 && p.orb <= 0.0)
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
    kept: Arc<Vec<KeptDraw>>,
}

/// What a kept element (`UiKeep`) and everything inside it draw: quads placed from the corner
/// of its picture, so moving the element doesn't change them.
struct KeptDraw {
    entity: EntityId,
    /// The picture's size in pixels: the element's box, grown to whole pixels.
    size: (u32, u32),
    /// Its corner in the target it is part of, in whole pixels.
    origin: [f32; 2],
    quads: Vec<Quad>,
    batches: Vec<Batch>,
    /// What the quads would draw (as [`UiPass::signature`]): the picture is drawn again when
    /// this changes.
    signature: u64,
    /// Kept by the renderer itself (a costly fill, `paints_dearly`), not by a `UiKeep`.
    auto: bool,
}

/// A kept element's picture on the GPU.
struct KeptPicture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    /// The [`KeptDraw::signature`] it was drawn from.
    signature: u64,
    /// A picture the renderer kept by itself ([`KeptDraw::auto`]), and when it was last laid
    /// down: it is let go once it hasn't been for a while.
    auto: bool,
    used: web_time::Instant,
}

/// A kept subtree being laid out.
struct Keeping {
    first_quad: usize,
    first_batch: usize,
    entity: EntityId,
    origin: [f32; 2],
    size: (u32, u32),
    /// The kept element's own clip: its picture is cut by it where it is laid down, not inside.
    clip: Option<[f32; 4]>,
    /// The opacity of what the element sits in: applied where the picture is laid down, so a
    /// fade of the screen around it doesn't draw it again.
    outer: f32,
    members: rustc_hash::FxHashSet<EntityId>,
    auto: bool,
}

/// What a quad samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    /// The glyph atlas (and quads that sample nothing).
    Atlas,
    /// A picture, by its id in [`Resources`].
    Texture(u32),
    /// A picture sampled as pixel art: enlarged texels stay square (sprites).
    Pixel(u32),
    /// A kept element's picture.
    Kept(EntityId),
    /// The frame under the screen's liquid panels ([`Lens`]), laid down as it is.
    Lens,
}

/// How long a kept layout is trusted while files can change (`Renderer::set_watch_files`).
/// Pictures and fonts are read from files that can change under a running game (hot reload)
/// or arrive late (the web), and nothing in the world says so; laying out again this often
/// picks them up. A shipped game's files don't change, and it keeps a layout until something
/// it is laid out from does: on a headset, laying every panel out again twice a second cost
/// 3.6 ms of an 8.3 ms frame.
const LAID_FRESH: std::time::Duration = std::time::Duration::from_millis(500);

/// The UI entities each layout is made from, in id order: a world-space panel's under its
/// entity, the screen's under `None`.
type Members = FxHashMap<Option<EntityId>, Vec<EntityId>>;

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
    panels.iter().any(|(e, p)| p.z < 0 && p.visible && root(e))
        || images.iter().any(|(e, i)| i.z < 0 && i.visible && root(e))
}

/// A run of quads with one texture, one mask, one clip rect and one blend.
#[derive(Clone, Copy, PartialEq)]
struct Batch {
    blend: Blend,
    texture: Source,
    /// The mask a picture is revealed through (`UiImage.mask`).
    mask: Option<u32>,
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
            // The uniform, the quad's texture, and the mask a picture is revealed through.
            bind_group_layouts: &[Some(&layout), Some(&res.texture_layout), Some(&res.texture_layout)],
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
            watch_files: true,
            screen_signature: [0; 3],
            screen_same: false,
            quads: Vec::new(),
            batches: Vec::new(),
            clip: None,
            blend: Blend::Over,
            mask: None,
            turn: NO_TURN,
            break_batch: false,
            kept: Arc::default(),
            pictures: FxHashMap::default(),
            keep_stamp: 0,
            kept_sampler: device
                .create_sampler(&wgpu::SamplerDescriptor { label: Some("kept ui"), ..Default::default() }),
            lens: None,
            panel_drawn: FxHashMap::default(),
            panel_quads: FxHashMap::default(),
            kept_quads: FxHashMap::default(),
            scratch: None,
            laid: FxHashMap::default(),
            atlas_epoch: 0,
            members: None,
            panels_redrawn: 0,
            panel_layout_ms: 0.0,
            panel_paint_ms: 0.0,
            panels_partial: 0,
            pictures_painted: 0,
            panels_kept: 0,
            layouts: 0,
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
                            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4],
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
                    cache: crate::kept::store(device).as_ref(),
                })
            })
            .clone()
    }

    /// Rasterizes (or finds) a glyph in the atlas. `None` for empty glyphs or a full atlas.
    fn glyph(
        &mut self,
        queue: &wgpu::Queue,
        font: u32,
        id: GlyphId,
        px: f32,
        weight: f32,
        shift: u8,
    ) -> Option<AtlasGlyph> {
        let key = GlyphKey {
            font,
            glyph: id.0,
            size: (px * 4.0).round() as u32,
            weight: (weight.clamp(0.0, 1.0) * 16.0).round() as u8,
            shift,
        };
        let weight = key.weight as f32 / 16.0;
        if let Some(g) = self.atlas.glyphs.get(&key) {
            return *g;
        }
        let f = self.fonts.get(font);
        let scale = px_scale(f, key.size as f32 / 4.0);
        let outlined = f.outline_glyph(id.with_scale_and_position(scale, point(f32::from(shift) / 4.0, 0.0)));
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
                pixels[i] = (darkened(c, weight) * 255.0 + 0.5) as u8;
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
        self.mask = None;
        self.turn = NO_TURN;
        self.break_batch = false;
        self.kept = Arc::default();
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
            // A mask is loaded as soon as it is named, so a reveal doesn't wait on it to start.
            if !im.mask.is_empty() {
                res.texture_for(&gpu.device, &gpu.queue, &im.mask);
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
        let keeps = world.view::<UiKeep>();
        let most = gpu.device.limits().max_texture_dimension_2d as f32;
        let unit = layout.unit;
        // Kept elements (`UiKeep`): the quads of each one's subtree are taken out of the list
        // into a picture of their own, and one quad that shows the picture takes their place.
        let mut kept: Vec<KeptDraw> = Vec::new();
        let mut keeping: Option<Keeping> = None;
        // Elements come parents first, so each one's layer is its parent's, and a root's is
        // decided by its own `z`.
        let mut behind: FxHashMap<EntityId, bool> = FxHashMap::default();
        for el in &layout.elements {
            let e = el.entity;
            // A subtree is one run of elements: it ends at the first that isn't inside it.
            if keeping.as_ref().is_some_and(|k| !el.parent.is_some_and(|p| k.members.contains(&p)))
                && let Some(k) = keeping.take()
            {
                self.end_keep(k, &mut kept);
            }
            if let Some(k) = &mut keeping {
                k.members.insert(e);
            }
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
            if keeping.is_none() && keeps.contains(e) {
                let outer = el.parent.and_then(|p| layout.get(p)).map_or(1.0, |p| p.opacity);
                keeping = self.begin_keep(el, outer, most);
            }
            // Inside a kept picture, what the element sits in (its fade, its clip) is applied
            // to the picture as a whole.
            let (opacity, clip) = match &keeping {
                Some(k) => (el.opacity / k.outer, if el.clip == k.clip { None } else { el.clip }),
                None => (el.opacity, el.clip),
            };
            self.clip = clip;
            let panel = panels.get(e);
            // A turned panel takes its shadow, its texture, its own text and its picture round.
            let spin = panel.map(|p| p.rotation.to_radians()).filter(|a| *a != 0.0);
            let pivot = centre(el.rect);
            let panel_turn = spin.map_or(NO_TURN, |a| [pivot[0], pivot[1], a, 0.0]);
            self.turn = panel_turn;
            if let Some(panel) = panel
                && panel.shadow_color[3] > 0.0
                && panel.orb <= 0.0
            {
                // A hard shadow: the panel's shape, offset, in one flat colour.
                let [ox, oy] = panel.shadow_offset;
                let extra = [panel_extra(panel, unit)[0], panel_extra(panel, unit)[1], 0.0, 0.0];
                let r = grown(el.rect, extra);
                self.push(
                    Source::Atlas,
                    Quad {
                        rect: [r[0] + ox * unit, r[1] + oy * unit, r[2], r[3]],
                        // The shadow of a stroke or a vein is the same line.
                        uv: panel_uv(panel, e, Blend::Over, unit),
                        color: linear(panel.shadow_color, opacity),
                        color2: [0.0; 4],
                        params: [0.0, panel.corner_radius * unit, 0.0, 0.0],
                        radii: panel_radii(panel, unit),
                        extra,
                        paint: NO_PAINT,
                        turn: NO_TURN,
                    },
                );
            }
            if let Some(panel) = panel {
                let color = linear(panel.color, opacity);
                let liquid = panel.liquid > 0.0 && panel.orb <= 0.0;
                let mut border = linear(panel.border_color, opacity);
                if panel.orb > 0.0 {
                    // The orb's rings are opaque, so their alpha carries the turn instead.
                    border[3] = panel.orb_turn.rem_euclid(std::f32::consts::TAU);
                }
                let extra = if panel.orb > 0.0 || liquid { NO_EXTRA } else { panel_extra(panel, unit) };
                let blend = if panel.orb > 0.0 || liquid { Blend::Over } else { Blend::of(panel) };
                // A fill painted from noise (stone, grain, a wash...) comes out the same every
                // frame but costs tens of times a plain one to paint: it is painted once into a
                // picture of its own, and laid down from that until it changes. Its fade is
                // applied where it is laid down, so fading it doesn't paint it again.
                let mut alone = None;
                let (mut color, mut border) = (color, border);
                if keeping.is_none() && spin.is_none() && blend == Blend::Over && paints_dearly(panel) {
                    alone = self.begin_keep_box(el, grown(el.rect, extra), opacity, most, true);
                    if alone.is_some() {
                        self.clip = None;
                        color = linear(panel.color, 1.0);
                        border = linear(panel.border_color, 1.0);
                    }
                }
                self.blend = blend;
                if liquid {
                    self.push(
                        Source::Atlas,
                        Quad {
                            rect: el.rect,
                            uv: [0.0; 4],
                            // Its fade is applied to the whole of it: a body fading by its own
                            // alpha would only turn clearer.
                            color: linear(panel.color, 1.0),
                            color2: linear(panel.border_color, 1.0),
                            params: [
                                MODE_LIQUID,
                                panel.corner_radius * unit,
                                panel.border_width.max(0.0) * unit,
                                panel.liquid_metal.clamp(0.0, 1.0),
                            ],
                            radii: panel_radii(panel, unit),
                            // x its seed, y how calm the metal lies under words, w how gold its edge is.
                            extra: [
                                paint_seed(panel, e) * 0.37 % 97.0,
                                panel.liquid_calm,
                                0.0,
                                panel.gild.clamp(0.0, 1.0),
                            ],
                            paint: [panel.liquid.min(1.0), panel.liquid_flow, unit, opacity],
                            turn: NO_TURN,
                        },
                    );
                } else {
                    self.push(
                        Source::Atlas,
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
                            turn: [0.0, 0.0, 0.0, if panel.orb > 0.0 { 0.0 } else { panel.crisp.clamp(0.0, 1.0) }],
                        },
                    );
                }
                if let Some(k) = alone {
                    self.end_keep(k, &mut kept);
                    (self.clip, self.turn) = (clip, panel_turn);
                }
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
                        Source::Texture(id),
                        Quad {
                            rect: grown(r, extra),
                            uv: [uv[0] - du, uv[1] - dv, uv[2] + du, uv[3] + dv],
                            color: linear([1.0; 4], opacity),
                            color2: [0.0, paint_seed(panel, e), 0.0, 0.0],
                            params: [1.0, panel.corner_radius * unit, 0.0, 0.0],
                            radii: panel_radii(panel, unit),
                            extra,
                            paint: NO_PAINT,
                            turn: NO_TURN,
                        },
                    );
                }
            }
            if let (Some(im), Some(rect)) = (images.get(e), el.image_rect) {
                let id = res.texture_for(&gpu.device, &gpu.queue, &im.texture);
                let alpha = if el.has_panel { opacity * im.opacity } else { opacity };
                // A picture being revealed carries the mask's region where a panel carries its
                // paint, and how far the reveal has got beside its own turn.
                let mask = im.mask_uv();
                let shaded = im.tint_to != [0.0; 4];
                self.mask = mask.map(|_| res.texture_for(&gpu.device, &gpu.queue, &im.mask));
                self.push(
                    Source::Texture(id),
                    Quad {
                        rect,
                        uv: im.uv(),
                        color: linear(im.tint, alpha),
                        // Images carry their turn (radians) in the second colour, with how far
                        // a reveal has got and what they have: 1 a mask, 2 a second tint.
                        color2: [
                            im.rotation.to_radians(),
                            0.0,
                            im.reach.clamp(0.0, 1.0),
                            mask.is_some() as u8 as f32 + if shaded { 2.0 } else { 0.0 },
                        ],
                        params: [1.0, im.corner_radius * unit, im.soften.max(0.0) * unit, 0.0],
                        // A picture has one corner radius, so its second tint rides here.
                        radii: if shaded { linear(im.tint_to, alpha) } else { NO_RADII },
                        extra: NO_EXTRA,
                        paint: mask.unwrap_or(NO_PAINT),
                        turn: NO_TURN,
                    },
                );
                self.mask = None;
            }
            if let (Some(t), Some(block), Some(rect)) = (texts.get(e), &el.text, el.text_rect)
                && t.visible
            {
                let alpha = if el.has_panel || el.has_image { opacity * t.opacity } else { opacity };
                // The text's own turn is about its block's centre, on top of its panel's: both
                // together are one turn about where the panel's turn leaves that centre.
                let own = t.rotation.to_radians();
                let mut shift = [0.0; 2];
                if own != 0.0 || spin.is_some() {
                    let at = centre(rect);
                    let to = turned(at, pivot, spin.unwrap_or(0.0));
                    shift = [to[0] - at[0], to[1] - at[1]];
                    self.turn = [to[0], to[1], spin.unwrap_or(0.0) + own, 0.0];
                }
                if !self.text(gpu, block, rect, t, alpha, shift) {
                    return false;
                }
                self.turn = panel_turn;
            }
            if let Some(b) = buttons.get(e)
                && let Some(ring) = velay_ui::focus_ring(el, b, unit)
            {
                // A border-only rounded box just outside the button.
                let g = b.focus_width * unit;
                let radius = panel.map(|p| p.corner_radius * unit).unwrap_or(0.0) + g;
                self.push(
                    Source::Atlas,
                    Quad {
                        rect: ring,
                        uv: [0.0; 4],
                        color: [0.0; 4],
                        color2: linear(b.focus_color, opacity),
                        params: [0.0, radius, g, 0.0],
                        radii: panel
                            .map(|p| panel_radii(p, unit))
                            .filter(|r| r[0] >= 0.0)
                            .map(|r| r.map(|x| x + g))
                            .unwrap_or(NO_RADII),
                        extra: NO_EXTRA,
                        paint: NO_PAINT,
                        turn: NO_TURN,
                    },
                );
            }
        }
        if let Some(k) = keeping.take() {
            self.end_keep(k, &mut kept);
        }
        for k in &mut kept {
            k.signature = Self::signature_of(res, k.size.0, k.size.1, &k.quads, &k.batches, &[]);
        }
        self.kept = Arc::new(kept);
        true
    }

    /// Starts keeping `el` and what's inside it: the quads pushed from here on are its
    /// picture's. `outer` is the opacity of what it sits in; `most` the largest picture the
    /// device holds. `None` when it can't be a picture (no area, or too large): it is then
    /// drawn as if it weren't kept.
    fn begin_keep(&mut self, el: &velay_ui::Element, outer: f32, most: f32) -> Option<Keeping> {
        self.begin_keep_box(el, el.rect, outer, most, false)
    }

    /// [`UiPass::begin_keep`] for the box `r`; `auto` when the renderer keeps it by itself.
    fn begin_keep_box(
        &mut self,
        el: &velay_ui::Element,
        r: [f32; 4],
        outer: f32,
        most: f32,
        auto: bool,
    ) -> Option<Keeping> {
        // Whole pixels, so the picture is laid down texel for pixel.
        let origin = [r[0].floor(), r[1].floor()];
        let (w, h) = ((r[0] + r[2]).ceil() - origin[0], (r[1] + r[3]).ceil() - origin[1]);
        if !(w >= 1.0 && h >= 1.0 && w <= most && h <= most && outer > 0.0) {
            return None;
        }
        self.break_batch = true;
        Some(Keeping {
            first_quad: self.quads.len(),
            first_batch: self.batches.len(),
            entity: el.entity,
            origin,
            size: (w as u32, h as u32),
            clip: el.clip,
            outer,
            members: std::iter::once(el.entity).collect(),
            auto,
        })
    }

    /// Ends a kept subtree: its quads leave the list for `kept`, placed from the picture's
    /// corner, and one quad that lays the picture down takes their place.
    fn end_keep(&mut self, k: Keeping, kept: &mut Vec<KeptDraw>) {
        self.break_batch = false;
        if self.quads.len() == k.first_quad {
            return;
        }
        let [ox, oy] = k.origin;
        let mut quads: Vec<Quad> = self.quads.drain(k.first_quad..).collect();
        for q in &mut quads {
            q.rect[0] -= ox;
            q.rect[1] -= oy;
            if q.turn[2] != 0.0 {
                q.turn[0] -= ox;
                q.turn[1] -= oy;
            }
        }
        let mut batches: Vec<Batch> = self.batches.drain(k.first_batch..).collect();
        for b in &mut batches {
            b.first -= k.first_quad as u32;
            if let Some(c) = &mut b.clip {
                c[0] -= ox;
                c[1] -= oy;
            }
        }
        kept.push(KeptDraw {
            entity: k.entity,
            size: k.size,
            origin: k.origin,
            quads,
            batches,
            signature: 0,
            auto: k.auto,
        });
        (self.clip, self.blend, self.mask, self.turn) = (k.clip, Blend::Over, None, NO_TURN);
        self.push(
            Source::Kept(k.entity),
            Quad {
                rect: [ox, oy, k.size.0 as f32, k.size.1 as f32],
                uv: [0.0, 0.0, 1.0, 1.0],
                color: [1.0, 1.0, 1.0, k.outer],
                color2: [0.0; 4],
                params: [MODE_KEPT, 0.0, 0.0, 0.0],
                radii: NO_RADII,
                extra: NO_EXTRA,
                paint: NO_PAINT,
                turn: NO_TURN,
            },
        );
    }

    /// Emits glyph quads (and shadows) for a laid-out text block inside `rect`, moved by
    /// `shift` pixels (a turned block's).
    fn text(&mut self, gpu: &Gpu, block: &TextBlock, rect: [f32; 4], t: &UiText, alpha: f32, shift: [f32; 2]) -> bool {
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
            for glyph in &line.glyphs {
                // On whole pixels, so upright glyphs stay crisp; ones that touch, on quarters.
                let x = x0 + glyph.x;
                let (x, part) = if glyph.touches {
                    let quarters = (x * 4.0).round();
                    ((quarters / 4.0).floor(), quarters.rem_euclid(4.0) as u8)
                } else {
                    (x.round(), 0)
                };
                let Some(g) = self.glyph(&gpu.queue, glyph.font, glyph.id, px, t.weight, part) else {
                    if self.atlas.full {
                        return false;
                    }
                    continue;
                };
                // A turn's shift comes after.
                let gx = x + g.left + shift[0];
                let gy = baseline + glyph.y.round() + g.top + shift[1];
                let uv = [g.x as f32 * inv, g.y as f32 * inv, (g.x + g.w) as f32 * inv, (g.y + g.h) as f32 * inv];
                glyph_quads.push(([gx, gy, g.w as f32, g.h as f32], uv));
            }
        }
        if shadow > 0.0 {
            for (r, uv) in &glyph_quads {
                let rect = [r[0] + shadow_offset, r[1] + shadow_offset, r[2], r[3]];
                self.push(
                    Source::Atlas,
                    Quad {
                        rect,
                        uv: *uv,
                        color: shadow_color,
                        color2: [0.0; 4],
                        params: [3.0, 0.0, 0.0, blur],
                        radii: NO_RADII,
                        extra: NO_EXTRA,
                        paint: NO_PAINT,
                        turn: NO_TURN,
                    },
                );
            }
        }
        for (rect, uv) in glyph_quads {
            self.push(
                Source::Atlas,
                Quad {
                    rect,
                    uv,
                    color,
                    color2: [0.0; 4],
                    params: [2.0, 0.0, 0.0, 0.0],
                    radii: NO_RADII,
                    extra: NO_EXTRA,
                    paint: NO_PAINT,
                    turn: NO_TURN,
                },
            );
        }
        true
    }

    /// Adds a quad to the list with the clip, blend, mask and turn in force.
    fn push(&mut self, texture: Source, mut q: Quad) {
        // The turn's spare slot is a panel's crispness (`crisp`); the rest is the element's turn.
        q.turn = [self.turn[0], self.turn[1], self.turn[2], q.turn[3]];
        let n = self.quads.len() as u32;
        let (clip, blend, mask) = (self.clip, self.blend, self.mask);
        match self.batches.last_mut() {
            Some(b)
                if !self.break_batch
                    && b.texture == texture
                    && b.mask == mask
                    && b.clip == clip
                    && b.blend == blend =>
            {
                b.count += 1
            }
            _ => self.batches.push(Batch { blend, texture, mask, first: n, count: 1, clip }),
        }
        self.break_batch = false;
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
        lensed: bool,
    ) {
        self.prepare(gpu, res, world, None, layer, w as f32, h as f32);
        let signature = Self::signature_of(res, w, h, &self.quads, &self.batches, &self.kept);
        let last = &mut self.screen_signature[layer as usize];
        self.screen_same = signature == *last;
        *last = signature;
        self.draw_kept(gpu, res, format, timer, "ui");
        if lensed {
            self.flush_lensed(gpu, res, enc, target, format, w, h, timer);
        } else {
            self.flush(gpu, res, enc, target, format, w, h, timer, "ui");
        }
    }

    /// Where to draw a `w` x `h` frame whose UI has liquid panels: the texture they show behind
    /// them. [`UiPass::draw`] with `lensed` then lays it into the target, under the UI.
    pub fn lens_target(
        &mut self,
        device: &wgpu::Device,
        res: &Resources,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) -> wgpu::TextureView {
        if self.lens.as_ref().is_none_or(|l| l.size != (w, h) || l.format != format) {
            self.lens = Some(Lens::new(device, res, format, w, h));
        }
        self.lens.as_ref().unwrap().levels[0].clone()
    }

    /// Draws the layout just prepared over the frame in [`Lens`]: what is under the first liquid
    /// panel goes into the lens too, so it is seen through the glass, then all of it is laid
    /// into the target and the rest drawn over it.
    #[allow(clippy::too_many_arguments)]
    fn flush_lensed(
        &mut self,
        gpu: &Gpu,
        res: &Resources,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
    ) {
        let (quads, batches) = (std::mem::take(&mut self.quads), std::mem::take(&mut self.batches));
        let cut = quads.iter().position(|q| q.params[0] == MODE_LIQUID).unwrap_or(quads.len()) as u32;
        let mut under = Vec::new();
        // The frame itself first, texel for pixel.
        let frame = Quad {
            rect: [0.0, 0.0, w as f32, h as f32],
            uv: [0.0, 0.0, 1.0, 1.0],
            color: [1.0; 4],
            color2: [0.0; 4],
            params: [MODE_KEPT, 0.0, 0.0, 0.0],
            radii: NO_RADII,
            extra: NO_EXTRA,
            paint: NO_PAINT,
            turn: NO_TURN,
        };
        let mut over =
            vec![Batch { blend: Blend::Over, texture: Source::Lens, mask: None, first: 0, count: 1, clip: None }];
        for b in &batches {
            let end = b.first + b.count;
            if b.first < cut {
                under.push(Batch { count: end.min(cut) - b.first, ..*b });
            }
            if end > cut {
                let first = b.first.max(cut);
                // One on, for the frame's own quad.
                over.push(Batch { first: first - cut + 1, count: end - first, ..*b });
            }
        }
        let mut upper = vec![frame];
        upper.extend_from_slice(&quads[cut as usize..]);
        let lens = self.lens.take().expect("lens_target is called before a lensed draw");
        let below = &quads[..cut as usize];
        self.paint(gpu, res, enc, &lens.levels[0], format, w, h, timer, "ui", below, &under, [0.0; 2], false, None);
        lens.soften(enc);
        // The quads go to the GPU before the next ones rewrite the buffer they share.
        let next = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        gpu.queue.submit([std::mem::replace(enc, next).finish()]);
        let behind = Some(&lens.bind_group);
        self.paint(gpu, res, enc, target, format, w, h, timer, "ui", &upper, &over, [0.0; 2], true, behind);
        self.lens = Some(lens);
        (self.quads, self.batches) = (quads, batches);
    }

    /// Whether the layer of screen UI just drawn was the same as the last frame's, to the quad.
    pub fn screen_unchanged(&self) -> bool {
        self.screen_same
    }

    /// Draws the world's `Sprite`s over `target` as `view_proj` sees them, in their draw order
    /// (`velay_ui::sprite_quads`). Returns how many were drawn; with none, nothing is recorded.
    /// It uses the quad buffer the UI layers share: submit `enc` before the next of them.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_sprites(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        world: &World,
        view_proj: glam::Mat4,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
    ) -> u32 {
        let sprites = world.view::<velay_core::Sprite>();
        if sprites.is_empty() {
            return 0;
        }
        // Load the pictures first: their pixel size decides a sprite's size.
        let mut ids: FxHashMap<EntityId, u32> = FxHashMap::default();
        for (e, sp) in sprites.iter() {
            if sp.visible && !sp.texture.is_empty() {
                ids.insert(e, res.sprite_texture_for(&gpu.device, &gpu.queue, &sp.texture));
            }
        }
        let placed =
            velay_ui::sprite_quads(world, view_proj, w as f32, h as f32, &mut |path| res.sprite_texture_size(path));
        self.quads.clear();
        self.batches.clear();
        (self.clip, self.mask, self.turn, self.blend, self.break_batch) = (None, None, NO_TURN, Blend::Over, false);
        for q in &placed {
            let Some(sp) = sprites.get(q.entity) else { continue };
            let id = ids.get(&q.entity).copied().unwrap_or(crate::resources::WHITE);
            self.push(
                if sp.smooth { Source::Texture(id) } else { Source::Pixel(id) },
                Quad {
                    rect: [q.centre[0] - q.size[0] * 0.5, q.centre[1] - q.size[1] * 0.5, q.size[0], q.size[1]],
                    uv: q.uv,
                    color: linear(sp.tint, 1.0),
                    // An image's turn, nothing revealed through a mask, and 4: hard edges.
                    color2: [q.angle, 0.0, 1.0, 4.0],
                    params: [1.0, 0.0, 0.0, 0.0],
                    radii: NO_RADII,
                    extra: NO_EXTRA,
                    paint: NO_PAINT,
                    turn: NO_TURN,
                },
            );
        }
        self.flush(gpu, res, enc, target, format, w, h, timer, "sprites");
        placed.len() as u32
    }

    /// Quads and draw calls of the last layout drawn (the screen UI, right after its draw).
    pub fn screen_counts(&self) -> (u32, u32) {
        (self.quads.len() as u32, self.batches.len() as u32)
    }

    /// World-space panels drawn and left alone since the last call (for frame statistics).
    /// The CPU milliseconds world-space panels took laying out and painting since the last call.
    pub fn take_panel_times(&mut self) -> (f32, f32) {
        (std::mem::take(&mut self.panel_layout_ms), std::mem::take(&mut self.panel_paint_ms))
    }

    /// World-space panels drawn again since the counts were last taken (this frame's, while it
    /// is drawn).
    pub fn panels_redrawn(&self) -> u32 {
        self.panels_redrawn
    }

    /// The kept pictures painted (not only laid down) since this was last called.
    pub fn take_pictures_painted(&mut self) -> u32 {
        std::mem::take(&mut self.pictures_painted)
    }

    pub fn take_panel_counts(&mut self) -> (u32, u32, u32) {
        let out = (self.panels_redrawn, self.panels_kept, self.panels_partial);
        self.panels_redrawn = 0;
        self.panels_kept = 0;
        self.panels_partial = 0;
        out
    }

    /// The layouts built since this was last called.
    pub fn take_layouts(&mut self) -> u32 {
        std::mem::take(&mut self.layouts)
    }

    /// Forgets what a panel's texture holds (it was recreated), so the next draw fills it.
    pub fn forget_panel(&mut self, panel: EntityId) {
        self.panel_drawn.remove(&panel.0);
        self.panel_quads.remove(&panel.0);
    }

    /// What quads would draw: their bytes, their batches' textures and clips, the kept pictures
    /// among them, and the target's size. Two frames with the same signature draw the same
    /// picture.
    fn signature_of(res: &Resources, w: u32, h: u32, quads: &[Quad], batches: &[Batch], kept: &[KeptDraw]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        (w, h).hash(&mut hasher);
        bytemuck::cast_slice::<Quad, u8>(quads).hash(&mut hasher);
        for b in batches {
            (b.first, b.count, b.blend, b.texture).hash(&mut hasher);
            // A picture that finished loading keeps its place in the list but changes size.
            if let Source::Texture(t) = b.texture {
                res.texture(t).size.hash(&mut hasher);
            }
            b.mask.map(|t| (t, res.texture(t).size)).hash(&mut hasher);
            b.clip.map(|c| c.map(f32::to_bits)).hash(&mut hasher);
        }
        // The quad that lays a kept picture down says nothing of what is in the picture.
        for k in kept {
            (k.entity, k.size, k.signature).hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Draws the kept pictures of the layout just prepared that have changed since they were
    /// last drawn (or never were), each into its own texture in the target's `format`, and
    /// submits as it goes (they share the quad and uniform buffers with what follows). Returns
    /// the pictures drawn again, each with the part of it that was (`None`: all of it).
    fn draw_kept(
        &mut self,
        gpu: &Gpu,
        res: &Resources,
        format: wgpu::TextureFormat,
        timer: &GpuTimer,
        stage: &'static str,
    ) -> FxHashMap<EntityId, Option<[u32; 4]>> {
        let mut drawn = FxHashMap::default();
        let kept = self.kept.clone();
        for k in kept.iter() {
            if let Some(p) = self.pictures.get_mut(&k.entity) {
                p.used = web_time::Instant::now();
            }
            let fits = self.pictures.get(&k.entity).is_some_and(|p| p.size == k.size && p.format == format);
            if fits && self.pictures[&k.entity].signature == k.signature {
                continue;
            }
            let (w, h) = k.size;
            let (keys, changed) = quad_keys(&k.quads, &k.batches, w, h, &drawn);
            let part = if fits {
                self.kept_quads.get(&k.entity).and_then(|old| dirty_rect(old, &keys, &changed, w, h))
            } else {
                None
            };
            self.kept_quads.insert(k.entity, keys);
            drawn.insert(k.entity, part);
            self.pictures_painted += 1;
            if !fits {
                // One level: the picture is only ever laid down texel for pixel.
                let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("kept ui"),
                    size: wgpu::Extent3d { width: k.size.0, height: k.size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("kept ui"),
                    layout: &res.texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.kept_sampler),
                        },
                    ],
                });
                self.pictures.insert(
                    k.entity,
                    KeptPicture {
                        texture,
                        bind_group,
                        size: k.size,
                        format,
                        signature: 0,
                        auto: k.auto,
                        used: web_time::Instant::now(),
                    },
                );
            }
            // Only the part that changed, in strips, as a panel is (`draw_panel`).
            let texture = self.pictures[&k.entity].texture.clone();
            let rect = part.unwrap_or([0, 0, w, h]);
            self.draw_strips(gpu, res, &texture, format, rect, &k.quads, &k.batches, k.origin, timer, stage);
            if let Some(p) = self.pictures.get_mut(&k.entity) {
                p.signature = k.signature;
            }
        }
        drawn
    }

    /// Draws a world-space panel's UI into its own texture, cleared to transparent first, and
    /// submits at once (the quad and uniform buffers are shared with the screen UI, so each
    /// panel goes to the GPU before the next one rewrites them). Returns the parts drawn again
    /// (texture pixels: x, y, width, height; the whole panel is one part), or `None`, having
    /// drawn nothing, when the panel would come out exactly as its texture already is.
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
    ) -> Option<Vec<[u32; 4]>> {
        // Nothing the panel is laid out from has changed since its texture was drawn: leave it,
        // without laying it out to find that out.
        let key = self.ui_key(world, Some(panel), Layer::All, w as f32, h as f32);
        if self.panel_drawn.contains_key(&panel.0)
            && self.laid.get(&(Some(panel), Layer::All)).is_some_and(|l| l.key == key && self.fresh(l.built))
        {
            self.panels_kept += 1;
            return None;
        }
        let laying = web_time::Instant::now();
        self.prepare(gpu, res, world, Some(panel), Layer::All, w as f32, h as f32);
        let signature = Self::signature_of(res, w, h, &self.quads, &self.batches, &self.kept);
        self.panel_layout_ms += laying.elapsed().as_secs_f32() * 1000.0;
        if self.panel_drawn.get(&panel.0) == Some(&signature) {
            self.panels_kept += 1;
            return None;
        }
        let painting = web_time::Instant::now();
        self.panel_drawn.insert(panel.0, signature);
        self.panels_redrawn += 1;
        let drawn = self.paint_panel(gpu, res, panel, target, format, w, h, timer);
        self.panel_paint_ms += painting.elapsed().as_secs_f32() * 1000.0;
        drawn
    }

    /// Paints a panel laid out in `self.quads` into its texture (see [`UiPass::draw_panel`]).
    /// Returns the parts painted, as `draw_panel` does.
    #[allow(clippy::too_many_arguments)]
    fn paint_panel(
        &mut self,
        gpu: &Gpu,
        res: &mut Resources,
        panel: EntityId,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        timer: &GpuTimer,
    ) -> Option<Vec<[u32; 4]>> {
        // Only the kept parts that changed are painted again; the rest are laid down as they are.
        let repainted = self.draw_kept(gpu, res, format, timer, "panels");
        // Only the part of the panel that changed is drawn again, when it is a small part: a
        // whole panel's painted UI can take longer on a headset's GPU than a frame, the
        // compositor misses, and the whole view flickers (a row's hover in a settings sheet did).
        let (keys, changed) = quad_keys(&self.quads, &self.batches, w, h, &repainted);
        let dirty = self.panel_quads.get(&panel.0).and_then(|old| dirty_rects(old, &keys, &changed, w, h));
        self.panel_quads.insert(panel.0, keys);
        // The part drawn again (or all of it) goes to the GPU in strips, each its own short
        // submission: one long one can hold the GPU past the compositor's turn, and the headset
        // shows a torn frame across the whole view. Between strips the compositor gets in.
        if let Some(texture) = res.panel_target(panel.0).map(|t| t.texture().clone()) {
            if dirty.is_some() {
                self.panels_partial += 1;
            }
            let parts = dirty.unwrap_or_else(|| vec![[0, 0, w, h]]);
            let (quads, batches) = (std::mem::take(&mut self.quads), std::mem::take(&mut self.batches));
            for &rect in &parts {
                self.draw_strips(gpu, res, &texture, format, rect, &quads, &batches, [0.0, 0.0], timer, "panels");
            }
            (self.quads, self.batches) = (quads, batches);
            return Some(parts);
        }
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
        Some(vec![[0, 0, w, h]])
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
        // Pictures of elements that are no longer kept (or no longer there) are let go.
        let keeps = world.view::<UiKeep>();
        if keeps.stamp() != self.keep_stamp {
            self.keep_stamp = keeps.stamp();
            self.pictures.retain(|e, p| p.auto || keeps.contains(*e));
            let pictures = &self.pictures;
            self.kept_quads.retain(|e, _| pictures.contains_key(e));
        }
        // Fills kept by the renderer itself go once they haven't been laid down for a while.
        if self.pictures.values().any(|p| p.auto && p.used.elapsed() > AUTO_KEPT_FOR) {
            self.pictures.retain(|_, p| !p.auto || p.used.elapsed() <= AUTO_KEPT_FOR);
            let pictures = &self.pictures;
            self.kept_quads.retain(|e, _| pictures.contains_key(e));
        }
        let key = self.ui_key(world, panel, layer, fw, fh);
        if let Some(kept) = self.laid.get(&(panel, layer))
            && kept.key == key
            && self.fresh(kept.built)
        {
            // The same UI as last time: its quads, as they were.
            self.quads.clone_from(&kept.quads);
            self.batches.clone_from(&kept.batches);
            self.kept = kept.kept.clone();
            return;
        }
        self.build_fresh(gpu, res, world, panel, layer, fw, fh);
        // The key again: building can start the atlas over, which is part of it.
        let key = self.ui_key(world, panel, layer, fw, fh);
        let kept = Laid {
            key,
            built: web_time::Instant::now(),
            quads: self.quads.clone(),
            batches: self.batches.clone(),
            kept: self.kept.clone(),
        };
        self.laid.insert((panel, layer), kept);
        // Panels that are gone leave their layouts behind; don't let them pile up.
        if self.laid.len() > 256 {
            self.laid.retain(|_, l| l.built.elapsed() < LAID_FRESH);
        }
    }

    /// Whether a layout built at `built` can still be trusted (see [`LAID_FRESH`]).
    fn fresh(&self, built: web_time::Instant) -> bool {
        !self.watch_files || built.elapsed() < LAID_FRESH
    }

    /// What a layout depends on, folded into one number: the stamps of every UI component's
    /// storage (see `SparseSet::stamp`), the parts of buttons that are drawn, the target's size
    /// and the glyph atlas's epoch. Two frames with the same key lay out the same.
    fn ui_key(&mut self, world: &World, panel: Option<EntityId>, layer: Layer, fw: f32, fh: f32) -> u64 {
        use std::hash::{Hash, Hasher};
        use velay_core::{Parent, UiPin, UiScroll, UiSettings, UiStack};
        let mut h = rustc_hash::FxHasher::default();
        (panel, layer, fw.to_bits(), fh.to_bits(), self.atlas_epoch).hash(&mut h);
        world.view::<UiSettings>().stamp().hash(&mut h);
        world.view::<velay_core::Language>().stamp().hash(&mut h);
        // Of a panel's own `UiWorld` a layout takes only its size in pixels, which is `fw` and `fh`:
        // a face shaded anew each frame as it turns (`UiWorld::tint`) isn't laid out again.
        // A layout is made from its own elements only (a world-space panel's, or the screen's):
        // what changes in another panel (a digit on one face of a cube, a clock ticking beside
        // it) leaves it as it was.
        let (texts, panels, images) = (world.view::<UiText>(), world.view::<UiPanel>(), world.view::<UiImage>());
        let (scrolls, stacks, parents) = (world.view::<UiScroll>(), world.view::<UiStack>(), world.view::<Parent>());
        let (keeps, buttons) = (world.view::<UiKeep>(), world.view::<UiButton>());
        for &e in self.ui_members(world).get(&panel).map_or(&[][..], Vec::as_slice) {
            e.hash(&mut h);
            (texts.stamp_of(e), panels.stamp_of(e), images.stamp_of(e), scrolls.stamp_of(e)).hash(&mut h);
            (stacks.stamp_of(e), parents.stamp_of(e), keeps.stamp_of(e)).hash(&mut h);
            // Buttons are written every tick (hover and press); what is drawn of them is the
            // focus ring.
            if let Some(b) = buttons.get(e) {
                (b.focused, b.enabled, b.focus_width.to_bits(), b.focus_color.map(f32::to_bits)).hash(&mut h);
            }
        }
        if panel.is_none() {
            // Pinned elements follow the world: the camera and what they're pinned to.
            let pins = world.view::<UiPin>();
            pins.stamp().hash(&mut h);
            if !pins.is_empty() {
                (world.view::<velay_core::Transform>().stamp(), world.view::<velay_core::Camera>().stamp())
                    .hash(&mut h);
            }
        }
        h.finish()
    }

    /// Every world-space panel's UI entities (those whose nearest `UiWorld` ancestor it is), and
    /// the screen's (those with none) under `None`, in id order: found again only when an
    /// entity gains or loses UI, or something moves. The UI storages' own stamps move with
    /// every edit (buttons are written every tick), so the check is on which entities they hold.
    fn ui_members(&mut self, world: &World) -> &Members {
        use std::hash::{Hash, Hasher};
        use velay_core::{Parent, UiScroll, UiStack, UiWorld};
        let mut h = rustc_hash::FxHasher::default();
        world.view::<UiText>().entities().hash(&mut h);
        world.view::<UiPanel>().entities().hash(&mut h);
        world.view::<UiImage>().entities().hash(&mut h);
        world.view::<UiScroll>().entities().hash(&mut h);
        world.view::<UiStack>().entities().hash(&mut h);
        world.view::<UiKeep>().entities().hash(&mut h);
        world.view::<UiButton>().entities().hash(&mut h);
        world.view::<UiWorld>().entities().hash(&mut h);
        world.view::<Parent>().stamp().hash(&mut h);
        let key = h.finish();
        if self.members.as_ref().is_none_or(|m| m.0 != key) {
            let mut ids: Vec<EntityId> = world
                .view::<UiText>()
                .entities()
                .iter()
                .chain(world.view::<UiPanel>().entities())
                .chain(world.view::<UiImage>().entities())
                .chain(world.view::<UiScroll>().entities())
                .chain(world.view::<UiStack>().entities())
                .chain(world.view::<UiKeep>().entities())
                .chain(world.view::<UiButton>().entities())
                .copied()
                .collect();
            ids.sort_unstable();
            ids.dedup();
            let mut members = Members::default();
            for e in ids {
                members.entry(velay_ui::panel_of(world, e)).or_default().push(e);
            }
            self.members = Some((key, members));
        }
        &self.members.as_ref().unwrap().1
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
        self.layouts += 1;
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

    /// Draws `rect` (pixels) of a target in strips, each its own short submission: one long one
    /// can hold the GPU past the compositor's turn, and the headset shows a torn frame across
    /// the whole view. Between strips the compositor gets in.
    #[allow(clippy::too_many_arguments)]
    fn draw_strips(
        &mut self,
        gpu: &Gpu,
        res: &Resources,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        rect: [u32; 4],
        quads: &[Quad],
        batches: &[Batch],
        origin: [f32; 2],
        timer: &GpuTimer,
        stage: &'static str,
    ) {
        let [x, y, pw, ph] = rect;
        let rows = (STRIP_PIXELS / pw.max(1)).clamp(16, ph.max(16));
        let mut top = y;
        while top < y + ph {
            let tall = rows.min(y + ph - top);
            self.draw_part(gpu, res, texture, format, [x, top, pw, tall], quads, batches, origin, timer, stage);
            top += tall;
        }
    }

    /// Draws `rect` (pixels) of a target on its own, from nothing, then copies it into the
    /// target texture's level 0: every quad over it is drawn there again in order, so it comes
    /// out exactly as the whole target drawn again would (the painted fills read their noise at
    /// the panel's pixels, through `origin`, the target's corner on the panel).
    #[allow(clippy::too_many_arguments)]
    fn draw_part(
        &mut self,
        gpu: &Gpu,
        res: &Resources,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        rect: [u32; 4],
        quads: &[Quad],
        batches: &[Batch],
        origin: [f32; 2],
        timer: &GpuTimer,
        stage: &'static str,
    ) {
        let [x, y, pw, ph] = rect;
        // Exactly the part's size (to the next 16 pixels): a panel-wide ground behind the part is
        // painted over the whole scratch, so a larger one would cost what the part saves.
        let (sw, sh) = (pw.div_ceil(16) * 16, ph.div_ceil(16) * 16);
        let fits = self.scratch.as_ref().is_some_and(|(t, _, size)| *size == (sw, sh) && t.format() == format);
        if !fits {
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ui part"),
                size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            self.scratch = Some((tex, view, (sw, sh)));
        }
        let (scratch, view, (sw, sh)) = self.scratch.clone().expect("made above");
        let (ox, oy) = (x as f32, y as f32);
        let mut quads = quads.to_vec();
        for q in &mut quads {
            q.rect[0] -= ox;
            q.rect[1] -= oy;
            if q.turn[2] != 0.0 {
                q.turn[0] -= ox;
                q.turn[1] -= oy;
            }
        }
        let mut batches = batches.to_vec();
        for b in &mut batches {
            if let Some(c) = &mut b.clip {
                c[0] -= ox;
                c[1] -= oy;
            }
        }
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui part") });
        let origin = [origin[0] + ox, origin[1] + oy];
        self.paint(gpu, res, &mut enc, &view, format, sw, sh, timer, stage, &quads, &batches, origin, true, None);
        enc.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &scratch,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([enc.finish()]);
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
        let (quads, batches) = (std::mem::take(&mut self.quads), std::mem::take(&mut self.batches));
        self.paint(gpu, res, enc, target, format, w, h, timer, stage, &quads, &batches, [0.0; 2], false, None);
        (self.quads, self.batches) = (quads, batches);
    }

    /// Draws `quads` into `target`, over what it holds or (`clear`) over nothing. `origin` is
    /// where the target's corner sits in what it is part of (a kept picture's; else zero).
    /// `behind` is what liquid panels show behind them, when it can be read.
    #[allow(clippy::too_many_arguments)]
    fn paint(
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
        quads: &[Quad],
        batches: &[Batch],
        origin: [f32; 2],
        clear: bool,
        behind: Option<&wgpu::BindGroup>,
    ) {
        let (fw, fh) = (w as f32, h as f32);
        if quads.is_empty() {
            return;
        }
        let device = &gpu.device;
        let bytes = std::mem::size_of_val(quads) as u64;
        if bytes > self.capacity {
            self.capacity = bytes.next_power_of_two();
            self.buffer = Self::make_buffer(device, self.capacity);
        }
        gpu.queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(quads));
        let u = Uniform {
            screen: [fw, fh],
            encode_srgb: if format.is_srgb() { 0.0 } else { 1.0 },
            atlas_size: ATLAS as f32,
            origin,
            lens: behind.is_some() as u8 as f32,
            _pad: 0.0,
        };
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let mut pipelines: FxHashMap<Blend, wgpu::RenderPipeline> = FxHashMap::default();
        for b in batches {
            if let std::collections::hash_map::Entry::Vacant(slot) = pipelines.entry(b.blend) {
                slot.insert(self.pipeline(device, format, b.blend));
            }
        }
        let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.pass(stage),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        let mut bound: Option<Blend> = None;
        for b in batches {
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
            let bg = match b.texture {
                Source::Atlas => &self.atlas.bind_group,
                Source::Texture(id) => &res.texture(id).bind_group,
                Source::Pixel(id) => &res.texture(id).pixel_bind_group,
                // A picture that was let go since the layout was built: nothing to lay down.
                Source::Kept(e) => match self.pictures.get(&e) {
                    Some(p) => &p.bind_group,
                    None => continue,
                },
                Source::Lens => match behind {
                    Some(bg) => bg,
                    None => continue,
                },
            };
            if bound != Some(b.blend) {
                pass.set_pipeline(&pipelines[&b.blend]);
                bound = Some(b.blend);
            }
            pass.set_scissor_rect(x, y, sw, sh);
            pass.set_bind_group(1, bg, &[]);
            // Every draw needs a mask bound; one that has none is given what liquid panels show
            // behind them, or the atlas, which it ignores.
            let mask = b.mask.map_or(behind.unwrap_or(&self.atlas.bind_group), |id| &res.texture(id).bind_group);
            pass.set_bind_group(2, mask, &[]);
            pass.draw(0..4, b.first..b.first + b.count);
        }
    }
}

impl Lens {
    fn new(device: &wgpu::Device, res: &Resources, format: wgpu::TextureFormat, w: u32, h: u32) -> Lens {
        let count = (w.max(h).max(1).ilog2() + 1).min(LENS_LEVELS);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui lens"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui lens"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let bind = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ui lens"),
                layout: &res.texture_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            })
        };
        let levels: Vec<_> = (0..count)
            .map(|l| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let from = levels[..count as usize - 1].iter().map(&bind).collect();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ui lens"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mip.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui lens"),
            bind_group_layouts: &[Some(&res.texture_layout)],
            immediate_size: 0,
        });
        let halve = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui lens"),
            layout: Some(&layout),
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
                entry_point: Some("fs_main"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        });
        let bind_group = bind(&texture.create_view(&Default::default()));
        Lens { size: (w, h), format, levels, halve, from, bind_group }
    }

    /// Fills each smaller level from the one above it.
    fn soften(&self, enc: &mut wgpu::CommandEncoder) {
        for (from, to) in self.from.iter().zip(&self.levels[1..]) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui lens"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: to,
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
            pass.set_pipeline(&self.halve);
            pass.set_bind_group(0, from, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// Pixels added round each quad's reach when finding what a change touches: filtering and a
/// glyph's antialiased edge reach a little past its box.
const PART_MARGIN: f32 = 4.0;
/// A change touching more than this share of a panel draws the whole panel again.
const PART_MOST: f32 = 0.6;
/// About how many pixels one strip of a panel draws in one submission: a quarter of a
/// megapixel of painted UI is about a millisecond on a Quest 3's GPU.
const STRIP_PIXELS: u32 = 250_000;

/// The overlap of two `[x, y, w, h]` rectangles (zero-sized when they don't meet).
fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let (x0, y0) = (a[0].max(b[0]), a[1].max(b[1]));
    let (x1, y1) = ((a[0] + a[2]).min(b[0] + b[2]), (a[1] + a[3]).min(b[1] + b[3]));
    [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]
}

/// A quad's hash of what decides its pixels, with the pixels it may touch ([`quad_keys`]).
type QuadKey = (u64, [f32; 4]);

/// Each quad about to be drawn: a hash of everything that decides its pixels (its bytes, its
/// batch's texture, mask, blend and clip), with the pixels it may touch. A quad that can't be
/// bounded simply (a turned one) touches the whole target. A quad laying down a kept picture
/// drawn again this frame (`drawn`) keeps its key, and where the picture changed (all of it,
/// or the part drawn again) comes back on its own, to draw again this time only.
fn quad_keys(
    quads: &[Quad],
    batches: &[Batch],
    w: u32,
    h: u32,
    drawn: &FxHashMap<EntityId, Option<[u32; 4]>>,
) -> (Vec<QuadKey>, Vec<[f32; 4]>) {
    use std::hash::{Hash, Hasher};
    let mut keys = Vec::with_capacity(quads.len());
    let mut changed = Vec::new();
    let whole = [0.0, 0.0, w as f32, h as f32];
    let clipped = |r: [f32; 4], clip: Option<[f32; 4]>| match clip {
        Some(c) => intersect(r, c),
        None => r,
    };
    for b in batches {
        for q in &quads[b.first as usize..(b.first + b.count) as usize] {
            let mut hasher = rustc_hash::FxHasher::default();
            bytemuck::bytes_of(q).hash(&mut hasher);
            (b.blend, b.texture, b.mask, b.clip.map(|c| c.map(f32::to_bits))).hash(&mut hasher);
            // The quad's own key stays as it was, so laying the picture down again never redraws
            // the whole target; only what changed in it is drawn again (`changed`).
            if let Source::Kept(e) = b.texture
                && let Some(part) = drawn.get(&e)
            {
                let r = match part {
                    // Laid down texel for pixel: the part lands at the quad's corner plus its own.
                    Some([px, py, pw, ph]) if q.turn[2] == 0.0 => {
                        let m = PART_MARGIN;
                        let r = [
                            q.rect[0] + *px as f32 - m,
                            q.rect[1] + *py as f32 - m,
                            *pw as f32 + 2.0 * m,
                            *ph as f32 + 2.0 * m,
                        ];
                        clipped(r, b.clip)
                    }
                    _ if q.turn[2] != 0.0 => whole,
                    _ => {
                        let m = PART_MARGIN;
                        clipped([q.rect[0] - m, q.rect[1] - m, q.rect[2] + 2.0 * m, q.rect[3] + 2.0 * m], b.clip)
                    }
                };
                changed.push(r);
            }
            let reach = if q.turn[2] != 0.0 {
                whole
            } else {
                // A wavering edge, a soft shadow's blur, and a little more for filtering.
                let waver = if q.params[0] == MODE_LIQUID { 0.0 } else { q.extra[0].abs() };
                let m = waver + q.params[3].abs() * 2.0 + PART_MARGIN;
                clipped([q.rect[0] - m, q.rect[1] - m, q.rect[2] + 2.0 * m, q.rect[3] + 2.0 * m], b.clip)
            };
            keys.push((hasher.finish(), reach));
        }
    }
    (keys, changed)
}

/// The part of a `w` x `h` panel to draw again, whole pixels `[x, y, w, h]`, from the quads it
/// was last drawn from (`old`) and the ones it is drawn from now: round every quad that is new
/// or gone, and every part of a picture in it drawn again (`changed`). `None` draws the whole panel: nothing to compare, nothing changed that a part
/// covers, or most of it changed.
fn dirty_rect(
    old: &[(u64, [f32; 4])],
    new: &[(u64, [f32; 4])],
    changed: &[[f32; 4]],
    w: u32,
    h: u32,
) -> Option<[u32; 4]> {
    let mut bounds: Option<[f32; 4]> = None;
    for r in changed_rects(old, new, changed) {
        bounds = Some(match bounds {
            None => r,
            Some(b) => [b[0].min(r[0]), b[1].min(r[1]), b[2].max(r[2]), b[3].max(r[3])],
        });
    }
    let [x0, y0, x1, y1] = bounds?;
    let [x0, y0, pw, ph] = to_pixels([x0, y0, x1, y1], w, h)?;
    ((pw as f32 * ph as f32) <= PART_MOST * w as f32 * h as f32).then_some([x0, y0, pw, ph])
}

/// Most separate parts a panel is drawn again in; past it they're drawn as one.
const PARTS_MOST: usize = 8;

/// The parts of a panel to draw again (pixels: x, y, width, height): the changed quads' boxes,
/// those that touch or nearly touch merged, so two small changes far apart (a tool's state at the
/// top of a column, a key's count at its foot) are two small parts, not the box round both,
/// which was most of the panel and drew it all again. `None` when they cover more than
/// [`PART_MOST`] of it: then the whole panel is drawn.
fn dirty_rects(
    old: &[(u64, [f32; 4])],
    new: &[(u64, [f32; 4])],
    changed: &[[f32; 4]],
    w: u32,
    h: u32,
) -> Option<Vec<[u32; 4]>> {
    // Corners (x0, y0, x1, y1), each grown by a gap so near neighbours merge.
    const GAP: f32 = 16.0;
    let mut parts: Vec<[f32; 4]> = Vec::new();
    for r in changed_rects(old, new, changed) {
        let mut r = r;
        // Merge until nothing it overlaps is left (a merge can reach another part).
        while let Some(i) =
            parts.iter().position(|p| p[0] - GAP < r[2] && r[0] - GAP < p[2] && p[1] - GAP < r[3] && r[1] - GAP < p[3])
        {
            let p = parts.swap_remove(i);
            r = [r[0].min(p[0]), r[1].min(p[1]), r[2].max(p[2]), r[3].max(p[3])];
        }
        parts.push(r);
    }
    if parts.is_empty() {
        return None;
    }
    if parts.len() > PARTS_MOST {
        let b = parts.iter().fold(parts[0], |b, r| [b[0].min(r[0]), b[1].min(r[1]), b[2].max(r[2]), b[3].max(r[3])]);
        parts = vec![b];
    }
    let pixels: Vec<[u32; 4]> = parts.into_iter().filter_map(|p| to_pixels(p, w, h)).collect();
    let area: f32 = pixels.iter().map(|p| p[2] as f32 * p[3] as f32).sum();
    (!pixels.is_empty() && area <= PART_MOST * w as f32 * h as f32).then_some(pixels)
}

/// Corners (x0, y0, x1, y1) as whole pixels inside a `w` x `h` texture: x, y, width, height.
fn to_pixels([x0, y0, x1, y1]: [f32; 4], w: u32, h: u32) -> Option<[u32; 4]> {
    let (x0, y0) = (x0.floor().max(0.0) as u32, y0.floor().max(0.0) as u32);
    let (x1, y1) = ((x1.ceil().max(0.0) as u32).min(w), (y1.ceil().max(0.0) as u32).min(h));
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
}

/// The boxes (corners: x0, y0, x1, y1) of the quads that differ between `old` and `new`, and of
/// the `changed` ones (kept pictures painted again).
fn changed_rects(old: &[(u64, [f32; 4])], new: &[(u64, [f32; 4])], changed: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut left: FxHashMap<u64, u32> = FxHashMap::default();
    for (k, _) in old {
        *left.entry(*k).or_default() += 1;
    }
    let mut out: Vec<[f32; 4]> = Vec::new();
    let mut grow = |r: [f32; 4]| {
        if r[2] <= 0.0 || r[3] <= 0.0 {
            return;
        }
        out.push([r[0], r[1], r[0] + r[2], r[1] + r[3]]);
    };
    let mut matched: FxHashMap<u64, u32> = FxHashMap::default();
    for (k, r) in new {
        match left.get_mut(k) {
            Some(n) if *n > 0 => {
                *n -= 1;
                *matched.entry(*k).or_default() += 1;
            }
            _ => grow(*r),
        }
    }
    for (k, r) in old {
        let m = matched.entry(*k).or_default();
        if *m > 0 {
            *m -= 1;
        } else {
            grow(*r);
        }
    }
    for r in changed {
        grow(*r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::darkened;

    #[test]
    fn stem_darkening_deepens_only_the_edges() {
        for c in [0.0, 0.25, 0.5, 1.0] {
            assert_eq!(darkened(c, 0.0), c, "weight 0 draws the font as it is");
        }
        assert_eq!(darkened(0.0, 1.0), 0.0);
        assert_eq!(darkened(1.0, 1.0), 1.0);
        assert!((darkened(0.5, 1.0) - 0.9).abs() < 0.01);
        assert!(darkened(0.5, 0.5) > 0.5 && darkened(0.5, 0.5) < darkened(0.5, 1.0));
    }
}
