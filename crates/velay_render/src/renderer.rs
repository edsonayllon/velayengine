use crate::cast::{CastPass, CastView};
use crate::fields::{Fields, Sun};
use crate::hits::{HitBook, HitPart, Traced};
use crate::ibl::{EnvCube, SkyColors, SkyKey};
use crate::lod::LodView;
use crate::masks::LightMasks;
use crate::mirrors::{GpuMirror, MAX_MIRRORS};
use crate::motion::{Asked, Motion};
use crate::post::{PostFx, PostParams};
use crate::resources::{FLAT_NORMAL, GpuModel, Maps, Resources, SkinVertex, Vertex, WHITE};
use crate::rt::{Blockers, SceneTlas, TraceParams, TracePass};
use crate::shadow::{self, CASCADES, Cascades, LAMP_FACES, LAMP_LAYERS, LAMP_SIZE, LampCaster, LampFace, SHADOW_SIZE};
use crate::sky_image::{Sky, SkyMap};
use crate::splat::Splats;
use crate::ui::UiPass;
use crate::weather::WeatherUniform;
use crate::{Gpu, View};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use rustc_hash::FxHashMap;
use std::hash::Hasher as _;
use std::sync::OnceLock;
use velay_core::mesh::MeshData;
use velay_core::{
    EntityId, Environment, FigureLight, Light, LightKind, LightProbes, LightUnit, MeshGeometry, MeshRenderer,
    MeshSource, MorphWeights, Parent, PatternSpace, Pose, Reflection, Shown, Splat, Sway, Time, ToneCurve, Transform,
    World, global_transforms, storage::SparseSet,
};

mod crowd;
mod ids;
#[cfg_attr(target_arch = "wasm32", path = "renderer/warm_web.rs")]
mod warm;
pub use ids::{IdBuffer, PixelStats};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// How wide (in pixels) the lens must spread a point before that point is shaded the cheap way
/// (`FrameUniform::lens`): a disc this wide averages away a filtered shadow edge and the sky's
/// reflection. On an iPhone 17 Pro the garden behind the stone, most of it past this, was two
/// thirds of the main pass (2026-12-19).
const SOFT_SHADING_PX: f32 = 6.0;
/// Samples a pixel for smoothing edges, unless the world's `Environment::edge_samples` says
/// otherwise.
const DEFAULT_SAMPLES: u32 = 4;
///
/// An instance's lights are a bit mask carried as a whole number in an `f32`, which is exact only up
/// to 24 bits: more lights than that need another channel. Matches `MAX_LIGHTS` in scene.wgsl.
const MAX_LIGHTS: usize = 24;
/// How far off its facing a glowing rectangle's shadow map reaches; past it, it is unshadowed.
const RECT_SHADOW_DEG: f32 = 75.0;
/// Figures lit by their own [`FigureLight`] in one frame; more are drawn without it.
const MAX_FIGURES: usize = 8;
/// Draw lists: the camera, one per shadow cascade, the mirrored view, the mirror surface, and
/// the shadow catchers, then one per lamp shadow map.
const PASSES: usize = LAMP_PASS + LAMP_LAYERS;
/// The draw list of the first lamp shadow map (`Scratch::lamp_faces`).
const LAMP_PASS: usize = 4 + CASCADES;
/// The draw list of the mirrored (planar reflection) view.
const REFLECT_PASS: usize = 1 + CASCADES;
/// The draw list of the reflecting surface itself, drawn again over the main pass.
const WATER_PASS: usize = 2 + CASCADES;
/// The draw list of shadow-catcher surfaces (`Material::shadow_catcher`), drawn after splats.
const CATCHER_PASS: usize = 3 + CASCADES;
/// Uniform buffer offsets must be 256-byte aligned for dynamic offsets.
const CASCADE_STRIDE: u64 = 256;
/// Below this many instances, culling on one thread beats spawning workers.
const PARALLEL_CULL: usize = 16_384;
/// How far off, in metres, a roof still keeps rain and snow from what is under it: in a fine map, and
/// past that in a coarse one.
const SHELTER_REACH: [f32; 2] = [40.0, 320.0];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct GpuLight {
    pos_range: [f32; 4],
    color_intensity: [f32; 4],
    dir_cos: [f32; 4],
    kind: [f32; 4],
    /// xyz the light's own right, w half a rectangle's width
    right: [f32; 4],
    /// x half a rectangle's height, y what is added to the squared distance (1 on the engine's own
    /// scale, next to nothing in real units), z its profile's layer of the light masks + 1, w its
    /// cookie's
    shape: [f32; 4],
}

/// One figure's key and rim, already turned to face this view.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct GpuFigure {
    /// xyz direction toward the key, w intensity
    key_dir: [f32; 4],
    /// rgb key colour, w how much ambient reaches the figure
    key_color: [f32; 4],
    /// xyz direction toward the rim, w intensity
    rim_dir: [f32; 4],
    rim_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cascade_vp: [[[f32; 4]; 4]; CASCADES],
    cascade_splits: [f32; 4],
    cascade_texel: [f32; 4],
    camera_pos: [f32; 4],
    camera_fwd: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    ground: [f32; 4],
    fog_color: [f32; 4],
    /// rgb ambient colour, w how much the sky still contributes (1 = ambient is the sky)
    ambient: [f32; 4],
    /// rgb mid-sky band colour, w the band's elevation
    sky_band: [f32; 4],
    /// x 1 if there is a band, y sun disc size
    sky_params: [f32; 4],
    /// Fragments on the negative side of this plane (xyz normal, w offset) are discarded: the
    /// mirrored view keeps only what is above the mirror. Zero = no clipping.
    clip_plane: [f32; 4],
    /// x reflection strength, y ripple, z seconds (for the ripple), w 1 if this is the mirrored view
    water: [f32; 4],
    /// xy target size in pixels, z 1 if traced light is read from the trace pass's texture
    viewport: [f32; 4],
    /// Traced light: x 1 if the sun's shadow is traced, y tangent of the sun's angular radius,
    /// z occlusion strength (0 = off), w occlusion reach in metres
    rt: [f32; 4],
    /// x light count, y shadow map size, z shadow rays, w occlusion rays
    counts: [u32; 4],
    /// x: the view depth past which the lens blurs a point at least `SOFT_SHADING_PX` wide, so
    /// a surface there is shaded the cheap way (0: no lens, shade everything fully).
    /// y: 1 / the side of a cell of lamps, in metres (crowd.rs; 0: there are none)
    /// z: how much of the light from all round is what rays gathered, w: 1 if they saw to the lamps
    /// too (cast.rs)
    lens: [f32; 4],
    lights: [GpuLight; MAX_LIGHTS],
    figures: [GpuFigure; MAX_FIGURES],
    /// xyz the first light probe's place, w how strong the baked light is (0 = none)
    probe_min: [f32; 4],
    /// xyz the box the probes stand in, w metres between them
    probe_size: [f32; 4],
    /// x the height the fog lies up to, y the metres it thins over (0 = even fog)
    mist: [f32; 4],
    /// A sky that is a picture (sky_image.rs): x 1 one of the atmosphere's (0 none, 2 a photograph),
    /// y how far it is turned, z how bright the stars are, w how strongly distance fades into it
    sky_image: [f32; 4],
    /// Its light on a surface facing each way (`SkyImage::sh`)
    sky_sh: [[f32; 4]; 9],
    /// The sun's cookie: x its layer of the light masks + 1 (0 = none), y metres a repeat, zw how
    /// far it has drifted
    sun_cookie: [f32; 4],
    /// Each lamp shadow map's view and projection.
    lamp_vp: [[[f32; 4]; 4]; LAMP_LAYERS],
    /// x how many baked reflections there are, y the first instance of the planar mirror's own
    /// mesh and z how many it has
    mirror_count: [u32; 4],
    mirrors: [GpuMirror; MAX_MIRRORS],
    weather: WeatherUniform,
    /// The sun's shadow in squares (pages.rs): from the world to their plane; x metres a pixel covers a metre off, y at
    /// any distance, z levels coarser than that asks for, w how far from the eye it goes
    pages_vp: [[f32; 4]; 4],
    pages: [f32; 4],
    /// Large pictures (`Mosaics::look`)
    mosaic: [f32; 4],
}

/// One drawn instance of one model part. 160 bytes: the normal matrix is derived in the shader.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceData {
    rows: [[f32; 4]; 3],
    base_color: [f32; 4],
    emissive_metallic: [f32; 4],
    /// roughness, unlit, first joint matrix, alpha cutoff
    params: [f32; 4],
    /// x subsurface (0..1), y figure light slot + 1 (0 = none), z normal-map strength, w the
    /// entity id's low 32 bits as raw bits (read only by the ID pass; see `ids::entity_bits`)
    figure: [f32; 4],
    /// `Material::veins`: rgb colour, a strength (0 = none)
    veins: [f32; 4],
    /// x the veins' spacing in metres, y how much of the surface is left out (1 - opacity), z the
    /// point and spot lights that reach this instance, one bit a light (a whole number), w a
    /// whole number: 1 when the veins are drawn as patches (`Veins::patches`), plus twice the
    /// index in `joints` of the matrix from the world into the pattern's space (`PatternSpace`;
    /// 0 is the world's own)
    veins_shape: [f32; 4],
    /// The wind on it (`Sway`): xy the furthest lean along x and z (0 = none), z the wind's clock,
    /// w two half floats: 1 / the height the lean builds over, and how much leaves tremble. Below 0
    /// something treads on it, and x and y are each two half floats: the lean and the push
    wind: [f32; 4],
}

/// What the last frame drew.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct FrameStats {
    /// Draw calls in the camera pass.
    pub draw_calls: u32,
    /// Instances drawn by the camera pass (after culling).
    pub instances: u32,
    pub triangles: u64,
    /// Renderers whose mesh asset is missing or failed to load (see [`Renderer::asset_errors`]).
    pub missing_meshes: u32,
    /// Instances skipped by frustum culling in the camera pass.
    pub culled: u32,
    /// Of `instances`, those the GPU then found to stand behind others and didn't draw
    /// (`Environment::hide_covered`): in a window the last count to come back, a frame or two old.
    pub hidden: u32,
    /// Point, spot and rectangle lights left out because the world has more than a frame can hold
    /// (1024). The ones that matter most to the view are kept: strong, near, and reaching into the
    /// picture. Only the first 24 of them may cast shadows.
    pub lights_skipped: u32,
    /// Of `draw_calls`, those through the shader that can leave pixels out (cut-outs, stippled
    /// opacity, world-space UI panels): a tile-based GPU can't skip what is hidden behind them.
    pub cut_draw_calls: u32,
    /// Draw calls across all shadow cascades.
    pub shadow_draw_calls: u32,
    /// Shadow map layers drawn (a stereo frame draws them once, for the first eye; a layer whose
    /// casters and fit haven't changed since it was last drawn is kept and not counted).
    pub shadow_passes: u32,
    /// Shadow maps of point and spot lights drawn, counted the same way.
    pub lamp_shadow_passes: u32,
    /// Draw calls in the mirrored (planar reflection) view.
    pub mirror_draw_calls: u32,
    /// The scene was the one kept from the frames before (see [`Renderer::set_still_frames`]):
    /// nothing up to the lens was drawn, only what lies over it.
    pub still: bool,
    /// Only the water's clock moved since the last frame, and the scene under the water was the
    /// one kept from the frames before: the reflection, the meshes and the sky weren't drawn,
    /// only the water's own pixels and what lies over the scene.
    pub calm: bool,
    /// Nothing the scene is drawn from changed since the last frame except the clock that
    /// ripples water: the camera, the meshes, lights and environment are as they were. A host
    /// can show such a frame less often without anything looking slower (see the player's
    /// resting rate); a still frame is always settled.
    pub settled: bool,
    /// The whole picture is the last frame's: the scene was still, no particles were drawn, no
    /// sprites, and the screen UI was the same to the quad. A host can show such a frame very
    /// rarely (the player's still rate).
    pub unchanged: bool,
    /// As `unchanged`, but for the screen UI, which may have changed: a clock's next second, a
    /// label. A host tells a UI that ticks now and then from one that is animating by how often
    /// this holds and `unchanged` doesn't.
    pub scene_unchanged: bool,
    /// Meshes in the ray-traced scene this frame (0 when nothing is traced: the world doesn't
    /// ask for it, or the device has no ray queries).
    pub traced_instances: u32,
    /// Things whose shadows or dimness distance fields found this frame (`RayTracing::fields`).
    pub field_instances: u32,
    /// Of `instances`, those drawn by clusters (`Environment::fine_models`).
    pub fine_instances: u32,
    /// Squares of the sun's shadow drawn this frame, and those wanted that wait for another
    /// (`Environment::sharp_shadows`).
    pub shadow_squares: u32,
    pub shadow_squares_waiting: u32,
    /// Squares held of pictures cut by `picture.cut`, and those wanted that aren't in yet.
    pub mosaic_squares: u32,
    pub mosaic_squares_waiting: u32,
    /// Gaussian splats drawn (in front of the camera, across all clouds).
    pub splats: u32,
    /// Particle cards drawn (every slot of every visible `ParticleEmitter`), and one for each `Trail`'s ribbon.
    pub particles: u32,
    /// Quads and draw calls of the screen UI (panels, pictures, glyphs).
    pub ui_quads: u32,
    pub ui_draw_calls: u32,
    /// World-space UI panels whose textures were drawn again this frame, and those left as they
    /// were because nothing in them changed.
    pub panels_redrawn: u32,
    pub panels_kept: u32,
    /// Of `panels_redrawn`, those drawn again only in the part that changed (a hovered row),
    /// not whole.
    pub panels_partial: u32,
    /// Memory the pictures of materials take, in megabytes (those from files), and how many of them are
    /// still wanted finer than they are held (`Environment::texture_memory_mb`).
    pub textures_mb: f32,
    pub textures_waiting: u32,
    /// Kept UI pictures painted this frame rather than only laid down: `UiKeep` elements, and
    /// the costly fills (stone, grain...) the renderer keeps by itself, each painted when it
    /// first shows and again only when it changes. 0 on a frame where the UI holds still.
    pub ui_pictures_painted: u32,
    /// CPU time spent laying out and drawing world-space panels this frame, in milliseconds
    /// (part of `cpu_ms`).
    pub panel_ms: f32,
    /// Of `panel_ms`: laying panels out (all looked at, drawn or not), painting the ones that
    /// changed, and making their smaller levels.
    pub panel_layout_ms: f32,
    pub panel_paint_ms: f32,
    pub panel_mips_ms: f32,
    /// The panel drawn again that took longest this frame: which, its CPU milliseconds, and the
    /// part of it drawn (texture pixels: x, y, width, height).
    #[serde(skip)]
    pub slowest_panel: Option<(EntityId, f32, [u32; 4])>,
    /// UI layouts built this frame (world-space panels and the screen's layers); the rest were
    /// kept from earlier frames.
    pub ui_layouts: u32,
    /// CPU time spent in [`Renderer::render`] (gather, cull, upload, encode), in milliseconds.
    pub cpu_ms: f32,
    /// Scene pipelines made this frame: the first frame a combination of shader variant,
    /// samples and target is drawn builds it, inside the frame, with the rest of its family (a
    /// few ms on a phone; far longer the first time the device ever compiles them).
    pub pipelines_built: u32,
    /// CPU time the frame waited for them, in milliseconds.
    pub pipelines_ms: f32,
    /// GPU time of a frame, first pass start to last pass end, in milliseconds (the stages are in
    /// [`Renderer::gpu_times`]). After a capture it is that capture's frame; in a window it is
    /// the newest frame whose timestamps have come back, a frame or two behind. `None` when the
    /// device has no timestamp queries (see [`Renderer::gpu_timing`]) or the frame went untimed.
    pub gpu_ms: Option<f32>,
}

/// What the eyes of one stereo frame share.
struct StereoFrame {
    cover: shadow::Cover,
    /// Fitted by the first eye that finds a sun.
    cascades: Option<Cascades>,
    /// The first eye has drawn the shadow maps and world-space panels.
    drawn: bool,
}

/// All draws of one model part with one set of material maps: the unit of batching.
struct Bucket {
    model: u32,
    part: u16,
    /// Material set id ([`Resources::material_set`]).
    set: u32,
    skinned: bool,
    /// Its surfaces may leave pixels out (a stippled opacity, a cut-out texture): they are drawn
    /// with the shader that can discard. Everything else is drawn with the opaque variant, which
    /// lets the GPU skip what is hidden.
    cut: bool,
    /// Its material has a normal, occlusion/roughness/metal or emissive map: the others are
    /// drawn with the shader variant that reads none of them.
    maps: bool,
    /// Its materials have a finer make-up (`Material::surface`), which another variant shades.
    surface: bool,
    /// World-space UI panels: unlit, so the trace pass leaves them out and traces the surface
    /// behind them (a label lying on a face would otherwise take the face's light a hair's
    /// breadth above it, and show as a patch).
    panel: bool,
    /// Decals, blended over the surfaces under them, in this order after everything else. 0: not one.
    laid: u32,
    /// Its vertices have colours that count (`MeshData::colors`).
    tinted: bool,
    /// Those say where things lie on it, and don't colour it (`Surface::corners_place`).
    placed: bool,
    /// Light is baked onto it (`LightMap`), at places its vertices say where another's have colours.
    mapped: bool,
    /// Its surfaces are clear (`Surface::glass`), and drawn after the scene (glass.rs).
    glass: bool,
    /// It shows a picture that is held in squares (mosaic.rs).
    mosaic: bool,
    /// Indices into the frame's instance list.
    items: Vec<u32>,
}

impl Bucket {
    /// The part of `LeanKey::frame` that is the bucket's own.
    fn made(&self) -> u32 {
        (if self.surface { LeanKey::SURFACE } else { 0 })
            | (if self.glass { LeanKey::GLASS } else { 0 })
            | (if self.laid > 0 { LeanKey::LAID } else { 0 })
            | (if self.tinted { LeanKey::TINTED } else { 0 })
            | (if self.mapped { LeanKey::LIGHT_MAP } else { 0 })
            | (if self.mosaic { LeanKey::MOSAIC } else { 0 })
    }
}

/// The finer make-ups (`Material::surface`) met this frame, each packed once into three of the
/// matrices of `joints`.
#[derive(Default)]
struct Finer {
    met: Vec<(velay_core::Surface, u32, u32)>,
}

impl Finer {
    fn clear(&mut self) {
        self.met.clear();
    }

    /// Where `f` lies, packed now if it is new. Never 0.
    fn place(&mut self, joints: &mut Vec<[f32; 16]>, f: &velay_core::Surface, mosaic: u32) -> u32 {
        // The last few: things made alike are mostly drawn one after another.
        if let Some((_, _, at)) = self.met.iter().rev().take(32).find(|(m, large, _)| *large == mosaic && m == f) {
            return *at;
        }
        if joints.is_empty() {
            joints.push([0.0; 16]);
        }
        let at = joints.len() as u32;
        let cover = f.cover.clone().unwrap_or(velay_core::Cover { amount: 0.0, ..Default::default() });
        let wear = f.wear.clone().unwrap_or(velay_core::Wear { amount: 0.0, ..Default::default() });
        let relief = f.relief.clone().filter(|r| !r.map.is_empty());
        let (sin, cos) = f.grain_deg.to_radians().sin_cos();
        let unit = |v: f32| v.clamp(0.0, 1.0);
        let [c, w, g, sh, t] = [cover.color, wear.color, f.grime_color, f.sheen, f.translucent];
        joints.push([
            // (An eye is wet.)
            if f.eye.is_some() { 1.0 } else { unit(f.coat) },
            unit(f.coat_roughness),
            unit(f.film),
            f.film_nm.clamp(0.0, 5000.0),
            sh[0],
            sh[1],
            sh[2],
            f.sheen_roughness.clamp(0.07, 1.0),
            f.anisotropy.clamp(-0.95, 0.95),
            cos,
            sin,
            unit(f.wet),
            t[0],
            t[1],
            t[2],
            unit(f.puddles),
        ]);
        joints.push([
            c[0],
            c[1],
            c[2],
            unit(cover.amount),
            unit(cover.roughness),
            unit(cover.slope),
            cover.breadth.max(0.01),
            unit(f.grime),
            w[0],
            w[1],
            w[2],
            unit(wear.amount),
            unit(wear.metallic),
            unit(wear.roughness),
            f.triplanar.max(0.0),
            f.untile as u32 as f32,
        ]);
        let (tiles, bump, depth) = relief.map_or((0.0, 0.0, 0.0), |r| (r.tiles.max(1e-3), r.bump, r.depth));
        let mut last = [0.0; 16];
        let micro = unit(f.micro_shadow);
        last[..8].copy_from_slice(&[
            g[0],
            g[1],
            g[2],
            tiles,
            bump,
            depth.clamp(0.0, 0.3),
            cover.hollows.clamp(-1.0, 1.0),
            micro,
        ]);
        last[13] = if f.into_ground.is_finite() { f.into_ground.max(0.0) } else { 0.0 };
        last[14] = f.corners_place as u32 as f32;
        last[15] = mosaic as f32;
        last[12] = f.eye.is_some() as u32 as f32;
        if let Some(g) = &f.glass {
            last[8..12].copy_from_slice(&[
                unit(g.clear),
                g.bend.clamp(1.0, 4.0),
                g.thickness.max(0.0),
                unit(g.rainbow),
            ]);
        }
        joints.push(last);
        if let Some(e) = &f.eye {
            let mut eye = [0.0; 16];
            let (iris, pupil) = (e.iris.clamp(0.05, 0.95), e.pupil.clamp(0.02, 0.95));
            eye[..7].copy_from_slice(&[e.color[0], e.color[1], e.color[2], iris, pupil, unit(e.slit), unit(e.red)]);
            joints.push(eye);
        }
        self.met.push((f.clone(), mosaic, at));
        at
    }
}

#[derive(Clone, Copy)]
struct Draw {
    bucket: u32,
    first: u32,
    count: u32,
    /// In the mirrored view: these instances reach across the mirror's plane, so they are drawn
    /// with the shader that can leave out what lies under it. The rest stand wholly above it and
    /// need nothing left out.
    clipped: bool,
    /// Drawn by clusters (fine.rs), what of them being here; `first` and `count` are then of one instance.
    laid: Option<crate::fine::Laid>,
}

/// Per-frame working memory, kept between frames so steady-state rendering doesn't allocate.
#[derive(Default)]
struct Scratch {
    /// Where particles are born on the things that give them off.
    births: crate::particles::Births,
    buckets: Vec<Bucket>,
    bucket_of: FxHashMap<(u32, u16, u32, u8), u32>,
    finer: Finer,
    order: Vec<u32>,
    instances: Vec<InstanceData>,
    /// World bounding sphere per instance (xyz center, w radius) and whether it casts shadows.
    spheres: Vec<Vec4>,
    casts: Vec<Casts>,
    /// The way to the sun, for the cards that cast shadows for a `velay_core::Impostor` (`None` with no such
    /// thing in the world, or no sun).
    to_sun: Option<Vec3>,
    /// Which of its entity's instances each is, counting those left out ([`crate::motion::Frame::nth`]).
    nths: Vec<u32>,
    /// How each instance stands in the light of lamps.
    lamp_casts: Vec<LampCaster>,
    /// This frame's lamp shadow maps, in the order of their layers.
    lamp_faces: Vec<LampFace>,
    joints: Vec<[f32; 16]>,
    /// The instances that are drawn by clusters, in order.
    fines: Vec<crate::fine::One>,
    /// The draw lists, `PASSES` of each.
    pass_indices: Vec<Vec<u32>>,
    pass_draws: Vec<Vec<Draw>>,
    parent_cache: FxHashMap<EntityId, Mat4>,
    /// This frame's figure lights, by slot (see [`MAX_FIGURES`]).
    figures: Vec<FigureLight>,
    /// The reflecting entity's world matrix and settings, and its static parts' (model, part,
    /// instance). Not bucket ids: buckets are compacted at the end of `gather`.
    mirror: Option<(Mat4, Reflection)>,
    /// The reflecting surface's four corners in the world (its mesh's top face), for the part of
    /// the screen the reflection can show in.
    mirror_top: [Vec3; 4],
    mirror_parts: Vec<(u32, u16, u32)>,
    /// Shadow-catcher parts as (model, part, instance), drawn only by the catcher pipeline.
    catcher_parts: Vec<(u32, u16, u32)>,
    /// Silhouette parts (`Material::silhouette`) as (model, part, instance), drawn last.
    silhouette_parts: Vec<(u32, u16, u32)>,
    /// Each planting's things and their plots (`None`: too few to sort), and those looked at now.
    plots: FxHashMap<EntityId, (std::sync::Arc<Vec<Mat4>>, Option<crate::plots::Plots>)>,
    picked: Vec<u32>,
    /// The current renderer's material set per part when its material replaces the asset's.
    part_sets: Vec<u32>,
    /// What this frame's rays are cast against, and the parts of what reflections show.
    traced: Vec<Traced>,
    hit_parts: Vec<HitPart>,
    /// Whether there was more to draw than there is room for.
    crowded: bool,
    /// The cloths drawn as they were cut.
    sheets: FxHashMap<EntityId, std::sync::Arc<MeshData>>,
    /// Terrains and roads as they are drawn.
    lands: crate::land::Lands,
    settled: crate::land::Settled,
    /// Where the ground under things begins in `joints` ([`crate::land::Settled::finish`]; 0: there is none).
    grounds: usize,
    /// The figures that shade what is near them, and where their table begins in `joints` (0: there is none).
    shaders: Vec<crate::limbs::Figure>,
    shades: usize,
    decals: crate::decals::Decals,
    /// Game-built geometry (`MeshGeometry`) in use: entity -> (version, seen this frame, the
    /// fingerprint of its arrays). Entities whose arrays are the same share one uploaded model
    /// (so a thousand like cubes are one draw), kept while any of them uses it.
    geometry: FxHashMap<EntityId, ((u64, u32), bool, u64)>,
    /// Something gathered this frame has a painted material (`LeanKey::PAINTED`).
    painted: bool,
    /// Clear things are drawn as such this frame, and, if not, whether that is because the room shows
    /// behind the world.
    glassy: bool,
    stippled: bool,
    /// Something clear was met.
    glass: bool,
    /// How many entities use each uploaded geometry, by fingerprint.
    geometry_users: FxHashMap<u64, u32>,
}

/// Offscreen targets for the mirrored view (a fraction of the screen size).
struct MirrorTargets {
    size: (u32, u32),
    samples: u32,
    /// The multisampled colour target; none with one sample a pixel, which draws straight into
    /// `hdr_resolve`.
    hdr_msaa: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    /// The resolved mirrored image, bound as the water pass's texture.
    bind_group: wgpu::BindGroup,
    hdr_resolve: wgpu::TextureView,
}

/// The shadow maps of point and spot lights.
struct LampMaps {
    array: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    /// What each was last drawn from, as [`Renderer::shadow_drawn`].
    drawn: Vec<Option<u64>>,
}

/// The sun's shadow maps, a layer a cascade, each `size` texels across: the layers to draw into
/// and all of them to read.
fn shadow_maps(device: &wgpu::Device, size: u32) -> (Vec<wgpu::TextureView>, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow cascades"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: CASCADES as u32 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let layers = (0..CASCADES as u32)
        .map(|i| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("shadow cascade"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    let array = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("shadow cascades"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (layers, array)
}

/// The effects a world has asked for so far. An effect's shaders are compiled and its images
/// made when a world first asks for it, and kept from then on, so turning one on and off
/// doesn't remake them. At a phone's 1206 x 2622 the images alone come to some 60 MB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Wants {
    /// The depth is read after the scene is drawn. When it isn't, a tile GPU keeps it in its own
    /// memory.
    depth: bool,
    ssao: bool,
    screen_reflections: bool,
    shafts: bool,
    dof: bool,
    /// The world holds an emitter or smoke, seen yet or not, or has ground mist, which is laid in the same
    /// pass.
    particles: bool,
    water: bool,
    bloom: bool,
    painterly: bool,
    /// The world has something clear in it.
    glass: bool,
}

impl Wants {
    fn of(world: &World, env: &Environment, view: &View, samples: u32) -> Wants {
        let (ssao, dof) = (env.ssao > 0.0, !view.depth_of_field.is_off());
        let shafts = env.light_shafts > 0.0;
        let particles = env.mist.is_some()
            || !world.view::<velay_core::ParticleEmitter>().is_empty()
            || !world.view::<velay_core::Trail>().is_empty()
            || !world.view::<velay_core::Smoke>().is_empty();
        let water = !world.view::<velay_core::WaterBody>().is_empty();
        let clear = |r: &MeshRenderer| r.material.surface.as_ref().is_some_and(|f| f.glass.is_some());
        let glass = world.view::<MeshRenderer>().values().iter().any(clear);
        let weather = !world.view::<velay_core::Weather>().is_empty();
        Wants {
            // One sample a pixel: a calm frame lays the scene's depth back (`Still`).
            depth: ssao
                || env.near_light.is_some()
                || env.sharp_shadows
                || env.skin_scatter > 0.0
                || env.lit_fog.is_some()
                || glass
                || !world.view::<velay_core::FogVolume>().is_empty()
                || dof
                || shafts
                || particles
                || water
                || weather
                || samples == 1,
            ssao,
            screen_reflections: env.screen_reflections > 0.0 || env.ray_tracing.reflections > 0.0,
            shafts,
            dof,
            particles,
            water,
            bloom: env.bloom > 0.0,
            painterly: env.painterly > 0.0,
            glass,
        }
    }

    fn and(self, o: Wants) -> Wants {
        Wants {
            depth: self.depth || o.depth,
            ssao: self.ssao || o.ssao,
            screen_reflections: self.screen_reflections || o.screen_reflections,
            shafts: self.shafts || o.shafts,
            dof: self.dof || o.dof,
            particles: self.particles || o.particles,
            water: self.water || o.water,
            bloom: self.bloom || o.bloom,
            painterly: self.painterly || o.painterly,
            glass: self.glass || o.glass,
        }
    }
}

impl LampMaps {
    /// Room for `faces` maps; with none, a single texel to bind.
    fn new(device: &wgpu::Device, faces: usize) -> LampMaps {
        let size = if faces == 0 { 1 } else { LAMP_SIZE };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lamp shadows"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: faces.max(1) as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = |dimension, base, count| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("lamp shadow"),
                dimension: Some(dimension),
                base_array_layer: base,
                array_layer_count: count,
                ..Default::default()
            })
        };
        LampMaps {
            array: view(wgpu::TextureViewDimension::D2Array, 0, None),
            layers: (0..faces as u32).map(|i| view(wgpu::TextureViewDimension::D2, i, Some(1))).collect(),
            drawn: vec![None; faces],
        }
    }
}

struct Targets {
    size: (u32, u32),
    samples: u32,
    /// The effects these were made for.
    wants: Wants,
    /// The size of the picture `Motion` finishes from this one, where it does.
    finished: Option<(u32, u32)>,
    /// As [`MirrorTargets::hdr_msaa`].
    hdr_msaa: Option<wgpu::TextureView>,
    hdr_resolve: wgpu::TextureView,
    /// The texture behind `hdr_resolve`, which a still frame is copied out of and back into.
    hdr_texture: wgpu::Texture,
    depth: wgpu::TextureView,
}

/// The lit scene of a still view: the frame up to and including the lens, before particles,
/// sprites and the UI are drawn over it. Most frames of a puzzle, a board or a menu over a scene
/// show the same world from the same place, and redrawing it each time is most of what such a
/// game costs a phone in heat. A frame whose every input to those passes is the same, to the
/// byte, as the last one's copies the kept image back instead.
#[derive(Default)]
struct Still {
    /// Every byte the passes up to the lens read, for the last frame drawn.
    key: Vec<u8>,
    /// This frame's, built and compared before anything is drawn.
    next: Vec<u8>,
    env: Option<Environment>,
    view: Option<View>,
    /// The water's clock for the last frame, kept out of `key` so a frame whose only change is
    /// rippling water can be told apart (it is settled, not still).
    clock: f32,
    /// `image` holds the frame drawn from `key`.
    kept: bool,
    image: Option<(wgpu::Texture, (u32, u32))>,
    /// `calm` holds the scene drawn from `key` as it was before its water: the meshes and the
    /// sky. The water is the one thing the clock moves, so a frame whose only change is the
    /// clock lays this back and draws its water again, nothing else.
    calm_kept: bool,
    calm: Option<(wgpu::Texture, (u32, u32))>,
}

/// What a frame does with the still scene.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StillStep {
    /// Draw it: something changed since the last frame (or keeping is off).
    Draw,
    /// Draw it and keep it: the second frame in a row from the same inputs.
    Keep,
    /// Copy the kept image back: nothing it was drawn from has changed.
    Reuse,
}

impl Still {
    fn forget(&mut self) {
        self.key.clear();
        self.env = None;
        self.view = None;
        self.kept = false;
        self.calm_kept = false;
    }

    /// Compares this frame's inputs (`next`, `env`, `view`, the water's `clock`) with the last
    /// frame's, and makes them the last frame's. Also says whether everything but the clock was
    /// the same (settled).
    fn step(&mut self, env: &Environment, view: &View, clock: f32) -> (StillStep, bool) {
        let settled = !self.key.is_empty()
            && self.key == self.next
            && self.env.as_ref() == Some(env)
            && self.view.as_ref() == Some(view);
        if settled && clock.to_bits() == self.clock.to_bits() {
            return (if self.kept { StillStep::Reuse } else { StillStep::Keep }, true);
        }
        if !settled {
            std::mem::swap(&mut self.key, &mut self.next);
            self.env = Some(env.clone());
            self.view = Some(*view);
            self.calm_kept = false;
        }
        self.clock = clock;
        self.kept = false;
        (StillStep::Draw, settled)
    }
}

/// The bindings of the frame that the air's light is worked out from.
const AIR_BINDINGS: [u32; 15] = [0, 4, 5, 8, 9, 12, 13, 14, 15, 16, 17, 18, 21, 22, 25];

/// What goes after the scene shader on a card that traces rays, and where distance fields do the same.
const RAYS_TAIL: &str = concat!(
    "@group(0) @binding(9) var scene_tlas: acceleration_structure;\n",
    include_str!("shaders/rt_core.wgsl"),
    include_str!("shaders/rt_rays.wgsl"),
    include_str!("shaders/rt.wgsl"),
    include_str!("shaders/rt_cast.wgsl")
);
const FIELDS_TAIL: &str = concat!(
    "@group(0) @binding(25) var<storage, read> fields: array<vec4u>;\n",
    include_str!("shaders/rt_core.wgsl"),
    include_str!("shaders/rt_field.wgsl"),
    include_str!("shaders/rt.wgsl")
);
/// The same, where rays gather light besides.
const FIELDS_TAIL_BY_RAYS: &str = concat!(
    "@group(0) @binding(25) var<storage, read> fields: array<vec4u>;\n",
    include_str!("shaders/rt_core.wgsl"),
    include_str!("shaders/rt_field.wgsl"),
    include_str!("shaders/rt.wgsl"),
    include_str!("shaders/rt_cast.wgsl")
);

/// How often a material's bumps repeat for each repeat of its own texture.
fn tiles_of(surface: Option<&velay_core::Surface>) -> f32 {
    surface.and_then(|f| f.relief.as_ref()).map_or(1.0, |r| r.tiles.max(1e-3))
}

/// What stands in for the sun's shadow in squares while no world asks for it.
fn no_pages(device: &wgpu::Device) -> [wgpu::TextureView; 2] {
    [
        (wgpu::TextureFormat::R32Uint, wgpu::TextureViewDimension::D2),
        (wgpu::TextureFormat::Depth32Float, wgpu::TextureViewDimension::D2Array),
    ]
    .map(|(format, dimension)| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no shadow squares"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(dimension), ..Default::default() })
    })
}

/// What stands in for the light that rays gather where none do.
fn no_cast_light(device: &wgpu::Device) -> [wgpu::TextureView; 2] {
    let size = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
    let texel = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("no cast light"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    [texel.clone(), texel]
}

/// What a frame's rays are for.
#[derive(Clone, Copy)]
struct Rays {
    /// The sun's shadow.
    shadows: bool,
    /// What the ray meets is looked at: for reflections, and for the light things throw on each other.
    looks: bool,
    /// The lamps' shadows, and the lamps' shadow maps are read by nothing else.
    lamps: bool,
}

/// How far off ground mist is walked to, in metres.
const MIST_REACH: f32 = 160.0;

/// Finds the size a frame can be drawn at in the time it has (`Environment::frame_ms`).
#[derive(Clone, Debug)]
struct Pace {
    /// Of the width and the height asked for, 0.5 to 1.
    share: f32,
    /// The mean time of the frames drawn at this size, how many they are, and the last of them.
    mean: f32,
    timed: u32,
    last: u32,
    /// Times still to come in that are of frames which drew nothing.
    resting: u32,
}

impl Default for Pace {
    fn default() -> Self {
        Pace { share: 1.0, mean: 0.0, timed: 0, last: 0, resting: 0 }
    }
}

impl Pace {
    /// This frame shows the last one's scene again, so its time says nothing of what a scene takes.
    fn rest(&mut self) {
        self.resting = 4;
    }

    /// Takes in how long the newest timed frame took. A size is kept for some frames at least, for those of the one
    /// before are still coming in, and is raised only where there is room for it to stay.
    fn follow(&mut self, budget: f32, ms: Option<f32>) {
        let Some(ms) = ms.filter(|ms| ms.to_bits() != self.last) else { return };
        self.last = ms.to_bits();
        if self.resting > 0 {
            self.resting -= 1;
            return;
        }
        self.timed += 1;
        // (The first few were drawn at the last size.)
        if self.timed <= 4 {
            self.mean = ms;
            return;
        }
        self.mean += (ms - self.mean) * 0.2;
        if self.timed < 16 {
            return;
        }
        let was = self.share;
        if self.mean > budget {
            // By its area, a little more than it takes; what doesn't go by the size makes up the rest next time.
            let to = was * (budget * 0.92 / self.mean).sqrt();
            self.share = ((to * 20.0).floor() / 20.0).clamp(0.5, (was - 0.05).max(0.5));
        } else if self.timed >= 60 && self.mean * ((was + 0.05) / was).powi(2) < budget * 0.88 {
            self.share = (was + 0.05).min(1.0);
        }
        if self.share != was {
            self.timed = 0;
        }
    }
}

/// Where something treads on what sways, or lately did.
struct Trod {
    by: EntityId,
    at: Vec3,
    radius: f32,
    /// How much of it is left, 0 to 1.
    left: f32,
}

/// Which way and how far a plant that stands at `foot` is pressed over, 0 to 1. `mine` tells those who wear it or
/// carry it.
fn pressed(foot: Vec3, trodden: &[Trod], mine: impl Fn(EntityId) -> bool) -> (Vec2, f32) {
    let mut sum = Vec2::ZERO;
    let mut most = 0.0f32;
    let mut radius = 0.0f32;
    for t in trodden {
        let off = Vec2::new(foot.x - t.at.x, foot.z - t.at.z);
        let far = off.length();
        if far >= t.radius * 1.5 || (foot.y - t.at.y).abs() > t.radius.max(0.5) * 2.0 || mine(t.by) {
            continue;
        }
        let near = 1.0 - (far / t.radius - 0.5).clamp(0.0, 1.0);
        let by = near * near * (3.0 - 2.0 * near) * t.left * t.left * (3.0 - 2.0 * t.left);
        // Less right underfoot, and where two of them press against each other, so that it goes over from one
        // side to the other and never leaps.
        sum += off / far.max(t.radius * 0.35) * by;
        most = most.max(by);
        radius = radius.max(t.radius);
    }
    (sum.clamp_length_max(most), radius)
}

/// A fingerprint of some bytes.
fn print_of(bytes: &[u8]) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    h.write(bytes);
    h.finish()
}

/// Appends a value's bytes to a still frame's key.
fn put<T: bytemuck::NoUninit>(key: &mut Vec<u8>, v: &T) {
    key.extend_from_slice(bytemuck::bytes_of(v));
}

/// A growable GPU storage buffer; bind groups that use it are rebuilt when it grows.
struct Storage {
    buf: wgpu::Buffer,
    capacity: u64,
    label: &'static str,
}

impl Storage {
    fn new(device: &wgpu::Device, label: &'static str, capacity: u64) -> Storage {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            // (Copied out of for the next frame to compare with: `Motion`.)
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Storage { buf, capacity, label }
    }

    /// Makes room for `bytes`; returns true if the buffer was replaced.
    fn reserve(&mut self, device: &wgpu::Device, bytes: u64) -> bool {
        if bytes <= self.capacity {
            return false;
        }
        // (Twice as much as is needed may be more than can be bound.)
        let most = device.limits().max_storage_buffer_binding_size;
        *self = Storage::new(device, self.label, bytes.next_power_of_two().min(most.max(bytes)));
        true
    }
}

/// What the scene pass writes. Everything but `Lit` is a surface channel for lookdev contact
/// sheets: written as display values, on a plain backdrop, with no post look.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugView {
    /// The finished, lit image.
    #[default]
    Lit,
    /// Base colour (albedo times texture), unlit.
    BaseColor,
    /// The shading normal (normal map included) in view space, as a tangent-space map reads.
    Normal,
    /// Per-pixel roughness, black smooth to white rough.
    Roughness,
    /// Baked occlusion (the ORM map's R), white unoccluded.
    Occlusion,
    /// How fast the shading normal turns per metre on screen: mid grey flat, lighter sharper.
    Curvature,
    /// The shape in black on white.
    Silhouette,
    /// Per-pixel metallic, black dielectric to white metal.
    Metallic,
    /// What it gives off itself, `v` of it shown as `v / (1 + v)` so the brightest still fits.
    Emissive,
    /// White where a surface shows its colour as it is, whatever the light (`Material::unlit`).
    Unlit,
}

/// Whether an instance is drawn into the sun's shadow maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Casts {
    No,
    Yes,
    /// It is only there for its shadow, and is seen nowhere.
    Only,
}

/// Which variant of the scene shader draws a bucket, and into what: the shader is built with
/// only the parts a frame and a material use (see the marks in scene.wgsl), because a part that
/// is there and never run still costs time on every pixel. A pipeline is made the first time
/// its combination is drawn, with the rest of its family (`Renderer::build_lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LeanKey {
    /// Samples a pixel of the targets drawn into.
    samples: u32,
    skinned: bool,
    /// Surfaces that may leave pixels out (`Bucket::cut`, or reaching across a mirror's plane).
    cut: bool,
    /// The material has maps beyond its colour's (`Bucket::maps`).
    maps: bool,
    /// What this frame uses of the shader's optional parts: `LeanKey::DEBUG` and the rest.
    frame: u32,
    /// The format drawn into when the pass writes the finished image itself
    /// (`LeanKey::DIRECT`); `None` for the HDR scene target.
    out: Option<wgpu::TextureFormat>,
}

impl LeanKey {
    /// A debug view is shown (`Renderer::debug`).
    const DEBUG: u32 = 1;
    /// The world has point or spot lights.
    const LIGHTS: u32 = 2;
    /// Something is lit by a `FigureLight`.
    const FIGURES: u32 = 4;
    /// Something has a painted material.
    const PAINTED: u32 = 8;
    /// The main pass draws straight into the target, tone mapped as it shades (see
    /// `Renderer::direct`): no HDR image and no full-screen pass after it.
    const DIRECT: u32 = 16;
    /// A point or spot light casts shadows.
    const LAMP_SHADOWS: u32 = 32;
    /// The world has baked light (`LightProbes`).
    const PROBES: u32 = 64;
    /// The sky is a picture, whose light comes unevenly and whose air fades the distance.
    const SKY: u32 = 128;
    /// The world has a glowing rectangle (`LightKind::Rect`).
    const AREA: u32 = 256;
    /// A light has a profile or a cookie.
    const MASKS: u32 = 512;
    /// The bucket's materials have a finer make-up (`Bucket::surface`).
    const SURFACE: u32 = 1024;
    /// The world has baked reflections (`ReflectionProbe`).
    const MIRRORS: u32 = 2048;
    /// The pass that gathers which way each pixel mirrors (glance.rs), in place of the picture.
    const GATHER: u32 = 4096;
    /// The world has weather (`velay_core::Weather`): wet, snow, the shade of clouds.
    const WEATHER: u32 = 8192;
    /// The bucket is a decal (`Bucket::laid`).
    const LAID: u32 = 16384;
    /// More lamps matter to the frame than its uniforms hold (`crowd.rs`).
    const CROWD: u32 = 32768;
    /// The bucket is clear (`Bucket::glass`).
    const GLASS: u32 = 65536;
    /// It stands in fog that light shines in, which it reads (`FogPass::before`).
    const GLASS_FOG: u32 = 131072;
    /// The bucket's meshes have colours at their vertices (`Bucket::tinted`).
    const TINTED: u32 = 262144;
    /// Figures shade what is near them (limbs.rs).
    const LIMBS: u32 = 524288;
    /// The pass that gathers the light on skin (skin.rs), in place of which way each pixel mirrors.
    const SKIN: u32 = 1048576;
    /// Rays gathered the light from all round (cast.rs).
    const BOUNCE: u32 = 2097152;
    /// Rays found which lamps each place sees.
    const LAMP_RAYS: u32 = 4194304;
    /// The bucket has light baked onto it (`Bucket::mapped`).
    const LIGHT_MAP: u32 = 8388608;
    /// What blocks the light is found by distance fields (`tail`).
    const FIELDS: u32 = 16777216;
    /// The sun's shadow comes in squares as fine as the picture (pages.rs).
    const PAGES: u32 = 33554432;
    /// The bucket shows a picture too large to hold whole (mosaic.rs).
    const MOSAIC: u32 = 67108864;
    /// Everything, for the passes that share the whole shader (sky, water, shadow catchers).
    const ALL: LeanKey = LeanKey { samples: 0, skinned: false, cut: true, maps: true, frame: 45039, out: None };

    /// The shader this is made from: samples, skinning and the target don't change its text.
    fn shader(self) -> LeanKey {
        LeanKey { samples: 0, skinned: false, out: None, ..self }
    }

    /// This and the others a frame like this one's can come to need, as what is in view changes:
    /// surfaces with and without cut-outs and maps. A debug view is a tool's, drawn once: alone.
    fn family(self) -> Vec<LeanKey> {
        if self.frame & Self::DEBUG != 0 {
            return vec![self];
        }
        [(false, false), (false, true), (true, false), (true, true)]
            .map(|(cut, maps)| LeanKey { cut, maps, ..self })
            .to_vec()
    }

    /// The parts of the shader this variant keeps, by the names of their marks.
    fn parts(self) -> [(&'static str, bool); 30] {
        [
            ("cut", self.cut),
            ("mosaic", self.frame & Self::MOSAIC != 0 && self.frame & (Self::GATHER | Self::SKIN) == 0),
            ("pages", self.frame & Self::PAGES != 0),
            ("maps", self.maps),
            ("debug", self.frame & Self::DEBUG != 0),
            ("lights", self.frame & Self::LIGHTS != 0),
            ("crowd", self.frame & Self::CROWD != 0),
            ("lamp_shadows", self.frame & Self::LAMP_SHADOWS != 0),
            ("probes", self.frame & Self::PROBES != 0),
            ("light_map", self.frame & Self::LIGHT_MAP != 0),
            ("baked", self.frame & (Self::PROBES | Self::LIGHT_MAP) != 0),
            ("figures", self.frame & Self::FIGURES != 0),
            ("painted", self.frame & Self::PAINTED != 0),
            ("area", self.frame & Self::AREA != 0),
            ("masks", self.frame & Self::MASKS != 0),
            ("surface", self.frame & Self::SURFACE != 0),
            ("mirrors", self.frame & Self::MIRRORS != 0),
            ("sky", self.frame & Self::SKY != 0),
            ("gather", self.frame & Self::GATHER != 0),
            ("weather", self.frame & Self::WEATHER != 0),
            ("laid", self.frame & Self::LAID != 0),
            ("glass", self.frame & Self::GLASS != 0),
            ("glass_fog", self.frame & Self::GLASS_FOG != 0),
            ("tinted", self.frame & Self::TINTED != 0),
            ("direct", self.frame & Self::DIRECT != 0),
            ("limbs", self.frame & Self::LIMBS != 0),
            ("skin", self.frame & Self::SKIN != 0),
            ("bounce", self.frame & Self::BOUNCE != 0),
            ("lamp_rays", self.frame & Self::LAMP_RAYS != 0),
            ("cast", self.frame & (Self::BOUNCE | Self::LAMP_RAYS) != 0),
        ]
    }
}

/// The pipelines that draw into the scene's colour and depth targets other than the meshes'
/// own ([`LeanKey`]), built for one number of samples a pixel (`Environment::edge_samples`): a
/// set per count in use.
///
/// Each is built when first drawn with: a pipeline's shaders are compiled there and then, which
/// a phone's first launch spends a good part of its time on.
struct ScenePipelines {
    samples: u32,
    sky: OnceLock<wgpu::RenderPipeline>,
    water: OnceLock<wgpu::RenderPipeline>,
    catcher: OnceLock<wgpu::RenderPipeline>,
}

impl ScenePipelines {
    fn new(samples: u32) -> ScenePipelines {
        ScenePipelines { samples, sky: OnceLock::new(), water: OnceLock::new(), catcher: OnceLock::new() }
    }

    fn sky(&self, device: &wgpu::Device, kit: &PipelineKit) -> &wgpu::RenderPipeline {
        self.sky.get_or_init(|| sky_pipeline(device, kit, self.samples))
    }

    fn water(&self, device: &wgpu::Device, kit: &PipelineKit) -> &wgpu::RenderPipeline {
        self.water.get_or_init(|| water_pipeline(device, kit, self.samples))
    }

    /// Shadow catchers: multiplies the frame down where the sun's shadow falls.
    fn catcher(&self, device: &wgpu::Device, kit: &PipelineKit) -> &wgpu::RenderPipeline {
        self.catcher.get_or_init(|| catcher_pipeline(device, kit, self.samples, HDR_FORMAT))
    }
}

/// What the depth-only pipelines draw: into a shadow map (`Cast`, pushed back a little against
/// acne) or the camera's own view for the trace pass (`Seen`, as the scene draws it).
#[derive(Clone, Copy)]
enum DepthOnly {
    Cast,
    CastSkinned,
    Seen,
    SeenSkinned,
    /// Shadow catchers, whose colliders come in either winding, as the catcher pipeline draws them.
    SeenCatcher,
}

/// The depth-only pipelines, each built when first drawn with, as [`ScenePipelines`].
struct DepthPipelines {
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    built: [OnceLock<wgpu::RenderPipeline>; 5],
}

impl DepthPipelines {
    fn get(&self, device: &wgpu::Device, which: DepthOnly) -> &wgpu::RenderPipeline {
        self.built[which as usize].get_or_init(|| self.build(device, which, 1))
    }

    /// One of them, for a target of `samples` a pixel.
    fn build(&self, device: &wgpu::Device, which: DepthOnly, samples: u32) -> wgpu::RenderPipeline {
        use DepthOnly::*;
        let vertex = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Vertex::ATTRIBUTES,
        };
        let skin = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkinVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4],
        };
        let skinned = matches!(which, CastSkinned | SeenSkinned);
        let caster = matches!(which, Cast | CastSkinned);
        let entry = if skinned { "vs_shadow_skinned" } else { "vs_shadow" };
        let buffers = [Some(vertex), Some(skin)];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some(entry),
                buffers: if skinned { &buffers } else { &buffers[..1] },
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                // Shadow maps and shadow catchers keep both faces.
                cull_mode: matches!(which, Seen | SeenSkinned).then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: if caster {
                    wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 }
                } else {
                    Default::default()
                },
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: None,
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        })
    }
}

/// What a set of [`ScenePipelines`] is built from.
struct PipelineKit {
    /// The whole scene shader.
    scene_shader: wgpu::ShaderModule,
    /// The scene shader's text in its parts, for building variants: what goes before it, itself
    /// with its marks, and what goes after.
    head: String,
    scene_source: &'static str,
    rt_source: &'static str,
    /// What goes after it where distance fields say what blocks the light; `None` on a device that can't read them.
    field_source: Option<&'static str>,
    /// The whole shader with that, for shadow catchers: made when first asked for.
    field_shader: OnceLock<wgpu::ShaderModule>,
    /// The parts of the whole shader.
    whole_parts: u32,
    /// This frame's shadow is found by distance fields.
    fielded: std::sync::atomic::AtomicBool,
    scene_pl: wgpu::PipelineLayout,
    /// The same with what a clear thing reads after it.
    glass_pl: wgpu::PipelineLayout,
    /// The same, and the fog before it; `None` where a shader can't read that many pictures.
    glass_fog_pl: Option<wgpu::PipelineLayout>,
    water_pl: wgpu::PipelineLayout,
    frame_pl: wgpu::PipelineLayout,
}

impl PipelineKit {
    /// The module shadow catchers are drawn with.
    fn catching(&self, device: &wgpu::Device) -> &wgpu::ShaderModule {
        self.whole(device, self.fielded.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// What goes after the scene shader's text in a variant with the parts `frame`.
    fn tail(&self, frame: u32) -> &'static str {
        self.field_source.filter(|_| frame & LeanKey::FIELDS != 0).unwrap_or(self.rt_source)
    }

    /// The whole shader, by what finds the blockers of light.
    fn whole(&self, device: &wgpu::Device, fields: bool) -> &wgpu::ShaderModule {
        let Some(tail) = self.field_source.filter(|_| fields) else { return &self.scene_shader };
        self.field_shader.get_or_init(|| {
            let scene = scene_variant(self.scene_source, LeanKey { frame: self.whole_parts, ..LeanKey::ALL });
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene, by distance fields"),
                source: wgpu::ShaderSource::Wgsl(format!("{}{scene}\n{tail}", self.head).into()),
            })
        })
    }
}

/// Velay's renderer: forward PBR with cascaded sun shadows, skinning, textures and post.
pub struct Renderer {
    res: Resources,
    frame_layout: wgpu::BindGroupLayout,
    shadow_layout: wgpu::BindGroupLayout,
    /// The scene pipelines for the number of samples in use, the sets for the other counts
    /// asked for so far (a dev server draws worlds at different levels back to back), and what
    /// they are made from.
    pipes: ScenePipelines,
    other_pipes: FxHashMap<u32, ScenePipelines>,
    /// The mesh pipelines made so far, and the shader variants they were made from (by a
    /// `LeanKey` with no samples or skinning, which a shader doesn't depend on).
    lean: FxHashMap<LeanKey, wgpu::RenderPipeline>,
    lean_shaders: FxHashMap<LeanKey, wgpu::ShaderModule>,
    /// Shadow catchers for a direct frame, by samples and the target's format.
    direct_catchers: FxHashMap<(u32, wgpu::TextureFormat), wgpu::RenderPipeline>,
    /// Silhouettes' two pipelines (their depth, then their colour), by samples and format.
    silhouettes: FxHashMap<(u32, wgpu::TextureFormat), (wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    /// The multisampled image a direct frame draws into, resolved into the target: its size,
    /// samples and format, and the view.
    direct_msaa: Option<((u32, u32), u32, wgpu::TextureFormat, wgpu::TextureView)>,
    /// Whether the last frame was drawn straight into its target ([`Renderer::drew_direct`]).
    direct: bool,
    /// CPU time the last frame's world-space panels took (`FrameStats::panel_ms`).
    panel_ms: f32,
    /// How long a frame may spend drawing world-space panels again (ms of CPU), the rest waiting
    /// for the next frame; `None` draws every changed panel at once ([`Renderer::set_panel_budget`]).
    panel_budget_ms: Option<f32>,
    /// How long a texture nothing names is kept, and when that was last looked at.
    texture_keep: Option<std::time::Duration>,
    textures_swept: Option<web_time::Instant>,
    /// How often `free_unnamed_models` was called.
    models_swept: u64,
    /// The panels a frame's budget left for later: the next frame looks at them first, so one
    /// redrawn every frame (a digit written stroke by stroke) can't keep the others waiting.
    panels_waiting: Vec<EntityId>,
    /// CPU time this frame's panels took making their smaller levels (`FrameStats::panel_mips_ms`).
    panel_mips_ms: f32,
    /// This frame's slowest panel drawn again (`FrameStats::slowest_panel`).
    slowest_panel: Option<(EntityId, f32, [u32; 4])>,
    /// The frame being drawn is a capture ([`Renderer::capture`]).
    capturing: bool,
    /// The world's clock at the last frame, which moving grain and exposure go by.
    film_at: f64,
    kit: std::sync::Arc<PipelineKit>,
    /// Pipelines being made ahead of time, and the list for the next run to do so.
    warming: Option<warm::Warming>,
    drawn: Option<warm::Drawn>,
    /// Samples a pixel the scene is drawn with now: 1, 2 or 4.
    samples: u32,
    /// Whether this device can draw the scene's formats with 2 samples (1 and 4 always work).
    two_samples: bool,
    depth_pipes: DepthPipelines,
    post: PostFx,
    frame_buf: wgpu::Buffer,
    cascade_buf: wgpu::Buffer,
    instance_buf: Storage,
    index_buf: Storage,
    joint_buf: Storage,
    /// `Resources::morph_generation` the bind groups were built with.
    morph_generation: u64,
    frame_bg: Option<wgpu::BindGroup>,
    mirror_frame_buf: wgpu::Buffer,
    mirror_frame_bg: Option<wgpu::BindGroup>,
    mirror_targets: Option<MirrorTargets>,
    mirror_sampler: wgpu::Sampler,
    shadow_bg: Option<wgpu::BindGroup>,
    shadow_layers: Vec<wgpu::TextureView>,
    /// What each shadow map layer was last drawn from ([`shadow_print`]): a layer whose casters
    /// and fit are the same this frame is kept as it is, not drawn again.
    shadow_drawn: [Option<u64>; CASCADES],
    /// The shadow maps are full size: a sun has cast (`shadow_maps`).
    shadows_made: bool,
    /// The shadow maps of point and spot lights, made when the first one casts.
    lamp_maps: LampMaps,
    /// Only the scene's own light is wanted: no UI stands behind it.
    scene_only: bool,
    /// The baked light in use (`LightProbes`).
    probes: crate::probes::ProbeMaps,
    /// Reflections of what is on the screen, made with the first frame that has them.
    glance: Option<crate::glance::Glance>,
    /// Shadow catchers and silhouettes, over what that gathers ([`cover_pipeline`]).
    glance_covers: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    /// The baked reflections in use (`ReflectionProbe`).
    pub(crate) mirrors: crate::mirrors::Mirrors,
    /// A picture to lay over the scene (`capture_over`).
    over: Option<crate::over::Over>,
    /// The lit scene of a still view, kept for the frames that would draw it again.
    still: Still,
    /// Ground mist, made with the first frame that has any.
    mist: Option<crate::mist::MistPass>,
    weather: Option<crate::weather::WeatherPass>,
    /// Water with a depth (`WaterBody`), made with the first frame that has any.
    water: Option<crate::water::WaterPass>,
    near: Option<crate::near::NearPass>,
    /// Light under skin, while asked for and in view (skin.rs).
    skin: Option<crate::skin::SkinPass>,
    /// Edges smoothed by their shape, while asked for (fine_edges.rs).
    fine_edges: Option<crate::fine_edges::FineEdges>,
    /// Whether still frames are kept at all ([`Renderer::set_still_frames`]).
    still_on: bool,
    /// Lights the last gathered frame had no room for ([`FrameStats::lights_skipped`]).
    lights_skipped: u32,
    /// The lamps past those the frame's uniforms hold, and the buffers they are read from.
    crowd: crowd::Crowd,
    crowd_lamps: Storage,
    crowd_cells: Storage,
    /// Fog that light shines in, and what it reads of the frame: a part of `frame_bg`, for compute.
    fog: Option<crate::fog::FogPass>,
    glass: Option<crate::glass::GlassPass>,
    /// Made when a world first asks for it (`Environment::hide_covered`), where the GPU can do it.
    covered: Option<crate::cull::CullPass>,
    /// Light worked out as the game runs (`Environment::live_light`), made when a world first asks for it;
    /// whether the GPU can do it, and whether this frame is lit by it.
    live: Option<crate::live::LivePass>,
    live_works: bool,
    lively: bool,
    /// Goes up when a light's picture is another.
    masks_epoch: u64,
    cull_works: bool,
    /// The last frame used it.
    hid: bool,
    glass_layout: wgpu::BindGroupLayout,
    air_layout: wgpu::BindGroupLayout,
    air_bg: Option<wgpu::BindGroup>,
    shadow_array: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    targets: Option<Targets>,
    scratch: Scratch,
    belt: wgpu::util::StagingBelt,
    splats: Splats,
    ui: UiPass,
    /// The sky prefiltered for specular reflections (rebaked when the sky changes).
    env_cube: EnvCube,
    sky: SkyMap,
    /// The fields veined stone is drawn from, and how they are read.
    vein_noise: wgpu::TextureView,
    masks: LightMasks,
    area_tables: wgpu::TextureView,
    vein_sampler: wgpu::Sampler,
    ssao: Option<crate::ssao::Ssao>,
    shafts: Option<crate::shafts::Shafts>,
    dof: Option<crate::dof::Dof>,
    /// How things move across the picture, and what is made of it: made when a world first asks.
    motion: Option<Motion>,
    /// Drawn for a headset's eyes, whichever way they are drawn.
    headset: bool,
    /// Which part of a captured picture is being drawn (`Environment::temporal`).
    part: u32,
    particles: Option<crate::particles::Particles>,
    gas: Option<crate::gas::GasPass>,
    /// The ray-traced scene, on devices with ray queries.
    rt: Option<SceneTlas>,
    /// What reflections need of all that rays can meet, made when a world first asks for traced ones.
    hits: Option<HitBook>,
    /// Light gathered by rays (`RayTracing::bounce` and `lamps`), made when a world first asks for it.
    cast: Option<CastPass>,
    /// A texel to bind where there is none.
    no_cast: [wgpu::TextureView; 2],
    /// Traces a frame's light (with `rt`).
    trace: Option<TracePass>,
    /// What distance fields know of the scene, where the device can read them.
    fields: Option<Fields>,
    /// Finely made models, and whether the frame draws them by clusters (`Environment::fine_models`).
    fine: Option<crate::fine::Fine>,
    fine_models: bool,
    /// The sun's shadow in squares, made when a world first asks for it (`Environment::sharp_shadows`), and what stands
    /// in for it until then: `None` where the GPU can't do it.
    pages: Option<crate::pages::Pages>,
    no_pages: Option<[wgpu::TextureView; 2]>,
    /// Pictures too large to hold whole, made when one first shows, what stands in for them until then (`None` where the
    /// GPU can't do it), and which of the two `frame_bg` holds.
    mosaics: Option<crate::mosaic::Mosaics>,
    no_mosaics: Option<crate::mosaic::NoMosaics>,
    mosaics_bound: bool,
    /// The ID pass, made on the first [`Renderer::capture_ids`].
    ids: Option<ids::IdPass>,
    /// Timestamps around every pass (off on devices without timestamp queries).
    timer: crate::timing::GpuTimer,
    /// How much smaller the scene is drawn to keep up (`Environment::frame_ms`).
    pace: Pace,
    /// Frames are drawn to be timed ([`Renderer::bench`]), whatever time they may take.
    measuring: bool,
    pub stats: FrameStats,
    /// Set for the length of [`Renderer::render_stereo`].
    stereo: Option<StereoFrame>,
    /// What the next renders show (default: the lit image).
    pub debug: DebugView,
    /// The subject's size in metres, which sets the range of [`DebugView::Curvature`]: a bend
    /// whose radius is this size over 40 reads mid-light, at any scale (default 1).
    pub debug_scale: f32,
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

/// How many texels across the vein noise is, and how far it reaches in the stone's own
/// measure before it repeats (`scene.wgsl` has the same reach).
pub(crate) const VEIN_NOISE_SIZE: u32 = 64;

/// The four slow fields veined stone is drawn from, in one 3D texture that repeats: in red how
/// far the main veins wander, in green how far the fine ones do, in blue where veins show and
/// where they fade out, in alpha the stone's clouding. The scene shader takes one filtered
/// sample of this and cuts the veins' lines from it. It used to work the fields out for every
/// pixel, thirteen noises of eight hashes each, which on a phone was a third of the frame.
///
/// Each field is noise summed over octaves on a lattice that wraps, so the texture repeats
/// without a seam. The lattice sizes are whole numbers of cells across the texture, chosen
/// close to the frequencies the shader used.
fn vein_noise(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::TextureView, wgpu::Sampler) {
    let (n, texels) = (VEIN_NOISE_SIZE, vein_texels());
    let size = wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("vein noise"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        texels,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
        size,
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("vein noise"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (texture.create_view(&Default::default()), sampler)
}

/// What that texture holds: four fields a texel, `VEIN_NOISE_SIZE` a side.
pub(crate) fn vein_texels() -> &'static [u8] {
    static MADE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    MADE.get_or_init(make_vein_texels)
}

fn make_vein_texels() -> Vec<u8> {
    let n = VEIN_NOISE_SIZE;
    // A random value at a lattice point; the lattice is `cells` across and wraps.
    let at = |x: i32, y: i32, z: i32, cells: i32, seed: u32| -> f32 {
        let wrap = |v: i32| v.rem_euclid(cells) as u32;
        let mut h = wrap(x).wrapping_mul(0x9E37_79B1)
            ^ wrap(y).wrapping_mul(0x85EB_CA6B)
            ^ wrap(z).wrapping_mul(0xC2B2_AE35)
            ^ seed.wrapping_mul(0x27D4_EB2F);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297A_2D39);
        h ^= h >> 15;
        (h >> 8) as f32 / 16_777_216.0
    };
    // Smooth value noise at `p` (0..1 across the texture) on a lattice of `cells`.
    let noise = |p: [f32; 3], cells: i32, seed: u32| -> f32 {
        let q = p.map(|c| c * cells as f32);
        let i = q.map(|c| c.floor() as i32);
        let u = [0, 1, 2].map(|k| {
            let f = q[k] - q[k].floor();
            f * f * (3.0 - 2.0 * f)
        });
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let corner = |dx: i32, dy: i32, dz: i32| at(i[0] + dx, i[1] + dy, i[2] + dz, cells, seed);
        lerp(
            lerp(lerp(corner(0, 0, 0), corner(1, 0, 0), u[0]), lerp(corner(0, 1, 0), corner(1, 1, 0), u[0]), u[1]),
            lerp(lerp(corner(0, 0, 1), corner(1, 0, 1), u[0]), lerp(corner(0, 1, 1), corner(1, 1, 1), u[0]), u[1]),
            u[2],
        )
    };
    // Octaves, each twice as fine and half as strong: 0..(1 - 0.5^octaves).
    let fbm = |p: [f32; 3], cells: i32, octaves: u32, seed: u32| -> f32 {
        (0..octaves).map(|k| 0.5f32.powi(k as i32 + 1) * noise(p, cells << k, seed + k)).sum()
    };
    let mut texels = Vec::with_capacity((n * n * n * 4) as usize);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = [x, y, z].map(|c| (c as f32 + 0.5) / n as f32);
                // The texture reaches two of the stone's units: 3 cells across it is 1.5 a unit.
                let main = fbm(p, 3, 4, 10) / 0.9375;
                let fine = fbm(p, 6, 3, 20) / 0.875;
                let presence = noise(p, 2, 30);
                let cloud = fbm(p, 2, 4, 40) / 0.9375;
                texels.extend([main, fine, presence, cloud].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
            }
        }
    }
    texels
}

impl Renderer {
    pub fn new(gpu: &Gpu) -> Renderer {
        velay_assets::read_heights_for_terrains();
        let mut renderer = Self::with_scene_shader(gpu, include_str!("shaders/scene.wgsl"));
        renderer.start_warm(gpu);
        renderer
    }

    /// A renderer whose scene shader no device has compiled before, for timing a game's first
    /// launch (`examples/cold_start.rs`): `salt` moves a digit of pi too small to see.
    #[doc(hidden)]
    pub fn new_uncompiled(gpu: &Gpu, salt: u32) -> Renderer {
        let source = include_str!("shaders/scene.wgsl").replace("3.14159265", &format!("3.14{:04}", salt % 10_000));
        Self::with_scene_shader(gpu, Box::leak(source.into_boxed_str()))
    }

    fn with_scene_shader(gpu: &Gpu, scene_source: &'static str) -> Renderer {
        let device = &gpu.device;
        let common = concat!(include_str!("shaders/common.wgsl"), "\n", include_str!("shaders/cloud_map.wgsl"));
        // With ray queries the scene shader traces (rt.wgsl, which needs the extension enabled
        // at the top of the module); without, the same calls resolve to stubs.
        let ray_tracing = gpu.ray_tracing();
        // A simulator's GPU has no cube array textures: there every part of the shader for baked
        // reflections is left out, or none of it would build.
        let cube_arrays =
            gpu.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::CUBE_ARRAY_TEXTURES);
        let mut all = LeanKey::ALL;
        if !cube_arrays {
            all.frame &= !LeanKey::MIRRORS;
        }
        let (enable, rt_source) = if ray_tracing {
            ("enable wgpu_ray_query;\n", RAYS_TAIL)
        } else {
            ("", include_str!("shaders/rt_off.wgsl"))
        };
        // Distance fields need a list of things and two more pictures in the shader that draws everything.
        let most = device.limits();
        let fielding = gpu.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            && most.max_sampled_textures_per_shader_stage >= 17 + if ray_tracing { 4 } else { 2 }
            && most.max_storage_buffers_per_shader_stage >= 8;
        let field_source = fielding.then_some(if ray_tracing { FIELDS_TAIL_BY_RAYS } else { FIELDS_TAIL });
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{enable}{common}\n{}\n{rt_source}", scene_variant(scene_source, all)).into(),
            ),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/common.wgsl"), "\n", include_str!("shaders/shadow.wgsl")).into(),
            ),
        });
        let res = Resources::new(device, &gpu.queue);

        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let v = wgpu::ShaderStages::VERTEX;
        let mut frame_entries = vec![
            uniform_entry(0, vf, false),
            storage_entry(1, vf),
            storage_entry(2, v),
            // Read per fragment too: the space a solid pattern is laid in (`PatternSpace`).
            storage_entry(3, vf),
            storage_entry(6, v),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        if ray_tracing {
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
                count: None,
            });
            for binding in [23, 24] {
                frame_entries.push(wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
            }
        }
        if ray_tracing || fielding {
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        if fielding {
            frame_entries.push(storage_entry(25, wgpu::ShaderStages::FRAGMENT));
        }
        // And the sun's shadow in squares needs two more pictures.
        let paging = gpu.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            && most.max_sampled_textures_per_shader_stage >= 19 + if ray_tracing { 4 } else { fielding as u32 * 2 };
        if paging {
            for (binding, sample_type, view_dimension) in [
                (26, wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2),
                (27, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
            ] {
                frame_entries.push(wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
                    count: None,
                });
            }
        }
        // Large pictures need two pictures more, and a list that the shader of every pixel may write to.
        let tiling =
            gpu.adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
                && most.max_sampled_textures_per_shader_stage
                    >= 19 + paging as u32 * 2 + if ray_tracing { 4 } else { fielding as u32 * 2 }
                && most.max_storage_buffers_per_shader_stage >= 9;
        if tiling {
            for (binding, sample_type, view_dimension) in [
                (28, wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2),
                (29, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2Array),
            ] {
                frame_entries.push(wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
                    count: None,
                });
            }
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 30,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        // The slow fields veined stone is drawn from (see `vein_noise`).
        frame_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 12,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        });
        frame_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 13,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        frame_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        for binding in 15..=17 {
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            });
        }
        // The profiles and cookies of lights, and the tables a glowing rectangle is worked out from.
        for binding in 18..=19 {
            frame_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            });
        }
        // The lamps past those in the uniforms, and the cells they are found by.
        for binding in 21..=22 {
            frame_entries.push(storage_entry(binding, wgpu::ShaderStages::FRAGMENT));
        }
        // Rooms as their polished surfaces mirror them.
        let mirror_entry = wgpu::BindGroupLayoutEntry {
            binding: 20,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::CubeArray,
                multisampled: false,
            },
            count: None,
        };
        frame_entries.extend(cube_arrays.then_some(mirror_entry));
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &frame_entries,
        });
        let (vein_noise, vein_sampler) = vein_noise(device, &gpu.queue);
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[
                uniform_entry(0, v, true),
                storage_entry(1, v),
                storage_entry(2, v),
                storage_entry(3, v),
                storage_entry(6, v),
            ],
        });

        let pipeline_layout = |layouts: &[Option<&wgpu::BindGroupLayout>], label| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                immediate_size: 0,
            })
        };
        // What fog reads of the same: the lights, their shadows and what they shine through.
        let air_entries: Vec<_> = frame_entries
            .iter()
            .filter(|e| AIR_BINDINGS.contains(&e.binding))
            .map(|e| wgpu::BindGroupLayoutEntry { visibility: wgpu::ShaderStages::COMPUTE, ..*e })
            .collect();
        let air_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame, for the air"),
            entries: &air_entries,
        });
        let scene_pl = pipeline_layout(&[Some(&frame_layout), Some(&res.material_layout)], "scene");
        let glass_layout = crate::glass::layout(device);
        let glass_pl =
            pipeline_layout(&[Some(&frame_layout), Some(&res.material_layout), Some(&glass_layout)], "glass");
        // The frame's 10 textures, a material's 5, the picture behind and the fog; and what is traced.
        let reads = 17 + if ray_tracing { 4 } else { fielding as u32 * 2 };
        let glass_fog_pl = (device.limits().max_sampled_textures_per_shader_stage >= reads).then(|| {
            let fog = crate::fog::layout_before(device);
            pipeline_layout(
                &[Some(&frame_layout), Some(&res.material_layout), Some(&glass_layout), Some(&fog)],
                "glass in fog",
            )
        });
        // The water pass binds the mirrored view alone; the sky its picture. Shadow
        // catchers read no maps.
        let water_pl = pipeline_layout(&[Some(&frame_layout), Some(&res.texture_layout)], "water");
        let frame_pl = pipeline_layout(&[Some(&frame_layout)], "frame only");
        let shadow_pl = pipeline_layout(&[Some(&shadow_layout)], "shadow");

        let kit = PipelineKit {
            scene_shader,
            head: format!("{enable}{common}\n"),
            scene_source,
            rt_source,
            field_source,
            field_shader: OnceLock::new(),
            whole_parts: all.frame,
            fielded: false.into(),
            scene_pl,
            glass_pl,
            glass_fog_pl,
            water_pl,
            frame_pl,
        };
        let pipes = ScenePipelines::new(DEFAULT_SAMPLES);
        // 1 and 4 samples work everywhere; 2 only where the device says so for both formats.
        let two_samples = device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && [HDR_FORMAT, DEPTH_FORMAT]
                .iter()
                .all(|f| gpu.adapter.get_texture_format_features(*f).flags.sample_count_supported(2));
        log::info!(
            "renderer: 2 samples a pixel {}",
            if two_samples { "available" } else { "not available (falls back to 4)" }
        );
        let uniform = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_buf = uniform("frame", std::mem::size_of::<FrameUniform>() as u64);
        let mirror_frame_buf = uniform("mirror frame", std::mem::size_of::<FrameUniform>() as u64);
        let mirror_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mirror"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // One slot per cascade, one for the camera's view (the trace pass's depth), then one per
        // lamp shadow map.
        let cascade_buf = uniform("cascades", CASCADE_STRIDE * (CASCADES + 1 + LAMP_LAYERS) as u64);

        // Full size once a sun casts (`render`); until then a texel each, to bind.
        let (shadow_layers, shadow_array) = shadow_maps(device, 1);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let ui = UiPass::new(device, &res);
        let sky = SkyMap::new(device, &res.texture_layout);
        Renderer {
            ui,
            res,
            vein_noise,
            masks: LightMasks::new(device, &gpu.queue),
            area_tables: crate::masks::area_tables(device, &gpu.queue),
            vein_sampler,
            frame_layout,
            glass: None,
            covered: None,
            cull_works: crate::cull::CullPass::works(gpu),
            live: None,
            live_works: crate::live::LivePass::works(gpu),
            lively: false,
            masks_epoch: 0,
            hid: false,
            glass_layout,
            fog: None,
            air_layout,
            air_bg: None,
            shadow_layout,
            pipes,
            other_pipes: FxHashMap::default(),
            lean: FxHashMap::default(),
            lean_shaders: FxHashMap::default(),
            direct_catchers: FxHashMap::default(),
            silhouettes: FxHashMap::default(),
            direct_msaa: None,
            direct: false,
            panel_ms: 0.0,
            panel_budget_ms: None,
            texture_keep: None,
            textures_swept: None,
            models_swept: 0,
            panels_waiting: Vec::new(),
            panel_mips_ms: 0.0,
            slowest_panel: None,
            capturing: false,
            film_at: 0.0,
            kit: std::sync::Arc::new(kit),
            warming: None,
            drawn: None,
            samples: DEFAULT_SAMPLES,
            two_samples,
            depth_pipes: DepthPipelines { shader: shadow_shader, layout: shadow_pl, built: Default::default() },
            post: PostFx::new(device),
            frame_buf,
            cascade_buf,
            instance_buf: Storage::new(device, "instances", 64 * 1024),
            index_buf: Storage::new(device, "draw indices", 16 * 1024),
            joint_buf: Storage::new(device, "joints", 16 * 1024),
            morph_generation: 0,
            frame_bg: None,
            mirror_frame_buf,
            mirror_frame_bg: None,
            mirror_targets: None,
            mirror_sampler,
            shadow_bg: None,
            shadow_layers,
            shadow_drawn: [None; CASCADES],
            shadows_made: false,
            lamp_maps: LampMaps::new(device, 0),
            scene_only: false,
            probes: crate::probes::ProbeMaps::new(device, &gpu.queue),
            mirrors: crate::mirrors::Mirrors::new(device, cube_arrays),
            glance: None,
            glance_covers: None,
            over: None,
            still: Still::default(),
            mist: None,
            weather: None,
            water: None,
            near: None,
            skin: None,
            fine_edges: None,
            still_on: true,
            lights_skipped: 0,
            crowd: Default::default(),
            crowd_lamps: Storage::new(device, "crowd of lamps", 256),
            crowd_cells: Storage::new(device, "cells of lamps", 256),
            shadow_array,
            shadow_sampler,
            targets: None,
            scratch: Scratch {
                pass_indices: std::iter::repeat_with(Vec::new).take(PASSES).collect(),
                pass_draws: std::iter::repeat_with(Vec::new).take(PASSES).collect(),
                ..Default::default()
            },
            belt: wgpu::util::StagingBelt::new(device.clone(), 1 << 20),
            splats: Splats::new(device, HDR_FORMAT, DEPTH_FORMAT, DEFAULT_SAMPLES),
            stats: FrameStats::default(),
            stereo: None,
            debug: DebugView::Lit,
            debug_scale: 1.0,
            env_cube: EnvCube::new(device, crate::ibl::SIZE),
            sky,
            ssao: None,
            shafts: None,
            dof: None,
            motion: None,
            headset: false,
            part: 0,
            particles: None,
            gas: None,
            rt: ray_tracing.then(|| SceneTlas::new(device, 256)),
            hits: None,
            cast: None,
            no_cast: no_cast_light(device),
            trace: (ray_tracing || fielding).then(|| TracePass::new(device)),
            fields: fielding.then(|| Fields::new(device)),
            fine: crate::fine::Fine::works(gpu).then(|| crate::fine::Fine::new(device)),
            fine_models: false,
            pages: None,
            no_pages: paging.then(|| no_pages(device)),
            mosaics: None,
            no_mosaics: tiling.then(|| crate::mosaic::NoMosaics::new(device)),
            mosaics_bound: false,
            ids: None,
            timer: crate::timing::GpuTimer::new(device, &gpu.queue),
            pace: Pace::default(),
            measuring: false,
        }
    }

    /// Whether this device times passes on the GPU (it has timestamp queries). Without them
    /// [`FrameStats::gpu_ms`] and [`Renderer::gpu_times`] stay `None`.
    pub fn gpu_timing(&self) -> bool {
        self.timer.enabled()
    }

    /// The GPU time of the newest timed frame, by stage: after a capture, that capture's frame;
    /// in a window, a frame or two behind the one just drawn.
    pub fn gpu_times(&self) -> Option<&crate::GpuTimes> {
        self.timer.latest()
    }

    /// Like [`Renderer::gpu_times`], but each timed frame comes out once: `None` until the next
    /// one's timestamps are back. For players that log every frame.
    pub fn take_gpu_times(&mut self) -> Option<crate::GpuTimes> {
        self.timer.take()
    }

    /// Uploads a mesh under an asset key, so `MeshSource::Asset { asset: key }` can draw it.
    /// Skinned meshes (with a skeleton) are drawn skinned.
    pub fn register_mesh(&mut self, gpu: &Gpu, key: &str, mesh: &MeshData) {
        self.res.register(&gpu.device, &gpu.queue, key, mesh);
        self.res.keep_registered(key, mesh);
    }

    /// The folder that relative asset paths (`assets/tree.glb`) resolve against.
    /// Re-reads a mesh asset's file on its next use if it changed, skipping the quarter-second
    /// poll (for tools that rewrite an asset and capture it straight away).
    pub fn refresh_asset(&mut self, key: &str) {
        self.res.refresh_asset(key);
    }

    pub fn set_asset_root(&mut self, root: std::path::PathBuf) {
        self.res.asset_root = Some(root);
    }

    pub fn asset_root(&self) -> Option<&std::path::Path> {
        self.res.asset_root.as_deref()
    }

    /// Whether `key` has a loaded (or registered) mesh.
    pub fn has_mesh(&self, key: &str) -> bool {
        self.res.has_asset(key)
    }

    /// Mesh and texture assets that are missing or failed to load, newest last, each as
    /// `"<asset>: <reason>"`. An asset that fails after loading once keeps drawing its last good
    /// version and stays listed here until it loads again.
    pub fn asset_errors(&self) -> Vec<String> {
        let mut e = self.res.errors();
        e.extend(self.splats.errors());
        e.extend(self.probes.error.clone());
        e.extend(self.mirrors.errors());
        e.extend(self.sky.error.clone());
        e.extend(self.masks.errors());
        e.extend(self.ui.errors().iter().cloned());
        e.extend(self.post.film.as_ref().and_then(|f| f.fx.error()));
        e
    }

    /// The number of samples a pixel this device draws with when `wanted` are asked for.
    fn samples_for(&self, wanted: u32) -> u32 {
        match wanted {
            0 | 1 => 1,
            2 if self.two_samples => 2,
            _ => 4,
        }
    }

    /// Makes the mesh pipelines in `unmade`, and with each the rest of its family
    /// ([`LeanKey::family`]), so a surface of another kind coming into view later finds its own
    /// ready. Returns how many were made. The first time a device ever sees them each takes the
    /// better part of a second to compile (a few milliseconds from then on: Metal keeps what it
    /// compiled between launches), so the shaders are compiled side by side.
    fn build_lean(&mut self, device: &wgpu::Device, unmade: Vec<LeanKey>) -> u32 {
        // By the shader they are made from, which is what takes the time.
        let mut work: Vec<(LeanKey, Vec<LeanKey>)> = Vec::new();
        for key in unmade.into_iter().flat_map(LeanKey::family) {
            if self.lean.contains_key(&key) {
                continue;
            }
            match work.iter_mut().find(|(shader, _)| *shader == key.shader()) {
                Some((_, keys)) if keys.contains(&key) => {}
                Some((_, keys)) => keys.push(key),
                None => work.push((key.shader(), vec![key])),
            }
        }
        let (kit, shaders): (&PipelineKit, _) = (&self.kit, &self.lean_shaders);
        let make = |(shader, keys): (LeanKey, Vec<LeanKey>)| {
            let module = shaders.get(&shader).cloned().unwrap_or_else(|| lean_shader(device, kit, shader));
            let pipes: Vec<_> = keys.into_iter().map(|k| (k, lean_pipeline(device, kit, &module, k))).collect();
            (shader, module, pipes)
        };
        #[cfg(target_arch = "wasm32")]
        let made: Vec<_> = work.into_iter().map(make).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let made: Vec<_> = std::thread::scope(|s| {
            let threads: Vec<_> = work.into_iter().map(|w| s.spawn(|| make(w))).collect();
            threads.into_iter().map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });
        let mut built = 0;
        for (shader, module, pipes) in made {
            self.lean_shaders.insert(shader, module);
            built += pipes.len() as u32;
            self.lean.extend(pipes);
        }
        built
    }

    /// Draws the scene with `wanted` samples a pixel from now on (`Environment::edge_samples`):
    /// 4, 2 or 1, the nearest of them this device can do. The targets follow at their next use.
    fn set_samples(&mut self, wanted: u32) {
        let samples = self.samples_for(wanted);
        if samples == self.samples {
            return;
        }
        let pipes = match self.other_pipes.remove(&samples) {
            Some(p) => p,
            None => ScenePipelines::new(samples),
        };
        let old = std::mem::replace(&mut self.pipes, pipes);
        self.other_pipes.insert(self.samples, old);
        self.splats.set_samples(samples);
        // Contact shadows and particles read the scene's depth, which is another kind of
        // texture with one sample than with several.
        if (samples > 1) != (self.samples > 1) {
            (self.ssao, self.shafts, self.particles) = (None, None, None);
        }
        // Depth of field weighs every sample of a pixel's depth, so it is built for their number.
        self.dof = None;
        self.samples = samples;
    }

    /// Whether the files the game reads can change while it runs (default on): an editor's or a
    /// development build's hot reload, or the web's late arrivals. Off, laid-out UI is kept
    /// until something in the world it is laid out from changes, instead of being laid out
    /// again every half second in case a picture or font changed on disk. A shipped native
    /// game turns it off. Off, too, a model, texture or mesh once read is never looked at on
    /// disk again (`velay_assets::set_watch_files`, process-wide).
    pub fn set_watch_files(&mut self, on: bool) {
        self.ui.watch_files = on;
        velay_assets::set_watch_files(on);
    }

    /// Spreads world-space panels drawn again over frames: once a frame has spent `ms` of CPU on
    /// them (after its first), the rest keep their old pictures until the next frame. The ones
    /// facing the eye go first, the nearest first. A headset frame is 8 to 11 ms: one change
    /// that touches many panels (a cube's six faces, a tap's highlight across them) drew them
    /// all in one frame, 40 ms on a Quest 3, and the headset showed the old frame five times
    /// over. Off by default, so a capture shows every panel as the world has it.
    pub fn set_panel_budget(&mut self, ms: Option<f32>) {
        self.panel_budget_ms = ms;
    }

    /// Lets go of a picture read from a file once nothing in the world has named it for `keep`
    /// (a page left, a skin changed), and reads it again when something does. Off by default:
    /// reading one back takes some milliseconds, which a headset's frame doesn't have. A phone,
    /// where the system closes the apps that hold the most memory first, turns it on.
    pub fn set_texture_keep(&mut self, keep: Option<std::time::Duration>) {
        self.texture_keep = keep;
    }

    /// Whether the finer levels of pictures are read away from the frame, which goes on with what there is
    /// until they are in (`Environment::texture_memory_mb`): for a game being played. Off by default, so
    /// a capture shows everything as fine as it is seen.
    pub fn set_stream_in_background(&mut self, on: bool) {
        self.res.streaming.in_background = on;
    }

    /// Bytes on the GPU of the models read from files, and how many models that is
    /// (`Environment::model_memory_mb`).
    pub fn file_models(&self) -> (u64, usize) {
        self.res.file_models()
    }

    /// How many models were read ahead for levels that are coming (`velay_core::Coming`) and wait to be seen.
    pub fn models_ready(&mut self) -> usize {
        self.res.models_ready()
    }

    /// See `Environment::model_memory_mb`.
    fn free_unnamed_models(&mut self, world: &World) {
        let given = world.view::<Environment>().values().first().map_or(0.0, |e| e.model_memory_mb);
        // (Now and then: what is let go a moment late does no harm.)
        self.models_swept += 1;
        if given.is_nan() || given <= 0.0 || !self.models_swept.is_multiple_of(32) {
            return;
        }
        let budget = (given as f64 * (1 << 20) as f64) as u64;
        if self.res.file_models().0 <= budget {
            return;
        }
        let renderers = world.view::<MeshRenderer>();
        let named: rustc_hash::FxHashSet<&str> = renderers
            .values()
            .iter()
            .filter_map(|r| match &r.mesh {
                MeshSource::Asset { asset } => Some(asset.as_str()),
                MeshSource::Primitive(_) => None,
            })
            .collect();
        self.res.free_models_over(budget, |key| named.contains(key));
        velay_assets::forget_meshes_over(budget as usize);
    }

    /// How many textures read from files are held.
    pub fn file_textures(&self) -> usize {
        self.res.file_textures()
    }

    /// See [`Renderer::set_texture_keep`]. Looked at four times over the time a texture is kept.
    fn free_unnamed_textures(&mut self, world: &World) {
        let Some(keep) = self.texture_keep else { return };
        if self.textures_swept.is_some_and(|t| t.elapsed() < keep / 4) {
            return;
        }
        self.textures_swept = Some(web_time::Instant::now());
        let mut named: rustc_hash::FxHashSet<String> = Default::default();
        for (_, im) in world.view::<velay_core::UiImage>().iter() {
            named.insert(im.texture.clone());
            named.insert(im.mask.clone());
        }
        named.extend(world.view::<velay_core::UiPanel>().iter().map(|(_, p)| p.texture.clone()));
        named.extend(world.view::<MeshRenderer>().iter().filter_map(|(_, m)| m.material.texture.clone()));
        named.extend(
            world
                .view::<MeshRenderer>()
                .iter()
                .filter_map(|(_, m)| m.material.surface.as_ref()?.relief.as_ref().map(|r| r.map.clone())),
        );
        for (_, d) in world.view::<velay_core::Decal>().iter() {
            named.extend(d.material.texture.clone());
            named.extend(d.material.surface.as_ref().and_then(|s| Some(s.relief.as_ref()?.map.clone())));
        }
        for (_, p) in world.view::<velay_core::ParticleEmitter>().iter() {
            named.extend(p.picture.as_ref().map(|p| Resources::sprite_slot(&p.texture)));
        }
        named.extend(world.view::<velay_core::Sprite>().iter().map(|(_, s)| Resources::sprite_slot(&s.texture)));
        self.res.free_unnamed(keep, |key| named.contains(key));
    }

    /// Whether the last frame was drawn straight into its target, tone mapped as it was shaded,
    /// with no HDR image or full-screen pass after the scene (see `render`).
    pub fn drew_direct(&self) -> bool {
        self.direct
    }

    /// The multisampled image a direct frame of `w`×`h` in `format` draws into.
    fn ensure_direct_msaa(&mut self, device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) {
        let samples = self.samples;
        if self.direct_msaa.as_ref().is_some_and(|d| d.0 == (w, h) && d.1 == samples && d.2 == format) {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("direct msaa"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
            view_formats: &[],
        });
        self.direct_msaa = Some(((w, h), samples, format, tex.create_view(&Default::default())));
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, w: u32, h: u32, wants: Wants, finished: Option<(u32, u32)>) {
        let samples = self.samples;
        let wants = self.targets.as_ref().map_or(wants, |t| wants.and(t.wants));
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.size == (w, h) && t.samples == samples && t.wants == wants && t.finished == finished)
        {
            return;
        }
        let tex = |label, format, samples, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
        // Resolved within its pass and never read back, so a tile GPU (a phone's, a headset's)
        // needs no memory for it: at 4 samples, 32 bytes for every pixel of the screen.
        let tile = ra | wgpu::TextureUsages::TRANSIENT_ATTACHMENT;
        // Copied out of and back into for a still frame (`Still`).
        let hdr_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: ra
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hdr_resolve = hdr_texture.create_view(&Default::default());
        match (finished, &mut self.motion) {
            (Some(out), Some(motion)) => {
                let picture = motion.resize(device, (w, h), out, HDR_FORMAT, DEPTH_FORMAT);
                self.post.resize(device, &picture, out.0, out.1, wants.bloom, wants.painterly);
            }
            (_, motion) => {
                if let Some(m) = motion {
                    m.release();
                }
                self.post.resize(device, &hdr_resolve, w, h, wants.bloom, wants.painterly);
            }
        }
        let read = ra | wgpu::TextureUsages::TEXTURE_BINDING;
        let read = if wants.glass { read | wgpu::TextureUsages::COPY_SRC } else { read };
        let depth = tex("depth", DEPTH_FORMAT, samples, if wants.depth { read } else { tile });
        if wants.ssao {
            let ssao = self.ssao.get_or_insert_with(|| crate::ssao::Ssao::new(device, HDR_FORMAT, samples > 1));
            ssao.resize(device, &depth, w, h);
        }
        if wants.screen_reflections {
            let glance =
                self.glance.get_or_insert_with(|| crate::glance::Glance::new(device, HDR_FORMAT, DEPTH_FORMAT));
            glance.resize(device, (w, h));
            let kit = &self.kit;
            self.glance_covers.get_or_insert_with(|| covers(device, kit));
        }
        if wants.shafts {
            let shafts = self.shafts.get_or_insert_with(|| crate::shafts::Shafts::new(device, HDR_FORMAT, samples > 1));
            shafts.resize(w, h);
        }
        if wants.particles {
            let particles =
                self.particles.get_or_insert_with(|| crate::particles::Particles::new(device, HDR_FORMAT, samples > 1));
            particles.resize(device, &depth);
        }
        if wants.dof {
            let dof = self
                .dof
                .get_or_insert_with(|| crate::dof::Dof::new(device, HDR_FORMAT, samples, crate::dof::default_taps()));
            dof.resize(device, &hdr_resolve, &depth, w, h);
        }
        let hdr_msaa = (samples > 1).then(|| tex("hdr msaa", HDR_FORMAT, samples, tile));
        self.targets =
            Some(Targets { size: (w, h), samples, wants, finished, hdr_msaa, hdr_resolve, hdr_texture, depth });
        if let Some(water) = &mut self.water {
            water.forget_targets();
        }
        if let Some(near) = &mut self.near {
            near.forget_targets();
        }
        if let Some(skin) = &mut self.skin {
            skin.forget_targets();
        }
        if let Some(fog) = &mut self.fog {
            fog.forget_targets();
        }
        if let Some(glass) = &mut self.glass {
            glass.forget_targets();
        }
        // New targets hold nothing: the depth a kept frame's particles read is gone with them.
        self.still.forget();
    }

    /// Gathers every visible `MeshRenderer` into instances grouped by (model, part, texture).
    /// Returns the scene bounds and how many renderers had no mesh.
    /// `traced`: `None` when this frame traces nothing; otherwise static casters go into the
    /// ray-traced scene, and, if `shadows`, stay out of the shadow maps. With `looks` what
    /// casts none goes in too.
    fn gather(
        &mut self,
        gpu: &Gpu,
        world: &World,
        traced: Option<Rays>,
        fielded: Option<bool>,
        lod: LodView,
    ) -> (Vec3, Vec3, u32) {
        let Renderer { res, scratch: s, mosaics, no_mosaics, .. } = self;
        let given = world.view::<Environment>().values().first().map_or(0.0, |e| e.texture_memory_mb);
        res.streaming.begin((given > 0.0).then_some((given as f64 * (1 << 20) as f64) as u64));
        let streams = res.streaming.on();
        res.frame += 1;
        if res.streaming.in_background {
            let coming = world.resource::<velay_core::Coming>().map(|c| c.meshes.clone());
            res.read_ahead(coming.as_deref().unwrap_or_default());
        }
        let plain_surface = velay_core::Surface::default();
        if let Some(m) = mosaics {
            m.begin(&gpu.queue);
        }
        let figure_shade = world.view::<Environment>().values().first().and_then(|e| e.figure_shade);
        s.traced.clear();
        s.hit_parts.clear();
        for b in &mut s.buckets {
            b.items.clear();
        }
        s.instances.clear();
        s.spheres.clear();
        s.casts.clear();
        s.nths.clear();
        s.lamp_casts.clear();
        s.fines.clear();
        s.joints.clear();
        s.finer.clear();
        s.parent_cache.clear();
        s.figures.clear();
        s.shaders.clear();
        s.mirror = None;
        s.painted = false;
        s.glass = false;
        s.mirror_parts.clear();
        s.catcher_parts.clear();
        s.silhouette_parts.clear();
        let mirror_entity = world.view::<Reflection>().iter().find(|(_, m)| m.visible).map(|(e, m)| (e, m.clone()));
        // Joint 0 is the identity, so a stray zero offset never reads garbage.
        s.joints.push(Mat4::IDENTITY.to_cols_array());

        let transforms = world.view::<Transform>();
        let parents = world.view::<Parent>();
        let poses = world.view::<Pose>();
        let morphs = world.view::<MorphWeights>();
        let renderers = world.view::<MeshRenderer>();
        let figure_lights = world.view::<FigureLight>();
        let lamps = world.view::<Light>();
        let sways = world.view::<Sway>();
        let mut air = world.view::<Environment>().values().first().map(|e| e.wind.clone()).unwrap_or_default();
        air.strength *=
            1.0 + world.view::<velay_core::Weather>().values().first().map_or(0.0, |w| w.now.gusts.max(0.0));
        // Where something treads on what sways, or lately did: how wide, and how much of it is left.
        let trodden: Vec<Trod> = world
            .view::<velay_core::Treads>()
            .iter()
            .filter(|(_, t)| t.radius > 0.0)
            .flat_map(|(e, t)| {
                let at = global_matrix(e, &transforms, &parents, &mut s.parent_cache).w_axis.truncate();
                let left = |ago: f32| (1.0 - ago / t.recover.max(1e-3)).clamp(0.0, 1.0);
                let was = t.trail.iter().map(move |p| (Vec3::new(p[0], p[1], p[2]), left(p[3])));
                std::iter::once((at, 1.0))
                    .chain(was)
                    .map(|(at, left)| Trod { by: e, at, radius: t.radius, left })
                    .collect::<Vec<_>>()
            })
            .collect();
        // The ground each track covers, outside which a field of grass needn't be held against it.
        let mut tracks: Vec<(EntityId, Vec2, Vec2)> = Vec::new();
        for t in &trodden {
            let (at, out) = (Vec2::new(t.at.x, t.at.z), Vec2::splat(t.radius * 1.5));
            match tracks.last_mut().filter(|l| l.0 == t.by) {
                Some((_, lo, hi)) => (*lo, *hi) = (lo.min(at - out), hi.max(at + out)),
                None => tracks.push((t.by, at - out, at + out)),
            }
        }
        let geometry = world.view::<MeshGeometry>();
        // The spaces solid patterns are laid in, each with its matrix's place in `joints`.
        let pattern_spaces: Vec<(EntityId, u32)> = world
            .view::<PatternSpace>()
            .entities()
            .iter()
            .map(|&e| {
                let into = global_matrix(e, &transforms, &parents, &mut s.parent_cache).inverse();
                s.joints.push(into.to_cols_array());
                (e, s.joints.len() as u32 - 1)
            })
            .collect();
        let cloths = world.view::<velay_core::Cloth>();
        let liquids = world.view::<velay_core::Liquid>();
        // (Once it runs, or is gone, it is drawn by its geometry.)
        let ended: Vec<EntityId> =
            s.sheets.keys().copied().filter(|e| !cloths.contains(*e) || geometry.contains(*e)).collect();
        for e in ended {
            s.sheets.remove(&e);
            res.unregister(&format!("cloth:{}", e.0));
        }
        for seen in s.geometry.values_mut() {
            seen.1 = false;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut missing = 0;
        // Consecutive renderers usually share a mesh and texture; skip the lookups when they do.
        let mut last_mesh: Option<(&MeshSource, Option<u32>)> = None;
        let mut last_tex: Option<(&str, u32)> = None;
        let mut last_set: Option<(Maps, u32)> = None;
        let mut last_bucket: ((u32, u16, u32, u8), u32) = ((u32::MAX, 0, 0, 0), 0);
        // Renderers and transforms are usually stored in the same entity order (spawned
        // together), so the transform is found by walking a cursor instead of hashing.
        let t_ents = transforms.entities();
        let t_vals = transforms.values();
        let mut delta: isize = 0;
        let parented = !parents.is_empty();

        // A terrain and a road are drawn whether or not they have a renderer.
        let bare = crate::land::without_renderer(world);
        s.lands.begin();
        s.settled.begin();
        let scatters = world.view::<velay_core::Scatter>();
        let emitters = world.view::<velay_core::ParticleEmitter>();
        s.births.sweep();
        let any_land = !bare.is_empty()
            || !world.view::<velay_core::LightMap>().is_empty()
            || sways.iter().any(|(_, s)| s.branches > 0.0)
            || !world.view::<velay_core::Terrain>().is_empty()
            || !world.view::<velay_core::Road>().is_empty()
            || !world.view::<velay_core::Trim>().is_empty()
            || !world.view::<velay_core::Displace>().is_empty();

        let ranges = world.view::<velay_core::DrawDistance>();
        let billboards = world.view::<velay_core::Billboard>();
        let (impostors, sun) = (world.view::<velay_core::Impostor>(), s.to_sun);
        let viewer = lod.viewer();
        let decals = !world.view::<velay_core::Decal>().is_empty();
        // What is part gone with distance, which what lies on it is too.
        let mut fading: FxHashMap<EntityId, Shown> = FxHashMap::default();
        // What they can lie on.
        let mut met: Vec<crate::decals::Met> = Vec::new();

        let most = gpu.device.limits().max_storage_buffer_binding_size as usize / std::mem::size_of::<InstanceData>();
        let mut crowded = false;
        for (i, (e, r)) in renderers.iter().chain(bare.iter().map(|(e, r)| (*e, r))).enumerate() {
            if !r.visible {
                continue;
            }
            // How much of it its distance leaves, where all of it stands in one place.
            // (A scatter's own range counts for each of its things.)
            let mut scattered = None;
            let mut shown = Shown::Whole;
            for (r, whose) in velay_core::draw_ranges(e, &ranges, &parents) {
                if whose == e && scatters.contains(e) {
                    scattered = Some(r);
                    continue;
                }
                let at = global_matrix(whose, &transforms, &parents, &mut s.parent_cache).w_axis.truncate();
                shown = shown.and(r.at(viewer.distance(at)));
            }
            if shown == Shown::No {
                continue;
            }
            if decals && shown != Shown::Whole {
                fading.insert(e, shown);
            }
            let faces = if billboards.is_empty() { None } else { billboards.get(e) };
            let pictured = if impostors.is_empty() { None } else { impostors.get(e) };
            // The pieces a terrain or a road is drawn in, and the places a scatter stands.
            let land = if any_land { s.lands.models_of(res, (&gpu.device, &gpu.queue), world, e) } else { None };
            // (A mesh shaped by a height map comes the same way, and is a thing like any other.)
            let on_land = land.is_some() && (world.has::<velay_core::Terrain>(e) || world.has::<velay_core::Road>(e));
            let scatter = if scatters.is_empty() { None } else { scatters.get(e) };
            // (Or each particle of an emitter whose particles it is: these are places in the world.)
            let thrown = if emitters.is_empty() { None } else { emitters.get(e).filter(|p| p.solid) };
            let places = match thrown {
                Some(p) => {
                    let mut at = |e| global_matrix(e, &transforms, &parents, &mut s.parent_cache);
                    let own = at(e);
                    let births = s.births.of(world, p, res, at);
                    Some(std::sync::Arc::new(crate::particles::solids(p, own, &births)))
                }
                None => scatter.and_then(|_| velay_core::scattered(world, e)),
            };
            let mut nth = 0;
            for piece in 0..land.as_ref().map_or(1, |l| l.len()) {
                // Geometry the game built stands in for the renderer's mesh: uploaded under a key of
                // its own when it is new or its version has changed.
                let own_geometry = (land.is_none() && !geometry.is_empty()).then(|| geometry.get(e)).flatten();
                // A cloth in a world that hasn't run hangs as it was cut, and a box is as full as it was filled.
                let hanging = (own_geometry.is_none() && (cloths.contains(e) || liquids.contains(e)))
                    .then(|| velay_core::laid_out_at_first(world, e))
                    .flatten();
                let model_id = match last_mesh {
                    _ if land.is_some() => {
                        let asset = land.as_ref().unwrap()[piece].clone();
                        res.model_for(&gpu.device, &gpu.queue, &MeshSource::Asset { asset })
                    }
                    _ if hanging.is_some() => {
                        let key = format!("cloth:{}", e.0);
                        let sheet = hanging.as_ref().unwrap();
                        if s.sheets.get(&e).is_none_or(|k| !std::sync::Arc::ptr_eq(k, sheet)) {
                            res.register(&gpu.device, &gpu.queue, &key, sheet);
                            s.sheets.insert(e, sheet.clone());
                        }
                        res.model_for(&gpu.device, &gpu.queue, &MeshSource::Asset { asset: key })
                    }
                    _ if own_geometry.is_some() => {
                        let g = own_geometry.unwrap();
                        // The arrays are fingerprinted only when the version changes.
                        let made = (g.version, g.smooth_deg.to_bits());
                        let known = s.geometry.get(&e).copied();
                        let print = match known {
                            Some((version, _, print)) if version == made => print,
                            _ => geometry_print(g),
                        };
                        if known.is_none_or(|k| k.2 != print) {
                            if let Some(k) = known {
                                release_geometry(res, &mut s.geometry_users, k.2);
                            }
                            *s.geometry_users.entry(print).or_insert(0) += 1;
                        }
                        let key = geometry_key(print);
                        if !res.has_asset(&key) {
                            let mesh = MeshData {
                                positions: g.positions.clone(),
                                normals: g.normals.clone(),
                                uvs: g.uvs.clone(),
                                colors: if g.colors.len() == g.positions.len() { g.colors.clone() } else { Vec::new() },
                                indices: g.indices.clone(),
                                ..Default::default()
                            };
                            let mesh = if g.smooth_deg > 0.0 { mesh.shaded(g.smooth_deg) } else { mesh };
                            res.register(&gpu.device, &gpu.queue, &key, &mesh);
                        }
                        s.geometry.insert(e, (made, true, print));
                        res.model_for(&gpu.device, &gpu.queue, &MeshSource::Asset { asset: key })
                    }
                    Some((src, id)) if *src == r.mesh => id,
                    _ => {
                        let id = res.model_for(&gpu.device, &gpu.queue, &r.mesh);
                        last_mesh = Some((&r.mesh, id));
                        id
                    }
                };
                let Some(model_id) = model_id else {
                    missing += 1;
                    continue;
                };
                let tex_override = r.material.texture.as_deref().map(|path| match last_tex {
                    Some((p, id)) if p == path => id,
                    _ => {
                        let id = res.material_texture_for(&gpu.device, &gpu.queue, path);
                        last_tex = Some((path, id));
                        id
                    }
                });
                let world_m = if parented && parents.contains(e) {
                    global_matrix(e, &transforms, &parents, &mut s.parent_cache)
                } else {
                    let at = |j: isize| (j >= 0 && (j as usize) < t_ents.len() && t_ents[j as usize] == e).then_some(j);
                    let guess = i as isize + delta;
                    match at(guess).or_else(|| at(guess + 1)).or_else(|| at(guess - 1)) {
                        Some(j) => {
                            delta = j - i as isize;
                            t_vals[j as usize].matrix()
                        }
                        None => transforms.get(e).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY),
                    }
                };
                // A replacing material resolves its map sets before the model is borrowed for the
                // part loop (creating a set needs the resources mutably).
                s.part_sets.clear();
                let from_asset = res.model(model_id).from_asset;
                // What it is made of beyond the usual: its place in `joints` (0 = nothing).
                let finer = r.material.surface.as_deref().filter(|_| r.material.silhouette.is_none());
                // A picture too large to hold whole: its own matrix there, read by the same shader.
                let mosaic = match tex_override.and_then(|id| res.mosaic(id)) {
                    Some(whole) if no_mosaics.is_some() && r.material.silhouette.is_none() => {
                        let mosaics = mosaics.get_or_insert_with(|| {
                            let mut made = crate::mosaic::Mosaics::new(&gpu.device);
                            made.begin(&gpu.queue);
                            made
                        });
                        mosaics.place(whole, &mut s.joints)
                    }
                    _ => 0,
                };
                let plain = if mosaic > 0 { Some(&plain_surface) } else { None };
                let surface = finer.or(plain).map_or(0, |f| s.finer.place(&mut s.joints, f, mosaic));
                let height = match finer.and_then(|f| f.relief.as_ref()) {
                    Some(relief) if !relief.map.is_empty() => {
                        res.material_texture_for(&gpu.device, &gpu.queue, &relief.map)
                    }
                    // (The picture of the light baked onto it lies where the heights would.)
                    _ => res.model(model_id).light.unwrap_or(WHITE),
                };
                if from_asset && r.material.keeps_asset_materials() {
                    for pi in (0..res.model(model_id).full_parts).filter(|_| height != WHITE) {
                        let mut maps = res.set_maps(res.model(model_id).parts[pi].material.set);
                        maps[4] = height;
                        s.part_sets.push(res.material_set(&gpu.device, maps));
                    }
                } else {
                    for pi in 0..res.model(model_id).full_parts {
                        let pm = &res.model(model_id).parts[pi].material;
                        // An explicit texture wins; otherwise the asset's own texture (tinted by the
                        // color). The part keeps its normal map (shape, not stuff) but not its ORM or
                        // emissive maps, which would fight the replacing material's own factors.
                        let maps = [tex_override.unwrap_or(pm.texture), pm.normal, WHITE, WHITE, height];
                        let id = match last_set {
                            Some((m, id)) if m == maps => id,
                            _ => {
                                let id = res.material_set(&gpu.device, maps);
                                last_set = Some((maps, id));
                                id
                            }
                        };
                        s.part_sets.push(id);
                    }
                }
                let model: &GpuModel = res.model(model_id);

                // Skinning: this entity's pose (or the rest pose) appended to the frame's joints.
                let mut joint_base = 0u32;
                // How much larger than at rest its pose draws any of it.
                let mut stretch = 1.0f32;
                let (llo, lhi) = match &model.skin {
                    None => model.bounds,
                    Some(skin) => {
                        joint_base = s.joints.len() as u32;
                        let pose = poses.get(e);
                        let mut blo = Vec3::splat(f32::INFINITY);
                        let mut bhi = Vec3::splat(f32::NEG_INFINITY);
                        for (j, rest) in skin.rest_skin.iter().enumerate() {
                            let m = match pose.and_then(|p| p.joints.get(j)) {
                                Some(cols) => Mat4::from_cols_array(cols),
                                None => *rest,
                            };
                            s.joints.push(m.to_cols_array());
                            let (c, rad) = skin.spheres[j];
                            if rad >= 0.0 {
                                let pc = m.transform_point3(c);
                                let scale = m
                                    .x_axis
                                    .truncate()
                                    .length()
                                    .max(m.y_axis.truncate().length())
                                    .max(m.z_axis.truncate().length());
                                if streams {
                                    let own = [rest.x_axis, rest.y_axis, rest.z_axis].map(|a| a.truncate().length());
                                    stretch = stretch.max(scale / own[0].max(own[1]).max(own[2]).max(1e-9));
                                }
                                blo = blo.min(pc - rad * scale);
                                bhi = bhi.max(pc + rad * scale);
                            }
                        }
                        if figure_shade.is_some() {
                            s.shaders.push(crate::limbs::Figure::new(
                                joint_base as usize,
                                &skin.limbs,
                                &s.joints[joint_base as usize..],
                                world_m,
                            ));
                        }
                        if blo.x.is_finite() { (blo, bhi) } else { model.bounds }
                    }
                };
                // Blend shapes: only entities with a non-zero weight pay for them (a header and their
                // weights in the joint buffer; the shader adds the deltas). Everyone else draws the
                // plain mesh through the same path.
                let mut morph_header = 0u32;
                let weights = if model.morph.is_some() { morphs.get(e) } else { None };
                let (llo, lhi) = match (&model.morph, weights) {
                    (Some(info), _) if info.swings => match sways.get(e).filter(|w| w.branches > 0.0) {
                        Some(w) => {
                            morph_header = s.joints.len() as u32;
                            let mut head = [0.0f32; 16];
                            head[1..8].copy_from_slice(&[
                                info.base as f32,
                                info.first_vertex as f32,
                                info.vertex_count as f32,
                                0.0,
                                info.stride as f32,
                                w.branches.min(4.0),
                                0.0,
                            ]);
                            s.joints.push(head);
                            // (As far as the longest can turn: `swung` in common.wgsl.)
                            let pad =
                                Vec3::splat(info.reach * (w.amount.abs() * 6.0 * w.branches.min(4.0)).min(0.7) * 2.0);
                            (llo - pad, lhi + pad)
                        }
                        None => (llo, lhi),
                    },
                    (Some(info), Some(mw)) if mw.weights.iter().take(info.targets as usize).any(|w| *w != 0.0) => {
                        morph_header = s.joints.len() as u32;
                        let mut head = [0.0f32; 16];
                        head[..6].copy_from_slice(&[
                            joint_base as f32,
                            info.base as f32,
                            info.first_vertex as f32,
                            info.vertex_count as f32,
                            info.targets as f32,
                            info.stride as f32,
                        ]);
                        s.joints.push(head);
                        let targets = info.targets as usize;
                        for c in 0..targets.div_ceil(16) {
                            s.joints.push(std::array::from_fn(|k| {
                                let t = c * 16 + k;
                                if t < targets { mw.weights.get(t).copied().unwrap_or(0.0) } else { 0.0 }
                            }));
                        }
                        // A morph moves vertices up to `reach` (scaled by the weight) past the rest bounds.
                        let wmax = mw.weights.iter().fold(0.0f32, |a, w| a.max(w.abs()));
                        let pad = Vec3::splat(info.reach * wmax);
                        (llo - pad, lhi + pad)
                    }
                    _ => (llo, lhi),
                };
                let figure_slot = match figure_lights.get(e) {
                    Some(f) if s.figures.len() < MAX_FIGURES => {
                        s.figures.push(f.clone());
                        s.figures.len() as f32
                    }
                    _ => 0.0,
                };
                let clear =
                    finer.and_then(|f| f.glass).filter(|g| g.clear > 0.0 && !r.material.unlit).map_or(0.0, |g| g.clear);
                let solid = r.material.silhouette.is_none()
                    && clear <= 0.0
                    && r.material.shadow_catcher <= 0.0
                    && r.material.opacity >= 1.0
                    && r.material.alpha_cutoff <= 0.0
                    && model.parts[..model.full_parts].iter().all(|p| p.material.alpha_cutoff <= 0.0);
                let stiff = model.skin.is_none() && morph_header == 0 && !cloths.contains(e) && !sways.contains(e);
                if decals && solid && stiff && places.is_none() && faces.is_none() {
                    let scale = Mat3::from_mat4(world_m);
                    let scale = scale.x_axis.length().max(scale.y_axis.length()).max(scale.z_axis.length());
                    met.push(crate::decals::Met {
                        entity: e,
                        piece: piece as u32,
                        model: (model_id, model.made),
                        place: world_m,
                        sphere: world_m.transform_point3((llo + lhi) * 0.5).extend((lhi - llo).length() * 0.5 * scale),
                    });
                }
                // Usually it stands in one place.
                let (one, whole) = ([Mat4::IDENTITY], world_m);
                // How fine its pictures are seen where it is nearest: pixels to a metre, and to one of its own.
                let (mut to_metre, mut to_own, mut in_view) = (0.0f32, 0.0f32, false);
                let all = places.as_ref().map_or(&one[..], |p| &p[..]);
                // Of a planting whose things are only drawn so near, or so far, the plots that hold any of those.
                let (reach, range) =
                    (scatter.map_or(0.0, |s| s.reach), scattered.filter(|r| r.to > 0.0 || r.from > 0.0));
                let planted =
                    places.as_ref().filter(|_| thrown.is_none() && !lod.ortho && (reach > 0.0 || range.is_some()));
                let plots = planted.and_then(|p| {
                    if s.plots.get(&e).is_none_or(|(of, _)| !std::sync::Arc::ptr_eq(of, p)) {
                        s.plots.insert(e, (p.clone(), crate::plots::Plots::new(p)));
                    }
                    s.plots[&e].1.as_ref()
                });
                s.picked.clear();
                match plots {
                    Some(plots) => plots.within(
                        &whole,
                        lod.eye,
                        |least, most| {
                            reach > 0.0 && least >= reach
                                || range
                                    .is_some_and(|r| r.to > 0.0 && least >= r.to || most <= r.from - r.fade.max(0.0))
                        },
                        &mut s.picked,
                    ),
                    None => s.picked.extend(0..all.len() as u32),
                }
                let first = nth;
                nth += (all.len() * model.full_parts) as u32;
                for at in 0..s.picked.len() {
                    let which = s.picked[at] as usize;
                    let place = &all[which];
                    let nth = first + (which * model.full_parts) as u32;
                    if *place == Mat4::ZERO {
                        continue;
                    }
                    let mut world_m = if thrown.is_some() { *place } else { whole * *place };
                    let mut shown = shown;
                    if let Some(r) = scattered {
                        shown = shown.and(r.at(viewer.distance(world_m.w_axis.truncate())));
                        if shown == Shown::No {
                            continue;
                        }
                    }
                    if let Some(b) = faces.filter(|_| !on_land) {
                        let own = transforms.get(e).map_or(Quat::IDENTITY, |t| t.rotation);
                        world_m = viewer.turned(world_m, own, b);
                    }
                    if !lod.ortho && land.is_some() && world.has::<velay_core::Road>(e) {
                        // A road lies a hand's breadth over its ground, which from afar is less than
                        // the depth buffer tells apart. Drawn a little smaller about the eye it looks
                        // just the same, and is that much nearer: a thousandth, and more the further
                        // off it is, as a step of the buffer at a distance d is d² / near · 2⁻²⁴.
                        let from = world_m.inverse().transform_point3(lod.eye);
                        let off = world_m.transform_point3(from.clamp(llo, lhi)).distance(lod.eye);
                        // (One scaled to nothing has no such place.)
                        let nearer = road_nearer(off, lod.near);
                        if nearer.is_finite() {
                            world_m = brought_nearer(lod.eye, nearer) * world_m;
                        }
                    }
                    // Out at the end of a scatter's reach its things shrink away, and past it there are none.
                    if let Some(reach) = scatter.map(|s| s.reach).filter(|r| *r > 0.0 && !lod.ortho) {
                        let left = 1.0
                            - velay_core::noise::smoothstep(
                                reach * 0.8,
                                reach,
                                world_m.w_axis.truncate().distance(lod.eye),
                            );
                        if left < 0.02 {
                            continue;
                        }
                        world_m *= Mat4::from_scale(Vec3::splat(left));
                    }
                    // One buffer holds them all, and a device binds only so much of one.
                    if s.instances.len() + model.full_parts > most {
                        crowded = true;
                        break;
                    }
                    let center = world_m.transform_point3((llo + lhi) * 0.5);
                    let max_scale = world_m
                        .x_axis
                        .truncate()
                        .length()
                        .max(world_m.y_axis.truncate().length())
                        .max(world_m.z_axis.truncate().length());
                    let mut radius = (lhi - llo).length() * 0.5 * max_scale;
                    if streams {
                        let (pixels, seen) = lod.finest(&world_m, llo, lhi, mirror_entity.is_some());
                        // (Where some of it is in view, what isn't may wait.)
                        if seen && !in_view {
                            (to_metre, to_own, in_view) = (0.0, 0.0, true);
                        }
                        if seen == in_view {
                            to_metre = to_metre.max(pixels);
                            to_own = to_own.max(pixels * max_scale * stretch);
                        }
                    }
                    // The wind goes with the instance, so every pass bends the plant alike and a still
                    // one costs nothing. A hand's or a glass's outline doesn't blow about.
                    let sway = if (air.strength > 0.0 || !trodden.is_empty()) && r.material.silhouette.is_none() {
                        sways.get(e)
                    } else {
                        None
                    };
                    let wind = match sway {
                        Some(w) if w.amount > 0.0 => {
                            // The furthest any of it stands above or below the entity's origin.
                            let foot = world_m.w_axis.y;
                            let tall = (0..8)
                                .map(|k| {
                                    let pick = |b: usize, a: f32, c: f32| if k >> b & 1 == 0 { a } else { c };
                                    let corner =
                                        Vec3::new(pick(0, llo.x, lhi.x), pick(1, llo.y, lhi.y), pick(2, llo.z, lhi.z));
                                    (world_m.transform_point3(corner).y - foot).abs()
                                })
                                .fold(1e-3f32, f32::max);
                            let height = if w.height > 0.0 { w.height } else { tall };
                            let lean = w.amount * height * air.strength;
                            // What has grown well over the one who treads it stands.
                            let foot = world_m.w_axis.truncate();
                            let on = Vec2::new(foot.x, foot.z);
                            let near = tracks.iter().any(|(_, lo, hi)| on.cmpge(*lo).all() && on.cmple(*hi).all());
                            let (mut under, reach) = pressed(foot, if near { &trodden } else { &[] }, |by| {
                                std::iter::successors(Some(e), |&e| parents.get(e).map(|p| p.entity))
                                    .take(16)
                                    .any(|a| a == by)
                            });
                            under *= 1.0 - ((tall / reach.max(1e-3) - 3.0) / 3.0).clamp(0.0, 1.0);
                            // As far as `blown` in common.wgsl may move a point.
                            radius += lean * ((tall / height).min(1.5).powi(2) * 1.1 + 0.45);
                            let (z, x) = air.heading_deg.to_radians().sin_cos();
                            // Never quite zero: the pair would then be too small a float to survive.
                            let tremble = crate::ibl::f16(w.flutter.clamp(0.001, 1.0));
                            let shape = f32::from_bits((tremble as u32) << 16 | crate::ibl::f16(1.0 / height) as u32);
                            if under == Vec2::ZERO {
                                [x * lean, z * lean, air.clock, shape]
                            } else {
                                // Two pairs of half floats then, which the last one's sign tells.
                                let lean = Vec2::new(x, z) * lean * (1.0 - under.length() * 0.8);
                                let push = under * height * 0.85;
                                radius += push.length() * 1.5;
                                let pair = |lean: f32, push: f32| {
                                    let push = if push.abs() < 1e-3 { 1e-3 } else { push };
                                    let [lean, push] = [lean, push].map(|v| crate::ibl::f16(v) as u32);
                                    f32::from_bits(push << 16 | lean)
                                };
                                [pair(lean.x, push.x), pair(lean.y, push.y), air.clock, -shape]
                            }
                        }
                        _ => [0.0; 4],
                    };
                    let swaying = wind[0] != 0.0 || wind[1] != 0.0;
                    let mut stands = 0;
                    if let Some(up) = finer.map(|f| f.into_ground).filter(|up| *up > 0.0 && !on_land) {
                        // Out where its foot is a few pixels it isn't worth the looking up.
                        let near = 60.0 + up * 100.0;
                        let share = 1.0 - ((viewer.distance(center) - radius) / near * 4.0 - 3.0).clamp(0.0, 1.0);
                        if share > 0.0 {
                            let root = || res.resolve("");
                            stands = s.settled.under(world, root, (e, which), center.extend(radius), share);
                        }
                    }
                    let silhouette = r.material.silhouette.clone();
                    // A silhouette, like a catcher, is no solid surface: no shadow, no rays.
                    let catcher = r.material.shadow_catcher > 0.0 || silhouette.is_some();
                    // A catcher only receives shadows, so it doesn't widen the shadow maps' reach.
                    if !catcher {
                        lo = lo.min(center - radius);
                        hi = hi.max(center + radius);
                    }
                    let sphere = center.extend(radius);
                    let rows = [world_m.row(0).to_array(), world_m.row(1).to_array(), world_m.row(2).to_array()];
                    // Override vs tint: on an asset, a material that differs from the default only in
                    // `tint` and `emissive` keeps every part's own material, multiplies its colour and
                    // adds the glow; any other field replaces all parts' materials with this one.
                    let is_mirror = mirror_entity.as_ref().is_some_and(|(me, _)| *me == e);
                    if is_mirror {
                        // The mirror lies on the mesh's top surface (its highest local Y): y = 0 for a
                        // plane, the top face of a cylinder or box.
                        let top = world_m * Mat4::from_translation(Vec3::new(0.0, model.bounds.1.y, 0.0));
                        s.mirror = mirror_entity.as_ref().map(|(_, m)| (top, m.clone()));
                        let (b0, b1) = model.bounds;
                        s.mirror_top = [[b0.x, b0.z], [b1.x, b0.z], [b0.x, b1.z], [b1.x, b1.z]]
                            .map(|[x, z]| world_m.transform_point3(Vec3::new(x, b1.y, z)));
                    }
                    // (Cards may be painted as what they show is, and keep their pictures.)
                    let painted = pictured.is_some() && r.material.painted;
                    let use_asset = model.from_asset
                        && (r.material.keeps_asset_materials()
                            || painted
                                && velay_core::Material { painted: false, ..r.material.clone() }
                                    .keeps_asset_materials());
                    let tint = r.material.tint;
                    let (veins, veins_shape) = match &r.material.veins {
                        Some(v) if v.amount > 0.0 => {
                            let space = pattern_space(e, &pattern_spaces, &parents);
                            (
                                [v.color[0], v.color[1], v.color[2], v.amount.min(1.0)],
                                [v.scale.max(1e-3), 0.0, 0.0, (space * 2 + v.patches as u32) as f32],
                            )
                        }
                        _ => ([0.0; 4], [0.0; 4]),
                    };
                    let mut opacity_gone = 1.0 - r.material.opacity.clamp(0.0, 1.0);
                    if s.stippled {
                        opacity_gone = opacity_gone.max(clear.min(1.0) * 0.75);
                    }
                    let left_out = leaves_out(opacity_gone, shown);
                    let glass = clear > 0.0 && s.glassy && !is_mirror;
                    // Rays hit this entity's static parts as they stand: not swaying, not a morphed shape, and not
                    // the holes of a cut-out.
                    let in_rays = traced.is_some()
                        && !swaying
                        && pictured.is_none()
                        && (r.cast_shadows || traced.is_some_and(|t| t.looks))
                        && !catcher
                        && model.blas.is_some()
                        && morph_header == 0
                        && r.material.alpha_cutoff <= 0.0
                        && r.material.opacity >= 1.0
                        && clear <= 0.0
                        && shown.mostly();
                    if in_rays {
                        let shows = traced.is_some_and(|t| t.looks);
                        s.traced.push(Traced {
                            model: model_id,
                            rows: [rows[0], rows[1], rows[2]].concat().try_into().unwrap(),
                            mask: if r.cast_shadows { crate::hits::SHADES | crate::hits::DIMS } else { 0 }
                                | if shows { crate::hits::SHOWS } else { 0 },
                            first: s.hit_parts.len() as u32,
                            parts: 0,
                        });
                    }
                    // The same by distance fields, which know no mesh that is made or shaped as the game runs.
                    let in_field = fielded.is_some()
                        && r.cast_shadows
                        && !swaying
                        && pictured.is_none()
                        && !catcher
                        && !model.cut_out
                        && morph_header == 0
                        && own_geometry.is_none()
                        && hanging.is_none()
                        && (land.is_none()
                            || !on_land && !world.has::<velay_core::Displace>(e) && !world.has::<velay_core::Trim>(e))
                        && r.material.alpha_cutoff <= 0.0
                        && r.material.opacity >= 1.0
                        && clear <= 0.0
                        && shown.mostly()
                        && self.fields.as_mut().is_some_and(|f| {
                            let own = || match &r.mesh {
                                MeshSource::Asset { asset } => res.registered(asset).cloned(),
                                _ => None,
                            };
                            f.add(model.made, &r.mesh, own, || res.resolve(""), &world_m, self.capturing)
                        });
                    let rays_shadow = in_rays && r.cast_shadows && traced.is_some_and(|t| t.shadows)
                        || in_field && fielded == Some(true);
                    // How far a coarser level may stray here before it shows. Full detail for what the
                    // rays hit (they are cast against the full surface, and a level a hair inside it would
                    // shadow itself), for the mirror (drawn again as water, to the same depth) and for a
                    // part being morphed (its error was measured on the face at rest).
                    let unseen = if model.parts.len() == model.full_parts || in_rays || is_mirror {
                        0.0
                    } else {
                        lod.unseen(center, radius) / max_scale.max(1e-9)
                    };

                    // By clusters, where nothing else has to have the same surface or moves its points about.
                    let finely = self.fine_models
                        && model.from_asset
                        && model.light.is_none()
                        && !in_rays
                        && !is_mirror
                        && !swaying
                        && pictured.is_none()
                        && own_geometry.is_none()
                        // (The clusters are cut from the file, which doesn't know how the world has shaped it.)
                        && land.is_none();

                    // Of an impostor's cards only the one or two seen from here, and the one that the sun sees.
                    let cards = pictured.filter(|p| p.count() * 2 == model.full_parts).map(|p| {
                        let own = world_m.inverse();
                        let to = if lod.ortho { -viewer.forward } else { lod.eye - center };
                        let (first, second) = p.seen(own.transform_vector3(to));
                        // (While it melts into another version, one card does.)
                        let (first, second) = match shown {
                            Shown::Whole => (first, second),
                            _ => (velay_core::Card { shown, ..first }, None),
                        };
                        let lit = sun.filter(|_| r.cast_shadows).map(|to| velay_core::Card {
                            index: p.count() + p.nearest(own.transform_vector3(to)),
                            shown,
                        });
                        // (In the order of the parts, as `nths` must go.)
                        match second {
                            Some(s) if s.index < first.index => [Some(s), Some(first), lit],
                            _ => [Some(first), second, lit],
                        }
                    });
                    // A card is flat where the thing is not, which the shader must know: how far off its own
                    // shadow's card is sure to be (`card_of` in scene.wgsl).
                    let wind = if cards.is_some() { [0.0, 0.0, radius * 2.0, 1.0] } else { wind };
                    for k in 0..cards.map_or(model.full_parts, |c| c.len()) {
                        let (pi, left_out, seen) = match &cards {
                            None => (k, left_out, true),
                            Some(c) => match c[k] {
                                Some(c) => (c.index, leaves_out(opacity_gone, c.shown), k < 2),
                                None => continue,
                            },
                        };
                        let part = &model.parts[pi];
                        let veins_shape = [veins_shape[0], left_out, 0.0, veins_shape[3]];
                        let nth = nth + pi as u32;
                        if !seen && (silhouette.is_some() || catcher) {
                            continue;
                        }
                        if let Some(sil) = &silhouette {
                            if !part.skinned {
                                let idx = s.instances.len() as u32;
                                s.instances.push(InstanceData {
                                    rows,
                                    base_color: sil.fill,
                                    emissive_metallic: [0.0; 4],
                                    params: [1.0, 0.0, 0.0, 0.0],
                                    figure: [0.0; 4],
                                    veins: sil.outline,
                                    veins_shape: [sil.outline_width.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
                                    wind: [0.0; 4],
                                });
                                s.spheres.push(sphere);
                                s.casts.push(Casts::No);
                                s.nths.push(nth);
                                s.lamp_casts.push(LampCaster::No);
                                s.silhouette_parts.push((model_id, pi as u16, idx));
                            }
                            continue;
                        }
                        if catcher {
                            if !part.skinned {
                                let idx = s.instances.len() as u32;
                                s.instances.push(InstanceData {
                                    rows,
                                    base_color: [0.0, 0.0, 0.0, r.material.shadow_catcher.min(1.0)],
                                    emissive_metallic: [0.0; 4],
                                    params: [1.0, 0.0, 0.0, 0.0],
                                    figure: [0.0; 4],
                                    veins: [0.0; 4],
                                    veins_shape: [0.0; 4],
                                    wind: [0.0; 4],
                                });
                                s.spheres.push(sphere);
                                s.casts.push(Casts::No);
                                s.nths.push(nth);
                                s.lamp_casts.push(LampCaster::No);
                                s.catcher_parts.push((model_id, pi as u16, idx));
                            }
                            continue;
                        }
                        let (base_color, metallic, roughness, emissive, unlit, cutoff, subsurface) = if use_asset {
                            let m = &part.material;
                            // The entity's emissive glows on top of each part's own.
                            let e = std::array::from_fn(|c| m.emissive[c] + r.material.emissive[c]);
                            (m.base_color, m.metallic, m.roughness, e, m.unlit, m.alpha_cutoff, m.subsurface)
                        } else {
                            let m = &r.material;
                            let cutoff = m.alpha_cutoff.max(part.material.alpha_cutoff);
                            (m.base_color, m.metallic, m.roughness, m.emissive, m.unlit, cutoff, 0.0)
                        };
                        // (What isn't lit, as a file's label may be, isn't clear either.)
                        let glass = glass && !unlit;
                        s.glass |= glass;
                        let clear = if unlit { 0.0 } else { clear.min(1.0) };
                        let frost = finer.and_then(|f| f.glass).map_or(0.0, |g| g.frost.clamp(0.0, 1.0));
                        let roughness = roughness + (frost - roughness) * clear;
                        let base_color = std::array::from_fn(|c| base_color[c] * tint[c]);
                        let pm = &part.material;
                        let set = if use_asset && s.part_sets.is_empty() { pm.set } else { s.part_sets[pi] };
                        let normal_scale = if pm.normal == FLAT_NORMAL { 0.0 } else { pm.normal_scale };
                        let cut = cutoff > 0.0 || left_out > 0.0;
                        let level =
                            if part.morphed && morph_header > 0 && !model.morph.as_ref().is_some_and(|m| m.swings) {
                                None
                            } else {
                                part.levels.iter().rev().find(|(_, error)| *error < unseen)
                            };
                        let drawn = level.map_or(pi as u16, |l| l.0);
                        // (A material put in place of a file's own brings its own colour, all over.)
                        let tinted =
                            pm.colored && (use_asset || !model.from_asset || finer.is_some_and(|f| f.corners_place));
                        let placed = tinted && finer.is_some_and(|f| f.corners_place);
                        let relief = finer.is_some_and(|f| f.relief.as_ref().is_some_and(|r| !r.map.is_empty()));
                        let mapped = model.light.is_some() && !relief && !unlit;
                        let made = cut as u8
                            | ((surface > 0) as u8) << 1
                            | (glass as u8) << 3
                            | (tinted as u8) << 4
                            | (placed as u8) << 5
                            | (mapped as u8) << 6
                            | ((mosaic > 0) as u8) << 7;
                        let key = (model_id, drawn, set, made);
                        let b = if last_bucket.0 == key {
                            last_bucket.1
                        } else if let Some(&b) = s.bucket_of.get(&key) {
                            b
                        } else {
                            s.buckets.push(Bucket {
                                model: model_id,
                                part: drawn,
                                set,
                                skinned: part.skinned,
                                cut,
                                maps: res.set_has_maps(set),
                                surface: surface > 0,
                                panel: false,
                                laid: 0,
                                glass,
                                tinted,
                                placed,
                                mapped,
                                mosaic: mosaic > 0,
                                items: Vec::new(),
                            });
                            let b = (s.buckets.len() - 1) as u32;
                            s.bucket_of.insert(key, b);
                            b
                        };
                        last_bucket = (key, b);
                        let idx = s.instances.len() as u32;
                        s.instances.push(InstanceData {
                            rows,
                            base_color,
                            emissive_metallic: [emissive[0], emissive[1], emissive[2], metallic],
                            // A morphed part points at its morph header instead (negative: see common.wgsl).
                            params: [
                                roughness,
                                // 1 unlit, 2 painted (three flat tones), 0 lit.
                                // (Plus 4 times where its finer make-up lies.)
                                if unlit {
                                    1.0
                                } else if r.material.painted {
                                    s.painted = true;
                                    2.0
                                } else {
                                    0.0
                                } + (surface * 4) as f32,
                                if morph_header > 0 && part.morphed {
                                    -(morph_header as f32)
                                } else {
                                    joint_base as f32
                                },
                                cutoff,
                            ],
                            figure: [subsurface, figure_slot, normal_scale, ids::entity_bits(e)],
                            veins,
                            veins_shape,
                            wind,
                        });
                        // (The parts that `Resources` built the model's traced geometry of, in the same order.)
                        if in_rays
                            && !part.skinned
                            && part.index_count >= 3
                            && let Some(t) = s.traced.last_mut().filter(|t| t.mask & crate::hits::SHOWS != 0)
                        {
                            t.parts += 1;
                            s.hit_parts.push(HitPart {
                                instance: idx,
                                vertices: part.base_vertex as u32,
                                indices: part.first_index,
                                pictures: set,
                                tiles: tiles_of(finer),
                                // (A picture laid on from the sides has coordinates of its own.)
                                span: if finer.is_some_and(|f| f.triplanar > 0.0) { 1e9 } else { part.span.min(1e9) },
                                tinted: tinted as u32,
                                _pad: 0,
                            });
                        }
                        if stands > 0 {
                            s.settled.stands.push((idx, stands));
                        }
                        if finely
                            && !part.skinned
                            && !part.morphed
                            && model.parts[drawn as usize].index_count / 3 >= crate::fine::WORTH
                            && let (MeshSource::Asset { asset }, Some(fine)) = (&r.mesh, &mut self.fine)
                        {
                            let file = || {
                                let whole = model.parts[..model.full_parts].iter();
                                (res.resolve(asset), whole.map(|p| p.index_count).collect())
                            };
                            let one = crate::fine::One { instance: idx, model: model.made, part: pi as u16 };
                            if fine.has(&gpu.device, (one.model, one.part), file, self.capturing) {
                                s.fines.push(one);
                            }
                        }
                        s.spheres.push(sphere);
                        // A part the sun's rays hit needs no place in the shadow maps.
                        let casts = r.cast_shadows && clear <= 0.5;
                        let casts_sun = casts && !(rays_shadow && !part.skinned);
                        s.casts.push(match (cards.is_some(), seen) {
                            (false, _) if casts_sun => Casts::Yes,
                            (true, false) if casts_sun => Casts::Only,
                            _ => Casts::No,
                        });
                        s.nths.push(nth);
                        let glows = unlit || emissive.iter().any(|c| *c > 0.0);
                        if in_rays
                            && (glows || lamps.contains(e))
                            && let Some(t) = s.traced.last_mut()
                        {
                            t.mask &= !crate::hits::DIMS;
                        }
                        let ray_casts = in_rays && !part.skinned && traced.is_some_and(|t| t.lamps);
                        s.lamp_casts.push(if !casts || cards.is_some() || ray_casts {
                            LampCaster::No
                        } else if glows {
                            LampCaster::Glows
                        } else {
                            LampCaster::Yes
                        });
                        s.buckets[b as usize].items.push(idx);
                        if is_mirror && !part.skinned && seen {
                            s.mirror_parts.push((model_id, pi as u16, idx));
                        }
                    }
                }
                if to_metre > 0.0 {
                    let tiles = tiles_of(finer);
                    let (model, sides) = (res.model(model_id), finer.map_or(0.0, |f| f.triplanar));
                    let asked: Vec<(u32, f32)> = (model.parts[..model.full_parts].iter().enumerate())
                        .map(|(pi, p)| (s.part_sets.get(pi).copied().unwrap_or(p.material.set), p.span))
                        .collect();
                    for (set, span) in asked {
                        let (metres, pixels) = if sides > 0.0 { (sides, to_metre) } else { (span, to_own) };
                        res.ask(set, metres, tiles, pixels, in_view);
                    }
                }
            }
        }
        s.lands.sweep(res);

        // Geometry whose entity is gone (or no longer drawn) is dropped.
        if s.geometry.values().any(|seen| !seen.1) {
            for (_, gone) in s.geometry.iter().filter(|(_, seen)| !seen.1) {
                release_geometry(res, &mut s.geometry_users, gone.2);
            }
            s.geometry.retain(|_, seen| seen.1);
        }
        s.plots.retain(|e, _| scatters.contains(*e));

        // World-space UI panels: a quad facing the entity's +Z, textured with the panel's UI (drawn
        // by `draw_panels` before the frame). Unlit, cut out where the UI is transparent.
        let panel_list: Vec<(EntityId, velay_core::UiWorld)> = world
            .view::<velay_core::UiWorld>()
            .iter()
            .filter(|(_, p)| p.visible)
            .map(|(e, p)| (e, p.clone()))
            .collect();
        // Layers (`UiWorld::blend`) aren't drawn themselves: each goes into its parent's picture.
        let mut layers: FxHashMap<EntityId, (EntityId, (u32, u32), f32)> = FxHashMap::default();
        for (e, p) in &panel_list {
            let mode = match p.blend.as_str() {
                "" => continue,
                "add" => 2.0,
                _ => 1.0,
            };
            if let Some(parent) = parents.get(*e).map(|p| p.entity) {
                layers.insert(parent, (*e, p.pixels(), mode));
            }
        }
        for (e, p) in panel_list {
            if !p.blend.is_empty() {
                continue;
            }
            if s.instances.len() >= most {
                crowded = true;
                break;
            }
            let (pw, ph) = p.pixels();
            let tex = res.render_target(&gpu.device, e.0, pw, ph);
            let quad = MeshSource::Primitive(velay_core::Primitive::Plane { size: [1.0, 1.0] });
            let Some(model_id) = res.model_for(&gpu.device, &gpu.queue, &quad) else { continue };
            // The layer's picture rides in the emissive slot, which a panel doesn't read: white
            // (nothing to multiply) where there's none.
            let (layer, layer_mode) = match layers.get(&e) {
                Some(&(l, (lw, lh), mode)) => (res.render_target(&gpu.device, l.0, lw, lh), mode),
                None => (WHITE, 0.0),
            };
            let set = res.material_set(&gpu.device, [tex, FLAT_NORMAL, WHITE, layer, WHITE]);
            let m = global_matrix(e, &transforms, &parents, &mut s.parent_cache)
                * Mat4::from_scale(Vec3::new(p.size[0], p.size[1], 1.0))
                * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
            let center = m.transform_point3(Vec3::ZERO);
            let radius = 0.5 * (m.x_axis.truncate().length().powi(2) + m.z_axis.truncate().length().powi(2)).sqrt();
            lo = lo.min(center - radius);
            hi = hi.max(center + radius);
            // A panel's picture is cut out along its alpha.
            let key = (model_id, 0u16, set, 1u8);
            let b = match s.bucket_of.get(&key) {
                Some(&b) => b,
                None => {
                    s.buckets.push(Bucket {
                        model: model_id,
                        part: 0,
                        set,
                        skinned: false,
                        cut: true,
                        maps: false,
                        surface: false,
                        panel: true,
                        laid: 0,
                        glass: false,
                        tinted: false,
                        mapped: false,
                        mosaic: false,
                        placed: false,
                        items: Vec::new(),
                    });
                    let b = (s.buckets.len() - 1) as u32;
                    s.bucket_of.insert(key, b);
                    b
                }
            };
            let idx = s.instances.len() as u32;
            s.instances.push(InstanceData {
                rows: [m.row(0).to_array(), m.row(1).to_array(), m.row(2).to_array()],
                base_color: p.tint,
                emissive_metallic: [0.0; 4],
                // 3: a panel, unlit and read with `panel_sample` (scene.wgsl); z, its layer's
                // blend (0 none, 1 multiply, 2 add).
                params: [1.0, 3.0, layer_mode, 0.5],
                figure: [0.0, 0.0, 0.0, ids::entity_bits(e)],
                veins: [0.0; 4],
                veins_shape: [0.0; 4],
                wind: [0.0; 4],
            });
            s.spheres.push(center.extend(radius));
            s.casts.push(Casts::No);
            s.nths.push(0);
            s.lamp_casts.push(LampCaster::No);
            s.buckets[b as usize].items.push(idx);
        }

        // Decals: each a mesh cut from what it lies on, drawn over it.
        let laid = if decals {
            let place_of = |e| global_matrix(e, &transforms, &parents, &mut s.parent_cache);
            s.decals.lay(res, (&gpu.device, &gpu.queue), world, met, place_of)
        } else {
            s.decals.clear(res);
            Vec::new()
        };
        for (i, l) in laid.iter().enumerate() {
            // Gone as far as what it lies on. (On things that come and go in each other's place, or not at
            // all, there is something under all of it.)
            let mut under = s.decals.under(l.entity).map(|e| fading.get(&e).copied().unwrap_or(Shown::Whole));
            let first = under.next().unwrap_or(Shown::Whole);
            let shown = under.fold(first, |a, b| match (a, b) {
                (Shown::Going(a), Shown::Going(b)) => Shown::Going(a.min(b)),
                (Shown::Coming(a), Shown::Coming(b)) => Shown::Coming(a.min(b)),
                _ => Shown::Whole,
            });
            let mesh = MeshSource::Asset { asset: l.key.clone() };
            if s.instances.len() >= most {
                crowded = true;
                break;
            }
            let Some(model_id) = res.model_for(&gpu.device, &gpu.queue, &mesh) else { continue };
            let (e, m) = (l.entity, &l.decal.material);
            let picture = m.texture.as_deref().map_or(WHITE, |t| res.material_texture_for(&gpu.device, &gpu.queue, t));
            let finer = m.surface.as_deref();
            let surface = finer.map_or(0, |f| s.finer.place(&mut s.joints, f, 0));
            let height = match finer.and_then(|f| f.relief.as_ref()) {
                Some(relief) if !relief.map.is_empty() => {
                    res.material_texture_for(&gpu.device, &gpu.queue, &relief.map)
                }
                _ => WHITE,
            };
            let set = res.material_set(&gpu.device, [picture, FLAT_NORMAL, WHITE, WHITE, height]);
            let model = res.model(model_id);
            let (llo, lhi) = model.bounds;
            let scale = Mat3::from_mat4(l.place);
            let scale = scale.x_axis.length().max(scale.y_axis.length()).max(scale.z_axis.length());
            let center = l.place.transform_point3((llo + lhi) * 0.5);
            let radius = (lhi - llo).length() * 0.5 * scale;
            // Lifted off what it lies on by more than the depth buffer's steps there, and than a
            // coarser level of it may stand out.
            let off = if lod.ortho { 0.0 } else { (center.distance(lod.eye) - radius).max(0.0) };
            let steps = off * (off / lod.near.max(1e-4) * 3e-7).clamp(0.0005, 0.01);
            let lift = steps.max(lod.unseen(center, radius) * 1.2).max(0.0005);
            if streams {
                let (pixels, seen) = lod.finest(&l.place, llo, lhi, mirror_entity.is_some());
                let (sides, tiles) = (finer.map_or(0.0, |f| f.triplanar), tiles_of(finer));
                let (metres, pixels) =
                    if sides > 0.0 { (sides, pixels) } else { (model.parts[0].span, pixels * scale) };
                res.ask(set, metres, tiles, pixels, seen);
            }
            let up = l.place.y_axis.truncate().normalize_or(Vec3::Y);
            let mut world_m = Mat4::from_translation(up * lift) * l.place;
            if l.road && !lod.ortho {
                // As the road, and a little more.
                let from = world_m.inverse().transform_point3(lod.eye);
                let off = world_m.transform_point3(from.clamp(llo, lhi)).distance(lod.eye);
                world_m = brought_nearer(lod.eye, road_nearer(off, lod.near) + 0.0003) * world_m;
            }
            let (veins, laid_in) = match &m.veins {
                Some(v) if v.amount > 0.0 => (
                    [v.color[0], v.color[1], v.color[2], v.amount.min(1.0)],
                    [v.scale.max(1e-3), (pattern_space(e, &pattern_spaces, &parents) * 2 + v.patches as u32) as f32],
                ),
                _ => ([0.0; 4], [0.0; 2]),
            };
            let mut color: [f32; 4] = std::array::from_fn(|c| m.base_color[c] * m.tint[c]);
            color[3] *= m.opacity.clamp(0.0, 1.0);
            s.painted |= m.painted && !m.unlit;
            let mode = if m.unlit { 1.0 } else { (m.painted as u32 * 2) as f32 };
            // How it fades to its edge (`fs_main`): negative for a round one.
            let soft = l.decal.soft.clamp(0.0, 1.0);
            let edge = if l.decal.shape == velay_core::DecalShape::Round { -1.0 - soft } else { soft };
            let key = (model_id, 0u16, set, 1 | ((surface > 0) as u8) << 1 | 4);
            let b = *s.bucket_of.entry(key).or_insert_with(|| {
                s.buckets.push(Bucket {
                    model: model_id,
                    part: 0,
                    set,
                    skinned: false,
                    cut: true,
                    maps: false,
                    surface: surface > 0,
                    panel: false,
                    laid: 0,
                    glass: false,
                    tinted: false,
                    mapped: false,
                    mosaic: false,
                    placed: false,
                    items: Vec::new(),
                });
                (s.buckets.len() - 1) as u32
            });
            s.buckets[b as usize].laid = i as u32 + 1;
            let idx = s.instances.len() as u32;
            s.instances.push(InstanceData {
                rows: [world_m.row(0).to_array(), world_m.row(1).to_array(), world_m.row(2).to_array()],
                base_color: color,
                emissive_metallic: [m.emissive[0], m.emissive[1], m.emissive[2], m.metallic],
                params: [m.roughness, mode + (surface * 4) as f32, 0.0, m.alpha_cutoff],
                figure: [edge, 0.0, 0.0, ids::entity_bits(e)],
                veins,
                veins_shape: [laid_in[0], leaves_out(0.0, shown), 0.0, laid_in[1]],
                wind: [0.0; 4],
            });
            s.spheres.push(center.extend(radius + lift));
            s.casts.push(Casts::No);
            s.nths.push(0);
            s.lamp_casts.push(LampCaster::No);
            s.buckets[b as usize].items.push(idx);
        }

        if crowded && !std::mem::replace(&mut s.crowded, crowded) {
            log::warn!(
                "more than {most} things to draw, and those past that are left out: give each Scatter a `reach`, \
                 or a smaller `count`"
            );
        }
        s.crowded = crowded;

        // Draw order: everything that leaves no pixel out before anything that can (a tile-based
        // GPU works out what is hidden among solid surfaces before it shades any of them, and a
        // surface that may discard, drawn in between, makes it shade what it has so far); then
        // static before skinned (few pipeline switches), then by model and material maps. Decals
        // last, over all of it.
        s.order.clear();
        s.order.extend((0..s.buckets.len() as u32).filter(|&b| !s.buckets[b as usize].items.is_empty()));
        let buckets = &s.buckets;
        s.order.sort_unstable_by_key(|&b| {
            let k = &buckets[b as usize];
            (k.laid, k.glass, k.cut, k.skinned, k.model, k.part, k.set)
        });
        // Buckets for models or textures that went away stay empty; drop them now and then.
        if s.buckets.len() > 64 && s.order.len() * 4 < s.buckets.len() {
            let keep: Vec<Bucket> =
                s.order.iter().map(|&b| std::mem::replace(&mut s.buckets[b as usize], empty_bucket())).collect();
            s.buckets = keep;
            s.bucket_of.clear();
            for (i, b) in s.buckets.iter().enumerate() {
                let kind = b.cut as u8 | (b.surface as u8) << 1 | ((b.laid > 0) as u8) << 2 | (b.glass as u8) << 3;
                s.bucket_of.insert((b.model, b.part, b.set, kind), i as u32);
            }
            s.order = (0..s.buckets.len() as u32).collect();
        }
        s.grounds = s.settled.finish(&mut s.joints, s.instances.len());
        s.shades = match &figure_shade {
            Some(shade) => crate::limbs::lay(&mut s.joints, &mut s.shaders, shade, lod.eye),
            None => 0,
        };
        (lo, hi, missing)
    }

    /// The way to the light that will be this frame's sun, if anything in the world asks (`Scratch::to_sun`).
    fn way_to_sun(&mut self, world: &World, env: &Environment) -> Option<Vec3> {
        if world.view::<velay_core::Impostor>().is_empty() {
            return None;
        }
        let days = world.view::<velay_core::TimeOfDay>();
        world.view::<Light>().iter().filter(|(_, l)| l.kind == LightKind::Directional).find_map(|(e, l)| {
            let (to, strength) = match days.get(e) {
                Some(day) => {
                    let air = env.atmosphere.unwrap_or_default();
                    let lit = day.light(air.sun, self.sky.air(&air));
                    (lit.to_light, lit.intensity)
                }
                None => (velay_core::place_of(world, e).transform_vector3(Vec3::Z).normalize_or(Vec3::Y), l.strength()),
            };
            (strength > 0.0).then_some(to)
        })
    }

    /// Builds each pass's culled draw list: the camera frustum for pass 0, cascade `i` for
    /// pass `i + 1` (shadow casters only).
    fn cull(
        &mut self,
        planes: &[Vec4; 6],
        cascades: Option<&Cascades>,
        mirror_planes: Option<&[Vec4; 6]>,
        mirror_clip: Vec4,
    ) {
        let s = &mut self.scratch;
        let (buckets, order, spheres, casts) = (&s.buckets, &s.order, &s.spheres, &s.casts);
        let (instances, lamp_casts, lamp_faces) = (&s.instances, &s.lamp_casts, &s.lamp_faces);
        let run = |pass: usize, indices: &mut Vec<u32>, draws: &mut Vec<Draw>| {
            indices.clear();
            draws.clear();
            match pass {
                WATER_PASS | CATCHER_PASS => return,
                REFLECT_PASS if mirror_planes.is_none() => return,
                REFLECT_PASS | 0 => {}
                LAMP_PASS.. if pass - LAMP_PASS >= lamp_faces.len() => return,
                LAMP_PASS.. => {}
                _ if cascades.is_none_or(|c| pass > c.count) => return,
                _ => {}
            }
            // The mirrored view keeps only what is above the mirror. What stands wholly above it
            // needs no pixel left out, and what lies wholly under it isn't drawn at all; only
            // what reaches across the plane goes through the shader that can discard, in a
            // second run of the bucket.
            let mut across: Vec<u32> = Vec::new();
            for &b in order {
                if pass == REFLECT_PASS && buckets[b as usize].glass {
                    continue;
                }
                let first = indices.len() as u32;
                for &i in &buckets[b as usize].items {
                    let sp = spheres[i as usize];
                    let c = sp.truncate();
                    let unseen = casts[i as usize] == Casts::Only;
                    let visible = if unseen && matches!(pass, 0 | REFLECT_PASS) {
                        false
                    } else if pass == 0 {
                        shadow::sphere_in_frustum(planes, c, sp.w)
                    } else if pass == REFLECT_PASS {
                        let above = mirror_clip.truncate().dot(c) + mirror_clip.w;
                        if above <= -sp.w || !shadow::sphere_in_frustum(mirror_planes.unwrap(), c, sp.w) {
                            false
                        } else if above < sp.w {
                            across.push(i);
                            false
                        } else {
                            true
                        }
                    } else if pass >= LAMP_PASS {
                        let owner = instances[i as usize].figure[3].to_bits();
                        lamp_faces[pass - LAMP_PASS].sees(lamp_casts[i as usize], c, sp.w, owner)
                    } else {
                        casts[i as usize] != Casts::No && cascades.unwrap().casts_into(pass - 1, c, sp.w)
                    };
                    if visible {
                        indices.push(i);
                    }
                }
                let count = indices.len() as u32 - first;
                if count > 0 {
                    draws.push(Draw { bucket: b, first, count, clipped: false, laid: None });
                }
                if !across.is_empty() {
                    draws.push(Draw {
                        bucket: b,
                        first: indices.len() as u32,
                        count: across.len() as u32,
                        clipped: true,
                        laid: None,
                    });
                    indices.append(&mut across);
                }
            }
        };
        let (pi, pd) = (&mut s.pass_indices, &mut s.pass_draws);
        if s.instances.len() >= PARALLEL_CULL {
            std::thread::scope(|scope| {
                for (p, (idx, dr)) in pi.iter_mut().zip(pd.iter_mut()).enumerate() {
                    let run = &run;
                    scope.spawn(move || run(p, idx, dr));
                }
            });
        } else {
            for (p, (idx, dr)) in pi.iter_mut().zip(pd.iter_mut()).enumerate() {
                run(p, idx, dr);
            }
        }
    }

    /// Chooses which clusters are drawn of what is drawn by them, for the camera and for each of the sun's maps, and gives
    /// each such thing a draw of its own.
    fn choose_fine(&mut self, lod: &LodView, planes: &[Vec4; 6], cascades: Option<&Cascades>) {
        let s = &mut self.scratch;
        let Some(fine) = self.fine.as_mut().filter(|_| !s.fines.is_empty()) else { return };
        let count = cascades.map_or(0, |c| c.count);
        let into: Vec<_> =
            (0..count).map(|k| move |c: Vec3, r: f32| cascades.is_some_and(|all| all.casts_into(k, c, r))).collect();
        let mut lists = Vec::new();
        for pass in 0..=count {
            let old = std::mem::take(&mut s.pass_draws[pass]);
            let mut things = Vec::new();
            for d in old {
                let all = &s.pass_indices[pass][d.first as usize..(d.first + d.count) as usize];
                // (Those that aren't stay together.)
                let (mut from, buckets) = (d.first, &mut s.pass_draws[pass]);
                for (at, i) in (d.first..).zip(all) {
                    let Ok(k) = s.fines.binary_search_by_key(i, |f| f.instance) else { continue };
                    if at > from {
                        buckets.push(Draw { first: from, count: at - from, ..d });
                    }
                    buckets.push(Draw { first: at, count: 1, laid: Some(Default::default()), ..d });
                    from = at + 1;
                    let [x, y, z] = s.instances[*i as usize].rows;
                    let world = Mat4::from_cols_array_2d(&[x, y, z, [0.0, 0.0, 0.0, 1.0]]).transpose();
                    things.push((s.fines[k], world));
                }
                if d.first + d.count > from {
                    buckets.push(Draw { first: from, count: d.first + d.count - from, ..d });
                }
            }
            let within = match pass {
                0 => crate::fine::Within::View(planes),
                _ => crate::fine::Within::Some(&into[pass - 1]),
            };
            lists.push((things, within));
        }
        let mut chosen = fine.choose(lod, &lists).iter();
        for d in s.pass_draws[..=count].iter_mut().flatten() {
            if let Some(laid) = &mut d.laid {
                *laid = chosen.next().copied().unwrap_or_default();
            }
        }
    }

    /// Draws `world` from `view` into `target` (a window surface or offscreen texture).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let device = &gpu.device;
        let mut env = world.view::<Environment>().values().first().cloned().unwrap_or_default();
        // The scene is drawn at a share of the target's size (`Environment::render_scale`) and
        // scaled up by the tone-mapping pass; sprites and the screen UI are drawn after that, at
        // the target's own size. Channel views are always drawn in full.
        let (out_width, out_height) = (width.max(1), height.max(1));
        let mut scale = if self.debug == DebugView::Lit { env.render_scale.clamp(0.25, 1.0) } else { 1.0 };
        if env.frame_ms > 0.0
            && self.debug == DebugView::Lit
            && !self.capturing
            && !self.headset
            && !self.measuring
            && self.stereo.is_none()
        {
            self.pace.follow(env.frame_ms, self.timer.latest().map(|t| t.frame_ms));
            scale = (scale * self.pace.share).max(0.25);
        }
        let width = ((out_width as f32 * scale).round() as u32).max(1);
        let height = ((out_height as f32 * scale).round() as u32).max(1);
        let exposure = env.exposure * view.exposure;
        self.free_unnamed_textures(world);
        self.free_unnamed_models(world);
        self.set_samples(env.edge_samples);
        // A UI backdrop shows wherever the world draws nothing, as the room does in passthrough.
        let backdrop = self.debug == DebugView::Lit && !self.scene_only && crate::ui::has_backdrop(world);
        let passthrough = (env.passthrough || backdrop) && self.debug == DebugView::Lit;
        // (What isn't lit, flat to the eye or laid over the room has no sky for it, and a cloud of
        // splats brings its own.)
        let weather = {
            let all = world.view::<velay_core::Weather>();
            let splats = world.view::<Splat>().iter().any(|(_, s)| s.visible && !s.asset.is_empty());
            let shown = self.debug == DebugView::Lit && !view.is_ortho() && !passthrough && !splats;
            all.values().first().filter(|_| shown).and_then(|w| crate::weather::Now::of(w, &mut env))
        };
        if world.view::<velay_core::Weather>().is_empty()
            && let Some(pass) = &mut self.weather
        {
            pass.rest();
        }
        if env.near_light.is_none()
            && let Some(near) = &mut self.near
        {
            near.forget_targets();
        }
        let foggy = env.lit_fog.is_some() || !world.view::<velay_core::FogVolume>().is_empty();
        if !foggy && let Some(fog) = &mut self.fog {
            fog.forget_targets();
        }
        if !env.hide_covered
            && let Some(covered) = &mut self.covered
        {
            covered.rest();
        }
        let film = (!env.film.is_plain() && self.debug == DebugView::Lit).then_some(&env.film);
        // Frames compared with the ones before them: not two eyes', nor over what isn't the scene's.
        let asked = if self.debug == DebugView::Lit && !passthrough && !self.headset {
            Asked { keep: env.temporal.map(|t| t.keep), blur: env.motion_blur.max(0.0) }
        } else {
            Asked::default()
        };
        if asked.any() && self.motion.is_none() {
            self.motion = Some(Motion::new(device, &self.res.material_layout, HDR_FORMAT, DEPTH_FORMAT));
        }
        let finished =
            asked.any().then_some(if asked.keep.is_some() { (out_width, out_height) } else { (width, height) });
        self.ensure_targets(device, width, height, Wants::of(world, &env, view, self.samples), finished);
        // A lens that asks for discs of another number of samples has its passes built again.
        if !view.depth_of_field.is_off()
            && let (Some(dof), Some(t)) = (&mut self.dof, &self.targets)
            && dof.set_taps(device, view.depth_of_field.samples)
        {
            dof.resize(device, &t.hdr_resolve, &t.depth, t.size.0, t.size.1);
        }
        // Non-blocking: lets finished staging chunks come back for reuse.
        let _ = device.poll(wgpu::PollType::Poll);

        let started = web_time::Instant::now();
        let second_eye = self.stereo.as_ref().is_some_and(|s| s.drawn);
        // A stereo frame is one timed frame: it opens at the first eye and resolves at the second.
        let ends_frame = self.stereo.is_none() || second_eye;
        if !second_eye {
            self.timer.begin_frame();
            let panels_started = web_time::Instant::now();
            self.draw_panels(gpu, world, view.eye);
            self.panel_ms = panels_started.elapsed().as_secs_f32() * 1000.0;
        }
        // Traced light, where the world asks for it and the device can (channel views show the
        // surface, not the light).
        let mut rt = env.ray_tracing.clone();
        // (Smoke finds its shade in the shadow maps, which lack what the rays see to.)
        rt.shadows &= world.view::<velay_core::Smoke>().is_empty();
        // (Splats lie over the surfaces without being any, and a traced picture has all of its own light in it.)
        let flat = self.debug == DebugView::Lit && self.over.is_none() && self.splats.is_empty();
        rt.reflections = if flat { rt.reflections.clamp(0.0, 1.0) } else { 0.0 };
        let any_rays = self.rt.is_some() && rt.active() && self.debug == DebugView::Lit;
        let by_fields = match rt.fields {
            velay_core::FieldUse::Never => false,
            velay_core::FieldUse::WithoutRays => self.rt.is_none(),
            velay_core::FieldUse::Always => true,
        } && self.fields.is_some()
            && self.debug == DebugView::Lit;
        // (Two eyes would each undo what the other's frames gathered; without perspective it has no eye.)
        rt.bounce = if flat && !view.is_ortho() { rt.bounce.clamp(0.0, 1.0) } else { 0.0 };
        rt.lamps &= flat && !view.is_ortho();
        let casting = any_rays && (rt.bounce > 0.0 || rt.lamps);
        if casting && rt.bounce > 0.0 {
            // (It knows what stands in the way of the light from all round by itself.)
            rt.ao = 0.0;
        }
        let by_fields = by_fields && (rt.shadows || rt.ao > 0.0);
        let tracing = (any_rays || by_fields) && (rt.shadows || rt.ao > 0.0) || casting;
        let mirroring = any_rays && rt.reflections > 0.0;
        // The light is traced in its own pass, at this size, and the scene pass looks it up:
        // rays cast from inside the multisampled scene pass cost several times as much.
        let trace_scale = rt.resolution.clamp(0.25, 1.0);
        let trace_size = tracing.then(|| {
            (((width as f32 * trace_scale).ceil() as u32).max(1), ((height as f32 * trace_scale).ceil() as u32).max(1))
        });
        if let (Some((w, h)), Some(trace)) = (trace_size, &mut self.trace)
            && trace.resize(device, w, h)
        {
            self.frame_bg = None;
            self.cast = None;
        }
        if casting && let (Some(size), Some(trace)) = (trace_size, &self.trace) {
            let cast = self.cast.get_or_insert_with(|| CastPass::new(device, &gpu.queue));
            if cast.resize(device, size, trace.depth()) {
                self.frame_bg = None;
            }
        } else if self.cast.take().is_some() {
            self.frame_bg = None;
        }
        let mut lod = LodView::new(view, (width, height), env.lod_pixels);
        if let Some(st) = &self.stereo {
            // Both eyes choose from the point between them, or they would see different surfaces.
            (lod.eye, lod.forward) = (st.cover.eye, st.cover.rotation * Vec3::NEG_Z);
            (lod.corner, lod.pad) = (st.cover.tan_x.hypot(st.cover.tan_y).atan(), st.cover.pad);
        }
        self.scratch.stippled = passthrough;
        self.scratch.glassy = self.debug == DebugView::Lit && !passthrough;
        self.scratch.to_sun = self.way_to_sun(world, &env);
        self.scratch.lands.at_once = self.capturing;
        // What looks for a lamp's shade where no ray was cast for it: in the air, in water, off a mirror.
        let maps_read = env.lit_fog.is_some()
            || env.near_light.is_some()
            || env.live_light.is_some()
            || !world.view::<velay_core::Smoke>().is_empty()
            || !world.view::<velay_core::FogVolume>().is_empty()
            || !world.view::<velay_core::WaterBody>().is_empty()
            || world.view::<Reflection>().iter().any(|(_, m)| m.visible);
        let looking = mirroring || casting && rt.bounce > 0.0;
        if self.kit.fielded.swap(by_fields, std::sync::atomic::Ordering::Relaxed) != by_fields {
            // (What catches shadows was made to find them the other way.)
            self.pipes = ScenePipelines::new(self.pipes.samples);
            self.direct_catchers.clear();
            if self.glance_covers.is_some() {
                self.glance_covers = Some(covers(device, &self.kit));
            }
        }
        if let Some(fields) = &mut self.fields {
            fields.begin();
        }
        self.fine_models = env.fine_models && self.fine.is_some();
        if let Some(fine) = &mut self.fine {
            fine.begin();
        }
        let gone = if by_fields { Some(rt.shadows) } else { None };
        let rays = (any_rays && (!by_fields || looking || casting)).then_some(Rays {
            shadows: rt.shadows && !by_fields,
            looks: looking,
            lamps: casting && rt.lamps && !maps_read,
        });
        let (scene_lo, scene_hi, missing) = self.gather(gpu, world, rays, gone, lod);
        if !self.scratch.glass
            && let Some(glass) = &mut self.glass
        {
            glass.forget_targets();
        }
        // (The second eye sees by what the first had brought.)
        if self.stereo.as_ref().is_none_or(|st| !st.drawn) {
            self.res.settle_textures(&gpu.device, &gpu.queue, self.capturing);
        }
        let pictures_wait = self.res.streaming.waiting + self.scratch.lands.waiting();

        // ----- camera, sun and cascades -----
        let aspect = width as f32 / height as f32;
        // Where things are. The frame is drawn from `view_proj`, a little to one side of it when
        // frames are laid over each other.
        let plain_view_proj = view.proj_matrix(aspect) * view.view_matrix();
        let nudge = match &self.motion {
            Some(m) if asked.keep.is_some() => m.nudge(),
            _ => Vec2::ZERO,
        };
        let by = Vec3::new(2.0 * nudge.x / width as f32, -2.0 * nudge.y / height as f32, 0.0);
        let nudged = |m: Mat4| if nudge == Vec2::ZERO { m } else { Mat4::from_translation(by) * m };
        let view_proj = nudged(plain_view_proj);
        let fwd = view.rotation * Vec3::NEG_Z;
        let mut frame = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            cascade_vp: [Mat4::IDENTITY.to_cols_array_2d(); CASCADES],
            cascade_splits: [0.0; 4],
            cascade_texel: [0.0; 4],
            // w: 1 for a perspective view, 0 for an orthographic one, whose rays are all
            // `camera_fwd` (the sky and the view vector read it).
            camera_pos: view.eye.extend(if view.is_ortho() { 0.0 } else { 1.0 }).into(),
            camera_fwd: fwd.extend(0.0).into(),
            sun_dir: [0.0; 4],
            sun_color: [0.0; 4],
            sky_zenith: [env.sky_zenith[0], env.sky_zenith[1], env.sky_zenith[2], env.ambient_intensity],
            sky_horizon: [env.sky_horizon[0], env.sky_horizon[1], env.sky_horizon[2], exposure],
            ground: [env.ground[0], env.ground[1], env.ground[2], env.fog_density],
            fog_color: [env.fog_color[0], env.fog_color[1], env.fog_color[2], env.painterly],
            ambient: match env.ambient_color {
                Some(c) => [c[0], c[1], c[2], env.ambient_sky_mix.clamp(0.0, 1.0)],
                None => [0.0, 0.0, 0.0, 1.0],
            },
            sky_band: {
                let b = env.sky_band.unwrap_or([0.0; 3]);
                [b[0], b[1], b[2], env.sky_band_height.clamp(0.02, 0.98)]
            },
            sky_params: [
                if env.sky_band.is_some() { 1.0 } else { 0.0 },
                1.0,
                debug_code(self.debug),
                self.debug_scale.max(1e-3),
            ],
            clip_plane: [0.0; 4],
            water: [0.0; 4],
            viewport: [
                width as f32,
                height as f32,
                if trace_size.is_some() { 1.0 } else { 0.0 },
                if env.soft_shadows { 0.0 } else { 1.0 },
            ],
            rt: [0.0; 4],
            counts: [0, SHADOW_SIZE, 0, 0],
            lens: [0.0; 4],
            lights: [GpuLight::default(); MAX_LIGHTS],
            figures: [GpuFigure::default(); MAX_FIGURES],
            probe_min: [0.0; 4],
            probe_size: [1.0; 4],
            mist: [env.fog_base, env.fog_falloff.max(0.0), 0.0, 0.0],
            sky_image: [0.0; 4],
            sun_cookie: [0.0; 4],
            sky_sh: [[0.0; 4]; 9],
            lamp_vp: [Mat4::IDENTITY.to_cols_array_2d(); LAMP_LAYERS],
            mirror_count: [0; 4],
            mirrors: [GpuMirror::default(); MAX_MIRRORS],
            weather: WeatherUniform::default(),
            pages_vp: Mat4::IDENTITY.to_cols_array_2d(),
            pages: [0.0; 4],
            mosaic: [0.0; 4],
        };
        // Baked light: the volume the camera is in, or else the first.
        {
            let transforms = world.view::<Transform>();
            let probes = world.view::<LightProbes>();
            let inside = |e: EntityId, p: &LightProbes| {
                let c = transforms.get(e).map_or(Vec3::ZERO, |t| t.translation);
                ((view.eye - c).abs() * 2.0).cmple(Vec3::from_array(p.size)).all()
            };
            let baked = || probes.iter().filter(|(_, p)| !p.asset.is_empty() && p.intensity > 0.0);
            if let Some((_, p)) = baked().find(|(e, p)| inside(*e, p)).or_else(|| baked().next()) {
                if self.probes.load(device, &gpu.queue, self.res.asset_root.as_deref(), &p.asset) {
                    self.frame_bg = None;
                }
                if let Some((min, size, counts)) = self.probes.grid {
                    let gap = (0..3).map(|a| size[a] / (counts[a] - 1).max(1) as f32).fold(f32::INFINITY, f32::min);
                    frame.probe_min = min.extend(p.intensity).into();
                    frame.probe_size = size.max(Vec3::splat(1e-3)).extend(gap.max(1e-3)).into();
                }
            }
        }
        // Baked reflections: the rooms nearest the camera.
        {
            let root = self.res.asset_root.as_deref();
            let (mirrors, made) = self.mirrors.frame(device, &gpu.queue, root, world, view.eye);
            if made {
                self.frame_bg = None;
            }
            frame.mirror_count[0] = mirrors.len() as u32;
            frame.mirrors[..mirrors.len()].copy_from_slice(&mirrors);
        }
        // Whether a lamp casts shadows, and which of the lamps' maps is the first of the weather's two.
        let lamp_shadows;
        // Whether there are more lamps than the frame's uniforms hold, and what kinds are among them.
        let crowded;
        let (mut crowd_area, mut crowd_masks) = (false, false);
        let mut shelter: Option<usize> = None;
        let mut cascades: Option<Cascades> = None;
        // Whether the sun's shadow comes in squares as well (pages.rs).
        let mut paged = false;
        // Toward the sun of a `TimeOfDay`, which isn't the world's light once it has set, and how
        // strong its moon is.
        let mut sky_sun: Option<(Vec3, f32)> = None;
        let mut lamps_print = 0u64;
        // The water in the world, where each stands, and its current's picture among the masks.
        let mut waters: Vec<(velay_core::WaterBody, Mat4, f32)> = Vec::new();
        {
            let transforms = world.view::<Transform>();
            let parents = world.view::<Parent>();
            let lights = world.view::<Light>();
            let days = world.view::<velay_core::TimeOfDay>();
            // Every point and spot light with how much it matters to this view.
            let mut lamps: Vec<(f32, (GpuLight, bool, u32))> = Vec::new();
            let planes = shadow::frustum_planes(plain_view_proj);
            let (eye, one_view) = match &self.stereo {
                Some(st) => (st.cover.eye, false),
                None => (view.eye, true),
            };
            let mut have_sun = false;
            let root = self.res.asset_root.as_deref();
            let seconds = world.resource::<Time>().map_or(0.0, |t| t.elapsed);
            self.masks.begin();
            // (What isn't lit, flat to the eye or laid over the room shows no water.)
            if self.debug == DebugView::Lit && !view.is_ortho() && !passthrough {
                for (e, w) in world.view::<velay_core::WaterBody>().iter().filter(|(_, w)| w.visible) {
                    let at = global_matrix(e, &transforms, &parents, &mut self.scratch.parent_cache);
                    waters.push((w.clone(), at, self.masks.ask(root, &w.flow_map, false)));
                }
            }
            for (e, l) in lights.iter() {
                let m = global_matrix(e, &transforms, &parents, &mut self.scratch.parent_cache);
                let (_, rot, pos) = m.to_scale_rotation_translation();
                let mut dir = (rot * Vec3::NEG_Z).normalize();
                let mut color = Vec3::from_array(l.tint());
                let mut strength = l.strength();
                if l.kind == LightKind::Directional
                    && let Some(day) = days.get(e)
                {
                    let air = env.atmosphere.unwrap_or_default();
                    let lit = day.light(air.sun, self.sky.air(&air));
                    (dir, color, strength) = (-lit.to_light, lit.color, lit.intensity);
                    if !have_sun {
                        sky_sun = Some((lit.to_sun, lit.moon));
                    }
                }
                match l.kind {
                    // The first lit directional light is the sun; one at zero intensity is off
                    // (a stage's own sun, switched off while another stage is shown).
                    LightKind::Directional if !have_sun && strength > 0.0 => {
                        have_sun = true;
                        // With nothing to cast there is nothing to look up (light shafts are cut out by the
                        // maps, so they need them all the same).
                        let casters = (tracing && rt.shadows)
                            || env.light_shafts > 0.0
                            || self.scratch.casts.iter().any(|c| *c != Casts::No);
                        let shadows = l.cast_shadows && casters && scene_lo.x.is_finite();
                        frame.sun_dir = dir.extend(1.0).into();
                        frame.sun_color = (color * strength).extend(if shadows { 1.0 } else { 0.0 }).into();
                        frame.sky_params[1] = l.disc.max(0.0);
                        frame.mist[2] = (l.width_deg.clamp(0.0, 30.0) * 0.5).to_radians().tan();
                        let cookie = self.masks.ask(root, &l.cookie, false);
                        if cookie > 0.0 {
                            let size = l.cookie_size.max(0.01);
                            let at = l.cookie_drift.map(|v| (v as f64 * seconds).rem_euclid(size as f64) as f32);
                            frame.sun_cookie = [cookie, size, at[0], at[1]];
                        }
                        if shadows && tracing && rt.shadows {
                            frame.rt[0] = 1.0;
                            frame.rt[1] = (rt.sun_size_deg.clamp(0.0, 30.0) * 0.5).to_radians().tan();
                            frame.counts[2] = rt.shadow_rays.clamp(1, 16);
                        }
                        if shadows {
                            let c = match &mut self.stereo {
                                Some(s) => {
                                    let cover = s.cover;
                                    *s.cascades
                                        .get_or_insert_with(|| shadow::fit_cover(&cover, dir, scene_lo, scene_hi))
                                }
                                None => shadow::fit(view, aspect, dir, scene_lo, scene_hi),
                            };
                            for (i, cc) in c.list.iter().enumerate() {
                                frame.cascade_vp[i] = cc.view_proj.to_cols_array_2d();
                                frame.cascade_splits[i] = cc.split;
                                frame.cascade_texel[i] = cc.texel;
                            }
                            frame.camera_fwd[3] = c.count as f32;
                            paged = env.sharp_shadows
                                && scene_lo.is_finite()
                                && scene_hi.is_finite()
                                && self.no_pages.is_some()
                                && frame.rt[0] == 0.0
                                && self.stereo.is_none()
                                && self.debug == DebugView::Lit;
                            if paged {
                                if self.pages.is_none() {
                                    self.pages = Some(crate::pages::Pages::new(device));
                                    self.frame_bg = None;
                                }
                                let pages = self.pages.as_mut().expect("made above");
                                pages.begin(c.light_rot, scene_lo, scene_hi);
                                frame.pages_vp = pages.light_from_world().to_cols_array_2d();
                                let tall = if asked.keep.is_some() { out_height } else { height } as f32;
                                let pixel = 2.0 / (view.proj_matrix(aspect).y_axis.y * tall);
                                let [far, same] = if view.is_ortho() { [0.0, pixel] } else { [pixel, 0.0] };
                                frame.pages = [far, same, 0.0, view.far];
                            }
                            cascades = Some(c);
                        }
                    }
                    LightKind::Point | LightKind::Spot | LightKind::Rect if strength > 0.0 && l.range > 0.0 => {
                        // Its strength by how large its reach looks from here. One that reaches
                        // nothing in the picture comes after all that do, and still gets a place
                        // when there is one (a mirror may show what it lights). Both eyes rank
                        // alike, so neither tests its own frustum.
                        let near = (l.range / eye.distance(pos).max(l.range)).powi(2);
                        let seen = !one_view || shadow::sphere_in_frustum(&planes, pos, l.range);
                        let rect = l.kind == LightKind::Rect;
                        let size = Vec2::from_array(l.size).max(Vec2::splat(1e-3));
                        let whole = if rect { strength * size.x * size.y } else { strength };
                        let matters = whole * color.max_element() * near * if seen { 1.0 } else { 1e-6 };
                        let half_angle = if rect { RECT_SHADOW_DEG } else { l.spot_angle_deg };
                        let kind = match l.kind {
                            LightKind::Point => 1.0,
                            LightKind::Rect => 3.0,
                            _ => 2.0,
                        };
                        let lamp = GpuLight {
                            pos_range: pos.extend(l.range).into(),
                            color_intensity: color.extend(strength).into(),
                            dir_cos: dir.extend(half_angle.to_radians().cos()).into(),
                            kind: [kind, 0.0, 0.0, l.cast_shadows as u8 as f32],
                            right: (rot * Vec3::X).normalize().extend(size.x * 0.5).into(),
                            shape: [
                                size.y * 0.5,
                                if l.unit == LightUnit::Scene { 1.0 } else { 1e-4 },
                                self.masks.ask(root, &l.profile, true),
                                if rect { 0.0 } else { self.masks.ask(root, &l.cookie, false) },
                            ],
                        };
                        lamps.push((matters, (lamp, l.cast_shadows, ids::entity_bits(e).to_bits())));
                    }
                    _ => {}
                }
            }
            // The first sun to cast has its maps made (64 MB, which a world with none never holds).
            if cascades.is_some() && !self.shadows_made {
                (self.shadow_layers, self.shadow_array) = shadow_maps(device, SHADOW_SIZE);
                self.shadows_made = true;
                self.shadow_drawn = [None; CASCADES];
                self.frame_bg = None;
            }
            let masks_changed = self.masks.finish(device, &gpu.queue);
            // (A light's missing picture lets all light through; a current's is no current.)
            for (_, _, map) in &mut waters {
                if self.masks.broken(*map) {
                    *map = 0.0;
                }
            }
            if masks_changed {
                self.frame_bg = None;
                // The frame's inputs name a mask only by its layer.
                self.still.forget();
                self.masks_epoch += 1;
            }
            self.lights_skipped = keep_brightest(&mut lamps, MAX_LIGHTS + crowd::MOST) as u32;
            // (In whatever order they matter from here.)
            for (_, (lamp, ..)) in &lamps {
                lamps_print = lamps_print.wrapping_add(print_of(bytemuck::bytes_of(lamp)));
            }
            // The rest of a street's lamps, which cast no shadows, are found by where a point is.
            let rest = split_brightest(&mut lamps, MAX_LIGHTS);
            crowded = !rest.is_empty();
            for (_, (lamp, ..)) in &rest {
                crowd_area |= lamp.kind[0] > 2.5;
                crowd_masks |= lamp.shape[2] + lamp.shape[3] > 0.0;
            }
            if crowded && self.crowd.set(rest.iter().map(|(_, (lamp, ..))| *lamp)) {
                let (lamps, cells) =
                    (bytemuck::cast_slice(self.crowd.lamps()), bytemuck::cast_slice(self.crowd.cells()));
                if self.crowd_lamps.reserve(device, lamps.len() as u64)
                    | self.crowd_cells.reserve(device, cells.len() as u64)
                {
                    self.frame_bg = None;
                }
                gpu.queue.write_buffer(&self.crowd_lamps.buf, 0, lamps);
                gpu.queue.write_buffer(&self.crowd_cells.buf, 0, cells);
                // (The kept frame's inputs say how wide a cell is, not whose lamps are in it.)
                self.still.forget();
            }
            frame.lens[1] = if crowded { self.crowd.per_metre() } else { 0.0 };
            let n = lamps.len();
            for (slot, (_, (lamp, ..))) in frame.lights.iter_mut().zip(&lamps) {
                *slot = *lamp;
            }
            // Shadow maps for the lamps that matter most, while there are maps left.
            self.scratch.lamp_faces.clear();
            let mut casting: Vec<usize> = (0..n).filter(|&i| lamps[i].1.1).collect();
            casting.sort_by(|&a, &b| lamps[b].0.total_cmp(&lamps[a].0).then(a.cmp(&b)));
            casting.truncate(env.lamp_shadows as usize);
            // Handed out in the lamps' own order, so a map keeps its light while the view turns.
            casting.sort_unstable();
            for i in casting {
                let g = &mut frame.lights[i];
                let pos = Vec3::new(g.pos_range[0], g.pos_range[1], g.pos_range[2]);
                let spot = (g.kind[0] > 1.5).then(|| {
                    (Vec3::new(g.dir_cos[0], g.dir_cos[1], g.dir_cos[2]), g.dir_cos[3].clamp(-1.0, 1.0).acos())
                });
                let first = self.scratch.lamp_faces.len();
                if first + if spot.is_some() { 1 } else { 6 } > LAMP_FACES {
                    continue;
                }
                let (faces, texel) = shadow::lamp_faces(pos, g.pos_range[3], spot, lamps[i].1.2);
                for (k, f) in faces.iter().enumerate() {
                    frame.lamp_vp[first + k] = f.view_proj.to_cols_array_2d();
                }
                g.kind = [g.kind[0], (first + 1) as f32, texel, g.kind[3]];
                self.scratch.lamp_faces.extend(faces);
            }
            lamp_shadows = !self.scratch.lamp_faces.is_empty();
            if weather.as_ref().is_some_and(|w| w.falls()) {
                shelter = Some(self.scratch.lamp_faces.len());
                for reach in SHELTER_REACH {
                    let face = shadow::overhead(eye, reach);
                    frame.lamp_vp[self.scratch.lamp_faces.len()] = face.view_proj.to_cols_array_2d();
                    self.scratch.lamp_faces.push(face);
                }
            }
            frame.counts[0] = n as u32;
            // Which point and spot lights reach each instance, as bits: a surface is lit only by
            // the lights whose range touches its bounds, and one that none reaches pays for none.
            let reach: Vec<(Vec3, f32)> = frame.lights[..n]
                .iter()
                .map(|l| (Vec3::new(l.pos_range[0], l.pos_range[1], l.pos_range[2]), l.pos_range[3]))
                .collect();
            let s = &mut self.scratch;
            for (inst, sphere) in s.instances.iter_mut().zip(&s.spheres) {
                let (c, r) = (sphere.truncate(), sphere.w);
                let mut bits = 0u32;
                for (k, (pos, range)) in reach.iter().enumerate() {
                    let far = range + r;
                    if far > 0.0 && pos.distance_squared(c) < far * far {
                        bits |= 1 << k;
                    }
                }
                inst.veins_shape[2] = bits as f32;
            }
        }
        if casting {
            (frame.lens[2], frame.lens[3]) = (rt.bounce, rt.lamps as u8 as f32);
        }
        if tracing && rt.ao > 0.0 {
            frame.rt[2] = rt.ao.min(1.0);
            frame.rt[3] = rt.ao_radius.max(1e-3);
            frame.counts[3] = rt.ao_rays.clamp(1, 16);
        }
        if by_fields && let Some(fields) = &mut self.fields {
            let sun = cascades.as_ref().filter(|_| frame.rt[0] > 0.5).map(|c| Sun {
                to: -Vec3::new(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]),
                reach: c.list[c.count - 1].split,
                wide: frame.rt[1],
            });
            let dims = (frame.rt[2] > 0.0).then_some(frame.rt[3]);
            if fields.lay(device, &gpu.queue, view.eye, sun, dims) {
                self.frame_bg = None;
            }
        }
        let sun = (frame.sun_dir[3] > 0.5).then(|| -Vec3::new(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]));
        // ----- the sky, and its light from every side -----
        let root = self.res.asset_root.as_deref();
        let sun_at = sky_sun.or(sun.map(|s| (s, 0.0)));
        let now = self.capturing;
        let made = self.sky.update(device, &gpu.queue, &self.res.texture_layout, &env, sun_at, root, now);
        let image = made.as_ref().map(|m| &m.image);
        // The mean light from above, for what is lit by one colour (mist, particles).
        let overhead = match (image, env.ambient_color) {
            (_, Some(c)) => Vec3::from_array(c),
            (Some(i), None) => i.above,
            (None, None) => (Vec3::from_array(env.sky_zenith) + Vec3::from_array(env.sky_horizon)) * 0.5,
        };
        let photo = image.is_some_and(|i| !i.warped);
        let cube_size = if photo { crate::ibl::PHOTO_SIZE } else { crate::ibl::SIZE };
        if self.env_cube.size() != cube_size {
            self.env_cube = EnvCube::new(device, cube_size);
            self.frame_bg = None;
        }
        if let Some(i) = image {
            frame.sky_image[0] = if i.warped { 1.0 } else { 2.0 };
            frame.sky_image[1] = i.turn;
            if let Some(h) = env.hdri.as_ref().filter(|_| !i.warped) {
                (frame.sky_image[1], frame.sky_image[2]) = (h.turn_deg / 360.0, h.intensity.max(0.0));
            }
            if let Some(a) = env.atmosphere.filter(|_| i.warped) {
                frame.sky_image[2] = a.stars.max(0.0);
                frame.sky_image[3] = if view.is_ortho() { 0.0 } else { a.aerial.max(0.0) };
            }
            for (slot, c) in frame.sky_sh.iter_mut().zip(i.sh) {
                *slot = c.extend(0.0).into();
            }
        }
        match &made {
            Some(m) => self.env_cube.update(&gpu.queue, SkyKey::Image(self.sky.epoch), |_| m.cube.clone()),
            None => {
                let colors = SkyColors::of(&env);
                self.env_cube.update(&gpu.queue, SkyKey::Colors(colors.key()), |size| {
                    crate::ibl::bake(&Sky::Colors(colors), size).into()
                });
            }
        }
        // The same after the weather. (The sky it is drawn over is as it was.)
        let sky_above = match image {
            Some(i) => i.above,
            None => (Vec3::from_array(env.sky_zenith) + Vec3::from_array(env.sky_horizon)) * 0.5,
        };
        let clear_overhead = overhead;
        let overhead = match &weather {
            Some(w) => {
                frame.weather = w.uniform(shelter);
                let color = Vec3::from_slice(&frame.sun_color) * frame.sun_dir[3];
                w.grey(overhead, color, -frame.sun_dir[1])
            }
            None => overhead,
        };
        frame.weather.rainfall[2] = self.scratch.grounds as f32;
        frame.weather.rainfall[3] = self.scratch.shades as f32;
        // How much of the sun the air is lit by.
        let sun_left = weather.as_ref().map_or(1.0, |w| w.sun_left());
        for (slot, f) in self.scratch.figures.iter().enumerate() {
            frame.figures[slot] = figure_uniform(f, fwd, sun);
        }

        // ----- splat clouds: load, sort when the view changed -----
        let splat_count = {
            let transforms = world.view::<Transform>();
            let parents = world.view::<Parent>();
            let clouds: Vec<(EntityId, Mat4, String, f32, f32)> = world
                .view::<Splat>()
                .iter()
                // Splats are projected by focal length: an orthographic view leaves them out.
                .filter(|(_, s)| s.visible && !s.asset.is_empty() && !view.is_ortho())
                .map(|(e, s)| {
                    (
                        e,
                        global_matrix(e, &transforms, &parents, &mut self.scratch.parent_cache),
                        s.asset.clone(),
                        s.opacity,
                        // The exposure the post pass will apply, for true_color to undo (0: off).
                        if s.true_color { exposure.max(1e-3) } else { 0.0 },
                    )
                })
                .collect();
            let root = self.res.asset_root.clone();
            self.splats.prepare(
                device,
                &gpu.queue,
                root.as_deref(),
                &clouds,
                view.view_matrix(),
                view.proj_matrix(aspect),
                (width, height),
                film.map_or(ToneCurve::Neutral, |f| f.tone),
            )
        };

        // A lens's blur is not for the room behind a mixed-reality scene, a plan drawn without
        // perspective, or a channel.
        let dof_on = !view.depth_of_field.is_off() && self.debug == DebugView::Lit && !view.is_ortho() && !passthrough;
        // Past the depth where the lens spreads a point over `SOFT_SHADING_PX` or more, surfaces
        // are shaded the cheap way (`soft_far` in scene.wgsl): one shadow tap, no blend between
        // cascades, the sky's diffuse light for its reflection. The blur averages away more than
        // they leave out. With blur B (a share of the picture's height h) and the subject's far
        // side at s, a point at depth z is spread over B·h·(1 − s/z) pixels.
        if dof_on {
            let wide = view.depth_of_field.blur.min(velay_core::MAX_BLUR) * height as f32;
            if wide > SOFT_SHADING_PX {
                frame.lens[0] = view.depth_of_field.sharp_to() / (1.0 - SOFT_SHADING_PX / wide);
            }
        }
        // A frame drawn with one sample a pixel has its edges smoothed in the composite
        // (`Environment::edge_filter`). A direct frame has no composite, and keeps hard edges; so
        // does passthrough, whose empty pixels hold no colour to blend an edge with.
        let edges_smoothed = self.samples == 1 && asked.keep.is_none() && self.debug == DebugView::Lit && !passthrough;
        let fine_edges = env.fine_edges && edges_smoothed;
        let edge_filter_on = env.edge_filter && edges_smoothed && !fine_edges;
        if !fine_edges {
            self.fine_edges = None;
        }

        // ----- particles: one uniform per emitter, farthest first -----
        let particle_count = if self.debug == DebugView::Lit {
            let transforms = world.view::<Transform>();
            let parents = world.view::<Parent>();
            let s = &mut self.scratch;
            let mut emitters = Vec::new();
            // (Those that are solid things have been drawn with the scene.)
            for (e, p) in world.view::<velay_core::ParticleEmitter>().iter().filter(|(_, p)| p.visible && !p.solid) {
                let mut at = |e| global_matrix(e, &transforms, &parents, &mut s.parent_cache);
                let model = at(e);
                let births = s.births.of(world, p, &self.res, at);
                let picture = p.picture.as_ref().filter(|p| !p.texture.is_empty()).map(|p| {
                    let id = self.res.sprite_texture_for(device, &gpu.queue, &p.texture);
                    self.res.texture(id).view.clone()
                });
                emitters.push(crate::particles::Cloud { model, p: p.clone(), picture, births });
            }
            let trails: Vec<(Vec3, velay_core::Trail)> = (world.view::<velay_core::Trail>().iter())
                .filter(|(_, t)| t.visible && t.points.len() > 1)
                .map(|(e, t)| {
                    let at = global_matrix(e, &transforms, &parents, &mut s.parent_cache);
                    (at.w_axis.truncate(), t.clone())
                })
                .collect();
            self.particles.as_mut().map_or(0, |particles| {
                particles.prepare(
                    (device, &gpu.queue),
                    &crate::particles::ParticleFrame {
                        view_proj,
                        eye: view.eye,
                        right: view.rotation * Vec3::X,
                        up: view.rotation * Vec3::Y,
                        // A negative near marks an orthographic view, whose depth is linear.
                        near: if view.is_ortho() { -view.near } else { view.near },
                        far: view.far,
                        sun_dir: Vec3::new(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2]),
                        sun_color: Vec3::new(frame.sun_color[0], frame.sun_color[1], frame.sun_color[2]) * sun_left,
                        ambient: overhead * env.ambient_intensity,
                        fog_color: Vec3::from_array(env.fog_color),
                        fog_density: env.fog_density,
                        mist: [env.fog_base, env.fog_falloff.max(0.0)],
                        // The lens spreads a particle behind its subject into a disc, as it does the
                        // scene: `blur` is the disc's width as a share of the picture's height, and
                        // the picture is `2 / proj[1][1]` metres tall a metre in front of the camera.
                        lens: if dof_on {
                            let blur = view.depth_of_field.blur.min(velay_core::MAX_BLUR);
                            [view.depth_of_field.sharp_to(), blur * 2.0 / view.proj_matrix(aspect).y_axis.y]
                        } else {
                            [0.0; 2]
                        },
                    },
                    &emitters,
                    &trails,
                )
            })
        } else {
            0
        };
        // ----- smoke and fire, drawn with them -----
        let gas_count = if self.debug == DebugView::Lit && !world.view::<velay_core::Smoke>().is_empty() {
            let transforms = world.view::<Transform>();
            let parents = world.view::<Parent>();
            let kept = world.view::<velay_core::SmokeState>();
            let all: Vec<_> = world
                .view::<velay_core::Smoke>()
                .iter()
                .filter_map(|(e, g)| {
                    let at = global_matrix(e, &transforms, &parents, &mut self.scratch.parent_cache);
                    Some((e, at, g.clone(), kept.get(e)?.clone()))
                })
                .collect();
            let gas = match self.gas.take().filter(|g| g.multisampled() == (self.samples > 1)) {
                Some(g) => g,
                None => crate::gas::GasPass::new(device, HDR_FORMAT, self.samples > 1),
            };
            let of = |v: [f32; 4]| Vec3::new(v[0], v[1], v[2]);
            self.gas.insert(gas).prepare(
                device,
                &gpu.queue,
                &crate::gas::GasFrame {
                    view_proj: view_proj.to_cols_array_2d(),
                    inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                    cascade_vp: frame.cascade_vp,
                    cascade_splits: frame.cascade_splits,
                    eye: view.eye.extend(cascades.as_ref().map_or(0.0, |c| c.count as f32)).into(),
                    forward: of(frame.camera_fwd),
                    sun_dir: of(frame.sun_dir),
                    sun_color: of(frame.sun_color) * sun_left,
                    ambient: overhead * env.ambient_intensity,
                    fog: [env.fog_color[0], env.fog_color[1], env.fog_color[2], env.fog_density.max(0.0)],
                    mist: [env.fog_base, env.fog_falloff.max(0.0)],
                },
                &all,
            )
        } else {
            self.gas = None;
            0
        };
        let clouds = particle_count + gas_count;

        // ----- planar reflection: the scene mirrored across the reflecting surface -----
        // The mirrored view is the main view of the reflected world (`view_proj * R`), so the
        // reflection of a point lands exactly where the main camera sees it; a horizontal flip
        // undoes the winding change from the reflection, and the water samples at (1 - u, v).
        // The mirrored image, its size, and the rectangle of it the reflecting surface can show
        // (x, y, width, height in its pixels): the pass draws only there.
        let mut mirror_frame: Option<(FrameUniform, (u32, u32))> = None;
        let mut mirror_rect: Option<([u32; 4], Mat4)> = None;
        if let Some((m, refl)) = self.scratch.mirror.clone() {
            let p0 = m.transform_point3(Vec3::ZERO);
            let n = m.transform_vector3(Vec3::Y).normalize_or_zero();
            let d = n.dot(p0);
            if n != Vec3::ZERO && n.dot(view.eye) > d + 1e-3 {
                let reflect = Mat4::from_cols(
                    (Vec3::X - 2.0 * n.x * n).extend(0.0),
                    (Vec3::Y - 2.0 * n.y * n).extend(0.0),
                    (Vec3::Z - 2.0 * n.z * n).extend(0.0),
                    (2.0 * d * n).extend(1.0),
                );
                let vp = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * view_proj * reflect;
                let scale = refl.resolution.clamp(0.25, 1.0);
                let size = (((width as f32 * scale) as u32).max(1), ((height as f32 * scale) as u32).max(1));
                let time = world.resource::<Time>().map(|t| t.elapsed as f32).unwrap_or(0.0);
                frame.water = [refl.strength.clamp(0.0, 1.0), refl.ripple.max(0.0), time, 0.0];
                let mut mf = frame;
                mf.view_proj = vp.to_cols_array_2d();
                mf.inv_view_proj = vp.inverse().to_cols_array_2d();
                mf.camera_pos = reflect.transform_point3(view.eye).extend(frame.camera_pos[3]).into();
                mf.camera_fwd = reflect.transform_vector3(fwd).extend(frame.camera_fwd[3]).into();
                // A little above the surface, so the surface itself (and z-fighting ground at
                // its edge) never shows in its own reflection.
                mf.clip_plane = n.extend(-d - 0.02).into();
                mf.water[3] = 1.0;
                // What the water shows is rippled and faint (and blurred as the water is, not by
                // its own depth): every surface in it is shaded the cheap way (`soft_far`), one
                // shadow tap and the sky's diffuse light for its reflection.
                mf.lens = [1e-3, frame.lens[1], 0.0, 0.0];
                // Its own size, no traced texture to read, and the frame's choice of shadow filter.
                mf.viewport = [size.0 as f32, size.1 as f32, 0.0, frame.viewport[3]];
                // No traced light in the mirrored view. It has no traced texture to look up, so
                // every fragment would cast its own rays inside a multisampled pass: several
                // times the cost of the whole frame, for a rippled reflection that fades toward
                // the viewer's feet. The reflection is lit as a world without ray tracing is.
                (mf.rt[0], mf.rt[2]) = (0.0, 0.0);
                mirror_rect = mirror_window(&self.scratch.mirror_top, vp, size, refl.ripple);
                mirror_frame = Some((mf, size));
            }
        }

        // The planar mirror's own mesh. (Its parts are one entity's instances, which follow one another.)
        let own = self.scratch.mirror_parts.iter().map(|p| p.2);
        if let (Some(first), Some(last)) = (own.clone().min(), own.max()) {
            frame.mirror_count[1..3].copy_from_slice(&[first, last - first + 1]);
        }

        // ----- culling -----
        let planes = shadow::frustum_planes(plain_view_proj);
        // Culled against the mirrored view narrowed to the surface's rectangle: what lies outside
        // it is never seen in the water.
        let mirror_planes = mirror_frame.as_ref().map(|(mf, _)| {
            let vp = Mat4::from_cols_array_2d(&mf.view_proj);
            shadow::frustum_planes(mirror_rect.as_ref().map_or(vp, |(_, crop)| *crop * vp))
        });
        let mirror_clip = mirror_frame.as_ref().map_or(Vec4::ZERO, |(mf, _)| Vec4::from_array(mf.clip_plane));
        self.cull(&planes, cascades.as_ref(), mirror_planes.as_ref(), mirror_clip);
        // (The sun's maps are the first eye's.)
        self.choose_fine(&lod, &planes, cascades.as_ref().filter(|_| !second_eye));
        // Whether a picture that is held in squares is on anything.
        let mosaic = self.mosaics.as_ref().is_some_and(|m| m.drawn());
        if let Some(m) = self.mosaics.as_mut().filter(|_| mosaic) {
            m.bring(device, &gpu.queue, self.capturing);
            if !std::mem::replace(&mut self.mosaics_bound, true) {
                self.frame_bg = None;
            }
        }
        if let Some(pages) = self.pages.as_mut().filter(|_| paged) {
            let casters = casters_of(&self.scratch, &self.res);
            pages.gather(device, &gpu.queue, &casters, |m| self.res.model(m), self.capturing);
            frame.pages[2] = pages.bias();
            if let Some((mf, _)) = &mut mirror_frame {
                mf.pages = frame.pages;
            }
        }
        {
            let s = &mut self.scratch;
            s.pass_indices[WATER_PASS].clear();
            if mirror_frame.is_some() {
                s.pass_indices[WATER_PASS].extend(s.mirror_parts.iter().map(|p| p.2));
            }
            s.pass_indices[CATCHER_PASS].clear();
            s.pass_indices[CATCHER_PASS].extend(s.catcher_parts.iter().map(|p| p.2));
            s.pass_indices[CATCHER_PASS].extend(s.silhouette_parts.iter().map(|p| p.2));
        }
        // The mirrored view's own number of samples (`Reflection::edge_samples`), with the
        // pipelines for it at hand.
        let mirror_samples = match self.scratch.mirror.as_ref().map_or(0, |(_, refl)| refl.edge_samples) {
            0 => self.samples,
            n => self.samples_for(n),
        };
        if let Some((_, size)) = &mirror_frame {
            self.ensure_mirror_targets(device, size.0, size.1, mirror_samples);
            if mirror_samples != self.samples && !self.other_pipes.contains_key(&mirror_samples) {
                let pipes = ScenePipelines::new(mirror_samples);
                self.other_pipes.insert(mirror_samples, pipes);
            }
        }
        // A frame whose finish is only a tone curve per pixel is drawn straight into the target,
        // tone mapped as each pixel is shaded: no HDR image is stored and read back, and no
        // full-screen pass follows. On a tile GPU (a headset's, a phone's) that copy cost about
        // as much as drawing the scene. Anything that needs the whole frame first (bloom, the
        // painterly passes, a vignette or grade, contact shadows, depth of field, particles, a
        // mirror, a UI backdrop, splats) or a scaled render keeps the HDR path. Passthrough
        // only, for now: the sky has no direct variant yet.
        // (Splats lie over the surfaces without being any: a ray would find what is behind them.)
        // (A traced picture has all of its own light in it already.)
        let traced = self.over.is_some();
        let glancing = (env.screen_reflections > 0.0 || mirroring)
            && !traced
            && self.debug == DebugView::Lit
            && self.splats.is_empty();
        let skin_reach = if env.skin_scatter > 0.0 { env.skin_scatter.min(crate::skin::MOST) } else { 0.0 };
        let skins: Vec<bool> = if skin_reach > 0.0 && !traced && self.debug == DebugView::Lit && !passthrough {
            let s = &self.scratch;
            let any = |b: &Bucket| b.items.iter().any(|&i| s.instances[i as usize].figure[0] > 0.0);
            s.buckets.iter().map(|b| b.laid == 0 && !b.glass && !b.panel && any(b)).collect()
        } else {
            Vec::new()
        };
        let skinny = skins.contains(&true);
        let wet = !waters.is_empty();
        let near_light = env.near_light.filter(|n| {
            let does = n.occlusion > 0.0 || n.bounce > 0.0 || n.contact > 0.0;
            does && !traced && self.debug == DebugView::Lit && !passthrough && self.splats.is_empty()
        });
        let air = foggy
            .then(|| {
                let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
                let volumes: Vec<_> = world
                    .view::<velay_core::FogVolume>()
                    .iter()
                    .map(|(e, v)| (*v, global_matrix(e, &transforms, &parents, &mut self.scratch.parent_cache)))
                    .collect();
                let clock = world.resource::<Time>().map_or(0.0, |t| t.elapsed);
                crate::fog::FogUniform::new(env.lit_fog.as_ref(), &volumes, view.eye, clock)
            })
            .flatten()
            // (Splats leave no depth: they would be as deep in it as what is behind them.)
            .filter(|_| self.debug == DebugView::Lit && !view.is_ortho() && !passthrough && self.splats.is_empty());
        let glass_fogged = air.is_some() && self.kit.glass_fog_pl.is_some();
        let direct = passthrough
            && !traced
            && !backdrop
            && self.debug == DebugView::Lit
            && format.is_srgb()
            && (width, height) == (out_width, out_height)
            && env.bloom <= 0.0
            && env.vignette <= 0.0
            && env.grade == velay_core::Grade::default()
            && film.is_none()
            && !(env.ssao > 0.0 && !view.is_ortho())
            && !glancing
            && !skinny
            && !dof_on
            && !wet
            && weather.is_none()
            && !asked.any()
            && clouds == 0
            && mirror_frame.is_none()
            && self.splats.is_empty();
        self.direct = direct;
        let out = direct.then_some(format);
        // ----- light that goes about the scene -----
        let lively = env.live_light.filter(|l| {
            l.intensity > 0.0
                && l.intensity.is_finite()
                && self.live_works
                && self.debug == DebugView::Lit
                && !passthrough
                && scene_lo.x.is_finite()
        });
        if self.lively != lively.is_some() {
            self.lively = lively.is_some();
            self.frame_bg = None;
        }
        if env.live_light.is_none()
            && let Some(live) = &mut self.live
        {
            live.rest();
        }
        // What is drawn into its blocks this frame.
        let mut live_draws: (Vec<u32>, Vec<Draw>) = Default::default();
        if let Some(l) = &lively {
            let live = self.live.get_or_insert_with(|| crate::live::LivePass::new(device, &self.res.material_layout));
            // (The second eye is lit as the first is.)
            if !second_eye {
                let s = &self.scratch;
                let mut shape = rustc_hash::FxHasher::default();
                for v in [self.res.model_epoch, self.res.content_epoch, self.res.morph_generation] {
                    shape.write_u64(v);
                }
                for i in &s.instances {
                    // (Which lamps reach it goes by the order they matter in from here.)
                    let mut i = *i;
                    i.veins_shape[2] = 0.0;
                    shape.write(bytemuck::bytes_of(&i));
                }
                // (All but the ground under things, which comes and goes with the camera.)
                let own = if s.grounds > 0 { s.grounds } else { s.joints.len() };
                shape.write(bytemuck::cast_slice(&s.joints[..own]));
                for b in s.buckets.iter().filter(|b| !b.items.is_empty()) {
                    shape.write(bytemuck::cast_slice(&[b.model, b.part as u32, b.set]));
                    shape.write(bytemuck::cast_slice(&b.items));
                }
                let mut lights = rustc_hash::FxHasher::default();
                lights.write_u64(lamps_print);
                lights.write_u64(self.masks_epoch);
                lights.write_u64(self.sky.epoch.into());
                let c = |v: [f32; 4]| [v[0], v[1], v[2]];
                let f = &frame;
                let w = &f.weather;
                let clouds = [w.clouds, w.cloud_drift, w.cloud_shade, [0.0, 0.0, w.weather[2], 0.0]];
                for v in [f.sky_zenith, f.ambient, f.sky_band, f.sun_dir, f.sun_cookie, f.sky_image]
                    .into_iter()
                    .chain(clouds)
                {
                    lights.write(bytemuck::bytes_of(&v));
                }
                for v in [c(f.sky_horizon), c(f.ground), c(f.sun_color), [f.sky_params[0], l.intensity, 0.0]] {
                    lights.write(bytemuck::bytes_of(&v));
                }
                lights.write(bytemuck::cast_slice(&f.sky_sh));
                let (eye, forward) =
                    self.stereo.as_ref().map_or((view.eye, fwd), |st| (st.cover.eye, st.cover.rotation * Vec3::NEG_Z));
                let made = live.plan(
                    device,
                    l,
                    (eye, forward),
                    (scene_lo, scene_hi),
                    shape.finish(),
                    lights.finish(),
                    self.capturing,
                );
                if made {
                    self.frame_bg = None;
                }
                if let Some((lo, hi)) = live.draws() {
                    let (list, draws) = &mut live_draws;
                    for (k, b) in s.buckets.iter().enumerate() {
                        if b.glass || b.panel || b.laid > 0 {
                            continue;
                        }
                        let first = list.len() as u32;
                        list.extend(b.items.iter().filter(|&&i| {
                            let at = s.spheres[i as usize];
                            let c = at.truncate();
                            s.casts[i as usize] != Casts::Only && c.clamp(lo, hi).distance_squared(c) <= at.w * at.w
                        }));
                        let count = list.len() as u32 - first;
                        if count > 0 {
                            draws.push(Draw { bucket: k as u32, first, count, clipped: false, laid: None });
                        }
                    }
                }
            }
            if let Some(lies) = live.lies {
                frame.probe_min = lies.min.extend(l.intensity).into();
                // (Less than none tells the shaders whose light it is.)
                frame.probe_size = lies.size.extend(-lies.gap).into();
                if let Some((mf, _)) = &mut mirror_frame {
                    (mf.probe_min, mf.probe_size) = (frame.probe_min, frame.probe_size);
                }
            }
        }
        // The shader variant each bucket is drawn with, made now if this is its first frame.
        let mut unmade: Vec<LeanKey> = Vec::new();
        let lights = &frame.lights[..frame.counts[0] as usize];
        let features = (if direct { LeanKey::DIRECT } else { 0 })
            | (if self.debug != DebugView::Lit { LeanKey::DEBUG } else { 0 })
            | (if frame.counts[0] > 0 { LeanKey::LIGHTS } else { 0 })
            | (if crowded { LeanKey::CROWD } else { 0 })
            | (if frame.probe_min[3] > 0.0 { LeanKey::PROBES } else { 0 })
            | (if frame.mirror_count[0] > 0 { LeanKey::MIRRORS } else { 0 })
            | (if lamp_shadows { LeanKey::LAMP_SHADOWS } else { 0 })
            | (if casting && rt.bounce > 0.0 { LeanKey::BOUNCE } else { 0 })
            | (if casting && rt.lamps { LeanKey::LAMP_RAYS } else { 0 })
            | (if by_fields { LeanKey::FIELDS } else { 0 })
            | (if paged { LeanKey::PAGES } else { 0 })
            | (if weather.is_some() { LeanKey::WEATHER } else { 0 })
            | (if !self.scratch.figures.is_empty() { LeanKey::FIGURES } else { 0 })
            | (if self.scratch.painted { LeanKey::PAINTED } else { 0 })
            | (if self.scratch.shades > 0 { LeanKey::LIMBS } else { 0 })
            | (if frame.sky_image[0] > 0.5 { LeanKey::SKY } else { 0 })
            | (if crowd_area || lights.iter().any(|l| l.kind[0] > 2.5) { LeanKey::AREA } else { 0 })
            | (if crowd_masks || frame.sun_cookie[0] > 0.0 || lights.iter().any(|l| l.shape[2] + l.shape[3] > 0.0) {
                LeanKey::MASKS
            } else {
                0
            });
        // What water with a depth takes from the scene's shader.
        let wet_parts = features & (LeanKey::MIRRORS | LeanKey::SKY | LeanKey::WEATHER | LeanKey::FIELDS);
        if wet {
            let samples = self.samples;
            let pass = match self.water.take().filter(|p| p.samples() == samples) {
                Some(p) => p,
                None => crate::water::WaterPass::new(device, &gpu.queue, HDR_FORMAT, DEPTH_FORMAT, samples),
            };
            let pass = self.water.insert(pass);
            let seen = crate::water::WaterView { eye: view.eye, near: view.near, far: view.far };
            pass.take(device, &gpu.queue, &waters, &seen);
            if weather.is_some() {
                // (No snow lies on the bottom of a lake.)
                frame.weather.under(pass.footprints());
                if let Some((mf, _)) = &mut mirror_frame {
                    mf.weather = frame.weather;
                }
            }
            pass.prepare(device, wet_parts, &self.frame_layout, |own| water_shader(&self.kit, wet_parts, own));
            if !self.splats.is_empty() {
                self.splats.prepare_over_water(device);
            }
        }
        // The parts of the scene's shader that say what light falls where.
        let near_parts = features
            & (LeanKey::LIGHTS
                | LeanKey::CROWD
                | LeanKey::LAMP_SHADOWS
                | LeanKey::AREA
                | LeanKey::MASKS
                | LeanKey::PROBES
                | LeanKey::SKY
                | LeanKey::WEATHER);
        // What light falls on a thing that only a reflection shows.
        let met_parts = near_parts | features & (LeanKey::MIRRORS | LeanKey::LAMP_RAYS | LeanKey::BOUNCE);
        let near_parts = near_parts | features & LeanKey::FIELDS;
        let kit = &self.kit;
        if looking || casting {
            self.hits.get_or_insert_with(|| HitBook::new(device));
        } else if env.ray_tracing.reflections <= 0.0 && env.ray_tracing.bounce <= 0.0 && !env.ray_tracing.lamps {
            self.hits = None;
        }
        if casting && let (Some(cast), Some(hits)) = (&mut self.cast, &self.hits) {
            cast.prepare(device, met_parts, (&self.frame_layout, &hits.layout), |own| {
                water_shader(kit, met_parts, own)
            });
        }
        if mirroring && let (Some(glance), Some(hits)) = (&mut self.glance, &self.hits) {
            glance.prepare_traces(device, met_parts, (&self.frame_layout, &hits.layout), |own| {
                water_shader(kit, met_parts, own)
            });
        }
        // (A drop takes a glowing rectangle for a small one.)
        let air_parts = near_parts & !LeanKey::AREA;
        if near_light.is_some() {
            let samples = self.samples;
            let pass = match self.near.take().filter(|p| p.samples() == samples) {
                Some(p) => p,
                None => crate::near::NearPass::new(device, HDR_FORMAT, samples),
            };
            let pass = self.near.insert(pass);
            pass.prepare(device, near_parts, &self.frame_layout, |own| water_shader(&self.kit, near_parts, own));
        }
        // (Its sun and lamps find their own way through the blocks.)
        let live_parts = near_parts & !(LeanKey::AREA | LeanKey::LAMP_SHADOWS) | LeanKey::PROBES;
        if lively.is_some()
            && let Some(live) = &mut self.live
        {
            live.prepare(device, live_parts, &self.air_layout, |own| water_shader(&self.kit, live_parts, own));
        }
        // The same, for the air between.
        if air.is_some() {
            let samples = self.samples;
            let pass = match self.fog.take().filter(|p| p.samples() == samples) {
                Some(p) => p,
                None => {
                    self.frame_bg = None;
                    crate::fog::FogPass::new(device, HDR_FORMAT, samples)
                }
            };
            let pass = self.fog.insert(pass);
            pass.prepare(device, air_parts, &self.air_layout, |own| water_shader(&self.kit, air_parts, own));
        }
        // What the gathering pass has no use for: lights, and how the finished colour is written.
        let gathering = features
            & (LeanKey::PROBES
                | LeanKey::BOUNCE
                | LeanKey::FIGURES
                | LeanKey::MIRRORS
                | LeanKey::PAINTED
                | LeanKey::LIMBS
                | LeanKey::SKY
                | LeanKey::WEATHER)
            | LeanKey::GATHER;
        let on_skin = features & !LeanKey::DIRECT | LeanKey::GATHER | LeanKey::SKIN;
        let passes = [
            (true, 0, self.samples, out, features),
            (true, REFLECT_PASS, mirror_samples, None, features & !LeanKey::DIRECT),
            (glancing, 0, 1, None, gathering),
            (skinny, 0, 1, None, on_skin),
        ];
        for (_, pass, samples, out, frame) in passes.into_iter().filter(|p| p.0) {
            for d in &self.scratch.pass_draws[pass] {
                let b = &self.scratch.buckets[d.bucket as usize];
                if b.glass && frame & LeanKey::GATHER != 0 {
                    continue;
                }
                if frame & LeanKey::SKIN != 0 && !skins[d.bucket as usize] {
                    continue;
                }
                let key = LeanKey {
                    samples,
                    skinned: b.skinned,
                    cut: b.cut || d.clipped,
                    maps: b.maps,
                    frame: frame | b.made(),
                    out,
                };
                // (Under water there is no fog, which is known only later.)
                let fogged =
                    (b.glass && glass_fogged).then_some(LeanKey { frame: key.frame | LeanKey::GLASS_FOG, ..key });
                for key in fogged.into_iter().chain((fogged.is_none() || wet).then_some(key)) {
                    if let Some(drawn) = &mut self.drawn {
                        drawn.with(key);
                    }
                    if !self.lean.contains_key(&key) && !unmade.contains(&key) {
                        unmade.push(key);
                    }
                }
            }
        }
        let making = web_time::Instant::now();
        self.take_warm(&mut unmade);
        let built = self.build_lean(device, unmade);
        self.drawn.iter_mut().for_each(|d| d.write(false));
        let pipelines_ms = if built > 0 { making.elapsed().as_secs_f32() * 1000.0 } else { 0.0 };
        if direct && !self.scratch.catcher_parts.is_empty() {
            let kit = &self.kit;
            let samples = self.samples;
            self.direct_catchers
                .entry((samples, format))
                .or_insert_with(|| catcher_pipeline(device, kit, samples, format));
        }
        if !self.scratch.silhouette_parts.is_empty() {
            let kit = &self.kit;
            let samples = self.samples;
            let target = if direct { format } else { HDR_FORMAT };
            self.silhouettes
                .entry((samples, target))
                .or_insert_with(|| silhouette_pipelines(device, kit, samples, target));
        }
        if direct && self.samples > 1 {
            self.ensure_direct_msaa(device, width, height, format);
        }

        // ----- uploads -----
        let mut hides = env.hide_covered && self.cull_works && !self.scratch.pass_indices[0].is_empty();
        // (What of the camera's list the GPU finds can be seen goes after all the lists.)
        let listed: usize = self.scratch.pass_indices.iter().map(Vec::len).sum();
        let live_from = listed + if hides { self.scratch.pass_indices[0].len() } else { 0 };
        let index_total = live_from + live_draws.0.len();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        // The ray-traced scene: this frame's casters (none when nothing traces), built once per
        // frame; a stereo frame's second eye reuses the first's.
        let mut build_tlas = false;
        if !second_eye && let Some(rt) = &mut self.rt {
            if (looking || casting)
                && let Some(hits) = &mut self.hits
            {
                let s = &mut self.scratch;
                hits.prepare(device, &gpu.queue, &mut enc, &self.res, &mut s.traced, &mut s.hit_parts);
            }
            let count = self.scratch.traced.len() as u32;
            if count > rt.capacity {
                *rt = SceneTlas::new(device, count.next_power_of_two());
                self.frame_bg = None;
            }
            // An empty scene that is already built as empty stays as it is.
            if count > 0 || rt.live != 0 {
                for i in 0..count.max(if rt.live == u32::MAX { 0 } else { rt.live }) as usize {
                    rt.tlas[i] = self.scratch.traced.get(i).filter(|t| t.mask > 0).and_then(|t| {
                        let blas = self.res.model(t.model).blas.as_ref()?;
                        Some(wgpu::TlasInstance::new(blas, t.rows, t.first, t.mask))
                    });
                }
                rt.live = count;
                build_tlas = true;
            }
        }
        if self.scratch.lamp_faces.len() > self.lamp_maps.layers.len() {
            self.lamp_maps = LampMaps::new(device, self.scratch.lamp_faces.len().next_multiple_of(6).min(LAMP_LAYERS));
            self.frame_bg = None;
        }
        self.reserve_buffers(device, index_total);
        if let Some(m) = self.mosaics.as_mut().filter(|_| mosaic) {
            frame.mosaic = m.look(&mut enc, self.capturing);
            if let Some((mf, _)) = &mut mirror_frame {
                mf.mosaic = frame.mosaic;
            }
        }
        // Bulk per-frame data goes through reused staging chunks: `Queue::write_buffer` would
        // allocate a fresh staging buffer per call, which at 100k instances is most of the cost.
        if build_tlas && let Some(rt) = &self.rt {
            enc.build_acceleration_structures(std::iter::empty(), [&rt.tlas]);
        }
        let s = &self.scratch;
        let belt = &mut self.belt;
        let mut upload = |enc: &mut wgpu::CommandEncoder, buf: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
            if let Some(size) = wgpu::BufferSize::new(bytes.len() as u64) {
                belt.write_buffer(enc, buf, offset, size).copy_from_slice(bytes);
            }
        };
        upload(&mut enc, &self.instance_buf.buf, 0, bytemuck::cast_slice(&s.instances));
        let mut pass_base = [0u32; PASSES];
        let mut offset = 0u64;
        for (p, list) in s.pass_indices.iter().enumerate() {
            pass_base[p] = (offset / 4) as u32;
            upload(&mut enc, &self.index_buf.buf, offset, bytemuck::cast_slice(list));
            offset += (list.len() * 4) as u64;
        }
        upload(&mut enc, &self.index_buf.buf, live_from as u64 * 4, bytemuck::cast_slice(&live_draws.0));
        upload(&mut enc, &self.joint_buf.buf, 0, bytemuck::cast_slice(&s.joints));
        self.belt.finish();
        gpu.queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame));
        if let Some((mf, _)) = &mirror_frame {
            gpu.queue.write_buffer(&self.mirror_frame_buf, 0, bytemuck::bytes_of(mf));
        }
        if let Some(c) = &cascades {
            for (i, cc) in c.list.iter().enumerate() {
                gpu.queue.write_buffer(
                    &self.cascade_buf,
                    i as u64 * CASCADE_STRIDE,
                    bytemuck::bytes_of(&cc.view_proj.to_cols_array_2d()),
                );
            }
        }
        for (i, f) in self.scratch.lamp_faces.iter().enumerate() {
            gpu.queue.write_buffer(
                &self.cascade_buf,
                (CASCADES + 1 + i) as u64 * CASCADE_STRIDE,
                bytemuck::bytes_of(&f.view_proj.to_cols_array_2d()),
            );
        }
        if trace_size.is_some() || hides {
            gpu.queue.write_buffer(
                &self.cascade_buf,
                CASCADES as u64 * CASCADE_STRIDE,
                bytemuck::bytes_of(&frame.view_proj),
            );
        }

        // ----- the still scene: is this frame's the one kept? -----
        // Kept only for a lit, flat frame that draws through the HDR image, with every mesh
        // loaded, no splats (sorted per frame) and no world-space panel drawn again this frame.
        let ssao_on =
            env.ssao > 0.0 && !traced && near_light.is_none() && self.debug == DebugView::Lit && !view.is_ortho();
        // With the sun's shadow traced, the shadow maps lack what the rays see to.
        let shafts_on = env.light_shafts > 0.0
            && self.debug == DebugView::Lit
            && !view.is_ortho()
            && !passthrough
            && cascades.is_some()
            && frame.rt[0] == 0.0;
        // Drawn over the lit image and its depth, so not where a frame has none of its own.
        let mist = env.mist.as_ref().filter(|m| {
            m.density > 0.0
                && m.depth > 0.0
                && self.debug == DebugView::Lit
                && !view.is_ortho()
                && !passthrough
                && !direct
        });
        let mist_moves = mist.is_some_and(|m| m.drift != [0.0; 2]);
        // Compared (to say whether the frame is settled) whenever the inputs say everything; the
        // scene kept and reused only where it can be copied back (not drawn straight to the
        // target, nor over a backdrop).
        let comparable = self.still_on
            && env.still_frames
            && self.stereo.is_none()
            && self.debug == DebugView::Lit
            && missing == 0
            && self.splats.is_empty()
            && self.ui.panels_redrawn() == 0;
        let keepable = comparable && !direct && !backdrop;
        let still = if comparable {
            let k = &mut self.still.next;
            k.clear();
            for v in [width, height, self.samples, mirror_samples, features, clouds.min(1)] {
                put(k, &v);
            }
            put(k, &(if glancing { env.screen_reflections } else { 0.0 }));
            put(k, &(if mirroring { rt.reflections } else { 0.0 }));
            put(k, &[if casting { rt.bounce } else { 0.0 }, (casting && rt.lamps) as u8 as f32]);
            put(k, &((glancing && env.scattered_reflections) as u8));
            put(k, &(if skinny { skin_reach } else { 0.0 }));
            // (With their clocks in it: water is still only while the world is.)
            if let Some(water) = self.water.as_ref().filter(|_| wet) {
                k.extend_from_slice(bytemuck::cast_slice(&water.bodies));
            }
            if let Some(w) = &weather {
                w.put(k);
            }
            for v in [dof_on, ssao_on, shafts_on, tracing, mist.is_some(), near_light.is_some(), air.is_some()] {
                put(k, &(v as u8));
            }
            // (With how far it has drifted.)
            if let Some(a) = &air {
                put(k, a);
            }
            put(k, &self.probes.epoch);
            put(k, &self.fields.as_ref().map_or(0, |f| f.epoch));
            put(k, &self.mosaics.as_ref().filter(|_| mosaic).map_or(0, |m| m.epoch));
            put(k, &self.pages.as_ref().filter(|_| paged).map_or(0, |p| p.epoch));
            put(k, &self.live.as_ref().filter(|_| self.lively).map_or(0, |l| l.epoch));
            put(k, &self.mirrors.epoch);
            put(k, &trace_size.unwrap_or((0, 0)).0);
            put(k, &trace_size.unwrap_or((0, 0)).1);
            for v in [self.res.model_epoch, self.res.content_epoch, self.res.morph_generation] {
                put(k, &v);
            }
            // The frame's uniform holds the camera, the sun and its cascades, the lamps, the sky
            // and the water's clock. The clock is compared on its own (`Still::step`), so
            // rippling water is never still but can be settled.
            let mut f = frame;
            f.water[2] = 0.0;
            // (Nor do the pixels that ask, others each frame.)
            f.mosaic = [0.0, 0.0, 0.0, f.mosaic[3]];
            // (Nor does the nudge within a pixel, which every frame has another of.)
            f.view_proj = plain_view_proj.to_cols_array_2d();
            f.inv_view_proj = plain_view_proj.inverse().to_cols_array_2d();
            put(k, &f);
            if let Some((mf, size)) = &mirror_frame {
                let mut mf = *mf;
                mf.water[2] = 0.0;
                mf.mosaic = f.mosaic;
                if asked.keep.is_some() {
                    // (It follows from the frame's own, and the mirror's place among the instances.)
                    mf.view_proj = Mat4::IDENTITY.to_cols_array_2d();
                    mf.inv_view_proj = mf.view_proj;
                }
                put(k, &mf);
                put(k, &size.0);
                put(k, &size.1);
            }
            k.extend_from_slice(bytemuck::cast_slice(&s.instances));
            k.extend_from_slice(bytemuck::cast_slice(&s.joints));
            for p in 0..PASSES {
                put(k, &(s.pass_indices[p].len() as u32));
                k.extend_from_slice(bytemuck::cast_slice(&s.pass_indices[p]));
                put(k, &(s.pass_draws[p].len() as u32));
                for d in &s.pass_draws[p] {
                    for v in [d.bucket, d.first, d.count, d.clipped as u32] {
                        put(k, &v);
                    }
                    put(k, &d.laid.map_or(0, |l| l.print ^ l.count as u64));
                }
            }
            for b in &s.buckets {
                for v in [b.model, b.part as u32, b.set, b.skinned as u32, b.cut as u32, b.maps as u32, b.panel as u32]
                {
                    put(k, &v);
                }
                put(k, &b.laid);
                put(k, &(b.glass as u32));
            }
            for list in [&s.mirror_parts, &s.catcher_parts, &s.silhouette_parts] {
                put(k, &(list.len() as u32));
                for &(model, part, inst) in list.iter() {
                    for v in [model, part as u32, inst] {
                        put(k, &v);
                    }
                }
            }
            self.still.step(&env, view, frame.water[2])
        } else {
            self.still.forget();
            (StillStep::Draw, false)
        };
        let (still, settled) = still;
        // Every input the same, the clock too: the picture up to the lens is the last one's.
        let same_scene = still != StillStep::Draw;
        let still = if keepable {
            still
        } else {
            self.still.kept = false;
            StillStep::Draw
        };
        // Frames laid over each other go on being drawn until the still picture has all its places
        // within a pixel. Then the finished one is shown as it is.
        let still = match &mut self.motion {
            Some(m) if asked.keep.is_some() => {
                self.still.kept = false;
                let done = m.settle(same_scene && clouds == 0 && !mist_moves);
                if done && keepable { StillStep::Reuse } else { StillStep::Draw }
            }
            _ => still,
        };
        // So does light that rays gather a little more of each frame.
        let gathering_light = self.cast.as_mut().is_some_and(|c| !c.settle(same_scene));
        // And the squares of the sun's shadow that it shows something in are found a part at a time.
        let looking_on = paged && self.pages.as_mut().is_some_and(|p| !p.settle(same_scene));
        // (So are the squares of a large picture.)
        let looking_on = looking_on | (mosaic && self.mosaics.as_mut().is_some_and(|m| !m.settle(same_scene)));
        let still = if gathering_light || looking_on {
            self.still.kept = false;
            StillStep::Draw
        } else {
            still
        };
        let finishing = asked.keep.is_some() && still != StillStep::Reuse;
        let reuse = still == StillStep::Reuse;
        if reuse {
            self.pace.rest();
        }
        // Only the water's clock moved: the scene under the water can be laid back as it was
        // kept, the reflection left as it is (it never reads the clock) and the water drawn
        // again. Kept only for a single-sampled frame whose water is the last thing the main
        // pass draws: no traced light, contact shadows, splats, shadow catchers or silhouettes,
        // which are drawn over the water or read the frame's own depth before it.
        let calm_possible = keepable
            && asked.keep.is_none()
            && !paged
            && !mosaic
            && settled
            && self.samples == 1
            && !tracing
            && !ssao_on
            && near_light.is_none()
            && air.is_none()
            && !s.glass
            && !glancing
            && !skinny
            && !wet
            && weather.is_none()
            && !shafts_on
            && !passthrough
            && mirror_frame.is_some()
            && self.splats.is_empty()
            && s.catcher_parts.is_empty()
            && s.silhouette_parts.is_empty();
        if !calm_possible {
            self.still.calm_kept = false;
        }
        let water_only = calm_possible && still == StillStep::Draw && self.still.calm_kept;
        let keep_calm = calm_possible && still == StillStep::Draw && !self.still.calm_kept;
        if keep_calm {
            let size = self.targets.as_ref().map(|t| t.size).unwrap_or((1, 1));
            if self.still.calm.as_ref().is_none_or(|(_, s)| *s != size) {
                let image = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("calm scene"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                self.still.calm = Some((image, size));
            }
        }

        let mut stats = FrameStats {
            pipelines_built: built,
            pipelines_ms,
            still: reuse,
            calm: water_only,
            settled,
            missing_meshes: missing,
            splats: splat_count,
            particles: particle_count,
            traced_instances: if any_rays { s.traced.len() as u32 } else { 0 },
            fine_instances: self.scratch.pass_draws[0].iter().filter(|d| d.laid.is_some()).count() as u32,
            field_instances: if by_fields { self.fields.as_ref().map_or(0, |f| f.live() as u32) } else { 0 },
            ..Default::default()
        };
        let res = &self.res;
        let frame_bg = self.frame_bg.as_ref().unwrap();
        let shadow_bg = self.shadow_bg.as_ref().unwrap();

        // ----- what is drawn by clusters -----
        if let Some(fine) = self.fine.as_mut().filter(|_| !reuse) {
            fine.lay(device, &gpu.queue, &mut enc);
        }
        let unhidden = Seen { args: None, corners: self.fine.as_ref().map(|f| f.corners()) };

        // ----- shadow cascades -----
        for c in 0..if second_eye || reuse { 0 } else { CASCADES } {
            // A layer that would be drawn from just what it already holds is left alone: with
            // the camera and the world still, that is every layer, every frame.
            // No sun: the layer is cleared and nothing is drawn into it.
            let print = cascades.as_ref().map_or(Some(0), |k| shadow_print(s, res, &k.list[c].view_proj, c + 1));
            if print.is_some() && print == self.shadow_drawn[c] {
                continue;
            }
            self.shadow_drawn[c] = print;
            stats.shadow_passes += 1;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layers[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.pass("shadow"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if cascades.is_none() {
                continue;
            }
            pass.set_bind_group(0, shadow_bg, &[(c as u64 * CASCADE_STRIDE) as u32]);
            let mut skinned_bound: Option<bool> = None;
            for d in &s.pass_draws[c + 1] {
                let b = &s.buckets[d.bucket as usize];
                if skinned_bound != Some(b.skinned) {
                    pass.set_pipeline(
                        self.depth_pipes.get(device, if b.skinned { DepthOnly::CastSkinned } else { DepthOnly::Cast }),
                    );
                    skinned_bound = Some(b.skinned);
                }
                draw_seen(&mut pass, res.model(b.model), b, (0, d), pass_base[c + 1], unhidden);
                stats.shadow_draw_calls += 1;
            }
        }

        // ----- the sun's shadow in squares -----
        if let Some(pages) = self.pages.as_mut().filter(|_| paged) {
            let bind = |places: &wgpu::Buffer, list: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("shadow squares"),
                    layout: &self.shadow_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: places,
                                offset: 0,
                                size: wgpu::BufferSize::new(64),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 1, resource: self.instance_buf.buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: list.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: self.joint_buf.buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: res.morph_buf.as_entire_binding() },
                    ],
                })
            };
            let pipes = [DepthOnly::Cast, DepthOnly::CastSkinned].map(|k| self.depth_pipes.get(device, k).clone());
            pages.draw(device, &gpu.queue, &mut enc, &self.timer, bind, |pass, skinned, model, part, list| {
                pass.set_pipeline(&pipes[skinned as usize]);
                let model = res.model(model);
                let part = &model.parts[part as usize];
                bind_model(pass, model, skinned);
                pass.draw_indexed(part.first_index..part.first_index + part.index_count, part.base_vertex, list);
                stats.shadow_draw_calls += 1;
            });
            (stats.shadow_squares, stats.shadow_squares_waiting) = (pages.drawn(), pages.waiting());
        }

        // ----- lamp shadow maps -----
        for i in 0..if second_eye || reuse { 0 } else { s.lamp_faces.len() } {
            let list = LAMP_PASS + i;
            let print = shadow_print(s, res, &s.lamp_faces[i].view_proj, list);
            if print.is_some() && print == self.lamp_maps.drawn[i] {
                continue;
            }
            self.lamp_maps.drawn[i] = print;
            stats.lamp_shadow_passes += 1;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lamp shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.lamp_maps.layers[i],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.pass("shadow"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, shadow_bg, &[((CASCADES + 1 + i) as u64 * CASCADE_STRIDE) as u32]);
            let mut skinned_bound: Option<bool> = None;
            for d in &s.pass_draws[list] {
                let b = &s.buckets[d.bucket as usize];
                if skinned_bound != Some(b.skinned) {
                    pass.set_pipeline(
                        self.depth_pipes.get(device, if b.skinned { DepthOnly::CastSkinned } else { DepthOnly::Cast }),
                    );
                    skinned_bound = Some(b.skinned);
                }
                draw_bucket(&mut pass, res.model(b.model), b, pass_base[list] + d.first, d.count);
                stats.shadow_draw_calls += 1;
            }
        }

        // ----- light that goes about the scene -----
        if lively.is_some()
            && !second_eye
            && let (Some(live), Some(air)) = (&mut self.live, &self.air_bg)
        {
            let scene = [&self.instance_buf.buf, &self.index_buf.buf, &self.joint_buf.buf, &res.morph_buf];
            live.run(
                device,
                &gpu.queue,
                &mut enc,
                live_parts,
                (air, &self.env_cube.view),
                scene,
                &self.timer,
                |pass, pipes| {
                    let (mut skinned, mut maps) = (None, None);
                    for d in &live_draws.1 {
                        let b = &s.buckets[d.bucket as usize];
                        let own = (b.skinned, b.tinted && !b.placed);
                        if skinned != Some(own) {
                            pass.set_pipeline(&pipes[own.0 as usize][own.1 as usize]);
                            skinned = Some(own);
                        }
                        if maps != Some(b.set) {
                            pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                            maps = Some(b.set);
                        }
                        draw_bucket(pass, res.model(b.model), b, live_from as u32 + d.first, d.count);
                    }
                },
            );
        }

        // ----- what stands behind something else -----
        // (A frame that draws only what lies over a kept scene has no use for it.)
        hides &= !reuse && !water_only;
        if hides {
            let samples = self.samples;
            let covered = match self.covered.take().filter(|c| c.samples() == samples) {
                Some(c) => c,
                None => {
                    let cover = self.depth_pipes.build(device, DepthOnly::Seen, samples);
                    crate::cull::CullPass::new(device, samples, cover)
                }
            };
            let covered = self.covered.insert(covered);
            let mut covers = Vec::new();
            let (mut draws, mut args) = (Vec::new(), Vec::new());
            for (k, d) in s.pass_draws[0].iter().enumerate() {
                let b = &s.buckets[d.bucket as usize];
                let model = res.model(b.model);
                let part = &model.parts[b.part as usize];
                let (lo, hi) = if b.skinned { (Vec3::ONE, Vec3::ZERO) } else { model.bounds };
                draws.push(crate::cull::Drawn { lo: lo.into(), first: d.first, hi: hi.into(), count: d.count });
                let first = (listed as u32) + d.first;
                let (from, corners) = match d.laid {
                    Some(l) => (l.first, l.count),
                    None => (part.first_index, part.index_count),
                };
                args.push([corners, 0, from, part.base_vertex as u32, first]);
                // What hides others is solid, and stays in one shape.
                if b.cut || b.skinned || b.glass || b.panel || b.laid > 0 {
                    continue;
                }
                let ortho = view.is_ortho().then_some(view.ortho_height);
                covers.extend((d.first..d.first + d.count).map(|at| crate::cull::Cover {
                    looks: crate::cull::looks(view.eye, ortho, s.spheres[s.pass_indices[0][at as usize] as usize]),
                    at,
                    draw: k as u32,
                    triangles: corners / 3,
                }));
            }
            let covers = crate::cull::covers(covers);
            let look = crate::cull::Look {
                view_proj: frame.view_proj,
                instances: &self.instance_buf.buf,
                indices: &self.index_buf.buf,
                from: pass_base[0],
                to: listed as u32,
                count: s.pass_indices[0].len() as u32,
                spheres: &s.spheres,
                draws: &draws,
                args: &args,
            };
            let size = (width, height);
            covered.run(device, &gpu.queue, &mut enc, size, &look, &self.timer, |pass| {
                pass.set_bind_group(0, shadow_bg, &[(CASCADES as u64 * CASCADE_STRIDE) as u32]);
                for run in covers.chunk_by(|a, b| a.draw == b.draw && a.at + 1 == b.at) {
                    let d = &s.pass_draws[0][run[0].draw as usize];
                    let b = &s.buckets[d.bucket as usize];
                    let some = Draw { first: run[0].at, count: run.len() as u32, ..*d };
                    draw_seen(pass, res.model(b.model), b, (0, &some), pass_base[0], unhidden);
                }
            });
            if let (Some(fine), Some(depths)) = (&self.fine, covered.depths()) {
                fine.hide(device, &gpu.queue, &mut enc, depths, frame.view_proj, size);
            }
        }
        // Where the camera's draws find how many of each there are, if the GPU counted them.
        let counted = Seen { args: self.covered.as_ref().filter(|_| hides).map(|c| c.args()), ..unhidden };

        // ----- traced light -----
        // The camera's view in depth only at the trace's size, then the trace reads it.
        if trace_size.is_some()
            && !reuse
            && let Some(trace) = &mut self.trace
        {
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("trace depth"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: trace.depth(),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: self.timer.pass("trace"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, shadow_bg, &[(CASCADES as u64 * CASCADE_STRIDE) as u32]);
                let mut skinned_bound: Option<bool> = None;
                for (k, d) in s.pass_draws[0].iter().enumerate() {
                    let b = &s.buckets[d.bucket as usize];
                    if b.panel || b.laid > 0 || b.glass {
                        continue;
                    }
                    if skinned_bound != Some(b.skinned) {
                        pass.set_pipeline(if b.skinned {
                            self.depth_pipes.get(device, DepthOnly::SeenSkinned)
                        } else {
                            self.depth_pipes.get(device, DepthOnly::Seen)
                        });
                        skinned_bound = Some(b.skinned);
                    }
                    draw_seen(&mut pass, res.model(b.model), b, (k, d), pass_base[0], counted);
                }
                // Shadow catchers too, so the trace finds their surface and they read its light
                // like any other: rays cast from their own pixels in the multisampled scene pass
                // cost several times as much. Where a catcher is nearer than a mesh, that mesh
                // reads the catcher's light (none should stand behind one: a catcher is the
                // ground or the backdrop).
                if !s.catcher_parts.is_empty() {
                    pass.set_pipeline(self.depth_pipes.get(device, DepthOnly::SeenCatcher));
                    for (k, &(model, part, _)) in s.catcher_parts.iter().enumerate() {
                        let model = res.model(model);
                        let part = &model.parts[part as usize];
                        let first = pass_base[CATCHER_PASS] + k as u32;
                        pass.set_vertex_buffer(0, model.vertices.slice(..));
                        pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            part.first_index..part.first_index + part.index_count,
                            part.base_vertex,
                            first..first + 1,
                        );
                    }
                }
            }
            if casting && let (Some(cast), Some(hits)) = (&mut self.cast, &self.hits) {
                let pixel = 2.0 / (view.proj_matrix(aspect).y_axis.y * height as f32);
                // A picture taken by itself has no frames before it: it gathers several times over.
                let first = self.capturing && self.part == 0 || self.stereo.is_some();
                let (times, rays) = if self.capturing && self.part == 0 { (8, 2) } else { (1, 1) };
                let at = CastView {
                    view_proj: Mat4::from_cols_array_2d(&frame.view_proj),
                    eye: view.eye,
                    pixel,
                    bounce: rt.bounce > 0.0,
                    lamps: rt.lamps,
                    crowd: if crowded { self.crowd.lamps().len() as u32 } else { 0 },
                    times,
                    rays,
                    goes_on: !first,
                };
                let (frame_bg, met) = (self.frame_bg.as_ref().unwrap(), hits.group(device));
                cast.run(&gpu.queue, &mut enc, met_parts, frame_bg, &met, &at, &self.timer);
            }
            let asks = frame.rt[0] > 0.5 || frame.rt[2] > 0.0;
            let trace = asks.then_some(trace);
            if let Some(trace) = trace {
                let scene = match (&self.fields, &self.rt) {
                    (Some(f), _) if by_fields => Blockers::Fields(f.buffer()),
                    (_, Some(rt)) => Blockers::Rays(rt),
                    _ => unreachable!("nothing is traced without either"),
                };
                trace.run(
                    device,
                    &gpu.queue,
                    &mut enc,
                    scene,
                    &TraceParams {
                        inv_view_proj: Mat4::from_cols_array_2d(&frame.inv_view_proj),
                        camera: view.eye,
                        to_sun: (frame.rt[0] > 0.5)
                            .then(|| -Vec3::new(frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2])),
                        sun_radius: frame.rt[1],
                        shadow_rays: frame.counts[2],
                        ao_radius: (frame.rt[2] > 0.0).then_some(frame.rt[3]),
                        ao_rays: frame.counts[3],
                    },
                    &self.timer,
                );
            }
        }

        // ----- mirrored view -----
        if mirror_frame.is_some()
            && !reuse
            && !water_only
            && let Some(mt) = &self.mirror_targets
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mirror"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: mt.hdr_msaa.as_ref().unwrap_or(&mt.hdr_resolve),
                    depth_slice: None,
                    resolve_target: mt.hdr_msaa.is_some().then_some(&mt.hdr_resolve),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        // The samples are resolved and dropped; a single sample is the picture.
                        store: if mt.hdr_msaa.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &mt.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.pass("mirror"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mirror_pipes = self.other_pipes.get(&mirror_samples).unwrap_or(&self.pipes);
            pass.set_bind_group(0, self.mirror_frame_bg.as_ref().unwrap(), &[]);
            if let Some(([x, y, w, h], _)) = mirror_rect {
                pass.set_scissor_rect(x, y, w, h);
            }
            let mut pipeline_bound: Option<LeanKey> = None;
            let mut tex_bound = u32::MAX;
            // What nothing is left out of goes first, through the shader that can't discard, so
            // the GPU shades only what ends up in front (as in the main pass).
            for cut in [false, true] {
                for d in s.pass_draws[REFLECT_PASS].iter() {
                    let b = &s.buckets[d.bucket as usize];
                    if (b.cut || d.clipped) != cut {
                        continue;
                    }
                    let key = LeanKey {
                        samples: mirror_samples,
                        skinned: b.skinned,
                        cut,
                        maps: b.maps,
                        frame: features & !LeanKey::DIRECT | b.made(),
                        out: None,
                    };
                    if pipeline_bound != Some(key) {
                        pass.set_pipeline(&self.lean[&key]);
                        pipeline_bound = Some(key);
                    }
                    if tex_bound != b.set {
                        pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                        tex_bound = b.set;
                    }
                    draw_bucket(&mut pass, res.model(b.model), b, pass_base[REFLECT_PASS] + d.first, d.count);
                    stats.mirror_draw_calls += 1;
                }
            }
            pass.set_pipeline(mirror_pipes.sky(device, &self.kit));
            pass.set_bind_group(1, &self.sky.group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ----- main pass -----
        // Contact shadows rebuild positions from a perspective depth: left out of an
        // orthographic view.
        let targets = self.targets.as_ref().unwrap();
        if reuse
            && asked.keep.is_none()
            && let Some((image, size)) = &self.still.image
        {
            enc.copy_texture_to_texture(
                image.as_image_copy(),
                targets.hdr_texture.as_image_copy(),
                wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            );
        }
        if water_only && let Some((image, size)) = &self.still.calm {
            enc.copy_texture_to_texture(
                image.as_image_copy(),
                targets.hdr_texture.as_image_copy(),
                wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            );
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr_resolve,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                // The depth the scene left when it was kept: nothing has drawn to it since.
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.timer.pass("main"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(mt) = &self.mirror_targets {
                pass.set_bind_group(0, frame_bg, &[]);
                pass.set_pipeline(self.pipes.water(device, &self.kit));
                pass.set_bind_group(1, &mt.bind_group, &[]);
                for (k, &(model, part, _)) in s.mirror_parts.iter().enumerate() {
                    let model = res.model(model);
                    let part = &model.parts[part as usize];
                    let first = pass_base[WATER_PASS] + k as u32;
                    pass.set_vertex_buffer(0, model.vertices.slice(..));
                    pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        part.first_index..part.first_index + part.index_count,
                        part.base_vertex,
                        first..first + 1,
                    );
                    stats.draw_calls += 1;
                }
            }
        }
        if !reuse && !water_only {
            // A direct frame draws into the target (through its own multisampled image).
            let direct_msaa = self.direct_msaa.as_ref().filter(|_| direct && self.samples > 1).map(|d| &d.3);
            let (color, resolve) = if !direct {
                (
                    targets.hdr_msaa.as_ref().unwrap_or(&targets.hdr_resolve),
                    targets.hdr_msaa.is_some().then_some(&targets.hdr_resolve),
                )
            } else if let Some(msaa) = direct_msaa {
                (msaa, Some(target))
            } else {
                (target, None)
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        // Passthrough: alpha 0 wherever nothing draws, so the room shows there.
                        load: wgpu::LoadOp::Clear(if passthrough {
                            wgpu::Color::TRANSPARENT
                        } else {
                            wgpu::Color::BLACK
                        }),
                        store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    // Kept only when SSAO, depth of field or particles read it (on tile GPUs,
                    // storing MSAA depth isn't free).
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: if ssao_on
                            || skinny
                            || paged
                            || near_light.is_some()
                            || air.is_some()
                            || s.glass
                            || wet
                            || weather.is_some()
                            || shafts_on
                            || dof_on
                            || clouds > 0
                            || mist.is_some()
                            || keep_calm
                        {
                            wgpu::StoreOp::Store
                        } else {
                            wgpu::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                // Opaque meshes, sky, water, splats and shadow catchers.
                timestamp_writes: self.timer.pass("main"),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, frame_bg, &[]);
            let mut pipeline_bound: Option<LeanKey> = None;
            let mut tex_bound = u32::MAX;
            for (k, d) in s.pass_draws[0].iter().enumerate() {
                let b = &s.buckets[d.bucket as usize];
                if b.glass {
                    continue;
                }
                let key = LeanKey {
                    samples: self.samples,
                    skinned: b.skinned,
                    cut: b.cut,
                    maps: b.maps,
                    frame: features | b.made(),
                    out,
                };
                if pipeline_bound != Some(key) {
                    pass.set_pipeline(&self.lean[&key]);
                    pipeline_bound = Some(key);
                }
                if tex_bound != b.set {
                    pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                    tex_bound = b.set;
                }
                let model = res.model(b.model);
                draw_seen(&mut pass, model, b, (k, d), pass_base[0], counted);
                stats.draw_calls += 1;
                stats.cut_draw_calls += b.cut as u32;
                stats.instances += d.count;
                stats.triangles += triangles_of(model, b, d);
            }
            let clear: u32 =
                s.pass_draws[0].iter().filter(|d| s.buckets[d.bucket as usize].glass).map(|d| d.count).sum();
            stats.culled = s.instances.len() as u32 - stats.instances - clear;
            stats.lights_skipped = self.lights_skipped;
            // Sky last: it sits at the far plane, so it only shades pixels nothing covered.
            if !passthrough {
                pass.set_pipeline(self.pipes.sky(device, &self.kit));
                pass.set_bind_group(1, &self.sky.group, &[]);
                pass.draw(0..3, 0..1);
            }
            // The scene under its water, kept for the frames after whose only change is the
            // water's clock: the pass ends here, its picture is copied, and the water is drawn
            // in a pass of its own over it.
            if keep_calm && let Some((image, size)) = &self.still.calm {
                drop(pass);
                enc.copy_texture_to_texture(
                    targets.hdr_texture.as_image_copy(),
                    image.as_image_copy(),
                    wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                );
                self.still.calm_kept = true;
                pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("water"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr_resolve,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, frame_bg, &[]);
            }
            // The reflecting surface again, with the mirrored image blended over its own colour.
            if mirror_frame.is_some()
                && let Some(mt) = &self.mirror_targets
            {
                pass.set_pipeline(self.pipes.water(device, &self.kit));
                pass.set_bind_group(1, &mt.bind_group, &[]);
                for (k, &(model, part, _)) in s.mirror_parts.iter().enumerate() {
                    let model = res.model(model);
                    let part = &model.parts[part as usize];
                    let first = pass_base[WATER_PASS] + k as u32;
                    pass.set_vertex_buffer(0, model.vertices.slice(..));
                    pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        part.first_index..part.first_index + part.index_count,
                        part.base_vertex,
                        first..first + 1,
                    );
                    stats.draw_calls += 1;
                }
            }
            // A picture made elsewhere, under all that has no place in it.
            if let Some(over) = &self.over {
                over.draw(&mut pass);
            }
            // Splats blend over everything opaque (and the sky), hidden where meshes are nearer.
            self.splats.draw(&mut pass);
            // Shadow catchers last: they darken whatever is drawn where the sun is blocked,
            // splats included (splats can't receive light themselves).
            if !s.catcher_parts.is_empty() {
                pass.set_pipeline(if direct {
                    &self.direct_catchers[&(self.samples, format)]
                } else {
                    self.pipes.catcher(device, &self.kit)
                });
                // The splat draw bound its own group 0.
                pass.set_bind_group(0, frame_bg, &[]);
                for (k, &(model, part, _)) in s.catcher_parts.iter().enumerate() {
                    let model = res.model(model);
                    let part = &model.parts[part as usize];
                    let first = pass_base[CATCHER_PASS] + k as u32;
                    pass.set_vertex_buffer(0, model.vertices.slice(..));
                    pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        part.first_index..part.first_index + part.index_count,
                        part.base_vertex,
                        first..first + 1,
                    );
                    stats.draw_calls += 1;
                }
            }
            // Silhouettes over everything: their nearest surface's depth first, then their fill
            // and outline where that surface is.
            if !s.silhouette_parts.is_empty() {
                let (depth, colour) = &self.silhouettes[&(self.samples, if direct { format } else { HDR_FORMAT })];
                pass.set_bind_group(0, frame_bg, &[]);
                let after = s.catcher_parts.len();
                for pipeline in [depth, colour] {
                    pass.set_pipeline(pipeline);
                    for (k, &(model, part, _)) in s.silhouette_parts.iter().enumerate() {
                        let model = res.model(model);
                        let part = &model.parts[part as usize];
                        let first = pass_base[CATCHER_PASS] + (after + k) as u32;
                        pass.set_vertex_buffer(0, model.vertices.slice(..));
                        pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            part.first_index..part.first_index + part.index_count,
                            part.base_vertex,
                            first..first + 1,
                        );
                        stats.draw_calls += 1;
                    }
                }
            }
        }

        // ----- light that travels under skin -----
        if skinny && !reuse {
            let multisampled = targets.samples > 1;
            let pass = match self.skin.take().filter(|p| p.multisampled() == multisampled) {
                Some(p) => p,
                None => crate::skin::SkinPass::new(device, HDR_FORMAT, DEPTH_FORMAT, multisampled),
            };
            let uniform = crate::skin::SkinUniform {
                lens: [
                    view.near,
                    view.far,
                    view.is_ortho() as u32 as f32,
                    view.proj_matrix(aspect).y_axis.y * targets.size.1 as f32 * 0.5,
                ],
                reach: [skin_reach, 0.0, 0.0, 0.0],
            };
            let (hdr, size, depth) = (&targets.hdr_resolve, targets.size, &targets.depth);
            self.skin.insert(pass).run(device, &gpu.queue, &mut enc, hdr, size, depth, &uniform, &self.timer, |pass| {
                pass.set_bind_group(0, self.frame_bg.as_ref().unwrap(), &[]);
                let (mut bound, mut maps) = (None, u32::MAX);
                for (k, d) in s.pass_draws[0].iter().enumerate().filter(|(_, d)| skins[d.bucket as usize]) {
                    let b = &s.buckets[d.bucket as usize];
                    let (skinned, cut, maps_) = (b.skinned, b.cut || d.clipped, b.maps);
                    let key = LeanKey { samples: 1, skinned, cut, maps: maps_, frame: on_skin | b.made(), out: None };
                    if bound != Some(key) {
                        pass.set_pipeline(&self.lean[&key]);
                        bound = Some(key);
                    }
                    if maps != b.set {
                        pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                        maps = b.set;
                    }
                    draw_seen(pass, res.model(b.model), b, (k, d), pass_base[0], counted);
                }
            });
        } else if !skinny {
            self.skin = None;
        }

        // ----- polished surfaces mirror what is on the screen -----
        // (Before the contact shadows, which darken a reflection as they do the light it takes the
        // place of.)
        if glancing
            && !reuse
            && let (Some(glance), Some(covers)) = (&mut self.glance, &self.glance_covers)
        {
            let at = crate::glance::GlanceView {
                view_proj,
                eye: if view.is_ortho() { fwd } else { view.eye },
                ortho: view.is_ortho(),
                near: view.near,
                far: view.far,
                p11: view.proj_matrix(aspect).y_axis.y,
                strength: if env.screen_reflections > 0.0 { env.screen_reflections.min(1.0) } else { rt.reflections },
                on_screen: env.screen_reflections > 0.0,
                scattered: (env.scattered_reflections || mirroring)
                    .then(|| self.motion.as_ref().filter(|_| asked.keep.is_some()).map_or(0, |m| m.count())),
            };
            let hdr = (&targets.hdr_texture, &targets.hdr_resolve);
            let met = self.hits.as_ref().filter(|_| mirroring).map(|h| h.group(device));
            let traces = met.as_ref().map(|met| crate::glance::Traces {
                parts: met_parts,
                frame: self.frame_bg.as_ref().unwrap(),
                met,
            });
            glance.run(device, &gpu.queue, &mut enc, hdr, &at, traces, &self.timer, |pass| {
                pass.set_bind_group(0, self.frame_bg.as_ref().unwrap(), &[]);
                let (mut bound, mut maps) = (None, u32::MAX);
                for (k, d) in s.pass_draws[0].iter().enumerate() {
                    let b = &s.buckets[d.bucket as usize];
                    // (Glass is drawn later, over the mirrored picture.)
                    if b.glass {
                        continue;
                    }
                    let (skinned, cut, maps_) = (b.skinned, b.cut, b.maps);
                    let frame = gathering | b.made();
                    let key = LeanKey { samples: 1, skinned, cut, maps: maps_, frame, out: None };
                    if bound != Some(key) {
                        pass.set_pipeline(&self.lean[&key]);
                        bound = Some(key);
                    }
                    if maps != b.set {
                        pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                        maps = b.set;
                    }
                    draw_seen(pass, res.model(b.model), b, (k, d), pass_base[0], counted);
                }
                // What the main pass lays over them hides their reflections by as much.
                let laid = [(&covers.0, &s.catcher_parts), (&covers.1, &s.silhouette_parts)];
                let mut at = pass_base[CATCHER_PASS];
                for (pipeline, parts) in laid {
                    if !parts.is_empty() {
                        pass.set_pipeline(pipeline);
                    }
                    for &(model, part, _) in parts {
                        let model = res.model(model);
                        let part = &model.parts[part as usize];
                        pass.set_vertex_buffer(0, model.vertices.slice(..));
                        pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
                        let indices = part.first_index..part.first_index + part.index_count;
                        pass.draw_indexed(indices, part.base_vertex, at..at + 1);
                        at += 1;
                    }
                }
            });
        }

        // ----- which squares of the sun's shadow the picture shows something in -----
        if let Some(pages) = self.pages.as_mut().filter(|_| paged && !reuse) {
            let looks = crate::pages::Looks {
                inv_view_proj: Mat4::from_cols_array_2d(&frame.inv_view_proj),
                eye: view.eye,
                forward: fwd,
                pixel: [frame.pages[0], frame.pages[1]],
                size: targets.size,
                samples: targets.samples,
                wide: frame.mist[2],
                reach: frame.pages[3],
            };
            pages.mark(device, &gpu.queue, &mut enc, &targets.depth, &looks, self.capturing);
        }

        // ----- contact shadows between assets -----
        if ssao_on
            && !reuse
            && let Some(ssao) = &self.ssao
        {
            let proj = view.proj_matrix(aspect);
            ssao.run(
                &gpu.queue,
                &mut enc,
                &targets.hdr_resolve,
                &crate::ssao::SsaoParams {
                    p00: proj.x_axis.x,
                    p11: proj.y_axis.y,
                    near: view.near,
                    far: view.far,
                    radius: env.ssao_radius,
                    strength: env.ssao,
                },
                &self.timer,
            );
        }

        // ----- light between near surfaces -----
        if let Some(n) = near_light.filter(|_| !reuse)
            && let Some(near) = &mut self.near
        {
            let uniform = crate::near::NearUniform::new(&n, view, nudged(view.proj_matrix(aspect)), height);
            let hdr = (&targets.hdr_texture, &targets.hdr_resolve);
            let frame_bg = self.frame_bg.as_ref().unwrap();
            near.run(device, &gpu.queue, &mut enc, near_parts, frame_bg, hdr, &targets.depth, &uniform, &self.timer);
        }

        // ----- the weather in the sky -----
        // (Before water, which mirrors it.)
        let under_water = wet && self.water.as_ref().is_some_and(|w| w.holds_eye());
        if let Some(w) = weather.as_ref().filter(|_| !reuse) {
            let multisampled = targets.samples > 1;
            let pass = match self.weather.take().filter(|p| p.multisampled() == multisampled) {
                Some(p) => p,
                None => crate::weather::WeatherPass::new(device, &gpu.queue, HDR_FORMAT, multisampled),
            };
            let pass = self.weather.insert(pass);
            let seen = crate::weather::WeatherView {
                view_proj,
                eye: view.eye,
                forward: fwd,
                size: targets.size,
                pixel: 2.0 / (view.proj_matrix(aspect).y_axis.y * height as f32),
                sun_dir: frame.sun_dir,
                sun_color: frame.sun_color,
                sky: sky_above,
                ambient: clear_overhead * env.ambient_intensity,
                fog_color: env.fog_color,
                shelter: shelter.map(|k| (k, &s.lamp_faces[k])),
                under_water,
            };
            pass.prepare(device, &gpu.queue, w, &seen);
            let inputs = crate::weather::WeatherInputs {
                hdr: (&targets.hdr_texture, &targets.hdr_resolve),
                depth: &targets.depth,
                noise: (&self.vein_noise, &self.vein_sampler),
                roofs: &self.lamp_maps.array,
            };
            pass.sky(device, &mut enc, w, &inputs, &self.timer);
        }

        // ----- water with a depth -----
        // (After the contact shadows, which are the bottom's, and before the sunlit air over it.)
        if wet
            && !reuse
            && let Some(water) = &mut self.water
        {
            let hdr = (&targets.hdr_texture, &targets.hdr_resolve);
            let frame_bg = self.frame_bg.as_ref().unwrap();
            water.run(device, &mut enc, wet_parts, frame_bg, hdr, &targets.depth, &self.timer);
            // Splats leave no depth, so the water has covered those before it too.
            if !self.splats.is_empty() {
                water.before(device, &mut enc, hdr.1, |pass| self.splats.draw_over_water(pass));
            }
        }

        // ----- the sun in the air -----
        if shafts_on
            && !reuse
            && let (Some(c), Some(shafts)) = (&cascades, &mut self.shafts)
        {
            let [fx, fy, fz, _] = frame.camera_fwd;
            // No farther than the shadow maps say anything about.
            let end = frame.cascade_splits[c.count - 1].min(120.0);
            shafts.run(
                device,
                &gpu.queue,
                &mut enc,
                &targets.hdr_resolve,
                &targets.depth,
                (&self.shadow_array, &self.shadow_sampler),
                &crate::shafts::ShaftsUniform {
                    inv_view_proj: frame.inv_view_proj,
                    cascade_vp: frame.cascade_vp,
                    cascade_splits: frame.cascade_splits,
                    eye: view.eye.extend(c.count as f32).into(),
                    forward: [fx, fy, fz, end],
                    sun_dir: [frame.sun_dir[0], frame.sun_dir[1], frame.sun_dir[2], env.light_shafts],
                    sun_color: frame.sun_color.map(|c| c * sun_left),
                    mist: frame.mist,
                },
                &self.timer,
            );
        }

        // ----- fog that light shines in -----
        if let (Some(a), Some(fog), Some(bg)) = (air.filter(|_| !reuse && !under_water), &mut self.fog, &self.air_bg) {
            let lit = (&targets.hdr_resolve, targets.size);
            let seen = a.seen(frame.inv_view_proj, fwd, view.far);
            fog.run(device, &gpu.queue, &mut enc, air_parts, bg, lit, &targets.depth, &seen, &self.timer);
        }

        // ----- rain, snow and hot air -----
        if let (Some(w), Some(pass)) = (weather.as_ref().filter(|_| !reuse), &mut self.weather) {
            let inputs = crate::weather::WeatherInputs {
                hdr: (&targets.hdr_texture, &targets.hdr_resolve),
                depth: &targets.depth,
                noise: (&self.vein_noise, &self.vein_sampler),
                roofs: &self.lamp_maps.array,
            };
            pass.air(device, &mut enc, w, &inputs, under_water, &self.timer);
        }

        // ----- clear things, over all that shows through them -----
        if s.glass && !reuse && !traced {
            let (kit, layout) = (&self.lean, &self.glass_layout);
            let fog = self.fog.as_ref().filter(|_| glass_fogged && !under_water).and_then(|f| f.before());
            let glass = self.glass.get_or_insert_with(|| crate::glass::GlassPass::new(device, HDR_FORMAT, layout));
            let hdr = (&targets.hdr_texture, &targets.hdr_resolve);
            let (depth, msaa) = (targets.depth.texture(), targets.hdr_msaa.as_ref());
            glass.run(device, &mut enc, layout, hdr, depth, msaa, &self.timer, |pass, behind| {
                pass.set_bind_group(0, self.frame_bg.as_ref().unwrap(), &[]);
                pass.set_bind_group(2, behind, &[]);
                if let Some(fog) = fog {
                    pass.set_bind_group(3, fog, &[]);
                }
                for (k, d) in s.pass_draws[0].iter().enumerate() {
                    let b = &s.buckets[d.bucket as usize];
                    if !b.glass {
                        continue;
                    }
                    let key = LeanKey {
                        samples: self.samples,
                        skinned: b.skinned,
                        cut: b.cut,
                        maps: b.maps,
                        frame: features | b.made() | if fog.is_some() { LeanKey::GLASS_FOG } else { 0 },
                        out,
                    };
                    pass.set_pipeline(&kit[&key]);
                    pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                    let model = res.model(b.model);
                    draw_seen(pass, model, b, (k, d), pass_base[0], counted);
                    stats.draw_calls += 1;
                    stats.instances += d.count;
                    stats.triangles += triangles_of(model, b, d);
                }
            });
        }

        // ----- the background out of focus, before the particles (each spread by its own blur) -----
        // A scene about to be kept needs its blur in it; otherwise it is laid in the particles' pass.
        let blur_later =
            dof_on && still == StillStep::Draw && (clouds > 0 || mist.is_some()) && self.particles.is_some();
        if dof_on
            && !reuse
            && let Some(dof) = &self.dof
        {
            let lens = crate::dof::DofParams { near: view.near, far: view.far, lens: view.depth_of_field };
            dof.run(&gpu.queue, &mut enc, &targets.hdr_resolve, &lens, blur_later, &self.timer);
        }

        // ----- the second frame in a row from the same inputs: keep the scene -----
        if still == StillStep::Keep {
            let size = targets.size;
            if self.still.image.as_ref().is_none_or(|(_, s)| *s != size) {
                let image = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("still scene"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                self.still.image = Some((image, size));
            }
            let (image, _) = self.still.image.as_ref().unwrap();
            enc.copy_texture_to_texture(
                targets.hdr_texture.as_image_copy(),
                image.as_image_copy(),
                wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            );
            self.still.kept = true;
        }

        // ----- mist on the ground, over the kept scene, so it drifts while the scene rests -----
        if let Some(m) = mist {
            let multisampled = targets.samples > 1;
            let pass = match self.mist.take().filter(|p| p.multisampled() == multisampled) {
                Some(p) => p,
                None => crate::mist::MistPass::new(device, HDR_FORMAT, multisampled),
            };
            let pass = self.mist.insert(pass);
            let tint = Vec3::from_array(m.color);
            let sun = Vec3::new(frame.sun_color[0], frame.sun_color[1], frame.sun_color[2]) * sun_left;
            let [fx, fy, fz, _] = frame.camera_fwd;
            let secs = world.resource::<Time>().map(|t| t.elapsed as f32).unwrap_or(0.0);
            let breadth = m.breadth.max(0.1);
            // The banks are other banks by the time one has drifted about its own breadth.
            let change = Vec2::from_array(m.drift).length() * secs / (breadth * 3.0);
            // The walk is made in the space the mist lies level in.
            let space = m.space.map_or(Mat4::IDENTITY, |e| {
                let (transforms, parents) = (world.view::<Transform>(), world.view::<Parent>());
                let whole = global_matrix(e, &transforms, &parents, &mut FxHashMap::default());
                let (_, turn, at) = whole.to_scale_rotation_translation();
                Mat4::from_rotation_translation(turn, at)
            });
            let into = space.inverse();
            let way = |v: [f32; 4]| into.transform_vector3(Vec3::new(v[0], v[1], v[2])).extend(v[3]).to_array();
            let ahead = way([fx, fy, fz, view.far.min(MIST_REACH)]);
            pass.run(
                device,
                &gpu.queue,
                &mut enc,
                &crate::mist::MistInputs {
                    size: targets.size,
                    depth: &targets.depth,
                    shadows: (&self.shadow_array, &self.shadow_sampler),
                    noise: (&self.vein_noise, &self.vein_sampler),
                },
                &crate::mist::MistUniform {
                    inv_view_proj: (into * Mat4::from_cols_array_2d(&frame.inv_view_proj)).to_cols_array_2d(),
                    cascade_vp: frame.cascade_vp.map(|m| (Mat4::from_cols_array_2d(&m) * space).to_cols_array_2d()),
                    cascade_splits: frame.cascade_splits,
                    eye: into
                        .transform_point3(view.eye)
                        .extend(cascades.as_ref().map_or(0.0, |c| c.count as f32))
                        .into(),
                    forward: ahead,
                    sun_dir: way(frame.sun_dir),
                    sun_color: (sun * tint).extend(0.0).into(),
                    ambient: (overhead * env.ambient_intensity * tint).extend(0.0).into(),
                    layer: [m.base, m.depth, m.density, m.patches.clamp(0.0, 1.0)],
                    field: [m.drift[0] * secs, m.drift[1] * secs, breadth, change],
                    clear: [m.clear[0], m.clear[1], m.clear[2], m.clear[3].max(m.clear[2] + 1e-3)],
                    lens: if dof_on {
                        let blur = view.depth_of_field.blur.min(velay_core::MAX_BLUR);
                        [view.depth_of_field.sharp_to(), blur, 0.0, 0.0]
                    } else {
                        [1e6, 0.0, 0.0, 0.0]
                    },
                    planes: [view.near, view.far, 0.0, 0.0],
                },
                &self.timer,
            );
        }

        // ----- particles over the lit frame, before it is exposed and bloomed -----
        if (clouds > 0 || mist.is_some())
            && let Some(particles) = &self.particles
        {
            let mist = self.mist.as_ref().filter(|_| mist.is_some());
            let blurred = self.dof.as_ref().filter(|_| blur_later);
            let gas = self
                .gas
                .as_ref()
                .filter(|_| gas_count > 0)
                .map(|g| (g, g.group(device, &targets.depth, (&self.shadow_array, &self.shadow_sampler))));
            particles.draw(&mut enc, &targets.hdr_resolve, blurred, mist, gas, &self.timer);
        }

        // ----- jagged edges made smooth, before anything blurs them -----
        if fine_edges {
            let pass = self.fine_edges.get_or_insert_with(|| crate::fine_edges::FineEdges::new(device, HDR_FORMAT));
            let hdr = (&targets.hdr_texture, &targets.hdr_resolve);
            pass.run(device, &gpu.queue, &mut enc, hdr, exposure, &self.timer);
        }

        let film_clock = world.resource::<Time>().map_or(0.0, |t| t.elapsed);
        // ----- how it all moved, the frames before laid under this one, the blur of motion -----
        if let Some(motion) = &mut self.motion {
            if !asked.any() {
                motion.forget();
            } else if reuse && asked.keep.is_some() {
                motion.rest(film_clock);
            } else {
                let entities: Vec<u32> = s.instances.iter().map(|i| i.figure[3].to_bits()).collect();
                let mut bent_by = vec![0; s.instances.len()];
                for b in &s.buckets {
                    for &i in &b.items {
                        if b.skinned || (s.instances[i as usize].params[2] < 0.0 && !b.panel) {
                            bent_by[i as usize] = b.model + 1;
                        }
                    }
                }
                let frame = crate::motion::Frame {
                    jittered: view_proj,
                    view_proj: plain_view_proj,
                    eye: view.eye,
                    forward: fwd,
                    at: film_clock,
                    near: if view.is_ortho() { -view.near } else { view.near },
                    far: view.far,
                    exposure,
                    color: &targets.hdr_resolve,
                    buffers: [&self.instance_buf.buf, &self.index_buf.buf, &self.joint_buf.buf, &res.morph_buf],
                    bytes: [bytemuck::cast_slice(&s.instances), bytemuck::cast_slice(&s.joints)],
                    entities: &entities,
                    nth: &s.nths,
                    bent_by: &bent_by,
                    tick: self.capturing.then(|| world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt)),
                };
                motion.run(device, &gpu.queue, &mut enc, asked, &frame, nudge, &self.timer, |pass, pipes| {
                    let (mut bound, mut maps) = (usize::MAX, u32::MAX);
                    for (k, d) in s.pass_draws[0].iter().enumerate() {
                        let b = &s.buckets[d.bucket as usize];
                        if b.laid > 0 {
                            continue;
                        }
                        let which = b.skinned as usize + if b.cut { 2 } else { 0 };
                        if bound != which {
                            pass.set_pipeline(&pipes[which]);
                            bound = which;
                        }
                        if maps != b.set {
                            pass.set_bind_group(1, res.set_bind_group(b.set), &[]);
                            maps = b.set;
                        }
                        draw_seen(pass, res.model(b.model), b, (k, d), pass_base[0], counted);
                    }
                });
            }
        }

        // ----- bloom, tone map, painterly -> target -----
        // Grain runs and the exposure adapts with the world's clock.
        let film_moves = film.is_some_and(|f| f.grain > 0.0 || f.auto_exposure.is_some()) && self.film_at != film_clock;
        self.film_at = film_clock;
        let raw = self.debug != DebugView::Lit;
        let params = PostParams {
            exposure,
            painterly: if raw || passthrough { 0.0 } else { env.painterly },
            bloom: if raw { 0.0 } else { env.bloom },
            vignette: if raw { 0.0 } else { env.vignette },
            bloom_radius: env.bloom_radius,
            bloom_threshold: env.bloom_threshold,
            raw,
            grade: env.grade.clone(),
            passthrough,
            over: backdrop,
            edge_filter: edge_filter_on,
            grow: env.sharp_scale.map(|sharp| ((out_width, out_height), sharp.clamp(0.0, 1.0))),
            film: film.map(|f| {
                let clock = crate::film::FilmClock {
                    elapsed: film_clock,
                    capture: self.capturing,
                    headset: self.headset,
                    later_part: self.part > 0,
                    second_eye,
                    camera: view.exposure,
                };
                (f.clone(), clock)
            }),
        };
        let mut ui_counts = (0, 0);
        let mut ui_same = true;
        // Liquid panels bend what is behind them, and a target can't be read: the frame is
        // finished in a texture of the UI's own, which it lays into the target under itself. A
        // direct frame is already in the target, and its liquid panels go without.
        let shown = target;
        let lensed = !direct && self.debug == DebugView::Lit && crate::ui::has_liquid(world);
        let lens = lensed.then(|| self.ui.lens_target(device, &self.res, format, out_width, out_height));
        let target = lens.as_ref().unwrap_or(target);
        if backdrop {
            // ----- the UI behind the world: cleared, then drawn, then the world laid over it -----
            drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("backdrop clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            }));
            let layer = crate::ui::Layer::Behind;
            self.ui.draw(
                gpu,
                &mut self.res,
                world,
                layer,
                &mut enc,
                target,
                format,
                out_width,
                out_height,
                &self.timer,
                false,
            );
            ui_counts = self.ui.screen_counts();
            ui_same &= self.ui.screen_unchanged();
            // The quads go to the GPU before the next layer rewrites the buffer they share.
            gpu.queue.submit([std::mem::replace(
                &mut enc,
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") }),
            )
            .finish()]);
        }
        if !direct {
            let root = self.res.asset_root.as_deref();
            self.post.run(device, &gpu.queue, &mut enc, target, format, &params, &self.timer, root);
        }
        // ----- sprites over the finished image, in exact colours, under the screen UI -----
        let sprites = self.ui.draw_sprites(
            gpu,
            &mut self.res,
            world,
            plain_view_proj,
            &mut enc,
            target,
            format,
            out_width,
            out_height,
            &self.timer,
        );
        if sprites > 0 {
            // Their quads go to the GPU before the UI rewrites the buffer they share.
            gpu.queue.submit([std::mem::replace(
                &mut enc,
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") }),
            )
            .finish()]);
        }
        // ----- screen-space UI over the finished image -----
        let layer = if backdrop { crate::ui::Layer::Front } else { crate::ui::Layer::All };
        self.ui.draw(
            gpu,
            &mut self.res,
            world,
            layer,
            &mut enc,
            shown,
            format,
            out_width,
            out_height,
            &self.timer,
            lensed,
        );
        ui_same &= self.ui.screen_unchanged();
        if let Some(m) = self.mosaics.as_ref().filter(|_| mosaic) {
            m.end(&mut enc);
        }
        if ends_frame {
            self.timer.resolve(&mut enc);
        }
        gpu.queue.submit([enc.finish()]);
        if ends_frame {
            self.timer.submitted();
        }
        if let Some(pages) = &mut self.pages {
            pages.submitted();
        }
        if let Some(m) = &mut self.mosaics {
            m.submitted();
        }
        self.hid = hides;
        if let Some(covered) = self.covered.as_mut().filter(|_| hides) {
            covered.submitted();
            stats.hidden = covered.hidden(device, false);
        }
        self.belt.recall();
        let front = self.ui.screen_counts();
        (stats.ui_quads, stats.ui_draw_calls) = (ui_counts.0 + front.0, ui_counts.1 + front.1);
        (stats.panels_redrawn, stats.panels_kept, stats.panels_partial) = self.ui.take_panel_counts();
        stats.ui_pictures_painted = self.ui.take_pictures_painted();
        stats.panel_ms = self.panel_ms;
        (stats.panel_layout_ms, stats.panel_paint_ms) = self.ui.take_panel_times();
        stats.panel_mips_ms = std::mem::take(&mut self.panel_mips_ms);
        stats.slowest_panel = self.slowest_panel.take();
        stats.textures_mb = self.res.streaming.held as f32 / (1 << 20) as f32;
        stats.textures_waiting = pictures_wait;
        if let Some(m) = self.mosaics.as_ref().filter(|_| mosaic) {
            (stats.mosaic_squares, stats.mosaic_squares_waiting) = (m.held(), m.waiting());
        }
        let pictures_wait = pictures_wait
            + stats.shadow_squares_waiting
            + self.mosaics.as_ref().filter(|_| mosaic).map_or(0, |m| m.waiting());
        // (A host that rests on a still picture would never see its finer levels in.)
        stats.settled &= pictures_wait == 0;
        stats.scene_unchanged = same_scene
            && pictures_wait == 0
            && !finishing
            && !mist_moves
            && !film_moves
            && clouds == 0
            && sprites == 0
            && !looking_on;
        stats.unchanged = stats.scene_unchanged && ui_same;
        stats.ui_layouts = self.ui.take_layouts();
        stats.cpu_ms = started.elapsed().as_secs_f32() * 1e3;
        stats.gpu_ms = self.timer.latest().map(|g| g.frame_ms);
        self.stats = stats;
        if let Some(s) = &mut self.stereo {
            s.drawn = true;
        }
    }

    /// Grows the instance, index (to `index_total` entries) and joint buffers to fit this
    /// gather, and rebuilds the bind groups that point at them when any were replaced.
    fn reserve_buffers(&mut self, device: &wgpu::Device, index_total: usize) {
        let instance_bytes = (self.scratch.instances.len() * std::mem::size_of::<InstanceData>()) as u64;
        let mut rebind = self.instance_buf.reserve(device, instance_bytes);
        rebind |= self.index_buf.reserve(device, (index_total * 4) as u64);
        rebind |= self.joint_buf.reserve(device, (self.scratch.joints.len() * 64) as u64);
        rebind |= self.morph_generation != self.res.morph_generation;
        if rebind || self.frame_bg.is_none() {
            self.morph_generation = self.res.morph_generation;
            self.rebuild_bind_groups(device);
        }
    }

    /// Draws every visible world-space UI panel's UI into its texture (before the frame that
    /// shows them).
    fn draw_panels(&mut self, gpu: &Gpu, world: &World, eye: Vec3) {
        let all = world.view::<velay_core::UiWorld>();
        let parents = world.view::<velay_core::Parent>();
        // A layer (`UiWorld::blend`) is drawn while its panel shows.
        let shown = |e: EntityId, p: &velay_core::UiWorld| {
            p.visible
                && (p.blend.is_empty()
                    || parents.get(e).and_then(|q| all.get(q.entity)).is_some_and(|parent| parent.visible))
        };
        let mut panels: Vec<(EntityId, (u32, u32))> =
            all.iter().filter(|(e, p)| shown(*e, p)).map(|(e, p)| (e, p.pixels())).collect();
        if self.panel_budget_ms.is_some() {
            // Those left waiting last frame first, then those facing the eye, the nearest first:
            // what's seen is never what waits, and nothing waits twice.
            let waiting = std::mem::take(&mut self.panels_waiting);
            let order = |e: EntityId| {
                let m = panel_matrix(world, e);
                let at = m.w_axis.truncate();
                let facing = m.z_axis.truncate().dot(eye - at) > 0.0;
                (!waiting.contains(&e), !facing, at.distance_squared(eye).to_bits())
            };
            panels.sort_by_cached_key(|(e, _)| order(*e));
        }
        let started = web_time::Instant::now();
        let mut drew = false;
        self.slowest_panel = None;
        for (i, &(e, (w, h))) in panels.iter().enumerate() {
            let this = web_time::Instant::now();
            if drew && self.panel_budget_ms.is_some_and(|ms| started.elapsed().as_secs_f32() * 1000.0 >= ms) {
                // The rest are drawn next frame (their pictures are still the last ones), first.
                self.panels_waiting = panels[i..].iter().map(|(e, _)| *e).collect();
                break;
            }
            let before = self.res.panel_target(e.0).map(|t| t.id);
            let id = self.res.render_target(&gpu.device, e.0, w, h);
            if before != Some(id) {
                // A new (or resized) texture holds nothing yet.
                self.ui.forget_panel(e);
            }
            let Some(view) = self.res.panel_target(e.0).map(|t| t.top().clone()) else { continue };
            let Some(dirty) = self.ui.draw_panel(
                gpu,
                &mut self.res,
                world,
                e,
                &view,
                crate::resources::PanelTarget::UI_FORMAT,
                w,
                h,
                &self.timer,
            ) else {
                continue;
            };
            drew = true;
            // Smaller levels, so the panel is clean when it's small on screen or seen edge on:
            // only under the part drawn again (a digit written on, stroke by stroke, redraws one
            // cell a frame, and halving the whole texture each time cost more than the cell).
            let mipping = web_time::Instant::now();
            let mut enc =
                gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ui panel mips") });
            self.res.build_mips(&mut enc, e.0, &dirty);
            gpu.queue.submit([enc.finish()]);
            self.panel_mips_ms += mipping.elapsed().as_secs_f32() * 1000.0;
            let ms = this.elapsed().as_secs_f32() * 1000.0;
            if self.slowest_panel.is_none_or(|(_, most, _)| ms > most) {
                // The box round the parts drawn.
                let b = dirty.iter().fold([u32::MAX, u32::MAX, 0, 0], |b, d| {
                    [b[0].min(d[0]), b[1].min(d[1]), b[2].max(d[0] + d[2]), b[3].max(d[1] + d[3])]
                });
                self.slowest_panel = Some((e, ms, [b[0], b[1], b[2] - b[0], b[3] - b[1]]));
            }
        }
    }
}

/// A world-space panel's transform in the world: its own, under its parents'.
fn panel_matrix(world: &World, e: EntityId) -> Mat4 {
    let parents = world.view::<velay_core::Parent>();
    let mut m = world.get::<Transform>(e).unwrap_or_default().matrix();
    let mut cur = e;
    for _ in 0..64 {
        let Some(p) = parents.get(cur).map(|p| p.entity) else { break };
        m = world.get::<Transform>(p).unwrap_or_default().matrix() * m;
        cur = p;
    }
    m
}

impl Renderer {
    /// Creates (or resizes) the mirrored view's targets.
    fn ensure_mirror_targets(&mut self, device: &wgpu::Device, w: u32, h: u32, samples: u32) {
        if self.mirror_targets.as_ref().is_some_and(|t| t.size == (w, h) && t.samples == samples) {
            return;
        }
        let tex = |label, format, samples, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let hdr_resolve = tex("mirror", HDR_FORMAT, 1, ra | wgpu::TextureUsages::TEXTURE_BINDING);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mirror"),
            layout: &self.res.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_resolve) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.mirror_sampler) },
            ],
        });
        self.mirror_targets = Some(MirrorTargets {
            size: (w, h),
            samples,
            hdr_msaa: (samples > 1).then(|| tex("mirror msaa", HDR_FORMAT, samples, ra)),
            depth: tex("mirror depth", DEPTH_FORMAT, samples, ra),
            bind_group,
            hdr_resolve,
        });
    }

    fn rebuild_bind_groups(&mut self, device: &wgpu::Device) {
        let frame_bg = |buf: &wgpu::Buffer| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.instance_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.index_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.joint_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.res.morph_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.shadow_array) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.shadow_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.env_cube.view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.env_cube.sampler) },
            ];
            entries.push(wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&self.vein_noise),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::Sampler(&self.vein_sampler),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&self.lamp_maps.array),
            });
            let live = self.live.as_ref().filter(|_| self.lively).and_then(|l| l.views());
            for (i, view) in live.unwrap_or(&self.probes.views).iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 15 + i as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                });
            }
            entries.push(wgpu::BindGroupEntry { binding: 21, resource: self.crowd_lamps.buf.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 22, resource: self.crowd_cells.buf.as_entire_binding() });
            if let Some(view) = &self.mirrors.view {
                entries.push(wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(view) });
            }
            for (binding, view) in [(18, &self.masks.view), (19, &self.area_tables)] {
                entries.push(wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) });
            }
            if let Some(rt) = &self.rt {
                entries.push(wgpu::BindGroupEntry { binding: 9, resource: rt.tlas.as_binding() });
            }
            if let Some(trace) = &self.trace {
                entries.push(wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(trace.light()),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(trace.depth()),
                });
            }
            if let Some(fields) = &self.fields {
                entries.push(wgpu::BindGroupEntry { binding: 25, resource: fields.buffer().as_entire_binding() });
            }
            if let Some(none) = &self.no_pages {
                let views = self.pages.as_ref().map_or(none.each_ref(), |p| p.views());
                for (binding, view) in [(26, views[0]), (27, views[1])] {
                    entries.push(wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) });
                }
            }
            if let Some(none) = &self.no_mosaics {
                let ([book, tiles], bits) = self.mosaics.as_ref().map_or(none.bound(), |m| m.bound());
                for (binding, view) in [(28, book), (29, tiles)] {
                    entries.push(wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) });
                }
                entries.push(wgpu::BindGroupEntry { binding: 30, resource: bits.as_entire_binding() });
            }
            if self.rt.is_some() {
                let light = self.cast.as_ref().and_then(|c| c.light()).unwrap_or(self.no_cast.each_ref());
                for (binding, view) in [(23, light[0]), (24, light[1])] {
                    entries.push(wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) });
                }
            }
            let whole = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frame"),
                layout: &self.frame_layout,
                entries: &entries,
            });
            entries.retain(|e| (self.fog.is_some() || self.lively) && AIR_BINDINGS.contains(&e.binding));
            let air = (!entries.is_empty()).then(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("frame, for the air"),
                    layout: &self.air_layout,
                    entries: &entries,
                })
            });
            (whole, air)
        };
        let ((main, air), (mirror, _)) = (frame_bg(&self.frame_buf), frame_bg(&self.mirror_frame_buf));
        self.frame_bg = Some(main);
        self.air_bg = air;
        self.mirror_frame_bg = Some(mirror);
        self.shadow_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &self.shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.cascade_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: self.instance_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.index_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.joint_buf.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.res.morph_buf.as_entire_binding() },
            ],
        }));
    }

    /// Renders offscreen and reads the pixels back: how agents see the world.
    /// Whether a still view's scene is kept and copied back, not drawn again (on by default).
    /// A frame whose every input up to the lens is the same as the last frame's (the camera, the
    /// world's meshes, lights, environment and resources) draws only what lies over it:
    /// particles, the tone mapping, sprites and the UI. The picture is the same to the pixel.
    /// Off, every frame draws the whole scene (for measuring what that costs).
    pub fn set_still_frames(&mut self, on: bool) {
        self.still_on = on;
        if !on {
            self.still.forget();
        }
    }

    pub fn capture(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
    ) -> Result<image::RgbaImage> {
        // (One is left here if the capture it was for panicked and was caught.)
        self.over = None;
        self.capture_whole(gpu, world, view, width, height)
    }

    fn capture_whole(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
    ) -> Result<image::RgbaImage> {
        let device = &gpu.device;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view_tex = tex.create_view(&Default::default());
        // A capture is one picture, and reports what its whole frame costs: shadow maps and
        // the scene included, never a still frame kept from before.
        self.shadow_drawn = [None; CASCADES];
        self.lamp_maps.drawn.fill(None);
        self.still.forget();
        self.capturing = true;
        // One picture of frames laid over each other is drawn as many times as it takes.
        let env = world.view::<Environment>().values().first().cloned().unwrap_or_default();
        // (`render` lays none over what isn't the scene's: every part would be the same.)
        let through = env.passthrough || crate::ui::has_backdrop(world);
        let laid = env.temporal.is_some() && self.debug == DebugView::Lit && !through;
        let parts = if laid {
            let drawn = |v: u32| ((v.max(1) as f32 * env.render_scale.clamp(0.25, 1.0)).round() as u32).max(1);
            Motion::frames_for((drawn(width), drawn(height)), (width, height))
        } else {
            1
        };
        // The sun's squares and a large picture's are those that a picture shows something in, so one is drawn to find
        // them.
        let cut = |m: &MeshRenderer| {
            m.material.texture.as_ref().is_some_and(|t| crate::mosaic_file::is_mosaic(std::path::Path::new(t)))
        };
        let sharp = env.sharp_shadows && self.no_pages.is_some();
        let large = self.no_mosaics.is_some() && world.view::<MeshRenderer>().values().iter().any(cut);
        if (sharp || large) && self.debug == DebugView::Lit {
            if let Some(pages) = &mut self.pages {
                pages.restart();
            }
            if let Some(mosaics) = &mut self.mosaics {
                mosaics.restart();
            }
            for _ in 0..4 {
                self.render(gpu, world, view, &view_tex, format, width, height);
                let again = sharp && self.pages.as_mut().is_some_and(|p| p.short(device));
                if !(again | (large && self.mosaics.as_mut().is_some_and(|m| m.short(device)))) {
                    break;
                }
            }
            self.still.forget();
        }
        let mut first = None;
        for i in 0..parts {
            if let Some(m) = &mut self.motion {
                m.set_sub((parts > 1).then_some((i, parts)));
            }
            self.part = i;
            self.render(gpu, world, view, &view_tex, format, width, height);
            if parts > 1 && i == 0 {
                // A player's frame is one part. The first has all of it, its shadow maps too.
                self.finish_timing(device);
                first = Some((self.stats, self.timer.latest().cloned()));
            }
        }
        if let Some(m) = &mut self.motion {
            m.set_sub(None);
        }
        self.part = 0;
        self.capturing = false;
        let image = readback(gpu, &tex, width, height);
        match first {
            Some((stats, times)) => {
                self.stats = stats;
                self.timer.restore(times);
            }
            None => self.finish_timing(device),
        }
        image
    }

    /// As [`Renderer::capture`], with a traced picture of the same view ([`crate::trace()`]) in place of every
    /// surface its paths could meet. What they can't is drawn as ever: the sky, particles, splats, water,
    /// weather, panels, the interface, and the look of the lens over all of it.
    pub fn capture_over(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
        traced: &crate::Traced,
    ) -> Result<image::RgbaImage> {
        // A pixel that shows something no path could meet keeps it.
        let ids = self.capture_ids(gpu, world, view, traced.width, traced.height, None)?;
        let keep = |i: usize| ids.ids[i] != 0 && !traced.met.contains(&ids.ids[i]);
        let env = world.view::<Environment>().values().first().cloned().unwrap_or_default();
        self.set_samples(env.edge_samples);
        self.over = Some(crate::over::Over::new(gpu, (HDR_FORMAT, DEPTH_FORMAT, self.samples), traced, keep));
        let image = self.capture_whole(gpu, world, view, width, height);
        self.over = None;
        image
    }

    /// Draws the same frame `frames` times back to back, offscreen and without reading the
    /// pixels back, and returns each frame's GPU times (empty where the GPU can't time passes).
    /// One capture of a GPU that was idle a moment ago says little about what a frame costs a
    /// game that draws sixty a second; a run of them, with the first few set aside, does.
    pub fn bench(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        width: u32,
        height: u32,
        frames: u32,
    ) -> Vec<crate::GpuTimes> {
        let device = &gpu.device;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view_tex = tex.create_view(&Default::default());
        let mut times = Vec::new();
        self.measuring = true;
        self.over = None;
        for _ in 0..frames {
            // Each frame draws its shadow maps, as a frame does while anything moves: a run of
            // one still frame would otherwise be timed without them.
            self.shadow_drawn = [None; CASCADES];
            self.lamp_maps.drawn.fill(None);
            self.still.forget();
            self.render(gpu, world, view, &view_tex, format, width, height);
            self.timer.wait(device);
            times.extend(self.timer.take());
        }
        self.measuring = false;
        self.stats.gpu_ms = times.last().map(|g| g.frame_ms);
        times
    }

    /// After a capture: waits for its frame's timestamps, so the stats are that frame's.
    fn finish_timing(&mut self, device: &wgpu::Device) {
        self.timer.wait(device);
        self.stats.gpu_ms = self.timer.latest().map(|g| g.frame_ms);
        if let Some(covered) = self.covered.as_mut().filter(|_| self.hid) {
            self.stats.hidden = covered.hidden(device, true);
        }
    }

    /// [`Renderer::render`] for one eye of a headset whose compositor asks for them apart: without
    /// what sickens there, or would compare one eye with the other.
    #[allow(clippy::too_many_arguments)]
    pub fn render_eye(
        &mut self,
        gpu: &Gpu,
        world: &World,
        view: &View,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        self.headset = true;
        self.render(gpu, world, view, target, format, width, height);
        self.headset = false;
    }

    /// The next frame follows none drawn so far: it is of another world, or another shot. Without
    /// this, what differs between the two is taken for motion (`Environment::motion_blur`).
    pub fn cut(&mut self) {
        if let Some(m) = &mut self.motion {
            m.cut();
        }
    }

    /// Whether bones bend any part of a mesh.
    pub(crate) fn is_skinned(&mut self, gpu: &Gpu, mesh: &MeshSource) -> bool {
        let id = self.res.model_for(&gpu.device, &gpu.queue, mesh);
        id.is_some_and(|id| self.res.model(id).parts.iter().any(|p| p.skinned))
    }

    /// The light of `world` as seen from `view`, before any lens, exposure or tone curve, on a
    /// square of `size` pixels a side: RGBA half floats, row by row.
    pub(crate) fn scene_light(&mut self, gpu: &Gpu, world: &World, view: &View, size: u32) -> Result<Vec<u16>> {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("finished picture, unused"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let debug = std::mem::replace(&mut self.debug, DebugView::Lit);
        // (`capturing`: a sky that is still being worked out is waited for.)
        (self.capturing, self.scene_only) = (true, true);
        self.still.forget();
        self.render(gpu, world, view, &target.create_view(&Default::default()), target.format(), size, size);
        (self.capturing, self.scene_only) = (false, false);
        self.still.forget();
        self.debug = debug;
        let lit = &self.targets.as_ref().expect("made by render()").hdr_texture;
        crate::mirrors::read_halves(gpu, lit, size)
    }

    /// Draws both eyes of a headset frame. The shadow maps and world-space panels are drawn once
    /// and shared: the cascades are fitted to cover both eyes, so the eyes also agree on where
    /// shadow edges fall. Eyes that aren't parallel fall back to two independent renders.
    /// `stats` afterwards adds up both eyes; its `gpu_ms` spans both (or, for eyes that fell
    /// back, is the second eye's alone).
    #[allow(clippy::too_many_arguments)]
    pub fn render_stereo(
        &mut self,
        gpu: &Gpu,
        world: &World,
        views: [&View; 2],
        targets: [&wgpu::TextureView; 2],
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        self.headset = true;
        self.stereo = shadow::Cover::both(views[0], views[1], aspect).map(|cover| StereoFrame {
            cover,
            cascades: None,
            drawn: false,
        });
        self.render(gpu, world, views[0], targets[0], format, width, height);
        let first = self.stats;
        self.render(gpu, world, views[1], targets[1], format, width, height);
        (self.stereo, self.headset) = (None, false);
        let s = &mut self.stats;
        s.draw_calls += first.draw_calls;
        s.instances += first.instances;
        s.triangles += first.triangles;
        s.culled += first.culled;
        s.shadow_draw_calls += first.shadow_draw_calls;
        s.shadow_passes += first.shadow_passes;
        s.mirror_draw_calls += first.mirror_draw_calls;
        // The panels are drawn with the first eye.
        s.panels_redrawn += first.panels_redrawn;
        s.panels_kept += first.panels_kept;
        s.panels_partial += first.panels_partial;
        s.ui_pictures_painted += first.ui_pictures_painted;
        s.panel_layout_ms += first.panel_layout_ms;
        s.panel_paint_ms += first.panel_paint_ms;
        s.panel_mips_ms += first.panel_mips_ms;
        s.slowest_panel = s.slowest_panel.or(first.slowest_panel);
        s.ui_layouts += first.ui_layouts;
        s.cpu_ms += first.cpu_ms;
    }

    /// [`Renderer::render_stereo`] into images: both eyes, left first.
    pub fn capture_stereo(
        &mut self,
        gpu: &Gpu,
        world: &World,
        views: [&View; 2],
        width: u32,
        height: u32,
    ) -> Result<[image::RgbaImage; 2]> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let eye = || {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("capture eye"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let (left, right) = (eye(), eye());
        let (l, r) = (left.create_view(&Default::default()), right.create_view(&Default::default()));
        self.capturing = true;
        self.render_stereo(gpu, world, views, [&l, &r], format, width, height);
        self.capturing = false;
        let eyes = [readback(gpu, &left, width, height)?, readback(gpu, &right, width, height)?];
        self.finish_timing(&gpu.device);
        Ok(eyes)
    }
}

/// Copies an RGBA8 texture to an image, blocking until the GPU is done.
fn readback(gpu: &Gpu, tex: &wgpu::Texture, width: u32, height: u32) -> Result<image::RgbaImage> {
    let pixels = read_texture(gpu, tex, width, height, 4)?;
    Ok(image::RgbaImage::from_raw(width, height, pixels).expect("pixel buffer size"))
}

/// A texture's bytes, `texel` of them a pixel, row by row; blocks until the GPU is done.
pub(crate) fn read_texture(gpu: &Gpu, tex: &wgpu::Texture, width: u32, height: u32, texel: u32) -> Result<Vec<u8>> {
    let device = &gpu.device;
    let row = width * texel;
    let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture readback"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
    rx.recv()??;
    let data = slice.get_mapped_range()?;
    let mut pixels = Vec::with_capacity((row * height) as usize);
    for y in 0..height as usize {
        let start = y * padded as usize;
        pixels.extend_from_slice(&data[start..start + row as usize]);
    }
    drop(data);
    buf.unmap();
    Ok(pixels)
}

/// The water's pipeline for targets with `samples` samples a pixel.
fn water_pipeline(device: &wgpu::Device, kit: &PipelineKit, samples: u32) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Vertex::ATTRIBUTES,
    };
    let msaa = wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false };
    let depth_stencil = Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: Default::default(),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("water"),
        layout: Some(&kit.water_pl),
        vertex: wgpu::VertexState {
            module: &kit.scene_shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(vertex_layout)],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil,
        multisample: msaa,
        fragment: Some(wgpu::FragmentState {
            module: &kit.scene_shader,
            entry_point: Some("fs_water"),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

/// The sky's pipeline for targets with `samples` samples a pixel.
fn sky_pipeline(device: &wgpu::Device, kit: &PipelineKit, samples: u32) -> wgpu::RenderPipeline {
    let msaa = wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false };
    let depth_stencil = Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: Default::default(),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky"),
        layout: Some(&kit.water_pl),
        vertex: wgpu::VertexState {
            module: &kit.scene_shader,
            entry_point: Some("vs_sky"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil,
        multisample: msaa,
        fragment: Some(wgpu::FragmentState {
            module: &kit.scene_shader,
            entry_point: Some("fs_sky"),
            targets: &[Some(HDR_FORMAT.into())],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

/// A silhouette's two pipelines for `samples` a pixel into `format`: its depth alone (the
/// nearest of its surfaces), then its fill and outline blended over what is there, only where
/// that nearest surface is. The colour comes out premultiplied.
fn silhouette_pipelines(
    device: &wgpu::Device,
    kit: &PipelineKit,
    samples: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Vertex::ATTRIBUTES,
    };
    let msaa = wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false };
    let make = |label: &str, write_depth: bool, blend: Option<wgpu::BlendState>, mask: wgpu::ColorWrites| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&kit.frame_pl),
            vertex: wgpu::VertexState {
                module: &kit.scene_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(write_depth),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &kit.scene_shader,
                entry_point: Some("fs_silhouette"),
                targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: mask })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: crate::kept::store(device).as_ref(),
        })
    };
    let over = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    (
        make("silhouette depth", true, None, wgpu::ColorWrites::empty()),
        make("silhouette", false, Some(wgpu::BlendState { color: over, alpha: over }), wgpu::ColorWrites::ALL),
    )
}

/// The shadow catchers' pipeline for `samples` a pixel, drawing into `format`. Its colour is
/// black, which tone mapping leaves black, so the same shader serves a direct frame.
fn catcher_pipeline(
    device: &wgpu::Device,
    kit: &PipelineKit,
    samples: u32,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Vertex::ATTRIBUTES,
    };
    let msaa = wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false };
    let depth = |write: bool, compare| {
        Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        })
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow catcher"),
        layout: Some(&kit.frame_pl),
        vertex: wgpu::VertexState {
            module: kit.catching(device),
            entry_point: Some("vs_main"),
            buffers: &[Some(vertex_layout.clone())],
            compilation_options: Default::default(),
        },
        // Colliders come in either winding; the shader faces the normal to the camera.
        primitive: Default::default(),
        depth_stencil: depth(false, wgpu::CompareFunction::LessEqual),
        multisample: msaa,
        fragment: Some(wgpu::FragmentState {
            module: kit.catching(device),
            entry_point: Some("fs_catcher"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                // Black laid over what is there: the colour is dst * (1 - alpha), which only
                // darkens, and the alpha is covered by as much. Where the world drew, alpha
                // is 1 and stays 1; where it drew nothing (a UI backdrop or the room shows
                // there), the shadow gains the alpha that darkens what is laid under it.
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

/// The scene shader's variant for `key` (a [`LeanKey::shader`]).
fn lean_shader(device: &wgpu::Device, kit: &PipelineKit, key: LeanKey) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scene (variant)"),
        source: wgpu::ShaderSource::Wgsl(
            format!("{}{}\n{}", kit.head, scene_variant(kit.scene_source, key), kit.tail(key.frame)).into(),
        ),
    })
}

/// The pipeline that draws meshes with the scene shader's variant `module`, as `key` says.
fn lean_pipeline(
    device: &wgpu::Device,
    kit: &PipelineKit,
    module: &wgpu::ShaderModule,
    key: LeanKey,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Vertex::ATTRIBUTES,
    };
    let skin_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SkinVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![3 => Uint16x4, 4 => Float32x4],
    };
    // A decal is blended over what it lies on, whose depth stays: a step nearer, or the two would
    // flicker through each other.
    let laid = key.frame & LeanKey::LAID != 0;
    let mut picture = wgpu::ColorTargetState::from(key.out.unwrap_or(HDR_FORMAT));
    if laid {
        picture.blend = Some(wgpu::BlendState::ALPHA_BLENDING);
    }
    let picture = [Some(picture)];
    let gathered = crate::glance::GATHERED.map(|f| Some(f.into()));
    // (The light on skin takes the first two.)
    let gathered = &gathered[..if key.frame & LeanKey::SKIN != 0 { 2 } else { 3 }];
    let (entry, buffers) = if key.skinned {
        ("vs_skinned", vec![Some(vertex_layout), Some(skin_layout)])
    } else {
        ("vs_main", vec![Some(vertex_layout)])
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(match &kit.glass_fog_pl {
            Some(pl) if key.frame & LeanKey::GLASS_FOG != 0 => pl,
            _ if key.frame & LeanKey::GLASS != 0 => &kit.glass_pl,
            _ => &kit.scene_pl,
        }),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(entry),
            buffers: &buffers,
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(!laid),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: if laid {
                wgpu::DepthBiasState { constant: -2, slope_scale: -1.0, clamp: 0.0 }
            } else {
                Default::default()
            },
        }),
        multisample: wgpu::MultisampleState { count: key.samples, mask: !0, alpha_to_coverage_enabled: false },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            targets: if key.frame & LeanKey::GATHER != 0 { gathered } else { &picture },
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

/// Both of those: shadow catchers' and silhouettes'.
fn covers(device: &wgpu::Device, kit: &PipelineKit) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    (
        cover_pipeline(device, kit, "fs_catcher_over", None),
        cover_pipeline(device, kit, "fs_silhouette_over", Some(wgpu::Face::Back)),
    )
}

/// Draws what lies over a polished surface (a shadow catcher, a silhouette) into the gathered
/// reflections, whose weights it lowers by as much as it covers.
fn cover_pipeline(
    device: &wgpu::Device,
    kit: &PipelineKit,
    entry: &str,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Vertex::ATTRIBUTES,
    };
    let under = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    let mut targets = crate::glance::GATHERED
        .map(|format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::empty() }));
    if let Some(weight) = &mut targets[1] {
        weight.blend = Some(wgpu::BlendState { color: under, alpha: under });
        weight.write_mask = wgpu::ColorWrites::ALL;
    }
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(&kit.frame_pl),
        vertex: wgpu::VertexState {
            module: kit.catching(device),
            entry_point: Some("vs_main"),
            buffers: &[Some(vertex_layout)],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: kit.catching(device),
            entry_point: Some(entry),
            targets: &targets,
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: crate::kept::store(device).as_ref(),
    })
}

/// The scene shader for one variant: of each part named in the source's marks, either what is
/// between its `// <if name>` and `// </if name>` (a variant that has the part) or what is
/// between its `// <unless name>` and `// </unless name>` (one that doesn't) is left out.
fn scene_variant(source: &str, key: LeanKey) -> String {
    let mut text = source.to_string();
    for (name, has) in key.parts() {
        let word = if has { "unless" } else { "if" };
        let (open, close) = (format!("// <{word} {name}>"), format!("// </{word} {name}>"));
        while let Some(a) = text.find(&open) {
            let b = a + text[a..].find(&close).unwrap_or_else(|| panic!("the scene shader's {open} has no end"));
            text.replace_range(a..b + close.len(), "");
        }
    }
    text
}

/// The scene's shader with the parts in `frame`, and `own` (water.wgsl, near.wgsl) after it.
fn water_shader(kit: &PipelineKit, frame: u32, own: &str) -> String {
    let key = LeanKey { samples: 1, skinned: false, cut: false, maps: false, frame, out: None };
    format!("{}{}\n{}", kit.head, scene_variant(&format!("{}\n{own}", kit.scene_source), key), kit.tail(frame))
}

/// A fingerprint of everything the shadow map of draw list `list` would be drawn from this frame
/// with `view_proj`: its fit, and
/// each caster's model, placement and the two instance values the shadow shader reads. `None`
/// when the layer has to be drawn whatever it holds: a skinned or morphing caster is moved by
/// joint and weight data this doesn't look at.
fn shadow_print(s: &Scratch, res: &Resources, view_proj: &Mat4, list: usize) -> Option<u64> {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write_u64(res.model_epoch);
    h.write(bytemuck::cast_slice(&view_proj.to_cols_array()));
    for d in &s.pass_draws[list] {
        let b = &s.buckets[d.bucket as usize];
        if b.skinned {
            return None;
        }
        h.write_u32(b.model);
        h.write_u32(b.part as u32);
        h.write_u32(d.count);
        h.write_u64(d.laid.map_or(0, |l| l.print));
        for &i in &s.pass_indices[list][d.first as usize..(d.first + d.count) as usize] {
            let inst = &s.instances[i as usize];
            if inst.params[2] < 0.0 {
                return None;
            }
            h.write(bytemuck::cast_slice(&inst.rows));
            h.write_u32(inst.veins_shape[1].to_bits());
            h.write(bytemuck::cast_slice(&inst.wind));
        }
    }
    // Never the value an unlit layer has.
    Some(h.finish() | 1)
}

/// Where in the mirrored image (of `size` pixels, drawn with `vp`) the reflecting surface whose
/// top face has the corners `top` can show the reflection: its rectangle in pixels, padded for
/// the ripple's reach and the filter, and the clip-space crop that maps that rectangle to the
/// whole view (for culling). `None` when the whole image is wanted: a corner behind the eye, or
/// a rectangle that covers almost all of it anyway. A point on the mirror's plane is its own
/// reflection, so the mirrored view projects the corners where the camera sees them (flipped).
/// On the Courtyard Pool the water is a third of the screen, and the mirror pass cost the phone
/// as much as the main pass (2026-12-19).
fn mirror_window(top: &[Vec3; 4], vp: Mat4, size: (u32, u32), ripple: f32) -> Option<([u32; 4], Mat4)> {
    let (mut lo, mut hi) = (glam::Vec2::splat(f32::INFINITY), glam::Vec2::splat(f32::NEG_INFINITY));
    for p in top {
        let c = vp * p.extend(1.0);
        if c.w <= 1e-4 {
            return None;
        }
        let n = c.truncate().truncate() / c.w;
        lo = lo.min(n);
        hi = hi.max(n);
    }
    // The water reads the mirrored image up to 0.009 of its width off each pixel per unit of
    // ripple (`fs_water`), and bilinear filtering a texel more: half again over that, in NDC.
    let pad = 0.03 + 0.03 * ripple.max(0.0);
    let (lo, hi) = ((lo - pad).max(glam::Vec2::splat(-1.0)), (hi + pad).min(glam::Vec2::splat(1.0)));
    if hi.x <= lo.x || hi.y <= lo.y || (hi.x - lo.x) * (hi.y - lo.y) > 0.9 * 4.0 {
        return None;
    }
    let (w, h) = (size.0 as f32, size.1 as f32);
    // NDC y runs up, pixels down.
    let x0 = ((lo.x + 1.0) * 0.5 * w).floor().clamp(0.0, w - 1.0);
    let x1 = ((hi.x + 1.0) * 0.5 * w).ceil().clamp(x0 + 1.0, w);
    let y0 = ((1.0 - hi.y) * 0.5 * h).floor().clamp(0.0, h - 1.0);
    let y1 = ((1.0 - lo.y) * 0.5 * h).ceil().clamp(y0 + 1.0, h);
    let (sx, sy) = (2.0 / (hi.x - lo.x), 2.0 / (hi.y - lo.y));
    let crop = Mat4::from_cols(
        Vec4::new(sx, 0.0, 0.0, 0.0),
        Vec4::new(0.0, sy, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(-(hi.x + lo.x) * 0.5 * sx, -(hi.y + lo.y) * 0.5 * sy, 0.0, 1.0),
    );
    Some(([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32], crop))
}

/// The asset key uploaded `MeshGeometry` goes under: by what its arrays hold, not by entity, so
/// entities with the same shape draw from one model.
fn geometry_key(print: u64) -> String {
    format!("geometry:{print:016x}")
}

/// A fingerprint of a `MeshGeometry`'s arrays.
fn geometry_print(g: &MeshGeometry) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    for (len, bytes) in [
        (g.positions.len(), bytemuck::cast_slice::<_, u8>(&g.positions)),
        (g.normals.len(), bytemuck::cast_slice(&g.normals)),
        (g.uvs.len(), bytemuck::cast_slice(&g.uvs)),
        (g.colors.len(), bytemuck::cast_slice(&g.colors)),
        (g.indices.len(), bytemuck::cast_slice(&g.indices)),
    ] {
        h.write_usize(len);
        h.write(bytes);
    }
    if g.smooth_deg > 0.0 {
        h.write_u32(g.smooth_deg.to_bits());
    }
    h.finish()
}

/// One entity fewer uses the geometry with this fingerprint; the last one takes the model with it.
fn release_geometry(res: &mut Resources, users: &mut FxHashMap<u64, u32>, print: u64) {
    if let Some(n) = users.get_mut(&print) {
        *n -= 1;
        if *n == 0 {
            users.remove(&print);
            res.unregister(&geometry_key(print));
        }
    }
}

/// How much nearer, as a share of its distance `off`, a road is drawn than it lies.
fn road_nearer(off: f32, near: f32) -> f32 {
    (off / near.max(1e-4) * 3e-7).clamp(0.001, 0.02)
}

/// Draws things in toward the eye by `share` of their distance, which leaves them looking the same.
fn brought_nearer(eye: Vec3, share: f32) -> Mat4 {
    Mat4::from_translation(eye) * Mat4::from_scale(Vec3::splat(1.0 - share)) * Mat4::from_translation(-eye)
}

fn empty_bucket() -> Bucket {
    Bucket {
        model: 0,
        part: 0,
        set: 0,
        skinned: false,
        cut: false,
        maps: false,
        panel: false,
        surface: false,
        laid: 0,
        glass: false,
        tinted: false,
        mapped: false,
        mosaic: false,
        placed: false,
        items: Vec::new(),
    }
}

/// The shader's code for a debug view (`frame.sky_params.z`; see `debug_channel` in scene.wgsl).
fn debug_code(d: DebugView) -> f32 {
    match d {
        DebugView::Lit => 0.0,
        DebugView::BaseColor => 1.0,
        DebugView::Normal => 2.0,
        DebugView::Roughness => 3.0,
        DebugView::Occlusion => 4.0,
        DebugView::Curvature => 5.0,
        DebugView::Silhouette => 6.0,
        DebugView::Metallic => 7.0,
        DebugView::Emissive => 8.0,
        DebugView::Unlit => 9.0,
    }
}

/// Draws the `k`th draw of the camera's list, which begins at `base`: all of it, or as many as the GPU
/// `counted`.
fn draw_seen(
    pass: &mut wgpu::RenderPass<'_>,
    model: &GpuModel,
    b: &Bucket,
    (k, d): (usize, &Draw),
    base: u32,
    counted: Seen<'_>,
) {
    let Some(laid) = d.laid else {
        let Some(args) = counted.args else { return draw_bucket(pass, model, b, base + d.first, d.count) };
        bind_model(pass, model, b.skinned);
        return pass.draw_indexed_indirect(args, k as u64 * crate::cull::ARGS);
    };
    let Some(corners) = counted.corners.filter(|_| laid.count > 0) else { return };
    bind_model(pass, model, b.skinned);
    pass.set_index_buffer(corners.slice(..), wgpu::IndexFormat::Uint32);
    match counted.args {
        Some(args) => pass.draw_indexed_indirect(args, k as u64 * crate::cull::ARGS),
        None => {
            let vertex = model.parts[b.part as usize].base_vertex;
            let one = base + d.first..base + d.first + d.count;
            pass.draw_indexed(laid.first..laid.first + laid.count, vertex, one);
        }
    }
}

/// What the camera's draws read beside their models: how many there are of each, if the GPU counted them
/// (`CullPass::args`), and the corners of what is drawn by clusters.
#[derive(Clone, Copy)]
struct Seen<'a> {
    args: Option<&'a wgpu::Buffer>,
    corners: Option<&'a wgpu::Buffer>,
}

/// How many triangles a draw has.
fn triangles_of(model: &GpuModel, b: &Bucket, d: &Draw) -> u64 {
    let corners = d.laid.map_or(model.parts[b.part as usize].index_count, |l| l.count);
    (corners / 3) as u64 * d.count as u64
}

fn bind_model(pass: &mut wgpu::RenderPass<'_>, model: &GpuModel, skinned: bool) {
    pass.set_vertex_buffer(0, model.vertices.slice(..));
    if skinned && let Some(skin) = &model.skin_vertices {
        pass.set_vertex_buffer(1, skin.slice(..));
    }
    pass.set_index_buffer(model.indices.slice(..), wgpu::IndexFormat::Uint32);
}

fn draw_bucket(pass: &mut wgpu::RenderPass<'_>, model: &GpuModel, b: &Bucket, first: u32, count: u32) {
    let part = &model.parts[b.part as usize];
    bind_model(pass, model, b.skinned);
    pass.draw_indexed(part.first_index..part.first_index + part.index_count, part.base_vertex, first..first + count);
}

/// Everything that casts the sun's shadow, for its squares (pages.rs).
fn casters_of(s: &Scratch, res: &Resources) -> Vec<crate::pages::Caster> {
    use std::hash::Hasher;
    // (What bends or changes shape is moved by matrices: it is taken to have moved when any of them has.)
    let mut moves = None;
    let mut all = Vec::with_capacity(s.instances.len());
    for &k in &s.order {
        let b = &s.buckets[k as usize];
        let model = res.model(b.model);
        for &i in b.items.iter().filter(|i| s.casts[**i as usize] != Casts::No) {
            let inst = &s.instances[i as usize];
            let mut h = rustc_hash::FxHasher::default();
            h.write_u64(model.made);
            h.write(bytemuck::cast_slice(&inst.rows));
            h.write_u32(inst.veins_shape[1].to_bits());
            h.write(bytemuck::cast_slice(&inst.wind));
            let shaped = b.skinned || inst.params[2] < 0.0;
            if shaped {
                h.write_u32(inst.params[2].to_bits());
                h.write_u64(*moves.get_or_insert_with(|| {
                    let mut h = rustc_hash::FxHasher::default();
                    h.write(bytemuck::cast_slice(&s.joints));
                    h.write_u64(res.morph_generation);
                    h.finish()
                }));
            }
            let [x, y, z] = inst.rows.map(|r| Vec4::from_array(r).truncate());
            let column = |k: usize| Vec3::new(x[k], y[k], z[k]).length();
            all.push(crate::pages::Caster {
                instance: i,
                sphere: s.spheres[i as usize],
                model: b.model,
                part: b.part,
                skinned: b.skinned,
                scale: if shaped { 0.0 } else { column(0).max(column(1)).max(column(2)) },
                print: h.finish(),
            });
        }
    }
    all
}

/// The matrix (its place in `joints`) of the space `e`'s solid patterns are laid in: the nearest
/// of `spaces` up its chain of parents, or 0, the world.
fn pattern_space(e: EntityId, spaces: &[(EntityId, u32)], parents: &SparseSet<Parent>) -> u32 {
    if spaces.is_empty() {
        return 0;
    }
    let mut at = e;
    for _ in 0..64 {
        if let Some(&(_, joint)) = spaces.iter().find(|s| s.0 == at) {
            return joint;
        }
        match parents.get(at) {
            Some(p) if p.entity != at => at = p.entity,
            _ => break,
        }
    }
    0
}

/// How a surface leaves pixels out (`Instance::veins_shape.y`), which `left_out` in common.wgsl reads: by
/// its opacity, `share` of them, and by its distance.
fn leaves_out(share: f32, shown: Shown) -> f32 {
    let by_distance = match shown {
        Shown::Going(g) => 2.0 + g,
        Shown::Coming(g) => 4.0 + g,
        _ => return share,
    };
    // (Both in one number: the opacity's in steps fine enough for the stipple.)
    by_distance + 8.0 * (share * 1024.0).ceil()
}

/// An entity's world matrix. Unparented entities (the common case) cost one lookup; parent
/// chains are memoized per frame.
fn global_matrix(
    e: EntityId,
    transforms: &SparseSet<Transform>,
    parents: &SparseSet<Parent>,
    cache: &mut FxHashMap<EntityId, Mat4>,
) -> Mat4 {
    fn resolve(
        e: EntityId,
        depth: u32,
        transforms: &SparseSet<Transform>,
        parents: &SparseSet<Parent>,
        cache: &mut FxHashMap<EntityId, Mat4>,
    ) -> Mat4 {
        let local = transforms.get(e).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY);
        let Some(p) = parents.get(e) else { return local };
        if depth >= 64 || p.entity == e {
            return local;
        }
        if let Some(m) = cache.get(&e) {
            return *m;
        }
        let m = resolve(p.entity, depth + 1, transforms, parents, cache) * local;
        cache.insert(e, m);
        m
    }
    resolve(e, 0, transforms, parents, cache)
}

fn transform_aabb(m: Mat4, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let mut a = Vec3::splat(f32::INFINITY);
    let mut b = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..8 {
        let c = Vec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        );
        let p = m.transform_point3(c);
        a = a.min(p);
        b = b.max(p);
    }
    (a, b)
}

/// Approximate world bounds of everything drawable (primitives measured, assets as a unit cube).
pub(crate) fn world_bounds(world: &World) -> (Vec3, Vec3) {
    let globals = global_transforms(world);
    let renderers = world.view::<MeshRenderer>();
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let cloths = world.view::<velay_core::Cloth>();
    let built = world.view::<MeshGeometry>();
    let mut shown: Vec<(EntityId, MeshSource)> = renderers.iter().map(|(e, r)| (e, r.mesh.clone())).collect();
    let bare = cloths.entities().iter().filter(|e| !renderers.contains(**e));
    shown.extend(bare.map(|e| (*e, MeshRenderer::default().mesh)));
    // (What an emitter throws is nowhere in particular.)
    for (e, mesh) in shown.into_iter().filter(|(e, _)| !velay_core::throws_solids(world, *e)) {
        let own = built.get(e).filter(|g| !g.positions.is_empty()).map(|g| {
            (g.positions.iter().map(|p| Vec3::from_array(*p)))
                .fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)), |(a, b), p| (a.min(p), b.max(p)))
        });
        let (mlo, mhi) = match &mesh {
            _ if own.is_some() => own.unwrap(),
            _ if cloths.contains(e) || world.has::<velay_core::Liquid>(e) => {
                match velay_core::laid_out_at_first(world, e) {
                    Some(m) if !m.positions.is_empty() => m.bounds(),
                    _ => Default::default(),
                }
            }
            MeshSource::Primitive(p) => MeshData::from_primitive(p).bounds(),
            MeshSource::Asset { .. } => (Vec3::splat(-0.5), Vec3::splat(0.5)),
        };
        let (a, b) = transform_aabb(globals.get(&e).copied().unwrap_or(Mat4::IDENTITY), mlo, mhi);
        lo = lo.min(a);
        hi = hi.max(b);
    }
    for (e, g) in world.view::<velay_core::Smoke>().iter().filter(|(_, g)| g.visible) {
        let (half, top) = (Vec3::new(g.size[0] * 0.5, 0.0, g.size[2] * 0.5), Vec3::Y * g.size[1]);
        let (a, b) = transform_aabb(globals.get(&e).copied().unwrap_or(Mat4::IDENTITY), -half, half + top);
        if a.is_finite() && b.is_finite() {
            (lo, hi) = (lo.min(a), hi.max(b));
        }
    }
    for (e, t) in world.view::<velay_core::Terrain>().iter().filter(|(_, t)| t.visible) {
        let place = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
        // Only as much of it as is looked at (below), by a height every few metres.
        let half = Vec2::from(t.size).abs().min(Vec2::splat(30.0)) * 0.5;
        let Some(g) = velay_core::ground(world, e) else { continue };
        for i in 0..81 {
            let p = (Vec2::new((i % 9) as f32, (i / 9) as f32) / 4.0 - 1.0) * half;
            let at = place.transform_point3(Vec3::new(p.x, g.height(p.x, p.y).unwrap_or(0.0), p.y));
            (lo, hi) = (lo.min(at), hi.max(at));
        }
    }
    for (e, _) in world.view::<velay_core::Road>().iter().filter(|(_, r)| r.visible) {
        let place = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
        for p in velay_core::road(world, e).iter().flat_map(|r| &r.line.points) {
            let at = place.transform_point3(*p);
            (lo, hi) = (lo.min(at), hi.max(at));
        }
    }
    if !lo.x.is_finite() {
        return (Vec3::splat(-1.0), Vec3::splat(1.0));
    }
    // Large ground planes shouldn't push the auto camera miles away.
    let clamp = Vec3::splat(30.0);
    (lo.max(-clamp), hi.min(clamp))
}

/// A figure's key and rim for a view looking along `fwd`, with the sun (toward it) if any.
/// The key swings off the line back to the camera toward the sun's side, so the lit side of the
/// figure is the side the scene's light comes from; the rim sits behind, on the other side.
fn figure_uniform(f: &FigureLight, fwd: Vec3, sun: Option<Vec3>) -> GpuFigure {
    let back = Vec3::new(-fwd.x, 0.0, -fwd.z).normalize_or(Vec3::Z);
    let right = Vec3::Y.cross(back).normalize_or(Vec3::X);
    let side = match sun {
        Some(l) if l.dot(right) < 0.0 => -1.0,
        _ => 1.0,
    };
    let toward = |swing_deg: f32, height_deg: f32| {
        let (a, h) = (swing_deg.to_radians(), height_deg.to_radians());
        let flat = back * a.cos() + right * side * a.sin();
        (flat * h.cos() + Vec3::Y * h.sin()).normalize()
    };
    let key = toward(f.key_side_deg, f.key_height_deg);
    // Behind the figure, opposite the key's side: 150 degrees round from the camera.
    let rim = toward(-150.0, f.rim_height_deg);
    GpuFigure {
        key_dir: key.extend(f.key.max(0.0)).into(),
        key_color: [f.key_color[0], f.key_color[1], f.key_color[2], f.fill.clamp(0.0, 1.0)],
        rim_dir: rim.extend(f.rim.max(0.0)).into(),
        rim_color: [f.rim_color[0], f.rim_color[1], f.rim_color[2], 0.0],
    }
}

/// Keeps the `max` lights that matter most, in the order they were in (so a world with room for
/// all of them draws exactly as it did), and returns how many were left out.
fn keep_brightest<T: Copy>(lamps: &mut Vec<(f32, T)>, max: usize) -> usize {
    split_brightest(lamps, max).len()
}

/// Keeps the `max` lights that matter most and returns the others, both in the order they were in.
fn split_brightest<T: Copy>(lamps: &mut Vec<(f32, T)>, max: usize) -> Vec<(f32, T)> {
    if lamps.len() <= max {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..lamps.len()).collect();
    order.sort_by(|&a, &b| lamps[b].0.total_cmp(&lamps[a].0).then(a.cmp(&b)));
    let mut rest = order.split_off(max);
    order.sort_unstable();
    rest.sort_unstable();
    let rest = rest.into_iter().map(|i| lamps[i]).collect();
    *lamps = order.into_iter().map(|i| lamps[i]).collect();
    rest
}

#[cfg(test)]
mod variant_tests {
    use super::*;

    /// A GPU that takes `full` ms for the whole picture, `fixed` of them whatever its size.
    fn paced(budget: f32, full: f32, fixed: f32, from: Pace) -> (Pace, usize) {
        let mut p = from;
        let mut turns = 0;
        // (Each comes back two frames late, and no two take quite the same time.)
        let mut late = [p.share; 2];
        for k in 0..2000 {
            let was = p.share;
            let ms = fixed + (full - fixed) * late[k % 2] * late[k % 2] + (k % 7) as f32 * 0.02;
            late[k % 2] = p.share;
            p.follow(budget, Some(ms));
            // The same time read again is no new frame.
            p.follow(budget, Some(ms));
            turns += (p.share != was) as usize;
        }
        (p, turns)
    }

    #[test]
    fn what_is_trodden_on_goes_over_without_leaps() {
        let me = World::new().spawn();
        let trod = |x: f32, left: f32| Trod { by: me, at: Vec3::new(x, 0.0, 0.0), radius: 0.45, left };
        let mut was: Option<Vec2> = None;
        // Someone walks over a tuft at the origin, the last places of their track behind them.
        for k in -200..200 {
            let x = k as f32 * 0.01;
            let all = [trod(x, 1.0), trod(x - 0.3, 0.95), trod(x - 0.75, 0.8)];
            let (now, _) = pressed(Vec3::ZERO, &all, |_| false);
            assert!(now.length() <= 1.0 && was.is_none_or(|w| w.distance(now) < 0.12), "{x}: {was:?} {now:?}");
            was = Some(now);
        }
        assert_eq!(pressed(Vec3::X * 0.2, &[trod(0.0, 1.0)], |e| e == me).0, Vec2::ZERO, "their own sash");
    }

    #[test]
    fn a_frame_is_drawn_as_large_as_its_time_allows() {
        let (fast, turns) = paced(13.0, 8.0, 2.0, Pace::default());
        assert_eq!((fast.share, turns), (1.0, 0));
        let (slow, turns) = paced(13.0, 24.0, 3.0, Pace::default());
        let ms = 3.0 + 21.0 * slow.share * slow.share;
        assert!(ms <= 13.0 && ms > 9.0 && turns < 6, "{} takes {ms} ms after {turns} changes", slow.share);
        assert_eq!(paced(13.0, 200.0, 50.0, Pace::default()).0.share, 0.5);
        // Frames that drew nothing, for the view rests, don't have it grow.
        let mut p = slow.clone();
        for k in 0..500 {
            p.rest();
            p.follow(13.0, Some(0.8 + (k % 9) as f32 * 0.01));
        }
        assert_eq!(p.share, slow.share);
        // And back once there is time.
        assert_eq!(paced(13.0, 8.0, 2.0, slow).0.share, 1.0);
    }

    /// Every variant of the scene shader is a whole shader: whatever the marks leave out, what
    /// is left parses and validates, with ray tracing, with distance fields and with neither.
    #[test]
    fn every_scene_shader_variant_is_valid() {
        use wgpu::naga;
        let common = concat!(include_str!("shaders/common.wgsl"), "\n", include_str!("shaders/cloud_map.wgsl"));
        let scene = include_str!("shaders/scene.wgsl");
        let tails = [
            ("", include_str!("shaders/rt_off.wgsl").to_string()),
            ("enable wgpu_ray_query;\n", RAYS_TAIL.to_string()),
            ("", FIELDS_TAIL.to_string()),
        ];
        let valid = |text: &str, key: LeanKey| {
            let module =
                naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{key:?}: {e:?}"));
        };
        let mut seen = 0;
        for (enable, tail) in &tails {
            // Every choice of the older parts, each with none of the newer ones and with some, which
            // go round: all of them together with all of those would take minutes.
            for bits in 0..1024u32 {
                let extra = if bits & 1 == 0 { 0 } else { (bits >> 1) % 7 + 1 };
                let old = bits >> 1 | (bits & 1) << 9;
                let on = |bit: u32, flag: u32| if old & bit != 0 { flag } else { 0 };
                let also = |bit: u32, flag: u32| if extra & bit != 0 { flag } else { 0 };
                let key = LeanKey {
                    samples: 0,
                    skinned: false,
                    cut: old & 16 != 0,
                    maps: old & 32 != 0,
                    frame: (old & 15)
                        | on(256, LeanKey::PROBES)
                        | on(64, LeanKey::DIRECT)
                        | on(128, LeanKey::LAMP_SHADOWS)
                        | also(1, LeanKey::SKY | LeanKey::CROWD)
                        | also(2, LeanKey::AREA | LeanKey::MASKS)
                        | also(4, LeanKey::SURFACE),
                    out: None,
                };
                let text = format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key));
                assert!(
                    !text.contains("// <if ") || key.parts().iter().any(|p| p.1),
                    "marks of parts left out are gone"
                );
                let module = naga::front::wgsl::parse_str(&text)
                    .unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(&text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{key:?}: {e:?}"));
                seen += 1;
            }
        }
        assert_eq!(seen, 3072);
        // The sun's shadow in squares, with what else the picture is drawn by.
        for (enable, tail) in &tails {
            for bits in 0..64u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = LeanKey::PAGES
                    | on(1, LeanKey::LIGHTS | LeanKey::LAMP_SHADOWS)
                    | on(2, LeanKey::SURFACE | LeanKey::GLASS)
                    | on(4, LeanKey::SURFACE | LeanKey::MOSAIC)
                    | on(4, LeanKey::DIRECT)
                    | on(8, LeanKey::WEATHER | LeanKey::SKY)
                    | on(16, LeanKey::PROBES | LeanKey::FIGURES);
                let key = LeanKey { cut: bits & 32 != 0, maps: bits & 1 != 0, frame, ..LeanKey::ALL };
                valid(&format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key)), key);
            }
        }
        // Baked reflections, the pass that gathers for the screen's, and the weather: with what they meet.
        for (enable, tail) in &tails {
            for bits in 0..512u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let made = on(1, LeanKey::GATHER | LeanKey::FIGURES) | on(2, LeanKey::SURFACE) | on(4, LeanKey::PROBES);
                let mirrors = if bits & 129 == 0 { LeanKey::MIRRORS } else { on(128, LeanKey::MIRRORS) };
                let frame = made | mirrors | on(8, LeanKey::PAINTED) | on(16, LeanKey::SKY) | on(256, LeanKey::WEATHER);
                let key = LeanKey { cut: bits & 32 != 0, maps: bits & 64 != 0, frame, ..LeanKey::ALL };
                let text = format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key));
                let module = naga::front::wgsl::parse_str(&text)
                    .unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(&text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{key:?}: {e:?}"));
            }
        }
        // The pass that gathers the light on skin.
        for (enable, tail) in &tails {
            for bits in 0..256u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = LeanKey::GATHER
                    | LeanKey::SKIN
                    | on(1, LeanKey::SURFACE)
                    | on(2, LeanKey::LIGHTS | LeanKey::AREA | LeanKey::MASKS)
                    | on(4, LeanKey::CROWD | LeanKey::LAMP_SHADOWS)
                    | on(8, LeanKey::PROBES | LeanKey::FIGURES)
                    | on(16, LeanKey::PAINTED | LeanKey::LIGHT_MAP)
                    | on(32, LeanKey::SKY | LeanKey::WEATHER)
                    | on(64, LeanKey::MIRRORS | LeanKey::LIMBS);
                let key = LeanKey { cut: bits & 128 != 0, maps: bits & 128 == 0, frame, ..LeanKey::ALL };
                let text = format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key));
                let module = naga::front::wgsl::parse_str(&text)
                    .unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(&text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{key:?}: {e:?}"));
            }
        }
        // Decals.
        for (enable, tail) in &tails {
            for bits in 0..128u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = LeanKey::LAID
                    | on(1, LeanKey::SURFACE)
                    | on(2, LeanKey::DEBUG)
                    | on(4, LeanKey::DIRECT)
                    | on(8, LeanKey::PAINTED | LeanKey::FIGURES)
                    | on(16, LeanKey::LIGHTS | LeanKey::CROWD | LeanKey::PROBES)
                    | on(32, LeanKey::SKY | LeanKey::WEATHER);
                // (The pass that gathers knows no debug view, nor how a finished colour is written.)
                let gathers = frame & !(LeanKey::DEBUG | LeanKey::DIRECT | LeanKey::LIGHTS) | LeanKey::GATHER;
                let frame = if bits & 64 != 0 { gathers } else { frame };
                let key = LeanKey { samples: 0, skinned: false, cut: true, maps: false, frame, out: None };
                valid(&format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key)), key);
            }
        }
        // Glass, whose surface is always of the finer sort.
        for (enable, tail) in &tails {
            for bits in 0..256u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = LeanKey::GLASS
                    | on(128, LeanKey::GLASS_FOG)
                    | LeanKey::SURFACE
                    | on(1, LeanKey::LIGHTS | LeanKey::CROWD | LeanKey::LAMP_SHADOWS)
                    | on(2, LeanKey::PROBES)
                    | on(4, LeanKey::MIRRORS)
                    | on(8, LeanKey::SKY | LeanKey::WEATHER)
                    | on(16, LeanKey::AREA | LeanKey::MASKS | LeanKey::FIGURES | LeanKey::PAINTED);
                let (cut, maps) = (bits & 32 != 0, bits & 64 != 0);
                let key = LeanKey { samples: 0, skinned: false, cut, maps, frame, out: None };
                valid(&format!("{enable}{common}\n{}\n{tail}", scene_variant(scene, key)), key);
            }
        }
        // The light between near surfaces, with every choice of what lights them.
        let near = format!("{}\n{}", include_str!("shaders/near_common.wgsl"), include_str!("shaders/near.wgsl"));
        for bits in 0..128u32 {
            let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
            let frame = on(1, LeanKey::LIGHTS | LeanKey::CROWD)
                | on(2, LeanKey::LAMP_SHADOWS)
                | on(4, LeanKey::AREA)
                | on(8, LeanKey::MASKS)
                | on(16, LeanKey::PROBES)
                | on(32, LeanKey::SKY)
                | on(64, LeanKey::WEATHER);
            let key = LeanKey { samples: 1, skinned: false, cut: false, maps: false, frame, out: None };
            let tail = &tails[0].1;
            valid(&format!("{common}\n{}\n{tail}", scene_variant(&format!("{scene}\n{near}"), key)), key);
        }
        // The air's.
        let fog = format!("{}\n{}", include_str!("shaders/fog_common.wgsl"), include_str!("shaders/fog.wgsl"));
        for bits in 0..32u32 {
            let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
            let frame = on(1, LeanKey::LIGHTS)
                | on(2, LeanKey::LIGHTS | LeanKey::CROWD | LeanKey::LAMP_SHADOWS)
                | on(4, LeanKey::MASKS)
                | on(8, LeanKey::PROBES)
                | on(16, LeanKey::SKY | LeanKey::WEATHER);
            let key = LeanKey { samples: 1, skinned: false, cut: false, maps: false, frame, out: None };
            let tail = &tails[0].1;
            valid(&format!("{common}\n{}\n{tail}", scene_variant(&format!("{scene}\n{fog}"), key)), key);
        }
        // What rays gather, and the passes that trace them, which are only where there are ray queries.
        let hits = include_str!("shaders/hits.wgsl");
        let owns =
            ["", include_str!("shaders/cast.wgsl"), include_str!("shaders/glance_hits.wgsl")].map(|own| match own {
                "" => String::new(),
                own => format!("{hits}{own}"),
            });
        for own in &owns {
            for bits in 0..256u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = on(1, LeanKey::LIGHTS | LeanKey::CROWD)
                    | on(2, LeanKey::LAMP_SHADOWS | LeanKey::MIRRORS)
                    | on(4, LeanKey::AREA)
                    | on(8, LeanKey::MASKS | LeanKey::SKY)
                    | on(16, LeanKey::PROBES)
                    | on(32, LeanKey::WEATHER)
                    | on(64, LeanKey::BOUNCE)
                    | on(128, LeanKey::LAMP_RAYS);
                let key = LeanKey { samples: 1, skinned: false, cut: false, maps: false, frame, out: None };
                let (enable, tail) = &tails[1];
                valid(&format!("{enable}{common}\n{}\n{tail}", scene_variant(&format!("{scene}\n{own}"), key)), key);
            }
        }
        // And the water's, which comes after the scene's.
        for (enable, tail) in &tails {
            for bits in 0..8u32 {
                let on = |bit: u32, flag: u32| if bits & bit != 0 { flag } else { 0 };
                let frame = on(1, LeanKey::MIRRORS) | on(2, LeanKey::SKY) | on(4, LeanKey::WEATHER);
                let whole = format!("{scene}\n{}", include_str!("shaders/water.wgsl"));
                let key = LeanKey { samples: 1, skinned: false, cut: false, maps: false, frame, out: None };
                let text = format!("{enable}{common}\n{}\n{tail}", scene_variant(&whole, key));
                let module = naga::front::wgsl::parse_str(&text)
                    .unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(&text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{key:?}: {e:?}"));
            }
        }
        // The whole shader has every part, and a variant without a part has none of its code.
        let all = scene_variant(scene, LeanKey::ALL);
        let none =
            scene_variant(scene, LeanKey { samples: 0, skinned: false, cut: false, maps: false, frame: 0, out: None });
        assert!(
            all.contains("if (left_out(")
                && all.contains("debug_channel(debug")
                && all.contains("point_light(frame.lights[k]")
        );
        assert!(
            !none.contains("if (left_out(")
                && !none.contains("debug_channel(debug")
                && !none.contains("point_light(frame.lights[k]")
        );
        assert!(
            !none.contains("textureSample(orm_tex")
                && none.contains("let orm = vec3f(1.0);")
                && !all.contains("let orm = vec3f(1.0);")
        );
        // Only a direct variant tone maps as it shades.
        assert!(!all.contains("tone_neutral(") && !none.contains("tone_neutral("));
    }
}
