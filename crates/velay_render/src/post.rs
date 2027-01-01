//! The post chain after the HDR scene: bloom, tone mapping, and the painterly passes.

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

const WORK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const MAX_BLOOM_LEVELS: u32 = 6;
/// The passes of film.wgsl, which bind the film's own group as well.
const FILM_PASSES: [&str; 10] = [
    "fs_meter",
    "fs_flare_from",
    "fs_streak",
    "fs_flare",
    "fs_broad_from",
    "fs_broad_across",
    "fs_broad_down",
    "fs_broad_fit",
    "fs_composite_film",
    "fs_finish_film",
];
/// The tallest image the painterly filter runs on; a taller target gets the filtered image scaled
/// up, with the brush marks and canvas added at full resolution (`fs_finish`). The filter's cost
/// grows with its pixel count times its radius squared, so at a Retina window's full size it took
/// most of a second per frame. Fixing the height bounds that cost on any display.
const PAINT_HEIGHT: u32 = 720;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    exposure: f32,
    painterly: f32,
    encode_srgb: f32,
    bloom: f32,
    vignette: f32,
    radius: f32,
    direct: f32,
    bloom_levels: f32,
    bloom_threshold: f32,
    /// How strongly grain (bristles, canvas) shows in flat, low-detail areas, 0..1.
    flat_grain: f32,
    /// The stroke radius in target pixels, which sizes the brush marks and the canvas weave.
    grain_radius: f32,
    /// Offset in HDR texels of the four source taps when the painting is smaller than the scene.
    source_taps: f32,
    /// 1 when the scene wrote display values (a debug channel): no tone mapping or encoding curve.
    raw: f32,
    /// 1 in passthrough: the final image keeps the scene's alpha (0 where nothing was drawn).
    keep_alpha: f32,
    /// 1: smooth the scene's edges here (`Environment::edge_filter`, a one-sample frame).
    edge_filter: f32,
    /// How much the picture is sharpened, having been drawn smaller and scaled up first (0: it wasn't).
    grown: f32,
    /// Grade: white-balance gains (rgb) and saturation (w).
    wb: [f32; 4],
    /// Lift (rgb) and the warm-darks amount (w).
    lift: [f32; 4],
    /// 1 / gamma per channel (rgb).
    inv_gamma: [f32; 4],
    /// Gain per channel (rgb).
    gain: [f32; 4],
}

/// The per-frame look settings, from `Environment`.
pub(crate) struct PostParams {
    pub exposure: f32,
    pub painterly: f32,
    pub bloom: f32,
    pub vignette: f32,
    /// 0..1: the share of blur levels used (1 = all, the widest glow).
    pub bloom_radius: f32,
    /// Linear brightness below which nothing blooms (0 = soft whole-image mix).
    pub bloom_threshold: f32,
    /// The scene pass wrote a debug channel; show it as is.
    pub raw: bool,
    pub grade: velay_core::Grade,
    /// Keep the scene's alpha in the final image (mixed reality).
    pub passthrough: bool,
    /// Lay the image over what the target already holds, by the scene's alpha (a UI backdrop
    /// drawn behind the world). Needs `passthrough`.
    pub over: bool,
    /// Smooth the scene's edges in the composite (a frame drawn with one sample a pixel).
    pub edge_filter: bool,
    /// The size to scale the scene up to along its edges before the rest, and how much to sharpen it then, 0 to 1
    /// (`Environment::sharp_scale`).
    pub grow: Option<((u32, u32), f32)>,
    /// The film and lens, for a frame that asks for any.
    pub film: Option<(velay_core::Film, crate::film::FilmClock)>,
}

/// How a pass meets what its target holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mix {
    Replace,
    Add,
    Over,
    /// By the source's alpha: the exposure, easing toward its new value.
    Ease,
}

/// White-balance gains for a temperature and tint, normalized to keep luminance.
fn white_balance(temperature: f32, tint: f32) -> [f32; 3] {
    let t = temperature.clamp(-1.0, 1.0);
    let m = tint.clamp(-1.0, 1.0);
    let g = [1.0 + 0.14 * t, 1.0 - 0.1 * m, 1.0 - 0.18 * t];
    let lum = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
    g.map(|c| c / lum)
}

/// The scene scaled up to the target's size, and the groups of a composite that reads it in the scene's place: with
/// the glow from its first level, and from its second where there is one.
struct Grown {
    size: (u32, u32),
    picture: wgpu::TextureView,
    composite: wgpu::BindGroup,
    composite_quarter: Option<wgpu::BindGroup>,
}

struct Sized {
    size: (u32, u32),
    /// The size of the painterly work textures (see [`PAINT_HEIGHT`]).
    paint_height: u32,
    levels: u32,
    bloom_mips: Vec<wgpu::TextureView>,
    ldr: wgpu::TextureView,
    tensor: [wgpu::TextureView; 2],
    /// The Kuwahara result, before `fs_finish` paints the surface on it.
    filtered: wgpu::TextureView,
    /// `down[i]` reads the HDR image (i = 0) or bloom mip i-1 and writes mip i.
    down: Vec<wgpu::BindGroup>,
    /// `up[i]` reads bloom mip i + 1 and is added onto mip i.
    up: Vec<wgpu::BindGroup>,
    composite: wgpu::BindGroup,
    /// The composite reading the glow from its second level (a glow started at a quarter of
    /// the size), where there is one.
    composite_quarter: Option<wgpu::BindGroup>,
    tensor_bg: wgpu::BindGroup,
    blur_h: wgpu::BindGroup,
    blur_v: wgpu::BindGroup,
    kuwahara: wgpu::BindGroup,
    finish: wgpu::BindGroup,
}

pub(crate) struct PostFx {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    pipelines: FxHashMap<(&'static str, wgpu::TextureFormat, Mix), wgpu::RenderPipeline>,
    sized: Option<Sized>,
    grown: Option<Grown>,
    /// Made when a world first asks for a film ([`velay_core::Film`]).
    pub film: Option<FilmPasses>,
}

/// The film's own passes: their shader (post.wgsl with film.wgsl after it) and textures.
pub(crate) struct FilmPasses {
    pub fx: crate::film::FilmFx,
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    /// The bind groups that read the flares' textures, and the frame they were made for.
    reads: Option<[wgpu::BindGroup; 3]>,
    /// As `reads`, of the two textures of the picture's broad light.
    broad_reads: Option<[wgpu::BindGroup; 2]>,
}

impl PostFx {
    pub fn new(device: &wgpu::Device) -> PostFx {
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                tex(0),
                tex(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post.wgsl").into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post"),
            size: std::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        PostFx {
            layout,
            pipeline_layout,
            shader,
            sampler,
            uniform,
            pipelines: FxHashMap::default(),
            sized: None,
            grown: None,
            film: None,
        }
    }

    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        entry: &'static str,
        format: wgpu::TextureFormat,
        mix: Mix,
    ) -> wgpu::RenderPipeline {
        self.pipelines
            .entry((entry, format, mix))
            .or_insert_with(|| {
                let blend = match mix {
                    Mix::Replace => None,
                    Mix::Add => Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    // The scene was drawn over clear, so its colour is already weighted by its alpha.
                    Mix::Over => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    Mix::Ease => Some(wgpu::BlendState::ALPHA_BLENDING),
                };
                let (shader, layout) = match &self.film {
                    Some(f) if FILM_PASSES.contains(&entry) => (&f.shader, &f.layout),
                    _ => (&self.shader, &self.pipeline_layout),
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(entry),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: crate::kept::store(device).as_ref(),
                })
            })
            .clone()
    }

    /// The group a pass reads images `a` and `b` through.
    fn reading(&self, device: &wgpu::Device, a: &wgpu::TextureView, b: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.uniform.as_entire_binding() },
            ],
        })
    }

    /// The film's shader and textures, made the first time a world asks for them.
    fn ensure_film(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.film.is_some() {
            return;
        }
        let fx = crate::film::FilmFx::new(device, queue);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("film"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("shaders/post.wgsl"), include_str!("shaders/film.wgsl")).into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("film"),
            bind_group_layouts: &[Some(&self.layout), Some(&fx.layout)],
            immediate_size: 0,
        });
        self.film = Some(FilmPasses { fx, shader, layout, reads: None, broad_reads: None });
    }

    /// (Re)creates the work textures for a new frame size, reading the scene from `hdr`.
    /// `has_bloom`, `has_paint`: the images those need are made; without, small ones to bind.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        hdr: &wgpu::TextureView,
        w: u32,
        h: u32,
        has_bloom: bool,
        has_paint: bool,
    ) {
        self.grown = None;
        let (bw, bh) = if has_bloom { ((w / 2).max(1), (h / 2).max(1)) } else { (1, 1) };
        let levels = (32 - bw.min(bh).max(1).leading_zeros()).saturating_sub(3).clamp(1, MAX_BLOOM_LEVELS);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let bloom = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom"),
            size: wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: WORK_FORMAT,
            usage,
            view_formats: &[],
        });
        let bloom_mips: Vec<wgpu::TextureView> = (0..levels)
            .map(|m| {
                bloom.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let ph = paint_size(w, h).1;
        let (tw, th) = if has_paint { paint_size(w, h) } else { (1, 1) };
        let full = |label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: WORK_FORMAT,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let ldr = full("painterly source");
        let tensor = [full("structure tensor"), full("structure tensor blur")];
        let filtered = full("painterly filtered");
        let bg = |a: &wgpu::TextureView, b: &wgpu::TextureView| self.reading(device, a, b);
        // tex_b is unused by these passes but must be a different texture than the target.
        let down =
            (0..levels as usize).map(|i| if i == 0 { bg(hdr, &ldr) } else { bg(&bloom_mips[i - 1], &ldr) }).collect();
        let up = (0..levels as usize - 1).map(|i| bg(&bloom_mips[i + 1], &ldr)).collect();
        self.sized = Some(Sized {
            size: (w, h),
            paint_height: ph,
            levels,
            composite: bg(hdr, &bloom_mips[0]),
            composite_quarter: (levels > 1).then(|| bg(hdr, &bloom_mips[1])),
            tensor_bg: bg(&ldr, &ldr),
            blur_h: bg(&tensor[0], &ldr),
            blur_v: bg(&tensor[1], &ldr),
            kuwahara: bg(&ldr, &tensor[0]),
            finish: bg(&filtered, &tensor[0]),
            down,
            up,
            bloom_mips,
            ldr,
            tensor,
            filtered,
        });
    }

    /// The target of a scene scaled up to `size`, made when a frame first asks for it, or let go of.
    fn ensure_grown(&mut self, device: &wgpu::Device, size: Option<(u32, u32)>) {
        if self.grown.as_ref().map(|g| g.size) == size {
            return;
        }
        let (Some(size), Some(s)) = (size, &self.sized) else {
            self.grown = None;
            return;
        };
        let picture = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("scaled up"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: WORK_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        self.grown = Some(Grown {
            size,
            composite: self.reading(device, &picture, &s.bloom_mips[0]),
            composite_quarter: (s.levels > 1).then(|| self.reading(device, &picture, &s.bloom_mips[1])),
            picture,
        });
    }

    /// Records the post chain from the HDR image into `target`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        p: &PostParams,
        timer: &crate::timing::GpuTimer,
        root: Option<&std::path::Path>,
    ) {
        // (A painting has its own size and strokes, and a debug channel is shown as it is.)
        let small = self.sized.as_ref().map_or((1, 1), |s| s.size);
        let grows = p.grow.filter(|(to, _)| *to != small && !p.raw && p.painterly <= 0.0);
        self.ensure_grown(device, grows.map(|g| g.0));
        let film = p.film.as_ref().map(|(film, clock)| {
            self.ensure_film(device, queue);
            let size = self.sized.as_ref().map_or((1, 1), |s| s.size);
            let passes = self.film.as_mut().unwrap();
            let frame = passes.fx.prepare(device, queue, root, film, clock, size);
            if frame.remade || !frame.flares {
                let targets = passes.fx.flare_targets().cloned();
                let reads = targets.map(|[bright, streak, streaks, _]| {
                    [(&bright, &bright), (&streak, &bright), (&bright, &streaks)]
                        .map(|(a, b)| self.reading(device, a, b))
                });
                let passes = self.film.as_ref().unwrap();
                let broad = passes.fx.broad_targets().map(|t| [&t[0], &t[1]].map(|t| self.reading(device, t, t)));
                let passes = self.film.as_mut().unwrap();
                (passes.reads, passes.broad_reads) = (reads, broad);
            }
            frame
        });
        let sized = self.sized.as_ref().expect("post resized before run");
        let (h, paint_height, all_levels) = (sized.size.1, sized.paint_height, sized.levels);
        // Fewer levels = a tighter glow: small bright things stay small.
        let levels = ((all_levels as f32 * p.bloom_radius.clamp(0.0, 1.0)).round() as u32).clamp(1, all_levels);
        // A glow of the whole picture (no threshold) starts at a quarter of the size: its
        // half-size level, most of what it costs, is a haze too fine to tell from the image.
        // A glow of bright things only keeps it: that level is the tight glow round a small light.
        let skip = (p.bloom_threshold <= 0.0 && levels > 1 && sized.composite_quarter.is_some()) as u32;
        let painterly = p.painterly.clamp(0.0, 1.0);
        let bloom = p.bloom.clamp(0.0, 1.0);
        let (grain_radius, radius) = stroke_radii(h, paint_height, painterly);
        let paint_scale = h as f32 / paint_height as f32;
        let u = PostUniform {
            exposure: p.exposure,
            painterly,
            encode_srgb: if format.is_srgb() { 0.0 } else { 1.0 },
            bloom,
            vignette: p.vignette.clamp(0.0, 1.0),
            radius,
            direct: if painterly > 0.0 { 0.0 } else { 1.0 },
            bloom_levels: (levels - skip) as f32,
            bloom_threshold: p.bloom_threshold.max(0.0),
            flat_grain: 0.3,
            grain_radius,
            // A quarter of the footprint each way: 2x lands on the 2x2 box of texel centres.
            source_taps: if painterly > 0.0 && paint_scale > 1.0 { 0.25 * paint_scale } else { 0.0 },
            raw: if p.raw { 1.0 } else { 0.0 },
            keep_alpha: if p.passthrough { 1.0 } else { 0.0 },
            edge_filter: if p.edge_filter && !p.raw { 1.0 } else { 0.0 },
            grown: grows.map_or(0.0, |(_, sharp)| sharp.max(1e-3)),
            wb: {
                let w = white_balance(p.grade.temperature, p.grade.tint);
                [w[0], w[1], w[2], p.grade.saturation.max(0.0)]
            },
            lift: {
                let l = p.grade.lift;
                [l[0], l[1], l[2], p.grade.warm_darks.unwrap_or(painterly * 0.7).clamp(0.0, 1.0)]
            },
            inv_gamma: {
                let g = p.grade.gamma.map(|g| 1.0 / g.max(0.05));
                [g[0], g[1], g[2], 0.0]
            },
            gain: {
                let g = p.grade.gain;
                [g[0], g[1], g[2], 0.0]
            },
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        let fullscreen = |enc: &mut wgpu::CommandEncoder,
                          view: &wgpu::TextureView,
                          pipeline: &wgpu::RenderPipeline,
                          bg: &wgpu::BindGroup,
                          film: Option<&wgpu::BindGroup>,
                          load: bool,
                          stage: &'static str| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if load { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::BLACK) },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.pass(stage),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            if let Some(film) = film {
                pass.set_bind_group(1, film, &[]);
            }
            pass.draw(0..3, 0..1);
        };

        // The film's own images first: the exposure the frame is to have, and the lens's flares.
        if let Some(frame) = &film {
            if frame.meters {
                let meter = self.pipeline(device, "fs_meter", WORK_FORMAT, Mix::Ease);
                let (s, f) = (self.sized.as_ref().unwrap(), self.film.as_ref().unwrap());
                fullscreen(enc, f.fx.metered(), &meter, &s.down[0], Some(&f.fx.inner[0]), true, "tonemap");
            }
            if frame.local {
                let [from, across, down, fit] = ["fs_broad_from", "fs_broad_across", "fs_broad_down", "fs_broad_fit"]
                    .map(|entry| self.pipeline(device, entry, WORK_FORMAT, Mix::Replace));
                let (s, f) = (self.sized.as_ref().unwrap(), self.film.as_ref().unwrap());
                if let (Some([a, b]), Some([of_a, of_b])) = (f.fx.broad_targets(), &f.broad_reads) {
                    let set = Some(&f.fx.inner[0]);
                    fullscreen(enc, a, &from, &s.down[0], set, false, "tonemap");
                    for (target, pipeline, reads) in
                        [(b, &across, of_a), (a, &down, of_b), (b, &fit, of_a), (a, &across, of_b), (b, &down, of_a)]
                    {
                        fullscreen(enc, target, pipeline, reads, set, false, "tonemap");
                    }
                }
            }
            if frame.flares {
                let from = self.pipeline(device, "fs_flare_from", WORK_FORMAT, Mix::Replace);
                let streak = self.pipeline(device, "fs_streak", WORK_FORMAT, Mix::Replace);
                let flare = self.pipeline(device, "fs_flare", WORK_FORMAT, Mix::Replace);
                let (s, f) = (self.sized.as_ref().unwrap(), self.film.as_ref().unwrap());
                if let (Some(t), Some(reads)) = (f.fx.flare_targets(), &f.reads) {
                    let [short, long] = &f.fx.inner;
                    fullscreen(enc, &t[0], &from, &s.down[0], Some(short), false, "bloom");
                    if frame.streaks {
                        fullscreen(enc, &t[1], &streak, &reads[0], Some(short), false, "bloom");
                        fullscreen(enc, &t[2], &streak, &reads[1], Some(long), false, "bloom");
                    }
                    fullscreen(enc, &t[3], &flare, &reads[2], Some(short), false, "bloom");
                }
            }
        }
        let composite = if film.is_some() { "fs_composite_film" } else { "fs_composite" };
        if bloom > 0.0 {
            let first = self.pipeline(
                device,
                if skip == 1 { "fs_down_quarter" } else { "fs_down_first" },
                WORK_FORMAT,
                Mix::Replace,
            );
            let down = self.pipeline(device, "fs_down", WORK_FORMAT, Mix::Replace);
            let up = self.pipeline(device, "fs_up", WORK_FORMAT, Mix::Add);
            let s = self.sized.as_ref().unwrap();
            let skip = skip as usize;
            for i in skip..levels as usize {
                // The first level reads the frame itself (`down[0]`), whichever level it is.
                let (pipeline, bg) = if i == skip { (&first, &s.down[0]) } else { (&down, &s.down[i]) };
                fullscreen(enc, &s.bloom_mips[i], pipeline, bg, None, false, "bloom");
            }
            for i in (skip..levels as usize - 1).rev() {
                fullscreen(enc, &s.bloom_mips[i], &up, &s.up[i], None, true, "bloom");
            }
        }
        if painterly > 0.0 {
            let composite = self.pipeline(device, composite, WORK_FORMAT, Mix::Replace);
            let tensor = self.pipeline(device, "fs_tensor", WORK_FORMAT, Mix::Replace);
            let blur_h = self.pipeline(device, "fs_blur_h", WORK_FORMAT, Mix::Replace);
            let blur_v = self.pipeline(device, "fs_blur_v", WORK_FORMAT, Mix::Replace);
            let kuwahara = self.pipeline(device, "fs_kuwahara", WORK_FORMAT, Mix::Replace);
            let finish = self.pipeline(
                device,
                if film.is_some() { "fs_finish_film" } else { "fs_finish" },
                format,
                Mix::Replace,
            );
            let s = self.sized.as_ref().unwrap();
            let film_bg = film.as_ref().and(self.film.as_ref()).and_then(|f| f.fx.full.as_ref());
            let glow = if skip == 1 { s.composite_quarter.as_ref().unwrap_or(&s.composite) } else { &s.composite };
            fullscreen(enc, &s.ldr, &composite, glow, film_bg, false, "tonemap");
            fullscreen(enc, &s.tensor[0], &tensor, &s.tensor_bg, None, false, "painterly");
            fullscreen(enc, &s.tensor[1], &blur_h, &s.blur_h, None, false, "painterly");
            fullscreen(enc, &s.tensor[0], &blur_v, &s.blur_v, None, false, "painterly");
            fullscreen(enc, &s.filtered, &kuwahara, &s.kuwahara, None, false, "painterly");
            fullscreen(enc, target, &finish, &s.finish, film_bg, false, "painterly");
        } else {
            let over = p.over && p.passthrough;
            let composite = self.pipeline(device, composite, format, if over { Mix::Over } else { Mix::Replace });
            let grow = self.grown.is_some().then(|| self.pipeline(device, "fs_grow", WORK_FORMAT, Mix::Replace));
            let s = self.sized.as_ref().unwrap();
            let (mut first, mut second) = (&s.composite, &s.composite_quarter);
            if let (Some(grow), Some(g)) = (&grow, &self.grown) {
                fullscreen(enc, &g.picture, grow, &s.down[0], None, false, "upscale");
                (first, second) = (&g.composite, &g.composite_quarter);
            }
            let film_bg = film.as_ref().and(self.film.as_ref()).and_then(|f| f.fx.full.as_ref());
            let glow = if skip == 1 { second.as_ref().unwrap_or(first) } else { first };
            fullscreen(enc, target, &composite, glow, film_bg, over, "tonemap");
        }
    }
}

/// The painterly work size for a `w`×`h` target: the target itself, or scaled to [`PAINT_HEIGHT`]
/// lines at the same aspect when it is taller.
fn paint_size(w: u32, h: u32) -> (u32, u32) {
    if h <= PAINT_HEIGHT {
        return (w, h);
    }
    let scaled = (w as u64 * PAINT_HEIGHT as u64 + h as u64 / 2) / h as u64;
    ((scaled as u32).max(1), PAINT_HEIGHT)
}

/// The stroke radius for a target `h` lines tall: in target pixels, and in painting pixels (the
/// filter's). Stroke size follows the frame height up to a cap, past which strokes get finer in
/// the frame: at Retina sizes they keep the small details of a face that bigger ones smear.
fn stroke_radii(h: u32, paint_height: u32, painterly: f32) -> (f32, f32) {
    let grain = ((2.5 + 4.5 * painterly) * (h as f32 / 720.0).clamp(0.6, 2.0)).min(7.0);
    (grain, grain * paint_height as f32 / h as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Kuwahara filter's texel reads per frame: its pixels times the area of its kernel.
    fn filter_samples(w: u32, h: u32, painterly: f32) -> f64 {
        let (pw, ph) = paint_size(w, h);
        let (_, radius) = stroke_radii(h, ph, painterly);
        pw as f64 * ph as f64 * std::f64::consts::PI * (radius as f64).powi(2)
    }

    /// The filter's cost is what makes or breaks a painterly game's frame rate, and it depends on
    /// the size of the player's window, which GPU-free CI can still check. A 1440p Retina window
    /// now takes 35M reads, about 9 ms on an M1 Pro; uncapped it took 570M and ran at 2 fps. The
    /// worst case that fits is a target exactly 720 lines tall at full painterly, 142M.
    #[test]
    fn the_painterly_filter_costs_a_bounded_amount_at_any_window_size() {
        const MAX_SAMPLES: f64 = 150e6;
        let sizes = [
            (640, 360),
            (1280, 720),
            (1920, 1080),
            (2560, 1440),
            (3024, 1964),
            (3440, 1440),
            (3840, 2160),
            (5120, 2880),
            (7680, 4320),
        ];
        for (w, h) in sizes {
            for painterly in [0.1, 0.55, 1.0] {
                let samples = filter_samples(w, h, painterly);
                assert!(samples <= MAX_SAMPLES, "{w}x{h} at painterly {painterly}: {:.0}M reads", samples / 1e6);
            }
        }
    }

    #[test]
    fn painting_size_caps_the_height_and_keeps_the_aspect() {
        assert_eq!(paint_size(640, 360), (640, 360));
        assert_eq!(paint_size(1280, 720), (1280, 720));
        assert_eq!(paint_size(2560, 1440), (1280, 720));
        assert_eq!(paint_size(3024, 1964), (1109, 720));
        assert_eq!(paint_size(1, 5000), (1, 720));
    }

    #[test]
    fn a_target_at_or_under_the_painting_height_is_filtered_at_its_own_size() {
        let (grain, radius) = stroke_radii(720, 720, 0.55);
        assert_eq!(grain, radius);
        let (grain, radius) = stroke_radii(1440, 720, 0.55);
        assert_eq!((grain, radius), (7.0, 3.5));
    }
}
