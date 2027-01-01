//! The weather (`velay_core::Weather`) over the lit scene: clouds with a depth, walked at half the
//! frame's size and smoothed; the lightning between them and the ground; rain and snow in a box that
//! goes with the camera; and the shimmer of hot air. What it does to surfaces is in scene.wgsl.
//! Without weather, nothing here is made or run.

use crate::shadow::LampFace;
use crate::timing::GpuTimer;
use bytemuck::{Pod, Zeroable};
use glam::{DVec2, DVec3, Mat4, Vec3};
use velay_core::{Environment, Weather};

/// The most streaks of rain, and flakes of snow.
const MOST_RAIN: f32 = 9000.0;
const MOST_SNOW: f32 = 9000.0;
/// The box they fall in (`FALL_BOX` in weather.wgsl), in metres.
const FALL_BOX: DVec3 = DVec3::new(18.0, 14.0, 18.0);
/// How fast they fall, in metres a second.
const RAIN_FALLS: f64 = 9.0;
const SNOW_FALLS: f64 = 1.3;
/// How much faster it blows where the clouds are than near the ground.
const ALOFT: f64 = 4.0;
/// How long a streak's shutter is open: with it they are as long as the eye sees them.
const STREAK_SECONDS: f32 = 0.045;
/// Texels across the billows' noise, and cells of it.
const PUFFS: u32 = 40;
const PUFF_CELLS: i32 = 5;
/// How deep the weather's own fog lies over the eye, for the sky seen through it, in metres.
const FOG_DEPTH: f32 = 60.0;

/// What the scene's shader needs of the weather (the last fields of `Frame` in scene.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct WeatherUniform {
    /// x how wet it has made things, y how much snow lies, z how hard it rains, w the first layer of the
    /// lamps' shadow maps that looks straight down + 1 (0 = none; the next sees farther)
    pub weather: [f32; 4],
    pub clouds: [f32; 4],
    pub cloud_drift: [f32; 4],
    /// x how high clouds are, y how dark their shade, z how closed the sky, w lightning
    pub cloud_shade: [f32; 4],
    /// x the weather's clock, y how many `pools` there are, z and w where in `joints` the ground under things and
    /// the figures that shade it are told of (the renderer's)
    pub rainfall: [f32; 4],
    /// The water in the world (`WaterPass::footprints`), whose bottom nothing falls on.
    pools: [[[f32; 4]; 2]; crate::water::MAX_BODIES],
}

impl WeatherUniform {
    pub fn under(&mut self, pools: impl Iterator<Item = [[f32; 4]; 2]>) {
        for (slot, p) in self.pools.iter_mut().zip(pools) {
            *slot = p;
            self.rainfall[1] += 1.0;
        }
    }
}

/// What a pass over the lit scene needs (`Sky` in weather.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyUniform {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    shelter: [[f32; 4]; 4],
    eye: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    skylight: [f32; 4],
    haze: [f32; 4],
    fog: [f32; 4],
    fog_layer: [f32; 4],
    layer: [f32; 4],
    clouds: [f32; 4],
    drift: [f32; 4],
    strike: [f32; 4],
    middle: [f32; 4],
    rain: [f32; 4],
    rain_way: [f32; 4],
    snow: [f32; 4],
    falls_lit: [f32; 4],
    size: [f32; 4],
}

/// A frame's weather, worked out from the world's.
#[derive(Clone, Debug)]
pub(crate) struct Now {
    w: Weather,
    /// Metres a second near the ground.
    wind: [f32; 2],
    pub overcast: f32,
    /// How much fog it adds, a metre.
    fog: f32,
    /// The environment's own fog thins with height, so the sky is drawn through it already.
    fog_thins: f32,
}

impl Now {
    /// The weather `w` in `env`, which gets its fog. `None`: a clear day on dry ground, that needs
    /// nothing drawn.
    pub fn of(w: &Weather, env: &mut Environment) -> Option<Now> {
        let mut w = w.clone();
        let unit = |v: &mut f32| *v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let c = &mut w.now;
        for v in [&mut c.clouds, &mut c.rain, &mut c.snow, &mut c.fog, &mut c.heat, &mut w.wet, &mut w.lying] {
            unit(v);
        }
        unit(&mut w.flash);
        w.cloud_depth = w.cloud_depth.max(10.0);
        w.cloud_breadth = w.cloud_breadth.max(50.0);
        let c = w.now;
        let fog = 0.03 * c.fog * c.fog + 0.0025 * c.rain + 0.004 * c.snow;
        let idle = [c.clouds, c.rain, c.snow, c.fog, c.heat, w.wet, w.lying, w.flash].iter().all(|v| *v == 0.0);
        if idle {
            return None;
        }
        env.fog_density += fog;
        let wind = w.wind(&env.wind);
        Some(Now { overcast: w.overcast(), wind, fog, fog_thins: env.fog_falloff.max(0.0), w })
    }

    /// Whether anything it does needs to know what stands under a roof.
    pub fn falls(&self) -> bool {
        let c = &self.w.now;
        c.rain > 0.0 || c.snow > 0.0 || self.w.wet > 0.0 || self.w.lying > 0.0
    }

    /// Adds all of it to a still frame's key.
    pub fn put(&self, key: &mut Vec<u8>) {
        // (It is one short line of text, and says everything.)
        key.extend_from_slice(format!("{self:?}").as_bytes());
    }

    /// Whether clouds, their light or the fog before them are to be drawn.
    fn clouded(&self) -> bool {
        self.w.now.clouds > 0.0 || self.w.flash > 0.0 || self.fog > 0.0
    }

    /// The metres each reading of `cloud_over` repeats over, and how far each has blown.
    fn map(&self) -> ([f32; 4], [f32; 4]) {
        let first = self.w.cloud_breadth as f64 * 2.0;
        let second = first * 2.618;
        let blown = DVec2::from_array(self.w.drift) * ALOFT;
        let (a, b) = (blown.rem_euclid(DVec2::splat(first)), blown.rem_euclid(DVec2::splat(second)));
        // A cloud is another one after some twenty minutes.
        let slow = (self.w.clock / 6000.0).rem_euclid(1.0);
        (
            [self.w.now.clouds, first as f32, second as f32, slow as f32],
            [a.x as f32, a.y as f32, b.x as f32, b.y as f32],
        )
    }

    /// `shelter`: which of the lamps' shadow maps looks straight down.
    pub fn uniform(&self, shelter: Option<usize>) -> WeatherUniform {
        let (clouds, cloud_drift) = self.map();
        let w = &self.w;
        WeatherUniform {
            weather: [w.wet, w.lying, w.now.rain, shelter.map_or(0.0, |i| (i + 1) as f32)],
            clouds,
            cloud_drift,
            cloud_shade: [
                w.cloud_base + w.cloud_depth * 0.3,
                (0.92 + 0.08 * self.overcast) * w.opacity(),
                self.overcast,
                w.flash,
            ],
            rainfall: [self.clock(), 0.0, 0.0, 0.0],
            pools: Default::default(),
        }
    }

    /// The seconds, in a round after which every use of them starts again where it was.
    fn clock(&self) -> f32 {
        self.w.clock.rem_euclid(1000.0) as f32
    }

    /// A light `c` from all of the sky once its clouds have closed it (`clouded` in scene.wgsl).
    pub fn grey(&self, c: Vec3, sun: Vec3, to_sun_up: f32) -> Vec3 {
        let luma = Vec3::new(0.2126, 0.7152, 0.0722);
        let grey = c.dot(luma) * 0.85 + sun.dot(luma) * to_sun_up.max(0.0) * 0.15;
        c.lerp(Vec3::new(0.96, 0.99, 1.04) * grey * (1.0 - 0.35 * self.w.now.rain), self.overcast)
            + Vec3::new(0.6, 0.7, 0.95) * self.w.flash
    }

    /// How much of the sun the clouds over `p` leave it, whose light comes from `to_sun` (`cloud_sun` in scene.wgsl).
    pub fn sun_at(&self, p: Vec3, to_sun: Vec3) -> f32 {
        let shade = self.uniform(None).cloud_shade;
        let up = shade[0] - p.y;
        if self.w.now.clouds <= 0.0 || up <= 0.0 {
            return 1.0;
        }
        let k = up / to_sun.y.max(0.12);
        let (at, (sky, drift)) = (p + to_sun * k, self.map());
        // As cloud_map.wgsl.
        let a = noise([at.x - drift[0], at.z - drift[1]].map(|v| v / sky[1]), sky[3], 0);
        let b = noise([at.z - drift[3], at.x - drift[2]].map(|v| v / sky[2]), sky[3] + 0.5, 1);
        let ramp = |lo: f32, hi: f32, v: f32| {
            let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let low = 0.74 - 0.62 * sky[0] - 0.25 * sky[0].powi(6);
        let over = ramp(low, low + 0.24, a * 0.6 + b * 0.4) * (sky[0] * 8.0).min(1.0);
        1.0 - shade[1] * ramp(0.0, 0.7, over)
    }

    /// Whether it has changed what surfaces look like: wet, or under snow.
    pub fn lies(&self) -> bool {
        self.w.wet > 0.0 || self.w.lying > 0.0
    }

    /// How much of the sun is left, over all of the ground.
    pub fn sun_left(&self) -> f32 {
        1.0 - 0.9 * self.overcast
    }
}

/// Field `c` of the noise clouds are made of, read between its texels as the GPU does.
fn noise(at: [f32; 2], z: f32, c: usize) -> f32 {
    let (n, texels) = (crate::renderer::VEIN_NOISE_SIZE as i32, crate::renderer::vein_texels());
    let q = Vec3::new(at[0], at[1], z) * n as f32 - 0.5;
    let (low, f) = (q.floor(), q - q.floor());
    let mut out = 0.0;
    for k in 0..8 {
        let o = Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2 & 1) as f32);
        let [x, y, z] = (low + o).to_array().map(|v| (v as i32).rem_euclid(n));
        let weight = (o * f + (1.0 - o) * (1.0 - f)).element_product();
        out += weight * texels[((z * n + y) * n + x) as usize * 4 + c] as f32 / 255.0;
    }
    out
}

/// What the frame knows that the weather is drawn from.
pub(crate) struct WeatherView<'a> {
    pub view_proj: Mat4,
    pub eye: Vec3,
    pub forward: Vec3,
    pub size: (u32, u32),
    /// The angle one pixel takes up.
    pub pixel: f32,
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    /// The mean of the sky from above, as it is drawn and as it lights things.
    pub sky: Vec3,
    pub ambient: Vec3,
    pub fog_color: [f32; 3],
    pub shelter: Option<(usize, &'a LampFace)>,
    /// The camera is in water: nothing falls there.
    pub under_water: bool,
}

pub(crate) struct WeatherInputs<'a> {
    pub hdr: (&'a wgpu::Texture, &'a wgpu::TextureView),
    pub depth: &'a wgpu::TextureView,
    pub noise: (&'a wgpu::TextureView, &'a wgpu::Sampler),
    pub roofs: &'a wgpu::TextureView,
}

struct Sized {
    size: (u32, u32),
    /// The walked clouds, at half the frame's size.
    air: wgpu::TextureView,
    /// The frame as it is before the shimmer bends it, made when some does.
    copy: Option<(wgpu::Texture, wgpu::TextureView)>,
}

pub(crate) struct WeatherPass {
    multisampled: bool,
    hdr: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    march: wgpu::RenderPipeline,
    clouds: wgpu::RenderPipeline,
    drops: wgpu::RenderPipeline,
    shimmer: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    puffs: wgpu::TextureView,
    /// Bound where a pass has no picture to read (it may be drawing into it).
    blank: wgpu::TextureView,
    sized: Option<Sized>,
}

impl WeatherPass {
    /// `multisampled`: the scene's depth holds several samples a pixel.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, hdr: wgpu::TextureFormat, multisampled: bool) -> Self {
        let source = format!("{}\n{}", include_str!("shaders/cloud_map.wgsl"), include_str!("shaders/weather.wgsl"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("weather"),
            source: wgpu::ShaderSource::Wgsl(if multisampled {
                source.into()
            } else {
                source.replace("texture_depth_multisampled_2d", "texture_depth_2d").into()
            }),
        });
        use wgpu::{TextureSampleType as T, TextureViewDimension as D};
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let texture = |sample_type, view_dimension, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let (vf, f) = (wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::ShaderStages::FRAGMENT);
        let smooth = T::Float { filterable: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("weather"),
            entries: &[
                entry(
                    0,
                    vf,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, f, texture(T::Depth, D::D2, multisampled)),
                entry(2, f, texture(smooth, D::D3, false)),
                entry(3, f, sampler),
                entry(4, f, texture(smooth, D::D3, false)),
                entry(5, vf, texture(T::Depth, D::D2Array, false)),
                entry(6, f, texture(smooth, D::D2, false)),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weather"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |vs: &str, fs: &str, format, blend, topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState { topology, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: crate::kept::store(device).as_ref(),
            })
        };
        // Its light, over what is left of the picture's; the picture's alpha stays.
        let over = |left| {
            let part = |src_factor, dst_factor| wgpu::BlendComponent {
                src_factor,
                dst_factor,
                operation: wgpu::BlendOperation::Add,
            };
            Some(wgpu::BlendState {
                color: part(wgpu::BlendFactor::One, left),
                alpha: part(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One),
            })
        };
        use wgpu::PrimitiveTopology::{TriangleList, TriangleStrip};
        let (left, rest) = (wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha);
        WeatherPass {
            multisampled,
            hdr,
            march: pipeline("vs_main", "fs_march", hdr, None, TriangleList),
            clouds: pipeline("vs_main", "fs_clouds", hdr, over(left), TriangleList),
            drops: pipeline("vs_drop", "fs_drop", hdr, over(rest), TriangleStrip),
            shimmer: pipeline("vs_main", "fs_shimmer", hdr, None, TriangleList),
            layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("weather"),
                size: std::mem::size_of::<SkyUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            puffs: puffs(device, queue),
            blank: picture(device, hdr, (1, 1), wgpu::TextureUsages::TEXTURE_BINDING).1,
            sized: None,
        }
    }

    pub fn multisampled(&self) -> bool {
        self.multisampled
    }

    /// Lets go of its pictures of the frame: the world has no weather any more.
    pub fn rest(&mut self) {
        self.sized = None;
    }

    /// Takes in this frame's weather. Before any of the passes.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, now: &Now, v: &WeatherView) {
        if self.sized.as_ref().is_none_or(|s| s.size != v.size) {
            let half = (v.size.0.div_ceil(2), v.size.1.div_ceil(2));
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
            self.sized = Some(Sized { size: v.size, air: picture(device, self.hdr, half, usage).1, copy: None });
        }
        let (w, c) = (&now.w, &now.w.now);
        if let Some(s) = self.sized.as_mut().filter(|_| c.heat <= 0.0) {
            s.copy = None;
        }
        let sun = Vec3::from_slice(&v.sun_color) * v.sun_dir[3];
        let up = -v.sun_dir[1];
        let (clouds, drift) = now.map();
        let blown = DVec3::new(w.drift[0], 0.0, w.drift[1]);
        // A little ahead of the eye, where most of the box can be seen.
        let middle = v.eye + v.forward * Vec3::new(6.0, 3.0, 6.0);
        // How far through the box each has come, whatever way the box went.
        let through = |falls: f64, carried: f64| {
            let way = blown * carried - DVec3::Y * (falls * w.clock);
            ((way - middle.as_dvec3()) / FALL_BOX).rem_euclid(DVec3::ONE).as_vec3()
        };
        let wind = Vec3::new(now.wind[0], 0.0, now.wind[1]);
        let (rain, snow) = if v.under_water { (0.0, 0.0) } else { (c.rain, c.snow) };
        let lit = now.grey(v.ambient, sun, up) + sun * now.sun_left() * 0.12;
        let strike_seed = (w.strike[0] * 0.013 + w.strike[1] * 0.007).rem_euclid(1.0);
        let haze = now.grey(v.sky, sun, up) - Vec3::new(0.6, 0.7, 0.95) * w.flash * 0.7;
        let boiled = (w.clock * 1.5 / clouds[1] as f64).rem_euclid(1.0) as f32;
        let u = SkyUniform {
            inv_view_proj: v.view_proj.inverse().to_cols_array_2d(),
            view_proj: v.view_proj.to_cols_array_2d(),
            shelter: v.shelter.map_or(Mat4::IDENTITY, |(_, f)| f.view_proj).to_cols_array_2d(),
            eye: v.eye.extend(v.shelter.map_or(0.0, |(i, _)| (i + 1) as f32)).into(),
            sun_dir: v.sun_dir,
            sun_color: sun.extend(0.0).into(),
            skylight: v.sky.extend(now.overcast).into(),
            haze: haze.max(Vec3::ZERO).extend(w.flash).into(),
            fog: [v.fog_color[0], v.fog_color[1], v.fog_color[2], now.fog],
            fog_layer: [
                if now.fog_thins > 0.0 { now.fog_thins } else { FOG_DEPTH },
                (now.fog_thins > 0.0) as u8 as f32,
                boiled,
                0.0,
            ],
            layer: [w.cloud_base, w.cloud_depth, w.cloud_density.max(0.0), c.rain],
            clouds,
            drift,
            // (Nearer than this nothing stands in the clouds, unless the camera is in them.)
            strike: [
                w.strike[0],
                w.strike[1],
                strike_seed,
                if c.clouds > 0.0 { (w.cloud_base - v.eye.y).max(0.0) } else { f32::MAX },
            ],
            middle: middle.extend(now.clock()).into(),
            rain: through(RAIN_FALLS, 1.0).extend((MOST_RAIN * rain).round()).into(),
            rain_way: ((wind - Vec3::Y * RAIN_FALLS as f32) * STREAK_SECONDS).extend(0.35 + 0.25 * c.rain).into(),
            snow: through(SNOW_FALLS, 0.6).extend((MOST_SNOW * snow).round()).into(),
            falls_lit: lit.extend(0.0).into(),
            size: [v.size.0 as f32, v.size.1 as f32, v.pixel, if v.under_water { 0.0 } else { c.heat }],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    fn bind(&self, device: &wgpu::Device, i: &WeatherInputs, picture: &wgpu::TextureView) -> wgpu::BindGroup {
        let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let sampler = |binding, s| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Sampler(s) };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("weather"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                view(1, i.depth),
                view(2, i.noise.0),
                sampler(3, i.noise.1),
                view(4, &self.puffs),
                view(5, i.roofs),
                view(6, picture),
            ],
        })
    }

    /// Draws the clouds, the lightning and the fog over the sky.
    pub fn sky(
        &self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        now: &Now,
        i: &WeatherInputs,
        timer: &GpuTimer,
    ) {
        let Some(s) = self.sized.as_ref().filter(|_| now.clouded()) else { return };
        {
            // (With no clouds all of it is clear, which the empty picture says too.)
            let mut pass = begin(enc, &s.air, wgpu::LoadOp::Clear(wgpu::Color::BLACK), timer);
            if now.w.now.clouds > 0.0 {
                pass.set_pipeline(&self.march);
                pass.set_bind_group(0, &self.bind(device, i, &self.blank), &[]);
                pass.draw(0..3, 0..1);
            }
        }
        let mut pass = begin(enc, i.hdr.1, wgpu::LoadOp::Load, timer);
        pass.set_pipeline(&self.clouds);
        pass.set_bind_group(0, &self.bind(device, i, &s.air), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Draws what falls between the camera and the scene, and then bends the picture where the air
    /// is hot.
    pub fn air(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        now: &Now,
        i: &WeatherInputs,
        under_water: bool,
        timer: &GpuTimer,
    ) {
        if under_water {
            return;
        }
        let c = &now.w.now;
        let many = (MOST_RAIN * c.rain).round() as u32 + (MOST_SNOW * c.snow).round() as u32;
        if many > 0 {
            let mut pass = begin(enc, i.hdr.1, wgpu::LoadOp::Load, timer);
            pass.set_pipeline(&self.drops);
            pass.set_bind_group(0, &self.bind(device, i, &self.blank), &[]);
            pass.draw(0..4, 0..many);
        }
        if c.heat <= 0.0 {
            return;
        }
        let Some(s) = &mut self.sized else { return };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let (texture, _) = s.copy.get_or_insert_with(|| picture(device, self.hdr, s.size, usage));
        enc.copy_texture_to_texture(
            i.hdr.0.as_image_copy(),
            texture.as_image_copy(),
            wgpu::Extent3d { width: s.size.0, height: s.size.1, depth_or_array_layers: 1 },
        );
        let copy = &self.sized.as_ref().unwrap().copy.as_ref().unwrap().1;
        let mut pass = begin(enc, i.hdr.1, wgpu::LoadOp::Load, timer);
        pass.set_pipeline(&self.shimmer);
        pass.set_bind_group(0, &self.bind(device, i, copy), &[]);
        pass.draw(0..3, 0..1);
    }
}

fn begin<'a>(
    enc: &'a mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    timer: &GpuTimer,
) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("weather"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: timer.pass("weather"),
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn picture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    size: (u32, u32),
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("weather"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// Round billows that fill space and repeat: 1 in the middle of each, falling to 0 between them
/// (Worley's noise, upside down).
fn puffs(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let n = PUFFS;
    let at = |c: [i32; 3]| -> [f32; 3] {
        let [x, y, z] = c.map(|v| v.rem_euclid(PUFF_CELLS) as u32);
        // (Apart from 0, which would stay 0.)
        let mut h =
            0x51ED_270B ^ x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA6B) ^ z.wrapping_mul(0xC2B2_AE35);
        [0, 1, 2].map(|_| {
            h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D).wrapping_add(0x27D4_EB2F);
            h ^= h >> 12;
            (h >> 8) as f32 / 16_777_216.0
        })
    };
    let points: Vec<[f32; 3]> = (0..PUFF_CELLS.pow(3))
        .map(|i| at([i % PUFF_CELLS, i / PUFF_CELLS % PUFF_CELLS, i / PUFF_CELLS.pow(2)]))
        .collect();
    let mut texels = Vec::with_capacity((n * n * n) as usize);
    for i in 0..n * n * n {
        let p = [i % n, i / n % n, i / (n * n)].map(|c| (c as f32 + 0.5) / n as f32 * PUFF_CELLS as f32);
        let cell = p.map(|c| c as i32);
        let mut nearest = 9.0f32;
        for k in 0..27 {
            let c = [cell[0] + k % 3 - 1, cell[1] + k / 3 % 3 - 1, cell[2] + k / 9 - 1];
            let [x, y, z] = c.map(|v| v.rem_euclid(PUFF_CELLS));
            let own = points[(x + (y + z * PUFF_CELLS) * PUFF_CELLS) as usize];
            nearest = nearest.min((0..3).map(|a| (c[a] as f32 + own[a] - p[a]).powi(2)).sum());
        }
        texels.push(((1.0 - nearest.sqrt()).clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let size = wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud billows"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n), rows_per_image: Some(n) },
        size,
    );
    texture.create_view(&Default::default())
}
