//! Skies that are pictures rather than a few colours: the atmosphere worked out for where the sun
//! stands ([`velay_core::Atmosphere`]), or a photographed panorama ([`velay_core::Hdri`]). One
//! picture is the backdrop, the reflections (ibl.rs) and, as spherical harmonics, the ambient light.

use crate::ibl::SkyColors;
use anyhow::{Context, Result};
use glam::Vec3;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use velay_core::{Air, Atmosphere, Environment, Hdri};

/// The atmosphere's picture. It holds more of the sky near the horizon (`warped`), where the
/// colours change fastest, so it can be small.
const AIR_SIZE: (usize, usize) = (96, 48);
/// The size a panorama is read at for light (its backdrop keeps its own).
const LIGHT_SIZE: (usize, usize) = (512, 256);
/// The colour the eye gives moonlight.
const MOONLIGHT: Vec3 = Vec3::new(0.78, 0.88, 1.0);
/// The widest backdrop kept.
const MAX_WIDTH: u32 = 8192;
/// The most memory reading a panorama may take: one 16384 wide, which is then made smaller, needs
/// 1.6 GB.
const DECODE_BYTES: u64 = 4 << 30;
/// The most light a texel holds, short of what a half float can.
const BRIGHTEST: f32 = 65000.0;

/// A sky as a panorama: left to right a full turn, top to bottom from overhead to underfoot.
pub(crate) struct SkyImage {
    w: usize,
    h: usize,
    texels: Vec<Vec3>,
    /// Copies of it, each half the last one's size, to read a wide lobe's samples from without
    /// a small bright sun coming out as specks.
    smaller: Vec<(usize, usize, Vec<Vec3>)>,
    /// Rows spaced by the square root of the elevation, not evenly.
    pub warped: bool,
    /// Where its left edge's opposite lies, in turns about the vertical.
    pub turn: f32,
    /// The light on a surface facing each way, over pi: spherical harmonics up to the second
    /// order, their constants worked in (`sh_light` in scene.wgsl).
    pub sh: [Vec3; 9],
    /// The mean light from above the horizon.
    pub above: Vec3,
}

/// The row (0 to 1 from the top) an elevation is on.
fn row_of(up: f32, warped: bool) -> f32 {
    let e = up.clamp(-1.0, 1.0).asin() / FRAC_PI_2;
    if warped { 0.5 - 0.5 * e.signum() * e.abs().sqrt() } else { 0.5 - 0.5 * e }
}

/// The direction through a point of the panorama, before it is turned.
fn dir_of(u: f32, v: f32, warped: bool) -> Vec3 {
    let s = 1.0 - 2.0 * v;
    let e = (if warped { s.signum() * s * s } else { s }) * FRAC_PI_2;
    let a = (u - 0.5) * TAU;
    Vec3::new(a.sin() * e.cos(), e.sin(), -a.cos() * e.cos())
}

impl SkyImage {
    fn new(w: usize, h: usize, texels: Vec<Vec3>, warped: bool, turn: f32) -> SkyImage {
        let mut sky =
            SkyImage { w, h, texels, smaller: Vec::new(), warped, turn, sh: [Vec3::ZERO; 9], above: Vec3::ZERO };
        let (mut sw, mut sh) = (w, h);
        while sh > 8 {
            let from = sky.smaller.last().map_or(&sky.texels, |s| &s.2);
            let (nw, nh) = (sw / 2, sh / 2);
            let half = (0..nw * nh)
                .map(|i| {
                    let (x, y) = (i % nw * 2, i / nw * 2);
                    (from[y * sw + x] + from[y * sw + x + 1] + from[(y + 1) * sw + x] + from[(y + 1) * sw + x + 1])
                        * 0.25
                })
                .collect();
            sky.smaller.push((nw, nh, half));
            (sw, sh) = (nw, nh);
        }
        let mut sum = [Vec3::ZERO; 9];
        let (mut above, mut above_w, mut whole) = (Vec3::ZERO, 0.0, 0.0);
        for y in 0..h {
            // The solid angle of a texel on this row.
            let edge = |k: usize| dir_of(0.5, k as f32 / h as f32, warped).y;
            let share = (edge(y) - edge(y + 1)) * TAU / w as f32;
            for x in 0..w {
                let d = dir_of((x as f32 + 0.5) / w as f32 + turn, (y as f32 + 0.5) / h as f32, warped);
                let c = sky.texels[y * w + x] * share;
                whole += share;
                if d.y > 0.0 {
                    above += c;
                    above_w += share;
                }
                let basis = [
                    0.282_095,
                    0.488_603 * d.y,
                    0.488_603 * d.z,
                    0.488_603 * d.x,
                    1.092_548 * d.x * d.y,
                    1.092_548 * d.y * d.z,
                    0.315_392 * (3.0 * d.z * d.z - 1.0),
                    1.092_548 * d.x * d.z,
                    0.546_274 * (d.x * d.x - d.y * d.y),
                ];
                for (s, b) in sum.iter_mut().zip(basis) {
                    *s += c * b;
                }
            }
        }
        // The cosine's own harmonics over pi, times the basis's constants again.
        let k = [
            0.282_095,
            0.488_603 * 2.0 / 3.0,
            0.488_603 * 2.0 / 3.0,
            0.488_603 * 2.0 / 3.0,
            1.092_548 * 0.25,
            1.092_548 * 0.25,
            0.315_392 * 0.25,
            1.092_548 * 0.25,
            0.546_274 * 0.25,
        ];
        let full = 4.0 * PI / f32::max(whole, 1e-6);
        sky.sh = std::array::from_fn(|i| sum[i] * k[i] * full);
        sky.above = above / f32::max(above_w, 1e-6);
        sky
    }

    /// The sky's light from direction `d`.
    pub fn at(&self, d: Vec3) -> Vec3 {
        self.read(d, self.w, self.h, &self.texels)
    }

    /// As `at`, averaged over about `share` (a solid angle) around it.
    fn around(&self, d: Vec3, share: f32) -> Vec3 {
        let texel = 4.0 * PI / (self.w * self.h) as f32;
        let level = (0.5 * (share / texel).log2()).round().max(0.0) as usize;
        match self.smaller.get(level.wrapping_sub(1).min(self.smaller.len().wrapping_sub(1))) {
            Some((w, h, t)) if level > 0 => self.read(d, *w, *h, t),
            _ => self.at(d),
        }
    }

    fn read(&self, d: Vec3, w: usize, h: usize, texels: &[Vec3]) -> Vec3 {
        let u = d.x.atan2(-d.z) / TAU + 0.5 - self.turn;
        let v = row_of(d.normalize_or(Vec3::Y).y, self.warped);
        let (x, y) = (u.rem_euclid(1.0) * w as f32 - 0.5, (v * h as f32 - 0.5).max(0.0));
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let t = |i: f32, j: f32| {
            let i = (i as isize).rem_euclid(w as isize) as usize;
            texels[(j as usize).min(h - 1) * w + i]
        };
        let row = |j: f32| t(x0, j).lerp(t(x0 + 1.0, j), fx);
        row(y0).lerp(row(y0 + 1.0), fy)
    }

    /// The atmosphere over ground of colour `ground`, with the sun toward `to_sun` and a moon of
    /// strength `moon` across from it.
    pub fn of_air(a: &Atmosphere, air: &Air, ground: Vec3, to_sun: Vec3, moon: f32) -> SkyImage {
        let (w, h) = AIR_SIZE;
        // Turned so that the sun is in the middle: the two halves are then each other's mirror.
        let turn = to_sun.x.atan2(-to_sun.z) / TAU;
        let sun = {
            let flat = to_sun.x.hypot(to_sun.z);
            Vec3::new(0.0, to_sun.y, -flat)
        };
        let mut texels = vec![Vec3::ZERO; w * h];
        let mut falling = Vec3::ZERO;
        for y in 0..h / 2 {
            let edge = |k: usize| dir_of(0.5, k as f32 / h as f32, true).y;
            let share = (edge(y) - edge(y + 1)) * TAU / w as f32;
            for x in 0..w / 2 {
                let d = dir_of((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32, true);
                let mut c = air.sky(d, sun) * a.sun;
                if moon > 0.0 {
                    c += air.sky(d, -sun) * moon * MOONLIGHT;
                }
                texels[y * w + x] = c;
                texels[y * w + w - 1 - x] = c;
                falling += c * d.y * share * 2.0;
            }
        }
        // The land: lit by the sun and that sky, and lost in the haze toward the horizon.
        let land = ground * (falling + air.sunlight(to_sun) * a.sun * to_sun.y.max(0.0)) / PI;
        for y in h / 2..h {
            for x in 0..w {
                let down = -dir_of(0.5, (y as f32 + 0.5) / h as f32, true).y;
                let horizon = texels[(h / 2 - 1) * w + x];
                texels[y * w + x] = land.lerp(horizon, (-down * 25.0).exp());
            }
        }
        SkyImage::new(w, h, texels, true, turn)
    }

    fn halves(&self) -> Vec<u16> {
        use crate::ibl::f16;
        self.texels.iter().flat_map(|c| [f16(c.x), f16(c.y), f16(c.z), f16(1.0)]).collect()
    }
}

/// A sky of any kind, to be asked what comes from a direction.
#[derive(Clone)]
pub(crate) enum Sky {
    Colors(SkyColors),
    Image(Arc<SkyImage>),
}

impl Sky {
    pub fn at(&self, d: Vec3) -> Vec3 {
        match self {
            Sky::Colors(c) => c.at(d),
            Sky::Image(i) => i.at(d),
        }
    }

    /// The mean of what comes from a solid angle `share` around `d`.
    pub fn around(&self, d: Vec3, share: f32) -> Vec3 {
        match self {
            Sky::Colors(c) => c.at(d),
            Sky::Image(i) => i.around(d, share),
        }
    }

    /// The sky of `env`, with the world's light coming from `sun` (and how strong a moon is across
    /// from it): for work off the GPU.
    pub fn of(env: &Environment, sun: Option<(Vec3, f32)>, root: Option<&Path>) -> Result<Sky> {
        if let Some(h) = env.hdri.as_ref().filter(|h| !h.asset.is_empty()) {
            let light = read_hdri(&velay_assets::resolve(root, &h.asset), &h.asset)?.1;
            return Ok(Sky::Image(Arc::new(light.sky(h))));
        }
        if let Some(a) = &env.atmosphere {
            let to_sun = sun_toward(a, sun);
            return Ok(Sky::Image(Arc::new(SkyImage::of_air(
                a,
                &Air::new(a),
                env.ground.into(),
                to_sun,
                sun.map_or(0.0, |s| s.1),
            ))));
        }
        Ok(Sky::Colors(SkyColors::of(env)))
    }
}

/// Toward the sun of an atmosphere: where it says, or else where the world's light comes from.
fn sun_toward(a: &Atmosphere, light: Option<(Vec3, f32)>) -> Vec3 {
    match (a.sun_dir, light) {
        (Some(d), _) => Vec3::from_array(d).normalize_or(Vec3::Y),
        (None, Some((l, _))) => l.normalize_or(Vec3::Y),
        // No sun at all: an evening an hour after it has set.
        (None, None) => Vec3::new(0.0, -0.2, -1.0).normalize(),
    }
}

/// A panorama made small, to light by: as it was photographed, not yet turned or made brighter.
struct Panorama {
    w: usize,
    h: usize,
    texels: Vec<Vec3>,
}

impl Panorama {
    /// The sky it is at `h`'s turn and intensity.
    fn sky(&self, h: &Hdri) -> SkyImage {
        let k = h.intensity.max(0.0);
        let texels = self.texels.iter().map(|c| (*c * k).min(Vec3::splat(BRIGHTEST))).collect();
        SkyImage::new(self.w, self.h, texels, false, h.turn_deg / 360.0)
    }
}

/// The picture made smaller, each texel the mean of those it stands for. (`image`'s own thumbnail
/// rounds as whole numbers do, by adding a half: a black night sky lit everything grey.)
fn smaller(img: &image::Rgb32FImage, w: u32, h: u32) -> image::Rgb32FImage {
    let (from_w, from_h) = img.dimensions();
    if (w, h) == (from_w, from_h) {
        return img.clone();
    }
    let span = |i: u32, n: u32, of: u32| {
        let a = (i as u64 * of as u64 / n as u64) as u32;
        let b = ((i as u64 + 1) * of as u64 / n as u64) as u32;
        a..b.max(a + 1).min(of)
    };
    image::Rgb32FImage::from_fn(w, h, |x, y| {
        let (across, down) = (span(x, w, from_w), span(y, h, from_h));
        let n = (across.len() * down.len()) as f32;
        let sum = down
            .flat_map(|y| across.clone().map(move |x| (x, y)))
            .fold(Vec3::ZERO, |sum, (x, y)| sum + Vec3::from_array(img.get_pixel(x, y).0));
        image::Rgb((sum / n).to_array())
    })
}

/// Reads a panorama (`name` is what the world calls it): the picture for the backdrop, linear, and
/// the smaller one to light by.
fn read_hdri(path: &Path, name: &str) -> Result<(image::Rgb32FImage, Panorama)> {
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {name}"))?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(DECODE_BYTES);
    reader.limits(limits);
    let mut img = (reader.decode())
        .with_context(|| format!("cannot decode {name} (hdri.asset takes a .hdr panorama)"))?
        .into_rgb32f();
    if img.width() > MAX_WIDTH {
        let height = (img.height() as u64 * MAX_WIDTH as u64 / img.width() as u64) as u32;
        img = smaller(&img, MAX_WIDTH, height.max(1));
    }
    for p in img.pixels_mut() {
        p.0 = p.0.map(|c| if c.is_finite() { c.clamp(0.0, BRIGHTEST) } else { 0.0 });
    }
    let (w, hh) = (LIGHT_SIZE.0.min(img.width() as usize), LIGHT_SIZE.1.min(img.height() as usize));
    let small = smaller(&img, w as u32, hh as u32);
    let texels = small.pixels().map(|p| Vec3::from_array(p.0)).collect();
    Ok((img, Panorama { w, h: hh, texels }))
}

/// What the sky on the GPU was made from.
#[derive(PartialEq)]
enum Key {
    Air([i32; 11]),
    /// A photograph, by its turn and intensity.
    Photo([u32; 2]),
}

/// The photographed sky last asked for, read once.
struct Photo {
    path: PathBuf,
    stamp: Option<SystemTime>,
    /// What to light by, or why the file can't be used.
    read: Result<Arc<Panorama>, String>,
}

/// A sky worked out, with its reflections (`EnvCube`).
#[derive(Clone)]
pub(crate) struct Made {
    pub image: Arc<SkyImage>,
    pub cube: Arc<crate::ibl::Levels>,
}

impl Made {
    fn new(image: SkyImage) -> Made {
        let image = Arc::new(image);
        let size = if image.warped { crate::ibl::SIZE } else { crate::ibl::PHOTO_SIZE };
        let cube = Arc::new(crate::ibl::bake(&Sky::Image(image.clone()), size));
        Made { image, cube }
    }
}

/// The GPU's side: the backdrop's texture, made again when the sky changes.
pub(crate) struct SkyMap {
    texture: Option<(wgpu::Texture, (u32, u32))>,
    sampler: wgpu::Sampler,
    pub group: wgpu::BindGroup,
    key: Option<Key>,
    made: Option<Made>,
    /// A sky being worked out on another thread, while the last one is still shown.
    coming: Option<std::sync::mpsc::Receiver<Made>>,
    air: Option<(Atmosphere, Arc<Air>)>,
    /// While it can be used, the backdrop's texture holds it.
    photo: Option<Photo>,
    pub error: Option<String>,
    /// Goes up with every new sky.
    pub epoch: u32,
}

impl SkyMap {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> SkyMap {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky"),
            address_mode_u: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blank = texture(device, 1, 1);
        let group = group(device, layout, &blank, &sampler);
        SkyMap {
            texture: None,
            sampler,
            group,
            key: None,
            made: None,
            coming: None,
            air: None,
            photo: None,
            error: None,
            epoch: 0,
        }
    }

    /// The air of `a`, kept worked out for the sky and for the sunlight through it.
    pub fn air(&mut self, a: &Atmosphere) -> &Arc<Air> {
        let same = |o: &Atmosphere| (o.haze, o.air, o.altitude) == (a.haze, a.air, a.altitude);
        if !self.air.as_ref().is_some_and(|(o, _)| same(o)) {
            self.air = Some((*a, Arc::new(Air::new(a))));
        }
        &self.air.as_ref().unwrap().1
    }

    /// Makes the sky `env` asks for, unless it is the one in place, and returns it. `None`: a sky
    /// of plain colours.
    ///
    /// A new sky takes some milliseconds to work out, and a passing day wants one every fraction of
    /// a degree. Where frames are being watched (not `now`), it is worked out on another thread
    /// and the sky before it, a hair different, stays until it is there.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        env: &Environment,
        sun: Option<(Vec3, f32)>,
        root: Option<&Path>,
        now: bool,
    ) -> Option<Made> {
        self.error = None;
        if let Some(h) = env.hdri.as_ref().filter(|h| !h.asset.is_empty()) {
            let path = velay_assets::resolve(root, &h.asset);
            let stamp = velay_assets::file_stamp(&path);
            if self.photo.as_ref().is_none_or(|p| p.path != path || p.stamp != stamp) {
                let read = read_hdri(&path, &h.asset).map_err(|e| format!("hdri: {e:#}")).map(|(img, light)| {
                    let halves: Vec<u16> =
                        img.pixels().flat_map(|p| [p.0[0], p.0[1], p.0[2], 1.0]).map(crate::ibl::f16).collect();
                    self.upload(device, queue, layout, img.dimensions(), &halves);
                    (self.key, self.coming) = (None, None);
                    Arc::new(light)
                });
                self.photo = Some(Photo { path, stamp, read });
            }
            match &self.photo.as_ref().unwrap().read {
                Ok(light) => {
                    // The backdrop turns and dims with the frame (`Frame::sky_image`); its light and
                    // reflections are worked out again, as a passing day's are.
                    let key = Key::Photo([h.turn_deg.to_bits(), h.intensity.to_bits()]);
                    if self.key.as_ref() != Some(&key) || self.made.is_none() {
                        let first = !matches!(self.key, Some(Key::Photo(_))) || self.made.is_none();
                        let (light, h) = (light.clone(), h.clone());
                        self.work_out(key, now || first, move || Made::new(light.sky(&h)));
                    }
                    if let Some(made) = self.arrived(now) {
                        self.made = Some(made);
                        self.epoch += 1;
                    }
                    return self.made.clone();
                }
                Err(e) => self.error = Some(e.clone()),
            }
        }
        let a = env.atmosphere.as_ref()?;
        let to_sun = sun_toward(a, sun);
        let moon = sun.map_or(0.0, |s| s.1);
        // A sun that has moved less than a fifth of a degree leaves the sky as it is.
        let fine = |v: f32| (v * 300.0).round() as i32;
        let bits = |v: f32| v.to_bits() as i32;
        let [r, g, b] = env.ground.map(bits);
        let key = Key::Air([
            fine(to_sun.x),
            fine(to_sun.y),
            fine(to_sun.z),
            bits(a.sun),
            bits(a.haze),
            bits(a.air),
            bits(a.altitude),
            r,
            g,
            b,
            bits((moon * 200.0).round()),
        ]);
        if self.key.as_ref() != Some(&key) || self.made.is_none() {
            // Something else about the sky than the sun's place: shown at once.
            let turned_only = match (&self.key, &key) {
                (Some(Key::Air(old)), Key::Air(new)) => old[3..10] == new[3..10],
                _ => false,
            };
            let (a, air, ground) = (*a, self.air(a).clone(), Vec3::from(env.ground));
            let make = move || Made::new(SkyImage::of_air(&a, &air, ground, to_sun, moon));
            self.work_out(key, now || !turned_only, make);
        }
        if let Some(made) = self.arrived(now) {
            self.show(device, queue, layout, made);
        }
        self.made.clone()
    }

    /// Works out the sky of `key`: at once, or on another thread, one at a time.
    fn work_out(&mut self, key: Key, at_once: bool, make: impl FnOnce() -> Made + Send + 'static) {
        let at_once = at_once || cfg!(target_arch = "wasm32");
        if !at_once && self.coming.is_some() {
            return;
        }
        self.key = Some(key);
        let (send, coming) = std::sync::mpsc::channel();
        self.coming = Some(coming);
        if at_once {
            drop(send.send(make()));
        } else {
            std::thread::spawn(move || drop(send.send(make())));
        }
    }

    /// The sky being worked out, once it is there; with `now`, waited for.
    fn arrived(&mut self, now: bool) -> Option<Made> {
        let coming = self.coming.as_ref()?;
        let made = if now { coming.recv().ok() } else { coming.try_recv().ok() }?;
        self.coming = None;
        Some(made)
    }

    /// Shows a sky of the atmosphere's, whose picture takes the backdrop's texture.
    fn show(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, made: Made) {
        if self.photo.as_ref().is_some_and(|p| p.read.is_ok()) {
            self.photo = None;
        }
        let i = &made.image;
        self.upload(device, queue, layout, (i.w as u32, i.h as u32), &i.halves());
        self.made = Some(made);
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        (w, h): (u32, u32),
        halves: &[u16],
    ) {
        if self.texture.as_ref().is_none_or(|t| t.1 != (w, h)) {
            let t = texture(device, w, h);
            self.group = group(device, layout, &t, &self.sampler);
            self.texture = Some((t, (w, h)));
        }
        queue.write_texture(
            self.texture.as_ref().unwrap().0.as_image_copy(),
            bytemuck::cast_slice(halves),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.epoch += 1;
    }
}

fn texture(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sky"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&texture.create_view(&Default::default())),
            },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(sky: &SkyImage, n: Vec3) -> Vec3 {
        let s = &sky.sh;
        s[0] + s[1] * n.y
            + s[2] * n.z
            + s[3] * n.x
            + s[4] * n.x * n.y
            + s[5] * n.y * n.z
            + s[6] * (3.0 * n.z * n.z - 1.0)
            + s[7] * n.x * n.z
            + s[8] * (n.x * n.x - n.y * n.y)
    }

    #[test]
    fn harmonics_give_back_the_light_of_simple_skies() {
        // Even light from everywhere lights every way alike.
        for warped in [false, true] {
            let even = SkyImage::new(64, 32, vec![Vec3::splat(0.5); 64 * 32], warped, 0.0);
            for n in [Vec3::X, Vec3::Y, Vec3::NEG_Z] {
                assert!((lit(&even, n) - 0.5).abs().max_element() < 0.01, "{}", lit(&even, n));
            }
        }
        // Light from above only: all of it on the ground, half on a wall, none on a ceiling.
        let half = |i: usize| if i < 64 * 16 { Vec3::ONE } else { Vec3::ZERO };
        let above = SkyImage::new(64, 32, (0..64 * 32).map(half).collect(), false, 0.0);
        assert!((lit(&above, Vec3::Y).x - 1.0).abs() < 0.07);
        assert!((lit(&above, Vec3::X).x - 0.5).abs() < 0.07);
        assert!(lit(&above, Vec3::NEG_Y).x.abs() < 0.07);
    }

    #[test]
    fn a_panorama_made_smaller_keeps_its_light_and_its_dark() {
        // A lamp of 8 in one texel of a black sky.
        let img = image::Rgb32FImage::from_fn(8, 4, |x, y| image::Rgb([if (x, y) == (2, 1) { 8.0 } else { 0.0 }; 3]));
        let small = smaller(&img, 4, 2);
        assert_eq!(small.get_pixel(1, 0).0, [2.0; 3]);
        assert_eq!(small.pixels().filter(|p| p.0 == [0.0; 3]).count(), 7);
        // Sizes that don't divide still use every texel.
        assert!(smaller(&img, 3, 3).pixels().any(|p| p.0[0] > 1.0));
    }

    #[test]
    fn a_direction_finds_its_own_texel_whichever_way_the_sky_is_turned() {
        for (warped, turn) in [(false, 0.0), (true, 0.0), (false, 0.3), (true, -0.4)] {
            let (w, h) = (64, 32);
            let texels = (0..w * h).map(|i| Vec3::new((i % w) as f32, (i / w) as f32, 0.0)).collect();
            let sky = SkyImage::new(w, h, texels, warped, turn);
            for (x, y) in [(5, 9), (40, 20), (62, 3)] {
                let d = dir_of((x as f32 + 0.5) / 64.0 + turn, (y as f32 + 0.5) / 32.0, warped);
                let got = sky.at(d);
                assert!((got - Vec3::new(x as f32, y as f32, 0.0)).length() < 0.02, "{got} for {x},{y}");
            }
        }
    }

    #[test]
    fn the_air_is_brightest_toward_the_sun() {
        let a = Atmosphere::default();
        let to_sun = Vec3::new(0.8, 0.3, 0.4).normalize();
        let sky = SkyImage::of_air(&a, &Air::new(&a), Vec3::splat(0.2), to_sun, 0.0);
        let away = Vec3::new(-to_sun.x, to_sun.y, -to_sun.z);
        assert!(sky.at(to_sun).x > 3.0 * sky.at(away).x);
        assert!(sky.above.z > sky.above.x, "a day's sky is blue: {}", sky.above);
    }
}
