//! What a frame's film and lens need beyond the plain post chain ([`velay_core::Film`]): the
//! exposure kept from frame to frame, the flares' textures and the colour table.

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use velay_core::{Film, ToneCurve};
use web_time::{Duration, Instant};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The flares are worked out at this share of the frame's size.
const FLARE_SHARE: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilmUniform {
    tone: f32,
    lut_amount: f32,
    lut_size: f32,
    grain: f32,
    sharpen: f32,
    fringe: f32,
    distortion: f32,
    seed: f32,
    flare: f32,
    streak: f32,
    flare_from: f32,
    adapts: f32,
    streak_color: [f32; 4],
    meter: [f32; 4],
    more: [f32; 4],
}

/// When and how a frame is shown, which its film moves by.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FilmClock {
    /// The world's clock, in seconds.
    pub elapsed: f64,
    /// A capture: nobody watched the frames before, so a clock that stands still adapts at once.
    pub capture: bool,
    /// Drawn for an eye in a headset: no lens faults.
    pub headset: bool,
    /// Another part of a captured picture whose first part was metered (`Environment::temporal`).
    pub later_part: bool,
    /// The second eye of a frame, which takes the first one's exposure.
    pub second_eye: bool,
    /// The camera's own exposure (`Cine::exposure`), which the meter sees through.
    pub camera: f32,
}

struct Lut {
    path: PathBuf,
    stamp: Option<SystemTime>,
    size: u32,
    error: Option<String>,
}

pub(crate) struct FilmFx {
    pub layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    /// As `uniform`, for the streaks' second, longer pass.
    longer: wgpu::Buffer,
    /// One texel: the exposure's multiplier as a power of two.
    metered: wgpu::TextureView,
    /// The world clock it was last metered at.
    metered_at: Option<f64>,
    /// When that clock was last seen to move, by the wall's.
    moved: Instant,
    flares: Option<([wgpu::TextureView; 4], (u32, u32))>,
    /// A texel of nothing, to bind where a frame has no flares.
    none: wgpu::TextureView,
    /// The picture's broad light, for exposing each part of it for itself.
    broad: Option<([wgpu::TextureView; 2], (u32, u32))>,
    lut: wgpu::TextureView,
    lut_file: Option<Lut>,
    /// The whole set, and one whose own targets are left out, for the passes that write them.
    pub full: Option<wgpu::BindGroup>,
    pub inner: [wgpu::BindGroup; 2],
}

/// What a frame's film came to, for the post chain to record.
pub(crate) struct FilmFrame {
    pub meters: bool,
    pub flares: bool,
    pub streaks: bool,
    /// Each part of the picture is exposed for itself.
    pub local: bool,
    /// The flares' textures, or the broad light's, are other ones than the last frame's.
    pub remade: bool,
}

/// A world whose clock has stood this long isn't between two ticks: it is paused, or being built.
const STANDING: Duration = Duration::from_millis(250);

/// How far a frame's exposure goes toward what the meter wants (0 not at all, 1 all the way),
/// `passed` world seconds after the last one, in a world whose clock has stood for `stood`.
fn adapt(passed: Option<f64>, capture: bool, stood: Duration, speed: f32) -> f32 {
    match passed {
        // Between two ticks of the world: as it was. One that stands still has no time to adapt
        // in, so what changes in it (an edit, the camera) is exposed for at once.
        Some(0.0) if !capture && stood < STANDING => 0.0,
        Some(dt) if dt > 0.0 && dt < 2.0 => 1.0 - (-(dt as f32) * speed.max(0.0)).exp(),
        _ => 1.0,
    }
}

/// A tone curve as film.wgsl and splat.wgsl number them.
pub(crate) fn tone_number(tone: ToneCurve) -> f32 {
    match tone {
        ToneCurve::Neutral => 0.0,
        ToneCurve::Aces => 1.0,
        ToneCurve::Agx => 2.0,
        ToneCurve::Filmic => 3.0,
        ToneCurve::Linear => 4.0,
    }
}

fn target(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn lut_texture(device: &wgpu::Device, queue: &wgpu::Queue, size: u32, texels: &[[f32; 3]]) -> wgpu::TextureView {
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: size };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("colour table"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let half: Vec<u16> = texels.iter().flat_map(|c| [c[0], c[1], c[2], 1.0]).map(crate::ibl::f16).collect();
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&half),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 8), rows_per_image: Some(size) },
        extent,
    );
    texture.create_view(&Default::default())
}

impl FilmFx {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> FilmFx {
        let tex = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("film"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(1, wgpu::TextureViewDimension::D2),
                tex(2, wgpu::TextureViewDimension::D2),
                tex(3, wgpu::TextureViewDimension::D3),
                tex(4, wgpu::TextureViewDimension::D2),
            ],
        });
        let buffer = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("film"),
                size: std::mem::size_of::<FilmUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (uniform, longer) = (buffer(), buffer());
        let none = target(device, "no flares", 1, 1);
        let lut = lut_texture(device, queue, 1, &[[0.0; 3]]);
        let inner = [&uniform, &longer].map(|u| bind(device, &layout, u, [&none, &none, &none], &lut));
        FilmFx {
            uniform,
            longer,
            metered: target(device, "exposure", 1, 1),
            metered_at: None,
            moved: Instant::now(),
            flares: None,
            none,
            broad: None,
            lut,
            lut_file: None,
            full: None,
            inner,
            layout,
        }
    }

    pub fn metered(&self) -> &wgpu::TextureView {
        &self.metered
    }

    /// The flares' textures: the bright spots, two for the streaks, and the finished flares.
    pub fn flare_targets(&self) -> Option<&[wgpu::TextureView; 4]> {
        self.flares.as_ref().map(|f| &f.0)
    }

    /// The two textures the picture's broad light is worked out in; it ends in the second.
    pub fn broad_targets(&self) -> Option<&[wgpu::TextureView; 2]> {
        self.broad.as_ref().map(|b| &b.0)
    }

    /// Why the colour table can't be used, if it can't.
    pub fn error(&self) -> Option<String> {
        self.lut_file.as_ref().and_then(|l| l.error.clone())
    }

    /// Whether the last colour table asked for is in place.
    fn load_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, root: Option<&Path>, asset: &str) -> bool {
        let path = velay_assets::resolve(root, asset);
        let stamp = velay_assets::file_stamp(&path);
        if self.lut_file.as_ref().is_none_or(|l| l.path != path || l.stamp != stamp) {
            let read = velay_assets::read(&path).with_context(|| format!("cannot read {asset}")).and_then(|b| {
                parse_cube(&String::from_utf8_lossy(&b)).with_context(|| format!("bad .cube file {asset}"))
            });
            let (size, error) = match read {
                Ok((size, texels)) => {
                    self.lut = lut_texture(device, queue, size, &texels);
                    (size, None)
                }
                Err(e) => (0, Some(format!("film.lut: {e:#}"))),
            };
            self.lut_file = Some(Lut { path, stamp, size, error });
            self.full = None;
        }
        self.lut_file.as_ref().is_some_and(|l| l.size > 0)
    }

    /// Makes ready what `film` asks for in a frame of `size`, and writes its settings.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        root: Option<&Path>,
        film: &Film,
        clock: &FilmClock,
        size: (u32, u32),
    ) -> FilmFrame {
        let has_lut = !film.lut.is_empty() && film.lut_amount > 0.0 && self.load_lut(device, queue, root, &film.lut);
        if film.lut.is_empty() {
            self.lut_file = None;
        }
        let lens = |v: f32| if clock.headset { 0.0 } else { v };
        let (flare, streak) = (lens(film.flare.max(0.0)), lens(film.streak.max(0.0)));
        let flares = flare > 0.0 || streak > 0.0;
        let want = ((size.0 / FLARE_SHARE).max(1), (size.1 / FLARE_SHARE).max(1));
        let mut remade = false;
        if flares && self.flares.as_ref().is_none_or(|f| f.1 != want) {
            let make = |label| target(device, label, want.0, want.1);
            self.flares = Some(([make("bright"), make("streak"), make("streaks"), make("flares")], want));
            self.full = None;
            remade = true;
        } else if !flares && self.flares.take().is_some() {
            self.full = None;
        }
        let local = film.local_exposure.clamp(0.0, 1.0);
        if local > 0.0 && self.broad.as_ref().is_none_or(|b| b.1 != want) {
            let make = |label| target(device, label, want.0, want.1);
            self.broad = Some(([make("broad light"), make("broad light, blurred")], want));
            self.full = None;
            remade = true;
        } else if local <= 0.0 && self.broad.take().is_some() {
            self.full = None;
            remade = true;
        }
        let auto = film.auto_exposure;
        let meters = auto.is_some() && !clock.second_eye && !clock.later_part;
        let mut go = 0.0;
        if let Some(a) = auto.filter(|_| meters) {
            let passed = self.metered_at.map(|t| clock.elapsed - t);
            if passed != Some(0.0) {
                self.moved = Instant::now();
            }
            go = adapt(passed, clock.capture, self.moved.elapsed(), a.speed);
            self.metered_at = Some(clock.elapsed);
        } else if auto.is_none() {
            self.metered_at = None;
        }
        let auto_or = auto.unwrap_or_default();
        let mut u = FilmUniform {
            tone: tone_number(film.tone),
            lut_amount: if has_lut { film.lut_amount.clamp(0.0, 1.0) } else { 0.0 },
            lut_size: self.lut_file.as_ref().map_or(1.0, |l| l.size.max(1) as f32),
            grain: film.grain.clamp(0.0, 1.0),
            sharpen: film.sharpen.clamp(0.0, 1.0),
            fringe: lens(film.fringe.clamp(0.0, 0.1)),
            distortion: lens(film.distortion.clamp(-0.4, 1.0)),
            // A fresh pattern 24 times a second, as film runs.
            seed: ((clock.elapsed * 24.0).floor() % 997.0) as f32,
            flare,
            streak,
            flare_from: film.flare_from.max(1e-3),
            adapts: auto.is_some() as u32 as f32,
            streak_color: [film.streak_color[0], film.streak_color[1], film.streak_color[2], 0.0],
            meter: [auto_or.min, auto_or.max, auto_or.key, go],
            // (The blur reaches a twelfth of the picture's height each way.)
            more: [clock.camera, 1.0, local, want.1 as f32 / 96.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        u.more[1] = 6.0;
        queue.write_buffer(&self.longer, 0, bytemuck::bytes_of(&u));
        if self.full.is_none() {
            let flares = self.flares.as_ref().map_or(&self.none, |f| &f.0[3]);
            let broad = self.broad.as_ref().map_or(&self.none, |b| &b.0[1]);
            self.full = Some(bind(device, &self.layout, &self.uniform, [&self.metered, flares, broad], &self.lut));
        }
        FilmFrame { meters, flares, streaks: streak > 0.0, local: local > 0.0, remade }
    }
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    [metered, flares, broad]: [&wgpu::TextureView; 3],
    lut: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("film"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(metered) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(flares) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(lut) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(broad) },
        ],
    })
}

/// A `.cube` colour table (Adobe's format, version 1.0): its size and its colours, red fastest.
pub(crate) fn parse_cube(text: &str) -> Result<(u32, Vec<[f32; 3]>)> {
    let mut size = 0u32;
    let (mut lo, mut hi) = ([0.0f32; 3], [1.0f32; 3]);
    let mut texels: Vec<[f32; 3]> = Vec::new();
    let three = |rest: &str| -> Result<[f32; 3]> {
        let v: Vec<f32> = rest.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
        v.try_into().map_err(|v: Vec<f32>| anyhow::anyhow!("expected 3 numbers, found {}", v.len()))
    };
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let at = || format!("line {}", n + 1);
        match word {
            "" | "TITLE" => {}
            w if w.starts_with('#') => {}
            "LUT_3D_SIZE" => size = rest.trim().parse().with_context(at)?,
            "LUT_1D_SIZE" => bail!("it is a 1D table; export a 3D one"),
            "DOMAIN_MIN" => lo = three(rest).with_context(at)?,
            "DOMAIN_MAX" => hi = three(rest).with_context(at)?,
            // Programs add keywords of their own.
            w if w.starts_with(|c: char| c.is_ascii_alphabetic()) => {}
            _ => texels.push(three(line).with_context(at)?),
        }
    }
    if !(2..=128).contains(&size) {
        bail!("LUT_3D_SIZE is {size}; expected 2 to 128");
    }
    if texels.len() != (size * size * size) as usize {
        bail!("it has {} colours; a table of size {size} needs {}", texels.len(), size * size * size);
    }
    if lo != [0.0; 3] || hi != [1.0; 3] {
        bail!("its domain is {lo:?} to {hi:?}; only 0 to 1 is supported");
    }
    Ok((size, texels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_eases_with_the_clock_and_keeps_up_with_a_world_that_stands_still() {
        let (tick, long) = (Duration::from_millis(8), Duration::from_secs(3));
        assert_eq!(adapt(None, false, tick, 2.0), 1.0, "the first frame");
        assert_eq!(adapt(Some(0.0), false, tick, 2.0), 0.0, "between two ticks");
        assert_eq!(adapt(Some(0.0), false, long, 2.0), 1.0, "a paused world that is edited");
        assert_eq!(adapt(Some(0.0), true, tick, 2.0), 1.0, "a capture");
        let eased = adapt(Some(1.0 / 60.0), false, tick, 2.0);
        assert!(eased > 0.0 && eased < 0.1, "{eased}");
    }

    #[test]
    fn a_cube_file_is_read_and_a_broken_one_says_why() {
        let mut text = String::from("TITLE \"x\"\n# made by hand\nLUT_3D_SIZE 2\n");
        for i in 0..8 {
            text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2);
        }
        let (size, t) = parse_cube(&text).unwrap();
        assert_eq!((size, t.len(), t[1], t[4]), (2, 8, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        let short = text.lines().take(6).collect::<Vec<_>>().join("\n");
        assert!(parse_cube(&short).unwrap_err().to_string().contains("needs 8"));
        assert!(parse_cube("LUT_1D_SIZE 16").unwrap_err().to_string().contains("3D"));
    }
}
