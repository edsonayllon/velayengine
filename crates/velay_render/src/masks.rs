//! What shapes a light besides its cone: photometric profiles (`Light::profile`, IES files) and
//! pictures it shines through (`Light::cookie`). Each is a layer of one texture array.

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The width and height every mask is kept at.
pub(crate) const SIZE: u32 = 256;
/// The most a frame's lights can use between them.
const MAX_LAYERS: usize = 16;

#[derive(Clone, Debug, PartialEq)]
struct Mask {
    path: PathBuf,
    profile: bool,
    stamp: Option<SystemTime>,
}

pub(crate) struct LightMasks {
    /// What each layer holds, in order. A file that can't be read keeps its place, blank.
    held: Vec<Mask>,
    /// This frame's, as they are asked for.
    wanted: Vec<Mask>,
    layers: Vec<image::RgbaImage>,
    pub view: wgpu::TextureView,
    problems: Vec<String>,
    /// More were asked for than there is room for.
    over: usize,
}

impl LightMasks {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> LightMasks {
        let blank = image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]));
        LightMasks {
            held: Vec::new(),
            wanted: Vec::new(),
            layers: Vec::new(),
            view: upload(device, queue, &[blank]),
            problems: Vec::new(),
            over: 0,
        }
    }

    /// Starts a frame's asking.
    pub fn begin(&mut self) {
        self.wanted.clear();
        self.over = 0;
    }

    /// The layer a light's file will be in, plus one; 0 for no file.
    pub fn ask(&mut self, root: Option<&Path>, asset: &str, profile: bool) -> f32 {
        if asset.is_empty() {
            return 0.0;
        }
        let path = velay_assets::resolve(root, asset);
        let i = match self.wanted.iter().position(|m| m.path == path && m.profile == profile) {
            Some(i) => i,
            None if self.wanted.len() < MAX_LAYERS => {
                let stamp = velay_assets::file_stamp(&path);
                self.wanted.push(Mask { path, profile, stamp });
                self.wanted.len() - 1
            }
            None => {
                self.over += 1;
                return 0.0;
            }
        };
        (i + 1) as f32
    }

    /// Loads what the frame asked for, where that isn't what the texture holds already. True
    /// when the texture is another one.
    pub fn finish(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.held == self.wanted || self.wanted.is_empty() {
            return false;
        }
        let mut problems = Vec::new();
        let layers = (self.wanted.iter())
            .map(|m| {
                if let Some(i) = self.held.iter().position(|h| h == m) {
                    return self.layers[i].clone();
                }
                let read = if m.profile { read_profile(&m.path) } else { read_cookie(&m.path) };
                read.unwrap_or_else(|e| {
                    problems.push(format!("light {}: {e:#}", if m.profile { "profile" } else { "cookie" }));
                    image::RgbaImage::from_pixel(SIZE, SIZE, image::Rgba([255; 4]))
                })
            })
            .collect::<Vec<_>>();
        self.view = upload(device, queue, &layers);
        self.layers = layers;
        self.held = self.wanted.clone();
        self.problems = problems;
        true
    }

    pub fn errors(&self) -> Vec<String> {
        // Those of files no light names any more are over.
        let mut e = if self.wanted.is_empty() { Vec::new() } else { self.problems.clone() };
        if self.over > 0 {
            e.push(format!("{} light profiles and cookies left out: a world can show {MAX_LAYERS}", self.over));
        }
        e
    }
}

fn read_cookie(path: &Path) -> Result<image::RgbaImage> {
    let img = crate::assets::load_image(path)?;
    Ok(image::imageops::resize(&img, SIZE, SIZE, image::imageops::FilterType::Triangle))
}

/// An IES profile as a picture: across, the angle from the way the light points (0 to 180
/// degrees); down, the angle about it (0 to 360). 1 is its strongest direction.
fn read_profile(path: &Path) -> Result<image::RgbaImage> {
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let ies = Ies::parse(&String::from_utf8_lossy(&bytes))
        .with_context(|| format!("{} is not an IES profile this can read", path.display()))?;
    Ok(image::RgbaImage::from_fn(SIZE, SIZE, |x, y| {
        let at = |v: u32| (v as f32 + 0.5) / SIZE as f32;
        let v = ies.at(at(x) * 180.0, at(y) * 360.0).clamp(0.0, 1.0);
        // The texture is read back from sRGB, which keeps the faint edges of a beam smooth.
        let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        let b = (s * 255.0).round() as u8;
        image::Rgba([b, b, b, 255])
    }))
}

/// A lamp's measured strength by direction (IES LM-63), 1 at its strongest.
struct Ies {
    down: Vec<f32>,
    about: Vec<f32>,
    /// `down` within `about`
    candela: Vec<f32>,
}

/// The place of `v` in the rising list `t`: the entry before it and how far on to the next.
fn place(t: &[f32], v: f32) -> (usize, f32) {
    if t.len() < 2 {
        return (0, 0.0);
    }
    let i = t.partition_point(|a| *a <= v).clamp(1, t.len() - 1) - 1;
    (i, ((v - t[i]) / (t[i + 1] - t[i]).max(1e-6)).clamp(0.0, 1.0))
}

impl Ies {
    fn parse(text: &str) -> Result<Ies> {
        let (_, after) = text.split_once("TILT=").context("it has no TILT= line")?;
        let (tilt, rest) = after.split_once('\n').context("it ends at its TILT= line")?;
        let mut numbers = rest
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|w| !w.is_empty())
            .map(|w| w.parse::<f32>().with_context(|| format!("{w:?} is not a number")));
        let mut next = || numbers.next().context("it ends too soon")?;
        match tilt.trim() {
            "NONE" => {}
            "INCLUDE" => {
                next()?;
                let pairs = next()? as usize;
                for _ in 0..pairs.min(10_000) * 2 {
                    next()?;
                }
            }
            other => bail!("TILT={other} keeps its angles in another file; only NONE and INCLUDE are supported"),
        }
        // Lamps, lumens, multiplier; the counts of angles; type, units and size; ballast factors
        // and watts. The shape is all that is kept, so none of the strengths matter.
        for _ in 0..3 {
            next()?;
        }
        let (downs, abouts) = (next()? as usize, next()? as usize);
        for _ in 0..8 {
            next()?;
        }
        if downs == 0 || abouts == 0 || downs * abouts > 1_000_000 {
            bail!("it has {downs} by {abouts} angles");
        }
        let mut list = |n: usize| (0..n).map(|_| next()).collect::<Result<Vec<f32>>>();
        let (down, about, mut candela) = (list(downs)?, list(abouts)?, list(downs * abouts)?);
        let most = candela.iter().copied().fold(0.0, f32::max);
        if most <= 0.0 {
            bail!("it gives no light");
        }
        candela.iter_mut().for_each(|c| *c /= most);
        Ok(Ies { down, about, candela })
    }

    /// The strength `down` degrees off the way it points and `about` degrees round it.
    fn at(&self, down: f32, about: f32) -> f32 {
        let (first, last) = (self.down[0], *self.down.last().unwrap());
        if down < first - 0.01 || down > last + 0.01 {
            return 0.0;
        }
        // A lamp alike on its sides is given for a quarter or half of the way round.
        let about = match *self.about.last().unwrap() {
            l if l <= 0.0 => 0.0,
            l if l <= 90.0 => 90.0 - (about % 180.0 - 90.0).abs(),
            l if l <= 180.0 => 180.0 - (about - 180.0).abs(),
            _ => about,
        };
        let ((i, u), (j, v)) = (place(&self.down, down), place(&self.about, about));
        let n = self.down.len();
        let c = |i: usize, j: usize| self.candela[j.min(self.about.len() - 1) * n + i.min(n - 1)];
        let row = |j: usize| c(i, j) + (c(i + 1, j) - c(i, j)) * u;
        row(j) + (row(j + 1) - row(j)) * v
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, layers: &[image::RgbaImage]) -> wgpu::TextureView {
    let size = layers[0].width();
    let levels = size.ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("light masks"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.len() as u32 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (z, layer) in layers.iter().enumerate() {
        let mut img = layer.clone();
        for level in 0..levels {
            let w = (size >> level).max(1);
            if level > 0 {
                img = image::imageops::resize(&img, w, w, image::imageops::FilterType::Triangle);
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: z as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &img,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(w) },
                wgpu::Extent3d { width: w, height: w, depth_or_array_layers: 1 },
            );
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// The tables a glowing rectangle's light is worked out from: by roughness and by how squarely the
/// surface is seen, the matrix that turns GGX's lobe into a plain cosine, and its strength.
///
/// From "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines" by Eric Heitz,
/// Jonathan Dupuy, Stephen Hill and David Neubelt (ACM SIGGRAPH 2016), whose tables these are:
/// 64 by 64 texels of four half floats, twice. Their licence is in ltc.LICENSE.
pub(crate) fn area_tables(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    const N: u32 = 64;
    let size = wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 2 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("area light tables"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        include_bytes!("ltc.bin"),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(N * 8), rows_per_image: Some(N) },
        size,
    );
    texture.create_view(&Default::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAMP: &str = "IESNA:LM-63-2002\n[TEST] made up\nTILT=NONE\n1 1000 1 3 2 1 2 0 0 0\n1 1 60\n\
        0 45 90\n0 90\n800 400 0\n800 200 0\n";

    #[test]
    fn a_profile_is_read_and_mirrored_round() {
        let ies = Ies::parse(LAMP).unwrap();
        assert_eq!(ies.at(0.0, 0.0), 1.0);
        assert!((ies.at(45.0, 0.0) - 0.5).abs() < 1e-5 && (ies.at(45.0, 90.0) - 0.25).abs() < 1e-5);
        // A quarter given: the other three are its mirrors.
        for about in [30.0, 150.0, 210.0, 330.0] {
            assert!((ies.at(45.0, about) - ies.at(45.0, 30.0)).abs() < 1e-4, "{about}");
        }
        assert_eq!(ies.at(120.0, 0.0), 0.0, "nothing past the last angle");
        assert!((ies.at(22.5, 0.0) - 0.75).abs() < 1e-5);
    }

    #[test]
    fn a_broken_profile_says_why() {
        let why = |t: &str| format!("{:#}", Ies::parse(t).err().unwrap());
        assert!(why("hello").contains("TILT"));
        assert!(why("TILT=NONE\n1 2 3").contains("too soon"));
        assert!(why("TILT=NONE\n1 x").contains("\"x\""));
    }
}
