//! Painterly albedo textures: a value-modelled ground of layered noise, brush strokes laid over
//! it in a palette, and warm grime in the crevices. Seamless (strokes wrap around the edges), so
//! they tile on box-mapped models.
//!
//! The defaults follow one art direction: shadows fall toward warm umber, never grey,
//! and nothing reaches clean white (values are capped below 0.93).

use crate::noise::{fbm2_tile, hash, unit};
use anyhow::{Result, bail};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Brush-stroke settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Strokes {
    /// Main stroke direction in degrees (0 = horizontal).
    pub angle: f32,
    /// How far directions wander around `angle`, in degrees.
    pub angle_jitter: f32,
    /// Stroke length as a fraction of the texture width.
    pub length: f32,
    /// Stroke width as a fraction of the texture width.
    pub width: f32,
    /// 0 = no strokes, 1 = strokes cover the ground completely.
    pub strength: f32,
    /// Strokes per unit area (1 ≈ the ground covered about twice).
    pub density: f32,
}

impl Default for Strokes {
    fn default() -> Self {
        Strokes { angle: 30.0, angle_jitter: 25.0, length: 0.16, width: 0.035, strength: 0.75, density: 1.0 }
    }
}

/// `forge.texture` params.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextureParams {
    pub size: u32,
    /// A preset name (see [`PRESETS`]) or empty for `palette`.
    pub preset: String,
    /// Linear RGB colors from dark to light. Overrides the preset's palette.
    pub palette: Vec<[f32; 3]>,
    /// Noise features across the texture at the coarsest octave.
    pub scale: u32,
    /// How much the value pattern varies (0 = flat palette midtone, 1 = full range).
    pub contrast: f32,
    pub strokes: Strokes,
    /// Warm darkening in the crevices of the noise (0..1).
    pub grime: f32,
    pub seed: u32,
}

impl Default for TextureParams {
    fn default() -> Self {
        TextureParams {
            size: 512,
            preset: "umber_stone".into(),
            palette: vec![],
            scale: 4,
            contrast: 1.0,
            strokes: Strokes::default(),
            grime: 0.35,
            seed: 0,
        }
    }
}

/// Named palettes (linear RGB, dark → light) tuned to the Baroque earth palette.
pub const PRESETS: &[(&str, &[[f32; 3]])] = &[
    ("umber_stone", &[[0.03, 0.022, 0.015], [0.1, 0.075, 0.05], [0.22, 0.17, 0.12], [0.38, 0.31, 0.22]]),
    ("red_earth", &[[0.08, 0.03, 0.015], [0.24, 0.09, 0.04], [0.42, 0.18, 0.08], [0.55, 0.3, 0.16]]),
    ("wool", &[[0.32, 0.27, 0.2], [0.55, 0.49, 0.39], [0.7, 0.64, 0.53], [0.8, 0.75, 0.64]]),
    ("linen", &[[0.3, 0.25, 0.17], [0.5, 0.43, 0.31], [0.64, 0.57, 0.43], [0.74, 0.68, 0.54]]),
    ("skin", &[[0.3, 0.13, 0.08], [0.5, 0.26, 0.17], [0.64, 0.37, 0.26], [0.72, 0.47, 0.35]]),
    ("bark", &[[0.03, 0.02, 0.012], [0.1, 0.065, 0.04], [0.2, 0.14, 0.09], [0.3, 0.23, 0.15]]),
    ("eden_green", &[[0.012, 0.03, 0.01], [0.035, 0.09, 0.02], [0.09, 0.19, 0.04], [0.2, 0.3, 0.08]]),
    ("bronze", &[[0.12, 0.06, 0.02], [0.32, 0.18, 0.07], [0.52, 0.33, 0.13], [0.68, 0.5, 0.25]]),
    ("gold", &[[0.3, 0.15, 0.03], [0.6, 0.36, 0.08], [0.82, 0.58, 0.2], [0.92, 0.76, 0.4]]),
    ("hair_dark", &[[0.015, 0.01, 0.006], [0.04, 0.025, 0.015], [0.08, 0.05, 0.03], [0.14, 0.09, 0.05]]),
];

/// The warm near-black that shadows and grime fall toward.
const UMBER: Vec3 = Vec3::new(0.05, 0.032, 0.02);

fn palette_of(p: &TextureParams) -> Result<Vec<Vec3>> {
    if !p.palette.is_empty() {
        return Ok(p.palette.iter().map(|c| Vec3::from_array(*c)).collect());
    }
    match PRESETS.iter().find(|(n, _)| *n == p.preset) {
        Some((_, pal)) => Ok(pal.iter().map(|c| Vec3::from_array(*c)).collect()),
        None => bail!(
            "unknown texture preset {:?}; use one of {} or pass \"palette\": [[r,g,b], ...]",
            p.preset,
            PRESETS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Samples a palette as a smooth gradient at `t` in 0..1.
pub fn gradient(pal: &[Vec3], t: f32) -> Vec3 {
    if pal.len() == 1 {
        return pal[0];
    }
    let x = t.clamp(0.0, 1.0) * (pal.len() - 1) as f32;
    let i = (x.floor() as usize).min(pal.len() - 2);
    let f = x - i as f32;
    let f = f * f * (3.0 - 2.0 * f);
    pal[i].lerp(pal[i + 1], f)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Linear → sRGB encoding for 8-bit images.
pub fn to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Paints the texture; returns linear RGB pixels, row-major.
pub fn paint(p: &TextureParams) -> Result<(u32, Vec<Vec3>)> {
    let size = p.size.clamp(16, 2048);
    let pal = palette_of(p)?;
    if pal.is_empty() {
        bail!("palette is empty");
    }
    let n = size as usize;
    let seed = p.seed;
    let scale = p.scale.clamp(1, 64) as i32;

    // 1. Ground: value-modelled noise through the palette.
    let mut px = vec![Vec3::ZERO; n * n];
    let mut crevice = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let uv = Vec2::new(x as f32 / n as f32, y as f32 / n as f32);
            let v = fbm2_tile(uv, scale, 5, seed);
            let t = 0.5 + 0.5 * v * p.contrast.clamp(0.0, 2.0) * 1.6;
            px[y * n + x] = gradient(&pal, t);
            crevice[y * n + x] = fbm2_tile(uv, scale * 2, 4, seed ^ 0x5eed);
        }
    }

    // 2. Brush strokes, wrapping around the edges so the texture tiles.
    let s = &p.strokes;
    if s.strength > 0.0 && s.length > 0.0 && s.width > 0.0 {
        let len = (s.length * n as f32).max(2.0);
        let wid = (s.width * n as f32).max(1.0);
        let count = ((n * n) as f32 / (len * wid) * 2.0 * s.density.clamp(0.0, 8.0)) as u32;
        for k in 0..count.min(200_000) {
            let h = |salt: u32| unit(hash(k.wrapping_mul(0x9e37_79b9) ^ seed.wrapping_mul(0x85eb_ca6b) ^ salt));
            let center = Vec2::new(h(1), h(2)) * n as f32;
            let ang = (s.angle + (h(3) - 0.5) * 2.0 * s.angle_jitter).to_radians();
            let dir = Vec2::new(ang.cos(), ang.sin());
            let side = dir.perp();
            let l = len * (0.6 + 0.8 * h(4));
            let w = wid * (0.7 + 0.6 * h(5));
            // Stroke color: the ground under it nudged through the palette, like a loaded brush.
            let cx = (center.x as usize).min(n - 1);
            let cy = (center.y as usize).min(n - 1);
            let under = px[cy * n + cx];
            let tint = gradient(&pal, h(6));
            // A loaded brush: mostly the stroke's own color, a little of what it drags over.
            let color = under.lerp(tint, 0.55 + 0.35 * h(7));
            let alpha_max = s.strength.clamp(0.0, 1.0) * (0.5 + 0.5 * h(8));
            let reach = (l * 0.5 + w).ceil() as i32;
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let d = Vec2::new(dx as f32, dy as f32) + (center - center.floor());
                    let a = d.dot(dir) / (l * 0.5);
                    let b = d.dot(side) / (w * 0.5);
                    if a.abs() > 1.0 || b.abs() > 1.0 {
                        continue;
                    }
                    // Soft sides, a tapering tail, and bristle streaks along the stroke.
                    let edge = 1.0 - smoothstep(0.6, 1.0, b.abs());
                    let taper = smoothstep(-1.0, -0.6, a) * (1.0 - smoothstep(0.3, 1.0, a));
                    let bristle = (0.55
                        + 0.45 * (unit(hash(((b * 9.0 + 9.0) as u32) ^ k)) * 2.0 - 1.0 + (b * 29.0).sin() * 0.35))
                        .clamp(0.0, 1.0);
                    let alpha = (alpha_max * edge * taper * bristle).clamp(0.0, 1.0);
                    let xx = (center.x as i32 + dx).rem_euclid(n as i32) as usize;
                    let yy = (center.y as i32 + dy).rem_euclid(n as i32) as usize;
                    let i = yy * n + xx;
                    px[i] = px[i].lerp(color, alpha);
                }
            }
        }
    }

    // 3. Grime: warm umber in the crevices; 4. never clean white.
    let g = p.grime.clamp(0.0, 1.0);
    for (c, cr) in px.iter_mut().zip(&crevice) {
        let dirt = smoothstep(0.1, -0.5, *cr) * g;
        *c = c.lerp(UMBER, dirt * 0.8).min(Vec3::splat(0.93));
    }
    Ok((size, px))
}

/// Paints and encodes as an sRGB PNG.
pub fn paint_png(p: &TextureParams) -> Result<Vec<u8>> {
    let (size, px) = paint(p)?;
    encode_png(size, size, &px)
}

/// Encodes linear RGB pixels as an sRGB PNG.
pub fn encode_png(w: u32, h: u32, px: &[Vec3]) -> Result<Vec<u8>> {
    let mut img = image::RgbImage::new(w, h);
    for (i, p) in img.pixels_mut().enumerate() {
        let c = px[i];
        *p = image::Rgb([to_srgb(c.x), to_srgb(c.y), to_srgb(c.z)]);
    }
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paints_every_preset_without_white() {
        for (name, _) in PRESETS {
            let p = TextureParams { size: 64, preset: name.to_string(), ..Default::default() };
            let (s, px) = paint(&p).unwrap();
            assert_eq!(px.len(), (s * s) as usize);
            assert!(px.iter().all(|c| c.max_element() <= 0.93));
            let lo = px.iter().map(|c| c.length()).fold(f32::INFINITY, f32::min);
            let hi = px.iter().map(|c| c.length()).fold(0.0, f32::max);
            assert!(hi - lo > 0.02, "{name} is flat");
        }
    }

    #[test]
    fn unknown_preset_lists_options() {
        let p = TextureParams { preset: "plaid".into(), ..Default::default() };
        let e = paint(&p).unwrap_err().to_string();
        assert!(e.contains("umber_stone") && e.contains("palette"));
    }

    #[test]
    fn png_round_trips() {
        let png = paint_png(&TextureParams { size: 32, ..Default::default() }).unwrap();
        let img = image::load_from_memory(&png).unwrap();
        assert_eq!(img.width(), 32);
    }
}
