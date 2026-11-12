//! The "Made with Velay" splash: a ~2 s title card at the start of `play` and exported builds
//! (see [`crate::License::splash_required`]). Never shown in watch mode, headless runs, the
//! server or MCP captures: only the windowed runtime asks for it.
//!
//! The card is an ordinary tiny [`World`] the renderer draws like any other: a camera, and one
//! unlit plane textured with a wordmark that is rasterized here, in Rust, from a built-in stroke
//! font (no font files). Fading is the plane's color scaled toward black over a black sky.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use velay_core::glam::{Quat, Vec3};
use velay_core::{Camera, EntityId, Environment, Material, MeshRenderer, MeshSource, Primitive, Transform, World};

/// Total length of the card, in seconds.
pub const DURATION: f32 = 2.2;
/// The card can be skipped (any key) after this many seconds.
pub const SKIPPABLE_AFTER: f32 = 0.5;
const FADE_IN: f32 = 0.5;
const FADE_OUT: f32 = 0.6;
const SKIP_FADE: f32 = 0.25;

/// Texture size. 2:1, so the card plane covers windows up to 2.5:1.
const TEX_W: u32 = 2048;
const TEX_H: u32 = 1024;

/// Unlit brightness of the card: above 1 so the wordmark stays white through tonemapping and
/// catches a little bloom.
const CARD_GAIN: f32 = 1.6;

// ----- the stroke font -----

/// One glyph: its advance width (in cap heights) and its strokes, each a polyline in a box where
/// the baseline is y = 0 and the cap height is y = 1.
struct Glyph {
    width: f32,
    strokes: Vec<Vec<(f32, f32)>>,
}

fn arc(cx: f32, cy: f32, r: f32, from_deg: f32, to_deg: f32, steps: usize) -> Vec<(f32, f32)> {
    (0..=steps)
        .map(|i| {
            let a = (from_deg + (to_deg - from_deg) * i as f32 / steps as f32).to_radians();
            (cx + r * a.cos(), cy + r * a.sin())
        })
        .collect()
}

/// The glyphs of "MADE WITH VELAY". A geometric, monoline sans.
fn glyph(c: char) -> Glyph {
    let g = |width: f32, strokes: Vec<Vec<(f32, f32)>>| Glyph { width, strokes };
    match c {
        'M' => g(0.86, vec![vec![(0.0, 0.0), (0.0, 1.0), (0.43, 0.22), (0.86, 1.0), (0.86, 0.0)]]),
        'A' => g(0.84, vec![vec![(0.0, 0.0), (0.42, 1.0), (0.84, 0.0)], vec![(0.15, 0.34), (0.69, 0.34)]]),
        'D' => {
            let mut s = vec![(0.32, 0.0), (0.0, 0.0), (0.0, 1.0), (0.32, 1.0)];
            s.extend(arc(0.32, 0.5, 0.5, 90.0, -90.0, 24));
            g(0.82, vec![s])
        }
        'E' => g(0.6, vec![vec![(0.6, 1.0), (0.0, 1.0), (0.0, 0.0), (0.6, 0.0)], vec![(0.0, 0.5), (0.5, 0.5)]]),
        'W' => g(1.16, vec![vec![(0.0, 1.0), (0.27, 0.0), (0.58, 0.86), (0.89, 0.0), (1.16, 1.0)]]),
        'I' => g(0.0, vec![vec![(0.0, 0.0), (0.0, 1.0)]]),
        'T' => g(0.7, vec![vec![(0.0, 1.0), (0.7, 1.0)], vec![(0.35, 1.0), (0.35, 0.0)]]),
        'H' => {
            g(0.72, vec![vec![(0.0, 0.0), (0.0, 1.0)], vec![(0.72, 0.0), (0.72, 1.0)], vec![(0.0, 0.5), (0.72, 0.5)]])
        }
        'V' => g(0.84, vec![vec![(0.0, 1.0), (0.42, 0.0), (0.84, 1.0)]]),
        'L' => g(0.56, vec![vec![(0.0, 1.0), (0.0, 0.0), (0.56, 0.0)]]),
        'Y' => g(0.84, vec![vec![(0.0, 1.0), (0.42, 0.48), (0.84, 1.0)], vec![(0.42, 0.48), (0.42, 0.0)]]),
        _ => g(0.45, vec![]),
    }
}

/// A line of text laid out in pixels: capsule segments `(a, b)`.
struct Line {
    segments: Vec<((f32, f32), (f32, f32))>,
    half_stroke: f32,
    color: [f32; 3],
}

/// Lays out `text` centered on `cx`, baseline at `baseline` (pixels, y down), `cap` pixels tall,
/// `tracking` cap heights between glyphs, strokes `stroke` cap heights wide.
fn layout(text: &str, cx: f32, baseline: f32, cap: f32, tracking: f32, stroke: f32, color: [f32; 3]) -> Line {
    let glyphs: Vec<Glyph> = text.chars().map(glyph).collect();
    let total: f32 = glyphs.iter().map(|g| g.width).sum::<f32>() + tracking * (glyphs.len().saturating_sub(1)) as f32;
    let chars: Vec<char> = text.chars().collect();
    let kern = |i: usize| match (chars[i], chars.get(i + 1)) {
        // L's open right side next to A's slope leaves a hole; pull them together.
        ('L', Some('A')) => -0.14,
        _ => 0.0,
    };
    let total = total + (0..chars.len()).map(kern).sum::<f32>();
    let mut x = cx - total * cap * 0.5;
    let mut segments = Vec::new();
    for (i, g) in glyphs.iter().enumerate() {
        for s in &g.strokes {
            for w in s.windows(2) {
                let p = |(gx, gy): (f32, f32)| (x + gx * cap, baseline - gy * cap);
                segments.push((p(w[0]), p(w[1])));
            }
        }
        x += (g.width + tracking + kern(i)) * cap;
    }
    Line { segments, half_stroke: stroke * cap * 0.5, color }
}

fn seg_dist(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (abx, aby) = (b.0 - a.0, b.1 - a.1);
    let (apx, apy) = (p.0 - a.0, p.1 - a.1);
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 0.0 { ((apx * abx + apy * aby) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let (dx, dy) = (apx - abx * t, apy - aby * t);
    (dx * dx + dy * dy).sqrt()
}

/// Draws a line of text over `img` (linear RGB floats), antialiased by distance to the strokes.
fn draw(img: &mut [[f32; 3]], w: u32, h: u32, line: &Line) {
    let pad = line.half_stroke + 2.0;
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (a, b) in &line.segments {
        x0 = x0.min(a.0.min(b.0));
        x1 = x1.max(a.0.max(b.0));
        y0 = y0.min(a.1.min(b.1));
        y1 = y1.max(a.1.max(b.1));
    }
    let xs = (x0 - pad).max(0.0) as u32..((x1 + pad).ceil() as u32).min(w);
    let ys = (y0 - pad).max(0.0) as u32..((y1 + pad).ceil() as u32).min(h);
    for y in ys {
        for x in xs.clone() {
            let p = (x as f32 + 0.5, y as f32 + 0.5);
            let d = line.segments.iter().map(|(a, b)| seg_dist(p, *a, *b)).fold(f32::MAX, f32::min);
            let cover = (line.half_stroke - d + 0.5).clamp(0.0, 1.0);
            if cover > 0.0 {
                let px = &mut img[(y * w + x) as usize];
                for (c, target) in px.iter_mut().zip(line.color) {
                    *c += (target - *c) * cover;
                }
            }
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Linear to 8-bit sRGB, with `dither` (−0.5..0.5 LSB) added so the dark glow doesn't band.
fn linear_to_srgb8(c: f32, dither: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5 + dither).clamp(0.0, 255.0) as u8
}

/// Deterministic per-pixel noise in −0.5..0.5 (integer hash; no RNG crate).
fn noise(x: u32, y: u32, ch: u32) -> f32 {
    let mut h = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ ch.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65535.0 - 0.5
}

fn rgb(r: u8, g: u8, b: u8) -> [f32; 3] {
    [srgb_to_linear(r as f32 / 255.0), srgb_to_linear(g as f32 / 255.0), srgb_to_linear(b as f32 / 255.0)]
}

/// Rasterizes the card: "MADE WITH" small and tracked over a large "VELAY", a short accent rule
/// between them, on a faint radial glow that falls to black at the edges.
pub fn wordmark() -> image::RgbaImage {
    let (w, h) = (TEX_W, TEX_H);
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    let glow = rgb(15, 16, 21);
    let mut img: Vec<[f32; 3]> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let r = (((x - cx) / (h as f32 * 0.9)).powi(2) + ((y - cy) / (h as f32 * 0.55)).powi(2)).sqrt();
            let k = (1.0 - r).clamp(0.0, 1.0);
            let k = k * k * (3.0 - 2.0 * k);
            [glow[0] * k, glow[1] * k, glow[2] * k]
        })
        .collect();

    let big = 132.0;
    let small = 26.0;
    let velay_base = cy + big * 0.5 + 22.0;
    let made_base = velay_base - big - 58.0;
    draw(&mut img, w, h, &layout("MADE WITH", cx, made_base, small, 0.62, 0.11, rgb(150, 152, 160)));
    draw(&mut img, w, h, &layout("VELAY", cx, velay_base, big, 0.30, 0.085, rgb(244, 240, 232)));
    // Accent rule under the wordmark.
    let rule_y = velay_base + 44.0;
    let rule =
        Line { segments: vec![((cx - 34.0, rule_y), (cx + 34.0, rule_y))], half_stroke: 1.6, color: rgb(226, 160, 84) };
    draw(&mut img, w, h, &rule);

    let mut out = image::RgbaImage::new(w, h);
    for (x, y, px) in out.enumerate_pixels_mut() {
        let c = img[(y * w + x) as usize];
        let d = |ch| noise(x, y, ch);
        *px = image::Rgba([linear_to_srgb8(c[0], d(0)), linear_to_srgb8(c[1], d(1)), linear_to_srgb8(c[2], d(2)), 255]);
    }
    out
}

/// Rasterizes the wordmark and writes it as a PNG under `dir`, named by its content hash, so it
/// is written once per design and never stale. Returns the absolute path.
pub fn write_wordmark(dir: &Path) -> Result<PathBuf> {
    let img = wordmark();
    let hash = blake3::hash(img.as_raw()).to_hex();
    let path = dir.join(format!("velay-splash-{}.png", &hash[..12]));
    if !path.exists() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let tmp = dir.join(format!(".velay-splash-{}.{}.tmp.png", &hash[..12], std::process::id()));
        img.save(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(path)
}

/// Opacity of the card at `t` seconds: fade in, hold, fade out.
pub fn fade(t: f32) -> f32 {
    let s = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    s(t / FADE_IN).min(s((DURATION - t) / FADE_OUT))
}

/// The splash card: a world to render each frame until [`Splash::done`].
pub struct Splash {
    world: World,
    card: EntityId,
    skipped_at: Option<f32>,
}

impl Splash {
    /// Builds the card, writing the wordmark texture to the system temp folder.
    pub fn new() -> Result<Splash> {
        let tex = write_wordmark(&std::env::temp_dir().join("velay"))?;
        Ok(Splash::with_texture(&tex))
    }

    /// Builds the card around an existing wordmark texture (an absolute path).
    pub fn with_texture(texture: &Path) -> Splash {
        let mut world = World::new();
        let env = world.spawn();
        world.insert(
            env,
            Environment {
                sky_zenith: [0.0; 3],
                sky_horizon: [0.0; 3],
                ground: [0.0; 3],
                ambient_intensity: 0.0,
                fog_color: [0.0; 3],
                fog_density: 0.0,
                exposure: 1.0,
                painterly: 0.0,
                bloom: 0.08,
                vignette: 0.3,
                ..Default::default()
            },
        );
        // Camera at +Z looking down -Z; 40° vertical FOV, 5 m back: the view is 3.64 m tall.
        let cam = world.spawn();
        world.insert(cam, Transform { translation: Vec3::new(0.0, 0.0, 5.0), ..Default::default() });
        world.insert(cam, Camera { fov_y_deg: 40.0, near: 0.1, far: 50.0, active: true, ..Default::default() });
        // The plane primitive lies in XZ facing +Y; tilt it to face the camera. Its UVs repeat
        // per meter, so it stays 1×1 and is sized by scale: 1.25× the view height, 2:1 wide.
        let card = world.spawn();
        let height = 3.64 * 1.25;
        world.insert(
            card,
            Transform {
                translation: Vec3::ZERO,
                rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                scale: Vec3::new(height * 2.0, 1.0, height),
            },
        );
        world.insert(
            card,
            MeshRenderer {
                mesh: MeshSource::Primitive(Primitive::Plane { size: [1.0, 1.0] }),
                material: Material {
                    base_color: [0.0, 0.0, 0.0, 1.0],
                    unlit: true,
                    texture: Some(texture.to_string_lossy().into_owned()),
                    ..Default::default()
                },
                cast_shadows: false,
                visible: true,
            },
        );
        Splash { world, card, skipped_at: None }
    }

    /// The card at `t` seconds since it started.
    pub fn world_at(&mut self, t: f32) -> &World {
        let mut a = fade(t);
        if let Some(s) = self.skipped_at {
            a = a.min(fade(s) * (1.0 - (t - s) / SKIP_FADE).clamp(0.0, 1.0));
        }
        let v = a * CARD_GAIN;
        if let Some(mut r) = self.world.get::<MeshRenderer>(self.card) {
            r.material.base_color = [v, v, v, 1.0];
            self.world.insert(self.card, r);
        }
        &self.world
    }

    /// A key was pressed at `t`. Returns whether that skips the card (only after
    /// [`SKIPPABLE_AFTER`]); a skip fades out quickly rather than cutting.
    pub fn skip(&mut self, t: f32) -> bool {
        if t >= SKIPPABLE_AFTER && self.skipped_at.is_none() {
            self.skipped_at = Some(t);
        }
        self.skipped_at.is_some()
    }

    /// Whether the card has finished at `t`.
    pub fn done(&self, t: f32) -> bool {
        t >= DURATION || self.skipped_at.is_some_and(|s| t >= s + SKIP_FADE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing() {
        assert_eq!(fade(0.0), 0.0);
        assert_eq!(fade(1.0), 1.0);
        assert!(fade(DURATION) <= 0.0);
        let mut s = Splash::with_texture(Path::new("/nonexistent.png"));
        assert!(!s.skip(0.3), "not skippable before 0.5 s");
        assert!(!s.done(1.0));
        assert!(s.skip(0.8));
        assert!(!s.done(0.9));
        assert!(s.done(0.8 + SKIP_FADE));
        let card = s.card;
        let w = s.world_at(0.9);
        let c = w.get::<MeshRenderer>(card).unwrap().material.base_color[0];
        assert!(c > 0.0 && c < CARD_GAIN);
        assert!(Splash::with_texture(Path::new("/x.png")).done(DURATION));
    }

    #[test]
    fn wordmark_has_ink_and_black_edges() {
        let img = wordmark();
        let bright = img.pixels().filter(|p| p[0] > 200).count();
        assert!(bright > 5_000, "wordmark has text: {bright}");
        assert_eq!(img.get_pixel(0, 0).0, [0, 0, 0, 255]);
    }
}
