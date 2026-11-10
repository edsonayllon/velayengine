//! Material layers: a material's look as a stack of simple coats, each laid where a mask from
//! the bake says (cavities, edges, up-facing surfaces, height, noise), baked into the part's base
//! colour and ORM maps. The agent picks the coats and ranges; the bake does the painting.
//!
//! Layers stack bottom to top, in linear light. A layer sets colour (or a texture's colour),
//! roughness and metallic where its mask is 1, fading to the coats below where it is 0. Every
//! preset ships layers (umber grime in cavities, lighter wear on convex edges, a mottle), so a
//! plain `{"preset": "stone"}` already looks finished.

use crate::bake::Channels;
use crate::noise::fbm3;
use crate::sdf::MaterialSpec;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// One coat of a material.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Layer {
    /// Linear RGB. Omitted: the layer keeps the colour below (only roughness/metallic change).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<[f32; 3]>,
    /// A painterly texture for the colour (`forge.texture` params or a project PNG path),
    /// box-projected like a material texture and tinted by `color` when both are given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f32>,
    /// Where the layer shows. Several keys multiply; none = everywhere.
    pub mask: Mask,
    /// 0..1, default 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
}

/// A layer's mask. Each range `[lo, hi]` ramps smoothly from 0 at `lo` to 1 at `hi`; write it
/// the other way round (`hi < lo`) to invert.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Mask {
    /// Baked curvature, -1 (tight crease) .. 1 (sharp ridge). Edges: `[0.15, 0.6]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curvature: Option<[f32; 2]>,
    /// Baked occlusion, 0 (hemmed in) .. 1 (open). Cavities: `[0.9, 0.55]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ao: Option<[f32; 2]>,
    /// How much the surface faces up, -1 .. 1. Tops (moss, dust, snow): `[0.4, 0.8]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub up: Option<[f32; 2]>,
    /// Detail height, -1 (deepest cut) .. 1 (highest bump); 0 is the meshed surface.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<[f32; 2]>,
    /// World height in metres (the model's own Y). Ground damp: `[0.4, 0.0]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<[f32; 2]>,
    /// Patches of fractal noise over the surface.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise: Option<NoiseMask>,
}

/// A noise mask: `fbm` remapped to 0..1, then ramped over `range`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoiseMask {
    /// Patches per metre.
    pub frequency: f32,
    pub octaves: u32,
    pub seed: u32,
    /// Default `[0.45, 0.6]`: a little under half the surface.
    pub range: [f32; 2],
}

impl Default for NoiseMask {
    fn default() -> Self {
        NoiseMask { frequency: 3.0, octaves: 4, seed: 0, range: [0.45, 0.6] }
    }
}

fn ramp(r: [f32; 2], v: f32) -> f32 {
    let (lo, hi) = (r[0], r[1]);
    if (hi - lo).abs() < 1e-6 {
        return if (v >= lo) == (hi >= lo) { 1.0 } else { 0.0 };
    }
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Mask {
    /// The mask at texel `i` of a bake.
    pub fn at(&self, ch: &Channels, i: usize) -> f32 {
        let mut m = 1.0;
        if let Some(r) = self.curvature {
            m *= ramp(r, ch.curvature[i]);
        }
        if let Some(r) = self.ao {
            m *= ramp(r, ch.ao[i]);
        }
        if let Some(r) = self.up {
            m *= ramp(r, ch.up[i]);
        }
        if let Some(r) = self.height {
            m *= ramp(r, ch.height[i]);
        }
        if let Some(r) = self.y {
            m *= ramp(r, ch.position[i].y);
        }
        if let Some(n) = &self.noise {
            let v = fbm3(ch.position[i] * n.frequency, n.octaves.clamp(1, 8), n.seed) * 0.5 + 0.5;
            m *= ramp(n.range, v);
        }
        m
    }
}

/// The material presets agents can start from (`material.preset`).
pub const PRESETS: [&str; 6] = ["stone", "earth", "bark", "grass", "skin", "linen"];

/// Grime in cavities and wear on convex edges: the two coats every preset starts with.
fn weathering(grime: [f32; 3], wear: [f32; 3], wear_rough: f32) -> Vec<Layer> {
    vec![
        Layer {
            color: Some(grime),
            roughness: Some(0.95),
            mask: Mask { ao: Some([0.92, 0.55]), ..Default::default() },
            opacity: Some(0.85),
            ..Default::default()
        },
        Layer {
            color: Some(wear),
            roughness: Some(wear_rough),
            mask: Mask { curvature: Some([0.2, 0.7]), ..Default::default() },
            opacity: Some(0.6),
            ..Default::default()
        },
    ]
}

fn mottle(color: [f32; 3], frequency: f32, opacity: f32, seed: u32) -> Layer {
    Layer {
        color: Some(color),
        mask: Mask { noise: Some(NoiseMask { frequency, seed, ..Default::default() }), ..Default::default() },
        opacity: Some(opacity),
        ..Default::default()
    }
}

/// A preset's base colour, roughness, subsurface and layers (bottom to top). Every colour is a
/// warm, linear value well below white, per the art direction (warm darks, no clean white).
fn preset(name: &str) -> Option<([f32; 3], f32, f32, Vec<Layer>)> {
    Some(match name {
        "stone" => {
            let mut l = vec![mottle([0.24, 0.2, 0.15], 2.5, 0.55, 7)];
            l.extend(weathering([0.09, 0.06, 0.035], [0.47, 0.43, 0.36], 0.7));
            ([0.33, 0.29, 0.24], 0.85, 0.0, l)
        }
        "earth" => {
            let mut l = vec![
                mottle([0.33, 0.17, 0.08], 1.5, 0.5, 3),
                Layer {
                    color: Some([0.38, 0.29, 0.19]),
                    roughness: Some(1.0),
                    mask: Mask { up: Some([0.5, 0.9]), curvature: Some([0.0, 0.4]), ..Default::default() },
                    opacity: Some(0.6),
                    ..Default::default()
                },
            ];
            l.extend(weathering([0.08, 0.05, 0.03], [0.4, 0.31, 0.21], 0.95));
            ([0.22, 0.14, 0.08], 0.95, 0.0, l)
        }
        "bark" => {
            let mut l = vec![mottle([0.3, 0.28, 0.2], 4.0, 0.35, 11)];
            l.extend(weathering([0.04, 0.03, 0.02], [0.34, 0.28, 0.21], 0.85));
            ([0.17, 0.12, 0.08], 0.9, 0.0, l)
        }
        "grass" => {
            let mut l = vec![
                mottle([0.3, 0.29, 0.09], 2.0, 0.5, 5),
                Layer {
                    color: Some([0.2, 0.28, 0.08]),
                    mask: Mask { up: Some([0.3, 0.9]), ..Default::default() },
                    opacity: Some(0.5),
                    ..Default::default()
                },
            ];
            l.extend(weathering([0.04, 0.06, 0.02], [0.33, 0.33, 0.13], 0.8));
            ([0.1, 0.17, 0.05], 0.9, 0.0, l)
        }
        "skin" => {
            let l = vec![
                mottle([0.5, 0.29, 0.22], 18.0, 0.25, 13),
                Layer {
                    color: Some([0.45, 0.2, 0.15]),
                    roughness: Some(0.6),
                    mask: Mask { ao: Some([0.95, 0.65]), ..Default::default() },
                    opacity: Some(0.35),
                    ..Default::default()
                },
                Layer {
                    roughness: Some(0.42),
                    mask: Mask { curvature: Some([0.1, 0.5]), ..Default::default() },
                    opacity: Some(0.6),
                    ..Default::default()
                },
            ];
            ([0.55, 0.36, 0.26], 0.55, 0.5, l)
        }
        "linen" => {
            let mut l = vec![mottle([0.36, 0.3, 0.21], 3.0, 0.4, 17)];
            l.extend(weathering([0.16, 0.11, 0.07], [0.52, 0.47, 0.38], 0.8));
            ([0.44, 0.39, 0.3], 0.85, 0.0, l)
        }
        _ => return None,
    })
}

/// The spec with its preset applied: the preset fills in what the spec left at the defaults
/// (colour, roughness, subsurface) and puts its layers under the spec's own.
pub fn resolve(m: &MaterialSpec) -> anyhow::Result<MaterialSpec> {
    let Some(name) = &m.preset else { return Ok(m.clone()) };
    let Some((color, rough, sss, layers)) = preset(name) else {
        anyhow::bail!("unknown material preset {name:?}; presets: {}", PRESETS.join(", "));
    };
    let d = MaterialSpec::default();
    let mut out = m.clone();
    if m.color == d.color {
        out.color = color.to_vec();
    }
    if m.roughness == d.roughness {
        out.roughness = rough;
    }
    if m.subsurface == d.subsurface {
        out.subsurface = sss;
    }
    out.layers = layers.into_iter().chain(m.layers.iter().cloned()).collect();
    if out.name.is_none() {
        out.name = Some(name.clone());
    }
    out.preset = None;
    Ok(out)
}

/// sRGB byte → linear.
pub fn to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Linear → sRGB byte.
pub fn to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

/// Samples a colour (linear RGBA) at a texel's coarse position and normal.
pub type Sampler<'a> = &'a (dyn Fn(Vec3, Vec3) -> [f32; 4] + Sync);

/// The painted result of one baked part.
pub struct Painted {
    /// Base colour, sRGB, alpha from the material.
    pub base: image::RgbaImage,
    /// Absolute roughness and metallic per texel (the material's factors become 1).
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
}

/// Paints a baked part: the base (the material's texture, or its colour), then each layer.
/// `textures[k]` samples layer `k`'s texture when it has one.
pub fn paint(
    m: &MaterialSpec,
    ch: &Channels,
    size: u32,
    base: Option<Sampler>,
    textures: &[Option<Sampler>],
) -> Painted {
    use rayon::prelude::*;
    let n = (size * size) as usize;
    let rgb = m.rgb();
    let alpha = m.color.get(3).copied().unwrap_or(1.0);
    let px: Vec<([f32; 4], f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (p, nrm) = (ch.position[i], ch.normal[i]);
            let mut c = match base {
                Some(s) => {
                    let t = s(p, nrm);
                    Vec3::new(t[0], t[1], t[2])
                }
                None => rgb,
            };
            let (mut r, mut mt) = (m.roughness, m.metallic);
            for (k, l) in m.layers.iter().enumerate() {
                let a = l.mask.at(ch, i) * l.opacity.unwrap_or(1.0).clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                let tint = l.color.map(Vec3::from_array);
                let lc = match textures.get(k).copied().flatten() {
                    Some(s) => {
                        let t = s(p, nrm);
                        Vec3::new(t[0], t[1], t[2]) * tint.unwrap_or(Vec3::ONE)
                    }
                    None => tint.unwrap_or(c),
                };
                c = c.lerp(lc, a);
                if let Some(lr) = l.roughness {
                    r += (lr - r) * a;
                }
                if let Some(lm) = l.metallic {
                    mt += (lm - mt) * a;
                }
            }
            // Art direction: nothing reaches clean white.
            let c = c.min(Vec3::splat(0.93));
            ([c.x, c.y, c.z, alpha], r.clamp(0.04, 1.0), mt.clamp(0.0, 1.0))
        })
        .collect();
    let base = image::RgbaImage::from_fn(size, size, |x, y| {
        let (c, _, _) = px[(y * size + x) as usize];
        image::Rgba([to_srgb(c[0]), to_srgb(c[1]), to_srgb(c[2]), (c[3].clamp(0.0, 1.0) * 255.0).round() as u8])
    });
    Painted { base, roughness: px.iter().map(|p| p.1).collect(), metallic: px.iter().map(|p| p.2).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramps_go_both_ways_and_presets_resolve() {
        assert_eq!(ramp([0.0, 1.0], -1.0), 0.0);
        assert_eq!(ramp([0.0, 1.0], 2.0), 1.0);
        assert_eq!(ramp([1.0, 0.0], 2.0), 0.0, "an inverted range");
        assert!((ramp([0.0, 1.0], 0.5) - 0.5).abs() < 1e-6);
        for p in PRESETS {
            let m = resolve(&MaterialSpec { preset: Some(p.into()), ..Default::default() }).unwrap();
            assert!(m.layers.len() >= 2, "{p} ships layers");
            assert!(m.rgb().max_element() < 0.93, "{p} stays below white");
        }
        let own = resolve(&MaterialSpec {
            preset: Some("stone".into()),
            color: vec![0.2, 0.3, 0.4],
            layers: vec![Layer { color: Some([0.1, 0.1, 0.1]), ..Default::default() }],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(own.color, vec![0.2, 0.3, 0.4], "explicit colour wins");
        assert_eq!(own.layers.last().unwrap().color, Some([0.1, 0.1, 0.1]), "own layers go on top");
        let err = resolve(&MaterialSpec { preset: Some("marble".into()), ..Default::default() }).unwrap_err();
        assert!(err.to_string().contains("stone, earth"), "{err}");
    }
}
