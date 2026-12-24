//! Specular light from the sky: the analytic sky gradient (`sky()` in scene.wgsl) prefiltered
//! into a small cubemap whose mip levels hold it blurred by GGX lobes of rising roughness, so a
//! rough surface reflects a soft sky and a polished one a sharp one, for one texture fetch.
//!
//! The sky is a handful of colours, so the prefilter runs on the CPU (about 130k sky samples, a
//! few milliseconds) and only when the sky changes; the texture is rewritten in place, so bind
//! groups never change.

use crate::sky_image::Sky;
use glam::{Vec2, Vec3};
use std::sync::Arc;

/// Face size of the top mip, in texels.
pub(crate) const SIZE: u32 = 32;
/// The same for a photographed sky, which has detail for a polished surface to show.
pub(crate) const PHOTO_SIZE: u32 = 128;
/// Mip levels: roughness `level / (LEVELS - 1)` at each (the shader picks the level from it).
pub(crate) const LEVELS: u32 = 6;
/// GGX samples per prefiltered texel.
const SAMPLES: u32 = 64;
/// The same for a sky that is a picture, whose samples each read a blurred copy of it.
const PICTURE_SAMPLES: u32 = 24;

/// The sky's colours, as the frame uniform holds them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyColors {
    pub zenith: Vec3,
    pub horizon: Vec3,
    pub ground: Vec3,
    pub band: Option<Vec3>,
    /// Sine of the elevation where the gradient is halfway (or the band purest).
    pub band_height: f32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl SkyColors {
    /// The sky `env` gives as a few colours.
    pub fn of(env: &velay_core::Environment) -> SkyColors {
        SkyColors {
            zenith: env.sky_zenith.into(),
            horizon: env.sky_horizon.into(),
            ground: env.ground.into(),
            band: env.sky_band.map(Vec3::from_array),
            band_height: env.sky_band_height.clamp(0.02, 0.98),
        }
    }

    /// The sky in direction `d`, exactly as `sky()` in scene.wgsl draws it.
    pub fn at(&self, d: Vec3) -> Vec3 {
        let y = d.y;
        if y >= 0.0 {
            let h = self.band_height;
            if let Some(band) = self.band {
                if y < h {
                    return self.horizon.lerp(band, smooth(y / h));
                }
                return band.lerp(self.zenith, smooth((y - h) / (1.0 - h)));
            }
            let k = 0.5f32.ln() / h.ln();
            return self.horizon.lerp(self.zenith, y.powf(k));
        }
        self.horizon.lerp(self.ground, (-y * 4.0).min(1.0).powf(0.5))
    }

    /// A key that changes whenever the sky does (bit-exact, so no false hits).
    pub fn key(&self) -> [u32; 13] {
        let b = self.band.unwrap_or(Vec3::splat(-1.0));
        let v = [
            self.zenith.x,
            self.zenith.y,
            self.zenith.z,
            self.horizon.x,
            self.horizon.y,
            self.horizon.z,
            self.ground.x,
            self.ground.y,
            self.ground.z,
            b.x,
            b.y,
            b.z,
            self.band_height,
        ];
        v.map(f32::to_bits)
    }
}

/// The direction through texel (x, y) of cube face `face` (wgpu's +X, -X, +Y, -Y, +Z, -Z order).
pub(crate) fn face_dir(face: u32, x: u32, y: u32, size: u32) -> Vec3 {
    let u = 2.0 * (x as f32 + 0.5) / size as f32 - 1.0;
    let v = 2.0 * (y as f32 + 0.5) / size as f32 - 1.0;
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(i as f32 / n as f32, i.reverse_bits() as f32 * 2.328_306_4e-10)
}

/// The sky reflected about `n` by a GGX lobe of `roughness` (view along the normal).
fn prefilter(sky: &Sky, n: Vec3, roughness: f32) -> Vec3 {
    if roughness <= 0.0 {
        return sky.at(n);
    }
    let samples = if matches!(sky, Sky::Image(_)) { PICTURE_SAMPLES } else { SAMPLES };
    lobe(n, roughness, samples, &|l, share| sky.around(l, share))
}

/// The mean of the light `around` gives, about `n`, weighed by a GGX lobe of `roughness` (above
/// 0). `around` is asked for the light from a direction over a part of the sphere (steradians).
pub(crate) fn lobe(n: Vec3, roughness: f32, samples: u32, around: &dyn Fn(Vec3, f32) -> Vec3) -> Vec3 {
    let a = roughness * roughness;
    let up = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let tx = up.cross(n).normalize();
    let ty = n.cross(tx);
    let (mut sum, mut w) = (Vec3::ZERO, 0.0);
    for i in 0..samples {
        let xi = hammersley(i, samples);
        let phi = std::f32::consts::TAU * xi.x;
        let cos_t = ((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y)).sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let h = tx * (sin_t * phi.cos()) + ty * (sin_t * phi.sin()) + n * cos_t;
        let l = h * (2.0 * n.dot(h)) - n;
        let nl = n.dot(l);
        if nl > 0.0 {
            // The part of the sky this sample stands for, from how densely the lobe is sampled.
            let d = cos_t * cos_t * (a * a - 1.0) + 1.0;
            let share = 16.0 * std::f32::consts::PI * d * d / (samples as f32 * a * a);
            sum += around(l, share) * nl;
            w += nl;
        }
    }
    if w > 0.0 { sum / w } else { around(n, 0.0) }
}

/// Every mip of every face, as RGBA half floats: `[level][face]` texel rows.
pub(crate) type Levels = Vec<Vec<Vec<u16>>>;

pub(crate) fn bake(sky: &Sky, size: u32) -> Levels {
    (0..LEVELS)
        .map(|level| {
            let size = (size >> level).max(1);
            let rough = level as f32 / (LEVELS - 1) as f32;
            (0..6)
                .map(|face| {
                    let mut out = Vec::with_capacity((size * size * 4) as usize);
                    for y in 0..size {
                        for x in 0..size {
                            let c = prefilter(sky, face_dir(face, x, y, size), rough);
                            out.extend([f16(c.x), f16(c.y), f16(c.z), f16(1.0)]);
                        }
                    }
                    out
                })
                .collect()
        })
        .collect()
}

/// IEEE half from f32 (round to nearest; clamps to the largest finite half).
pub(crate) fn f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let v = v.abs().min(65504.0);
    if v < 6.103_515_6e-5 {
        // Subnormal (or zero).
        return sign | (v / 5.960_464_5e-8).round() as u16;
    }
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    if mant & 0x1000 != 0 {
        h += 1; // round half up on the dropped bits
    }
    sign | h as u16
}

/// What tells one sky from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SkyKey {
    Colors([u32; 13]),
    /// `SkyMap::epoch`
    Image(u32),
}

/// The GPU side: one cube texture, rewritten when the sky changes.
pub(crate) struct EnvCube {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    size: u32,
    key: Option<SkyKey>,
}

impl EnvCube {
    pub fn new(device: &wgpu::Device, size: u32) -> EnvCube {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky radiance"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("sky radiance"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky radiance"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        EnvCube { texture, view, sampler, size, key: None }
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// Uploads the sky `key` stands for, unless it is what the texture holds. `made` gives its
    /// levels ([`bake`] at this size).
    pub fn update(&mut self, queue: &wgpu::Queue, key: SkyKey, made: impl FnOnce(u32) -> Arc<Levels>) {
        if self.key == Some(key) {
            return;
        }
        self.key = Some(key);
        for (level, faces) in made(self.size).iter().enumerate() {
            let size = (self.size >> level).max(1);
            for (face, texels) in faces.iter().enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: face as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(texels),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size * 8),
                        rows_per_image: Some(size),
                    },
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half_to_f32(h: u16) -> f32 {
        let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = ((h >> 10) & 0x1f) as i32;
        let m = (h & 0x3ff) as f32;
        s * if e == 0 { m * 5.960_464_5e-8 } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    }

    #[test]
    fn halves_round_trip() {
        for v in [0.0f32, 1.0, 0.5, 0.333, 2.75, 1e-5, 100.0, -0.25] {
            assert!((half_to_f32(f16(v)) - v).abs() <= v.abs() * 1e-3 + 1e-6, "{v}");
        }
    }

    #[test]
    fn rough_levels_blur_toward_the_hemisphere_average() {
        let colors = SkyColors {
            zenith: Vec3::new(0.1, 0.3, 0.9),
            horizon: Vec3::new(0.9, 0.6, 0.3),
            ground: Vec3::new(0.1, 0.08, 0.06),
            band: None,
            band_height: 0.315,
        };
        let sky = Sky::Colors(colors);
        let up_sharp = prefilter(&sky, Vec3::Y, 0.0);
        let up_rough = prefilter(&sky, Vec3::Y, 1.0);
        assert!((up_sharp - colors.zenith).length() < 1e-5);
        // A rough lobe pointed up also sees the warm horizon: less blue than the zenith.
        assert!(up_rough.z < up_sharp.z && up_rough.x > up_sharp.x, "{up_rough} vs {up_sharp}");
        let levels = bake(&sky, SIZE);
        assert_eq!(levels.len() as u32, LEVELS);
        assert_eq!(levels[0][2].len() as u32, SIZE * SIZE * 4);
        // The +Y face's centre texel is the zenith colour.
        let c = (SIZE / 2 * SIZE + SIZE / 2) as usize * 4;
        assert!((half_to_f32(levels[0][2][c + 2]) - 0.9).abs() < 0.02);
    }
}
