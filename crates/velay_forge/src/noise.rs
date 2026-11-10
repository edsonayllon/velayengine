//! Deterministic gradient noise. Everything is a pure function of position and seed (no global
//! tables, no RNG state), so the same params forge the same bytes on every machine.

use glam::{Vec2, Vec3};

/// A 32-bit integer hash (lowbias32), good avalanche for lattice hashing.
#[inline]
pub fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    hash(
        (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (z as u32).wrapping_mul(0xcb1a_b31f)
            ^ seed.wrapping_mul(0x1656_67b1),
    )
}

/// Uniform float in 0..1 from a hash.
#[inline]
pub fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn grad3(h: u32, d: Vec3) -> f32 {
    // 12 edge directions of a cube, the classic improved-Perlin set.
    match h % 12 {
        0 => d.x + d.y,
        1 => -d.x + d.y,
        2 => d.x - d.y,
        3 => -d.x - d.y,
        4 => d.x + d.z,
        5 => -d.x + d.z,
        6 => d.x - d.z,
        7 => -d.x - d.z,
        8 => d.y + d.z,
        9 => -d.y + d.z,
        10 => d.y - d.z,
        _ => -d.y - d.z,
    }
}

/// 3D gradient noise in roughly -1..1.
pub fn perlin3(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let u = Vec3::new(fade(f.x), fade(f.y), fade(f.z));
    let mut acc = [0.0f32; 8];
    for (k, a) in acc.iter_mut().enumerate() {
        let (dx, dy, dz) = ((k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32);
        *a = grad3(hash3(x + dx, y + dy, z + dz, seed), f - Vec3::new(dx as f32, dy as f32, dz as f32));
    }
    let lx = |a: f32, b: f32| a + (b - a) * u.x;
    let x00 = lx(acc[0], acc[1]);
    let x10 = lx(acc[2], acc[3]);
    let x01 = lx(acc[4], acc[5]);
    let x11 = lx(acc[6], acc[7]);
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    (y0 + (y1 - y0) * u.z) * 0.95
}

/// Fractal sum of [`perlin3`] octaves (lacunarity 2, gain 0.5), normalised to about -1..1.
pub fn fbm3(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut freq) = (0.0, 1.0, 0.0, 1.0);
    for o in 0..octaves.max(1) {
        sum += perlin3(p * freq, seed.wrapping_add(o * 101)) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

/// Ridged fractal noise in 0..1: sharp crests where the gradient noise crosses zero (veins,
/// ridges, fibres), each octave weighted by the one before so crests stay crisp.
pub fn ridged3(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut freq, mut weight) = (0.0, 1.0, 0.0, 1.0, 1.0f32);
    for o in 0..octaves.max(1) {
        let r = 1.0 - perlin3(p * freq, seed.wrapping_add(o * 131)).abs();
        let r = r * r * weight;
        weight = r.clamp(0.0, 1.0);
        sum += r * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

/// Cellular (Worley) noise: distances from `p` to the nearest and second-nearest of one jittered
/// point per unit cell. `f2 - f1` is 0 on the borders between cells (cracks, cobble joints) and
/// `f1` is 0 at the points (pits, pores).
pub fn worley3(p: Vec3, seed: u32) -> (f32, f32) {
    let i = p.floor();
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let (mut f1, mut f2) = (f32::MAX, f32::MAX);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let h = hash3(x + dx, y + dy, z + dz, seed);
                let jitter = Vec3::new(unit(h), unit(hash(h ^ 0x9e37_79b9)), unit(hash(h ^ 0x85eb_ca6b)));
                let d = (i + Vec3::new(dx as f32, dy as f32, dz as f32) + jitter - p).length();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f1, f2)
}

#[inline]
fn grad2(h: u32, d: Vec2) -> f32 {
    let a = unit(h) * std::f32::consts::TAU;
    d.x * a.cos() + d.y * a.sin()
}

/// 2D gradient noise that repeats every `period` lattice cells, for seamless textures.
pub fn perlin2_periodic(p: Vec2, period: i32, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let per = period.max(1);
    let (x0, y0) = ((i.x as i32).rem_euclid(per), (i.y as i32).rem_euclid(per));
    let (x1, y1) = ((x0 + 1) % per, (y0 + 1) % per);
    let u = Vec2::new(fade(f.x), fade(f.y));
    let g = |x: i32, y: i32, d: Vec2| grad2(hash3(x, y, 0, seed), d);
    let a = g(x0, y0, f);
    let b = g(x1, y0, f - Vec2::X);
    let c = g(x0, y1, f - Vec2::Y);
    let d = g(x1, y1, f - Vec2::ONE);
    let top = a + (b - a) * u.x;
    let bot = c + (d - c) * u.x;
    (top + (bot - top) * u.y) * 1.4
}

/// Seamless fractal noise over the unit square (`uv` in 0..1), `base` cells across at octave 0.
pub fn fbm2_tile(uv: Vec2, base: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    let mut cells = base.max(1);
    for o in 0..octaves.max(1) {
        sum += perlin2_periodic(uv * cells as f32, cells, seed.wrapping_add(o * 977)) * amp;
        norm += amp;
        amp *= 0.5;
        cells *= 2;
    }
    sum / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_bounded_and_deterministic() {
        for i in 0..1000 {
            let p = Vec3::new(i as f32 * 0.37, i as f32 * 0.11, i as f32 * 0.73);
            let v = perlin3(p, 3);
            assert!((-1.01..=1.01).contains(&v));
            assert_eq!(v, perlin3(p, 3));
        }
    }

    #[test]
    fn periodic_noise_wraps() {
        for i in 0..50 {
            let y = i as f32 / 50.0;
            let a = fbm2_tile(Vec2::new(0.0, y), 4, 3, 1);
            let b = fbm2_tile(Vec2::new(1.0, y), 4, 3, 1);
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
