//! Numbers that look random and are the same everywhere: what the ground's hills and scattered
//! things are laid out by. Only sums, products and square roots, so every machine agrees on them.

/// A stream of numbers from a seed.
#[derive(Clone, Debug)]
pub struct Chance(u64);

impl Chance {
    pub fn new(seed: u32, stream: u32) -> Chance {
        Chance((seed as u64) << 32 ^ (stream as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// The next number, from 0 up to (not with) 1.
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The next number between `lo` and `hi`.
    pub fn between(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ z >> 31
}

/// Smooth noise over the plane, about -1 to 1, with one bump or hollow to a unit.
pub fn noise(seed: u32, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (ix, iy) = (fx as i32, fy as i32);
    let (x, y) = (x - fx, y - fy);
    let corner = |i: i32, j: i32| {
        let cell = (ix.wrapping_add(i) as u32 as u64) << 32 | iy.wrapping_add(j) as u32 as u64;
        let h = mix(cell ^ mix(seed as u64 ^ 0x5851_F42D_4C95_7F2D));
        const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let (gx, gy) =
            [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (D, D), (-D, D), (D, -D), (-D, -D)][(h >> 61) as usize];
        gx * (x - i as f32) + gy * (y - j as f32)
    };
    let ease = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v) = (ease(x), ease(y));
    let near = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u;
    let far = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u;
    (near + (far - near) * v) * std::f32::consts::SQRT_2
}

/// 0 below `lo`, 1 above `hi`, and an even curve between.
pub fn smoothstep(lo: f32, hi: f32, v: f32) -> f32 {
    let t = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_smooth_and_fills_its_range() {
        let (mut lo, mut hi) = (0.0f32, 0.0f32);
        for i in 0..4000 {
            let (x, y) = (i as f32 * 0.137, i as f32 * -0.091);
            let n = noise(7, x, y);
            assert!((noise(7, x + 1e-3, y) - n).abs() < 0.01);
            (lo, hi) = (lo.min(n), hi.max(n));
        }
        assert!((-1.01..-0.6).contains(&lo) && (0.6..=1.01).contains(&hi), "{lo} to {hi}");
        assert_ne!(noise(7, 0.4, 0.7), noise(8, 0.4, 0.7));
    }

    #[test]
    fn chance_is_even_and_the_same_each_time() {
        let mean = |s| {
            let mut c = Chance::new(s, 1);
            (0..10_000).map(|_| c.unit()).sum::<f32>() / 10_000.0
        };
        assert!((mean(3) - 0.5).abs() < 0.02);
        assert_eq!(mean(3), mean(3));
        assert_ne!(mean(3), mean(4));
    }
}
