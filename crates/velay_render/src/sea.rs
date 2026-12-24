//! A sea's surface (`Waves::sea`): Tessendorf's method. A square of water that repeats is made of
//! thousands of waves, each as strong as wind raises water of its length (JONSWAP) and running at
//! its own speed, and a Fourier transform adds them up afresh each frame.

use glam::Vec2;
use std::f32::consts::TAU;
use velay_core::Waves;

/// Points along a side of the square.
pub(crate) const N: usize = 128;
/// Metres a second squared.
pub(crate) const GRAVITY: f32 = 9.81;
/// The longest waves along a side of the square.
const LONGEST: f32 = 6.0;

/// A complex number.
type C = Vec2;

fn mul(a: C, b: C) -> C {
    C::new(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x)
}

pub(crate) struct Sea {
    made_from: Waves,
    /// Metres along a side of the square.
    pub side: f32,
    /// Each wave's strength and place at the start.
    start: Vec<C>,
    /// Which way each runs and how short it is, 2 pi over its length.
    k: Vec<Vec2>,
    /// How far the crests are drawn together.
    choppy: f32,
    /// The turns a transform is made of.
    turns: Vec<C>,
}

/// A number from 0 to 1 that `i` always gives.
fn chance(i: u32) -> f32 {
    let mut h = i.wrapping_mul(0x9E37_79B1) ^ 0x5bd1_e995;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    ((h >> 8) as f32 + 0.5) / 16_777_216.0
}

impl Sea {
    pub fn new(w: &Waves) -> Sea {
        let length = w.length.max(0.1);
        let side = length * LONGEST;
        let (sin, cos) = w.heading_deg.to_radians().sin_cos();
        let heading = Vec2::new(cos, sin);
        let peak = (GRAVITY * TAU / length).sqrt();
        let (mut start, mut ks) = (Vec::with_capacity(N * N), Vec::with_capacity(N * N));
        for i in 0..N * N {
            let place = |v: usize| (v as f32) - if v >= N / 2 { N as f32 } else { 0.0 };
            let k = Vec2::new(place(i % N), place(i / N)) * TAU / side;
            let far = k.length();
            ks.push(k);
            // (The shortest stand between two points either way and would jump about.)
            if far == 0.0 || i % N == N / 2 || i / N == N / 2 {
                start.push(C::ZERO);
                continue;
            }
            let speed = (GRAVITY * far).sqrt();
            let near = if speed <= peak { 0.07 } else { 0.09 };
            let r = (-(speed - peak).powi(2) / (2.0 * (near * peak).powi(2))).exp();
            let energy = speed.powi(-5) * (-1.25 * (peak / speed).powi(4)).exp() * 3.3f32.powf(r);
            // Most run with the wind, few across it and none against it.
            let along = (k.dot(heading) / far).max(0.0);
            // From a share of the sea's frequencies to a share of this square's waves.
            let strength = (energy * along.powi(4) * GRAVITY / (2.0 * speed) / far).sqrt();
            let (a, b) = (chance(i as u32 * 2), chance(i as u32 * 2 + 1));
            start.push(C::from_angle(TAU * b) * (-2.0 * a.ln()).sqrt() * strength);
        }
        // As high as asked: the significant height of a sea is four times how far it strays from
        // level on average.
        let sum = |f: &dyn Fn(Vec2) -> f32| -> f32 {
            start.iter().zip(&ks).map(|(s, k)| s.length_squared() * f(*k)).sum::<f32>() * 2.0
        };
        let scale = w.height.max(0.0) / (4.0 * sum(&|_| 1.0).sqrt()).max(1e-12);
        let steep = sum(&|k| k.length_squared()).sqrt() * scale;
        start.iter_mut().for_each(|s| *s *= scale);
        let sharp = w.choppy.clamp(0.0, 1.0);
        Sea {
            made_from: *w,
            side,
            start,
            k: ks,
            choppy: (sharp * 1.5).min(sharp * 0.6 / steep.max(1e-6)),
            turns: (0..N / 2).map(|i| C::from_angle(TAU * i as f32 / N as f32)).collect(),
        }
    }

    /// Whether this is the sea of `w`.
    pub fn is_of(&self, w: &Waves) -> bool {
        self.made_from == *w
    }

    /// The square `seconds` on: two layers of points, how far each has moved (x, up, z) with how
    /// much the water is drawn together there (1 level, 0 breaking), then its slope along x and z.
    pub fn at(&self, seconds: f64) -> [Vec<[f32; 4]>; 2] {
        // Two real fields go through each transform, one in each part of the number.
        let mut fields = [vec![C::ZERO; N * N], vec![C::ZERO; N * N], vec![C::ZERO; N * N]];
        let i_times = |c: C| C::new(-c.y, c.x);
        for i in 0..N * N {
            let k = self.k[i];
            let far = k.length();
            if far == 0.0 {
                continue;
            }
            let back = (N - i / N) % N * N + (N - i % N) % N;
            let (s, r) = (self.start[i], self.start[back]);
            let turned = ((GRAVITY * far).sqrt() as f64 * seconds).rem_euclid(std::f64::consts::TAU) as f32;
            // Runs toward `k`: its place falls behind as time goes on.
            let turn = C::from_angle(-turned);
            let h = mul(s, turn) + mul(C::new(r.x, -r.y), C::new(turn.x, -turn.y));
            let d = k / far * self.choppy;
            // The way to the crest is i k/|k| h, the slope i k h, and the drawing together
            // 1 - the change of the first along itself: -choppy |k| h.
            let (dx, dz) = (i_times(h) * d.x, i_times(h) * d.y);
            let (sx, sz) = (i_times(h) * k.x, i_times(h) * k.y);
            fields[0][i] = h + i_times(dx);
            fields[1][i] = dz + i_times(h * -(far * self.choppy));
            fields[2][i] = sx + i_times(sz);
        }
        for f in &mut fields {
            self.transform(f);
        }
        let [a, b, c] = &fields;
        [
            (0..N * N).map(|i| [a[i].y, a[i].x, b[i].x, 1.0 + b[i].y]).collect(),
            (0..N * N).map(|i| [c[i].x, c[i].y, 0.0, 0.0]).collect(),
        ]
    }

    /// Adds the waves in `f` up at every point, across and then down.
    fn transform(&self, f: &mut [C]) {
        for row in f.as_chunks_mut::<N>().0 {
            self.line(row);
        }
        let mut column = [C::ZERO; N];
        for x in 0..N {
            for (y, c) in column.iter_mut().enumerate() {
                *c = f[y * N + x];
            }
            self.line(&mut column);
            for (y, c) in column.iter().enumerate() {
                f[y * N + x] = *c;
            }
        }
    }

    fn line(&self, v: &mut [C; N]) {
        let bits = N.trailing_zeros();
        for i in 0..N {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < N {
            let step = N / 2 / half;
            for start in (0..N).step_by(half * 2) {
                for j in 0..half {
                    let odd = mul(v[start + j + half], self.turns[j * step]);
                    let even = v[start + j];
                    (v[start + j], v[start + j + half]) = (even + odd, even - odd);
                }
            }
            half *= 2;
        }
    }
}

/// One of the eight waves of a pool or lake.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wave {
    /// Which way it runs.
    pub way: Vec2,
    /// 2 pi over its length.
    pub k: f32,
    /// Metres from level to its crest.
    pub high: f32,
    /// How far along it is, in turns of the circle.
    pub phase: f32,
}

/// The waves of `w` at `seconds` (Gerstner's), and how far their crests are drawn together.
pub(crate) fn gerstner(w: &Waves, seconds: f64) -> ([Wave; 8], f32) {
    // No two in step for long, and none quite along another.
    const LENGTHS: [f32; 8] = [1.0, 0.77, 0.61, 0.47, 0.37, 0.29, 0.23, 0.18];
    const ASIDE: [f32; 8] = [0.0, 21.0, -17.0, 38.0, -34.0, 12.0, -52.0, 57.0];
    let total: f32 = LENGTHS.iter().sum();
    let length = w.length.max(0.1);
    let mut steep = 0.0;
    let waves = std::array::from_fn(|i| {
        let k = TAU / (length * LENGTHS[i]);
        let high = w.height.max(0.0) * 0.5 * LENGTHS[i] / total;
        steep += high * k;
        let (sin, cos) = (w.heading_deg + ASIDE[i]).to_radians().sin_cos();
        let phase = ((GRAVITY * k).sqrt() as f64 * seconds + i as f64 * 2.4).rem_euclid(std::f64::consts::TAU);
        Wave { way: Vec2::new(cos, sin), k, high, phase: phase as f32 }
    });
    let sharp = w.choppy.clamp(0.0, 1.0);
    // Never so far that the water folds through itself.
    (waves, (sharp * 1.5).min(0.95 / steep.max(1e-6)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn waves() -> Waves {
        Waves { height: 2.0, length: 30.0, heading_deg: 30.0, choppy: 0.6, speed: 1.0, sea: true }
    }

    /// The transform against the sum it stands for.
    #[test]
    fn the_transform_adds_up_every_wave() {
        let sea = Sea::new(&waves());
        let mut line = [C::ZERO; N];
        line[3] = C::new(0.5, 0.25);
        line[N - 7] = C::new(-0.125, 1.0);
        let from = line;
        sea.line(&mut line);
        for (x, got) in line.iter().enumerate() {
            let want: C =
                from.iter().enumerate().map(|(k, c)| mul(*c, C::from_angle(TAU * (k * x % N) as f32 / N as f32))).sum();
            assert!((*got - want).length() < 1e-4, "{x}: {got} for {want}");
        }
    }

    #[test]
    fn a_sea_is_as_high_as_asked_and_its_slopes_are_its_own() {
        let sea = Sea::new(&waves());
        let [moved, slopes] = sea.at(12.5);
        let mean = |f: &dyn Fn(usize) -> f32| (0..N * N).map(f).sum::<f32>() / (N * N) as f32;
        let level = mean(&|i| moved[i][1]);
        let high = 4.0 * mean(&|i| (moved[i][1] - level).powi(2)).sqrt();
        assert!((1.3..2.7).contains(&high), "2 m asked, {high} given");
        // The slope against the step from one point to the next.
        let step = sea.side / N as f32;
        let (mut both, mut rises, mut all) = (0.0, 0.0, 0.0);
        for y in 0..N {
            for x in 0..N {
                let at = |x: usize| moved[y * N + x % N][1];
                let rise = (at(x + 1) - at(x + N - 1)) / (2.0 * step);
                both += rise * slopes[y * N + x][0];
                rises += rise * rise;
                all += slopes[y * N + x][0].powi(2);
            }
        }
        // (Steps miss some of the shortest waves' steepness.)
        let alike = both / (rises * all).sqrt();
        assert!(alike > 0.9 && rises < all, "alike {alike}, {rises} of {all}");
        assert_eq!(moved, Sea::new(&waves()).at(12.5)[0], "the same sea every time");
    }

    /// The crest seen now is farther along `heading_deg` a moment later.
    #[test]
    fn a_sea_runs_the_way_it_is_told() {
        let mut w = waves();
        w.heading_deg = 0.0;
        let sea = Sea::new(&w);
        let ([now, _], [soon, _]) = (sea.at(3.0), sea.at(3.5));
        let alike = |by: isize| -> f32 {
            (0..N * N)
                .map(|i| {
                    let x = (i % N) as isize - by;
                    now[i / N * N + x.rem_euclid(N as isize) as usize][1] * soon[i][1]
                })
                .sum()
        };
        assert!(alike(2) > alike(-2), "{} on, {} back", alike(2), alike(-2));
    }

    #[test]
    fn waves_never_fold_and_are_never_higher_than_asked() {
        for choppy in [0.0, 0.5, 1.0] {
            let (w, draw) = gerstner(&Waves { height: 3.0, length: 6.0, choppy, ..Default::default() }, 1e6);
            assert!(draw * w.iter().map(|w| w.high * w.k).sum::<f32>() <= 0.951);
            assert!((w.iter().map(|w| w.high).sum::<f32>() - 1.5).abs() < 1e-4);
        }
    }
}
