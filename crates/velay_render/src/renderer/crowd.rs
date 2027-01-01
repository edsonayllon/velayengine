//! The lamps past those a frame lights by hand. A frame's uniforms hold the 24 lights that matter
//! most to it, and each thing drawn knows which of them reach it; a street at night has hundreds
//! more. Those stand here, in cells of space (a cube about as wide as a lamp reaches), so a point
//! asks only the cell it is in and pays for the few lamps near it, however many there are.
//!
//! Cells are found by a hash of where they are, not laid over a box: the lamps of a town need no
//! more room than those of a room, and the camera, a mirror and the light between near surfaces
//! read the same lists. A bucket two cells share lists the lamps of both, and a lamp out of range
//! adds nothing.

use super::GpuLight;
use glam::Vec3;

/// Most lamps kept here.
pub(super) const MOST: usize = 1000;
/// Buckets the cells fall into. Matches `CROWD_BUCKETS` in scene.wgsl.
const BUCKETS: usize = 16384;
/// About how many entries the lists may have together before the cells are made wider.
const ENTRIES: f32 = 120_000.0;

/// The lamps of one frame and which cells they reach.
#[derive(Default)]
pub(super) struct Crowd {
    lamps: Vec<GpuLight>,
    /// For each bucket where its list begins, one more for where the last ends, then the lists.
    cells: Vec<u32>,
    /// 1 / a cell's side in metres (0 with no lamps).
    per_metre: f32,
    entries: Vec<(u32, u32)>,
}

fn bucket(x: i32, y: i32, z: i32) -> usize {
    let h =
        (x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663) ^ (z as u32).wrapping_mul(83_492_791);
    (h ^ (h >> 15)) as usize % BUCKETS
}

impl Crowd {
    /// Takes this frame's lamps, and says whether anything about them changed since the last.
    pub fn set(&mut self, lamps: impl Iterator<Item = GpuLight>) -> bool {
        let lamps: Vec<GpuLight> = lamps.collect();
        let same = bytemuck::cast_slice::<_, u8>(&lamps) == bytemuck::cast_slice::<_, u8>(&self.lamps);
        if same && !self.cells.is_empty() {
            return false;
        }
        self.lamps = lamps;
        self.sort();
        true
    }

    fn sort(&mut self) {
        // (A little over its range, so that no rounding leaves a lamp out of a cell it touches.)
        let reach = |l: &GpuLight| l.pos_range[3] * 1.001 + 1e-3;
        let mut side = (self.lamps.iter().map(reach).sum::<f32>() / self.lamps.len().max(1) as f32).clamp(0.25, 1e6);
        while self.lamps.iter().map(|l| (2.0 * reach(l) / side + 1.0).powi(3)).sum::<f32>() > ENTRIES {
            side *= 1.25;
        }
        self.per_metre = if self.lamps.is_empty() { 0.0 } else { 1.0 / side };
        self.entries.clear();
        let mut last = vec![u32::MAX; BUCKETS];
        let mut count = vec![0u32; BUCKETS];
        for (i, l) in self.lamps.iter().enumerate() {
            let (at, r) = (Vec3::from_slice(&l.pos_range), reach(l));
            let lo = ((at - r) * self.per_metre).floor().as_ivec3();
            let hi = ((at + r) * self.per_metre).floor().as_ivec3();
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let corner = Vec3::new(x as f32, y as f32, z as f32) * side;
                        if at.clamp(corner, corner + side).distance_squared(at) > r * r {
                            continue;
                        }
                        let b = bucket(x, y, z);
                        // Two of its own cells in one bucket would light a point twice.
                        if last[b] != i as u32 {
                            last[b] = i as u32;
                            count[b] += 1;
                            self.entries.push((b as u32, i as u32));
                        }
                    }
                }
            }
        }
        self.cells.clear();
        let mut next = (BUCKETS + 1) as u32;
        for n in &count {
            self.cells.push(next);
            next += n;
        }
        self.cells.push(next);
        self.cells.resize(next as usize, 0);
        let mut free: Vec<u32> = self.cells[..BUCKETS].to_vec();
        for &(b, i) in &self.entries {
            let at = &mut free[b as usize];
            self.cells[*at as usize] = i;
            *at += 1;
        }
    }

    pub fn lamps(&self) -> &[GpuLight] {
        &self.lamps
    }

    pub fn cells(&self) -> &[u32] {
        &self.cells
    }

    pub fn per_metre(&self) -> f32 {
        self.per_metre
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    /// Wherever a point is, its cell lists every lamp that reaches it, once.
    #[test]
    fn a_cell_lists_each_lamp_that_reaches_it_once() {
        let mut seed = 7u32;
        let mut any = |lo: f32, hi: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            lo + (hi - lo) * (seed >> 8) as f32 / 16_777_216.0
        };
        let mut lamps: Vec<GpuLight> = (0..600)
            .map(|_| GpuLight {
                pos_range: [any(-200.0, 200.0), any(-10.0, 30.0), any(-200.0, 200.0), any(1.0, 12.0)],
                ..GpuLight::zeroed()
            })
            .collect();
        // One that reaches over half the town among them.
        lamps[17].pos_range[3] = 250.0;
        let mut c = Crowd::default();
        assert!(c.set(lamps.iter().copied()));
        assert!(!c.set(lamps.iter().copied()), "the same lamps are not sorted again");
        assert!(c.cells().len() < BUCKETS + 1 + ENTRIES as usize);
        let mut met = 0;
        for _ in 0..4000 {
            let p = Vec3::new(any(-210.0, 210.0), any(-20.0, 40.0), any(-210.0, 210.0));
            let q = (p * c.per_metre()).floor().as_ivec3();
            let b = bucket(q.x, q.y, q.z);
            let list = &c.cells()[c.cells()[b] as usize..c.cells()[b + 1] as usize];
            for (i, l) in lamps.iter().enumerate() {
                let n = list.iter().filter(|&&k| k == i as u32).count();
                assert!(n <= 1, "listed {n} times");
                if Vec3::from_slice(&l.pos_range).distance(p) < l.pos_range[3] {
                    assert_eq!(n, 1, "lamp {i} reaches {p}");
                    met += (i != 17) as u32;
                }
            }
        }
        assert!(met > 300, "{met} of the small ones met");
        assert!(c.set(std::iter::empty()));
        assert_eq!((c.per_metre(), c.lamps().len(), c.cells().len()), (0.0, 0, BUCKETS + 1));
    }
}
