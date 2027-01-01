//! Blue noise: a square of numbers from 0 to 1, each as far as can be from the others like it, so that what is left
//! of too few samples a pixel is a fine even grain, which a small blur takes out, and no blotches. Made by void and
//! cluster (Ulichney 1993).

/// Its side.
pub(crate) const SIDE: usize = 64;
const ALL: usize = SIDE * SIDE;

/// How crowded every place is by the points there are, in a square that goes round at its edges.
struct Crowd {
    near: Vec<f32>,
    has: Vec<bool>,
    felt: Vec<f32>,
}

impl Crowd {
    fn new() -> Crowd {
        let round = |d: usize| d.min(SIDE - d) as f32;
        let near = (0..ALL)
            .map(|i| {
                let (x, y) = (round(i % SIDE), round(i / SIDE));
                (-(x * x + y * y) / (2.0 * 1.9 * 1.9)).exp()
            })
            .collect();
        Crowd { near, has: vec![false; ALL], felt: vec![0.0; ALL] }
    }

    fn set(&mut self, at: usize, has: bool) {
        self.has[at] = has;
        let sign = if has { 1.0 } else { -1.0 };
        let (x, y) = (at % SIDE, at / SIDE);
        for (j, row) in self.felt.chunks_mut(SIDE).enumerate() {
            let near = &self.near[(j + SIDE - y) % SIDE * SIDE..][..SIDE];
            for (i, felt) in row.iter_mut().enumerate() {
                *felt += sign * near[(i + SIDE - x) % SIDE];
            }
        }
    }

    /// The most crowded point there is.
    fn tightest(&self) -> usize {
        let of = (0..ALL).filter(|&i| self.has[i]);
        of.reduce(|a, b| if self.felt[b] > self.felt[a] { b } else { a }).unwrap_or(0)
    }

    /// The emptiest place without one.
    fn emptiest(&self) -> usize {
        let of = (0..ALL).filter(|&i| !self.has[i]);
        of.reduce(|a, b| if self.felt[b] < self.felt[a] { b } else { a }).unwrap_or(0)
    }
}

/// The square, a byte each, row by row. The same each time.
pub(crate) fn noise() -> Vec<u8> {
    let mut first = Crowd::new();
    // A tenth of the places by chance, then spread out until nothing is gained by moving one.
    let (mut seed, few) = (0x2545_f491u32, ALL / 10);
    let mut put = 0;
    while put < few {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let at = seed as usize % ALL;
        if !first.has[at] {
            first.set(at, true);
            put += 1;
        }
    }
    for _ in 0..ALL {
        let from = first.tightest();
        first.set(from, false);
        let to = first.emptiest();
        first.set(to, true);
        if to == from {
            break;
        }
    }
    // Their order: of those, the most crowded is the last; then each next one goes where it is emptiest.
    let mut order = vec![0usize; ALL];
    let mut then = Crowd { near: first.near.clone(), has: first.has.clone(), felt: first.felt.clone() };
    for rank in (0..few).rev() {
        let at = first.tightest();
        first.set(at, false);
        order[at] = rank;
    }
    for rank in few..ALL {
        let at = then.emptiest();
        then.set(at, true);
        order[at] = rank;
    }
    order.into_iter().map(|rank| (rank * 256 / ALL) as u8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number as often, and the mean of any small patch near the mean of all: what white noise isn't.
    #[test]
    fn small_patches_of_it_are_even() {
        let n = noise();
        let mut times = [0; 256];
        n.iter().for_each(|v| times[*v as usize] += 1);
        assert!(times.iter().all(|t| *t == ALL / 256), "{times:?}");
        let mut off = 0.0f64;
        for i in 0..ALL {
            let sum: f64 =
                (0..16).map(|k| n[(i / SIDE + k / 4) % SIDE * SIDE + (i % SIDE + k % 4) % SIDE] as f64).sum();
            off += (sum / 16.0 - 127.5).powi(2);
        }
        // (A patch of 16 numbers by chance strays by 74 / 4 on average.)
        let strays = (off / ALL as f64).sqrt();
        assert!(strays < 10.0, "{strays}");
    }
}
