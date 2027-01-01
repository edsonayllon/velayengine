//! Branches and leaves that swing by themselves in the wind (`Sway::branches`): which pieces a plant's mesh falls
//! into, and where each hangs on the one that carries it.
//!
//! Nothing need be painted for it. Triangles that hang together are a piece; the largest is the trunk, and every other
//! hangs by its point nearest to a piece half as large again. Each vertex is told where its own piece turns and how
//! long that is, and the same of the piece that one hangs on, so a leaf goes along with its branch.

use glam::{IVec3, Vec3};
use rustc_hash::FxHashMap;
use velay_core::mesh::MeshData;

/// Cells along the longest side of the plant that what carries something is looked for by.
const CELLS: f32 = 40.0;
/// How many cells away it may be.
const REACH: i32 = 3;

/// For each vertex of `meshes`, one after another: where its piece turns and how long it is (0: it doesn't), then the
/// same of what that hangs on. `None` for a mesh all in one piece.
pub(crate) fn pieces(meshes: &[&MeshData]) -> Option<Vec<[f32; 4]>> {
    let at: Vec<Vec3> = meshes.iter().flat_map(|m| &m.positions).map(|p| Vec3::from_array(*p)).collect();
    let mut first = 0;
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for m in meshes {
        triangles.extend(m.indices.as_chunks::<3>().0.iter().map(|t| t.map(|i| first + i as usize)));
        first += m.positions.len();
    }
    // Which piece each vertex is of: the least vertex it hangs together with.
    let (lo, hi) = at.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let close = ((hi - lo).max_element() * 1e-5).max(1e-9);
    let mut same: FxHashMap<[i64; 3], usize> = FxHashMap::default();
    let mut of: Vec<usize> = Vec::with_capacity(at.len());
    for (i, p) in at.iter().enumerate() {
        // (Or so near each other that only rounding can have parted them.)
        of.push(*same.entry(((*p - lo) / close).to_array().map(|v| v.round() as i64)).or_insert(i));
    }
    fn root(of: &mut [usize], mut i: usize) -> usize {
        while of[i] != i {
            of[i] = of[of[i]];
            i = of[i];
        }
        i
    }
    for t in &triangles {
        let [a, b, c] = t.map(|i| root(&mut of, i));
        let least = a.min(b).min(c);
        (of[a], of[b], of[c]) = (least, least, least);
    }

    #[derive(Default)]
    struct Piece {
        vertices: Vec<usize>,
        triangles: Vec<[usize; 3]>,
        size: f32,
        pivot: Vec3,
        long: f32,
        on: usize,
    }
    let mut number: FxHashMap<usize, usize> = FxHashMap::default();
    let mut all: Vec<Piece> = Vec::new();
    for t in &triangles {
        let r = root(&mut of, t[0]);
        let n = *number.entry(r).or_insert_with(|| {
            all.push(Piece::default());
            all.len() - 1
        });
        all[n].triangles.push(*t);
    }
    if all.len() < 2 {
        return None;
    }
    for i in 0..at.len() {
        // (A vertex no triangle has is of none.)
        if let Some(n) = number.get(&root(&mut of, i)) {
            all[*n].vertices.push(i);
        }
    }
    let span = |v: &[usize]| {
        let (lo, hi) =
            v.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), i| (lo.min(at[*i]), hi.max(at[*i])));
        (lo, hi)
    };
    for p in &mut all {
        let own = span(&p.vertices);
        p.size = own.0.distance(own.1);
    }
    let cell = (hi - lo).max_element() / CELLS;
    if !(cell > 0.0 && cell.is_finite()) {
        return None;
    }
    all.sort_by(|a, b| b.size.total_cmp(&a.size));

    // The largest first, so that what may carry a piece has been laid out in the grid before it is asked.
    let key = |p: Vec3| ((p - lo) / cell).floor().as_ivec3();
    let mut grid: FxHashMap<IVec3, Vec<(Vec3, usize)>> = FxHashMap::default();
    let mut laid = 0;
    for n in 1..all.len() {
        while laid < n && all[laid].size >= all[n].size * 1.5 {
            for t in &all[laid].triangles {
                // Points over it, no further apart than half a cell.
                let [a, b, c] = t.map(|i| at[i]);
                let long = (b - a).length().max((c - a).length()).max((c - b).length());
                let steps = ((long / cell * 2.0).ceil() as usize).clamp(1, 2 * CELLS as usize);
                for i in 0..=steps {
                    for j in 0..=steps - i {
                        let p = a + (b - a) * (i as f32 / steps as f32) + (c - a) * (j as f32 / steps as f32);
                        let here = grid.entry(key(p)).or_default();
                        if here.len() < 64 {
                            here.push((p, laid));
                        }
                    }
                }
            }
            laid += 1;
        }
        let near = |v: Vec3| {
            let middle = key(v);
            let mut best: Option<(f32, usize)> = None;
            for ring in 0..=REACH {
                // (What is found a ring further out can't be nearer than that.)
                if best.is_some_and(|b| b.0 <= (ring - 1).max(0) as f32 * cell) {
                    break;
                }
                for x in -ring..=ring {
                    for y in -ring..=ring {
                        for z in -ring..=ring {
                            if x.abs().max(y.abs()).max(z.abs()) != ring {
                                continue;
                            }
                            for (p, of) in grid.get(&(middle + IVec3::new(x, y, z))).into_iter().flatten() {
                                let d = p.distance(v);
                                if best.is_none_or(|b| d < b.0) {
                                    best = Some((d, *of));
                                }
                            }
                        }
                    }
                }
            }
            best
        };
        // (A few hundred of a large piece's vertices say well enough where it begins.)
        let every = all[n].vertices.len().div_ceil(400);
        let found: Vec<(f32, usize, Vec3)> = (all[n].vertices.iter().step_by(every))
            .filter_map(|i| near(at[*i]).map(|(d, of)| (d, of, at[*i])))
            .collect();
        let Some(best) = found.iter().min_by(|a, b| a.0.total_cmp(&b.0)).copied() else { continue };
        // The middle of its end: both corners of a leaf's stalk, the ring of a branch.
        let end: Vec<Vec3> = found.iter().filter(|f| f.0 <= best.0 + all[n].size * 0.04).map(|f| f.2).collect();
        let pivot = end.iter().sum::<Vec3>() / end.len() as f32;
        let long = all[n].vertices.iter().map(|i| at[*i].distance(pivot)).fold(0.0, f32::max);
        (all[n].pivot, all[n].long, all[n].on) = (pivot, long, best.1);
    }
    let told = |n: usize| all[n].pivot.extend(all[n].long).to_array();
    let mut out = vec![[0.0; 4]; at.len() * 2];
    for (n, p) in all.iter().enumerate() {
        for i in &p.vertices {
            (out[i * 2], out[i * 2 + 1]) = (told(n), if p.long > 0.0 { told(p.on) } else { [0.0; 4] });
        }
    }
    out.iter().any(|v| v[3] > 0.0).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube from `a` to `b` with `n` rings, and a card that stands on `at`.
    fn tube(a: Vec3, b: Vec3, radius: f32, n: usize) -> MeshData {
        let mut m = MeshData::default();
        let (x, y) = (b - a).normalize().any_orthonormal_pair();
        for r in 0..=n {
            for s in 0..8 {
                let (sin, cos) = (s as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                let out = x * cos + y * sin;
                m.positions.push((a.lerp(b, r as f32 / n as f32) + out * radius).to_array());
                m.normals.push(out.to_array());
            }
        }
        for r in 0..n as u32 {
            for s in 0..8u32 {
                let (p, q) = (r * 8 + s, r * 8 + (s + 1) % 8);
                m.indices.extend([p, q, p + 8, q, q + 8, p + 8]);
            }
        }
        m
    }

    fn card(at: Vec3, to: Vec3) -> MeshData {
        let side = Vec3::new(0.0, 0.0, 0.05);
        MeshData {
            positions: [at - side, at + side, to + side, to - side].map(|p| p.to_array()).to_vec(),
            normals: vec![[0.0, 1.0, 0.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        }
    }

    #[test]
    fn a_leaf_hangs_on_its_branch_and_that_on_the_trunk() {
        let trunk = tube(Vec3::ZERO, Vec3::new(0.0, 5.0, 0.0), 0.15, 2);
        let branch = tube(Vec3::new(0.1, 3.0, 0.0), Vec3::new(2.0, 3.6, 0.0), 0.05, 2);
        let leaf = card(Vec3::new(1.5, 3.47, 0.0), Vec3::new(1.6, 3.75, 0.0));
        let out = pieces(&[&leaf, &trunk, &branch]).unwrap();
        let of = |v: usize| (out[v * 2], out[v * 2 + 1]);
        let near = |p: [f32; 4], to: Vec3| Vec3::new(p[0], p[1], p[2]).distance(to);
        let (own, on) = of(0);
        assert!(near(own, Vec3::new(1.5, 3.47, 0.0)) < 0.03 && (0.25..0.4).contains(&own[3]), "{own:?}");
        assert!(near(on, Vec3::new(0.1, 3.0, 0.0)) < 0.08 && (1.8..2.1).contains(&on[3]), "{on:?}");
        assert_eq!(of(4 + 3), ([0.0; 4], [0.0; 4]), "the trunk stands");
        let (own, trunk) = of(4 + 24 + 5);
        assert_eq!((own, trunk), (on, [0.0; 4]));
        assert!(pieces(&[&tube(Vec3::ZERO, Vec3::Y, 0.1, 3)]).is_none(), "one piece has nothing to swing");
    }
}
