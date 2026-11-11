//! SDF → triangle mesh by surface nets, plus the mesh clean-up passes the forge shares
//! (decimation, compaction, box UVs).
//!
//! Surface nets puts one vertex in every grid cell the surface crosses and joins the four cells
//! around each crossing edge into a quad. Vertices are then projected onto the true surface and
//! take their normal from the field's gradient, so curved forms shade smoothly at modest
//! resolutions. The grid is evaluated sparsely: 8³ blocks that the distance bound proves empty
//! are skipped, which is what makes millimetre voxels on a character affordable.

use crate::sdf::{Compiled, Surf};
use glam::Vec3;
use rayon::prelude::*;
use std::collections::HashMap;
use velay_core::mesh::MeshData;

const B: usize = 8;

/// A meshed field: geometry plus the material sampled at each vertex.
pub struct Meshed {
    pub mesh: MeshData,
    pub surfs: Vec<Surf>,
}

struct BlockOut {
    /// (cell key, position)
    verts: Vec<(u64, Vec3)>,
    /// (axis, grid point key, inside at the start point)
    edges: Vec<(u8, [usize; 3], bool)>,
}

/// Meshes the field inside `[lo, hi]` with cubic cells of size `voxel`.
pub fn mesh_sdf(c: &Compiled, lo: Vec3, hi: Vec3, voxel: f32) -> Meshed {
    let voxel = voxel.max(1e-4);
    let lo = lo - Vec3::splat(voxel * 2.0);
    let hi = hi + Vec3::splat(voxel * 2.0);
    let n = ((hi - lo) / voxel).ceil().as_uvec3();
    let n = [n.x as usize, n.y as usize, n.z as usize];
    let nb = [n[0].div_ceil(B), n[1].div_ceil(B), n[2].div_ceil(B)];
    let lip = c.sdf.lipschitz().max(1.0);
    let half_diag = (3.0f32).sqrt() * B as f32 * 0.5 * voxel;
    let gp = |i: usize, j: usize, k: usize| lo + Vec3::new(i as f32, j as f32, k as f32) * voxel;
    let key = |i: usize, j: usize, k: usize| (i + (n[0] + 1) * (j + (n[1] + 1) * k)) as u64;

    let blocks: Vec<[usize; 3]> =
        (0..nb[2]).flat_map(|z| (0..nb[1]).flat_map(move |y| (0..nb[0]).map(move |x| [x, y, z]))).collect();

    let outs: Vec<BlockOut> = blocks
        .par_iter()
        .filter_map(|&[bx, by, bz]| {
            let o = [bx * B, by * B, bz * B];
            let center = gp(o[0], o[1], o[2]) + Vec3::splat(B as f32 * 0.5 * voxel);
            if c.sdf.dist(center).abs() / lip > half_diag + voxel {
                return None;
            }
            // Sample the block's (B+1)³ grid points.
            const S: usize = B + 1;
            let mut v = [0.0f32; S * S * S];
            for k in 0..S {
                for j in 0..S {
                    for i in 0..S {
                        let (gi, gj, gk) = ((o[0] + i).min(n[0]), (o[1] + j).min(n[1]), (o[2] + k).min(n[2]));
                        v[i + S * (j + S * k)] = c.sdf.dist(gp(gi, gj, gk));
                    }
                }
            }
            let at = |i: usize, j: usize, k: usize| v[i + S * (j + S * k)];
            let mut out = BlockOut { verts: Vec::new(), edges: Vec::new() };
            for k in 0..B {
                for j in 0..B {
                    for i in 0..B {
                        let (gi, gj, gk) = (o[0] + i, o[1] + j, o[2] + k);
                        if gi >= n[0] || gj >= n[1] || gk >= n[2] {
                            continue;
                        }
                        // Edges from this cell's min corner (each edge owned by one cell).
                        let d0 = at(i, j, k);
                        for (axis, (di, dj, dk)) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)].into_iter().enumerate() {
                            let d1 = at(i + di, j + dj, k + dk);
                            if (d0 < 0.0) != (d1 < 0.0) {
                                out.edges.push((axis as u8, [gi, gj, gk], d0 < 0.0));
                            }
                        }
                        // Cell vertex: mean of the edge crossings.
                        let mut corners = [0.0f32; 8];
                        let mut inside = 0;
                        for (ci, cv) in corners.iter_mut().enumerate() {
                            *cv = at(i + (ci & 1), j + ((ci >> 1) & 1), k + ((ci >> 2) & 1));
                            inside += (*cv < 0.0) as u32;
                        }
                        if inside == 0 || inside == 8 {
                            continue;
                        }
                        let mut sum = Vec3::ZERO;
                        let mut cnt = 0.0;
                        for (a, b) in CELL_EDGES {
                            let (da, db) = (corners[a], corners[b]);
                            if (da < 0.0) != (db < 0.0) {
                                let t = da / (da - db);
                                sum += corner(a).lerp(corner(b), t);
                                cnt += 1.0;
                            }
                        }
                        let local = sum / cnt;
                        out.verts.push((key(gi, gj, gk), gp(gi, gj, gk) + local * voxel));
                    }
                }
            }
            Some(out)
        })
        .collect();

    // Number vertices in block order (deterministic), then refine them in parallel.
    let mut index: HashMap<u64, u32> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();
    for o in &outs {
        for &(k, p) in &o.verts {
            index.insert(k, positions.len() as u32);
            positions.push(p);
        }
    }
    let h = voxel * 0.25;
    let grad = |p: Vec3| {
        Vec3::new(
            c.sdf.dist(p + Vec3::X * h) - c.sdf.dist(p - Vec3::X * h),
            c.sdf.dist(p + Vec3::Y * h) - c.sdf.dist(p - Vec3::Y * h),
            c.sdf.dist(p + Vec3::Z * h) - c.sdf.dist(p - Vec3::Z * h),
        ) / (2.0 * h)
    };
    let refined: Vec<(Vec3, Vec3, Surf)> = positions
        .par_iter()
        .map(|&p0| {
            // Newton steps onto the surface, kept near the original cell to avoid folds.
            let mut p = p0;
            for _ in 0..3 {
                let d = c.sdf.dist(p);
                let g = grad(p);
                let gl = g.length_squared();
                if gl < 1e-12 {
                    break;
                }
                p -= g * (d / gl);
                p = p.clamp(p0 - Vec3::splat(voxel * 0.75), p0 + Vec3::splat(voxel * 0.75));
            }
            let nrm = grad(p).normalize_or(Vec3::Y);
            let (_, s) = c.sample(p);
            (p, nrm, s)
        })
        .collect();

    let mut mesh = MeshData::default();
    let mut surfs = Vec::with_capacity(refined.len());
    for (p, nrm, s) in refined {
        mesh.positions.push(p.to_array());
        mesh.normals.push(nrm.to_array());
        surfs.push(s);
    }
    for o in &outs {
        for &(axis, [i, j, k], inside_first) in &o.edges {
            let a = axis as usize;
            let (u, v) = ((a + 1) % 3, (a + 2) % 3);
            let p = [i, j, k];
            if p[u] == 0 || p[v] == 0 {
                continue;
            }
            let cell = |du: usize, dv: usize| {
                let mut q = p;
                q[u] -= 1 - du;
                q[v] -= 1 - dv;
                index.get(&key(q[0], q[1], q[2])).copied()
            };
            let (Some(c00), Some(c10), Some(c11), Some(c01)) = (cell(0, 0), cell(1, 0), cell(1, 1), cell(0, 1)) else {
                continue;
            };
            // (c00, c10, c11, c01) winds with normal +axis: right when the start point is inside.
            let quad = if inside_first { [c00, c10, c11, c01] } else { [c00, c01, c11, c10] };
            let pos = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
            // Split along the shorter diagonal for better-shaped triangles.
            if pos(quad[0]).distance_squared(pos(quad[2])) <= pos(quad[1]).distance_squared(pos(quad[3])) {
                mesh.indices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
            } else {
                mesh.indices.extend([quad[0], quad[1], quad[3], quad[1], quad[2], quad[3]]);
            }
        }
    }
    Meshed { mesh, surfs }
}

const CELL_EDGES: [(usize, usize); 12] =
    [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];

fn corner(c: usize) -> Vec3 {
    Vec3::new((c & 1) as f32, ((c >> 1) & 1) as f32, ((c >> 2) & 1) as f32)
}

/// Reduces a mesh to about `target_triangles`, keeping its silhouette (meshoptimizer's quadric
/// simplifier). Returns the kept vertex indices (into the input) so callers can carry
/// per-vertex data across.
/// On the web (no meshoptimizer) the mesh is kept whole.
pub fn decimate(mesh: &MeshData, target_triangles: usize) -> (MeshData, Vec<u32>) {
    if cfg!(target_arch = "wasm32") || mesh.triangle_count() <= target_triangles || target_triangles < 4 {
        return (mesh.clone(), (0..mesh.positions.len() as u32).collect());
    }
    #[cfg(not(target_arch = "wasm32"))]
    let idx = meshopt::simplify_decoder(
        &mesh.indices,
        &mesh.positions,
        target_triangles * 3,
        // No error cap: the budget is the contract, and the simplifier still removes the
        // cheapest detail first.
        1.0,
        meshopt::SimplifyOptions::None,
        None,
    );
    #[cfg(target_arch = "wasm32")]
    let idx = mesh.indices.clone();
    compact(mesh, &idx)
}

/// Decimates regions of a mesh to separate budgets, so detail goes where it matters (a face
/// keeps its features while a thigh gives up triangles). `region` maps a triangle's centroid
/// to an index into `budgets`. Region borders are locked, so the pieces still meet exactly.
pub fn decimate_regions(mesh: &MeshData, region: impl Fn(Vec3) -> usize, budgets: &[usize]) -> (MeshData, Vec<u32>) {
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); budgets.len()];
    for t in mesh.indices.as_chunks::<3>().0 {
        let c = (Vec3::from_array(mesh.positions[t[0] as usize])
            + Vec3::from_array(mesh.positions[t[1] as usize])
            + Vec3::from_array(mesh.positions[t[2] as usize]))
            / 3.0;
        lists[region(c).min(budgets.len() - 1)].extend_from_slice(t);
    }
    let mut all = Vec::new();
    for (idx, &budget) in lists.iter().zip(budgets) {
        if idx.len() / 3 <= budget || cfg!(target_arch = "wasm32") {
            all.extend_from_slice(idx);
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let out = meshopt::simplify_decoder(
            idx,
            &mesh.positions,
            budget * 3,
            1.0,
            meshopt::SimplifyOptions::LockBorder | meshopt::SimplifyOptions::Sparse,
            None,
        );
        #[cfg(target_arch = "wasm32")]
        let out: Vec<u32> = Vec::new();
        all.extend(out);
    }
    compact(mesh, &all)
}

/// Keeps only the vertices `indices` reference, renumbered in first-use order.
pub fn compact(mesh: &MeshData, indices: &[u32]) -> (MeshData, Vec<u32>) {
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut kept = Vec::new();
    let mut out = MeshData { skeleton: mesh.skeleton.clone(), ..Default::default() };
    for &i in indices {
        let r = &mut remap[i as usize];
        if *r == u32::MAX {
            *r = kept.len() as u32;
            kept.push(i);
        }
        out.indices.push(*r);
    }
    for &i in &kept {
        let i = i as usize;
        out.positions.push(mesh.positions[i]);
        if let Some(n) = mesh.normals.get(i) {
            out.normals.push(*n);
        }
        if let Some(uv) = mesh.uvs.get(i) {
            out.uvs.push(*uv);
        }
        if let Some(j) = mesh.joints.get(i) {
            out.joints.push(*j);
        }
        if let Some(w) = mesh.weights.get(i) {
            out.weights.push(*w);
        }
    }
    (out, kept)
}

/// Box-projected UVs: each triangle maps onto the plane facing its normal, with vertices
/// split where the projection changes so no triangle stretches. `scale` is UV units per meter
/// (1 = a texture repeats every meter, good for tiling materials).
pub fn box_uvs(mesh: &MeshData, scale: f32) -> (MeshData, Vec<u32>) {
    let mut out = MeshData { skeleton: mesh.skeleton.clone(), ..Default::default() };
    let mut map: HashMap<(u32, u8), u32> = HashMap::new();
    let mut origin = Vec::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        let p = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
        let fnrm = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        let a = fnrm.abs();
        let axis: u8 = if a.x >= a.y && a.x >= a.z {
            if fnrm.x >= 0.0 { 0 } else { 1 }
        } else if a.y >= a.z {
            if fnrm.y >= 0.0 { 2 } else { 3 }
        } else if fnrm.z >= 0.0 {
            4
        } else {
            5
        };
        for &i in t {
            let ni = *map.entry((i, axis)).or_insert_with(|| {
                let q = p(i) * scale;
                // Mirror per face so textures read the right way round from outside.
                let uv = match axis {
                    0 => [-q.z, -q.y],
                    1 => [q.z, -q.y],
                    2 => [q.x, q.z],
                    3 => [q.x, -q.z],
                    4 => [q.x, -q.y],
                    _ => [-q.x, -q.y],
                };
                let ii = i as usize;
                out.positions.push(mesh.positions[ii]);
                out.normals.push(mesh.normals[ii]);
                out.uvs.push(uv);
                if let Some(j) = mesh.joints.get(ii) {
                    out.joints.push(*j);
                }
                if let Some(w) = mesh.weights.get(ii) {
                    out.weights.push(*w);
                }
                origin.push(i);
                (out.positions.len() - 1) as u32
            });
            out.indices.push(ni);
        }
    }
    (out, origin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf::{MaterialSpec, Node};
    use serde_json::json;

    fn meshed(v: serde_json::Value, voxel: f32) -> Meshed {
        let n: Node = serde_json::from_value(v).unwrap();
        let c = Compiled::new(&n, MaterialSpec::default()).unwrap();
        let (lo, hi) = c.sdf.bounds();
        mesh_sdf(&c, lo, hi, voxel)
    }

    #[test]
    fn sphere_mesh_is_closed_and_accurate() {
        let m = meshed(json!({"type": "sphere", "radius": 0.5}), 0.05).mesh;
        assert!(m.triangle_count() > 500);
        for p in &m.positions {
            let r = Vec3::from_array(*p).length();
            assert!((r - 0.5).abs() < 0.005, "vertex at radius {r}");
        }
        // Closed: every edge is shared by exactly two triangles.
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for t in m.indices.as_chunks::<3>().0 {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        assert!(edges.values().all(|&c| c == 2));
        // Outward winding: face normals agree with vertex normals.
        for t in m.indices.as_chunks::<3>().0 {
            let p = |i: u32| Vec3::from_array(m.positions[i as usize]);
            let fnrm = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            assert!(fnrm.dot(p(t[0])) > 0.0);
        }
    }

    #[test]
    fn decimation_hits_the_budget() {
        let m = meshed(json!({"type": "torus", "radius": 0.5, "tube": 0.2}), 0.02).mesh;
        let (d, kept) = decimate(&m, 1000);
        assert!(d.triangle_count() <= 1000 && d.triangle_count() > 500, "{}", d.triangle_count());
        assert_eq!(kept.len(), d.positions.len());
    }

    #[test]
    fn box_uvs_split_vertices_per_face() {
        let m = meshed(json!({"type": "box", "size": [1, 1, 1]}), 0.1).mesh;
        let (u, origin) = box_uvs(&m, 1.0);
        assert_eq!(u.uvs.len(), u.positions.len());
        assert_eq!(origin.len(), u.positions.len());
        assert_eq!(u.indices.len(), m.indices.len());
    }
}
