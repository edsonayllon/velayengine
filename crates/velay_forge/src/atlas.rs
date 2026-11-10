//! Unique, non-overlapping UVs for meshed parts, so a bake can give every bit of surface its own
//! texels. All Rust and deterministic (same mesh, same atlas):
//!
//! 1. Each triangle takes the box axis its normal faces most (the six of [`crate::mesher::box_uvs`]),
//!    then a few smoothing passes let lone triangles join the axis their neighbours took, so
//!    charts don't fray into slivers where the normal sits near 45°.
//! 2. Charts are the edge-connected runs of triangles with one axis; each is projected flat onto
//!    its axis plane, which keeps texels square and the same size everywhere (no stretch).
//! 3. Charts are packed on shelves, tallest first, with padding texels between them for the
//!    bake to bleed into, in a square atlas sized to the texel density (capped at `max_size`;
//!    the density drops to fit).

use glam::{Vec2, Vec3};
use std::collections::HashMap;
use velay_core::mesh::MeshData;

/// A mesh re-mapped into one atlas.
pub struct Atlas {
    /// The input mesh with atlas UVs (0..1); vertices are split where charts meet.
    pub mesh: MeshData,
    /// For each output vertex, the input vertex it copies.
    pub origin: Vec<u32>,
    /// Atlas side in texels.
    pub size: u32,
    /// Texels per metre actually used (the requested density, or less if the cap forced it).
    pub density: f32,
    pub charts: usize,
}

const AXES: [Vec3; 6] = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];

/// The axis a direction faces most (index into [`AXES`]).
fn axis_of(n: Vec3) -> usize {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        if n.x >= 0.0 { 0 } else { 1 }
    } else if a.y >= a.z {
        if n.y >= 0.0 { 2 } else { 3 }
    } else if n.z >= 0.0 {
        4
    } else {
        5
    }
}

/// Flat coordinates in metres on the plane facing `axis`, mirrored per face so the U and V
/// directions read the same way round from outside (as `box_uvs` does).
fn project(p: Vec3, axis: usize) -> Vec2 {
    match axis {
        0 => Vec2::new(-p.z, -p.y),
        1 => Vec2::new(p.z, -p.y),
        2 => Vec2::new(p.x, p.z),
        3 => Vec2::new(p.x, -p.z),
        4 => Vec2::new(p.x, -p.y),
        _ => Vec2::new(-p.x, -p.y),
    }
}

/// Builds the atlas at `density` texels per metre, at most `max_size` texels square, with `pad`
/// texels around every chart.
pub fn atlas(mesh: &MeshData, density: f32, max_size: u32, pad: u32) -> Atlas {
    let tris = mesh.indices.as_chunks::<3>().0;
    let pos = |i: u32| Vec3::from_array(mesh.positions[i as usize]);
    let nrm = |t: &[u32; 3]| {
        // The vertex normals (from the field's gradient) are smoother than the face normal.
        let n: Vec3 = t.iter().filter_map(|&i| mesh.normals.get(i as usize)).map(|n| Vec3::from_array(*n)).sum();
        if n.length_squared() > 1e-12 {
            n.normalize()
        } else {
            (pos(t[1]) - pos(t[0])).cross(pos(t[2]) - pos(t[0])).normalize_or(Vec3::Y)
        }
    };
    let normals: Vec<Vec3> = tris.iter().map(nrm).collect();
    let mut label: Vec<usize> = normals.iter().map(|&n| axis_of(n)).collect();

    // Triangle adjacency across shared edges (lookups only, so hash order never matters).
    let mut edge_tris: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edge_tris.entry((a.min(b), a.max(b))).or_default().push(ti as u32);
        }
    }
    let neighbours: Vec<Vec<u32>> = tris
        .iter()
        .enumerate()
        .map(|(ti, t)| {
            let mut n = Vec::with_capacity(3);
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                for &o in &edge_tris[&(a.min(b), a.max(b))] {
                    if o as usize != ti {
                        n.push(o);
                    }
                }
            }
            n
        })
        .collect();

    // Smoothing: a triangle outvoted by its neighbours joins them, if it still faces their axis
    // well enough to project without folding. Reads the previous pass only (order-free).
    for _ in 0..3 {
        let prev = label.clone();
        for (ti, n) in neighbours.iter().enumerate() {
            let mut votes = [0u8; 6];
            for &o in n {
                votes[prev[o as usize]] += 1;
            }
            let (best, count) = votes.iter().enumerate().max_by_key(|(i, c)| (**c, std::cmp::Reverse(*i))).unwrap();
            if best != prev[ti] && *count >= 2 && normals[ti].dot(AXES[best]) > 0.3 {
                label[ti] = best;
            }
        }
    }

    // Charts, twice: tiny islands left after smoothing (a few triangles each, all padding and
    // seam) are folded into the neighbouring chart they border most, when they face it well
    // enough; then the charts are found again.
    let (chart_of, charts) = find_charts(&label, &neighbours);
    for members in &charts {
        if members.len() >= 12 {
            continue;
        }
        let own = chart_of[members[0] as usize];
        let mut votes = [0u32; 6];
        for &t in members {
            for &o in &neighbours[t as usize] {
                if chart_of[o as usize] != own {
                    votes[label[o as usize]] += 1;
                }
            }
        }
        let (best, count) = votes.iter().enumerate().max_by_key(|(i, c)| (**c, std::cmp::Reverse(*i))).unwrap();
        if *count > 0 && members.iter().all(|&t| normals[t as usize].dot(AXES[best]) > 0.2) {
            for &t in members {
                label[t as usize] = best;
            }
        }
    }
    let charts = find_charts(&label, &neighbours).1;

    // Each chart's flat extent in metres.
    let extents: Vec<(Vec2, Vec2)> = charts
        .iter()
        .map(|members| {
            let axis = label[members[0] as usize];
            let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
            for &t in members {
                for &i in &tris[t as usize] {
                    let q = project(pos(i), axis);
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
            }
            (lo, hi)
        })
        .collect();

    // Pack, shrinking the density until the atlas fits under the cap.
    let mut density = density.max(1.0);
    let (size, places) = loop {
        let dims: Vec<(u32, u32)> = extents
            .iter()
            .map(|(lo, hi)| {
                let d = (*hi - *lo) * density;
                (d.x.ceil().max(1.0) as u32 + pad * 2, d.y.ceil().max(1.0) as u32 + pad * 2)
            })
            .collect();
        let area: u64 = dims.iter().map(|&(w, h)| w as u64 * h as u64).sum();
        let mut side = ((area as f64 * 1.08).sqrt().ceil() as u32).next_power_of_two().max(16);
        let mut placed = None;
        while side <= max_size.max(16) {
            if let Some(p) = shelf_pack(&dims, side) {
                placed = Some((side, p));
                break;
            }
            side *= 2;
        }
        match placed {
            Some(p) => break p,
            None => density *= 0.85,
        }
    };

    // Output vertices: one per (input vertex, chart), in chart then triangle order.
    let mut out = MeshData { skeleton: mesh.skeleton.clone(), ..Default::default() };
    let mut origin = Vec::new();
    let mut index_of: HashMap<(u32, u32), u32> = HashMap::new();
    let inv = 1.0 / size as f32;
    for (ci, members) in charts.iter().enumerate() {
        let axis = label[members[0] as usize];
        let (lo, _) = extents[ci];
        let (ox, oy) = places[ci];
        for &t in members {
            for &i in &tris[t as usize] {
                let ni = *index_of.entry((i, ci as u32)).or_insert_with(|| {
                    let q = (project(pos(i), axis) - lo) * density;
                    let uv = [(ox as f32 + pad as f32 + q.x) * inv, (oy as f32 + pad as f32 + q.y) * inv];
                    let ii = i as usize;
                    out.positions.push(mesh.positions[ii]);
                    out.normals.push(mesh.normals.get(ii).copied().unwrap_or([0.0, 1.0, 0.0]));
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
    }
    Atlas { mesh: out, origin, size, density, charts: charts.len() }
}

/// Edge-connected runs of triangles with one label, found in triangle order: (chart of each
/// triangle, each chart's triangles in ascending order).
fn find_charts(label: &[usize], neighbours: &[Vec<u32>]) -> (Vec<u32>, Vec<Vec<u32>>) {
    let mut chart_of = vec![u32::MAX; label.len()];
    let mut charts: Vec<Vec<u32>> = Vec::new();
    for seed in 0..label.len() {
        if chart_of[seed] != u32::MAX {
            continue;
        }
        let id = charts.len() as u32;
        let mut members = vec![seed as u32];
        chart_of[seed] = id;
        let mut k = 0;
        while k < members.len() {
            let t = members[k] as usize;
            for &o in &neighbours[t] {
                if chart_of[o as usize] == u32::MAX && label[o as usize] == label[seed] {
                    chart_of[o as usize] = id;
                    members.push(o);
                }
            }
            k += 1;
        }
        members.sort_unstable();
        charts.push(members);
    }
    (chart_of, charts)
}

/// Shelf packing, tallest first (ties by index, so the layout is deterministic). Returns each
/// rectangle's top-left corner, or `None` if they don't fit in `side`².
fn shelf_pack(dims: &[(u32, u32)], side: u32) -> Option<Vec<(u32, u32)>> {
    let mut order: Vec<usize> = (0..dims.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(dims[i].1), std::cmp::Reverse(dims[i].0), i));
    let mut places = vec![(0, 0); dims.len()];
    let (mut x, mut y, mut shelf_h) = (0u32, 0u32, 0u32);
    for i in order {
        let (w, h) = dims[i];
        if w > side || h > side {
            return None;
        }
        if x + w > side {
            y += shelf_h;
            x = 0;
            shelf_h = 0;
        }
        if y + h > side {
            return None;
        }
        places[i] = (x, y);
        x += w;
        shelf_h = shelf_h.max(h);
    }
    Some(places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::mesh_sdf;
    use crate::sdf::{Compiled, MaterialSpec, Node};
    use serde_json::json;

    fn mesh(v: serde_json::Value, voxel: f32) -> MeshData {
        let n: Node = serde_json::from_value(v).unwrap();
        let c = Compiled::new(&n, MaterialSpec::default()).unwrap();
        let (lo, hi) = c.sdf.bounds();
        mesh_sdf(&c, lo, hi, voxel).mesh
    }

    /// Rasterizes every triangle's texel centres and counts texels claimed twice.
    fn overlaps(a: &Atlas) -> (usize, usize) {
        let s = a.size as usize;
        let mut hits = vec![0u8; s * s];
        for t in a.mesh.indices.as_chunks::<3>().0 {
            let uv = |i: u32| Vec2::from_array(a.mesh.uvs[i as usize]) * a.size as f32;
            let (p0, p1, p2) = (uv(t[0]), uv(t[1]), uv(t[2]));
            let area = (p1 - p0).perp_dot(p2 - p0);
            if area.abs() < 1e-9 {
                continue;
            }
            let lo = p0.min(p1).min(p2).floor().max(Vec2::ZERO);
            let hi = p0.max(p1).max(p2).ceil().min(Vec2::splat(s as f32));
            for y in lo.y as usize..hi.y as usize {
                for x in lo.x as usize..hi.x as usize {
                    let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = (p1 - c).perp_dot(p2 - c) / area;
                    let w1 = (p2 - c).perp_dot(p0 - c) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 > 1e-3 && w1 > 1e-3 && w2 > 1e-3 {
                        hits[y * s + x] += 1;
                    }
                }
            }
        }
        (hits.iter().filter(|&&h| h > 1).count(), hits.iter().filter(|&&h| h > 0).count())
    }

    #[test]
    fn charts_never_overlap_and_keep_the_density() {
        let m = mesh(
            json!({"type": "union", "k": 0.05, "children": [
                {"type": "capsule", "a": [0, -0.5, 0], "b": [0, 0.5, 0], "radius": 0.2},
                {"type": "transform", "translate": [0.25, 0.3, 0], "child": {"type": "sphere", "radius": 0.18}}
            ]}),
            0.03,
        );
        let a = atlas(&m, 256.0, 2048, 3);
        assert_eq!(a.mesh.indices.len(), m.indices.len());
        assert_eq!(a.origin.len(), a.mesh.positions.len());
        assert!(a.mesh.uvs.iter().all(|uv| uv.iter().all(|c| (0.0..=1.0).contains(c))));
        let (twice, covered) = overlaps(&a);
        assert_eq!(twice, 0, "texels claimed by two charts");
        assert!(covered > 1000);
        assert!((a.density - 256.0).abs() < 1e-3, "{}", a.density);
        // Smooth shapes make a handful of charts, not hundreds of slivers.
        assert!(a.charts < 40, "{} charts", a.charts);
        // Deterministic.
        let b = atlas(&m, 256.0, 2048, 3);
        assert_eq!(a.mesh, b.mesh);
    }

    #[test]
    fn the_cap_lowers_the_density() {
        let m = mesh(json!({"type": "box", "size": [2, 2, 2]}), 0.1);
        let a = atlas(&m, 512.0, 256, 2);
        assert!(a.size <= 256);
        assert!(a.density < 512.0);
    }
}
