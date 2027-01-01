//! Trim sheets ([`Trim`]): one picture of strips (planks, mouldings, edges, pipes) laid along the faces of any mesh, so
//! that a whole kit of parts shares one material.

use crate::Component;
use crate::mesh::MeshData;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// On an entity with a `MeshRenderer` whose material has a trim sheet, a picture of strips that each run from its left
/// edge to its right: every flat face of the mesh takes the strip that is nearest to it in width, laid along the
/// face's long side at its true length and fitted across its short one. Beams, frames, steps, crates and ledges then
/// wear their edges and grain where they should, with no texture coordinates of their own; a bevel takes the narrowest
/// strip. The normal map and the others go the same way.
///
/// A face far wider than every strip shows one stretched: give a broad wall a tiling picture instead. Leave a few
/// pixels between strips, for they run into each other from afar. Parts that are skinned or have blend shapes stay as
/// they are, and so do terrains, roads and a `MeshGeometry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Trim {
    /// Where each strip begins and ends down the picture, as shares of its height: [[0, 0.5], [0.5, 0.75], [0.75, 1]].
    /// Empty: the whole picture is one.
    pub strips: Vec<[f32; 2]>,
    /// Metres that the whole picture covers, across and down, in the mesh's own space.
    pub size: [f32; 2],
}

impl Component for Trim {
    const NAME: &'static str = "Trim";
}

impl Default for Trim {
    fn default() -> Self {
        Trim { strips: Vec::new(), size: [1.0, 1.0] }
    }
}

/// Faces that lie in one plane count as one where their normals are no further apart than this (as a cosine).
const FLAT: f32 = 0.9998;
/// Ways tried to lay a rectangle round a face: as many of its edges as this, the longest ones.
const WAYS: usize = 24;

impl Trim {
    /// The strips that are of any use, as where they begin and how far they go.
    fn strips(&self) -> Vec<(f32, f32)> {
        let good = |s: &[f32; 2]| (s[0].is_finite() && s[1].is_finite() && s[1] > s[0]).then(|| (s[0], s[1] - s[0]));
        let all: Vec<_> = self.strips.iter().filter_map(good).collect();
        if all.is_empty() { vec![(0.0, 1.0)] } else { all }
    }

    /// Gives a mesh its texture coordinates. Faces part where they meet at an edge; their tangents are left to be made
    /// anew. A skinned mesh stays as it is.
    pub fn lay(&self, m: &mut MeshData) {
        let n = m.positions.len();
        let sound = m.indices.len() >= 3 && m.indices.iter().all(|i| (*i as usize) < n);
        if m.is_skinned() || !sound {
            return;
        }
        let strips = self.strips();
        let size = self.size.map(|s| if s.is_finite() && s > 1e-4 { s } else { 1.0 });
        let at = |i: u32| Vec3::from(m.positions[i as usize]);
        let triangles = m.indices.as_chunks::<3>().0;
        let normals: Vec<Vec3> =
            triangles.iter().map(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).normalize_or_zero()).collect();
        let mut out = MeshData { skeleton: m.skeleton.clone(), ..Default::default() };
        out.indices.reserve(m.indices.len());
        for face in faces(m, triangles, &normals) {
            let normal = normals[face[0]];
            let (along, up) = lies(&face, triangles, normal, &at);
            let mut corners: Vec<u32> = face.iter().flat_map(|t| triangles[*t]).collect();
            corners.sort_unstable();
            corners.dedup();
            let down = |i: u32| -at(i).dot(up);
            let (top, bottom) =
                corners.iter().map(|i| down(*i)).fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)));
            let wide = (bottom - top).max(1e-9);
            let off = |s: &(f32, f32)| (wide / (s.1 * size[1])).ln().abs();
            let (from, share) = *strips.iter().min_by(|a, b| off(a).total_cmp(&off(b))).expect("there is one");
            let base = out.positions.len() as u32;
            for &i in &corners {
                let k = i as usize;
                out.positions.push(m.positions[k]);
                out.normals.push(m.normals.get(k).copied().unwrap_or(normal.to_array()));
                out.uvs.push([at(i).dot(along) / size[0], from + (down(i) - top) / wide * share]);
                out.colors.extend(m.colors.get(k).filter(|_| m.colors.len() == n));
            }
            let new = |i: &u32| base + corners.binary_search(i).expect("one of its corners") as u32;
            out.indices.extend(face.iter().flat_map(|t| &triangles[*t]).map(new));
        }
        *m = out;
    }
}

/// The flat faces: triangles that share an edge and lie in one plane, by their numbers.
fn faces(m: &MeshData, triangles: &[[u32; 3]], normals: &[Vec3]) -> Vec<Vec<usize>> {
    // Corners that only differ in their coordinates or normals are one place.
    let mut places: HashMap<[u32; 3], u32> = HashMap::new();
    let place: Vec<u32> = (m.positions.iter())
        .map(|p| {
            let next = places.len() as u32;
            *places.entry(p.map(|v| (v + 0.0).to_bits())).or_insert(next)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let sides = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| place[i as usize]);
        [(a, b), (b, c), (c, a)].map(|(a, b)| (a.min(b), a.max(b)))
    };
    for (k, t) in triangles.iter().enumerate() {
        sides(t).into_iter().for_each(|e| edges.entry(e).or_default().push(k));
    }
    let mut met = vec![false; triangles.len()];
    let mut out = Vec::new();
    for first in 0..triangles.len() {
        if std::mem::replace(&mut met[first], true) {
            continue;
        }
        let mut face = vec![first];
        let mut k = 0;
        while k < face.len() {
            for other in sides(&triangles[face[k]]).iter().flat_map(|e| &edges[e]) {
                // (Against the first, or a gentle bend would go on round the corner.)
                if !met[*other] && normals[*other].dot(normals[first]) > FLAT {
                    met[*other] = true;
                    face.push(*other);
                }
            }
            k += 1;
        }
        out.push(face);
    }
    out
}

/// Which way a face is long, and which way is up across it.
fn lies(face: &[usize], triangles: &[[u32; 3]], normal: Vec3, at: &dyn Fn(u32) -> Vec3) -> (Vec3, Vec3) {
    if normal == Vec3::ZERO {
        return (Vec3::X, Vec3::Y);
    }
    let flat = |v: Vec3| v - normal * v.dot(normal);
    // The smallest rectangle round a shape lies along one of its edges.
    let mut edges: Vec<Vec3> = (face.iter())
        .flat_map(|t| {
            let [a, b, c] = triangles[*t].map(at);
            [b - a, c - b, a - c]
        })
        .collect();
    edges.sort_by(|a, b| b.length_squared().total_cmp(&a.length_squared()));
    let mut ways: Vec<Vec3> = Vec::new();
    for e in edges {
        let way = flat(e).normalize_or_zero();
        let new = ways.iter().all(|w| w.dot(way).abs() < 0.9999 && w.cross(normal).dot(way).abs() < 0.9999);
        if way != Vec3::ZERO && new {
            ways.push(way);
            if ways.len() == WAYS {
                break;
            }
        }
    }
    let span = |way: Vec3| {
        let all = face.iter().flat_map(|t| triangles[*t]).map(|i| at(i).dot(way));
        let (lo, hi) = all.fold((f32::MAX, f32::MIN), |(a, b), d| (a.min(d), b.max(d)));
        hi - lo
    };
    let mut best = (f32::MAX, Vec3::X);
    for way in ways {
        let (long, wide) = (span(way), span(normal.cross(way)));
        // (By a hair, the first stays: the longest edge.)
        if long * wide < best.0 * 0.999 {
            best = (long * wide, if long >= wide * 0.999 { way } else { normal.cross(way) });
        }
    }
    let along = best.1;
    let up = normal.cross(along);
    // Upright where it can be, and the same way round for all faces that lie alike.
    let turned = if up.y.abs() > 1e-3 { up.y < 0.0 } else { along.dot(Vec3::new(1.0, 0.1, 0.01)) < 0.0 };
    if turned { (-along, -up) } else { (along, up) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::cube;
    use glam::Vec2;

    fn corners(m: &MeshData, n: Vec3) -> Vec<(Vec3, Vec2)> {
        let on = |k: &usize| Vec3::from(m.normals[*k]).dot(n) > 0.99;
        (0..m.positions.len()).filter(on).map(|k| (m.positions[k].into(), m.uvs[k].into())).collect()
    }

    #[test]
    fn each_face_takes_the_strip_of_its_width() {
        // A beam: 4 m long, 0.5 high, 0.1 thick, and a sheet of a metre with strips for each.
        let mut m = cube(Vec3::new(4.0, 0.5, 0.1));
        let t = Trim { strips: vec![[0.0, 0.55], [0.6, 0.72], [f32::NAN, 1.0], [0.9, 0.8]], size: [1.0, 1.0] };
        t.lay(&mut m);
        assert_eq!((m.positions.len(), m.indices.len()), (24, 36));
        let front = corners(&m, Vec3::Z);
        assert_eq!(front.len(), 4);
        for (p, uv) in &front {
            assert!((uv.x - p.x).abs() < 1e-5, "a metre of it is a metre of the picture: {p} {uv}");
            assert!((uv.y - if p.y > 0.0 { 0.0 } else { 0.55 }).abs() < 1e-5, "upright: {p} {uv}");
        }
        for side in [Vec3::Y, Vec3::NEG_Y] {
            let uvs = corners(&m, side);
            let (lo, hi) = uvs.iter().fold((Vec2::MAX, Vec2::MIN), |(a, b), (_, uv)| (a.min(*uv), b.max(*uv)));
            assert!((lo.y - 0.6).abs() < 1e-5 && (hi.y - 0.72).abs() < 1e-5 && (hi.x - lo.x - 4.0).abs() < 1e-4);
        }
        // Its end stands 0.5 high and is 0.1 wide: the strip goes up it.
        let end = corners(&m, Vec3::X);
        let up = |y: f32| end.iter().filter(|(p, _)| p.y * y > 0.0).map(|(_, uv)| uv.x).sum::<f32>() / 2.0;
        assert!((up(1.0) - up(-1.0)).abs() > 0.49, "{end:?}");
        // No face shows its picture mirrored.
        for f in m.indices.as_chunks::<3>().0 {
            let [a, b, c] = f.map(|i| Vec2::from(m.uvs[i as usize]));
            assert!((b - a).perp_dot(c - a) < 0.0, "{a} {b} {c}");
        }
    }

    #[test]
    fn a_slanting_face_is_laid_along_itself() {
        // A plank turned in its own plane, of four triangles round a point.
        let turn = glam::Quat::from_rotation_z(0.6);
        let p = [[-1.5, -0.2, 0.0], [1.5, -0.2, 0.0], [1.5, 0.2, 0.0], [-1.5, 0.2, 0.0], [0.3, 0.1, 0.0]];
        let mut m = MeshData {
            positions: p.map(|p| (turn * Vec3::from(p)).to_array()).to_vec(),
            indices: vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4],
            ..Default::default()
        };
        Trim { strips: Vec::new(), size: [2.0, 0.4] }.lay(&mut m);
        assert_eq!(m.positions.len(), 5);
        for (q, uv) in m.positions.iter().zip(&m.uvs) {
            let q = turn.inverse() * Vec3::from(*q);
            assert!((uv[0] - q.x / 2.0).abs() < 1e-5 && (uv[1] - (0.2 - q.y) / 0.4).abs() < 1e-5, "{q} {uv:?}");
        }
        // What is no mesh is left alone.
        let mut bad = MeshData { positions: vec![[0.0; 3]], indices: vec![0, 1, 2], ..Default::default() };
        Trim::default().lay(&mut bad);
        assert_eq!(bad.indices, [0, 1, 2]);
        let mut none = MeshData { positions: vec![[1.0; 3]; 3], indices: vec![0, 1, 2], ..Default::default() };
        Trim::default().lay(&mut none);
        assert!(none.uvs.iter().flatten().all(|v| v.is_finite()));
    }
}
