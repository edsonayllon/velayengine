//! CPU-side triangle meshes and the built-in primitive generators. The renderer uploads these;
//! the forge produces them.

use crate::builtin::Primitive;
use crate::exact;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// A triangle mesh. Skinned meshes also carry four joint indices and weights per vertex and the
/// skeleton they bind to; joint indices point into `skeleton.bones`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Per-vertex tangents for normal mapping: xyz along +U, w the handedness (±1) so that the
    /// bitangent is `cross(normal, tangent.xyz) * w` (glTF `TANGENT`). Empty when the mesh has
    /// none; the renderer then generates MikkTSpace tangents for parts that carry a normal map.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tangents: Vec<[f32; 4]>,
    /// A colour for each vertex, linear RGB, that the surface's own is multiplied by (glTF `COLOR_0`), or where
    /// what lies on it goes (`Surface::corners_place`). Empty: white throughout.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub colors: Vec<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<[u16; 4]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton: Option<Skeleton>,
}

/// Bones in parent-before-child order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent: Option<u16>,
    /// Rest pose relative to the parent.
    pub rest: crate::builtin::Transform,
    /// Inverse of the bone's rest pose in mesh space (column-major 4x4).
    pub inverse_bind: [f32; 16],
}

impl MeshData {
    pub fn is_skinned(&self) -> bool {
        self.skeleton.is_some() && self.joints.len() == self.positions.len()
    }
}

impl MeshData {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in &self.positions {
            let p = Vec3::from_array(*p);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if self.positions.is_empty() { (Vec3::ZERO, Vec3::ZERO) } else { (lo, hi) }
    }

    fn push(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.uvs.push(uv.to_array());
        (self.positions.len() - 1) as u32
    }

    /// Appends another mesh. Tangents survive only when both sides have them; otherwise they are
    /// dropped so they can never fall out of step with the positions.
    pub fn append(&mut self, other: &MeshData) {
        let base = self.positions.len() as u32;
        // A side with no vertices has nothing to disagree about.
        let full = |m: &MeshData| m.tangents.len() == m.positions.len();
        let has = |m: &MeshData| !m.tangents.is_empty() || m.positions.is_empty();
        if full(self) && full(other) && has(self) && has(other) {
            self.tangents.extend_from_slice(&other.tangents);
        } else {
            self.tangents.clear();
        }
        // A side without colours is white.
        if !self.colors.is_empty() || !other.colors.is_empty() {
            self.colors.resize(self.positions.len(), [1.0; 3]);
            self.colors.extend_from_slice(&other.colors);
            self.colors.resize(self.positions.len() + other.positions.len(), [1.0; 3]);
        }
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.uvs.extend_from_slice(&other.uvs);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    /// Recomputes smooth vertex normals from triangle faces (area weighted).
    pub fn recompute_normals(&mut self) {
        let mut n = vec![Vec3::ZERO; self.positions.len()];
        for t in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
            let pa = Vec3::from_array(self.positions[a]);
            let fn_ = (Vec3::from_array(self.positions[b]) - pa).cross(Vec3::from_array(self.positions[c]) - pa);
            n[a] += fn_;
            n[b] += fn_;
            n[c] += fn_;
        }
        self.normals = n.into_iter().map(|v| v.normalize_or(Vec3::Y).to_array()).collect();
    }

    /// Normals worked out from the faces: across an edge where they meet at less than `smooth_deg` the surface
    /// is round, across a sharper one it is a corner, and its points there become two or more. Each face counts by
    /// its angle at the point and by its size, so the flat side of a bevelled block stays flat and its bevel takes
    /// up the turn. Points in the same place count as one, whatever their texture coordinates. Tangents are left to
    /// be made anew.
    pub fn shaded(&self, smooth_deg: f32) -> MeshData {
        let at = |i: u32| self.positions.get(i as usize).map(|p| Vec3::from_array(*p));
        // Each face's own normal, and its corners by the place they are in.
        let mut faces: Vec<([u32; 3], Vec3, f32)> = Vec::with_capacity(self.indices.len() / 3);
        let mut round: std::collections::HashMap<[u32; 3], Vec<(usize, f32)>> = Default::default();
        let place = |p: Vec3| (p + 0.0).to_array().map(f32::to_bits);
        for t in self.indices.as_chunks::<3>().0 {
            let [Some(a), Some(b), Some(c)] = t.map(at) else { continue };
            let n = (b - a).cross(c - a);
            for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
                let turn = (q - p).angle_between(r - p);
                round.entry(place(p)).or_default().push((faces.len(), if turn.is_finite() { turn } else { 0.0 }));
            }
            faces.push((*t, n.normalize_or_zero(), n.length()));
        }
        let least = smooth_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-4;
        let mut out = MeshData { skeleton: self.skeleton.clone(), ..Default::default() };
        let mut made: std::collections::HashMap<(u32, [i32; 3]), u32> = Default::default();
        for (corners, own, _) in &faces {
            for &i in corners {
                let p = at(i).expect("looked up above");
                let sum: Vec3 = (round[&place(p)].iter())
                    .filter(|(f, _)| *own == Vec3::ZERO || faces[*f].1.dot(*own) >= least)
                    .map(|(f, turn)| faces[*f].1 * (faces[*f].2 * turn))
                    .sum();
                let n = sum.normalize_or(if *own == Vec3::ZERO { Vec3::Y } else { *own });
                let key = (i, (n * 4096.0).round().as_ivec3().to_array());
                let k = *made.entry(key).or_insert_with(|| {
                    let i = i as usize;
                    out.positions.push(self.positions[i]);
                    out.normals.push(n.to_array());
                    out.uvs.push(self.uvs.get(i).copied().unwrap_or_default());
                    out.colors.extend(self.colors.get(i));
                    out.joints.extend(self.joints.get(i));
                    out.weights.extend(self.weights.get(i));
                    out.positions.len() as u32 - 1
                });
                out.indices.push(k);
            }
        }
        out
    }

    pub fn from_primitive(p: &Primitive) -> MeshData {
        match *p {
            Primitive::Cube { size } => cube(Vec3::from_array(size)),
            Primitive::Sphere { radius } => uv_sphere(radius, 48, 24),
            Primitive::Plane { size } => plane(Vec2::from_array(size)),
            Primitive::Capsule { radius, height } => capsule(radius, height, 32, 12),
            Primitive::Cylinder { radius, height } => cylinder(radius, radius, height, 40),
            Primitive::Cone { radius, height } => cylinder(radius, 0.0, height, 40),
            Primitive::Torus { radius, tube } => torus(radius, tube, 48, 20),
        }
    }
}

pub fn cube(size: Vec3) -> MeshData {
    let h = size * 0.5;
    let mut m = MeshData::default();
    let faces = [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::Z),
        (Vec3::Z, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y),
    ];
    for (n, up) in faces {
        let right = up.cross(n);
        let base = m.positions.len() as u32;
        for (u, v) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = (n + right * u + up * v) * h;
            m.push(p, n, Vec2::new((u + 1.0) * 0.5, 1.0 - (v + 1.0) * 0.5));
        }
        m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    m
}

pub fn plane(size: Vec2) -> MeshData {
    let h = size * 0.5;
    let mut m = MeshData::default();
    for (x, z, u, v) in [(-1.0, 1.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0), (1.0, -1.0, 1.0, 0.0), (-1.0, -1.0, 0.0, 0.0)] {
        m.push(Vec3::new(x * h.x, 0.0, z * h.y), Vec3::Y, Vec2::new(u * size.x, v * size.y));
    }
    m.indices.extend([0, 1, 2, 0, 2, 3]);
    m
}

pub fn uv_sphere(r: f32, segments: u32, rings: u32) -> MeshData {
    let mut m = MeshData::default();
    for y in 0..=rings {
        let v = y as f32 / rings as f32;
        let theta = v * PI;
        for x in 0..=segments {
            let u = x as f32 / segments as f32;
            let phi = u * TAU;
            let n =
                Vec3::new(exact::sin(theta) * exact::cos(phi), exact::cos(theta), -exact::sin(theta) * exact::sin(phi));
            m.push(n * r, n, Vec2::new(u, v));
        }
    }
    grid_indices(&mut m, segments, rings, 0);
    m
}

/// A cylinder or cone (top radius 0) centered on the origin, along Y, with caps.
pub fn cylinder(r_bottom: f32, r_top: f32, height: f32, segments: u32) -> MeshData {
    let mut m = MeshData::default();
    let h = height * 0.5;
    let slope = (r_bottom - r_top) / height;
    for y in 0..=1u32 {
        let (py, r) = if y == 0 { (h, r_top) } else { (-h, r_bottom) };
        for x in 0..=segments {
            let u = x as f32 / segments as f32;
            let a = u * TAU;
            let dir = Vec3::new(exact::cos(a), 0.0, -exact::sin(a));
            let n = (dir + Vec3::Y * slope).normalize();
            m.push(dir * r + Vec3::Y * py, n, Vec2::new(u, y as f32));
        }
    }
    grid_indices(&mut m, segments, 1, 0);
    for (py, r, n) in [(-h, r_bottom, Vec3::NEG_Y), (h, r_top, Vec3::Y)] {
        if r <= 0.0 {
            continue;
        }
        let center = m.push(Vec3::Y * py, n, Vec2::splat(0.5));
        let base = m.positions.len() as u32;
        for x in 0..=segments {
            let a = x as f32 / segments as f32 * TAU;
            let (c, s) = (exact::cos(a), exact::sin(a));
            m.push(Vec3::new(c * r, py, -s * r), n, Vec2::new(0.5 + c * 0.5, 0.5 + s * 0.5));
        }
        for x in 0..segments {
            if n.y > 0.0 {
                m.indices.extend([center, base + x, base + x + 1]);
            } else {
                m.indices.extend([center, base + x + 1, base + x]);
            }
        }
    }
    m
}

/// A capsule centered on the origin along Y; `height` is the total height including the caps.
pub fn capsule(r: f32, height: f32, segments: u32, cap_rings: u32) -> MeshData {
    let mut m = MeshData::default();
    let half_body = ((height - 2.0 * r) * 0.5).max(0.0);
    let rings = cap_rings * 2 + 1;
    for y in 0..=rings {
        // Top hemisphere rings 0..=cap_rings, bottom hemisphere rings cap_rings+1..=rings.
        let (theta, offset) = if y <= cap_rings {
            (y as f32 / cap_rings as f32 * PI * 0.5, half_body)
        } else {
            (PI * 0.5 + (y - cap_rings - 1) as f32 / cap_rings as f32 * PI * 0.5, -half_body)
        };
        let v = y as f32 / rings as f32;
        for x in 0..=segments {
            let u = x as f32 / segments as f32;
            let phi = u * TAU;
            let n =
                Vec3::new(exact::sin(theta) * exact::cos(phi), exact::cos(theta), -exact::sin(theta) * exact::sin(phi));
            m.push(n * r + Vec3::Y * offset, n, Vec2::new(u, v));
        }
    }
    grid_indices(&mut m, segments, rings, 0);
    m
}

pub fn torus(radius: f32, tube: f32, segments: u32, sides: u32) -> MeshData {
    let mut m = MeshData::default();
    for y in 0..=sides {
        let v = y as f32 / sides as f32;
        let b = -v * TAU;
        for x in 0..=segments {
            let u = x as f32 / segments as f32;
            let a = u * TAU;
            let center = Vec3::new(exact::cos(a), 0.0, -exact::sin(a)) * radius;
            let n = Vec3::new(exact::cos(a) * exact::cos(b), exact::sin(b), -exact::sin(a) * exact::cos(b));
            m.push(center + n * tube, n, Vec2::new(u, v));
        }
    }
    grid_indices(&mut m, segments, sides, 0);
    m
}

/// Indices for a (segments+1) x (rows+1) vertex grid, counter-clockwise when viewed from outside.
fn grid_indices(m: &mut MeshData, segments: u32, rows: u32, base: u32) {
    let stride = segments + 1;
    for y in 0..rows {
        for x in 0..segments {
            let a = base + y * stride + x;
            let b = a + stride;
            m.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube of 2 m whose points are shared, with one corner of its texture elsewhere.
    fn block() -> MeshData {
        let mut m = MeshData::default();
        for i in 0..8 {
            m.positions.push([1, 2, 4].map(|b| if i & b == 0 { -1.0 } else { 1.0 }));
            m.uvs.push([i as f32, 0.0]);
        }
        for q in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
            m.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
        m
    }

    fn facing(m: &MeshData, t: &[u32]) -> Vec3 {
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.positions[t[k] as usize]));
        (b - a).cross(c - a).normalize()
    }

    #[test]
    fn sharp_edges_stay_edges_and_blunt_ones_are_round() {
        let hard = block().shaded(40.0);
        assert_eq!((hard.positions.len(), hard.indices.len()), (24, 36));
        for t in hard.indices.chunks(3) {
            let f = facing(&hard, t);
            assert!(t.iter().all(|i| Vec3::from(hard.normals[*i as usize]).distance(f) < 1e-3));
        }
        let round = block().shaded(100.0);
        assert_eq!(round.positions.len(), 8);
        assert!((0..8).all(|i| {
            let (n, p) = (Vec3::from(round.normals[i]), Vec3::from(round.positions[i]).normalize());
            n.distance(p) < 1e-3
                && round.uvs[i][0]
                    == block().uvs[(0..8).find(|k| block().positions[*k] == round.positions[i]).unwrap()][0]
        }));
        // A point used by two that differ in texture only still turns smoothly.
        let mut seam = block();
        seam.positions.push(seam.positions[0]);
        seam.uvs.push([9.0, 9.0]);
        seam.indices[0] = 8;
        let s = seam.shaded(100.0);
        let at: Vec<usize> = (0..s.positions.len()).filter(|i| s.positions[*i] == seam.positions[0]).collect();
        assert_eq!(at.len(), 2);
        assert_eq!(s.normals[at[0]], s.normals[at[1]]);
    }

    #[test]
    fn a_broad_face_stays_flat_beside_a_narrow_bevel() {
        // A floor a metre deep whose last 2 cm turn down at 45 degrees.
        let mut m = MeshData::default();
        for (z, y) in [(0.0, 0.0), (1.0, 0.0), (1.02, -0.02)] {
            m.positions.extend([[0.0, y, z], [1.0, y, z]]);
        }
        m.indices = vec![0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3];
        let s = m.shaded(60.0);
        let edge = (0..s.positions.len()).filter(|i| s.positions[*i][2] == 1.0);
        assert!(edge.clone().count() >= 2 && edge.into_iter().all(|i| s.normals[i][1] > 0.999));
        // Nothing in it, or a triangle of no size, does no harm.
        assert!(MeshData::default().shaded(40.0).positions.is_empty());
        m.indices = vec![0, 0, 1, 0, 2, 99];
        assert!(m.shaded(40.0).normals.iter().all(|n| Vec3::from(*n).is_normalized()));
    }
}
