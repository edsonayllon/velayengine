//! A tracked hand's model: the runtime's own hand mesh (Meta's, through
//! `XR_FB_hand_tracking_mesh`), skinned to the joints a tick's [`crate::XrHand`] carries.
//!
//! The XR host serves each side's mesh once as an asset ([`crate::XrHand::MESH_ASSETS`], in the
//! byte layout of [`HandMesh::to_bytes`]); a game reads it, and each tick [`HandMesh::skin`] gives
//! the geometry to draw (world space, for an entity at the origin) as a [`MeshGeometry`].

use crate::{MeshGeometry, XrJoint};
use glam::{Mat4, Quat, Vec3};

/// The joints OpenXR's hand tracking reports.
pub const JOINTS: usize = 26;

/// A hand's mesh in its bind pose, with four joint weights a vertex.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HandMesh {
    /// Each joint's pose in the bind pose: position and rotation `[x, y, z, w]`.
    pub bind: Vec<([f32; 3], [f32; 4])>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// The joints each vertex follows, and how much.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Triangles, counter-clockwise seen from outside.
    pub indices: Vec<u32>,
}

const MAGIC: &[u8; 4] = b"VHM1";

impl HandMesh {
    /// The mesh as bytes (little-endian): what an XR host serves at `MESH_ASSETS`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let u32s = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        u32s(&mut out, self.bind.len() as u32);
        u32s(&mut out, self.positions.len() as u32);
        u32s(&mut out, self.indices.len() as u32);
        let f = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
        for (p, r) in &self.bind {
            p.iter().chain(r.iter()).for_each(|v| f(&mut out, *v));
        }
        for k in 0..self.positions.len() {
            self.positions[k].iter().for_each(|v| f(&mut out, *v));
            self.normals[k].iter().for_each(|v| f(&mut out, *v));
            self.uvs[k].iter().for_each(|v| f(&mut out, *v));
            self.joints[k].iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
            self.weights[k].iter().for_each(|v| f(&mut out, *v));
        }
        for i in &self.indices {
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }

    /// Reads [`HandMesh::to_bytes`]; `None` if the bytes are something else.
    pub fn from_bytes(bytes: &[u8]) -> Option<HandMesh> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = bytes.get(at..at + n)?;
            at += n;
            Some(s)
        };
        if take(4)? != MAGIC {
            return None;
        }
        let u = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let (joints, verts, indices) = (u(take(4)?) as usize, u(take(4)?) as usize, u(take(4)?) as usize);
        if joints > 64 || verts > 100_000 || indices > 300_000 {
            return None;
        }
        let mut f = |n: usize| -> Option<Vec<f32>> {
            let b = take(n * 4)?;
            Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
        };
        let mut m = HandMesh::default();
        for _ in 0..joints {
            let v = f(7)?;
            m.bind.push(([v[0], v[1], v[2]], [v[3], v[4], v[5], v[6]]));
        }
        for _ in 0..verts {
            let mut f = |n: usize| -> Option<Vec<f32>> {
                let b = take(n * 4)?;
                Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
            };
            let p = f(8)?;
            m.positions.push([p[0], p[1], p[2]]);
            m.normals.push([p[3], p[4], p[5]]);
            m.uvs.push([p[6], p[7]]);
            let j = take(8)?;
            m.joints.push(std::array::from_fn(|i| u16::from_le_bytes([j[2 * i], j[2 * i + 1]])));
            let w = take(16)?;
            m.weights.push(std::array::from_fn(|i| f32::from_le_bytes(w[4 * i..4 * i + 4].try_into().unwrap())));
        }
        for _ in 0..indices {
            m.indices.push(u(take(4)?));
        }
        Some(m)
    }

    /// The hand posed by `joints` (world space): each vertex follows its joints from where they
    /// were in the bind pose to where they are now, blended by its weights.
    pub fn skin(&self, joints: &[XrJoint; JOINTS]) -> MeshGeometry {
        let pose = |p: [f32; 3], r: [f32; 4]| {
            Mat4::from_rotation_translation(Quat::from_array(r).normalize(), Vec3::from_array(p))
        };
        let moves: Vec<Mat4> = (0..self.bind.len().min(JOINTS))
            .map(|j| pose(joints[j].position, joints[j].rotation) * pose(self.bind[j].0, self.bind[j].1).inverse())
            .collect();
        let mut positions = Vec::with_capacity(self.positions.len());
        let mut normals = Vec::with_capacity(self.positions.len());
        for k in 0..self.positions.len() {
            let (p, n) = (Vec3::from_array(self.positions[k]), Vec3::from_array(self.normals[k]));
            let (mut sp, mut sn, mut total) = (Vec3::ZERO, Vec3::ZERO, 0.0);
            for i in 0..4 {
                let w = self.weights[k][i];
                let Some(m) = moves.get(self.joints[k][i] as usize).filter(|_| w > 0.0) else { continue };
                sp += m.transform_point3(p) * w;
                sn += m.transform_vector3(n) * w;
                total += w;
            }
            if total > 0.0 {
                sp /= total;
            }
            positions.push(sp.to_array());
            normals.push(sn.normalize_or(Vec3::Y).to_array());
        }
        MeshGeometry {
            positions,
            normals,
            uvs: self.uvs.clone(),
            indices: self.indices.clone(),
            version: 0,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> HandMesh {
        HandMesh {
            bind: vec![([0.0; 3], [0.0, 0.0, 0.0, 1.0]); JOINTS],
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0; 2]; 3],
            joints: vec![[1, 0, 0, 0]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            indices: vec![0, 1, 2],
        }
    }

    #[test]
    fn a_mesh_survives_its_bytes() {
        let m = triangle();
        assert_eq!(HandMesh::from_bytes(&m.to_bytes()), Some(m));
        assert_eq!(HandMesh::from_bytes(b"nope"), None);
    }

    #[test]
    fn vertices_follow_their_joint() {
        let m = triangle();
        let mut joints = [XrJoint { rotation: [0.0, 0.0, 0.0, 1.0], ..Default::default() }; JOINTS];
        joints[1].position = [0.0, 2.0, 0.0];
        let g = m.skin(&joints);
        assert_eq!(g.positions[1], [1.0, 2.0, 0.0]);
        assert_eq!(g.indices, vec![0, 1, 2]);
    }
}
