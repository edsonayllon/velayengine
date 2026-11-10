//! Posing forged characters on the CPU: skin every part of an asset to a clip frame. Used for
//! previews and visual tests, and as the reference the GPU skinning path must match.

use crate::glb::{Asset, Part};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3, Vec4};
use velay_core::mesh::MeshData;

/// Linear-blend skins a mesh with skinning matrices (`model pose × inverse bind`).
pub fn skin_mesh(mesh: &MeshData, skin: &[Mat4]) -> MeshData {
    let mut out = mesh.clone();
    if mesh.joints.len() != mesh.positions.len() {
        return out;
    }
    for i in 0..mesh.positions.len() {
        let mut m = Mat4::ZERO;
        for k in 0..4 {
            let w = mesh.weights[i][k];
            if w > 0.0 {
                m += skin[mesh.joints[i][k] as usize] * w;
            }
        }
        let p = m * Vec4::from((Vec3::from_array(mesh.positions[i]), 1.0));
        out.positions[i] = p.truncate().to_array();
        let n = m * Vec4::from((Vec3::from_array(mesh.normals[i]), 0.0));
        out.normals[i] = n.truncate().normalize_or(Vec3::Y).to_array();
    }
    out
}

/// The asset with blend shapes applied (`(name, weight)` pairs), as a renderer following the
/// `MorphWeights` contract would: bind-space deltas added before skinning.
pub fn with_morphs(asset: &Asset, weights: &[(&str, f32)]) -> Asset {
    let mut out = asset.clone();
    for p in &mut out.parts {
        for (name, w) in weights {
            let Some(t) = asset.morph_targets.iter().position(|n| n == name) else { continue };
            let Some(d) = p.morphs.get(t).filter(|d| d.len() == p.mesh.positions.len()) else { continue };
            for (pos, dd) in p.mesh.positions.iter_mut().zip(d) {
                *pos = (Vec3::from_array(*pos) + Vec3::from_array(*dd) * *w).to_array();
            }
        }
    }
    out
}

/// The asset as a renderer with no `Pose` draws it: every part skinned by its skeleton's rest
/// transforms (`rest_model × inverse_bind`). For a humanoid forged with `rest_pose: "idle"`
/// that is the idle stance, not the A-pose bind.
pub fn rest(asset: &Asset) -> Asset {
    let Some(skel) = asset.skeleton.as_ref() else { return asset.clone() };
    let skin: Vec<Mat4> = crate::clip::LocalPose::rest(skel).skin_matrices(skel);
    let mut out = asset.clone();
    out.parts = asset.parts.iter().map(|p| Part { mesh: skin_mesh(&p.mesh, &skin), ..p.clone() }).collect();
    out
}

/// The asset posed at `time` seconds into clip `clip` (all parts skinned on the CPU).
pub fn posed(asset: &Asset, clip: &str, time: f32) -> Result<Asset> {
    let skel = asset.skeleton.as_ref().context("asset has no skeleton")?;
    let c = asset.clips.iter().find(|c| c.name == clip).with_context(|| {
        format!("no clip {clip:?}; have {:?}", asset.clips.iter().map(|c| &c.name).collect::<Vec<_>>())
    })?;
    let skin = c.sample(skel, time).skin_matrices(skel);
    let mut out = asset.clone();
    out.parts = asset.parts.iter().map(|p| Part { mesh: skin_mesh(&p.mesh, &skin), ..p.clone() }).collect();
    Ok(out)
}
