//! Small helpers shared by the sim systems: world-space poses through `Parent` links, entity
//! lookup by name, and conversions to rapier's math types (rapier uses its own glam version).

use glam::{Mat4, Quat, Vec3};
use velay_core::storage::SparseSet;
use velay_core::{Camera, EntityId, Parent, Transform, World};

/// Converts our glam vector to rapier's.
pub(crate) fn rv(v: Vec3) -> rapier3d::math::Vector {
    rapier3d::math::Vector::new(v.x, v.y, v.z)
}

/// Converts rapier's vector to ours.
pub(crate) fn gv(v: rapier3d::math::Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

pub(crate) fn rq(q: Quat) -> rapier3d::math::Rotation {
    rapier3d::math::Rotation::from_xyzw(q.x, q.y, q.z, q.w)
}

pub(crate) fn gq(q: rapier3d::math::Rotation) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

pub(crate) fn rpose(t: Vec3, r: Quat) -> rapier3d::math::Pose {
    rapier3d::math::Pose::from_parts(rv(t), rq(r))
}

/// A world-space pose. Scale is carried separately because physics shapes bake it in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WorldPose {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl WorldPose {
    pub fn approx_eq_tr(&self, t: Vec3, r: Quat) -> bool {
        // Exact for unparented entities (we compare the values we wrote); the tolerance only
        // absorbs the round trip through a parent's matrix for parented ones.
        self.translation.abs_diff_eq(t, 1e-5) && self.rotation.abs_diff_eq(r, 1e-6)
    }
}

/// The world pose of `e`, following `Parent` links. Unparented entities return their
/// `Transform` fields exactly (no matrix round trip), which keeps change detection exact.
pub(crate) fn world_pose(transforms: &SparseSet<Transform>, parents: &SparseSet<Parent>, e: EntityId) -> WorldPose {
    let t = transforms.get(e).copied().unwrap_or_default();
    if !parents.contains(e) {
        return WorldPose { translation: t.translation, rotation: t.rotation, scale: t.scale };
    }
    let (scale, rotation, translation) = world_matrix(transforms, parents, e).to_scale_rotation_translation();
    WorldPose { translation, rotation: rotation.normalize(), scale }
}

/// The world matrix of `e` (the same rule as `velay_core::global_transforms`, for one entity).
pub(crate) fn world_matrix(transforms: &SparseSet<Transform>, parents: &SparseSet<Parent>, e: EntityId) -> Mat4 {
    let mut m = transforms.get(e).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY);
    let mut cur = e;
    for _ in 0..64 {
        match parents.get(cur) {
            Some(p) if p.entity != cur => {
                m = transforms.get(p.entity).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY) * m;
                cur = p.entity;
            }
            _ => break,
        }
    }
    m
}

/// Writes a world-space translation and rotation into `e`'s local `Transform`, keeping its scale.
pub(crate) fn set_world_tr(
    transforms: &mut SparseSet<Transform>,
    parents: &SparseSet<Parent>,
    e: EntityId,
    translation: Vec3,
    rotation: Quat,
) {
    let parent = parents.get(e).map(|p| p.entity).filter(|&p| p != e);
    let (lt, lr) = match parent {
        None => (translation, rotation),
        Some(p) => {
            let pm = world_matrix(transforms, parents, p);
            let (_, pr, _) = pm.to_scale_rotation_translation();
            (pm.inverse().transform_point3(translation), (pr.inverse() * rotation).normalize())
        }
    };
    if let Some(t) = transforms.get_mut(e) {
        t.translation = lt;
        t.rotation = lr;
    }
}

/// Sorted entity list of a storage. Storage order depends on insert/remove history; sorting makes
/// every system visit entities in id order regardless, which keeps branches and replays equal.
pub(crate) fn sorted<T>(s: &SparseSet<T>) -> Vec<EntityId> {
    let mut v = s.entities().to_vec();
    v.sort_unstable();
    v
}

/// The first active camera by entity id, as the renderer picks it.
pub(crate) fn active_camera(world: &World) -> Option<EntityId> {
    let cams = world.view::<Camera>();
    cams.iter().filter(|(_, c)| c.active).map(|(e, _)| e).min()
}

/// Resolves an entity reference written by an agent: a name, or a numeric id as a string.
pub(crate) fn find(world: &World, name: &str) -> Option<EntityId> {
    if name.is_empty() {
        return None;
    }
    world.find(name).or_else(|| name.parse::<u64>().ok().map(EntityId).filter(|&e| world.contains(e)))
}

/// Frame-rate independent exponential smoothing factor: `0` snaps, higher values follow faster.
/// `smoothing` is roughly "how many times per second the gap closes by ~63%".
pub(crate) fn smooth_factor(smoothing: f32, dt: f32) -> f32 {
    if smoothing <= 0.0 { 1.0 } else { 1.0 - velay_core::exact::exp(-smoothing * dt) }
}
