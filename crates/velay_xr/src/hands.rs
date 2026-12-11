//! Bare hands: the runtime's hand tracking (`XR_EXT_hand_tracking`), each hand's 26 joints a
//! frame, and its hand mesh (`XR_FB_hand_tracking_mesh`), served once as an asset at
//! [`velay_core::XrHand::MESH_ASSETS`] so a game can draw the hand posed by the joints
//! ([`velay_core::hand::HandMesh::skin`]), as the system's own hands are drawn.

use crate::rig::Pose;
use openxr as xr;
use std::path::PathBuf;
use velay_core::XrHand;
use velay_core::hand::{HandMesh, JOINTS};

/// One hand's joints in the tracking space: pose and radius.
pub type Joints = [(Pose, f32); JOINTS];

pub(crate) struct Hands {
    trackers: [Option<xr::HandTracker>; 2],
    meshes: bool,
    served: [bool; 2],
    root: Option<PathBuf>,
}

impl Hands {
    /// Hand trackers for both hands, when the runtime has hand tracking (`enabled`); `meshes`:
    /// it has the hand mesh too.
    pub fn new(session: &xr::Session<xr::Vulkan>, enabled: bool, meshes: bool, root: Option<PathBuf>) -> Hands {
        let make = |hand| {
            if !enabled {
                return None;
            }
            session.create_hand_tracker(hand).map_err(|e| log::warn!("XR hand tracker: {e}")).ok()
        };
        let trackers = [make(xr::Hand::LEFT), make(xr::Hand::RIGHT)];
        log::info!(
            "XR hand joints {}, hand mesh {}",
            if trackers.iter().all(Option::is_some) { "on" } else { "off" },
            if meshes && enabled { "on" } else { "off" }
        );
        Hands { trackers, meshes: meshes && enabled, served: [false; 2], root }
    }

    /// Each bare hand's joints at `time` in `base` (`None` for a controller, or a hand the
    /// runtime isn't tracking), serving each side's mesh the first time it's tracked.
    pub fn locate(
        &mut self,
        instance: &xr::Instance,
        base: &xr::Space,
        time: xr::Time,
        bare: [bool; 2],
    ) -> [Option<Joints>; 2] {
        let mut out = [None, None];
        for side in 0..2 {
            let Some(tracker) = &self.trackers[side] else { continue };
            if !bare[side] {
                continue;
            }
            let Ok(Some(found)) = base.locate_hand_joints(tracker, time) else { continue };
            let valid = xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID;
            if !found.iter().all(|j| j.location_flags.contains(valid)) {
                continue;
            }
            out[side] = Some(std::array::from_fn(|i| (crate::session::pose(found[i].pose), found[i].radius)));
            if self.meshes && !self.served[side] {
                self.served[side] = true;
                match mesh(instance, tracker) {
                    Ok(m) => {
                        log::info!(
                            "XR hand mesh {side}: {} vertices, {} triangles",
                            m.positions.len(),
                            m.indices.len() / 3
                        );
                        let key = XrHand::MESH_ASSETS[side];
                        velay_assets::put(velay_assets::resolve(self.root.as_deref(), key), m.to_bytes());
                    }
                    Err(e) => log::warn!("XR hand mesh {side}: {e}"),
                }
            }
        }
        out
    }
}

/// The runtime's mesh of `tracker`'s hand, asked for twice: its sizes, then its contents.
fn mesh(instance: &xr::Instance, tracker: &xr::HandTracker) -> Result<HandMesh, String> {
    let ext = instance.exts().fb_hand_tracking_mesh.as_ref().ok_or("no XR_FB_hand_tracking_mesh")?;
    let mut m: xr::sys::HandTrackingMeshFB = unsafe { std::mem::zeroed() };
    m.ty = xr::sys::HandTrackingMeshFB::TYPE;
    let r = unsafe { (ext.get_hand_mesh)(tracker.as_raw(), &mut m) };
    if r != xr::sys::Result::SUCCESS {
        return Err(format!("sizes: {r}"));
    }
    let (joints, verts, indices) =
        (m.joint_count_output as usize, m.vertex_count_output as usize, m.index_count_output as usize);
    let mut bind = vec![xr::Posef::IDENTITY; joints];
    let mut radii = vec![0.0f32; joints];
    let mut parents = vec![xr::HandJoint::PALM; joints];
    let mut positions = vec![xr::Vector3f::default(); verts];
    let mut normals = vec![xr::Vector3f::default(); verts];
    let mut uvs = vec![xr::Vector2f::default(); verts];
    let mut blend_indices = vec![xr::sys::Vector4sFB { x: 0, y: 0, z: 0, w: 0 }; verts];
    let mut blend_weights = vec![xr::Vector4f::default(); verts];
    let mut index_data = vec![0i16; indices];
    m.joint_capacity_input = joints as u32;
    m.joint_bind_poses = bind.as_mut_ptr();
    m.joint_radii = radii.as_mut_ptr();
    m.joint_parents = parents.as_mut_ptr();
    m.vertex_capacity_input = verts as u32;
    m.vertex_positions = positions.as_mut_ptr();
    m.vertex_normals = normals.as_mut_ptr();
    m.vertex_u_vs = uvs.as_mut_ptr();
    m.vertex_blend_indices = blend_indices.as_mut_ptr();
    m.vertex_blend_weights = blend_weights.as_mut_ptr();
    m.index_capacity_input = indices as u32;
    m.indices = index_data.as_mut_ptr();
    let r = unsafe { (ext.get_hand_mesh)(tracker.as_raw(), &mut m) };
    if r != xr::sys::Result::SUCCESS {
        return Err(format!("contents: {r}"));
    }
    let v3 = |v: &xr::Vector3f| [v.x, v.y, v.z];
    Ok(HandMesh {
        bind: bind
            .iter()
            .map(|p| {
                (
                    [p.position.x, p.position.y, p.position.z],
                    [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w],
                )
            })
            .collect(),
        positions: positions.iter().map(v3).collect(),
        normals: normals.iter().map(v3).collect(),
        uvs: uvs.iter().map(|v| [v.x, v.y]).collect(),
        joints: blend_indices.iter().map(|b| [b.x, b.y, b.z, b.w].map(|i| i.max(0) as u16)).collect(),
        weights: blend_weights.iter().map(|w| [w.x, w.y, w.z, w.w]).collect(),
        indices: index_data.iter().map(|i| *i as u16 as u32).collect(),
    })
}
