//! Things that move with a figure's bones and are files of their own: clothes, armour, hair.

use crate::animator::AnimationLibrary;
use crate::clip::LocalPose;
use crate::dangle::BoneSprings;
use crate::layered::unskinned;
use crate::limbs::{Touch, find};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::builtin::MeshSource;
use velay_core::{Component, EntityId, MeshRenderer, Parent, Pose, Time, World};

/// On a skinned mesh that a figure wears: it moves as the figure's bones do, each of its own bones as the one
/// of the same name. So one set of clothes, armour or hair (`forge.strands`) is put on or taken off without
/// the figure being made again. Hang it from the figure (`Parent`), at its origin. Bones only it has, such as
/// those of a cape, keep their places on the others, and `BoneSprings` swings them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Worn {
    /// The figure that wears it, by name. Empty: the one it hangs from.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub of: String,
    /// Why it isn't moving, if something is wrong. Kept by the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Component for Worn {
    const NAME: &'static str = "Worn";
}

/// Moves what is worn, after the figures themselves.
pub(crate) fn wear(world: &mut World, lib: &mut AnimationLibrary, recheck: bool) {
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let touch = world.resource::<Touch>().copied();
    let mut all: Vec<EntityId> = world.view::<Worn>().entities().to_vec();
    all.sort();
    for e in all {
        let made = pose_of(world, lib, e, recheck);
        let error = match made {
            Ok((mut pose, rig)) => {
                if let Some(mut s) = world.get::<BoneSprings>(e) {
                    let own = velay_core::global_transform(world, e);
                    let push = |from: Vec3, at: Vec3, r: f32| touch.and_then(|t| (t.push)(world, e, from, at, r));
                    s.swing(&mut pose, &rig.skeleton, own, push, dt);
                    world.insert(e, s);
                }
                let joints = pose.skin_matrices(&rig.skeleton).iter().map(Mat4::to_cols_array).collect();
                world.insert(e, Pose { joints });
                None
            }
            Err(err) => Some(err),
        };
        if let Some(w) = world.get::<Worn>(e).filter(|w| w.error != error) {
            world.insert(e, Worn { error, ..w });
        }
    }
}

type Made = (LocalPose, std::sync::Arc<crate::animator::RigData>);

/// The pose of `e`, taken from the figure that wears it.
fn pose_of(world: &World, lib: &mut AnimationLibrary, e: EntityId, recheck: bool) -> Result<Made, String> {
    let asset = |e: EntityId| match world.get::<MeshRenderer>(e).map(|m| m.mesh) {
        Some(MeshSource::Asset { asset }) if asset.ends_with(".glb") => Some(asset),
        _ => None,
    };
    let of = world.get::<Worn>(e).map(|w| w.of).unwrap_or_default();
    let by = match of.is_empty() {
        true => {
            world.get::<Parent>(e).map(|p| p.entity).ok_or("nobody wears it: give it a Parent, or a figure in `of`")?
        }
        false => world.find(&of).ok_or_else(|| format!("no entity {of:?} to wear it"))?,
    };
    let rig = lib.rig(&asset(e).ok_or("what is worn is a skinned .glb")?, recheck)?;
    let mut out = LocalPose::rest(&rig.skeleton);
    let animated = world.get::<crate::Animator>(by).and_then(|a| a.rig);
    let Some(theirs) = animated.or_else(|| asset(by)) else {
        return Err("who wears it is no figure: its mesh is no .glb with bones".into());
    };
    let theirs = lib.rig(&theirs, recheck)?;
    // One that is not animated stands as its file has it.
    let pose = world.get::<Pose>(by).and_then(|p| unskinned(&p, &theirs.skeleton));
    let pose = pose.unwrap_or_else(|| LocalPose::rest(&theirs.skeleton));
    let mut shared = 0;
    for (i, b) in rig.skeleton.bones.iter().enumerate() {
        if let Some(j) = find(&theirs.skeleton, &b.name) {
            (out.rotations[i], out.translations[i]) = (pose.rotations[j], pose.translations[j]);
            shared += 1;
        }
    }
    if shared == 0 {
        return Err("it has no bone in common with who wears it".into());
    }
    Ok((out, rig))
}
