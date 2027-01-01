//! Clips made for one skeleton played on another: bones are matched by name (Mixamo's, Unreal's and
//! the forge's own), and each is turned the way its counterpart turns, whatever pose either rig
//! rests in and however long its limbs are.

use crate::animator::RigData;
use crate::clip::{Clip, LocalPose, Track};
use crate::layered::root_bone;
use crate::limbs::{arc, turned};
use glam::{Mat4, Quat, Vec3};
use velay_core::mesh::Skeleton;

/// Keys a second in a clip that was carried over.
const FPS: f32 = 30.0;

/// The forge's name for a bone known under another, or the bone's own name in small letters.
fn plain(name: &str) -> String {
    let n = name.rsplit([':', '|']).next().unwrap_or(name).to_lowercase().replace([' ', '.', '-'], "_");
    let n = n.trim_start_matches("mixamorig").trim_start_matches('_').to_string();
    let (side, stem) = if let Some(s) = n.strip_prefix("left") {
        ("_l", s.trim_start_matches('_').to_string())
    } else if let Some(s) = n.strip_prefix("right") {
        ("_r", s.trim_start_matches('_').to_string())
    } else if let Some(s) = n.strip_suffix("_l").or(n.strip_suffix("_left")) {
        ("_l", s.to_string())
    } else if let Some(s) = n.strip_suffix("_r").or(n.strip_suffix("_right")) {
        ("_r", s.to_string())
    } else {
        ("", n.clone())
    };
    let stem = match stem.as_str() {
        "pelvis" | "hip" if side.is_empty() => "hips",
        "spine_01" | "spine1" if side.is_empty() => "spine",
        "spine_03" | "spine2" | "upperchest" | "upper_chest" => "chest",
        "neck_01" | "neck1" => "neck",
        "clavicle" => "shoulder",
        "arm" | "upperarm" | "uparm" => "upper_arm",
        "forearm" | "lowerarm" => "lower_arm",
        "upleg" | "upperleg" | "upper_leg" => "thigh",
        "leg" | "calf" | "lowerleg" | "lower_leg" => "shin",
        "toebase" | "ball" | "toe" => "toes",
        s => s,
    };
    format!("{stem}{side}")
}

fn at(m: &Mat4) -> Vec3 {
    m.w_axis.truncate()
}

/// Which bone of `from` each bone of `to` follows.
fn matches(from: &Skeleton, to: &Skeleton) -> Vec<Option<usize>> {
    let names: Vec<_> = from.bones.iter().map(|b| plain(&b.name)).collect();
    // Mixamo's first of three spine bones is "Spine", its second "Spine1": the first of a name wins.
    to.bones.iter().map(|b| names.iter().position(|n| *n == plain(&b.name))).collect()
}

/// The turn about the upright that makes `from`'s left and right `to`'s: rigs are built facing
/// different ways.
fn facing(from: &[Mat4], to: &[Mat4], pairs: &[Option<usize>], skel: &Skeleton) -> Quat {
    let side = |l: &str, r: &str| {
        let i = |n: &str| skel.bones.iter().position(|b| plain(&b.name) == n);
        let (l, r) = (i(l)?, i(r)?);
        let (a, b) = (at(&from[pairs[r]?]) - at(&from[pairs[l]?]), at(&to[r]) - at(&to[l]));
        let (a, b) = (a.with_y(0.0).try_normalize()?, b.with_y(0.0).try_normalize()?);
        Some(Quat::from_rotation_y(velay_core::exact::atan2(a.cross(b).y, a.dot(b))))
    };
    side("thigh_l", "thigh_r").or_else(|| side("upper_arm_l", "upper_arm_r")).unwrap_or(Quat::IDENTITY)
}

/// `rig` with the clips of `other` added, made to fit it. A clip `rig` has itself stays its own.
pub(crate) fn with_clips_of(rig: &RigData, other: &RigData) -> Result<RigData, String> {
    let (from, to) = (&other.skeleton, &rig.skeleton);
    let pairs = matches(from, to);
    // Some rigs have a bone on the ground above the hips.
    let hips = to.bones.iter().position(|b| plain(&b.name) == "hips").unwrap_or_else(|| root_bone(to));
    let shared = pairs.iter().flatten().count();
    if shared < 3 || pairs[hips].is_none() {
        let names = |s: &Skeleton| s.bones.iter().take(8).map(|b| b.name.clone()).collect::<Vec<_>>();
        return Err(format!(
            "the two skeletons have {shared} bones in common, too few or without the hips to carry clips over \
             ({:?}... and {:?}...)",
            names(from),
            names(to)
        ));
    }
    let (rest_a, rest_b) = (LocalPose::rest(from).model_matrices(from), LocalPose::rest(to).model_matrices(to));
    let turn = facing(&rest_a, &rest_b, &pairs, to);
    // How each bone must turn first so that it lies as its counterpart does: one rig rests with its
    // arms out, another with them down.
    let mut lay: Vec<Quat> = Vec::with_capacity(to.bones.len());
    for (i, bone) in to.bones.iter().enumerate() {
        let below = to.bones.iter().enumerate().filter(|(_, b)| b.parent == Some(i as u16));
        let own = below.filter_map(|(k, _)| Some((k, pairs[i]?, pairs[k]?))).next();
        lay.push(match own {
            Some((k, a, b)) => arc(at(&rest_b[k]) - at(&rest_b[i]), turn * (at(&rest_a[b]) - at(&rest_a[a]))),
            // A hand lies as its arm does.
            None => bone.parent.map_or(Quat::IDENTITY, |p| lay[p as usize]),
        });
    }
    let hips_from = pairs[hips].unwrap();
    let size = at(&rest_b[hips]).y / at(&rest_a[hips_from]).y;
    let size = if size.is_finite() && size > 0.0 { size } else { 1.0 };
    let mut clips = rig.clips.clone();
    for c in other.clips.iter().filter(|c| rig.clip(&c.name).is_none()) {
        let keys = ((c.duration * FPS).ceil() as usize).max(1);
        let times: Vec<f32> = (0..=keys).map(|k| c.duration * k as f32 / keys as f32).collect();
        let mut tracks: Vec<Track> = (0..to.bones.len())
            .filter(|i| pairs[*i].is_some())
            .map(|i| Track { bone: to.bones[i].name.clone(), times: times.clone(), ..Default::default() })
            .collect();
        // Sampled as if it didn't loop: the last key is the clip's own end, not its start.
        let once = Clip { looping: false, ..c.clone() };
        for t in &times {
            let src = once.sample(from, *t).model_matrices(from);
            let mut pose = LocalPose::rest(to);
            let mut own: Vec<Quat> = Vec::with_capacity(to.bones.len());
            let mut n = 0;
            for (i, b) in to.bones.iter().enumerate() {
                let above = b.parent.map_or(Quat::IDENTITY, |p| own[p as usize]);
                let mut here = above * b.rest.rotation;
                if let Some(a) = pairs[i] {
                    let moved = turned(&src[a]) * turned(&rest_a[a]).inverse();
                    here = turn * moved * turn.inverse() * lay[i] * turned(&rest_b[i]);
                    pose.rotations[i] = (above.inverse() * here).normalize();
                    tracks[n].rotations.push(pose.rotations[i]);
                    if i == hips {
                        // In the space of the bone above, which stays where it rests.
                        let gone = turn * (at(&src[a]) - at(&rest_a[a])) * size;
                        let above = b.parent.map_or(Mat4::IDENTITY, |p| rest_b[p as usize]);
                        tracks[n].translations.push(above.inverse().transform_point3(at(&rest_b[i]) + gone));
                    }
                    n += 1;
                }
                own.push(here.normalize());
            }
        }
        clips.push(Clip { speed: c.speed * size, tracks, ..c.clone() });
    }
    Ok(RigData { skeleton: to.clone(), clips, morph_targets: rig.morph_targets.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animator::standard_rig;

    #[test]
    fn names_from_other_tools_are_known() {
        for (theirs, ours) in [
            ("mixamorig:LeftUpLeg", "thigh_l"),
            ("mixamorig:RightForeArm", "lower_arm_r"),
            ("mixamorig:Spine2", "chest"),
            ("mixamorig:LeftToeBase", "toes_l"),
            ("clavicle_r", "shoulder_r"),
            ("calf_l", "shin_l"),
            ("pelvis", "hips"),
            ("spine_03", "chest"),
            ("UpperArm.L", "upper_arm_l"),
            ("hand_r", "hand_r"),
            ("head", "head"),
        ] {
            assert_eq!(plain(theirs), ours);
        }
    }

    /// The standard rig renamed as Mixamo does, half as large, facing the other way, resting with
    /// its arms straight out and with bones that point where they please.
    fn stranger() -> RigData {
        let rig = standard_rig();
        let skel = &rig.skeleton;
        let back = Quat::from_rotation_y(std::f32::consts::PI);
        let mut rest = LocalPose::rest(skel);
        for (s, z) in [("l", -1.0f32), ("r", 1.0)] {
            rest.rotations[crate::humanoid::bone(&format!("upper_arm_{s}"))] =
                Quat::from_rotation_z(z * 50f32.to_radians());
        }
        let theirs = |n: &str| {
            let (side, stem) = match (n.strip_suffix("_l"), n.strip_suffix("_r")) {
                (Some(s), _) => ("Left", s),
                (_, Some(s)) => ("Right", s),
                _ => ("", n),
            };
            let stem = match stem {
                "chest" => "Spine2",
                "upper_arm" => "Arm",
                "lower_arm" => "ForeArm",
                "thigh" => "UpLeg",
                "shin" => "Leg",
                "toes" => "ToeBase",
                s => s,
            };
            format!("mixamorig:{side}{stem}")
        };
        // Every bone's own axes are turned by the same odd turn.
        let odd = Quat::from_euler(glam::EulerRot::XYZ, 0.4, -1.0, 2.0);
        let model = rest.model_matrices(skel);
        let place: Vec<Mat4> =
            model.iter().map(|m| Mat4::from_rotation_translation(back * turned(m) * odd, back * at(m) * 0.5)).collect();
        let bones = skel
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let local = b.parent.map_or(place[i], |p| place[p as usize].inverse() * place[i]);
                let (_, rotation, translation) = local.to_scale_rotation_translation();
                velay_core::mesh::Bone {
                    name: theirs(&b.name),
                    parent: b.parent,
                    rest: velay_core::Transform { rotation, translation, ..Default::default() },
                    inverse_bind: place[i].inverse().to_cols_array(),
                }
            })
            .collect();
        let skeleton = Skeleton { bones };
        // The walk, as this skeleton would have it.
        let walk = rig.clip("walk").unwrap();
        let mut tracks: Vec<Track> =
            skeleton.bones.iter().map(|b| Track { bone: b.name.clone(), ..Default::default() }).collect();
        for k in 0..=30 {
            let t = walk.duration * k as f32 / 30.0 * (1.0 - 1e-6);
            let m = walk.sample(skel, t).model_matrices(skel);
            let p: Vec<Mat4> =
                m.iter().map(|m| Mat4::from_rotation_translation(back * turned(m) * odd, back * at(m) * 0.5)).collect();
            for (i, b) in skeleton.bones.iter().enumerate() {
                let local = b.parent.map_or(p[i], |q| p[q as usize].inverse() * p[i]);
                let (_, r, tr) = local.to_scale_rotation_translation();
                tracks[i].times.push(walk.duration * k as f32 / 30.0);
                tracks[i].rotations.push(r);
                if b.parent.is_none() {
                    tracks[i].translations.push(tr);
                }
            }
        }
        let clip = Clip { name: "stroll".into(), speed: walk.speed * 0.5, tracks, ..walk.clone() };
        RigData { skeleton, clips: vec![clip], morph_targets: Vec::new() }
    }

    #[test]
    fn a_walk_from_another_skeleton_is_the_same_walk() {
        let rig = standard_rig();
        let both = with_clips_of(&rig, &stranger()).unwrap();
        let (walk, stroll) = (rig.clip("walk").unwrap(), both.clip("stroll").unwrap());
        assert!((stroll.speed - walk.speed).abs() < 1e-3);
        for t in [0.0, 0.2, 0.5, 0.8] {
            let a = walk.sample(&rig.skeleton, t).model_matrices(&rig.skeleton);
            let b = stroll.sample(&rig.skeleton, t).model_matrices(&rig.skeleton);
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                let off = at(a).distance(at(b));
                assert!(off < 0.02, "{} is {off} m away at {t}", rig.skeleton.bones[i].name);
                let apart = turned(a).angle_between(turned(b)).to_degrees();
                assert!(apart < 3.0, "{} is turned {apart} degrees at {t}", rig.skeleton.bones[i].name);
            }
        }
    }

    /// `rig` with a bone on the ground above everything, turned and moved off the middle.
    fn on_a_root(rig: &RigData) -> RigData {
        let mut rig =
            RigData { skeleton: rig.skeleton.clone(), clips: Vec::new(), morph_targets: rig.morph_targets.clone() };
        let place = velay_core::Transform {
            translation: Vec3::new(0.1, 0.05, -0.2),
            rotation: Quat::from_rotation_x(0.7),
            ..Default::default()
        };
        let back = place.matrix().inverse();
        for b in &mut rig.skeleton.bones {
            b.parent = Some(b.parent.map_or(0, |p| p + 1));
            if b.parent == Some(0) {
                let (_, r, t) = (back * b.rest.matrix()).to_scale_rotation_translation();
                (b.rest.rotation, b.rest.translation) = (r, t);
            }
        }
        let bind = back.to_cols_array();
        let root = velay_core::mesh::Bone { name: "root".into(), parent: None, rest: place, inverse_bind: bind };
        rig.skeleton.bones.insert(0, root);
        rig
    }

    #[test]
    fn hips_under_a_bone_on_the_ground_still_go_up_and_down() {
        let rig = standard_rig();
        let to = on_a_root(&rig);
        let both = with_clips_of(&to, &rig).unwrap();
        for name in ["walk", "kneel"] {
            let (a, b) = (rig.clip(name).unwrap(), both.clip(name).unwrap());
            for t in [0.1, 0.45, 0.8].map(|t| t * a.duration) {
                let a = a.sample(&rig.skeleton, t).model_matrices(&rig.skeleton);
                let b = b.sample(&to.skeleton, t).model_matrices(&to.skeleton);
                for (i, (a, b)) in a.iter().zip(&b[1..]).enumerate() {
                    let off = at(a).distance(at(b));
                    assert!(off < 0.03, "{name}: {} is {off} m away at {t}", rig.skeleton.bones[i].name);
                }
            }
        }
    }

    #[test]
    fn a_skeleton_with_nothing_in_common_says_so() {
        let mut odd = stranger();
        for (i, b) in odd.skeleton.bones.iter_mut().enumerate() {
            b.name = format!("leg{i}");
        }
        assert!(with_clips_of(&standard_rig(), &odd).unwrap_err().contains("in common"));
    }
}
