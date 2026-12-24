//! Keyframe animation clips on a named skeleton, and how to sample them.
//!
//! A clip stores, per bone, local rotations (and optionally translations) relative to the
//! bone's *parent*, keyed at shared times. Forge skeletons rest with identity rotations, so a
//! clip rotation is directly the bone's pose rotation and reads in model axes: +X is the
//! figure's right, +Y up, -Z forward. That is why `+X` rotations swing hanging limbs forward
//! and lean upright bones backward — one rule for every bone, no per-bone roll to get wrong.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use velay_core::mesh::Skeleton;

/// One animation clip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub name: String,
    /// Length in seconds. Looping clips repeat with period `duration`; the last key equals the
    /// first so the seam is exact.
    pub duration: f32,
    pub looping: bool,
    /// Ground speed (m/s) the clip was authored for. Locomotion clips are in place; the game
    /// moves the entity at `speed × Animator.speed` so feet stay planted.
    #[serde(default)]
    pub speed: f32,
    pub tracks: Vec<Track>,
}

/// Keys for one bone. `rotations` (and `translations`, when present) have one entry per time.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub bone: String,
    pub times: Vec<f32>,
    pub rotations: Vec<Quat>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub translations: Vec<Vec3>,
}

/// A local pose: one rotation and translation per skeleton bone.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPose {
    pub rotations: Vec<Quat>,
    pub translations: Vec<Vec3>,
}

impl LocalPose {
    /// The skeleton's rest pose.
    pub fn rest(skel: &Skeleton) -> LocalPose {
        LocalPose {
            rotations: skel.bones.iter().map(|b| b.rest.rotation).collect(),
            translations: skel.bones.iter().map(|b| b.rest.translation).collect(),
        }
    }

    /// Blends toward `other` by `t` (0 = self, 1 = other), shortest-path for rotations.
    pub fn blend(&self, other: &LocalPose, t: f32) -> LocalPose {
        LocalPose {
            rotations: self.rotations.iter().zip(&other.rotations).map(|(a, b)| slerp_short(*a, *b, t)).collect(),
            translations: self.translations.iter().zip(&other.translations).map(|(a, b)| a.lerp(*b, t)).collect(),
        }
    }

    /// Model-space bone matrices (parents are listed before children).
    pub fn model_matrices(&self, skel: &Skeleton) -> Vec<Mat4> {
        let mut out: Vec<Mat4> = Vec::with_capacity(skel.bones.len());
        for (i, b) in skel.bones.iter().enumerate() {
            let local = Mat4::from_scale_rotation_translation(b.rest.scale, self.rotations[i], self.translations[i]);
            let m = match b.parent {
                Some(p) => out[p as usize] * local,
                None => local,
            };
            out.push(m);
        }
        out
    }

    /// Skinning matrices (`model pose × inverse bind`), the `Pose` component's contract.
    pub fn skin_matrices(&self, skel: &Skeleton) -> Vec<Mat4> {
        self.model_matrices(skel)
            .into_iter()
            .zip(&skel.bones)
            .map(|(m, b)| m * Mat4::from_cols_array(&b.inverse_bind))
            .collect()
    }
}

impl Track {
    /// Gives the translations their own key `times`. Where those aren't the rotations', both are
    /// read at every time either has.
    pub(crate) fn place(&mut self, times: Vec<f32>) {
        if times.len() != self.translations.len() || times.is_empty() {
            self.translations.clear();
            return;
        }
        if self.rotations.is_empty() {
            self.times = times;
            return;
        }
        if self.times == times {
            return;
        }
        let mut all: Vec<f32> = self.times.iter().chain(&times).copied().collect();
        all.sort_by(f32::total_cmp);
        all.dedup();
        let turned = |t: &f32| {
            let (a, b, f) = key_span(&self.times, *t);
            slerp_short(self.rotations[a], self.rotations[b], f)
        };
        let rotations = all.iter().map(turned).collect();
        let moved = |t: &f32| {
            let (a, b, f) = key_span(&times, *t);
            self.translations[a].lerp(self.translations[b], f)
        };
        self.translations = all.iter().map(moved).collect();
        (self.rotations, self.times) = (rotations, all);
    }
}

fn slerp_short(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if a.dot(b) < 0.0 { -b } else { b };
    a.slerp(b, t).normalize()
}

impl Clip {
    /// Whether it starts again at its end: as `asked`, or as the clip itself says.
    pub(crate) fn loops(&self, asked: Option<bool>) -> bool {
        asked.unwrap_or(self.looping)
    }

    /// The moment of the clip that shows at `time`, looping or not.
    pub(crate) fn moment(&self, time: f32, looping: bool) -> f32 {
        // Clips that loop end where they began, so its end is only just not reached.
        if looping && self.duration > 0.0 {
            time.rem_euclid(self.duration).min(self.duration * (1.0 - 1e-6))
        } else {
            time.clamp(0.0, self.duration.max(0.0))
        }
    }

    /// Samples the clip at `time` seconds onto a pose that starts as the skeleton's rest pose.
    /// Bones without a track keep their rest transform; looping clips wrap.
    pub fn sample(&self, skel: &Skeleton, time: f32) -> LocalPose {
        let mut pose = LocalPose::rest(skel);
        self.sample_into(skel, time, &mut pose);
        pose
    }

    /// Like [`Clip::sample`] but writes into an existing pose.
    pub fn sample_into(&self, skel: &Skeleton, time: f32, pose: &mut LocalPose) {
        let t = if self.looping && self.duration > 0.0 {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration.max(0.0))
        };
        for track in &self.tracks {
            let Some(bi) = skel.bones.iter().position(|b| b.name == track.bone) else { continue };
            if track.times.is_empty() {
                continue;
            }
            let (i0, i1, f) = key_span(&track.times, t);
            if !track.rotations.is_empty() {
                pose.rotations[bi] = slerp_short(track.rotations[i0], track.rotations[i1], f);
            }
            if !track.translations.is_empty() {
                pose.translations[bi] = track.translations[i0].lerp(track.translations[i1], f);
            }
        }
    }
}

/// The two keys around `t` and the blend factor between them.
fn key_span(times: &[f32], t: f32) -> (usize, usize, f32) {
    let n = times.len();
    if n == 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    if t >= times[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let i1 = times.partition_point(|&k| k <= t).min(n - 1);
    let i0 = i1 - 1;
    let span = (times[i1] - times[i0]).max(1e-6);
    (i0, i1, (t - times[i0]) / span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translations_with_times_of_their_own_are_kept_in_time() {
        let turn = |a: f32| Quat::from_rotation_y(a);
        let mut t = Track {
            times: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            rotations: [0.0, 0.5, 1.0, 1.5, 2.0].map(turn).to_vec(),
            translations: vec![Vec3::ZERO, Vec3::X * 2.0],
            ..Default::default()
        };
        t.place(vec![0.25, 1.75]);
        assert_eq!(t.times.len(), 7);
        assert_eq!((t.rotations.len(), t.translations.len()), (7, 7));
        let i = t.times.iter().position(|t| *t == 1.0).unwrap();
        assert!((t.translations[i].x - 1.0).abs() < 1e-5 && t.rotations[i].angle_between(turn(1.0)) < 1e-3);
        assert_eq!(t.translations[0], Vec3::ZERO);
    }

    #[test]
    fn key_span_interpolates() {
        let times = [0.0, 1.0, 2.0];
        assert_eq!(key_span(&times, 0.5), (0, 1, 0.5));
        assert_eq!(key_span(&times, 2.5), (2, 2, 0.0));
        assert_eq!(key_span(&times, -1.0), (0, 0, 0.0));
    }
}
