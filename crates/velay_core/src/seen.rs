//! How a mesh is shown to the camera, wherever the camera is: from how far ([`DrawDistance`]), and
//! turned toward it ([`Billboard`]).

use crate::storage::SparseSet;
use crate::{Component, EntityId, Parent, exact};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_true(v: &bool) -> bool {
    *v
}

/// The meshes of this entity, and of all under it, are drawn only while the camera is between `from`
/// and `to` metres away from it. Leave small things out past where anyone would miss them, or give one
/// thing several versions, each an entity in the same place with the next range (a detailed one to 40,
/// a plain one from 40 to 200, a `Billboard` picture of it from 200): with the same `fade` they melt
/// into each other a pixel at a time, neither popping nor thinning. (A mesh of many triangles also
/// simplifies by itself with distance, `Environment::lod_pixels`; that needs nothing.)
///
/// On an entity with a `Scatter`, each thing it sets out counts its own distance. The nearest
/// `DrawDistance` up the tree is the one that counts, from where its own entity stands. It is only about what is drawn: colliders, lights
/// and scripts go on as they are. An orthographic camera is as near to everything as can be.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct DrawDistance {
    /// Nearer than this it isn't drawn.
    #[serde(skip_serializing_if = "is_zero")]
    pub from: f32,
    /// Further than this it isn't drawn; 0 for no end.
    pub to: f32,
    /// Over how many metres, just before `from` and before `to`, it comes and goes. 0: all at once.
    pub fade: f32,
}
impl Component for DrawDistance {
    const NAME: &'static str = "DrawDistance";
}

impl Default for DrawDistance {
    fn default() -> Self {
        DrawDistance { from: 0.0, to: 0.0, fade: 3.0 }
    }
}

/// How much of a thing a distance leaves of it ([`DrawDistance::at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shown {
    Whole,
    /// This much of it, 0 to 1, is gone.
    Going(f32),
    /// This much of it, 0 to 1, isn't there yet: just what a neighbour that is `Going` leaves free.
    Coming(f32),
    No,
}

impl Shown {
    /// Whether more than half of it is there: enough to cast a shadow and be clicked on.
    pub fn mostly(self) -> bool {
        match self {
            Shown::Whole => true,
            Shown::Going(g) | Shown::Coming(g) => g <= 0.5,
            Shown::No => false,
        }
    }
}

impl DrawDistance {
    /// How it shows at `distance` metres.
    pub fn at(&self, distance: f32) -> Shown {
        // How far along `edge`'s band the distance is, 0 to 1.
        let past = |edge: f32| {
            let fade = self.fade.max(0.0).min(edge);
            if distance >= edge {
                1.0
            } else if fade <= 0.0 {
                0.0
            } else {
                ((distance - (edge - fade)) / fade).max(0.0)
            }
        };
        let come = if self.from > 0.0 { past(self.from) } else { 1.0 };
        let gone = if self.to > 0.0 { past(self.to) } else { 0.0 };
        match (come, gone) {
            (c, g) if c <= 0.0 || g >= 1.0 => Shown::No,
            // (Where the bands lie over each other, the one that takes more of it.)
            (c, g) if g > 0.0 && g >= 1.0 - c => Shown::Going(g),
            (c, _) if c < 1.0 => Shown::Coming(1.0 - c),
            _ => Shown::Whole,
        }
    }
}

/// The range `e` is drawn in, its own or the nearest above it, and whose it is.
pub fn draw_range(
    e: EntityId,
    ranges: &SparseSet<DrawDistance>,
    parents: &SparseSet<Parent>,
) -> Option<(DrawDistance, EntityId)> {
    if ranges.is_empty() {
        return None;
    }
    let mut at = e;
    // (Bounded, in case of a ring of parents.)
    for _ in 0..64 {
        if let Some(r) = ranges.get(at) {
            return Some((*r, at));
        }
        at = parents.get(at)?.entity;
    }
    None
}

/// Where the world is looked at from, which `DrawDistance` and `Billboard` go by.
#[derive(Clone, Copy, Debug)]
pub struct Viewer {
    pub eye: Vec3,
    pub forward: Vec3,
    /// It sees everything along `forward`, wherever it is.
    pub ortho: bool,
}

impl Viewer {
    /// How far a thing at `at` counts as being away (from an orthographic camera nothing is).
    pub fn distance(&self, at: Vec3) -> f32 {
        if self.ortho { 0.0 } else { self.eye.distance(at) }
    }

    /// The turn that brings a thing at `at` round to face it with its +Z.
    pub fn facing(&self, at: Vec3, board: &Billboard) -> Quat {
        let to = if self.ortho { -self.forward } else { self.eye - at };
        let turn = Quat::from_rotation_y(exact::atan2(to.x, to.z));
        if board.upright {
            turn
        } else {
            turn * Quat::from_rotation_x(-exact::atan2(to.y, (to.x * to.x + to.z * to.z).sqrt()))
        }
    }

    /// Where a `Billboard` is drawn: `place` is where it would stand, `own` its `Transform`'s rotation.
    pub fn turned(&self, place: glam::Mat4, own: Quat, board: &Billboard) -> glam::Mat4 {
        let (size, _, at) = place.to_scale_rotation_translation();
        glam::Mat4::from_scale_rotation_translation(size, self.facing(at, board) * own, at)
    }
}

/// The mesh of this entity turns to face the camera, wherever that goes: a tree far away as one
/// picture on a card, a glow, a marker. Its front is its +Z; the rotation of its own `Transform` is kept
/// on top, so a `plane`, which lies flat, stands up as a card with `rotation: [90, 0, 0]`. On an entity
/// with a `Scatter`, everything it sets out turns.
///
/// Only what is drawn turns, its shadow with it; a collider stays as it stands.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Billboard {
    /// It stays upright and only turns about, as a tree should. Off, it tilts up and down too.
    #[serde(skip_serializing_if = "is_true")]
    pub upright: bool,
}
impl Component for Billboard {
    const NAME: &'static str = "Billboard";
}

impl Default for Billboard {
    fn default() -> Self {
        Billboard { upright: true }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_billboard_faces_the_eye() {
        let v = Viewer { eye: Vec3::new(3.0, 4.0, -2.0), forward: Vec3::NEG_Z, ortho: false };
        let at = Vec3::new(-1.0, 1.0, 5.0);
        let to = (v.eye - at).normalize();
        assert!((v.facing(at, &Billboard { upright: false }) * Vec3::Z).distance(to) < 1e-5);
        let level = Vec3::new(to.x, 0.0, to.z).normalize();
        assert!((v.facing(at, &Billboard::default()) * Vec3::Z).distance(level) < 1e-5);
        assert!((v.facing(at, &Billboard::default()) * Vec3::Y).distance(Vec3::Y) < 1e-6);
    }

    #[test]
    fn one_range_goes_as_the_next_comes() {
        let near = DrawDistance { to: 40.0, fade: 4.0, ..Default::default() };
        let far = DrawDistance { from: 40.0, to: 90.0, fade: 4.0 };
        assert_eq!((near.at(0.0), far.at(0.0)), (Shown::Whole, Shown::No));
        assert_eq!((near.at(36.0), far.at(36.0)), (Shown::Whole, Shown::No));
        assert_eq!((near.at(37.0), far.at(37.0)), (Shown::Going(0.25), Shown::Coming(0.75)));
        assert_eq!((near.at(40.0), far.at(40.0)), (Shown::No, Shown::Whole));
        assert_eq!(far.at(88.0), Shown::Going(0.5));
        assert_eq!(far.at(90.0), Shown::No);
        assert_eq!(DrawDistance::default().at(1e6), Shown::Whole, "no end unless one is given");
        let sudden = DrawDistance { to: 10.0, fade: 0.0, ..Default::default() };
        assert_eq!((sudden.at(9.99), sudden.at(10.0)), (Shown::Whole, Shown::No));
    }
}
