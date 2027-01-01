//! How a mesh is shown to the camera, wherever the camera is: from how far ([`DrawDistance`]),
//! turned toward it ([`Billboard`]), and as a picture of itself ([`Impostor`]).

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
/// a plain one from 40 to 200, a picture of it from 200: `impostor.bake` makes that one): with the same `fade` they melt
/// into each other a pixel at a time, neither popping nor thinning. (A mesh of many triangles also
/// simplifies by itself with distance, `Environment::lod_pixels`; that needs nothing.)
///
/// On an entity with a `Scatter`, each thing it sets out counts its own distance. Of
/// several `DrawDistance`s up the tree each counts, from where its own entity stands: a chimney seen to 40
/// in a house seen to 200, or a chimney's far version from 40 on, are gone with the house. It is only about what is drawn: colliders, lights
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
    /// `impostor.bake` writes here what `to` was before a stand-in took over from there (0 for no end), so
    /// it can be baked again. Nothing else reads it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended: Option<f32>,
}
impl Component for DrawDistance {
    const NAME: &'static str = "DrawDistance";
}

impl Default for DrawDistance {
    fn default() -> Self {
        DrawDistance { from: 0.0, to: 0.0, fade: 3.0, ended: None }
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

    /// How it shows where two distances have a say: as the one that takes more of it.
    pub fn and(self, other: Shown) -> Shown {
        let gone = |s: Shown| match s {
            Shown::Whole => 0.0,
            Shown::Going(g) | Shown::Coming(g) => g,
            Shown::No => 1.0,
        };
        if gone(other) > gone(self) { other } else { self }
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

/// The ranges `e` is drawn in and whose each is: its own first, then those up the tree.
pub fn draw_ranges<'a>(
    e: EntityId,
    ranges: &'a SparseSet<DrawDistance>,
    parents: &'a SparseSet<Parent>,
) -> impl Iterator<Item = (DrawDistance, EntityId)> + 'a {
    let first = (!ranges.is_empty()).then_some(e);
    // (Bounded, in case of a ring of parents.)
    std::iter::successors(first, |at| parents.get(*at).map(|p| p.entity))
        .take(64)
        .filter_map(|at| Some((*ranges.get(at)?, at)))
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

/// This mesh is cards with pictures of a thing from all round it, and of them only the one that shows it as
/// it is seen from where the camera is gets drawn (between two, each in part of the pixels). For things far
/// away, trees and whole houses, which then cost a card each whatever they are made of.
///
/// `impostor.bake {entity}` makes all of it: the pictures, the cards, and an entity `<name>_far` that takes
/// over from the thing with `DrawDistance`. The pictures keep colour, shape, roughness and glow, so the cards
/// are lit, shadowed and tinted as any mesh is. They stand still: nothing on them sways or plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Impostor {
    /// How many pictures there are round it, the first from its +Z.
    pub around: u32,
    /// From how many heights, from level with it up to not quite overhead, closest together at the bottom:
    /// 4 are at 0, 11, 32 and 58 degrees.
    pub above: u32,
    /// With this many pictures each way in a square (up to 32), they are spread evenly over all ways it can be seen
    /// from instead (an octahedron laid flat), and `around` and `above` don't count. For what is seen from high up
    /// as often as from the side: 8 makes 64 pictures about 18 degrees apart. 0 (default): in rows.
    #[serde(skip_serializing_if = "is_none")]
    pub grid: u32,
    /// With `grid`: from below as well, for what flies.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub below: bool,
}

fn is_none(n: &u32) -> bool {
    *n == 0
}
impl Component for Impostor {
    const NAME: &'static str = "Impostor";
}

impl Default for Impostor {
    fn default() -> Self {
        Impostor { around: 12, above: 4, grid: 0, below: false }
    }
}

/// Which card of an [`Impostor`] is seen, and how much of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Card {
    pub index: usize,
    pub shown: Shown,
}

impl Impostor {
    /// The most of either there can be.
    pub const MOST: u32 = 32;

    /// How many pictures that makes. The mesh has twice as many parts: a card to look at for each, in the
    /// order of [`Impostor::direction`], then as many that only cast its shadow.
    pub fn count(&self) -> usize {
        let (columns, rows) = self.sheet();
        columns as usize * rows as usize
    }

    /// How many pictures lie side by side, and in how many rows.
    pub fn sheet(&self) -> (u32, u32) {
        match self.grid {
            0 => (self.around.clamp(1, Self::MOST), self.above.clamp(1, Self::MOST)),
            n => (n.clamp(2, Self::MOST), n.clamp(2, Self::MOST)),
        }
    }

    /// The way to picture `x`, `y` of a grid, from a half sphere or a whole one pressed flat into a square.
    fn unfolded(&self, x: u32, y: u32) -> Vec3 {
        let last = (self.sheet().0 - 1) as f32;
        let (u, v) = (x as f32 / last * 2.0 - 1.0, y as f32 / last * 2.0 - 1.0);
        let way = if self.below {
            let up = 1.0 - u.abs() - v.abs();
            let under = (-up).max(0.0);
            Vec3::new(u - under.copysign(u), up, v - under.copysign(v))
        } else {
            let (x, z) = ((u + v) * 0.5, (u - v) * 0.5);
            Vec3::new(x, 1.0 - x.abs() - z.abs(), z)
        };
        // (Straight from above a picture has no top: a hair off it does.)
        let level = if way.x.abs().max(way.z.abs()) < 1e-3 { Vec3::new(0.0, way.y, 0.01) } else { way };
        level.normalize()
    }

    /// Where a way lies in that square, in pictures from its first corner.
    fn folded(&self, to: Vec3) -> (f32, f32) {
        let to = if self.below { to } else { Vec3::new(to.x, to.y.max(0.0), to.z) };
        let p = to / (to.x.abs() + to.y.abs() + to.z.abs()).max(1e-9);
        let (u, v) = if self.below {
            let under = |a: f32, b: f32| if p.y < 0.0 { (1.0 - b.abs()).copysign(a) } else { a };
            (under(p.x, p.z), under(p.z, p.x))
        } else {
            (p.x + p.z, p.x - p.z)
        };
        let last = (self.sheet().0 - 1) as f32;
        ((u * 0.5 + 0.5) * last, (v * 0.5 + 0.5) * last)
    }

    /// How high the `k`th row looks from, in radians.
    pub fn elevation(&self, k: u32) -> f32 {
        // (What is far away is mostly seen from not much above it.)
        std::f32::consts::FRAC_PI_2 * exact::powf(k as f32 / self.above.clamp(1, Self::MOST) as f32, 1.5)
    }

    /// The way from the thing to where picture `i` was taken from, in the thing's own space.
    pub fn direction(&self, i: usize) -> Vec3 {
        let around = self.sheet().0 as usize;
        if self.grid > 0 {
            return self.unfolded((i % around) as u32, (i / around) as u32);
        }
        // (Rays are cast at the card too, which must come out the same on every machine.)
        let (high, turn) =
            (self.elevation((i / around) as u32), std::f32::consts::TAU * (i % around) as f32 / around as f32);
        let level = exact::cos(high);
        Vec3::new(exact::sin(turn) * level, exact::sin(high), exact::cos(turn) * level)
    }

    /// The picture taken from nearest to `to`, a way from the thing in its own space.
    pub fn nearest(&self, to: Vec3) -> usize {
        self.round(to).fold((0, f32::INFINITY), |a, b| if b.1 < a.1 { b } else { a }).0
    }

    /// What is drawn for an eye that way: the nearest picture, and about halfway to the next that one too,
    /// each in the pixels the other leaves.
    pub fn seen(&self, to: Vec3) -> (Card, Option<Card>) {
        let (a, near) = self.round(to).fold((0, f32::INFINITY), |a, b| if b.1 < a.1 { b } else { a });
        // Of the way between two this much, in the middle, shows both.
        const BOTH: f32 = 0.2;
        // The other is the one it is furthest on the way to. That isn't always the second nearest: the rows
        // are closer together than the pictures in one are.
        let (b, share) = (self.round(to).filter(|(i, _)| *i != a))
            .map(|(i, off)| {
                let apart = self.direction(a).angle_between(self.direction(i)).max(1e-6);
                (i, 0.5 * (1.0 - (off - near) / (apart * BOTH)))
            })
            .fold((a, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        if share <= 0.0 {
            return (Card { index: a, shown: Shown::Whole }, None);
        }
        // (Of any two the same one always goes and the other comes, or the pixels would change hands at once
        // as the eye goes past the middle.)
        let gone = if a < b { share } else { 1.0 - share };
        let (low, high) = (Shown::Going(gone), Shown::Coming(1.0 - gone));
        let (first, second) = if a < b { (low, high) } else { (high, low) };
        (Card { index: a, shown: first }, Some(Card { index: b, shown: second }))
    }

    /// The pictures round `to`, in the rows under and over it to its left and right (or at the corners of its square
    /// of the grid), and how far off each is, in radians.
    fn round(&self, to: Vec3) -> impl Iterator<Item = (usize, f32)> + '_ {
        let to = to.normalize_or(Vec3::Z);
        let (around, above) = self.sheet();
        let (row, column) = if self.grid > 0 {
            let (x, y) = self.folded(to);
            ((y as u32).min(around - 2), (x as u32).min(around - 2))
        } else {
            let high = to.y.clamp(0.0, 1.0);
            let high = exact::atan2(high, (1.0 - high * high).sqrt());
            let up = exact::powf(high / std::f32::consts::FRAC_PI_2, 1.0 / 1.5);
            let row = ((up * above as f32 + 1e-4) as u32).min(above - 1);
            let column = (exact::atan2(to.x, to.z) / std::f32::consts::TAU).rem_euclid(1.0) * around as f32;
            let column = (column as u32).min(around - 1);
            (row, column)
        };
        [(row, column), (row, column + 1), (row + 1, column), (row + 1, column + 1)]
            .into_iter()
            .filter(move |(r, _)| *r < above)
            .map(move |(r, c)| {
                let i = (r * around + c % around) as usize;
                (i, self.direction(i).angle_between(to))
            })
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
        let far = DrawDistance { from: 40.0, to: 90.0, fade: 4.0, ended: None };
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

    #[test]
    fn a_grid_of_pictures_is_spread_evenly() {
        // (Furthest from any in the middle of each side of the octahedron, which flat is the most stretched.)
        for (below, apart) in [(false, 0.35), (true, 0.45)] {
            let i = Impostor { grid: 8, below, ..Default::default() };
            assert_eq!(i.count(), 64);
            let mut seed = 3u32;
            let mut any = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            };
            for _ in 0..2000 {
                let mut to = Vec3::new(any(), any(), any()).normalize_or(Vec3::Y);
                to.y = if below { to.y } else { to.y.abs() };
                let best = (0..64).map(|k| i.direction(k).angle_between(to)).fold(f32::MAX, f32::min);
                let found = i.direction(i.nearest(to)).angle_between(to);
                assert!(best < apart && found < best + 0.06, "{to}: {found}, and there is one at {best}");
            }
            for k in 0..64 {
                let way = i.direction(k);
                assert!(i.direction(i.nearest(way)).distance(way) < 1e-3, "{k}");
            }
        }
        // Each number of pictures has one straight above, or four about it.
        let odd = Impostor { grid: 7, ..Default::default() };
        assert!(odd.direction(odd.nearest(Vec3::Y)).y > 0.999);
    }

    #[test]
    fn an_impostor_shows_the_picture_taken_from_where_the_eye_is() {
        let i = Impostor::default();
        assert_eq!(i.count(), 48);
        assert!(i.direction(0).distance(Vec3::Z) < 1e-6 && i.direction(3).distance(Vec3::X) < 1e-6);
        let mut seed = 7u32;
        let mut any = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for _ in 0..2000 {
            let to = Vec3::new(any(), any(), any()).normalize_or(Vec3::Y);
            let best = (0..48).map(|k| i.direction(k).angle_between(to)).fold(f32::MAX, f32::min);
            assert!(i.direction(i.nearest(to)).angle_between(to) < best + 1e-3, "{to}");
        }
        for k in 0..48 {
            assert_eq!(i.seen(i.direction(k)), (Card { index: k, shown: Shown::Whole }, None));
        }
        // Halfway between two, half of each; and nothing changes at once on the way over.
        let at = |deg: f32| {
            let (s, c) = deg.to_radians().sin_cos();
            let (a, b) = i.seen(Vec3::new(s, 0.0, c));
            let left = |card: usize| {
                let s = [Some(a), b].into_iter().flatten().find(|x| x.index == card).map_or(Shown::No, |x| x.shown);
                match s {
                    Shown::Whole => 1.0,
                    Shown::Going(g) | Shown::Coming(g) => 1.0 - g,
                    Shown::No => 0.0,
                }
            };
            [left(0), left(1), left(11)]
        };
        assert!((at(15.0)[0] - 0.5).abs() < 0.01 && (at(15.0)[1] - 0.5).abs() < 0.01);
        assert!((at(-15.0)[0] - 0.5).abs() < 0.01 && (at(-15.0)[2] - 0.5).abs() < 0.01);
        let mut last = at(-30.0);
        for k in -300..300 {
            let now = at(k as f32 * 0.1);
            assert!((now.iter().sum::<f32>() - 1.0).abs() < 1e-4, "all of it, at {k}");
            assert!(now.iter().zip(last).all(|(a, b)| (a - b).abs() < 0.03), "at {k}: {last:?} to {now:?}");
            last = now;
        }
    }
}
