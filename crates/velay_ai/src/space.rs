//! Ways through the air and through water: for whoever flies or swims ([`Through`]), which is a ball as wide as its
//! `radius` and goes wherever nothing solid stands. There is no mesh of it. A way that is clear is a straight line;
//! otherwise a lattice is searched from where the traveller is, coarse first and finer where that finds nothing, and
//! the corners left in the end are only those that are needed.
//!
//! As on the ground, every answer depends only on the world as it stands.

use crate::agent::NavAgent;
use crate::nav::{NavArea, PathPoint};
use crate::place;
use glam::{Quat, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use velay_core::{EntityId, Parent, WaterBody, World};
use velay_sim::PhysicsState;
use velay_sim::rapier3d::math::{Pose, Vector};
use velay_sim::rapier3d::parry::query::ShapeCastOptions;
use velay_sim::rapier3d::prelude as rapier;

/// What an agent moves through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Through {
    /// It walks.
    #[default]
    Ground,
    /// It flies, as high and as low as there is room.
    Air,
    /// It swims: below the surface of any `WaterBody`, and never out of it.
    Water,
}

/// How far (metres) from a place it was sent to a traveller may have to stop and still be there: what stands on the
/// ground is no place for the middle of a ball.
const REACH: f32 = 2.5;
/// The most places of a lattice one search looks at: of the coarser ones, and of the finest.
const MOST: [usize; 2] = [2500, 6000];
/// How much of its width has to fit: less than all, so that brushing along a wall doesn't shut every way.
const SNUG: f32 = 0.9;

/// A way through.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Way {
    pub points: Vec<PathPoint>,
    /// It gets there.
    pub complete: bool,
    pub length: f32,
}

struct Water {
    /// From the world into its own space, whose y is up from its surface.
    turn: Quat,
    at: Vec3,
    half: [f32; 2],
    depth: f32,
}

impl Water {
    fn holds(&self, p: Vec3, r: f32) -> bool {
        let d = self.turn.inverse() * (p - self.at);
        let over = |v: f32, half: f32| half > 0.0 && v.abs() + r > half;
        d.y <= -0.5 * r
            && (self.depth <= 0.0 || d.y - r >= -self.depth)
            && !over(d.x, self.half[0])
            && !over(d.z, self.half[1])
    }

    /// The place in it nearest `p`.
    fn nearest(&self, p: Vec3, r: f32) -> Vec3 {
        let d = self.turn.inverse() * (p - self.at);
        let side = |v: f32, half: f32| {
            let most = (half - r * 1.01).max(0.0);
            if half > 0.0 { v.clamp(-most, most) } else { v }
        };
        let low = if self.depth > 0.0 { (r * 1.01 - self.depth).min(-0.51 * r) } else { f32::MIN };
        self.at + self.turn * Vec3::new(side(d.x, self.half[0]), d.y.clamp(low, -0.51 * r), side(d.z, self.half[1]))
    }
}

/// A box no one may enter.
struct Shut {
    turn: Quat,
    at: Vec3,
    half: Vec3,
}

/// The world as those who fly and swim find it this tick.
pub(crate) struct Space {
    waters: Vec<Water>,
    shut: Vec<Shut>,
    /// Agents, and what they carry: not scenery.
    movers: BTreeSet<EntityId>,
}

/// One traveller in it.
#[derive(Clone, Copy)]
pub(crate) struct Traveller {
    pub through: Through,
    pub radius: f32,
    /// Its collision layers (see `Collider`).
    pub layers: u32,
    pub collides_with: u32,
}

impl Space {
    pub fn new(world: &World) -> Space {
        let (agents, parents) = (world.view::<NavAgent>(), world.view::<Parent>());
        let mut movers: BTreeSet<EntityId> = agents.entities().iter().copied().collect();
        for &e in parents.entities() {
            let mut at = e;
            for _ in 0..64 {
                match parents.get(at) {
                    Some(p) if p.entity != at => at = p.entity,
                    _ => break,
                }
                if agents.contains(at) {
                    movers.insert(e);
                    break;
                }
            }
        }
        let of = |e: EntityId| place(world, e);
        let waters = world.view::<WaterBody>();
        let waters = crate::sorted(&waters).into_iter().map(|e| {
            let (scale, turn, at) = of(e);
            let w = waters.get(e).unwrap();
            Water {
                turn: Quat::from_rotation_y(crate::nav::heading(turn)),
                at,
                half: [w.size[0] * scale.x.abs() * 0.5, w.size[1] * scale.z.abs() * 0.5],
                depth: w.depth,
            }
        });
        let waters = waters.collect();
        let areas = world.view::<NavArea>();
        let shut = crate::sorted(&areas).into_iter().filter(|&e| areas.get(e).unwrap().blocked).map(|e| {
            let (scale, turn, at) = of(e);
            Shut { turn, at, half: Vec3::from_array(areas.get(e).unwrap().size).abs() * scale.abs() * 0.5 }
        });
        let shut = shut.collect();
        Space { waters, shut, movers }
    }

    /// Looks at it as one traveller. `None` before there are any physics.
    pub fn seen_by<'a>(&'a self, world: &'a World, who: Traveller) -> Option<Seen<'a>> {
        // (A ball no smaller than a lattice can be made for.)
        let radius = if who.radius.is_finite() { who.radius.clamp(0.02, 50.0) } else { 0.3 };
        Some(Seen {
            space: self,
            physics: world.resource::<PhysicsState>()?,
            who: Traveller { radius, ..who },
            ball: rapier::Ball::new(radius * SNUG),
        })
    }
}

pub(crate) struct Seen<'a> {
    space: &'a Space,
    physics: &'a PhysicsState,
    who: Traveller,
    ball: rapier::Ball,
}

fn pose(at: Vec3) -> Pose {
    Pose::from_translation(Vector::new(at.x, at.y, at.z))
}

/// A place of a lattice, counted from its middle.
type Knot = [i32; 3];

impl Seen<'_> {
    fn filtered<T>(&self, f: impl FnOnce(rapier::QueryPipeline<'_>) -> T) -> T {
        let scenery = |_: rapier::ColliderHandle, c: &rapier::Collider| {
            !self.space.movers.contains(&EntityId(c.user_data as u64))
        };
        let groups = rapier::InteractionGroups::new(
            rapier::Group::from_bits_retain(self.who.layers),
            rapier::Group::from_bits_retain(self.who.collides_with),
            rapier::InteractionTestMode::And,
        );
        let filter = rapier::QueryFilter::only_fixed().exclude_sensors().groups(groups).predicate(&scenery);
        f(self.physics.rapier.query_pipeline_with_filter(filter))
    }

    /// Whether it may be at a place, whatever stands there.
    fn let_in(&self, at: Vec3) -> bool {
        let r = self.who.radius;
        let wet = self.who.through != Through::Water || self.space.waters.iter().any(|w| w.holds(at, r));
        wet && !self.space.shut.iter().any(|s| {
            let d = (s.turn.inverse() * (at - s.at)).abs();
            d.cmplt(s.half + r).all()
        })
    }

    /// Whether it fits at a place.
    pub fn fits(&self, at: Vec3) -> bool {
        at.is_finite() && self.let_in(at) && self.filtered(|q| q.intersect_shape(pose(at), &self.ball).next().is_none())
    }

    /// How far it gets on a straight line, as a share of it, and the way the surface it meets faces.
    fn sweep(&self, from: Vec3, to: Vec3) -> Option<(f32, Vec3)> {
        let options = ShapeCastOptions { max_time_of_impact: 1.0, stop_at_penetration: false, ..Default::default() };
        let d = to - from;
        let hit = self.filtered(|q| {
            let (_, hit) = q.cast_shape(&pose(from), Vector::new(d.x, d.y, d.z), &self.ball, options)?;
            Some((hit.time_of_impact, hit.normal1))
        })?;
        Some((hit.0, Vec3::new(hit.1.x, hit.1.y, hit.1.z)))
    }

    /// Whether it can go straight from one place to another.
    pub fn clear(&self, from: Vec3, to: Vec3) -> bool {
        if !from.is_finite() || !to.is_finite() {
            return false;
        }
        if self.who.through == Through::Water || !self.space.shut.is_empty() {
            let steps = ((to - from).length() / self.who.radius).ceil().clamp(1.0, 400.0);
            if (1..=steps as u32).any(|i| !self.let_in(from.lerp(to, i as f32 / steps))) {
                return false;
            }
        }
        from == to || self.sweep(from, to).is_none()
    }

    /// The place nearest `at` where it fits, straight up first, within `reach` metres.
    pub fn nearest(&self, at: Vec3, reach: f32) -> Option<Vec3> {
        if !at.is_finite() {
            return None;
        }
        let r = self.who.radius;
        let mut at = at;
        if self.who.through == Through::Water && !self.let_in(at) {
            let near = self.space.waters.iter().map(|w| w.nearest(at, r)).min_by(|a, b| {
                let d = |p: &Vec3| p.distance_squared(at);
                d(a).total_cmp(&d(b))
            })?;
            if near.distance(at) > reach {
                return None;
            }
            at = near;
        }
        if self.fits(at) {
            return Some(at);
        }
        let mut out = r;
        while out <= reach {
            for way in AROUND {
                let p = at + Vec3::from_array(way.map(|v| v as f32)).normalize() * out;
                if self.fits(p) {
                    return Some(p);
                }
            }
            out *= 1.5;
        }
        None
    }

    /// The way from one place to another, or as near as can be reached. `None`: it fits at neither.
    pub fn way(&self, from: Vec3, to: Vec3) -> Option<Way> {
        let straight = |points: Vec<Vec3>, complete: bool| {
            let mut length = 0.0;
            let mut last = from;
            for p in &points {
                length += last.distance(*p);
                last = *p;
            }
            let points = points.into_iter().map(|p| PathPoint { at: p.to_array(), leap: false }).collect();
            Way { points, complete, length }
        };
        // (Off a wall it has been pushed into, first.)
        let begin = self.nearest(from, REACH.max(self.who.radius * 2.0))?;
        // (Anywhere near is better than nowhere: a place in a rock is one beside it.)
        let Some(end) = self.nearest(to, 40.0) else {
            return Some(straight(vec![begin], false));
        };
        let near = end.distance(to) <= REACH + self.who.radius;
        let lead: Vec<Vec3> = if begin.distance(from) > 1e-3 { vec![begin] } else { Vec::new() };
        let after = |rest: Vec<Vec3>| lead.iter().copied().chain(rest).collect::<Vec<_>>();
        if self.clear(begin, end) {
            return Some(straight(after(vec![end]), near));
        }
        // Coarse first: a long way through open air has few knots then.
        let finest = (self.who.radius * 1.5).max(0.1);
        let mut sizes = vec![finest * 4.0, finest * 2.0, finest];
        let far = begin.distance(end) / 24.0;
        if far > sizes[0] * 1.5 {
            sizes.insert(0, far);
        }
        let last = sizes.len() - 1;
        let mut best: Option<(f32, Vec<Vec3>)> = None;
        for (i, size) in sizes.into_iter().enumerate() {
            let (there, points) = self.search(begin, end, size, MOST[(i == last) as usize]);
            if there {
                return Some(straight(after(self.pulled(begin, points)), near));
            }
            let left = points.last().unwrap_or(&begin).distance(end);
            if best.as_ref().is_none_or(|b| left < b.0) {
                best = Some((left, points));
            }
        }
        Some(straight(after(self.pulled(begin, best?.1)), false))
    }

    /// Over a lattice of knots `size` apart: whether it got there, and the knots on the way to there, or to the one
    /// nearest to there.
    fn search(&self, begin: Vec3, end: Vec3, size: f32, most: usize) -> (bool, Vec<Vec3>) {
        let at = |k: Knot| begin + Vec3::from_array(k.map(|v| v as f32)) * size;
        // (In whole millimetres, so that sums don't depend on their order.)
        let mm = |v: f32| (v * 1000.0) as u64;
        let bounds = begin.distance(end) * 1.5 + 20.0 + size * 4.0;
        let middle = (begin + end) * 0.5;
        // The estimate counts for more than what has been gone: a little further round, found much sooner. (Corners
        // are pulled straight afterwards.)
        let guess = |p: Vec3| mm(p.distance(end) * 1.25);
        let mut from: FxHashMap<Knot, Knot> = FxHashMap::default();
        let mut gone: FxHashMap<Knot, u64> = FxHashMap::default();
        let mut open = BinaryHeap::from([Reverse((guess(begin), 0u64, [0; 3], [0; 3]))]);
        let mut fits: FxHashMap<Knot, bool> = FxHashMap::default();
        let mut nearest = (begin.distance(end), [0; 3]);
        let back = |from: &FxHashMap<Knot, Knot>, mut k: Knot| {
            let mut all = Vec::new();
            while k != [0; 3] {
                all.push(at(k));
                k = from[&k];
            }
            all.reverse();
            all
        };
        let mut looked = 0;
        while let Some(Reverse((_, cost, knot, parent))) = open.pop() {
            if from.contains_key(&knot) {
                continue;
            }
            let p = at(knot);
            // (Only now: most of what is put in the queue never comes up.)
            if knot != parent && !self.clear(at(parent), p) {
                continue;
            }
            from.insert(knot, parent);
            looked += 1;
            let left = p.distance(end);
            if left < nearest.0 {
                nearest = (left, knot);
            }
            if left <= size * 1.8 && self.clear(p, end) {
                let mut all = back(&from, knot);
                all.push(end);
                return (true, all);
            }
            if looked >= most {
                break;
            }
            for d in AROUND {
                let next = [0, 1, 2].map(|i| knot[i] + d[i]);
                let q = at(next);
                if from.contains_key(&next) || q.distance(middle) > bounds {
                    continue;
                }
                if !*fits.entry(next).or_insert_with(|| self.fits(q)) {
                    continue;
                }
                let sum = cost + mm(p.distance(q));
                // (Kept though another way in is shorter: that one may prove shut. Not for ever so many, though.)
                let known = gone.entry(next).or_insert(u64::MAX);
                if sum >= known.saturating_add(mm(size)) {
                    continue;
                }
                *known = sum.min(*known);
                open.push(Reverse((sum + guess(q), sum, next, knot)));
            }
        }
        (false, back(&from, nearest.1))
    }

    /// The same way with only the corners it needs.
    fn pulled(&self, begin: Vec3, points: Vec<Vec3>) -> Vec<Vec3> {
        let mut out = Vec::new();
        let mut at = begin;
        let mut i = 0;
        while i < points.len() {
            let far = (i + 1..points.len()).rev().find(|&j| self.clear(at, points[j])).unwrap_or(i);
            at = points[far];
            out.push(at);
            i = far + 1;
        }
        out
    }

    /// Where a step from one place toward another ends: along what is in the way.
    pub fn slide(&self, from: Vec3, to: Vec3) -> Vec3 {
        let (mut at, mut left) = (from, to - from);
        for _ in 0..3 {
            if left.length_squared() < 1e-12 {
                break;
            }
            let Some((share, n)) = self.sweep(at, at + left) else {
                at += left;
                break;
            };
            // (A hair short of it, or the next step would begin inside.)
            let n = n.normalize_or(-left.normalize_or_zero());
            at += left * share.clamp(0.0, 1.0) + n * 1e-3;
            let rest = left * (1.0 - share.clamp(0.0, 1.0));
            left = rest - n * rest.dot(n).min(0.0);
        }
        if self.let_in(at) || !self.let_in(from) {
            return at;
        }
        // Along the surface, or the edge of a shut place.
        let d = at - from;
        let ways =
            [Vec3::new(d.x, 0.0, d.z), Vec3::new(0.0, d.y, 0.0), Vec3::new(d.x, 0.0, 0.0), Vec3::new(0.0, 0.0, d.z)];
        ways.into_iter().map(|w| from + w).find(|&p| p != from && self.clear(from, p)).unwrap_or(from)
    }
}

/// The ways out of a knot: up first, then the level ones and the others, the nearer before the farther.
const AROUND: [Knot; 26] = [
    [0, 1, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 0, 1],
    [0, 0, -1],
    [0, -1, 0],
    [1, 1, 0],
    [-1, 1, 0],
    [0, 1, 1],
    [0, 1, -1],
    [1, 0, 1],
    [1, 0, -1],
    [-1, 0, 1],
    [-1, 0, -1],
    [1, -1, 0],
    [-1, -1, 0],
    [0, -1, 1],
    [0, -1, -1],
    [1, 1, 1],
    [1, 1, -1],
    [-1, 1, 1],
    [-1, 1, -1],
    [1, -1, 1],
    [1, -1, -1],
    [-1, -1, 1],
    [-1, -1, -1],
];
