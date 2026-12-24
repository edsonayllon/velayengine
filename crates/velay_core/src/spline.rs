//! Paths through the world ([`Spline`]) and the roads laid along them ([`Road`]).

use crate::builtin::{Parent, Transform};
use crate::component::Component;
use crate::entity::EntityId;
use crate::kept::{Kept, Same};
use crate::land::Ground;
use crate::mesh::MeshData;
use crate::world::World;
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// A smooth curve through points, in the entity's own space: what a [`Road`] is laid along, what
/// `Scatter {along}` sets a fence or lamp posts on and what `FollowSpline` carries things along.
/// It draws nothing by itself.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Spline {
    /// The places it passes through, in order. Two make a straight line.
    pub points: Vec<[f32; 3]>,
    /// Whether it goes back to the first point from the last.
    #[serde(skip_serializing_if = "is_false")]
    pub closed: bool,
    /// Go straight from point to point, with corners.
    #[serde(skip_serializing_if = "is_false")]
    pub straight: bool,
}

impl Component for Spline {
    const NAME: &'static str = "Spline";
}

impl Spline {
    /// The curve as a line of short legs, none longer than about `step` metres, through `place`.
    pub fn line(&self, place: Mat4, step: f32) -> Line {
        let mut p: Vec<Vec3> = Vec::with_capacity(self.points.len());
        for v in &self.points {
            let v = place.transform_point3(Vec3::from_array(*v));
            // Two points in one place have no way between them.
            if v.is_finite() && p.last().is_none_or(|l| l.distance(v) > 1e-4) {
                p.push(v);
            }
        }
        if self.closed && p.len() > 1 && p[0].distance(p[p.len() - 1]) <= 1e-4 {
            p.pop();
        }
        let closed = self.closed && p.len() > 2;
        if p.len() < 2 {
            return Line { points: p, lengths: vec![0.0], closed: false };
        }
        let legs = if closed { p.len() } else { p.len() - 1 };
        let mut out = Vec::new();
        for i in 0..legs {
            let (b, c) = (p[i], p[(i + 1) % p.len()]);
            let whole = b.distance(c);
            // A curve is a little longer than the straight way; a corner needs several legs to turn.
            let n = match self.straight {
                true => (whole / step.max(1e-3)).ceil().clamp(1.0, 4096.0),
                false => (whole * 1.2 / step.max(1e-3)).ceil().clamp(4.0, 4096.0),
            };
            // Beyond an open end the line goes on as it came.
            let a = if i > 0 || closed { p[(i + p.len() - 1) % p.len()] } else { b * 2.0 - c };
            let d = if i + 2 < p.len() || closed { p[(i + 2) % p.len()] } else { c * 2.0 - b };
            for k in 0..n as usize {
                let t = k as f32 / n;
                out.push(if self.straight { b.lerp(c, t) } else { through(a, b, c, d, t) });
            }
        }
        out.push(if closed { p[0] } else { p[p.len() - 1] });
        Line::new(out, closed)
    }
}

/// The curve from `b` to `c`, of the kind that never loops or overshoots between points that are
/// unevenly far apart (a centripetal Catmull-Rom).
fn through(a: Vec3, b: Vec3, c: Vec3, d: Vec3, t: f32) -> Vec3 {
    let gap = |a: Vec3, b: Vec3| a.distance(b).sqrt().max(1e-4);
    let t1 = gap(a, b);
    let t2 = t1 + gap(b, c);
    let t3 = t2 + gap(c, d);
    let t = t1 + (t2 - t1) * t;
    let mix = |p: Vec3, q: Vec3, from: f32, to: f32| p + (q - p) * ((t - from) / (to - from));
    let (ab, bc, cd) = (mix(a, b, 0.0, t1), mix(b, c, t1, t2), mix(c, d, t2, t3));
    mix(mix(ab, bc, 0.0, t2), mix(bc, cd, t1, t3), t1, t2)
}

/// A [`Spline`] as a line of short straight legs that is measured along its length.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub points: Vec<Vec3>,
    /// How far along the line each point is, in metres.
    pub lengths: Vec<f32>,
    /// Its last point is its first again.
    pub closed: bool,
}

impl Line {
    pub fn new(points: Vec<Vec3>, closed: bool) -> Line {
        let mut lengths = Vec::with_capacity(points.len());
        let mut sum = 0.0;
        for (i, p) in points.iter().enumerate() {
            sum += if i > 0 { p.distance(points[i - 1]) } else { 0.0 };
            lengths.push(sum);
        }
        Line { points, lengths, closed }
    }

    /// How long it is, in metres.
    pub fn length(&self) -> f32 {
        self.lengths.last().copied().unwrap_or(0.0)
    }

    /// The place `far` metres along it, and the unit direction it goes there. A closed line goes
    /// round; an open one stops at its ends. `None` for a line that goes nowhere.
    pub fn at(&self, far: f32) -> Option<(Vec3, Vec3)> {
        let long = self.length();
        if self.points.len() < 2 || long <= 0.0 {
            return None;
        }
        let far = if self.closed { far.rem_euclid(long) } else { far.clamp(0.0, long) };
        let i = self.lengths.partition_point(|l| *l <= far).clamp(1, self.points.len() - 1);
        let (a, b) = (self.points[i - 1], self.points[i]);
        let leg = self.lengths[i] - self.lengths[i - 1];
        let t = if leg > 0.0 { (far - self.lengths[i - 1]) / leg } else { 0.0 };
        // Turned evenly from the middle of one leg to the middle of the next, so what goes along
        // it does not turn in jerks.
        let way = |i: usize| (self.points[i] - self.points[i - 1]).normalize_or_zero();
        let last = self.points.len() - 1;
        let next = if i < last { i + 1 } else { 1 };
        let before = if i > 1 { i - 1 } else { last };
        let whole = |j: usize| self.closed || (j > i) == (t > 0.5);
        let (own, other) = (way(i), if t > 0.5 { next } else { before });
        let dir = if whole(other) && other != i { own.lerp(way(other), (t - 0.5).abs()) } else { own };
        Some((a.lerp(b, t), dir.normalize_or(own)))
    }

    /// How far along the line its nearest place to `p` is, and how far that is from `p`.
    pub fn nearest(&self, p: Vec3) -> Option<(f32, f32)> {
        let mut best: Option<(f32, f32)> = None;
        for i in 1..self.points.len() {
            let (a, b) = (self.points[i - 1], self.points[i]);
            let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
            let away = p.distance(a.lerp(b, t));
            if best.is_none_or(|x| away < x.1) {
                best = Some((self.lengths[i - 1] + (self.lengths[i] - self.lengths[i - 1]) * t, away));
            }
        }
        best
    }
}

/// The painted lines of a [`Road`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RoadLines {
    pub middle: MiddleLine,
    /// A line along each side.
    pub edges: bool,
    /// Linear RGB.
    pub color: [f32; 3],
    /// Metres.
    pub width: f32,
}

impl Default for RoadLines {
    fn default() -> Self {
        RoadLines { middle: MiddleLine::Dashed, edges: true, color: [0.75, 0.74, 0.7], width: 0.12 }
    }
}

/// See [`RoadLines::middle`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MiddleLine {
    None,
    Solid,
    #[default]
    Dashed,
    /// Two solid lines side by side.
    Double,
}

/// A road, path or track along the entity's [`Spline`]. Where there is a [`crate::Terrain`] it
/// goes up and down with the ground, evened out as a road is, and the ground is cut away and
/// filled up to carry it. It is drawn by itself; give the entity a `MeshRenderer` to draw it in
/// that one's `material` instead, and a `Collider` to drive on it where there is no terrain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Road {
    /// Metres from side to side.
    pub width: f32,
    /// Metres beside it over which the ground runs up or down to it.
    pub shoulder: f32,
    /// How long a rise or dip has to be, in metres, for the road to follow it: a path 5, a road
    /// 30, a railway 150.
    pub level: f32,
    /// Go at the heights of the spline's own points over the ground, as a causeway or bridge
    /// approach does, not at the ground's.
    #[serde(skip_serializing_if = "is_false")]
    pub own_height: bool,
    /// Leave the ground as it is. With `own_height`, a bridge.
    #[serde(skip_serializing_if = "is_false")]
    pub uncut: bool,
    /// Linear RGB: asphalt unless set.
    pub color: [f32; 3],
    /// A picture laid over it instead of the colour, a project path: across its width, and as long
    /// as it is wide.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub texture: String,
    /// The lines painted on it. Unset, none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lines: Option<RoadLines>,
    /// The name of the terrain it is on. Empty, the first one it touches.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub on: String,
    /// Metres it stands above the ground under it.
    #[serde(skip_serializing_if = "is_zero")]
    pub lift: f32,
    pub visible: bool,
}

impl Default for Road {
    fn default() -> Self {
        Road {
            width: 6.0,
            shoulder: 4.0,
            level: 30.0,
            own_height: false,
            uncut: false,
            color: [0.055, 0.055, 0.06],
            texture: String::new(),
            lines: None,
            on: String::new(),
            lift: 0.0,
            visible: true,
        }
    }
}

impl Component for Road {
    const NAME: &'static str = "Road";
}

/// The world-space matrix of one entity.
pub fn place_of(world: &World, e: EntityId) -> Mat4 {
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let own = |e: EntityId| transforms.get(e).map_or(Mat4::IDENTITY, |t| t.matrix());
    let (mut at, mut m) = (e, own(e));
    for _ in 0..64 {
        let Some(p) = parents.get(at).map(|p| p.entity).filter(|p| *p != at) else { break };
        m = own(p) * m;
        at = p;
    }
    m
}

/// A road as it lies: worked out from its [`Road`], its [`Spline`] and the ground under it.
#[derive(Clone, Debug, PartialEq)]
pub struct Laid {
    /// Its middle, in the road entity's own space.
    pub line: Arc<Line>,
    /// Its surface there, `uvs` across it (0 to 1) and along it in widths.
    pub mesh: MeshData,
}

/// What a road's lie depends on: the road, its curve, the ground and where that is from the road.
type RoadKey = (Road, Spline, Option<Same<Ground>>, Mat4);
static LAID: Kept<RoadKey, Laid> = Kept::new();

/// The road of entity `e` as it lies in the world, or `None` where `e` has no road to lay.
pub fn road(world: &World, e: EntityId) -> Option<Arc<Laid>> {
    let own = world.get::<Road>(e)?;
    let spline = world.get::<Spline>(e)?;
    if spline.points.len() < 2 {
        return None;
    }
    let ground = crate::land::ground_of_road(world, e, &own);
    let here = place_of(world, e);
    let (ground, into) = match ground {
        Some((t, g)) => (Some(Same(g)), place_of(world, t).inverse() * here),
        None => (None, Mat4::IDENTITY),
    };
    Some(LAID.get(world, e, (own, spline, ground, into), |(road, spline, ground, into)| {
        let bed = ground.as_ref().and_then(|g| g.0.beds.iter().find(|b| b.road == e));
        let back = into.inverse();
        let mut line = match bed {
            Some(b) => Line::new(b.line.points.iter().map(|p| back.transform_point3(*p)).collect(), b.line.closed),
            None => spline.line(Mat4::IDENTITY, STEP),
        };
        let edges = bed.map_or(&[][..], |b| &b.edges);
        let up = back.transform_vector3(Vec3::Y).normalize_or(Vec3::Y);
        // What goes along it goes on its surface.
        line.points.iter_mut().for_each(|p| *p += up * road.lift);
        Laid { mesh: strip(&line, edges, road, up), line: Arc::new(line) }
    }))
}

/// The line entity `e` has for others to go along, in its own space: its road's middle, or its
/// spline.
pub fn line_of(world: &World, e: EntityId) -> Option<Arc<Line>> {
    static LINES: Kept<Spline, Line> = Kept::new();
    if let Some(r) = road(world, e) {
        return Some(r.line.clone());
    }
    let s = world.get::<Spline>(e).filter(|s| s.points.len() > 1)?;
    Some(LINES.get(world, e, s, |s| s.line(Mat4::IDENTITY, 0.25)))
}

/// Metres between the places a road is measured at.
pub(crate) const STEP: f32 = 1.0;
/// How far a road's edge goes down into the ground beside it.
const EDGE: f32 = 0.3;

/// A strip `road.width` wide along `line`, level from side to side, with its edges turned down.
fn strip(line: &Line, edges: &[[f32; 2]], road: &Road, up: Vec3) -> MeshData {
    let mut m = MeshData::default();
    let n = line.points.len();
    if n < 2 {
        return m;
    }
    let half = road.width.max(0.01) * 0.5;
    let way = |i: usize| (line.points[i + 1] - line.points[i]).normalize_or_zero();
    for i in 0..n {
        let (before, after) = match (i, line.closed) {
            (0, true) => (way(n - 2), way(0)),
            (0, false) => (way(0), way(0)),
            (i, c) if i == n - 1 => (way(n - 2), if c { way(0) } else { way(n - 2) }),
            _ => (way(i - 1), way(i)),
        };
        let side = |d: Vec3| d.cross(up).normalize_or_zero();
        let right = (side(before) + side(after)).normalize_or(side(before));
        // Round a corner the edges stay as far from the middle as on the straight, within reason.
        let wide = half / right.dot(side(before)).max(0.5);
        let ahead = (before + after).normalize_or(before);
        let faces = right.cross(ahead).normalize_or(up);
        let (p, v) = (line.points[i], line.lengths[i] / road.width.max(0.01));
        let [dl, dr] = edges.get(i).copied().unwrap_or_default();
        let (l, r) = (p - right * wide + up * dl, p + right * wide + up * dr);
        let out = right * EDGE * 0.5;
        for (at, normal, u) in [
            (l - out - up * EDGE, (up - right).normalize(), 0.0),
            (l, faces, 0.0),
            (r, faces, 1.0),
            (r + out - up * EDGE, (up + right).normalize(), 1.0),
        ] {
            m.positions.push(at.to_array());
            m.normals.push(normal.to_array());
            m.uvs.push([u, v]);
        }
        if i > 0 {
            let b = (i as u32) * 4;
            for k in 0..3 {
                let (a, c) = (b - 4 + k, b + k);
                m.indices.extend([a, a + 1, c, a + 1, c + 1, c]);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring() -> Spline {
        Spline {
            points: vec![[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [-10.0, 0.0, 0.0], [0.0, 0.0, -10.0]],
            closed: true,
            straight: false,
        }
    }

    #[test]
    fn a_curve_goes_through_its_points_and_is_measured() {
        let l = ring().line(Mat4::IDENTITY, 0.25);
        // Through four points on a circle it is nearly that circle (62.8).
        assert!(l.length() > 58.0 && l.length() < 63.0, "{}", l.length());
        for p in ring().points {
            assert!(l.nearest(Vec3::from_array(p)).unwrap().1 < 1e-3);
        }
        let (p, d) = l.at(0.0).unwrap();
        assert!(p.distance(Vec3::X * 10.0) < 1e-3 && d.z > 0.99, "{p} {d}");
        assert!(l.at(l.length() + 3.0).unwrap().0.distance(l.at(3.0).unwrap().0) < 1e-2);
        // What goes along it at an even pace turns evenly.
        let mut was = l.at(0.0).unwrap().1;
        for i in 1..700 {
            let d = l.at(i as f32 * 0.1).unwrap().1;
            assert!(d.angle_between(was) < 0.05, "{} at {i}", d.angle_between(was));
            was = d;
        }
    }

    #[test]
    fn an_open_line_stops_at_its_ends() {
        let s = Spline { points: vec![[0.0; 3], [0.0; 3], [4.0, 0.0, 0.0]], ..Default::default() };
        let l = s.line(Mat4::from_translation(Vec3::Y), 1.0);
        assert!((l.length() - 4.0).abs() < 1e-4);
        assert!(l.at(9.0).unwrap().0.distance(Vec3::new(4.0, 1.0, 0.0)) < 1e-4);
        assert!(l.at(-1.0).unwrap().0.distance(Vec3::Y) < 1e-4);
        let nowhere = Spline { points: vec![[1.0; 3]], ..Default::default() };
        assert_eq!(nowhere.line(Mat4::IDENTITY, 1.0).at(0.0), None);
    }

    #[test]
    fn a_strip_faces_up_and_is_as_wide_as_it_says() {
        let road = Road { width: 4.0, ..Default::default() };
        let m = strip(&ring().line(Mat4::IDENTITY, 0.5), &[], &road, Vec3::Y);
        for t in m.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| Vec3::from_array(m.positions[i as usize]));
            assert!((b - a).cross(c - a).y > 0.0);
        }
        for q in m.positions.as_chunks::<4>().0 {
            let across = Vec3::from_array(q[1]).distance(Vec3::from_array(q[2]));
            assert!((across - 4.0).abs() < 0.05, "{across}");
        }
    }
}
