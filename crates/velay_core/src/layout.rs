//! Laying out places by rules that build on each other ([`Layout`]): a village along its road, each house with a
//! fence round it and a tree or two behind.

use crate::component::Component;
use crate::entity::EntityId;
use crate::land::{ground, steepness};
use crate::noise::{Chance, noise};
use crate::spline::{Line, Road, line_of, place_of, road};
use crate::world::World;
use crate::{Spline, Terrain, Transform};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}
fn is_origin(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

/// The most places a layout comes to.
const MOST: usize = 20_000;
/// The most it tries.
const TRIED: usize = 400_000;
/// The most places that keep their distance from each other, in one spread.
const SPACED: usize = 4_000;

/// Rules that lay out many things at once, each of which can then be moved, changed and picked by itself: a village, a
/// camp, a ruin, an orchard. `layout.make` carries them out and can do it again after a change, with another seed
/// another village. Each step finds places; the next may start from those: a house every 18 m along a road, round
/// each house a fence, behind it a tree. (For thousands of one thing, grass or a whole wood, use `Scatter`.)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Layout {
    pub seed: u32,
    /// Carried out in order.
    pub steps: Vec<LayoutStep>,
}

impl Component for Layout {
    const NAME: &'static str = "Layout";
}

/// On each entity a [`Layout`] made: which step did. `layout.make` takes these away before it makes new ones; remove
/// it from one you have changed by hand to keep that one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct FromLayout {
    pub step: String,
}

impl Component for FromLayout {
    const NAME: &'static str = "FromLayout";
}

/// One rule of a [`Layout`]: it finds places, drops those that don't suit, and puts something on each.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LayoutStep {
    /// What others call it by.
    pub id: String,
    /// The earlier step whose places this one starts from, doing all it does at each of them, turned as that one is.
    /// Empty, once, at the layout's own entity.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub from: String,
    /// How its places lie.
    pub places: Places,
    /// Metres each place is then moved by, as it is turned: `[x, y, z]`, with -z ahead.
    #[serde(skip_serializing_if = "is_origin")]
    pub offset: [f32; 3],
    /// Which way each is turned, before `turn_deg`.
    pub face: Face,
    /// Each is turned up to this many degrees more, either way.
    #[serde(skip_serializing_if = "is_zero")]
    pub turn_deg: f32,
    /// Each is made this much larger or smaller, from and to.
    pub scale: [f32; 2],
    /// Stay level with the layout's entity instead of standing on the terrain.
    #[serde(skip_serializing_if = "is_false")]
    pub flat: bool,
    /// Which places are kept.
    pub only: Only,
    /// What is put on each place: one of these, by chance. None only finds places for others to start from.
    pub put: Vec<Put>,
}

impl Default for LayoutStep {
    fn default() -> Self {
        LayoutStep {
            id: String::new(),
            from: String::new(),
            places: Places::Same,
            offset: [0.0; 3],
            face: Face::Ahead,
            turn_deg: 0.0,
            scale: [1.0, 1.0],
            flat: false,
            only: Only::default(),
            put: Vec::new(),
        }
    }
}

/// How the places of a [`LayoutStep`] lie round where it starts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Places {
    /// The very place it starts from.
    #[default]
    Same,
    /// In rows, `cell` metres apart along x and z over `area`, each up to `stray` metres off.
    Grid {
        area: [f32; 2],
        cell: [f32; 2],
        #[serde(default)]
        stray: f32,
    },
    /// Anywhere in `area`, `count` of them, at least `spacing` metres from one to the next (4000 at most, then).
    Anywhere {
        area: [f32; 2],
        count: u32,
        #[serde(default)]
        spacing: f32,
        #[serde(default)]
        round: bool,
    },
    /// On a circle of `radius` metres, `count` of them.
    Ring { radius: f32, count: u32 },
    /// Round the sides of a rectangle `size` metres, about `every` so many: fence posts, walls of a yard. Each faces
    /// along its side.
    Around { size: [f32; 2], every: f32 },
    /// Along the road or spline of the entity called `line`, `every` so many metres, `beside` metres to its right (its
    /// left, below 0), on both sides if you say so. Each faces the line.
    Along {
        line: String,
        every: f32,
        #[serde(default)]
        beside: f32,
        #[serde(default)]
        both_sides: bool,
        /// Up to so many metres further along or back.
        #[serde(default)]
        stray: f32,
    },
}

/// Which way the places of a [`LayoutStep`] face.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Face {
    /// As its `places` say; where they say nothing, as what it starts from.
    #[default]
    Ahead,
    /// To where it starts from: houses round a green.
    In,
    Out,
    /// As it may, in quarter turns.
    Quarters,
    /// Any way at all.
    Any,
}

/// Which places of a [`LayoutStep`] are kept. All of it has to hold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Only {
    /// Where the ground is this steep, in degrees, from and to.
    pub slope_deg: [f32; 2],
    /// Where the ground is this high, in the world's metres, from and to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<[f32; 2]>,
    /// At least this many metres from the edge of every road.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub off_road: Option<f32>,
    /// By how far it is to the nearest place of an earlier step, or to an entity.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub near: Vec<LayoutNear>,
    /// Inside the closed `Spline` of the entity with this name.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub inside: String,
    /// In patches about this many metres across, over about half the ground. 0 is everywhere.
    #[serde(skip_serializing_if = "is_zero")]
    pub patches: f32,
    /// This share of them, by chance.
    pub chance: f32,
    /// At most so many from each place it starts from. 0 is no limit.
    pub most: u32,
}

impl Default for Only {
    fn default() -> Self {
        Only {
            slope_deg: [0.0, 90.0],
            height: None,
            off_road: None,
            near: Vec::new(),
            inside: String::new(),
            patches: 0.0,
            chance: 1.0,
            most: 0,
        }
    }
}

/// How far from something, in [`Only::near`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LayoutNear {
    /// The id of a step (the same one means those already laid down by it), or the name of an entity: a road or spline
    /// counts all along.
    pub to: String,
    /// Metres, from and to: `[0, 3]` within 3 m, `[3, 0]` no nearer than 3 m.
    pub metres: [f32; 2],
}

/// What a [`LayoutStep`] puts on a place: a level, a mesh, or any components at all.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Put {
    /// How often this one is taken, against the others.
    pub weight: f32,
    /// A level file, which stands there as a `LevelInstance`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub level: String,
    /// A mesh file, drawn there.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub mesh: String,
    /// Components by name, as in a spawn. Its `Transform` is the place's, whatever this says.
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub components: Map<String, Value>,
}

impl Default for Put {
    fn default() -> Self {
        Put { weight: 1.0, level: String::new(), mesh: String::new(), components: Map::new() }
    }
}

/// One place a layout found, and what goes there.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// Which step, by its place in the list, and the how-manieth of it.
    pub step: usize,
    pub nth: usize,
    /// In the layout entity's space.
    pub transform: Transform,
    /// What its step puts there, by its place in `put`.
    pub put: Option<usize>,
}

/// What a place is measured against.
struct Around<'a> {
    world: &'a World,
    terrains: Vec<(EntityId, Mat4)>,
    /// Every road's middle in the world, and half its width.
    roads: Vec<(Vec<Vec3>, f32)>,
}

impl Around<'_> {
    /// The height and steepness of the ground in the world under `p`.
    fn ground(&self, p: Vec3) -> Option<(f32, f32)> {
        self.terrains.iter().find_map(|(t, place)| {
            let g = ground(self.world, *t)?;
            let q = place.inverse().transform_point3(p);
            let h = g.height(q.x, q.z)?;
            let up = place.transform_vector3(g.normal(q.x, q.z)).normalize_or(Vec3::Y);
            Some((place.transform_point3(Vec3::new(q.x, h, q.z)).y, steepness(up.y)))
        })
    }
}

fn flat(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// How far `p` is from `line` on the ground plane.
fn from_line(line: &[Vec3], p: Vec2) -> f32 {
    line.windows(2)
        .map(|w| {
            let (a, b) = (flat(w[0]), flat(w[1]));
            let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t))
        })
        .fold(f32::MAX, f32::min)
}

fn encloses(line: &[Vec3], p: Vec2) -> bool {
    let mut inside = false;
    for w in line.windows(2) {
        let (a, b) = (flat(w[0]), flat(w[1]));
        if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
    }
    inside
}

/// The turn that faces along `d` on the ground plane, -z ahead.
fn facing(d: Vec2) -> f32 {
    if d.length_squared() < 1e-12 { 0.0 } else { crate::exact::atan2(-d.x, -d.y) }
}

fn rotated(p: Vec2, yaw: f32) -> Vec2 {
    let (s, c) = (crate::exact::sin(yaw), crate::exact::cos(yaw));
    Vec2::new(p.x * c + p.y * s, p.y * c - p.x * s)
}

/// A place as it is being worked out, in the world: where, how it is turned, and how large.
#[derive(Clone, Copy)]
struct Spot {
    at: Vec3,
    yaw: f32,
    scale: f32,
}

fn sound(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Where a step's places lie round `from`, before anything is dropped.
fn spread(places: &Places, from: Spot, line: Option<&Line>, chance: &mut Chance) -> Vec<Spot> {
    let put = |p: Vec2, yaw: f32| {
        let q = rotated(p * from.scale, from.yaw);
        Spot { at: from.at + Vec3::new(q.x, 0.0, q.y), yaw: from.yaw + yaw, scale: from.scale }
    };
    match places {
        Places::Same => vec![from],
        Places::Grid { area, cell, stray } => {
            let n = [0, 1].map(|i| ((sound(area[i]).abs() / sound(cell[i]).abs().max(0.05)) as usize + 1).min(MOST));
            let mut out = Vec::new();
            for z in 0..n[1] {
                for x in 0..n[0] {
                    if out.len() > MOST {
                        return out;
                    }
                    let p = Vec2::new(x as f32 - (n[0] - 1) as f32 * 0.5, z as f32 - (n[1] - 1) as f32 * 0.5);
                    let off = Vec2::new(chance.between(-1.0, 1.0), chance.between(-1.0, 1.0)) * sound(*stray);
                    out.push(put(p * Vec2::new(cell[0].abs().max(0.05), cell[1].abs().max(0.05)) + off, 0.0));
                }
            }
            out
        }
        Places::Anywhere { area, count, spacing, round } => {
            let half = Vec2::new(sound(area[0]).abs(), sound(area[1]).abs()) * 0.5;
            let mut taken: Vec<Vec2> = Vec::new();
            let most = (*count as usize).min(if *spacing > 0.0 { SPACED } else { MOST });
            for _ in 0..most * 30 {
                if taken.len() >= most {
                    break;
                }
                let u = Vec2::new(chance.between(-1.0, 1.0), chance.between(-1.0, 1.0));
                if *round && u.length_squared() > 1.0 || taken.iter().any(|t| t.distance(u * half) < *spacing) {
                    continue;
                }
                taken.push(u * half);
            }
            taken.into_iter().map(|p| put(p, 0.0)).collect()
        }
        Places::Ring { radius, count } => (0..(*count as usize).min(MOST))
            .map(|i| {
                let a = i as f32 / *count as f32 * std::f32::consts::TAU;
                let d = Vec2::new(crate::exact::sin(a), -crate::exact::cos(a));
                put(d * sound(*radius), facing(d))
            })
            .collect(),
        Places::Around { size, every } => {
            let half = Vec2::new(sound(size[0]).abs(), sound(size[1]).abs()) * 0.5;
            let corners = [Vec2::new(-half.x, half.y), half, Vec2::new(half.x, -half.y), -half];
            let mut out = Vec::new();
            for i in 0..4 {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                let long = a.distance(b);
                let n = ((long / every.max(0.05)).round().max(1.0) as usize).min(MOST);
                // In the middle of each stretch, so that what is as long as `every` closes the side.
                out.extend((0..n).map(|k| put(a.lerp(b, (k as f32 + 0.5) / n as f32), facing(b - a))));
            }
            out
        }
        Places::Along { every, beside, both_sides, stray, .. } => {
            let Some(line) = line else { return Vec::new() };
            let (long, every) = (line.length(), sound(*every).max(0.05));
            let n = if line.closed { (long / every).round().max(1.0) } else { (long / every + 1e-3).floor() + 1.0 };
            let gap = if line.closed { long / n } else { every };
            let mut out = Vec::new();
            for i in 0..(n as usize).min(MOST) {
                for side in if *both_sides { &[1.0f32, -1.0][..] } else { &[1.0][..] } {
                    let s = (i as f32 * gap + chance.between(-1.0, 1.0) * sound(*stray)).clamp(0.0, long);
                    let Some((p, d)) = line.at(s) else { continue };
                    let ahead = d.with_y(0.0).normalize_or(Vec3::NEG_Z);
                    let right = ahead.cross(Vec3::Y);
                    let off = right * sound(*beside) * *side;
                    let to_line = if off == Vec3::ZERO { flat(ahead) } else { -flat(off) };
                    out.push(Spot { at: p + off, yaw: facing(to_line), scale: from.scale });
                }
            }
            out
        }
    }
}

/// Carries out the steps of `layout` at entity `e`: where everything goes. It changes nothing.
pub fn plan(world: &World, e: EntityId, layout: &Layout) -> Result<Vec<Placed>, String> {
    let here = place_of(world, e);
    let (size, turn, at) = here.to_scale_rotation_translation();
    if !here.is_finite() || size.min_element() <= 0.0 {
        return Err("it is scaled away to nothing".into());
    }
    let ahead = turn * Vec3::NEG_Z;
    let start = Spot { at, yaw: facing(flat(ahead)), scale: size.x };
    let terrains = world.view::<Terrain>();
    let mut grounds: Vec<EntityId> = terrains.iter().filter(|(_, t)| !t.backdrop).map(|(t, _)| t).collect();
    grounds.sort_unstable();
    let in_world = |e: EntityId, line: &Line| -> Line {
        let place = place_of(world, e);
        Line::new(line.points.iter().map(|p| place.transform_point3(*p)).collect(), line.closed)
    };
    let mut roads: Vec<EntityId> = world.view::<Road>().entities().to_vec();
    roads.sort_unstable();
    let around = Around {
        world,
        terrains: grounds.into_iter().map(|t| (t, place_of(world, t))).collect(),
        roads: (roads.into_iter())
            .filter_map(|r| {
                Some((in_world(r, &road(world, r)?.line).points, world.get::<Road>(r)?.width.max(0.0) * 0.5))
            })
            .collect(),
    };
    let named = |step: &LayoutStep, n: &str| {
        world.find(n).ok_or_else(|| format!("step {:?} names {n:?}, which is no step before it and no entity", step.id))
    };
    let mut found: BTreeMap<&str, Vec<Spot>> = BTreeMap::new();
    let mut tried = 0usize;
    let mut out = Vec::new();
    let back = here.inverse();
    for (i, step) in layout.steps.iter().enumerate() {
        if step.id.is_empty() {
            return Err(format!("step {i} has no id"));
        }
        if found.contains_key(step.id.as_str()) {
            return Err(format!("two steps are called {:?}", step.id));
        }
        let starts = match step.from.as_str() {
            "" => vec![start],
            f => found
                .get(f)
                .ok_or_else(|| format!("step {:?} starts from {f:?}, which is no step before it", step.id))?
                .clone(),
        };
        if let Places::Along { .. } = step.places
            && !step.from.is_empty()
        {
            return Err(format!(
                "step {:?} goes along a line, which is in one place: it can't start from another step",
                step.id
            ));
        }
        let line = match &step.places {
            Places::Along { line, .. } => {
                let l = named(step, line)?;
                let own = line_of(world, l).ok_or_else(|| format!("{line:?} has no road or spline to go along"))?;
                Some(in_world(l, &own))
            }
            _ => None,
        };
        let inside = if step.only.inside.is_empty() {
            None
        } else {
            let l = named(step, &step.only.inside)?;
            let s = world.get::<Spline>(l).filter(|s| s.closed && s.points.len() > 2);
            let s = s.ok_or_else(|| format!("{:?} has no closed Spline to be inside of", step.only.inside))?;
            Some(in_world(l, &s.line(Mat4::IDENTITY, 0.5)))
        };
        // What it is measured against besides itself: the places of steps, and lines or points of the world.
        let mut near: Vec<(&LayoutNear, Option<Vec<Vec3>>)> = Vec::new();
        for n in &step.only.near {
            let line = if n.to == step.id {
                None
            } else if let Some(spots) = found.get(n.to.as_str()) {
                // (As points: each twice, a leg of no length, with no legs from one to the next.)
                Some(spots.iter().map(|s| s.at).collect())
            } else {
                let o = named(step, &n.to)?;
                let line = line_of(world, o).map(|l| in_world(o, &l).points);
                Some(line.unwrap_or_else(|| vec![place_of(world, o).w_axis.truncate()]))
            };
            near.push((n, line));
        }
        let step_points = |n: &LayoutNear| n.to == step.id || found.contains_key(n.to.as_str());
        let as_points: Vec<bool> = step.only.near.iter().map(step_points).collect();
        let whole: f32 = step.put.iter().map(|p| sound(p.weight).max(0.0)).sum();
        // By its name, so that a step put in before it leaves it as it was.
        let own = step.id.bytes().fold(0x811c_9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193));
        let mut chance = Chance::new(layout.seed, own);
        let mut kept: Vec<Spot> = Vec::new();
        for from in starts {
            let mut here = 0;
            let spots = spread(&step.places, from, line.as_ref(), &mut chance);
            tried += spots.len().max(1);
            if tried > TRIED {
                return Err(format!("step {:?} tries more than {TRIED} places: lay fewer", step.id));
            }
            for mut s in spots {
                // Drawn whether or not the place is kept, so that a rule that drops one leaves the others.
                let (lot, which) = (chance.unit(), chance.unit());
                let (any, more, grow) = (chance.unit(), chance.between(-1.0, 1.0), chance.unit());
                let out_from = flat(s.at - from.at);
                s.yaw = match step.face {
                    Face::Ahead => s.yaw,
                    Face::In => facing(-out_from),
                    Face::Out => facing(out_from),
                    Face::Quarters => from.yaw + (any * 4.0).floor() * std::f32::consts::FRAC_PI_2,
                    Face::Any => any * std::f32::consts::TAU,
                } + more * sound(step.turn_deg).to_radians();
                let [x, y, z] = step.offset.map(sound);
                let q = rotated(Vec2::new(x, z) * s.scale, s.yaw);
                s.at += Vec3::new(q.x, 0.0, q.y);
                let [lo, hi] = step.scale.map(sound);
                s.scale = (s.scale * (lo + (hi - lo) * grow)).max(1e-3);
                let only = &step.only;
                let ground = if step.flat { None } else { around.ground(s.at) };
                if let Some((h, steep)) = ground {
                    s.at.y = h;
                    if steep < only.slope_deg[0]
                        || steep > only.slope_deg[1]
                        || only.height.is_some_and(|[lo, hi]| h < lo || h > hi)
                    {
                        continue;
                    }
                } else if !step.flat && !around.terrains.is_empty() {
                    // Beside the land there is nothing to stand on.
                    continue;
                }
                let p = flat(s.at);
                if lot >= only.chance
                    || only.most > 0 && here >= only.most
                    || only.off_road.is_some_and(|m| around.roads.iter().any(|(l, half)| from_line(l, p) < half + m))
                    || inside.as_ref().is_some_and(|l| !encloses(&l.points, p))
                {
                    continue;
                }
                if only.patches > 0.0 && noise(layout.seed ^ own, p.x / only.patches, p.y / only.patches) < 0.0 {
                    continue;
                }
                let suits = near.iter().zip(&as_points).all(|((n, line), points)| {
                    let away = match line {
                        Some(l) if !points && l.len() > 1 => from_line(l, p),
                        Some(l) => l.iter().map(|q| flat(*q).distance(p)).fold(f32::MAX, f32::min),
                        None => kept.iter().map(|k| flat(k.at).distance(p)).fold(f32::MAX, f32::min),
                    };
                    let [from, to] = n.metres.map(|m| sound(m).max(0.0));
                    away >= from && (to <= 0.0 || away <= to)
                });
                if !suits {
                    continue;
                }
                let mut lot = which * whole;
                let put = step.put.iter().position(|p| {
                    lot -= sound(p.weight).max(0.0);
                    lot < 0.0
                });
                let mut placed = s;
                placed.at.y += y * s.scale;
                let m = back
                    * Mat4::from_scale_rotation_translation(
                        Vec3::splat(placed.scale),
                        Quat::from_rotation_y(placed.yaw),
                        placed.at,
                    );
                let (scale, rotation, translation) = m.to_scale_rotation_translation();
                out.push(Placed {
                    step: i,
                    nth: kept.len(),
                    transform: Transform { translation, rotation, scale },
                    put,
                });
                if out.len() > MOST {
                    return Err(format!(
                        "step {:?} brings it to more than {MOST} places: lay fewer, or use a Scatter",
                        step.id
                    ));
                }
                kept.push(s);
                here += 1;
            }
        }
        found.insert(&step.id, kept);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn village() -> Layout {
        serde_json::from_value(json!({"seed": 3, "steps": [
            {"id": "houses", "places": {"along": {"line": "road", "every": 20, "beside": 12, "both_sides": true}},
             "put": [{"level": "a.json"}, {"level": "b.json", "weight": 2}]},
            {"id": "fence", "from": "houses", "places": {"around": {"size": [8, 10], "every": 2}}, "put": [{"mesh": "f.glb"}]},
            {"id": "trees", "from": "houses", "places": {"anywhere": {"area": [30, 30], "count": 12, "spacing": 2}},
             "only": {"off_road": 2, "near": [{"to": "houses", "metres": [6, 0]}, {"to": "trees", "metres": [2, 0]}]},
             "put": [{"mesh": "t.glb"}]}
        ]}))
        .unwrap()
    }

    fn world() -> (World, EntityId) {
        let mut w = World::new();
        let road = w.spawn();
        w.set_name(road, Some("road".into())).unwrap();
        w.insert(road, Spline { points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, -100.0]], ..Default::default() });
        w.insert(road, Road { width: 6.0, ..Default::default() });
        let e = w.spawn();
        w.insert(e, Transform { translation: Vec3::new(5.0, 0.0, 1.0), ..Default::default() });
        (w, e)
    }

    #[test]
    fn a_village_stands_along_its_road() {
        let (w, e) = world();
        let all = plan(&w, e, &village()).unwrap();
        let of = |i: usize| all.iter().filter(move |p| p.step == i).collect::<Vec<_>>();
        let (houses, fence, trees) = (of(0), of(1), of(2));
        assert_eq!((houses.len(), fence.len()), (12, 12 * 18));
        for h in &houses {
            // (In the layout's own space, which is 5 m along x.)
            let p = h.transform.translation + Vec3::new(5.0, 0.0, 1.0);
            assert!((p.x.abs() - 12.0).abs() < 1e-3, "{p}");
            let ahead = h.transform.rotation * Vec3::NEG_Z;
            assert!(ahead.x * p.x < -11.9, "it faces the road");
        }
        assert!(houses.iter().any(|h| h.put == Some(0)) && houses.iter().any(|h| h.put == Some(1)));
        assert!(trees.len() > 40);
        for (i, t) in trees.iter().enumerate() {
            let p = t.transform.translation;
            let beside = (-101.0..=-1.0).contains(&p.z);
            assert!(!beside || (p.x + 5.0).abs() >= 5.0 - 1e-3, "off the road: {p}");
            assert!(houses.iter().all(|h| flat(h.transform.translation).distance(flat(p)) >= 6.0 - 1e-3));
            assert!(trees[..i].iter().all(|o| o.transform.translation.distance(p) >= 2.0 - 1e-3));
        }
        assert_eq!(all, plan(&w, e, &village()).unwrap(), "the same each time");
        assert_ne!(all, plan(&w, e, &Layout { seed: 4, ..village() }).unwrap());
    }

    #[test]
    fn a_rule_before_another_leaves_what_it_does_not_touch() {
        let (w, e) = world();
        let mut l = village();
        let was: Vec<Placed> = plan(&w, e, &l).unwrap().into_iter().filter(|p| p.step == 0).collect();
        let well = json!({"id": "well", "places": {"ring": {"radius": 3, "count": 4}}, "face": "in", "flat": true});
        l.steps.insert(0, serde_json::from_value(well).unwrap());
        let all = plan(&w, e, &l).unwrap();
        let now: Vec<Placed> = all.iter().filter(|p| p.step == 1).map(|p| Placed { step: 0, ..p.clone() }).collect();
        assert_eq!(was, now);
        for p in all.iter().filter(|p| p.step == 0) {
            let ahead = p.transform.rotation * Vec3::NEG_Z;
            assert!(ahead.dot(p.transform.translation) < -2.9, "they face the middle");
        }
    }

    #[test]
    fn what_can_not_be_laid_out_says_why() {
        let (w, e) = world();
        let try_it = |steps: Value| plan(&w, e, &serde_json::from_value(json!({"steps": steps})).unwrap()).unwrap_err();
        assert!(try_it(json!([{"id": "a", "from": "b"}])).contains("no step before it"));
        assert!(try_it(json!([{"id": "a"}, {"id": "a"}])).contains("two steps"));
        assert!(try_it(json!([{"id": "a", "places": {"along": {"line": "river", "every": 2}}}])).contains("river"));
        assert!(try_it(json!([{"id": "a", "only": {"inside": "road"}}])).contains("closed"));
        let many = json!([{"id": "a", "places": {"grid": {"area": [1000, 1000], "cell": [1, 1]}}}]);
        assert!(try_it(many).contains("more than"));
    }
}
