//! Many of one thing, set out by rule ([`Scatter`]): a wood, a meadow, a fence.

use crate::component::Component;
use crate::entity::EntityId;
use crate::kept::{Kept, Same};
use crate::land::{Ground, ground, steepness, terrain_named};
use crate::noise::{Chance, noise, smoothstep};
use crate::spline::{Laid, Line, line_of, place_of, road};
use crate::world::World;
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// The most one entity sets out.
const MOST: u32 = 200_000;

/// Draws this entity's `MeshRenderer` many times instead of once, set out by rule: trees over a
/// hillside, stones, tufts of grass, or with `along` lamp posts and fence posts beside a road. They
/// stand on the ground of a [`crate::Terrain`] where there is one, level with the entity where there is
/// none. One entity is one kind of thing, however many there are: they can't be told apart, moved or
/// removed one by one (put a `keep_out` where one is in the way). A pick finds the entity and where it was hit.
///
/// `Sway` bends each of them in the wind, and a `Collider` makes each of them solid (a mesh asset
/// as its convex hull).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Scatter {
    /// Metres along the entity's x and z it covers, the entity in the middle.
    pub area: [f32; 2],
    /// Keep to the ellipse in that area, not the whole rectangle.
    #[serde(skip_serializing_if = "is_false")]
    pub round: bool,
    /// How many are set out. Fewer stand where the rules below leave less room.
    pub count: u32,
    /// Another seed, another order.
    pub seed: u32,
    /// The least metres from the middle of one to the next: about a crown's breadth for trees.
    #[serde(skip_serializing_if = "is_zero")]
    pub spacing: f32,
    /// Each is made this much larger or smaller, from and to.
    pub scale: [f32; 2],
    /// Each is turned up to this many degrees either way. 0 with `along` has them all face alike.
    pub turn_deg: f32,
    /// How far each leans to the slope it is on, 0 (upright, as trees grow) to 1 (as stones lie).
    #[serde(skip_serializing_if = "is_zero")]
    pub lean: f32,
    /// Metres each is set into the ground.
    #[serde(skip_serializing_if = "is_zero")]
    pub sink: f32,
    /// Only where the ground is this steep, in degrees from level, from and to.
    pub slope_deg: [f32; 2],
    /// Only where the terrain is this high, in its own metres, from and to. Unset, at any height.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<[f32; 2]>,
    /// Only where these covers of the terrain lie, by their places in its `paint` from 0 (with none given: 0
    /// grass, 1 drier patches of it, 2 the earth of steep slopes, 3 the rock of steeper ones), and as thickly as
    /// the cover does. Flowers in the meadow, ferns on the wood's floor, pebbles on the shore: paint the land, or
    /// change how it is painted, and what grows there follows.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub on_paint: Vec<u32>,
    /// By how far it is to the nearest thing that another `Scatter` sets out: mushrooms under the trees,
    /// grass out of their shade, stones at a boulder's foot.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub near: Vec<Near>,
    /// How much they gather in groups with clearings between, 0 to 1.
    #[serde(skip_serializing_if = "is_zero")]
    pub clumps: f32,
    /// Metres from one group to the next, about.
    pub clump_size: f32,
    /// Metres they keep from the edge of any road.
    pub off_road: f32,
    /// Places they keep out of, as `[x, z, radius]` in the entity's own space.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keep_out: Vec<[f32; 3]>,
    /// The name of an entity with a `Spline` to set them out along, `every` so many metres,
    /// instead of over `area`. `count` is then the most there are.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub along: String,
    /// See `along`.
    pub every: f32,
    /// With `along`: metres to its right, or its left below 0. For a road, count from its middle.
    #[serde(skip_serializing_if = "is_zero")]
    pub beside: f32,
    /// With `along`: the same again on the other side, facing the other way.
    #[serde(skip_serializing_if = "is_false")]
    pub both_sides: bool,
    /// The name of the terrain they stand on. Empty, the first there is.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub on: String,
    /// Stay level with the entity, whatever terrain there is.
    #[serde(skip_serializing_if = "is_false")]
    pub flat: bool,
    /// Those further from the camera than this many metres aren't drawn: for grass, 60. 0 draws all.
    #[serde(skip_serializing_if = "is_zero")]
    pub reach: f32,
}

impl Default for Scatter {
    fn default() -> Self {
        Scatter {
            area: [40.0, 40.0],
            round: false,
            count: 100,
            seed: 0,
            spacing: 0.0,
            scale: [0.8, 1.2],
            turn_deg: 180.0,
            lean: 0.0,
            sink: 0.0,
            slope_deg: [0.0, 90.0],
            height: None,
            on_paint: Vec::new(),
            near: Vec::new(),
            clumps: 0.0,
            clump_size: 12.0,
            off_road: 1.0,
            keep_out: Vec::new(),
            along: String::new(),
            every: 3.0,
            beside: 0.0,
            both_sides: false,
            on: String::new(),
            flat: false,
            reach: 0.0,
        }
    }
}

/// How far from what another [`Scatter`] sets out, in [`Scatter::near`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Near {
    /// The name of the entity with that `Scatter`. (Its own `near` counts too, but two can't wait on each other.)
    pub scatter: String,
    /// Metres on the ground from the middle of the nearest of them, from and to: `[0, 3]` keeps to within 3 m,
    /// `[3, 0]` keeps 3 m off, with no end.
    pub metres: [f32; 2],
}

impl Default for Near {
    fn default() -> Self {
        Near { scatter: String::new(), metres: [0.0, 3.0] }
    }
}

impl Component for Scatter {
    const NAME: &'static str = "Scatter";
}

/// What a scatter's places depend on. The matrices lead from its own space to the ground's and
/// from its line's space to its own.
type Key = (
    Scatter,
    Option<(Same<Ground>, Mat4)>,
    Option<(Line, Mat4)>,
    Vec<(u64, f32)>,
    Vec<(Same<Laid>, Mat4, f32)>,
    Vec<(Near, Option<(Same<Vec<Mat4>>, Mat4)>)>,
);

/// Where each of the things entity `e` scatters stands, in `e`'s own space, or `None` where it has
/// no [`Scatter`].
pub fn scattered(world: &World, e: EntityId) -> Option<Arc<Vec<Mat4>>> {
    set_out_in(world, e, &mut Vec::new())
}

/// `asking` are those whose places wait on this one's: a ring of them would never end.
fn set_out_in(world: &World, e: EntityId, asking: &mut Vec<EntityId>) -> Option<Arc<Vec<Mat4>>> {
    static PLACES: Kept<Key, Vec<Mat4>> = Kept::new();
    let s = world.get::<Scatter>(e)?;
    let here = place_of(world, e);
    let under = (!s.flat).then(|| terrain_named(world, &s.on)).flatten().and_then(|t| {
        let g = ground(world, t)?;
        Some((Same(g), place_of(world, t).inverse() * here))
    });
    let line = if s.along.is_empty() {
        None
    } else {
        // A name that leads nowhere sets out nothing, rather than a field of lamp posts.
        let l = world.find(&s.along).and_then(|l| Some((line_of(world, l)?, here.inverse() * place_of(world, l))));
        Some(l.map_or((Line::new(Vec::new(), false), Mat4::IDENTITY), |(l, m)| ((*l).clone(), m)))
    };
    // How wide the roads on that ground are: it knows only where they go.
    let roads = under.as_ref().map_or(Vec::new(), |(g, _)| {
        let wide = |r| world.get::<crate::Road>(r).map_or(0.0, |r| r.width * 0.5);
        g.0.beds.iter().map(|b| (b.road.0, wide(b.road))).collect()
    });
    // And the roads that aren't cut into it: those over other ground, or over none.
    let others = if line.is_some() {
        Vec::new()
    } else {
        let cut = |r| under.as_ref().is_some_and(|(g, _)| g.0.beds.iter().any(|b| b.road == r));
        let mut others: Vec<_> = world.view::<crate::Road>().entities().iter().copied().filter(|r| !cut(*r)).collect();
        others.sort_unstable();
        let back = here.inverse();
        let of = |r| Some((Same(road(world, r)?), back * place_of(world, r), world.get::<crate::Road>(r)?.width * 0.5));
        others.into_iter().filter_map(of).collect()
    };
    asking.push(e);
    let near = (s.near.iter())
        .map(|n| {
            let other = world.find(&n.scatter).filter(|o| !asking.contains(o));
            // (Nothing, where there is no such scatter: something new each time would never be the same again.)
            let theirs =
                other.and_then(|o| Some((Same(set_out_in(world, o, asking)?), here.inverse() * place_of(world, o))));
            (n.clone(), theirs)
        })
        .collect();
    asking.pop();
    Some(PLACES.get(world, e, (Scatter { reach: 0.0, ..s }, under, line, roads, others, near), set_out))
}

/// Things on the ground plane, by squares of a size to ask within.
struct About {
    size: f32,
    squares: std::collections::HashMap<(i32, i32), Vec<Vec2>>,
}

impl About {
    fn new(points: impl Iterator<Item = Vec2>, size: f32) -> About {
        let size = size.max(0.1);
        let mut squares: std::collections::HashMap<_, Vec<Vec2>> = Default::default();
        for p in points {
            squares.entry(((p.x / size).floor() as i32, (p.y / size).floor() as i32)).or_default().push(p);
        }
        About { size, squares }
    }

    /// Whether any is within `far` of `p`, which is at most the size asked for.
    fn any(&self, p: Vec2, far: f32) -> bool {
        let (x, y) = ((p.x / self.size).floor() as i32, (p.y / self.size).floor() as i32);
        far > 0.0
            && (-1..=1).any(|i| {
                (-1..=1).any(|j| {
                    self.squares
                        .get(&(x.saturating_add(i), y.saturating_add(j)))
                        .is_some_and(|s| s.iter().any(|q| q.distance(p) <= far))
                })
            })
    }
}

/// Whether `q` is nearer than `far` to `line` on the ground plane.
fn beside(line: &[Vec3], q: Vec3, far: f32) -> bool {
    let q = q.with_y(0.0);
    line.windows(2).any(|w| {
        let (a, c) = (w[0].with_y(0.0), w[1].with_y(0.0));
        let t = ((q - a).dot(c - a) / (c - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
        q.distance(a.lerp(c, t)) < far
    })
}

fn set_out((s, under, line, roads, others, near): &Key) -> Vec<Mat4> {
    let near: Vec<([f32; 2], About)> = (near.iter())
        .map(|(n, theirs)| {
            let [from, to] = n.metres.map(|m| if m.is_finite() { m.max(0.0) } else { 0.0 });
            let places = theirs.iter().flat_map(|(places, into)| places.0.iter().map(|m| *into * m.w_axis));
            ([from, to], About::new(places.map(|p| Vec2::new(p.x, p.z)), from.max(to)))
        })
        .collect();
    let mut shares = Vec::new();
    // Of each road the legs that come near: one may cross a whole land of which this is a small part.
    let around = Vec2::from(s.area.map(|v| if v.is_finite() { v.abs() } else { 0.0 })) * 0.5;
    let others: Vec<(Vec<[Vec3; 2]>, f32)> = others
        .iter()
        .map(|(laid, into, half)| {
            let far = half + s.off_road.max(0.0);
            let line: Vec<Vec3> = laid.0.line.points.iter().map(|p| into.transform_point3(*p)).collect();
            let close = |w: &[Vec3]| {
                let (lo, hi) = (w[0].min(w[1]) - far, w[0].max(w[1]) + far);
                hi.x >= -around.x && lo.x <= around.x && hi.z >= -around.y && lo.z <= around.y
            };
            (line.windows(2).filter(|w| close(w)).map(|w| [w[0], w[1]]).collect(), *half)
        })
        .collect();
    let mut chance = Chance::new(s.seed, 0x7363_6174);
    let most = s.count.min(MOST) as usize;
    let mut out: Vec<Mat4> = Vec::new();
    let mut place = |p: Vec3, facing: Quat, chance: &mut Chance, out: &mut Vec<Mat4>| -> bool {
        // Drawn whether or not it is used, so that a rule that takes one away leaves the others.
        let turn = Quat::from_rotation_y(chance.between(-1.0, 1.0) * s.turn_deg.to_radians());
        let [lo, hi] = s.scale;
        let size = chance.between(lo.min(hi), hi.max(lo)).max(1e-3);
        // (Only with paint to go by: another drawing would set out all that there is anew.)
        let lot = if s.on_paint.is_empty() { 0.0 } else { chance.unit() };
        if s.keep_out.iter().any(|k| Vec2::new(p.x - k[0], p.z - k[1]).length() < k[2]) {
            return false;
        }
        if others.iter().any(|(legs, half)| legs.iter().any(|leg| beside(leg, p, half + s.off_road))) {
            return false;
        }
        let flat = Vec2::new(p.x, p.z);
        if near.iter().any(|([from, to], them)| them.any(flat, *from) || (*to > 0.0 && !them.any(flat, *to))) {
            return false;
        }
        let (mut at, mut up) = (p, Vec3::Y);
        if let Some((g, into)) = under {
            let q = into.transform_point3(p);
            let Some(h) = g.0.height(q.x, q.z) else { return false };
            if s.height.is_some_and(|[lo, hi]| h < lo || h > hi) {
                return false;
            }
            let n = g.0.normal(q.x, q.z);
            let steep = steepness(n.y);
            if steep < s.slope_deg[0] || steep > s.slope_deg[1] {
                return false;
            }
            if !s.on_paint.is_empty() {
                g.0.covered(q.x, q.z, &mut shares);
                let share: f32 = s.on_paint.iter().filter_map(|i| shares.get(*i as usize)).sum();
                if lot >= share {
                    return false;
                }
            }
            if line.is_none() {
                let on_road =
                    g.0.beds.iter().zip(roads).any(|(b, (_, half))| beside(&b.line.points, q, half + s.off_road));
                if on_road {
                    return false;
                }
            }
            let back = into.inverse();
            at = back.transform_point3(Vec3::new(q.x, h, q.z));
            up = back.transform_vector3(n).normalize_or(Vec3::Y);
        }
        let lean = Quat::IDENTITY.slerp(Quat::from_rotation_arc(Vec3::Y, up), s.lean.clamp(0.0, 1.0));
        let turned = lean * facing * turn;
        out.push(Mat4::from_scale_rotation_translation(Vec3::splat(size), turned, at - turned * Vec3::Y * s.sink));
        true
    };

    if let Some((line, into)) = line {
        let line = Line::new(line.points.iter().map(|p| into.transform_point3(*p)).collect(), line.closed);
        let every = s.every.max(0.05);
        let long = line.length();
        // Round a closed one the last is as far from the first as from the one before it.
        let n = if line.closed { (long / every).round().max(1.0) } else { (long / every + 1e-3).floor() + 1.0 };
        let gap = if line.closed { long / n } else { every };
        for i in 0..n as usize {
            let Some((p, d)) = line.at(i as f32 * gap) else { break };
            let ahead = d.with_y(0.0).normalize_or(Vec3::NEG_Z);
            let right = ahead.cross(Vec3::Y);
            let facing = Quat::from_rotation_y(crate::exact::atan2(-ahead.x, -ahead.z));
            for (side, half_turn) in [(s.beside, 0.0), (-s.beside, std::f32::consts::PI)] {
                if out.len() < most {
                    place(p + right * side, facing * Quat::from_rotation_y(half_turn), &mut chance, &mut out);
                }
                if !s.both_sides {
                    break;
                }
            }
        }
        return out;
    }

    let half = Vec2::from(s.area.map(|v| if v.is_finite() { v.abs() } else { 0.0 })) * 0.5;
    let spacing = if s.spacing.is_finite() { s.spacing.max(0.0) } else { 0.0 };
    // Those already set out, by squares no two of which one apart are nearer than `spacing`.
    let mut taken: std::collections::HashMap<(i32, i32), Vec<Vec2>> = Default::default();
    let square = |p: Vec2| ((p.x / spacing).floor() as i32, (p.y / spacing).floor() as i32);
    // Where there is less room than that it gives up rather than looking for ever.
    let choosy = spacing > 0.0 || s.clumps > 0.0 || !s.on_paint.is_empty() || !near.is_empty();
    // And at once where next to nothing suits it: a cover nobody has painted yet, a wood that isn't there.
    let picky = !s.on_paint.is_empty() || !near.is_empty();
    for tried in 0..most * if choosy { 30 } else { 2 } {
        if out.len() >= most || picky && tried >= 50_000 && out.len() < 5 {
            break;
        }
        let u = Vec2::new(chance.between(-1.0, 1.0), chance.between(-1.0, 1.0));
        let (lot, p) = (chance.unit(), u * half);
        if s.round && u.length_squared() > 1.0 {
            continue;
        }
        let bare = spacing > 0.0 && {
            let (x, y) = square(p);
            (-1..=1).any(|i| {
                (-1..=1).any(|j| {
                    taken
                        .get(&(x.wrapping_add(i), y.wrapping_add(j)))
                        .is_some_and(|t| t.iter().any(|q| q.distance(p) < spacing))
                })
            })
        };
        let q = p / s.clump_size.max(0.1);
        let group = smoothstep(-0.05, 0.3, noise(s.seed ^ 0xc1, q.x, q.y));
        let gathered = lot < 1.0 - s.clumps.clamp(0.0, 1.0) * (1.0 - group);
        if bare || !gathered {
            continue;
        }
        if place(Vec3::new(p.x, 0.0, p.y), Quat::IDENTITY, &mut chance, &mut out) && spacing > 0.0 {
            taken.entry(square(p)).or_default().push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Hills, Paint, Road, Spline, Terrain, Transform};

    fn at(s: Scatter, w: &mut World) -> Vec<Vec3> {
        let e = w.spawn();
        w.insert(e, s);
        w.insert(e, Transform { translation: Vec3::new(3.0, 40.0, -2.0), ..Default::default() });
        let place = place_of(w, e);
        let out = scattered(w, e).unwrap().iter().map(|m| (place * *m).w_axis.truncate()).collect();
        w.despawn(e);
        out
    }

    #[test]
    fn they_keep_their_distance_and_their_area() {
        let s = Scatter { count: 200, spacing: 2.0, round: true, ..Default::default() };
        let mut w = World::new();
        let p = at(s.clone(), &mut w);
        assert_eq!(p.len(), 200);
        for (i, a) in p.iter().enumerate() {
            assert!((*a - Vec3::new(3.0, 40.0, -2.0)).length() <= 20.0);
            assert!(p[..i].iter().all(|b| b.distance(*a) >= 2.0 - 1e-4));
        }
        assert_eq!(p, at(s.clone(), &mut w));
        assert_ne!(p, at(Scatter { seed: 1, ..s.clone() }, &mut w));
        // With no room for so many there are fewer.
        let crowd = at(Scatter { count: 5000, spacing: 5.0, ..s }, &mut w);
        assert!(crowd.len() > 20 && crowd.len() < 80, "{}", crowd.len());
    }

    #[test]
    fn they_stand_on_the_ground_off_the_road_and_off_the_cliffs() {
        let mut w = World::new();
        let t = w.spawn();
        let hills = vec![Hills { height: 25.0, breadth: 40.0, ..Default::default() }];
        w.insert(t, Terrain { size: [100.0; 2], hills, ..Default::default() });
        let r = w.spawn();
        w.insert(r, Road::default());
        w.insert(r, Spline { points: vec![[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]], ..Default::default() });
        let out = [10.0, 10.0, 8.0];
        let s =
            Scatter { count: 400, area: [80.0; 2], slope_deg: [0.0, 25.0], keep_out: vec![out], ..Default::default() };
        let p = at(s, &mut w);
        assert!(p.len() > 200);
        let g = ground(&w, t).unwrap();
        for p in p {
            assert!((p.y - g.height(p.x, p.z).unwrap()).abs() < 1e-2);
            assert!(p.z.abs() > 4.0 - 1e-3, "on the road at {p}");
            assert!(g.normal(p.x, p.z).y > 25f32.to_radians().cos() - 1e-3);
            assert!(Vec2::new(p.x - 13.0, p.z - 8.0).length() > 8.0 - 1e-3);
        }
    }

    #[test]
    fn they_keep_off_a_road_that_has_no_ground_under_it() {
        let mut w = World::new();
        let r = w.spawn();
        w.insert(r, Road::default());
        w.insert(r, Spline { points: vec![[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]], ..Default::default() });
        for flat in [false, true] {
            let p = at(Scatter { count: 300, off_road: 2.0, flat, ..Default::default() }, &mut w);
            assert!(p.len() > 150 && p.iter().all(|p| p.z.abs() >= 5.0 - 1e-3));
        }
    }

    #[test]
    fn posts_stand_along_a_road_on_both_sides() {
        let mut w = World::new();
        let r = w.spawn();
        w.set_name(r, Some("lane".into())).unwrap();
        w.insert(r, Spline { points: vec![[0.0; 3], [0.0, 0.0, -30.0]], ..Default::default() });
        let s = Scatter {
            along: "lane".into(),
            every: 10.0,
            beside: 4.0,
            both_sides: true,
            turn_deg: 0.0,
            ..Default::default()
        };
        let e = w.spawn();
        w.insert(e, s.clone());
        let m = scattered(&w, e).unwrap();
        assert_eq!(m.len(), 8);
        // Going along -z, right is +x.
        assert!(m[0].w_axis.truncate().distance(Vec3::new(4.0, 0.0, 0.0)) < 1e-3, "{}", m[0].w_axis);
        assert!(m[1].w_axis.truncate().distance(Vec3::new(-4.0, 0.0, 0.0)) < 1e-3);
        let front = |m: &Mat4| m.transform_vector3(Vec3::NEG_Z).normalize();
        assert!(front(&m[0]).z < -0.99 && front(&m[1]).z > 0.99);
        assert!(at(Scatter { along: "nowhere".into(), ..s }, &mut w).is_empty());
    }

    #[test]
    fn they_grow_where_their_ground_is() {
        let mut w = World::new();
        let t = w.spawn();
        // Meadow, and earth where a stroke puts it.
        let paint = vec![Paint::default(), Paint { by_hand: true, ..Default::default() }];
        let strokes =
            serde_json::from_value(serde_json::json!([{"tool": "paint", "at": [0, 0], "radius": 12, "layer": 1}]));
        w.insert(
            t,
            Terrain { size: [100.0; 2], hills: vec![], paint, strokes: strokes.unwrap(), ..Default::default() },
        );
        let g = ground(&w, t).unwrap();
        let mut shares = Vec::new();
        let mut on = |i: u32, w: &mut World| {
            let p = at(Scatter { count: 300, area: [80.0; 2], on_paint: vec![i], ..Default::default() }, w);
            assert_eq!(p.len(), 300);
            for p in &p {
                g.covered(p.x, p.z, &mut shares);
                assert!(shares[i as usize] > 0.0, "{p} is on another cover");
            }
            p.iter().map(|p| Vec2::new(p.x, p.z).length()).sum::<f32>() / 300.0
        };
        assert!(on(1, &mut w) < 12.0 && on(0, &mut w) > 25.0);
        let none = at(Scatter { count: 50, on_paint: vec![7], ..Default::default() }, &mut w);
        assert!(none.is_empty(), "there is no such cover");
        // One that nobody has painted yet isn't looked for till the end of days.
        let bare = Paint { by_hand: true, ..Default::default() };
        w.insert(t, Terrain { size: [100.0; 2], paint: vec![Paint::default(), bare], ..Default::default() });
        let start = web_time::Instant::now();
        assert!(at(Scatter { count: 200_000, on_paint: vec![1], ..Default::default() }, &mut w).is_empty());
        assert!(start.elapsed().as_secs_f32() < 5.0, "{:?}", start.elapsed());
        // The covers a terrain has when it names none are those the docs of `on_paint` list.
        let up = [24.0, 34.0].map(f32::to_radians).map(f32::cos);
        w.insert(
            t,
            Terrain {
                size: [100.0; 2],
                hills: vec![Hills { height: 40.0, breadth: 60.0, ..Default::default() }],
                ..Default::default()
            },
        );
        let g = ground(&w, t).unwrap();
        let steepness = |i: u32, w: &mut World| {
            let p = at(Scatter { count: 200, area: [90.0; 2], on_paint: vec![i], ..Default::default() }, w);
            assert!(p.len() > 20, "{} on cover {i}", p.len());
            p.iter().map(|p| g.normal(p.x, p.z).y).sum::<f32>() / p.len() as f32
        };
        let [grass, dry, earth, rock] = [0, 1, 2, 3].map(|i| steepness(i, &mut w));
        assert!(grass > up[0] && dry > up[0] && earth < up[0] && rock < up[1], "{grass} {dry} {earth} {rock}");
    }

    #[test]
    fn they_stand_by_what_another_sets_out() {
        let mut w = World::new();
        let wood = w.spawn();
        w.set_name(wood, Some("wood".into())).unwrap();
        w.insert(wood, Transform { translation: Vec3::new(10.0, 0.0, 0.0), ..Default::default() });
        w.insert(wood, Scatter { count: 12, spacing: 8.0, ..Default::default() });
        let trees: Vec<Vec3> =
            (scattered(&w, wood).unwrap().iter()).map(|m| m.w_axis.truncate() + Vec3::new(10.0, 40.0, 0.0)).collect();
        let nearest =
            |p: &Vec3| trees.iter().map(|t| Vec2::new(t.x - p.x, t.z - p.z).length()).fold(f32::MAX, f32::min);
        let by = |metres, name: &str| {
            let near = vec![Near { scatter: name.into(), metres }];
            Scatter { count: 200, area: [60.0; 2], near, ..Default::default() }
        };
        let under = at(by([1.0, 3.0], "wood"), &mut w);
        assert!(under.len() > 150 && under.iter().all(|p| (0.999..=3.001).contains(&nearest(p))));
        let off = at(by([4.0, 0.0], "wood"), &mut w);
        assert!(off.len() > 150 && off.iter().all(|p| nearest(p) >= 3.999));
        assert!(at(by([0.0, 3.0], "nobody"), &mut w).is_empty());
        // One that waits for something that isn't there is worked out once, like any other.
        let lone = w.spawn();
        w.insert(lone, by([3.0, 0.0], "nobody"));
        assert!(Arc::ptr_eq(&scattered(&w, lone).unwrap(), &scattered(&w, lone).unwrap()));
        // Two that wait on each other come to an end.
        let moss = w.spawn();
        w.set_name(moss, Some("moss".into())).unwrap();
        w.insert(moss, by([0.0, 3.0], "wood"));
        w.insert(wood, by([0.0, 3.0], "moss"));
        assert!(scattered(&w, wood).unwrap().is_empty());
    }

    #[test]
    fn clumps_leave_clearings() {
        let mut w = World::new();
        let count = |clumps: f32, w: &mut World| {
            let s = Scatter { count: 2000, area: [100.0; 2], clumps, clump_size: 25.0, ..Default::default() };
            let mut squares = [0; 100];
            for p in at(s, w) {
                squares[(((p.x + 47.0) / 10.0) as usize).min(9) * 10 + (((p.z + 52.0) / 10.0) as usize).min(9)] += 1;
            }
            squares.iter().filter(|n| **n < 4).count()
        };
        assert_eq!(count(0.0, &mut w), 0);
        assert!(count(1.0, &mut w) > 20);
    }
}
