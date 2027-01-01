//! [`Liquid`]: water as drops that keep their distance ("Position Based Fluids", Macklin and Müller 2013),
//! with one smooth surface laid over them all. All that is kept is [`LiquidState`], in the world.

use crate::physics::{PhysicsState, settings, with_state};
use crate::smoke::{Stand, near, speed_at, way_key};
use crate::util::{gv, rv, sorted, world_pose};
use glam::{IVec3, Mat4, Quat, Vec3};
use rapier3d::prelude::{Collider, ColliderHandle};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::sync::Arc;
use velay_core::flow::{Liquid, LiquidState, Packed};
use velay_core::{EntityId, MeshGeometry, Parent, Time, Transform, World};

/// Metres in a tick past which a tank was put elsewhere, and takes its water along.
const JUMP: f32 = 2.0;
/// Rounds of pushing the drops apart.
const ROUNDS: usize = 4;
/// The most cells the surface is looked for in.
const MOST_CELLS: usize = 400_000;

/// Which of the drops at `at` are nearer to each other than `far`, each two once, always in one order.
fn pairs(at: &[Vec3], far: f32) -> Vec<(u32, u32)> {
    let cell = |p: Vec3| (p / far).floor().as_ivec3();
    let mut order: Vec<(IVec3, u32)> = at.iter().enumerate().map(|(i, p)| (cell(*p), i as u32)).collect();
    order.sort_unstable_by_key(|(c, i)| (c.z, c.y, c.x, *i));
    // Where each cell's begin and end.
    let mut cells: Vec<(IVec3, usize, usize)> = Vec::new();
    for (k, (c, _)) in order.iter().enumerate() {
        match cells.last_mut() {
            Some(l) if l.0 == *c => l.2 = k + 1,
            _ => cells.push((*c, k, k + 1)),
        }
    }
    let which: FxHashMap<IVec3, usize> = cells.iter().enumerate().map(|(k, c)| (c.0, k)).collect();
    let mut out = Vec::with_capacity(at.len() * 24);
    let mut meet = |i: u32, j: u32| {
        if at[i as usize].distance_squared(at[j as usize]) < far * far {
            out.push((i, j));
        }
    };
    for (c, start, end) in &cells {
        for a in *start..*end {
            for b in a + 1..*end {
                meet(order[a].1, order[b].1);
            }
        }
        // Half of the cells round it: the others come upon this one themselves.
        for k in 14..27 {
            let next = *c + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
            let Some((_, from, to)) = which.get(&next).map(|k| cells[*k]) else { continue };
            for a in *start..*end {
                for b in from..to {
                    meet(order[a].1, order[b].1);
                }
            }
        }
    }
    out
}

/// How much two drops `r2` (squared) apart count for each other, 1 in one place and 0 at `h`.
fn weight(r2: f32, h: f32) -> f32 {
    let q = (1.0 - r2 / (h * h)).max(0.0);
    q * q * q
}

/// The slope of a sharper one, away from the other: as drops near each other it doesn't fade.
fn slope(d: Vec3, h: f32) -> Vec3 {
    let r = d.length();
    if r >= h || r <= 1e-7 {
        return Vec3::ZERO;
    }
    let q = 1.0 - r / h;
    d * (-3.0 * q * q / (h * r))
}

/// A pool in which nothing moved in a tick, and all that decided it. While that is so, nothing will.
#[derive(Debug)]
struct Resting {
    at: Arc<Vec<f32>>,
    of: Liquid,
    gravity: Vec3,
    /// Where it stands, and what stands in it.
    round: Vec<[u32; 7]>,
}

/// The pools at rest. (Only for speed: worked out again they would come out the same.)
#[derive(Debug, Default)]
struct AtRest(BTreeMap<EntityId, Resting>);

/// System: moves the drops of every [`Liquid`] and lays its surface over them.
pub fn liquid(world: &mut World) {
    let all = sorted(&world.view::<Liquid>());
    let left = sorted(&world.view::<LiquidState>());
    for e in left.into_iter().filter(|e| all.binary_search(e).is_err()) {
        world.remove::<LiquidState>(e);
        world.remove::<MeshGeometry>(e);
    }
    if all.is_empty() || !settings(world).enabled {
        return;
    }
    let mut rest = world.take_resource::<AtRest>().unwrap_or_default();
    rest.0.retain(|e, _| all.binary_search(e).is_ok());
    with_state(world, |world, st| {
        for e in all {
            if let Some(l) = world.get::<Liquid>(e) {
                tick(world, st, &mut rest, e, &l);
            }
        }
    });
    world.insert_resource(rest);
}

/// A box that holds a liquid, where it stands in the world.
struct Tank<'a> {
    st: &'a PhysicsState,
    stand: Stand,
    size: Vec3,
    /// The entity's own scale.
    scale: Vec3,
    walls: bool,
    /// How near a drop's middle comes to what stops it.
    skin: f32,
    colliders: Vec<(ColliderHandle, &'a Collider)>,
}

impl Tank<'_> {
    fn inside(&self, p: Vec3) -> Vec3 {
        self.stand.turn.inverse() * (p - self.stand.at)
    }

    fn out(&self, p: Vec3) -> Vec3 {
        self.stand.at + self.stand.turn * p
    }

    /// `p` moved out of the walls and of whatever stands in the box.
    fn keep(&self, mut p: Vec3) -> Vec3 {
        for (_, c) in &self.colliders {
            let near = c.shape().project_point(c.position(), rv(p), false);
            let edge = gv(near.point);
            let away = if near.is_inside { edge - p } else { p - edge };
            if near.is_inside || away.length() < self.skin {
                p = edge + away.normalize_or(Vec3::Y) * self.skin;
            }
        }
        if self.walls {
            let half = Vec3::new(self.size.x * 0.5, 0.0, self.size.z * 0.5);
            let lo = -half + self.skin;
            let hi = Vec3::new(half.x, self.size.y, half.z) - self.skin;
            // (A box too narrow for a drop holds it in its middle.)
            let (lo, hi) = (lo.min((lo + hi) * 0.5), hi.max((lo + hi) * 0.5));
            let q = self.inside(p);
            let kept = q.max(lo).min(hi);
            if kept != q {
                p = self.out(kept);
            }
        }
        p
    }

    /// Where a drop that goes from `a` to `b` gets to: not through a thin wall. What is left of its way when it
    /// meets one goes along it, up to the next.
    fn path(&self, a: Vec3, b: Vec3) -> Vec3 {
        let (mut a, mut b) = (a, b);
        for _ in 0..3 {
            match self.hit(a, b) {
                Some((at, along)) => (a, b) = (at, along),
                None => return b,
            }
        }
        a
    }

    /// Where a drop is stopped on the way from `a` to `b`, if it is, and where it would go on to from there.
    fn hit(&self, a: Vec3, b: Vec3) -> Option<(Vec3, Vec3)> {
        let way = b - a;
        let far = way.length();
        if far <= self.skin * 0.05 {
            return None;
        }
        let ray = rapier3d::prelude::Ray::new(rv(a), rv(way / far));
        let hit = self.colliders.iter().filter_map(|(_, c)| {
            c.shape()
                .cast_ray_and_get_normal(c.position(), &ray, far, false)
                .filter(|h| h.time_of_impact > 0.0 && gv(h.normal).dot(way) < 0.0)
        });
        let h = hit.min_by(|x, y| x.time_of_impact.total_cmp(&y.time_of_impact))?;
        let n = gv(h.normal);
        let at = a + way / far * h.time_of_impact + n * self.skin * 0.05;
        let rest = way * (1.0 - h.time_of_impact / far);
        Some((at, at + (rest - n * rest.dot(n))))
    }

    /// How crowded `p` is by what holds the drops, as a share of being among drops on all sides: were a wall
    /// taken for empty air, they would crowd together against it.
    fn beside(&self, p: Vec3, h: f32) -> f32 {
        // The share of all a drop feels that is further to one side of it than `t`, 0 to 1.
        let past = |far: f32| {
            let t = (far / h).clamp(0.0, 1.0);
            let q = t * t;
            let before = t * (1.0 - q * (4.0 / 3.0 - q * (6.0 / 5.0 - q * (4.0 / 7.0 - q / 9.0))));
            0.5 - before * (315.0 / 256.0)
        };
        let mut sum = 0.0;
        for (_, c) in &self.colliders {
            sum += past(c.shape().distance_to_point(c.position(), rv(p), true));
        }
        if self.walls {
            let q = self.inside(p);
            sum += past(self.size.x * 0.5 - q.x.abs()) + past(self.size.z * 0.5 - q.z.abs()) + past(q.y);
        }
        sum.min(0.9)
    }

    /// How fast what `p` lies against moves there, if it does lie against something.
    fn against(&self, p: Vec3) -> Option<Vec3> {
        let c = self
            .colliders
            .iter()
            .find(|(_, c)| c.shape().distance_to_point(c.position(), rv(p), true) < self.skin * 1.05)?;
        Some(speed_at(self.st, c.1, p))
    }
}

fn tick(world: &mut World, st: &PhysicsState, rest: &mut AtRest, e: EntityId, l: &Liquid) {
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let pose = world_pose(&world.view::<Transform>(), &world.view::<Parent>(), e);
    let size = Vec3::from_array(l.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 }));
    let size = (size * pose.scale.abs().max(Vec3::splat(1e-3))).min(Vec3::splat(1000.0));
    if !(dt > 0.0 && size.is_finite() && pose.translation.is_finite() && pose.rotation.is_finite()) {
        return;
    }
    // (The box is measured with its scale; how far apart drops are is the same in every world.)
    let (apart, most) = Liquid { size: size.to_array(), ..l.clone() }.drops();
    let stand = Stand { at: pose.translation, turn: pose.rotation };
    let kept = world.get::<LiquidState>(e).filter(|k| {
        // (They may have been written by hand.)
        let sound = k.at.0.iter().all(|v| v.abs() < 1e7) && k.going.0.iter().all(|v| v.is_finite());
        let many = k.at.0.len();
        let whole = many == k.going.0.len() && many.is_multiple_of(3) && many / 3 <= Liquid::MOST as usize;
        (k.apart - apart).abs() < apart * 0.01 && whole && sound
    });
    let gravity = Vec3::from_array(settings(world).gravity) * l.gravity_scale;
    let room = if l.walls { 0.0 } else { apart * 4.0 };
    let colliders = near(st, stand, Vec3::Y * size.y * 0.5, size * 0.5 + room, e);
    let standing = way_key(stand, size, &colliders);
    if let (Some(r), Some(k)) = (rest.0.remove(&e), &kept)
        && Arc::ptr_eq(&r.at, &k.at.0)
        && k.going.0.iter().all(|v| *v == 0.0)
        && (&r.of, r.gravity, &r.round) == (l, gravity, &standing)
        && world.has::<MeshGeometry>(e)
    {
        rest.0.insert(e, r);
        return;
    }
    let begun = kept.is_none();
    let mut state = kept.unwrap_or_else(|| begin(l, stand, size, apart, most));
    let threes = |v: &[f32]| v.as_chunks::<3>().0.iter().map(|v| Vec3::from_array(*v)).collect::<Vec<_>>();
    let mut at = threes(&state.at.0);
    let mut going = threes(&state.going.0);
    let place = |at: Vec3, turn: Quat| Mat4::from_rotation_translation(turn, at);
    let (was, now) = (Vec3::from_array(state.placed), pose.translation);
    if !begun && was.distance(now) > JUMP {
        let by = place(now, pose.rotation) * place(was, Quat::from_array(state.turned)).inverse();
        at.iter_mut().for_each(|p| *p = by.transform_point3(*p));
        going.iter_mut().for_each(|v| *v = by.transform_vector3(*v));
    }
    let stood = (pose.translation.to_array(), pose.rotation.to_array(), pose.scale.to_array());
    let shifted = (state.placed, state.turned, state.scaled) != stood;
    (state.placed, state.turned, state.scaled) = stood;
    let tank = Tank { st, stand, size, scale: pose.scale.abs(), walls: l.walls, skin: apart * 0.5, colliders };
    pour(l, &tank, &mut state, &mut at, &mut going, (apart, most), dt);
    let changed = at.len() * 3 != state.at.0.len();

    let h = apart * 2.0;
    let full = fullness(apart, h);
    let thick = l.thick.clamp(0.0, 1.0);
    // No drop goes further in a tick than it can feel, or they would pass through one another.
    let fastest = h / dt;
    let old = at.clone();
    let went = going.clone();
    for (p, v) in at.iter_mut().zip(&mut going) {
        *v = (*v + gravity * dt).clamp_length_max(fastest);
        *p = tank.keep(tank.path(*p, *p + *v * dt));
    }
    // Who feels whom. (A little further than they do now: they move toward each other below.)
    let pairs = pairs(&at, h * 1.1);
    let beside: Vec<f32> = at.iter().map(|p| tank.beside(*p, h) * full.0).collect();
    let unit = 1.0 / full.0;
    let mut slopes = vec![Vec3::ZERO; pairs.len()];
    /// What a drop has of its neighbours in a round.
    #[derive(Clone, Copy, Default)]
    struct Round {
        dense: f32,
        sum: f32,
        own: Vec3,
        push: f32,
        by: Vec3,
    }
    let mut round = vec![Round::default(); at.len()];
    for _ in 0..ROUNDS {
        round.iter_mut().zip(&beside).for_each(|(r, b)| *r = Round { dense: 1.0 + b, ..Default::default() });
        for ((i, j), s) in pairs.iter().zip(&mut slopes) {
            let (i, j) = (*i as usize, *j as usize);
            let d = at[i] - at[j];
            let w = weight(d.length_squared(), h);
            *s = slope(d, h) * unit;
            if d == Vec3::ZERO {
                // Two in one place part, each its own way.
                *s = Vec3::new(-1.0, -0.5, -0.25) * unit / h;
            }
            let g = s.length_squared();
            let (a, b) = (*s, -*s);
            for (k, s) in [(i, a), (j, b)] {
                let r = &mut round[k];
                r.dense += w;
                r.sum += g;
                r.own += s;
            }
        }
        for r in &mut round {
            // Drops are only pushed apart: what would pull a splash together is left to `cling`.
            let over = (r.dense * unit - 1.0).max(0.0);
            r.push = -over / (r.sum + r.own.length_squared() + full.1);
        }
        for ((i, j), s) in pairs.iter().zip(&slopes) {
            let (i, j) = (*i as usize, *j as usize);
            let d = *s * (round[i].push + round[j].push);
            round[i].by += d;
            round[j].by -= d;
        }
        for (p, r) in at.iter_mut().zip(&round) {
            if r.by != Vec3::ZERO {
                // (A third of the way: all go at once, and together they would overshoot and boil for ever.)
                *p = tank.keep(*p + (r.by * 0.35).clamp_length_max(apart * 0.5));
            }
        }
    }
    let mut speeds: Vec<Vec3> = at.iter().zip(&old).map(|(p, o)| (*p - *o) / dt).collect();
    // One that is thrown to and fro between others from tick to tick only shakes: what is left is where it goes
    // on the whole.
    for (v, was) in speeds.iter_mut().zip(&went) {
        if v.dot(*was) < 0.0 && v.length_squared() < 1.0 {
            *v = (*v + *was) * 0.5;
        }
    }
    // Drops near each other come to go alike: much for honey, a little for water. They cling to each other
    // a little too, so that a stream stays one and a splash falls back in beads.
    let alike = 0.1 + 0.5 * thick;
    let cling = 36.0 * apart;
    let mut around = vec![(Vec3::ZERO, Vec3::ZERO, 0.0f32); at.len()];
    for (i, j) in &pairs {
        let (i, j) = (*i as usize, *j as usize);
        let d = at[j] - at[i];
        let w = weight(d.length_squared(), h);
        let v = (speeds[j] - speeds[i]) * w;
        for (k, s) in [(i, 1.0), (j, -1.0)] {
            let a = &mut around[k];
            *a = (a.0 + v * s, a.1 + d * (w * s), a.2 + w);
        }
    }
    for (v, (mean, to, sum)) in speeds.iter_mut().zip(around) {
        if sum > 0.0 {
            *v += mean / sum * alike.min(1.0) * (sum / (full.0 - 1.0)).min(1.0);
            *v += to / (sum * h) * cling * dt;
        }
    }
    let still = apart * 0.02 / dt;
    // Only what is held up comes to rest: a drop that has just begun to fall is as slow.
    let (down, falls) = (gravity.normalize_or_zero(), gravity.length() * dt * dt * 0.5);
    // (The entity's own move would carry the surface along with it, so it is laid anew then too.)
    let mut moved = begun || changed || shifted || !world.has::<MeshGeometry>(e);
    for (i, v) in speeds.iter_mut().enumerate() {
        if let Some(wall) = tank.against(at[i]) {
            // What runs along a wall is held back by it, honey most of all.
            *v += (wall - *v) * (0.02 + 0.5 * thick);
        }
        let went = at[i] - old[i];
        let held = falls > 0.0 && went.dot(down) < falls;
        if held && v.length_squared() < still * still && went.length_squared() < (still * dt) * (still * dt) {
            // Settled: it stays, or a pool would never come to rest.
            (at[i], *v) = (old[i], Vec3::ZERO);
        } else {
            moved = true;
        }
    }
    if !l.walls {
        let lost = |p: &Vec3| {
            let q = tank.inside(*p);
            q.x.abs() > size.x * 0.5 + apart
                || q.z.abs() > size.z * 0.5 + apart
                || q.y < -apart
                || q.y > size.y + apart * 3.0
        };
        let stay: Vec<bool> = at.iter().map(|p| !lost(p)).collect();
        let mut k = stay.iter();
        at.retain(|_| *k.next().unwrap());
        let mut k = stay.iter();
        speeds.retain(|_| *k.next().unwrap());
        moved |= at.len() != stay.len();
    }
    let flat = |v: &[Vec3]| Packed(Arc::new(v.iter().flat_map(|v| v.to_array()).collect::<Vec<f32>>()));
    (state.at, state.going) = (flat(&at), flat(&speeds));
    if moved {
        let scale = pose.scale;
        // (Scaled away to nothing, it has no place for its points to be in.)
        let flat = Vec3::from_array(scale.to_array().map(|s| if s.abs() < 1e-3 { 1e-3f32.copysign(s) } else { s }));
        let mut g = surface(&at.iter().map(|p| tank.inside(*p)).collect::<Vec<_>>(), apart, l.walls.then_some(size));
        for p in &mut g.positions {
            *p = (Vec3::from_array(*p) / flat).to_array();
        }
        for n in &mut g.normals {
            *n = (Vec3::from_array(*n) * scale).normalize_or(Vec3::Y).to_array();
        }
        if scale.x * scale.y * scale.z < 0.0 {
            g.indices.as_chunks_mut::<3>().0.iter_mut().for_each(|t| t.swap(1, 2));
        }
        g.version = world.get::<MeshGeometry>(e).map_or(0, |g| g.version).wrapping_add(1);
        world.insert(e, g);
    }
    if world.get::<LiquidState>(e).as_ref() != Some(&state) {
        world.insert(e, state);
    }
    // (What pours lets out its next drop in a tick to come, though nothing moves now.)
    if !moved
        && (l.pours.is_empty() || !l.on)
        && let Some(k) = world.get::<LiquidState>(e)
    {
        rest.0.insert(e, Resting { at: k.at.0.clone(), of: l.clone(), gravity, round: standing });
    }
}

/// The box filled as it is to begin with, in rows.
fn begin(l: &Liquid, stand: Stand, size: Vec3, apart: f32, most: usize) -> LiquidState {
    let fill = if l.fill.is_finite() { l.fill.clamp(0.0, 1.0) } else { 0.0 };
    let n = (size / apart + 0.01).floor().as_ivec3().max(IVec3::ONE);
    let many = ((size.x * size.y * size.z * fill / (apart * apart * apart)).round() as usize).min(most);
    let (many, layer) = (many as u64, n.x as u64 * n.z as u64);
    let mut at = Vec::new();
    for y in 0..many.div_ceil(layer) {
        // (The topmost layer is spread evenly over the rest. A wide floor with little on it isn't gone over place by
        // place.)
        let has = (many - y * layer).min(layer);
        for nth in 1..=has {
            let k = (nth * layer).div_ceil(has) - 1;
            let (x, z) = (k % n.x as u64, k / n.x as u64);
            let p = (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * apart;
            let p = p - Vec3::new(n.x as f32, 0.0, n.z as f32) * apart * 0.5;
            at.extend((stand.at + stand.turn * p).to_array());
        }
    }
    let going = vec![0.0; at.len()];
    LiquidState { at: Packed(Arc::new(at)), going: Packed(Arc::new(going)), apart, ..Default::default() }
}

/// Lets out what the sources pour in a tick.
fn pour(
    l: &Liquid,
    tank: &Tank,
    state: &mut LiquidState,
    at: &mut Vec<Vec3>,
    going: &mut Vec<Vec3>,
    (apart, most): (f32, usize),
    dt: f32,
) {
    state.owed.resize(l.pours.len(), 0.0);
    if !l.on {
        return;
    }
    for (s, owed) in l.pours.iter().zip(&mut state.owed) {
        // No faster than any drop may go.
        let push = Vec3::from_array(s.push);
        let push = if push.is_finite() { push.clamp_length_max(apart * 2.0 / dt) } else { Vec3::ZERO };
        let from = Vec3::from_array(s.at) * tank.scale;
        let speed = push.length();
        if !(from.is_finite() && speed.is_finite() && speed > 1e-3) {
            continue;
        }
        // A disc of drops goes out each time the stream has moved on by a drop's breadth.
        *owed += speed * dt / apart;
        let way = push / speed;
        let (a, b) = way.any_orthonormal_pair();
        let across = if s.radius.is_finite() {
            (s.radius.max(0.0) * tank.scale.element_sum() / 3.0 / apart).min(8.0)
        } else {
            0.0
        };
        let rows = across.floor() as i32;
        while *owed >= 1.0 {
            *owed -= 1.0;
            for x in -rows..=rows {
                for y in -rows..=rows {
                    if (x * x + y * y) as f32 > across * across + 0.01 {
                        continue;
                    }
                    let p = from + (a * x as f32 + b * y as f32 + way * *owed) * apart;
                    let (p, v) = (tank.out(p), tank.stand.turn * push);
                    if at.len() < most {
                        at.push(p);
                        going.push(v);
                    } else {
                        let k = state.next as usize % at.len();
                        (at[k], going[k]) = (p, v);
                        state.next = (k as u32 + 1) % at.len() as u32;
                    }
                }
            }
        }
    }
}

/// How crowded a drop is that has its neighbours all round it `apart` from each other, and what to divide
/// a push by so that few of them don't fly off.
fn fullness(apart: f32, h: f32) -> (f32, f32) {
    let (mut dense, mut sum) = (0.0, 0.0);
    for z in -2i32..=2 {
        for y in -2i32..=2 {
            for x in -2i32..=2 {
                let d = Vec3::new(x as f32, y as f32, z as f32) * apart;
                dense += weight(d.length_squared(), h);
                sum += slope(d, h).length_squared();
            }
        }
    }
    (dense, sum / (dense * dense) * 0.3)
}

/// One surface round drops at `at` that lie `apart` from each other, kept in the box of `walls` that
/// stands on the origin. (The distance to the middle of the drops near a place: "Animating Sand as a Fluid", Zhu and
/// Bridson 2005; then one vertex in each cell it goes through: "surface nets", Gibson 1998.)
fn surface(at: &[Vec3], apart: f32, walls: Option<Vec3>) -> MeshGeometry {
    let mut g = MeshGeometry::default();
    if at.is_empty() {
        return g;
    }
    let reach = apart * 1.7;
    let round = apart * 0.62;
    let (lo, hi) = at.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    let mut cell = apart * 0.55;
    let n = loop {
        let n = ((hi - lo + reach * 2.0) / cell).ceil().as_ivec3() + 1;
        if (n.x as i64 * n.y as i64 * n.z as i64) as usize <= MOST_CELLS {
            break n;
        }
        cell *= 1.1;
    };
    let from = lo - reach;
    let index = |k: IVec3| (k.x + n.x * (k.y + n.y * k.z)) as usize;
    // At each corner: how much the drops near it count, and where their middle is.
    let mut sums = vec![(0.0f32, Vec3::ZERO); (n.x * n.y * n.z) as usize];
    for p in at {
        let a = ((*p - from - reach) / cell).ceil().as_ivec3().max(IVec3::ZERO);
        let b = ((*p - from + reach) / cell).floor().as_ivec3().min(n - 1);
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let k = IVec3::new(x, y, z);
                    let w = weight((from + k.as_vec3() * cell).distance_squared(*p), reach);
                    let s = &mut sums[index(k)];
                    s.0 += w;
                    s.1 += *p * w;
                }
            }
        }
    }
    let away: Vec<f32> = sums
        .iter()
        .enumerate()
        .map(|(i, (w, sum))| {
            if *w < 1e-6 {
                return reach;
            }
            let i = i as i32;
            let k = IVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y));
            (from + k.as_vec3() * cell).distance(*sum / *w) - round
        })
        .collect();
    let mut vertex = vec![u32::MAX; away.len()];
    let corner = |c: i32| IVec3::new(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let cells = n - 1;
    for z in 0..cells.z {
        for y in 0..cells.y {
            for x in 0..cells.x {
                let k = IVec3::new(x, y, z);
                let at = [0, 1, 2, 3, 4, 5, 6, 7].map(|c| away[index(k + corner(c))]);
                let within = at.iter().filter(|v| **v < 0.0).count();
                if within == 0 || within == 8 {
                    continue;
                }
                // The middle of where it crosses the cell's edges.
                let (mut sum, mut many) = (Vec3::ZERO, 0.0);
                for a in 0..8 {
                    for axis in 0..3 {
                        let b = a | 1 << axis;
                        if b != a && (at[a as usize] < 0.0) != (at[b as usize] < 0.0) {
                            let t = at[a as usize] / (at[a as usize] - at[b as usize]);
                            sum += corner(a).as_vec3() + Vec3::AXES[axis] * t;
                            many += 1.0;
                        }
                    }
                }
                let mut p = from + (k.as_vec3() + sum / many) * cell;
                if let Some(size) = walls {
                    let half = Vec3::new(size.x * 0.5, 0.0, size.z * 0.5);
                    p = p.max(-half).min(Vec3::new(half.x, size.y, half.z));
                }
                let mean = |cs: [usize; 4]| cs.iter().map(|c| at[*c]).sum::<f32>();
                let normal = Vec3::new(
                    mean([1, 3, 5, 7]) - mean([0, 2, 4, 6]),
                    mean([2, 3, 6, 7]) - mean([0, 1, 4, 5]),
                    mean([4, 5, 6, 7]) - mean([0, 1, 2, 3]),
                );
                vertex[index(k)] = g.positions.len() as u32;
                g.positions.push(p.to_array());
                g.normals.push(normal.normalize_or(Vec3::Y).to_array());
            }
        }
    }
    // Four cells round each edge it crosses make two triangles.
    for z in 0..cells.z {
        for y in 0..cells.y {
            for x in 0..cells.x {
                let k = IVec3::new(x, y, z);
                let here = away[index(k)] < 0.0;
                for axis in 0..3 {
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    if k[u] == 0 || k[v] == 0 || here == (away[index(k + IVec3::AXES[axis])] < 0.0) {
                        continue;
                    }
                    let (u, v) = (IVec3::AXES[u], IVec3::AXES[v]);
                    let q = [k - u - v, k - v, k, k - u].map(|k| vertex[index(k)]);
                    if q.contains(&u32::MAX) {
                        continue;
                    }
                    let [a, b, c, d] = q;
                    g.indices.extend(if here { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] });
                }
            }
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_surface_is_closed_and_faces_out() {
        let mut drops = Vec::new();
        for i in 0..125 {
            drops.push(Vec3::new((i % 5) as f32, (i / 5 % 5) as f32, (i / 25) as f32) * 0.1);
        }
        let g = surface(&drops, 0.1, None);
        let p = |i: u32| Vec3::from_array(g.positions[i as usize]);
        let mut edges = std::collections::BTreeMap::new();
        let mut volume = 0.0;
        for t in g.indices.as_chunks::<3>().0 {
            volume += p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0;
            for k in 0..3 {
                *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert!(edges.keys().all(|(a, b)| edges.contains_key(&(*b, *a))), "every edge has its other side");
        // 125 drops of a litre each.
        assert!((0.08..0.16).contains(&volume), "{volume} m3");
        for (q, n) in g.positions.iter().zip(&g.normals) {
            let out = Vec3::from_array(*q) - Vec3::splat(0.2);
            assert!(out.dot(Vec3::from_array(*n)) > 0.0);
        }
    }
}
