//! What happens when things hit each other: [`Impact`] shows and sounds it, [`Breakable`] goes to
//! pieces.

use crate::behaviours::Lifetime;
use crate::events::emit;
use crate::levels::FromLevel;
use crate::physics::{Collider, ColliderShape, PhysicsState, RigidBody, Velocity, settings};
use crate::util::{active_camera, gv, sorted};
use glam::{Mat4, Vec3};
use rapier3d::parry::transformation::try_convex_hull;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use velay_core::mesh::MeshData;
use velay_core::noise::Chance;
use velay_core::{
    AssetRoot, CameraShake, Component, EntityId, HitStop, MeshGeometry, MeshRenderer, MeshSource, Parent,
    ParticleEmitter, Primitive, Time, Transform, World, place_of,
};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// Goes to pieces when it is hit hard enough: a crate, a vase, a window, a wall. Each piece is a
/// `RigidBody` in the entity's own material, smaller ones where it was hit. The entity itself and
/// all that hangs on it are gone then, and a `broke` event tells of it. It has to have a `Collider` or
/// `RigidBody`. A mesh with hollows breaks as if they were filled.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Breakable {
    /// How hard a hit it stands, in kilograms times metres a second: a thrown 0.5 kg ball is about 5,
    /// a person running into it 300, a car 15000. 0 breaks only by `broken`.
    pub strength: f32,
    /// How many pieces, 2 to 60.
    pub pieces: u32,
    /// Another seed, other pieces.
    pub seed: u32,
    /// Set it to break the thing now, whatever hits it.
    pub broken: bool,
    /// How fast the pieces fly apart, in metres a second, on top of what the hit gives them.
    pub burst: f32,
    /// Seconds until the pieces are taken away. 0 leaves them.
    pub lasts: f32,
    /// Linear RGB of the broken faces. Unset, as the outside.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inside: Option<[f32; 3]>,
}

impl Default for Breakable {
    fn default() -> Self {
        Breakable { strength: 5.0, pieces: 14, seed: 0, broken: false, burst: 0.8, lasts: 10.0, inside: None }
    }
}

impl Component for Breakable {
    const NAME: &'static str = "Breakable";
}

/// What a hit does: sparks or dust where it lands, a sound, a shaken camera, a held breath. Each hit
/// also emits an `impact` event with `other`, `force`, `at` and `faces`. It has to have a `Collider`
/// or `RigidBody`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Impact {
    /// The least hit that counts, in kilograms times metres a second.
    pub above: f32,
    /// Seconds until the next one counts.
    pub every: f32,
    /// What flies up from there: a `burst` of particles, sent the way the surface faces.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub particles: Option<ParticleEmitter>,
    /// What it sounds like: louder the harder the hit, up to the source's own `volume`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sound: Option<crate::AudioSource>,
    /// How much it adds to the camera's `CameraShake.trauma`, less from further off.
    #[serde(skip_serializing_if = "is_zero")]
    pub shake: f32,
    /// Seconds the world stands still for it (`HitStop`).
    #[serde(skip_serializing_if = "is_zero")]
    pub hold: f32,
    /// Seconds still to wait. Written by the simulation.
    #[serde(skip_serializing_if = "is_zero")]
    pub wait: f32,
}

impl Default for Impact {
    fn default() -> Self {
        Impact { above: 1.0, every: 0.15, particles: None, sound: None, shake: 0.0, hold: 0.0, wait: 0.0 }
    }
}

impl Component for Impact {
    const NAME: &'static str = "Impact";
}

/// How fast two things have to come together to hit each other, in metres a second.
const LEAST: f32 = 0.5;

/// One thing run into another.
#[derive(Clone, Copy, Debug)]
struct Hit {
    other: Option<EntityId>,
    force: f32,
    at: Vec3,
    /// Away from the other.
    faces: Vec3,
}

/// The hardest hit on each entity `counts` holds for, this tick.
fn hits(world: &World, counts: &dyn Fn(EntityId) -> bool) -> BTreeMap<EntityId, Hit> {
    let mut out: BTreeMap<EntityId, Hit> = BTreeMap::new();
    let Some(st) = world.resource::<PhysicsState>() else { return out };
    for pair in st.rapier.contact_pairs() {
        let (Some(a), Some(b)) = (st.collider_entity(pair.collider1), st.collider_entity(pair.collider2)) else {
            continue;
        };
        if !counts(a) && !counts(b) {
            continue;
        }
        let force = pair.total_impulse_magnitude();
        if force <= 0.0 {
            continue;
        }
        let (_, normal) = pair.max_impulse();
        let faces = gv(normal).normalize_or(Vec3::Y);
        let at = pair.find_deepest_contact().and_then(|(m, c)| {
            let place = *st.rapier.colliders.get(pair.collider1)?.position();
            let on = m.subshape_pos1().map_or(c.local_p1, |p| p * c.local_p1);
            Some(gv(place * on))
        });
        let middle = || place_of(world, if counts(a) { a } else { b }).w_axis.truncate();
        let at = at.unwrap_or_else(middle);
        // What only stands on something presses on it, but doesn't hit it: they have to have come
        // together.
        let speed = |c| st.rapier.colliders.get(c).map_or(Vec3::ZERO, |c| st.speed_before(c.parent(), at));
        if (speed(pair.collider1) - speed(pair.collider2)).dot(faces) < LEAST {
            continue;
        }
        for (own, other, faces) in [(a, b, -faces), (b, a, faces)] {
            if counts(own) && out.get(&own).is_none_or(|h| h.force < force) {
                out.insert(own, Hit { other: Some(other), force, at, faces });
            }
        }
    }
    // Characters stop short of what they run into, so they tell of it themselves.
    for k in &st.knocks {
        for (own, other, faces) in [(k.who, k.on, k.faces), (k.on, k.who, -k.faces)] {
            if counts(own) && out.get(&own).is_none_or(|h| h.force < k.force) {
                out.insert(own, Hit { other: Some(other), force: k.force, at: k.at, faces });
            }
        }
    }
    out
}

/// System: shows the hits of this tick, and breaks what they break.
pub fn impacts(world: &mut World) {
    let (breaks, tells) = (world.view::<Breakable>().is_empty(), world.view::<Impact>().is_empty());
    if (breaks && tells) || !settings(world).enabled {
        return;
    }
    let hits = hits(world, &|e| world.has::<Breakable>(e) || world.has::<Impact>(e));
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let telling = sorted(&world.view::<Impact>());
    for e in telling {
        let mut own = world.get::<Impact>(e).unwrap();
        let hit = hits.get(&e).filter(|h| own.wait <= 0.0 && h.force >= own.above);
        if let Some(h) = hit {
            tell(world, e, &own, h);
            own.wait = own.every.max(0.0);
            world.insert(e, own);
        } else if own.wait > 0.0 {
            own.wait = (own.wait - dt).max(0.0);
            world.insert(e, own);
        }
    }
    let fragile = sorted(&world.view::<Breakable>());
    for e in fragile {
        // (It may have hung on something that has just broken.)
        let Some(own) = world.get::<Breakable>(e) else { continue };
        let hit = hits.get(&e).filter(|h| own.strength > 0.0 && h.force >= own.strength);
        if own.broken || hit.is_some() {
            shatter(world, e, &own, hit.copied());
        }
    }
}

fn tell(world: &mut World, e: EntityId, own: &Impact, h: &Hit) {
    let other = h.other.and_then(|o| world.name(o).map(String::from));
    let data = json!({"other": other, "other_id": h.other, "force": h.force, "at": h.at.to_array(), "faces": h.faces.to_array()});
    emit(world, "impact", Some(e), data);
    if own.particles.is_some() || own.sound.is_some() || own.hold > 0.0 {
        let at = world.spawn();
        let up = glam::Quat::from_rotation_arc(Vec3::Y, h.faces.normalize_or(Vec3::Y));
        world.insert(at, Transform { translation: h.at, rotation: up, ..Default::default() });
        let mut lasts = 0.5f32;
        if let Some(p) = &own.particles {
            lasts = lasts.max(p.lifetime * (1.0 + p.lifetime_jitter.abs()) + 0.5);
            // (Not the same spray each time.)
            let seed = p.seed ^ world.resource::<Time>().map_or(0, |t| t.tick as u32).wrapping_mul(0x9e37);
            world.insert(at, ParticleEmitter { burst: true, seed, age: 0.0, ..p.clone() });
        }
        if let Some(s) = &own.sound {
            lasts = lasts.max(4.0);
            let loud = (h.force / own.above.max(1e-3) / 4.0).clamp(0.25, 1.0);
            world.insert(
                at,
                crate::AudioSource { volume: s.volume * loud, autoplay: true, looping: false, ..s.clone() },
            );
        }
        if own.hold > 0.0 {
            // (Here and not on the thing itself, which this very hit may break.)
            lasts += own.hold;
            world.insert(at, HitStop { seconds: own.hold, holding: false });
        }
        world.insert(at, Lifetime { seconds: lasts, elapsed: 0.0 });
    }
    if own.shake > 0.0
        && let Some(c) = active_camera(world)
    {
        let away = place_of(world, c).w_axis.truncate().distance(h.at);
        let mut shake = world.get::<CameraShake>(c).unwrap_or_default();
        shake.trauma = (shake.trauma + own.shake / (1.0 + (away / 12.0).powi(2))).min(1.0);
        world.insert(c, shake);
    }
}

/// A solid with flat faces, each a ring of points seen counter-clockwise from outside.
#[derive(Clone, Debug, Default)]
struct Solid {
    faces: Vec<Face>,
}

#[derive(Clone, Debug)]
struct Face {
    ring: Vec<Vec3>,
    normal: Vec3,
    /// Whether it was inside before.
    broken: bool,
}

impl Solid {
    /// The hull of `points`.
    fn hull(points: &[Vec3]) -> Option<Solid> {
        let points: Vec<_> = points.iter().map(|p| crate::util::rv(*p)).collect();
        let (at, tris) = try_convex_hull(&points).ok()?;
        let faces = (tris.iter())
            .filter_map(|t| {
                let ring: Vec<Vec3> = t.iter().map(|i| gv(at[*i as usize])).collect();
                let normal = (ring[1] - ring[0]).cross(ring[2] - ring[0]).try_normalize()?;
                Some(Face { ring, normal, broken: false })
            })
            .collect();
        Some(Solid { faces })
    }

    /// What is left on the side of a plane that `normal` points away from.
    fn cut(&self, on: Vec3, normal: Vec3) -> Solid {
        let mut out = Solid::default();
        let mut rim: Vec<Vec3> = Vec::new();
        let size = self.size().max(1e-6);
        let thin = size * 1e-5;
        let over = |p: Vec3| (p - on).dot(normal);
        for f in &self.faces {
            let mut ring = Vec::with_capacity(f.ring.len() + 1);
            for i in 0..f.ring.len() {
                let (a, b) = (f.ring[i], f.ring[(i + 1) % f.ring.len()]);
                let (da, db) = (over(a), over(b));
                if da <= thin {
                    ring.push(a);
                    if da >= -thin {
                        rim.push(a);
                    }
                }
                if (da < -thin && db > thin) || (da > thin && db < -thin) {
                    let p = a + (b - a) * (da / (da - db));
                    ring.push(p);
                    rim.push(p);
                }
            }
            if ring.len() >= 3 && ring.iter().any(|p| over(*p) < -thin) {
                out.faces.push(Face { ring, ..f.clone() });
            }
        }
        // The cut itself: the points round it, in order about their middle.
        let mut round: Vec<Vec3> = Vec::new();
        for p in rim {
            if round.iter().all(|q| q.distance(p) > thin * 4.0) {
                round.push(p);
            }
        }
        if round.len() >= 3 && !out.faces.is_empty() {
            let middle = round.iter().sum::<Vec3>() / round.len() as f32;
            let x = normal.any_orthonormal_vector();
            let y = normal.cross(x);
            let turn = |p: &Vec3| velay_core::exact::atan2((*p - middle).dot(y), (*p - middle).dot(x));
            round.sort_by(|a, b| turn(a).total_cmp(&turn(b)));
            out.faces.push(Face { ring: round, normal, broken: true });
        }
        out
    }

    fn points(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.faces.iter().flat_map(|f| f.ring.iter().copied())
    }

    fn size(&self) -> f32 {
        let (lo, hi) = self.points().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
        (hi - lo).max_element()
    }

    /// Its volume and middle.
    fn measure(&self) -> (f32, Vec3) {
        let Some(o) = self.points().next() else { return (0.0, Vec3::ZERO) };
        let (mut volume, mut sum) = (0.0, Vec3::ZERO);
        for f in &self.faces {
            for k in 1..f.ring.len() - 1 {
                let (a, b, c) = (f.ring[0] - o, f.ring[k] - o, f.ring[k + 1] - o);
                let v = a.dot(b.cross(c)) / 6.0;
                volume += v;
                sum += (a + b + c) / 4.0 * v;
            }
        }
        if volume > 1e-12 { (volume, o + sum / volume) } else { (0.0, o) }
    }

    /// The mesh of its faces for which `want` holds, about `middle`, one unit of its picture a metre.
    /// `colors` are those of the whole, by where they were.
    fn mesh(&self, middle: Vec3, colors: &[(Vec3, [f32; 3])], want: impl Fn(&Face) -> bool) -> MeshGeometry {
        let mut m = MeshGeometry { version: 1, ..Default::default() };
        for f in self.faces.iter().filter(|f| want(f)) {
            let first = m.positions.len() as u32;
            let flat = f.normal.abs();
            for p in &f.ring {
                m.positions.push((*p - middle).to_array());
                m.normals.push(f.normal.to_array());
                let near = colors.iter().min_by(|a, b| a.0.distance_squared(*p).total_cmp(&b.0.distance_squared(*p)));
                m.colors.extend(near.map(|c| c.1));
                m.uvs.push(if flat.y > flat.x && flat.y > flat.z {
                    [p.x, p.z]
                } else if flat.x > flat.z {
                    [p.z, -p.y]
                } else {
                    [p.x, -p.y]
                });
            }
            for k in 1..f.ring.len() as u32 - 1 {
                m.indices.extend([first, first + k, first + k + 1]);
            }
        }
        m
    }
}

/// The pieces of `whole` round `seeds`: each has what is nearer to its own than to any other.
fn pieces(whole: &Solid, seeds: &[Vec3]) -> Vec<Solid> {
    (seeds.iter().enumerate())
        .map(|(i, s)| {
            let mut near: Vec<(f32, Vec3)> =
                seeds.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, o)| (o.distance(*s), *o)).collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut own = whole.clone();
            for (away, o) in near {
                if away > 1e-6 {
                    own = own.cut((*s + o) * 0.5, (o - *s) / away);
                }
                if own.faces.is_empty() {
                    break;
                }
            }
            own
        })
        .filter(|p| p.faces.len() >= 4)
        .collect()
}

/// The points of what an entity shows, with its scale.
fn points_of(world: &World, e: EntityId, scale: Vec3) -> Vec<Vec3> {
    let built = world.get::<MeshGeometry>(e).filter(|g| !g.positions.is_empty());
    let shape = world.get::<Collider>(e).unwrap_or_default();
    let solid = |p: Primitive| {
        let mut m = MeshData::from_primitive(&p);
        m.positions.iter_mut().for_each(|p| *p = (Vec3::from_array(*p) + Vec3::from_array(shape.offset)).to_array());
        m
    };
    let mesh = match world.get::<MeshRenderer>(e).map(|m| m.mesh) {
        _ if built.is_some() => MeshData { positions: built.unwrap().positions, ..Default::default() },
        Some(MeshSource::Primitive(p)) => MeshData::from_primitive(&p),
        Some(MeshSource::Asset { asset }) => {
            let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
            match velay_assets::load_mesh(&velay_assets::resolve(root.as_deref(), &asset)) {
                Ok(m) => (*m).clone(),
                Err(_) => MeshData::default(),
            }
        }
        // Nothing is seen of it: what is solid breaks.
        None => match &shape.shape {
            ColliderShape::Box { half_extents: h } => solid(Primitive::Cube { size: h.map(|v| v * 2.0) }),
            ColliderShape::Sphere { radius } => solid(Primitive::Sphere { radius: *radius }),
            ColliderShape::Capsule { radius, height } => solid(Primitive::Capsule { radius: *radius, height: *height }),
            ColliderShape::Cylinder { radius, height } => {
                solid(Primitive::Cylinder { radius: *radius, height: *height })
            }
            ColliderShape::Hull { points } => MeshData { positions: points.clone(), ..Default::default() },
            _ => MeshData::default(),
        },
    };
    let mut at: Vec<Vec3> = mesh.positions.iter().map(|p| Vec3::from_array(*p) * scale).collect();
    // A pane or a sheet is given a little thickness, or it would have no inside to break.
    let (lo, hi) = at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let size = hi - lo;
    if at.is_empty() {
        let half = scale.abs() * 0.5;
        at = (0..8)
            .map(|i| Vec3::new([-1.0, 1.0][i & 1], [-1.0, 1.0][i >> 1 & 1], [-1.0, 1.0][i >> 2]) * half)
            .collect();
    } else {
        let thick = size.max_element() * 0.01;
        for axis in 0..3 {
            if size[axis] < thick {
                let mut by = Vec3::ZERO;
                by[axis] = thick;
                let below: Vec<Vec3> = at.iter().map(|p| *p - by).collect();
                at.extend(below);
            }
        }
    }
    at
}

/// The colours at the vertices of what an entity shows, with its scale: some two thousand at the most.
fn colors_of(world: &World, e: EntityId, scale: Vec3) -> Vec<(Vec3, [f32; 3])> {
    let (positions, colors) = match (world.get::<MeshGeometry>(e), world.get::<MeshRenderer>(e)) {
        (Some(g), _) if !g.positions.is_empty() => (g.positions, g.colors),
        // (A material in place of the file's own covers them.)
        (_, Some(MeshRenderer { mesh: MeshSource::Asset { asset }, material, .. }))
            if material.keeps_asset_materials() =>
        {
            let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
            match velay_assets::load_mesh(&velay_assets::resolve(root.as_deref(), &asset)) {
                Ok(m) => (m.positions.clone(), m.colors.clone()),
                Err(_) => return Vec::new(),
            }
        }
        _ => return Vec::new(),
    };
    if colors.len() != positions.len() {
        return Vec::new();
    }
    let every = positions.len().div_ceil(2000).max(1);
    (positions.iter().zip(colors).step_by(every)).map(|(p, c)| (Vec3::from_array(*p) * scale, c)).collect()
}

fn shatter(world: &mut World, e: EntityId, own: &Breakable, hit: Option<Hit>) {
    let (scale, turned, at) = place_of(world, e).to_scale_rotation_translation();
    let place = Mat4::from_rotation_translation(turned, at);
    let Some(whole) = Solid::hull(&points_of(world, e, scale)) else {
        let name = world.name(e).map_or_else(|| e.to_string(), String::from);
        log::warn!("{name} has no solid shape to break");
        world.insert(e, Breakable { broken: false, strength: 0.0, ..own.clone() });
        return;
    };
    let colors = colors_of(world, e, scale);
    let struck = hit.map(|h| place.inverse().transform_point3(h.at));
    let mut chance = Chance::new(own.seed ^ e.0 as u32, 0x6272_6b6e);
    let (lo, hi) = whole.points().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
    let inside = |p: Vec3| whole.faces.iter().all(|f| (p - f.ring[0]).dot(f.normal) < 0.0);
    let most = own.pieces.clamp(2, 60) as usize;
    let mut seeds: Vec<Vec3> = Vec::new();
    for i in 0..most * 40 {
        if seeds.len() >= most {
            break;
        }
        let r = Vec3::new(chance.unit(), chance.unit(), chance.unit());
        let mut p = lo + (hi - lo) * r;
        // Two in three close to where it was hit.
        if let Some(s) = struck.filter(|_| i % 3 != 0) {
            p = s.lerp(p, 0.15 + 0.35 * chance.unit());
        }
        if inside(p) {
            seeds.push(p);
        }
    }
    if seeds.len() < 2 {
        seeds = vec![lo.lerp(hi, 0.35), lo.lerp(hi, 0.65)];
    }
    let parts: Vec<(Solid, f32, Vec3)> = pieces(&whole, &seeds)
        .into_iter()
        .map(|p| {
            let (v, m) = p.measure();
            (p, v, m)
        })
        .filter(|(_, v, _)| *v > 0.0)
        .collect();
    let all: f32 = parts.iter().map(|p| p.1).sum::<f32>().max(1e-9);
    // Its weight as the physics has it; what is no body of its own is as heavy as wood.
    let physics = world.resource::<PhysicsState>();
    let own_body = physics.and_then(|st| st.rapier.bodies.get(st.body_handle(e)?)).filter(|b| b.is_dynamic());
    let mass = own_body.map_or(all * 500.0, |b| b.mass()).max(1e-3);
    // What it was part of carries its pieces along.
    let bearer = std::iter::successors(Some(e), |e| world.get::<Parent>(*e).map(|p| p.entity))
        .take(64)
        .find_map(|e| physics?.body_handle(e));
    let (linear, spin) = (physics.zip(bearer))
        .and_then(|(st, h)| st.rapier.bodies.get(h))
        .map_or((Vec3::ZERO, Vec3::ZERO), |b| (gv(b.velocity_at_point(crate::util::rv(at))), gv(b.angvel())));
    let level = world.get::<FromLevel>(e);
    let shown = world.get::<MeshRenderer>(e);
    let surface = world.get::<Collider>(e).unwrap_or_default();
    let from = hit.map_or(at + turned * ((lo + hi) * 0.5), |h| h.at);
    let mut made = 0;
    for (solid, volume, middle) in parts {
        let there = place.transform_point3(middle);
        let piece = world.spawn();
        if let Some(l) = level {
            world.insert(piece, l);
        }
        world.insert(piece, Transform { translation: there, rotation: turned, ..Default::default() });
        let apart = (there - from).normalize_or(Vec3::Y);
        let wild = Vec3::new(chance.between(-1.0, 1.0), chance.between(-0.3, 1.0), chance.between(-1.0, 1.0));
        let away = (apart + wild * 0.4) * own.burst.max(0.0);
        let turning = wild.cross(apart) * own.burst.max(0.0) * 3.0;
        world.insert(
            piece,
            Velocity {
                linear: (linear + spin.cross(there - at) + away).to_array(),
                angular: (spin + turning).to_array(),
            },
        );
        world.insert(piece, RigidBody { mass: (mass * volume / all).max(1e-3), ..Default::default() });
        // (A little smaller than it looks, so that neighbours don't start inside one another.)
        let points: Vec<[f32; 3]> = {
            let mut seen: Vec<Vec3> = Vec::new();
            for p in solid.points() {
                if seen.iter().all(|q| q.distance_squared(p) > 1e-10) {
                    seen.push(p);
                }
            }
            seen.iter().map(|p| ((*p - middle) * 0.96).to_array()).collect()
        };
        world.insert(piece, Collider { shape: ColliderShape::Hull { points }, offset: [0.0; 3], ..surface.clone() });
        if own.lasts > 0.0 {
            world.insert(piece, Lifetime { seconds: own.lasts * chance.between(0.8, 1.2), elapsed: 0.0 });
        }
        if let Some(look) = &shown {
            let show =
                |world: &mut World, on: EntityId, look: MeshRenderer, colors: &[_], want: &dyn Fn(&Face) -> bool| {
                    world.insert(on, solid.mesh(middle, colors, want));
                    world.insert(on, look);
                };
            match own.inside {
                None => show(world, piece, look.clone(), &colors, &|_| true),
                Some([r, g, b]) => {
                    show(world, piece, look.clone(), &colors, &|f| !f.broken);
                    let core = world.spawn();
                    if let Some(l) = level {
                        world.insert(core, l);
                    }
                    world.insert(core, Transform::default());
                    world.insert(core, Parent { entity: piece });
                    let mut within = look.clone();
                    within.material =
                        velay_core::Material { base_color: [r, g, b, 1.0], roughness: 0.9, ..Default::default() };
                    show(world, core, within, &[], &|f| f.broken);
                    if own.lasts > 0.0 {
                        let life = world.get::<Lifetime>(piece).unwrap();
                        world.insert(core, life);
                    }
                }
            }
        }
        made += 1;
    }
    let by = hit.and_then(|h| h.other).and_then(|o| world.name(o).map(String::from));
    let force = hit.map_or(0.0, |h| h.force);
    emit(world, "broke", Some(e), json!({"pieces": made, "force": force, "at": from.to_array(), "by": by}));
    // It and all that hangs on it.
    let mut gone = vec![e];
    let mut i = 0;
    while i < gone.len() {
        let parents = world.view::<Parent>();
        let below = sorted(&parents);
        gone.extend(below.into_iter().filter(|c| parents.get(*c).unwrap().entity == gone[i]).collect::<Vec<_>>());
        drop(parents);
        i += 1;
        if i > 10_000 {
            break;
        }
    }
    for g in gone {
        world.despawn(g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pieces_make_up_the_whole() {
        let box_ = MeshData::from_primitive(&velay_core::Primitive::Cube { size: [2.0, 1.0, 0.5] });
        let points: Vec<Vec3> = box_.positions.iter().map(|p| Vec3::from_array(*p)).collect();
        let whole = Solid::hull(&points).unwrap();
        assert!((whole.measure().0 - 1.0).abs() < 1e-4);
        let mut chance = Chance::new(3, 1);
        let seeds: Vec<Vec3> = (0..30)
            .map(|_| Vec3::new(chance.between(-1.0, 1.0), chance.between(-0.5, 0.5), chance.between(-0.25, 0.25)))
            .collect();
        let parts = pieces(&whole, &seeds);
        assert_eq!(parts.len(), 30);
        let all: f32 = parts.iter().map(|p| p.measure().0).sum();
        assert!((all - 1.0).abs() < 2e-3, "{all}");
        for (p, s) in parts.iter().zip(&seeds) {
            for f in &p.faces {
                assert!((*s - f.ring[0]).dot(f.normal) < 1e-4, "each has its own seed in it: {s} {f:?}");
            }
            assert!(p.faces.iter().any(|f| f.broken));
            // Closed: every way round a face is met by the other way round its neighbour.
            let area = p.faces.iter().fold(Vec3::ZERO, |a, f| {
                (1..f.ring.len() - 1).fold(a, |a, k| a + (f.ring[k] - f.ring[0]).cross(f.ring[k + 1] - f.ring[0]))
            });
            assert!(area.length() < 1e-3, "{area}");
        }
    }
}
