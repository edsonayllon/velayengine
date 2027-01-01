//! [`Vehicle`]: cars, carts and trucks, on wheels that spring and grip.

use crate::physics::{BodyKind, PhysicsState, RigidBody, settings, solid, with_state};
use crate::util::{gv, rv, sorted};
use glam::{Mat3, Quat, Vec3};
use rapier3d::control::{DynamicRayCastVehicleController, WheelTuning};
use rapier3d::prelude::{ColliderHandle, QueryFilter};
use serde::{Deserialize, Serialize};
use velay_core::{
    Component, EntityId, Input, MeshRenderer, MeshSource, Parent, Primitive, Time, Transform, World, place_of,
};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}

/// One wheel of a [`Vehicle`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Wheel {
    /// Where its middle is when the vehicle stands, in the entity's own space (its front is -z).
    pub at: [f32; 3],
    pub radius: f32,
    /// It turns with the steering.
    pub steers: bool,
    /// The engine turns it.
    pub driven: bool,
    /// The name of the entity that shows it, a child of the vehicle: it is turned and moved with the
    /// wheel. A `cylinder` mesh is laid on its side; any other should have its axle along x.
    pub shown: String,
    /// How far it has rolled, in radians. Written by the simulation, like all that follows.
    #[serde(skip_serializing_if = "is_zero")]
    pub rolled: f32,
    /// Metres its spring is pressed in, or let out below 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub pressed: f32,
    #[serde(skip_serializing_if = "is_false")]
    pub on_ground: bool,
    /// How fast it slides sideways over the ground, in metres a second: for smoke and screeching.
    #[serde(skip_serializing_if = "is_zero")]
    pub slide: f32,
}

impl Default for Wheel {
    fn default() -> Self {
        Wheel {
            at: [0.0; 3],
            radius: 0.35,
            steers: false,
            driven: true,
            shown: String::new(),
            rolled: 0.0,
            pressed: 0.0,
            on_ground: false,
            slide: 0.0,
        }
    }
}

/// Makes a dynamic `RigidBody` a vehicle. The body is the chassis: give it a `Collider` that leaves the
/// wheels free below, and a `mass` (a car 1200, a cart 200). Its front is -z. Drive it with `throttle`
/// and `turn`, let the person drive it with `player`, or have it follow a path with `along`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Vehicle {
    /// Its wheels. None is a car's four, at the corners of its mesh, the front two steering.
    pub wheels: Vec<Wheel>,
    /// -1 (backwards) to 1, how far the pedal is down.
    pub throttle: f32,
    /// -1 (left) to 1 (right), how far the steering wheel is over.
    pub turn: f32,
    /// 0 to 1.
    pub brake: f32,
    /// Take `throttle` and `turn` from the person's `move_y` and `move_x`, and `brake` from `jump`.
    pub player: bool,
    /// The name of an entity with a `Spline` or `Road` to drive along by itself, round and round if it
    /// is closed, at `pace`, slower in bends.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub along: String,
    /// Metres a second to go `along`.
    pub pace: f32,
    /// Metres right of the middle of the way it keeps `along` it; below 0, left.
    #[serde(skip_serializing_if = "is_zero")]
    pub beside: f32,
    /// Metres a second it reaches on the flat.
    pub top_speed: f32,
    /// How quickly it gathers speed, metres a second each second.
    pub power: f32,
    /// How quickly it stops, metres a second each second, as far as its wheels grip.
    pub brakes: f32,
    /// How far the wheels turn, in degrees. At speed they turn less.
    pub steer_deg: f32,
    /// How well its tyres hold: 1 a road car, 0.4 on ice, 2 a racing car.
    pub grip: f32,
    /// How far its springs give, in metres.
    pub travel: f32,
    /// How soft its springs are: 0 a go-kart, 0.5 a car, 1 a boat of a car.
    pub soft: f32,
    /// Metres a second forward; below 0, backward. Written by the simulation.
    #[serde(skip_serializing_if = "is_zero")]
    pub speed: f32,
    /// Where the front wheels are now, -1 to 1: they take a moment to follow `turn`. Written by the
    /// simulation.
    #[serde(skip_serializing_if = "is_zero")]
    pub turned: f32,
    /// Why it doesn't drive `along`, if something is wrong (no such entity). Written by the simulation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Default for Vehicle {
    fn default() -> Self {
        Vehicle {
            wheels: Vec::new(),
            throttle: 0.0,
            turn: 0.0,
            brake: 0.0,
            player: false,
            along: String::new(),
            pace: 10.0,
            beside: 0.0,
            top_speed: 30.0,
            power: 6.0,
            brakes: 9.0,
            steer_deg: 32.0,
            grip: 1.0,
            travel: 0.15,
            soft: 0.5,
            speed: 0.0,
            turned: 0.0,
            error: None,
        }
    }
}

impl Component for Vehicle {
    const NAME: &'static str = "Vehicle";
}

/// A car's four wheels, at the corners of the box round the entity's mesh.
fn usual(world: &World, e: EntityId) -> Vec<Wheel> {
    let mesh = world.get::<MeshRenderer>(e).map(|m| m.mesh);
    let (lo, hi) = match &mesh {
        Some(MeshSource::Primitive(p)) => velay_core::mesh::MeshData::from_primitive(p).bounds(),
        Some(MeshSource::Asset { asset }) => {
            let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
            velay_assets::load_mesh(&velay_assets::resolve(root.as_deref(), asset))
                .map_or((Vec3::new(-0.8, 0.0, -1.8), Vec3::new(0.8, 1.2, 1.8)), |m| m.bounds())
        }
        None => (Vec3::new(-0.8, 0.0, -1.8), Vec3::new(0.8, 1.2, 1.8)),
    };
    let size = hi - lo;
    // By how large it stands in the world; `roll` takes it by the height's scale again.
    let scale = place_of(world, e).to_scale_rotation_translation().0.abs().max(Vec3::splat(1e-4));
    let radius = (size.z * scale.z * 0.09).clamp(0.05, 0.6) / scale.y;
    [(-1.0, true), (1.0, true), (-1.0, false), (1.0, false)]
        .map(|(side, front)| Wheel {
            at: [
                (lo.x + hi.x) * 0.5 + side * size.x * 0.5,
                lo.y,
                (lo.z + hi.z) * 0.5 + size.z * if front { -0.32 } else { 0.32 },
            ],
            radius,
            steers: front,
            ..Default::default()
        })
        .to_vec()
}

/// What a driver who goes along `v.along` does now: the pedals and the wheel.
fn drive(world: &World, v: &Vehicle, at: Vec3, facing: Quat, going: f32) -> Option<(f32, f32, f32)> {
    let path = world.find(&v.along)?;
    let line = velay_core::spline::line_of(world, path)?;
    let place = place_of(world, path);
    let into = place.inverse();
    let (here, _) = line.nearest(into.transform_point3(at))?;
    let ahead = |far: f32| {
        let (p, d) = line.at(here + far)?;
        let right = d.cross(Vec3::Y).normalize_or_zero();
        Some((place.transform_point3(p + right * v.beside), place.transform_vector3(d)))
    };
    let own = |p: Vec3| facing.inverse() * (p - at);
    let look = (going.abs() * 0.7).clamp(4.0, 25.0);
    let to = own(ahead(look)?.0);
    let away = velay_core::exact::atan2(to.x, -to.z);
    // Slower where the way bends further on, and at the end of one that ends.
    let (_, now) = ahead(1.0)?;
    let (_, then) = ahead(look * 1.8)?;
    let bend = now.angle_between(then);
    // (As fast as its tyres hold it with a good half of their grip to spare.)
    let round = (look * 1.8 - 1.0) / bend.max(1e-3);
    let mut pace = v.pace.max(0.0).min((4.5 * v.grip.max(0.05) * round).sqrt());
    if !line.closed {
        let left = line.length() - here;
        pace = pace.min((2.0 * (left - 1.0).max(0.0) * v.brakes * 0.4).sqrt());
    }
    let more = pace - going;
    let throttle = (more * 0.5).clamp(0.0, 1.0);
    let brake = if more < -0.5 || pace < 0.2 { (-more * 0.3).clamp(0.2, 1.0) } else { 0.0 };
    let turn = away / v.steer_deg.to_radians().max(0.05) * 1.3;
    Some((throttle, turn.clamp(-1.0, 1.0), brake))
}

/// System: drives each [`Vehicle`], after the physics knows its body and before it steps.
pub fn vehicles(world: &mut World) {
    if world.view::<Vehicle>().is_empty() || !settings(world).enabled {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    with_state(world, |world, st| {
        let all = sorted(&world.view::<Vehicle>());
        for e in all {
            let mut v = world.get::<Vehicle>(e).unwrap();
            let before = v.clone();
            if world.get::<RigidBody>(e).is_none_or(|b| b.kind != BodyKind::Dynamic) {
                continue;
            }
            if v.wheels.is_empty() {
                v.wheels = usual(world, e);
            }
            if v.player {
                let input = crate::players::input_of(world, e, &input);
                v.throttle = input.axis("move_y");
                v.turn = input.axis("move_x");
                v.brake = input.held("jump") as u32 as f32;
            }
            roll(world, st, e, &mut v, dt);
            show(world, e, &v);
            if v != before {
                world.insert(e, v);
            }
        }
    });
}

fn roll(world: &World, st: &mut PhysicsState, e: EntityId, v: &mut Vehicle, dt: f32) {
    let Some(handle) = st.body_handle(e) else { return };
    let Some(body) = st.rapier.bodies.get(handle) else { return };
    let scale = place_of(world, e).to_scale_rotation_translation().0;
    let (at, facing) = (gv(body.position().translation), crate::util::gq(body.position().rotation));
    let mass = body.mass();
    let going = -(facing.inverse() * gv(body.linvel())).z;
    v.error = None;
    if !v.along.is_empty() {
        // With no way to follow it stops where it is.
        let now = drive(world, v, at, facing, going);
        (v.throttle, v.turn, v.brake) = now.unwrap_or((0.0, v.turn, 1.0));
        if now.is_none() {
            v.error = Some(match world.find(&v.along) {
                Some(_) => format!("\"{}\" has no Spline or Road to drive along", v.along),
                None => format!("no entity \"{}\" to drive along", v.along),
            });
        }
    }
    let throttle = if v.throttle.is_finite() { v.throttle.clamp(-1.0, 1.0) } else { 0.0 };
    let turn = if v.turn.is_finite() { v.turn.clamp(-1.0, 1.0) } else { 0.0 };
    // Hands take a third of a second from the middle to all the way over.
    v.turned += (turn - v.turned).clamp(-dt * 3.0, dt * 3.0);
    let top = v.top_speed.max(0.1);
    // At speed full lock would only throw it over.
    let lock = v.steer_deg.to_radians() / (1.0 + (going.abs() / 14.0).powi(2));

    let against = throttle * going < 0.0 && going.abs() > 0.5;
    let braking = if against { throttle.abs() } else { 0.0 }.max(v.brake.clamp(0.0, 1.0));
    let limit = if throttle < 0.0 { top * 0.3 } else { top };
    let pull =
        if braking > 0.0 { 0.0 } else { throttle * v.power.max(0.0) * (1.0 - (going.abs() / limit).min(1.0).powi(2)) };
    // Rolling, it slows by itself; let go at a standstill, it stays.
    let rest = if throttle == 0.0 { if going.abs() < 0.3 { 1.5 } else { 0.25 } } else { 0.0 };
    let stop = braking * v.brakes.max(0.0) + rest;

    let travel = v.travel.clamp(0.01, 2.0);
    let soft = v.soft.clamp(0.0, 1.0);
    // Its weight presses each spring in by a part of its travel; a softer one by more.
    let sag = travel * (0.15 + 0.5 * soft);
    let n = v.wheels.len() as f32;
    let gravity = gv(st.rapier.gravity).length();
    let stiffness = gravity / (n * sag);
    let critical = 2.0 * (stiffness * n).sqrt() / n;
    let tuning = WheelTuning {
        suspension_stiffness: stiffness,
        suspension_compression: critical * 0.35,
        suspension_damping: critical * 0.5,
        max_suspension_travel: travel,
        friction_slip: v.grip.max(0.0) * 1.1,
        max_suspension_force: mass * gravity.max(1.0) * 6.0,
        side_friction_stiffness: 1.0,
    };
    let mut c = DynamicRayCastVehicleController::new(handle);
    (c.index_up_axis, c.index_forward_axis) = (1, 2);
    let driven = v.wheels.iter().filter(|w| w.driven).count().max(1) as f32;
    // The wheel hangs from a point far enough above it that its spring never pushes it through.
    let length = travel + sag;
    for w in &v.wheels {
        let middle = Vec3::from_array(w.at) * scale + Vec3::Y * (length - sag);
        let radius = (w.radius * scale.y.abs()).max(0.01);
        let wheel = c.add_wheel(rv(middle), rv(Vec3::NEG_Y), rv(Vec3::X), length, radius, &tuning);
        wheel.steering = if w.steers { -v.turned * lock } else { 0.0 };
        wheel.engine_force = if w.driven { pull * mass / driven } else { 0.0 };
        wheel.brake = stop * mass * dt / n;
        wheel.rotation = w.rolled;
    }
    if (pull != 0.0 || v.turned != 0.0)
        && let Some(b) = st.rapier.bodies.get_mut(handle)
    {
        b.wake_up(true);
    }
    if st.rapier.bodies.get(handle).is_some_and(|b| b.is_sleeping()) {
        return;
    }
    let counts = |_: ColliderHandle, c: &rapier3d::prelude::Collider| solid(c);
    let filter = QueryFilter::new().exclude_rigid_body(handle).exclude_sensors().predicate(&counts);
    let rw = &mut st.rapier;
    let qp = rw.broad_phase.as_query_pipeline_mut(
        rw.narrow_phase.query_dispatcher(),
        &mut rw.bodies,
        &mut rw.colliders,
        filter,
    );
    c.update_vehicle(dt, qp);
    v.speed = going;
    let Some(body) = st.rapier.bodies.get(handle) else { return };
    for (w, now) in v.wheels.iter_mut().zip(c.wheels()) {
        let ray = now.raycast_info();
        w.on_ground = ray.is_in_contact;
        w.pressed = length - if ray.is_in_contact { ray.suspension_length } else { length } - sag;
        // (Kept small, so that it stays exact however far it goes.)
        w.rolled = now.rotation.rem_euclid(std::f32::consts::TAU);
        let sideways = gv(now.axle()).dot(gv(body.velocity_at_point(ray.contact_point_ws)));
        w.slide = if ray.is_in_contact { sideways } else { 0.0 };
    }
}

/// Puts the entities that show the wheels where the wheels are.
fn show(world: &mut World, e: EntityId, v: &Vehicle) {
    let lock = v.steer_deg.to_radians() / (1.0 + (v.speed.abs() / 14.0).powi(2));
    let scale = place_of(world, e).to_scale_rotation_translation().0;
    for w in v.wheels.iter().filter(|w| !w.shown.is_empty()) {
        let Some(shown) = world.find(&w.shown) else { continue };
        if world.get::<Parent>(shown).is_none_or(|p| p.entity != e) {
            continue;
        }
        let mut t = world.get::<Transform>(shown).unwrap_or_default();
        let up = w.pressed / if scale.y.abs() > 1e-6 { scale.y } else { 1.0 };
        t.translation = Vec3::from_array(w.at) + Vec3::Y * up;
        let steer = if w.steers { Quat::from_rotation_y(-v.turned * lock) } else { Quat::IDENTITY };
        let own = world.get::<MeshRenderer>(shown).map(|m| m.mesh);
        let side = match own {
            Some(MeshSource::Primitive(Primitive::Cylinder { .. })) => {
                Quat::from_mat3(&Mat3::from_cols(Vec3::NEG_Y, Vec3::X, Vec3::Z))
            }
            _ => Quat::IDENTITY,
        };
        t.rotation = steer * Quat::from_rotation_x(-w.rolled) * side;
        world.insert(shown, t);
    }
}
