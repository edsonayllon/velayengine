//! Small data-driven behaviours: attach a component, get motion or events, no Rust needed.
//!
//! All of them work on the entity's local `Transform` (so they compose with `Parent`), use only
//! the fixed tick `Time`, and keep any progress in the component itself, so a saved or branched
//! world resumes exactly where it was.

use crate::events::emit;
use crate::util::{find, smooth_factor, sorted, world_pose};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::json;
use velay_core::{Component, EntityId, Parent, Time, Transform, World, look_rotation};

fn dt(world: &World) -> f32 {
    world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0)
}

/// Rotates the entity continuously around a local axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Spin {
    /// Axis in the entity's local space (default up).
    pub axis: [f32; 3],
    /// Degrees per second; negative spins the other way.
    pub degrees_per_second: f32,
}
impl Component for Spin {
    const NAME: &'static str = "Spin";
}
impl Default for Spin {
    fn default() -> Self {
        Spin { axis: [0.0, 1.0, 0.0], degrees_per_second: 90.0 }
    }
}

/// Moves the entity back and forth along an offset in a sine wave (floating pickups, buoys).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Bob {
    /// Peak offset from the rest position, in local meters (default 0.25 m up).
    pub amplitude: [f32; 3],
    /// Cycles per second.
    pub frequency_hz: f32,
    /// Phase offset in cycles (0..1), to desynchronise several bobbing things.
    pub phase: f32,
    /// Rest position, captured from the Transform on the first tick. Clear it to re-capture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f32; 3]>,
}
impl Component for Bob {
    const NAME: &'static str = "Bob";
}
impl Default for Bob {
    fn default() -> Self {
        Bob { amplitude: [0.0, 0.25, 0.0], frequency_hz: 0.5, phase: 0.0, origin: None }
    }
}

/// Keeps the entity at an offset from another entity, optionally smoothed (pets, carried items,
/// a light that follows the player).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Follow {
    /// Name of the entity to follow.
    pub target: String,
    /// Offset from the target in meters.
    pub offset: [f32; 3],
    /// Rotate the offset with the target (stay "behind" it) instead of keeping it in world space.
    pub local_offset: bool,
    /// 0 snaps; higher values close the gap faster (roughly 1/seconds).
    pub smoothing: f32,
}
impl Component for Follow {
    const NAME: &'static str = "Follow";
}
impl Default for Follow {
    fn default() -> Self {
        Follow { target: String::new(), offset: [0.0, 2.0, 0.0], local_offset: false, smoothing: 0.0 }
    }
}

/// Turns the entity's -Z (its forward, as for cameras and lights) toward another entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LookAt {
    /// Name of the entity to look at.
    pub target: String,
    /// Point offset from the target's origin to look at (e.g. [0, 1.6, 0] for a head).
    pub offset: [f32; 3],
    /// Only turn around the vertical axis (turrets, NPC bodies).
    pub yaw_only: bool,
    /// 0 snaps; higher values turn faster.
    pub smoothing: f32,
}
impl Component for LookAt {
    const NAME: &'static str = "LookAt";
}
impl Default for LookAt {
    fn default() -> Self {
        LookAt { target: String::new(), offset: [0.0; 3], yaw_only: false, smoothing: 0.0 }
    }
}

/// Despawns the entity after a time (projectiles, effects). Emits an `expired` event first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Lifetime {
    /// Seconds to live.
    pub seconds: f32,
    /// Seconds lived so far (written by the sim).
    pub elapsed: f32,
}
impl Component for Lifetime {
    const NAME: &'static str = "Lifetime";
}
impl Default for Lifetime {
    fn default() -> Self {
        Lifetime { seconds: 5.0, elapsed: 0.0 }
    }
}

/// Emits an event after a delay, once or repeatedly (spawn waves, timed doors, countdowns).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Timer {
    /// Seconds until the event.
    pub seconds: f32,
    /// Fire every `seconds` instead of once.
    pub repeat: bool,
    /// Event kind to emit.
    pub event: String,
    /// Paused timers don't advance.
    pub paused: bool,
    /// Seconds since start or last fire (written by the sim).
    pub elapsed: f32,
    /// How many times it has fired (written by the sim).
    pub count: u32,
}
impl Component for Timer {
    const NAME: &'static str = "Timer";
}
impl Default for Timer {
    fn default() -> Self {
        Timer { seconds: 1.0, repeat: false, event: "timer".into(), paused: false, elapsed: 0.0, count: 0 }
    }
}

/// How a [`Waypoints`] path continues at its last point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PathMode {
    /// Go back to the first point and repeat.
    #[default]
    Loop,
    /// Walk the path backwards, then forwards again.
    Pingpong,
    /// Stop at the last point (emits `path_finished`).
    Once,
}

/// Moves the entity along a list of points at a constant speed (patrols, moving platforms; add a
/// kinematic `RigidBody` to make it carry and push things). Emits `waypoint_reached` events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Waypoints {
    /// Points in the parent's space (world space for unparented entities).
    pub points: Vec<[f32; 3]>,
    /// Meters per second.
    pub speed: f32,
    pub mode: PathMode,
    /// Seconds to pause at each point.
    pub wait_seconds: f32,
    /// Turn to face the direction of travel (yaw only).
    pub face_direction: bool,
    /// Index of the point being walked to (written by the sim).
    pub next: usize,
    /// +1 forwards, -1 backwards in pingpong mode (written by the sim).
    pub direction: i32,
    /// Remaining pause at the current point (written by the sim).
    pub waiting: f32,
    /// True once a `once` path has ended (written by the sim).
    pub finished: bool,
}
impl Component for Waypoints {
    const NAME: &'static str = "Waypoints";
}
impl Default for Waypoints {
    fn default() -> Self {
        Waypoints {
            points: Vec::new(),
            speed: 2.0,
            mode: PathMode::Loop,
            wait_seconds: 0.0,
            face_direction: false,
            next: 0,
            direction: 1,
            waiting: 0.0,
            finished: false,
        }
    }
}

// ----- systems -----

/// System: counts down `Timer`s and `Lifetime`s, emitting events and despawning expired entities.
pub fn timers(world: &mut World) {
    let dt = dt(world);
    let mut fired = Vec::new();
    let mut expired = Vec::new();
    {
        let mut timers = world.view_mut::<Timer>();
        for e in sorted(&timers) {
            let t = timers.get_mut(e).unwrap();
            if t.paused || (!t.repeat && t.count > 0) {
                continue;
            }
            t.elapsed += dt;
            let period = t.seconds.max(dt);
            // A repeating timer shorter than a tick still fires at most once per tick.
            if t.elapsed + 1e-6 >= period {
                t.elapsed = if t.repeat { (t.elapsed - period).min(period) } else { period };
                t.count += 1;
                fired.push((e, t.event.clone(), t.count));
            }
        }
        let mut lifetimes = world.view_mut::<Lifetime>();
        for e in sorted(&lifetimes) {
            let l = lifetimes.get_mut(e).unwrap();
            l.elapsed += dt;
            if l.elapsed + 1e-6 >= l.seconds {
                expired.push(e);
            }
        }
    }
    for (e, kind, count) in fired {
        emit(world, kind, Some(e), json!({"count": count}));
    }
    for e in expired {
        emit(world, "expired", Some(e), serde_json::Value::Null);
        world.despawn(e);
    }
}

/// System: `Spin`, `Bob` and `Waypoints` — motion that drives the Transform directly. Runs before
/// physics so kinematic bodies moved this way push dynamic ones in the same tick.
pub fn animate(world: &mut World) {
    let dt = dt(world);
    let elapsed = world.resource::<Time>().map(|t| t.elapsed).unwrap_or(0.0);
    let mut events = Vec::new();
    {
        let mut transforms = world.view_mut::<Transform>();
        let spins = world.view::<Spin>();
        for e in sorted(&spins) {
            let s = spins.get(e).unwrap();
            let Some(t) = transforms.get_mut(e) else { continue };
            let axis = Vec3::from_array(s.axis).normalize_or(Vec3::Y);
            t.rotation = (t.rotation * Quat::from_axis_angle(axis, s.degrees_per_second.to_radians() * dt)).normalize();
        }

        let mut bobs = world.view_mut::<Bob>();
        for e in sorted(&bobs) {
            let b = bobs.get_mut(e).unwrap();
            let Some(t) = transforms.get_mut(e) else { continue };
            let origin = *b.origin.get_or_insert(t.translation.to_array());
            // Evaluate from absolute time, not by accumulating deltas, so it never drifts.
            let phase = (elapsed * b.frequency_hz as f64 + b.phase as f64) * std::f64::consts::TAU;
            t.translation = Vec3::from_array(origin) + Vec3::from_array(b.amplitude) * phase.sin() as f32;
        }

        let mut paths = world.view_mut::<Waypoints>();
        for e in sorted(&paths) {
            let w = paths.get_mut(e).unwrap();
            let Some(t) = transforms.get_mut(e) else { continue };
            if let Some(ev) = walk_path(w, t, dt) {
                events.push((e, ev));
            }
        }
    }
    for (e, (kind, index)) in events {
        emit(world, kind, Some(e), json!({"index": index}));
    }
}

/// Advances one `Waypoints` by `dt`, carrying leftover distance past each point so speed stays
/// exact. Returns the last event of the tick, if any.
fn walk_path(w: &mut Waypoints, t: &mut Transform, dt: f32) -> Option<(&'static str, usize)> {
    let n = w.points.len();
    if n == 0 || w.finished {
        return None;
    }
    if w.direction == 0 {
        w.direction = 1;
    }
    w.next = w.next.min(n - 1);
    let mut event = None;
    let mut budget = dt;
    // Bounded: each iteration either reaches a point or spends the whole budget.
    for _ in 0..(n * 2 + 2) {
        if w.waiting > 0.0 {
            let used = w.waiting.min(budget);
            w.waiting -= used;
            budget -= used;
        }
        if budget <= 0.0 {
            break;
        }
        let target = Vec3::from_array(w.points[w.next]);
        let to = target - t.translation;
        let dist = to.length();
        let step = w.speed.max(0.0) * budget;
        if w.face_direction && dist > 1e-4 {
            let flat = Vec3::new(to.x, 0.0, to.z);
            if flat.length_squared() > 1e-8 {
                t.rotation = look_rotation(flat, Vec3::Y);
            }
        }
        if step < dist {
            t.translation += to / dist * step;
            break;
        }
        t.translation = target;
        budget -= if w.speed > 0.0 { dist / w.speed } else { budget };
        let reached = w.next;
        event = Some(("waypoint_reached", reached));
        w.waiting = w.wait_seconds.max(0.0);
        match w.mode {
            PathMode::Loop => w.next = (w.next + 1) % n,
            PathMode::Pingpong => {
                if n == 1 {
                    break;
                }
                let next = w.next as i64 + w.direction as i64;
                if next < 0 || next >= n as i64 {
                    w.direction = -w.direction;
                }
                w.next = (w.next as i64 + w.direction as i64).clamp(0, n as i64 - 1) as usize;
            }
            PathMode::Once => {
                if w.next + 1 >= n {
                    w.finished = true;
                    return Some(("path_finished", reached));
                }
                w.next += 1;
            }
        }
        if w.speed <= 0.0 {
            break;
        }
    }
    event
}

/// System: `Follow` and `LookAt`. Runs after physics so it tracks where targets ended up.
pub fn follow(world: &mut World) {
    let dt = dt(world);
    let follows: Vec<(EntityId, Follow)> = {
        let f = world.view::<Follow>();
        sorted(&f).into_iter().map(|e| (e, f.get(e).unwrap().clone())).collect()
    };
    for (e, f) in follows {
        let Some(target) = find(world, &f.target) else { continue };
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let tp = world_pose(&transforms, &parents, target);
        let offset = Vec3::from_array(f.offset);
        let goal = tp.translation + if f.local_offset { tp.rotation * offset } else { offset };
        let cur = world_pose(&transforms, &parents, e);
        let p = cur.translation.lerp(goal, smooth_factor(f.smoothing, dt));
        crate::util::set_world_tr(&mut transforms, &parents, e, p, cur.rotation);
    }

    let looks: Vec<(EntityId, LookAt)> = {
        let l = world.view::<LookAt>();
        sorted(&l).into_iter().map(|e| (e, l.get(e).unwrap().clone())).collect()
    };
    for (e, l) in looks {
        let Some(target) = find(world, &l.target) else { continue };
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let tp = world_pose(&transforms, &parents, target);
        let cur = world_pose(&transforms, &parents, e);
        let mut dir = tp.translation + Vec3::from_array(l.offset) - cur.translation;
        if l.yaw_only {
            dir.y = 0.0;
        }
        if dir.length_squared() < 1e-8 {
            continue;
        }
        let goal = look_rotation(dir, Vec3::Y);
        let r = cur.rotation.slerp(goal, smooth_factor(l.smoothing, dt)).normalize();
        crate::util::set_world_tr(&mut transforms, &parents, e, cur.translation, r);
    }
}
