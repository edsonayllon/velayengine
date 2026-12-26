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
use velay_core::{Component, EntityId, Parent, Time, Transform, World, exact, look_rotation};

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

/// How a [`Tween`] speeds up and slows down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    Linear,
    /// Starts slow.
    In,
    /// Ends slow (the default: things land softly).
    #[default]
    Out,
    /// Slow at both ends.
    InOut,
    /// Overshoots a little and settles (a card snapping into place).
    BackOut,
    /// Draws back first, then goes: a wind-up before a throw, a button gathering itself.
    BackIn,
    /// Draws back, goes, overshoots and settles.
    BackInOut,
    /// A gentler start and end than `in_out`, for things that sway.
    Sine,
    /// Leaps out and is almost there at once; the rest is a long glide (panels, camera moves).
    ExpoOut,
    /// Springs past and wobbles to rest (a sign on a spring, a collected star).
    ElasticOut,
    /// Drops and bounces to rest (a dropped ball, letters falling into a title).
    BounceOut,
}

impl Ease {
    /// Progress 0..1 → eased progress.
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::In => t * t * t,
            Ease::Out => 1.0 - (1.0 - t).powi(3),
            Ease::InOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Ease::BackOut => {
                let (c1, c3) = (1.70158, 2.70158);
                1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
            }
            Ease::BackIn => 1.0 - Ease::BackOut.apply(1.0 - t),
            Ease::BackInOut => {
                let half = |t: f32| {
                    let c = 1.70158 * 1.525;
                    t * t * ((c + 1.0) * t - c) * 0.5
                };
                if t < 0.5 { half(2.0 * t) } else { 1.0 - half(2.0 - 2.0 * t) }
            }
            Ease::Sine => 0.5 - 0.5 * exact::cos(std::f32::consts::PI * t),
            Ease::ExpoOut => {
                // (Shifted so that it starts at 0 and lands on 1 exactly.)
                (1.0 - exact::exp2(-10.0 * t)) / (1.0 - exact::exp2(-10.0))
            }
            Ease::ElasticOut => {
                if t == 0.0 || t == 1.0 {
                    return t;
                }
                1.0 + exact::exp2(-10.0 * t) * exact::sin((t * 10.0 - 0.75) * std::f32::consts::TAU / 3.0)
            }
            Ease::BounceOut => {
                let hop = |from: f32, floor: f32| 7.5625 * (t - from / 2.75).powi(2) + floor;
                match t * 2.75 {
                    x if x < 1.0 => hop(0.0, 0.0),
                    x if x < 2.0 => hop(1.5, 0.75),
                    x if x < 2.5 => hop(2.25, 0.9375),
                    _ => hop(2.625, 0.984375),
                }
            }
        }
    }
}

/// Where a [`Tween`] started, captured on its first tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct TweenStart {
    pub translation: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

/// Moves, turns and scales the entity to a target over time, eased, then stops: a card dealt to a
/// seat, a chip pushed to the pot, a panel sliding in. Leave a target out to keep that part.
/// Setting a new `Tween` (with `elapsed` 0) starts from wherever the entity is, so retargeting
/// mid-flight is smooth. Emits `event` (when set) once it lands.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Tween {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation: Option<[f32; 3]>,
    /// Quaternion `[x, y, z, w]`; turns the short way.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotation: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<[f32; 3]>,
    /// How long the move takes.
    pub seconds: f32,
    /// Waits this long before moving.
    pub delay: f32,
    pub ease: Ease,
    /// Lifts the path this many metres (local +Y) at its middle: a toss rather than a slide.
    pub arc: f32,
    /// The event emitted on landing ("" for none).
    pub event: String,
    /// Seconds since the tween was set (delay included).
    pub elapsed: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<TweenStart>,
    /// Landed.
    pub done: bool,
}
impl Component for Tween {
    const NAME: &'static str = "Tween";
}
impl Default for Tween {
    fn default() -> Self {
        Tween {
            translation: None,
            rotation: None,
            scale: None,
            seconds: 0.3,
            delay: 0.0,
            ease: Ease::Out,
            arc: 0.0,
            event: String::new(),
            elapsed: 0.0,
            start: None,
            done: false,
        }
    }
}

impl Tween {
    /// A move to `translation` over `seconds`.
    pub fn to(translation: Vec3, seconds: f32) -> Tween {
        Tween { translation: Some(translation.to_array()), seconds, ..Default::default() }
    }

    /// Where the tween puts a transform once it lands.
    pub fn end(&self, t: &Transform) -> Transform {
        let mut out = *t;
        if let Some(p) = self.translation {
            out.translation = Vec3::from_array(p);
        }
        if let Some(r) = self.rotation {
            out.rotation = Quat::from_array(r).normalize();
        }
        if let Some(s) = self.scale {
            out.scale = Vec3::from_array(s);
        }
        out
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

/// Plays a `Sprite` through frames of its sheet: a walk cycle, a spinning coin, an explosion.
/// Each tick it sets the entity's `Sprite.rect` to the frame that is due. Change `frames` (and
/// set `time` back to 0) to switch from one animation to another.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SpriteAnimation {
    /// The frames in order, each `[x, y, width, height]` in texels of the sprite's texture (as
    /// `Sprite.rect`): four 16-pixel frames in a row are `[0,0,16,16]`, `[16,0,16,16]`,
    /// `[32,0,16,16]`, `[48,0,16,16]`.
    pub frames: Vec<[f32; 4]>,
    /// Frames shown per second.
    pub fps: f32,
    /// Start again after the last frame (the default). Otherwise, once the last frame has been
    /// shown for its full time, it holds that frame, sets `playing` to false and emits a
    /// `sprite_animation_end` event (an explosion despawns itself on it).
    pub looping: bool,
    /// Whether it is running. Set it to false to hold the current frame.
    pub playing: bool,
    /// Seconds played so far (written by the sim; set it to 0 to start over).
    pub time: f32,
}
impl Component for SpriteAnimation {
    const NAME: &'static str = "SpriteAnimation";
}
impl Default for SpriteAnimation {
    fn default() -> Self {
        SpriteAnimation { frames: Vec::new(), fps: 10.0, looping: true, playing: true, time: 0.0 }
    }
}

// ----- systems -----

/// System: steps every playing `SpriteAnimation` and shows its frame on the entity's `Sprite`.
pub fn sprite_animations(world: &mut World) {
    let dt = dt(world);
    let mut shown: Vec<(EntityId, [f32; 4])> = Vec::new();
    let mut ended = Vec::new();
    {
        let mut anims = world.view_mut::<SpriteAnimation>();
        for e in sorted(&anims) {
            let a = anims.get_mut(e).unwrap();
            let n = a.frames.len();
            if n == 0 {
                continue;
            }
            // The frame for the time already played, then the clock moves on: a new animation
            // shows its first frame for a whole frame's time.
            let mut i = (a.time * a.fps.max(0.0) + 1e-4).floor() as usize;
            if a.looping {
                i %= n;
            } else if i >= n {
                // The last frame has had its whole time: hold it and say the animation is over.
                i = n - 1;
                if a.playing {
                    a.playing = false;
                    ended.push(e);
                }
            }
            shown.push((e, a.frames[i]));
            if a.playing {
                a.time += dt;
            }
        }
    }
    // Only frames that changed are written: a mutable view marks its storage changed.
    shown.retain(|(e, rect)| world.view::<velay_core::Sprite>().get(*e).is_some_and(|s| s.rect != *rect));
    if !shown.is_empty() {
        let mut sprites = world.view_mut::<velay_core::Sprite>();
        for (e, rect) in shown {
            if let Some(s) = sprites.get_mut(e) {
                s.rect = rect;
            }
        }
    }
    for e in ended {
        emit(world, "sprite_animation_end", Some(e), serde_json::Value::Null);
    }
}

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

/// System: `Spin`, `Bob`, `Waypoints` and `Tween` — motion that drives the Transform directly. Runs before
/// physics so kinematic bodies moved this way push dynamic ones in the same tick.
pub fn animate(world: &mut World) {
    let dt = dt(world);
    let elapsed = world.resource::<Time>().map(|t| t.elapsed).unwrap_or(0.0);
    let mut events = Vec::new();
    let mut landed: Vec<(EntityId, String)> = Vec::new();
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
            t.translation = Vec3::from_array(origin) + Vec3::from_array(b.amplitude) * exact::sin64(phase) as f32;
        }

        let mut paths = world.view_mut::<Waypoints>();
        for e in sorted(&paths) {
            let w = paths.get_mut(e).unwrap();
            let Some(t) = transforms.get_mut(e) else { continue };
            if let Some(ev) = walk_path(w, t, dt) {
                events.push((e, ev));
            }
        }

        let mut tweens = world.view_mut::<Tween>();
        for e in sorted(&tweens) {
            let tw = tweens.get_mut(e).unwrap();
            let Some(t) = transforms.get_mut(e) else { continue };
            if tw.done {
                continue;
            }
            let start = *tw.start.get_or_insert(TweenStart {
                translation: t.translation.to_array(),
                rotation: t.rotation.to_array(),
                scale: t.scale.to_array(),
            });
            tw.elapsed += dt;
            let raw = ((tw.elapsed - tw.delay) / tw.seconds.max(1e-4)).clamp(0.0, 1.0);
            if tw.elapsed < tw.delay {
                continue;
            }
            let k = tw.ease.apply(raw);
            let (p0, r0, s0) =
                (Vec3::from_array(start.translation), Quat::from_array(start.rotation), Vec3::from_array(start.scale));
            if let Some(p) = tw.translation {
                // The arc rides on linear progress so the lift peaks mid-flight whatever the ease.
                let lift = tw.arc * 4.0 * raw * (1.0 - raw);
                t.translation = p0.lerp(Vec3::from_array(p), k) + Vec3::Y * lift;
            }
            if let Some(r) = tw.rotation {
                t.rotation = r0.slerp(Quat::from_array(r).normalize(), k).normalize();
            }
            if let Some(s) = tw.scale {
                t.scale = s0.lerp(Vec3::from_array(s), k);
            }
            if raw >= 1.0 {
                *t = tw.end(t);
                tw.done = true;
                if !tw.event.is_empty() {
                    landed.push((e, tw.event.clone()));
                }
            }
        }
    }
    for (e, (kind, index)) in events {
        emit(world, kind, Some(e), json!({"index": index}));
    }
    for (e, kind) in landed {
        emit(world, kind, Some(e), serde_json::Value::Null);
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

#[cfg(test)]
mod tween_tests {
    use super::*;

    #[test]
    fn a_tween_lands_exactly_after_its_delay_and_says_so() {
        let mut w = World::new();
        crate::setup(&mut w);
        let e = w.spawn();
        w.insert(e, Transform::default());
        w.insert(
            e,
            Tween {
                translation: Some([1.0, 0.0, 0.0]),
                rotation: Some(Quat::from_rotation_y(1.0).to_array()),
                seconds: 0.5,
                delay: 0.25,
                arc: 0.2,
                event: "landed".into(),
                ..Default::default()
            },
        );
        let mut s = crate::schedule();
        for _ in 0..15 {
            s.step(&mut w);
        }
        assert_eq!(w.get::<Transform>(e).unwrap().translation, Vec3::ZERO, "still waiting out the delay");
        for _ in 0..20 {
            s.step(&mut w);
        }
        let mid = w.get::<Transform>(e).unwrap().translation;
        assert!(mid.x > 0.0 && mid.x < 1.0 && mid.y > 0.05, "in flight, arcing: {mid}");
        for _ in 0..20 {
            s.step(&mut w);
        }
        let t = w.get::<Transform>(e).unwrap();
        assert_eq!(t.translation, Vec3::X);
        assert!(t.rotation.abs_diff_eq(Quat::from_rotation_y(1.0), 1e-5));
        assert!(w.get::<Tween>(e).unwrap().done);
        let ev = w.resource::<crate::Events>().unwrap();
        assert_eq!(ev.since(0).filter(|e| e.kind == "landed").count(), 1, "one landing event");
    }
}
