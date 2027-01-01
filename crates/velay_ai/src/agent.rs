//! Characters that find their own way: [`NavAgent`] says who to walk to or where, and the sim
//! walks the entity there around walls and around each other.

use crate::avoid::{Mover, dodge};
use crate::nav::{NavMap, PathPoint, Profile, heading};
use crate::space::{Seen, Space, Through, Traveller};
use crate::{dt, find, place, put, sorted};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use velay_core::exact;
use velay_core::{Component, EntityId, World};
use velay_sim::{BodyKind, CharacterController, CharacterState, Collider, ColliderShape, RigidBody, emit};

/// Walks this entity to a `target` or a `goal` by the shortest way over the ground, around walls
/// and other walkers, turning to face where it goes. The ground is whatever is solid and stays
/// put (colliders without a moving body); there is nothing to bake.
///
/// With a `CharacterController` on the entity it moves by that, with gravity, steps and
/// collisions; the agent sets the controller's `disabled` (or the player's keys would move it
/// too) and its `external_velocity`. A dynamic `RigidBody` gets its velocity set. Anything else
/// is moved over the ground directly, which is cheapest for crowds.
///
/// With `through` `air` or `water` it flies or swims instead, up and down as well, around whatever is solid: a bird, a
/// drone, a fish. It is then a ball as wide as its `radius` about its own origin.
///
/// What it is doing is in `NavState`. Events: `nav_arrived`, `nav_blocked` (it is as near as can
/// be reached) and `nav_stuck`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NavAgent {
    /// `false` stops it where it is. (One that flies by a controller or a body falls.)
    pub enabled: bool,
    /// What it moves through: `ground` (the default) walks, `air` flies, `water` swims in any `WaterBody`.
    #[serde(skip_serializing_if = "is_ground")]
    pub through: Through,
    /// Name of an entity to walk to, wherever it goes. Wins over `goal`.
    pub target: String,
    /// A place to walk to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub goal: Option<[f32; 3]>,
    /// It stops this near, in metres of walking (at least at arm's length from a `target`).
    pub stop_distance: f32,
    /// Metres per second.
    pub speed: f32,
    /// How fast it gains and loses speed, in m/s².
    pub acceleration: f32,
    /// Degrees per second it can turn.
    pub turn_speed: f32,
    /// Name of an entity to keep facing while it moves or stands (strafing, aiming). Empty: the
    /// way it goes.
    pub face: String,
    /// Half its width in metres. It keeps this far from walls and takes no way too narrow.
    pub radius: f32,
    /// Its height in metres: it takes no way too low.
    pub height: f32,
    /// Tallest step it walks up.
    pub step_height: f32,
    /// Steepest slope it walks up.
    pub max_slope_deg: f32,
    /// Step around other agents and characters.
    pub avoid: bool,
    /// Who gives way: against a lower priority, this one hardly dodges.
    pub priority: f32,
}
fn is_ground(t: &Through) -> bool {
    *t == Through::Ground
}
impl Component for NavAgent {
    const NAME: &'static str = "NavAgent";
}
impl Default for NavAgent {
    fn default() -> Self {
        NavAgent {
            enabled: true,
            through: Through::Ground,
            target: String::new(),
            goal: None,
            stop_distance: 0.2,
            speed: 3.0,
            acceleration: 12.0,
            turn_speed: 540.0,
            face: String::new(),
            radius: 0.3,
            height: 1.8,
            step_height: 0.35,
            max_slope_deg: 45.0,
            avoid: true,
            priority: 1.0,
        }
    }
}

impl NavAgent {
    /// The mesh this walker uses.
    pub fn profile(&self) -> Profile {
        Profile::new(self.radius, self.height, self.step_height, self.max_slope_deg)
    }
}

/// What a [`NavAgent`] is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NavStatus {
    /// Nowhere to go.
    #[default]
    Idle,
    Moving,
    /// It is there.
    Arrived,
    /// It is as near as can be reached; no way leads there.
    Blocked,
}

/// Where a `Brain` sends its entity this tick, over the agent's own `target` and `goal`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NavOrder {
    /// Where to; none stands still.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<[f32; 3]>,
    /// The entity that stands there, if one does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<EntityId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<f32>,
    /// A place to face.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face: Option<[f32; 3]>,
}

/// A leap over a `NavLink` under way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Leap {
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// How long it takes, and how long it has taken.
    pub seconds: f32,
    pub elapsed: f32,
}

/// What a [`NavAgent`] is doing, written by the sim. Remove it to start the agent afresh.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NavState {
    pub status: NavStatus,
    /// The corners still to walk through, the last one being where it is going.
    pub path: Vec<PathPoint>,
    /// The path gets there (otherwise it ends as near as can be reached).
    pub complete: bool,
    /// Metres left to walk.
    pub remaining: f32,
    /// Its velocity over the ground, in m/s.
    pub velocity: [f32; 2],
    /// How fast it goes up, if it flies or swims.
    #[serde(skip_serializing_if = "is_zero")]
    pub rise: f32,
    /// Where the goal was when the path was found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planned: Option<[f32; 3]>,
    /// Seconds until it looks whether the way is still open.
    pub replan: f32,
    /// How often it has looked since the path was found.
    pub checks: u8,
    /// Metres left when it settled for standing near, others being in the way.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settled: Option<f32>,
    /// Seconds it has been getting nowhere.
    pub stuck: f32,
    /// Where it was last tick.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leap: Option<Leap>,
    /// The heading it turns to, in radians.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading: Option<f32>,
    /// What its `Brain` wants, while it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub order: Option<NavOrder>,
}
fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
impl Component for NavState {
    const NAME: &'static str = "NavState";
}

/// Seconds between looks at whether the next stretch is still open.
const RECHECK: f32 = 0.6;
/// How many of those a path lasts before it is found again from the start, in case the ground has
/// changed further along or something has opened up a shorter way.
const CHECKS: u8 = 6;
/// No walker goes faster than this, in m/s, whatever it is told.
const TOP_SPEED: f32 = 1000.0;
/// The most neighbours a walker minds at once, nearest first.
const NEIGHBOURS: usize = 10;
/// How far off it minds them, in metres.
const NOTICE: f32 = 4.0;

fn flat(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}

/// How an entity is moved.
#[derive(Clone, Copy, PartialEq)]
enum Legs {
    Character,
    Body,
    Free,
}

/// One agent this tick.
struct Walker {
    e: EntityId,
    agent: NavAgent,
    state: NavState,
    profile: Profile,
    at: Vec3,
    legs: Legs,
    /// The velocity it would like.
    want: Vec2,
    /// And up, if it flies or swims.
    rise: f32,
    top_speed: f32,
}

impl Walker {
    /// The height of its lowest point, and how tall it is.
    fn stands(&self) -> (f32, f32) {
        match self.agent.through {
            Through::Ground => (self.at.y, self.agent.height),
            _ => (self.at.y - self.agent.radius, self.agent.radius * 2.0),
        }
    }

    fn traveller(&self, world: &World) -> Traveller {
        let c = world.view::<Collider>();
        let (layers, collides_with) = c.get(self.e).map_or((1, u32::MAX), |c| (c.layers, c.collides_with));
        Traveller { through: self.agent.through, radius: self.agent.radius, layers, collides_with }
    }
}

/// System: finds ways and walks every [`NavAgent`]. Runs once the physics know this tick's
/// colliders, before characters move.
pub fn navigate(world: &mut World) {
    release(world);
    if world.view::<NavAgent>().is_empty() || velay_core::held_still(world) {
        return;
    }
    let dt = dt(world);
    let mut map = world.take_resource::<NavMap>().unwrap_or_default();
    map.update(world);
    let space = world.view::<NavAgent>().values().iter().any(|a| !is_ground(&a.through)).then(|| Space::new(world));
    let mut events: Vec<(EntityId, &'static str)> = Vec::new();

    let ids = sorted(&world.view::<NavAgent>());
    let mut walkers: Vec<Walker> = Vec::with_capacity(ids.len());
    for e in ids {
        let agent = world.get::<NavAgent>(e).unwrap();
        let state = world.get::<NavState>(e).unwrap_or_default();
        let legs = if world.has::<CharacterController>(e) {
            Legs::Character
        } else if world.get::<RigidBody>(e).is_some_and(|b| b.kind == BodyKind::Dynamic) {
            Legs::Body
        } else {
            Legs::Free
        };
        let mut profile = agent.profile();
        if let Some(c) = world.view::<Collider>().get(e) {
            profile = profile.on_layers(c.layers, c.collides_with);
        }
        let at = place(world, e).2;
        let mut w = Walker { e, agent, state, profile, at, legs, want: Vec2::ZERO, rise: 0.0, top_speed: 0.0 };
        let event = match &space {
            Some(space) if !is_ground(&w.agent.through) => {
                let seen = space.seen_by(world, w.traveller(world));
                seen.and_then(|seen| plan_through(world, &seen, &mut w, dt))
            }
            _ => plan(world, &mut map, &mut w, dt),
        };
        if let Some(event) = event {
            events.push((e, event));
        }
        walkers.push(w);
    }

    steer(world, &mut walkers, dt);

    for w in walkers {
        match &space {
            Some(space) if !is_ground(&w.agent.through) => go_through(world, space, w, dt),
            _ => go(world, &mut map, w, dt),
        }
    }
    world.insert_resource(map);
    for (e, kind) in events {
        let at = place(world, e).2;
        emit(world, kind, Some(e), json!({"at": at.to_array()}));
    }
}

/// Stops what an agent that was taken off its entity had set moving.
fn release(world: &mut World) {
    let left: Vec<EntityId> = {
        let (agents, states) = (world.view::<NavAgent>(), world.view::<NavState>());
        if states.len() == agents.len() && states.entities().iter().all(|&e| agents.contains(e)) {
            return;
        }
        sorted(&states).into_iter().filter(|&e| !agents.contains(e)).collect()
    };
    for e in left {
        world.remove::<NavState>(e);
        if let Some(mut c) = world.get::<CharacterController>(e) {
            c.external_velocity = [0.0; 3];
            world.insert(e, c);
        }
    }
}

/// Where a walker is going this tick, how near it must come and what it should face.
struct Aim {
    to: Option<Vec3>,
    within: f32,
    speed: f32,
    face: Option<Vec3>,
}

fn aim(world: &World, w: &Walker) -> Aim {
    let a = &w.agent;
    let beside = |e: EntityId| a.radius + girth(world, e) + 0.1;
    let mut out = Aim {
        to: None,
        within: a.stop_distance.max(0.0),
        speed: a.speed.max(0.0),
        face: find(world, &a.face).map(|e| place(world, e).2),
    };
    if !a.enabled {
        return out;
    }
    if let Some(o) = &w.state.order {
        out.to = o.to.map(Vec3::from_array);
        out.within = o.within.unwrap_or(out.within);
        out.speed = o.speed.unwrap_or(out.speed).max(0.0);
        out.face = o.face.map(Vec3::from_array).or(out.face);
        if let Some(e) = o.entity {
            out.within = out.within.max(beside(e));
        }
    } else if !a.target.is_empty() {
        if let Some(e) = find(world, &a.target).filter(|&e| e != w.e) {
            out.to = Some(place(world, e).2);
            out.within = out.within.max(beside(e));
        }
    } else {
        out.to = a.goal.map(Vec3::from_array);
    }
    out.to = out.to.filter(|v| v.is_finite());
    out.speed = if out.speed.is_finite() { out.speed.min(TOP_SPEED) } else { 0.0 };
    out
}

/// Half the width of whatever stands somewhere, as far as walkers beside it care.
fn girth(world: &World, e: EntityId) -> f32 {
    if let Some(a) = world.view::<NavAgent>().get(e) {
        return a.radius;
    }
    let shape = world.view::<Collider>().get(e).map(|c| c.shape.clone());
    match shape {
        Some(ColliderShape::Capsule { radius, .. } | ColliderShape::Cylinder { radius, .. }) => radius,
        Some(ColliderShape::Sphere { radius }) => radius,
        Some(ColliderShape::Box { half_extents: h }) => h[0].max(h[2]),
        _ if world.has::<CharacterController>(e) => 0.3,
        _ => 0.0,
    }
}

/// Looks after a walker's path and works out the velocity it wants.
fn plan(world: &World, map: &mut NavMap, w: &mut Walker, dt: f32) -> Option<&'static str> {
    let aim = aim(world, w);
    let s = &mut w.state;
    // How far it really came since last tick says whether it is getting anywhere.
    let moved = s.last.map_or(0.0, |l| flat(w.at - Vec3::from_array(l)).length() / dt);
    s.last = Some(w.at.to_array());
    s.heading =
        aim.face.map(|f| flat(f - w.at)).filter(|d| d.length_squared() > 1e-4).map(|d| exact::atan2(-d.x, -d.y));
    w.top_speed = aim.speed;

    if s.leap.is_some() {
        return None;
    }
    let Some(to) = aim.to else {
        s.status = NavStatus::Idle;
        s.path.clear();
        (s.remaining, s.stuck, s.replan, s.planned, s.settled) = (0.0, 0.0, 0.0, None, None);
        return None;
    };

    let was = s.status;
    let shift = s.planned.map_or(f32::MAX, |p| Vec3::from_array(p).distance(to));
    let away = flat(to - w.at).length();
    s.replan -= dt;
    // A goal that moves is worth a new look sooner the nearer it is; resting beside one that
    // hardly stirs isn't worth any.
    let resting = matches!(was, NavStatus::Arrived | NavStatus::Blocked);
    let loose = if resting { 0.3 } else { (away * 0.1).max(0.5) };
    let mut due = false;
    if s.replan <= 0.0 && (!resting || shift > 0.05 || was == NavStatus::Blocked) {
        s.checks = s.checks.saturating_add(1);
        // (Not all on one tick.)
        s.replan = RECHECK + (w.e.0 % 16) as f32 * 0.02;
        due = resting
            || s.checks >= CHECKS
            || !s.complete
            || s.path.first().is_none_or(|p| !p.leap && !map.clear(w.profile, w.at, Vec3::from_array(p.at)));
    }
    if s.planned.is_none() || shift > loose || due {
        let found = map.path(w.profile, w.at, to);
        s.planned = Some(to.to_array());
        if shift > loose {
            s.settled = None;
        }
        s.checks = 0;
        s.replan = RECHECK + (w.e.0 % 16) as f32 * 0.02;
        match found {
            Some(p) => (s.path, s.complete) = (p.points, p.complete),
            None => {
                s.path.clear();
                s.complete = false;
            }
        }
    } else if let [last] = s.path[..]
        && s.complete
        && !last.leap
        && shift > 0.0
        && map.clear(w.profile, w.at, to)
    {
        // On the last stretch it follows every small move.
        s.path[0].at = to.to_array();
    }

    // A corner is done with when the next is in the clear from here, or else when it stands on it.
    while s.path.len() > 1 && !s.path[0].leap {
        let d = flat(Vec3::from_array(s.path[0].at) - w.at).length();
        let next = s.path[1];
        let step = aim.speed * dt;
        if next.leap {
            if d < 0.12 + step {
                s.path.remove(0);
            }
            break;
        }
        let near = d < 0.02 + step;
        let cut = d < (w.agent.radius * 2.0).max(0.12 + step) && map.clear(w.profile, w.at, Vec3::from_array(next.at));
        if !near && !cut {
            break;
        }
        s.path.remove(0);
    }
    if let Some(p) = s.path.first().copied()
        && p.leap
    {
        s.leap = Some(leap(world, w.e, w.at, Vec3::from_array(p.at), aim.speed));
        s.path.remove(0);
        s.status = NavStatus::Moving;
        return None;
    }

    let mut from = w.at;
    let mut remaining = 0.0;
    for p in &s.path {
        let at = Vec3::from_array(p.at);
        remaining += flat(at - from).length();
        from = at;
    }
    s.remaining = remaining;
    let within = if s.complete { aim.within } else { 0.0 };
    // (Once there it stays put until the goal is clearly further off, or it would twitch.)
    let slack = if resting { (w.agent.radius * 2.0).max(0.3) } else { 0.05 };
    let settled = s.settled.is_some_and(|d| remaining <= d + 0.5);
    let there = remaining <= within + slack || s.path.is_empty() || settled;
    if there {
        s.status = if s.complete { NavStatus::Arrived } else { NavStatus::Blocked };
        s.stuck = 0.0;
        return (was != s.status).then_some(if s.complete { "nav_arrived" } else { "nav_blocked" });
    }
    let mut event = None;
    s.status = NavStatus::Moving;
    s.settled = None;
    let slow = (2.0 * w.agent.acceleration.max(0.1) * (remaining - within).max(0.0)).sqrt();
    let speed = aim.speed.min(slow.max(0.3));
    if aim.speed > 0.0 && moved < 0.2 * speed {
        s.stuck += dt;
    } else {
        s.stuck = (s.stuck - 2.0 * dt).max(0.0);
    }
    if s.stuck > 0.75 && remaining - within < 6.0 * w.agent.radius && beside(world, w.e, w.at, w.agent.radius) {
        // Others stand where it was going: near enough.
        s.status = NavStatus::Arrived;
        s.settled = Some(remaining);
        s.stuck = 0.0;
        return Some("nav_arrived");
    }
    if s.stuck > 2.0 {
        (s.stuck, s.planned) = (0.0, None);
        event = Some("nav_stuck");
    }
    let dir = flat(Vec3::from_array(s.path[0].at) - w.at).normalize_or_zero();
    // Two who meet head on both keep to the same side, a little, so neither waits for the other.
    w.want = (dir + Vec2::new(-dir.y, dir.x) * 0.02) * speed;
    event
}

/// Seconds before one that can't get where it is going looks again for a way: looking everywhere is dear.
const RESEEK: f32 = 2.0;

/// [`plan`], for one that flies or swims.
fn plan_through(world: &World, seen: &Seen, w: &mut Walker, dt: f32) -> Option<&'static str> {
    let aim = aim(world, w);
    let s = &mut w.state;
    let moved = s.last.map_or(0.0, |l| w.at.distance(Vec3::from_array(l)) / dt);
    s.last = Some(w.at.to_array());
    s.leap = None;
    s.heading =
        aim.face.map(|f| flat(f - w.at)).filter(|d| d.length_squared() > 1e-4).map(|d| exact::atan2(-d.x, -d.y));
    w.top_speed = aim.speed;
    let Some(to) = aim.to else {
        s.status = NavStatus::Idle;
        s.path.clear();
        (s.remaining, s.stuck, s.replan, s.planned, s.settled) = (0.0, 0.0, 0.0, None, None);
        return None;
    };

    let was = s.status;
    let shift = s.planned.map_or(f32::MAX, |p| Vec3::from_array(p).distance(to));
    let resting = matches!(was, NavStatus::Arrived | NavStatus::Blocked);
    let loose = if resting { 0.3 } else { (w.at.distance(to) * 0.1).max(0.5) };
    s.replan -= dt;
    let wait = (w.e.0 % 16) as f32 * 0.02;
    let mut due = false;
    if s.replan <= 0.0 && (!resting || shift > 0.05 || was == NavStatus::Blocked) {
        s.checks = s.checks.saturating_add(1);
        s.replan = RECHECK + wait;
        due = resting
            || s.checks >= CHECKS
            || !s.complete
            || s.path.first().is_none_or(|p| !seen.clear(w.at, Vec3::from_array(p.at)));
    }
    // (Where there was no way, a goal that stirs is not worth a search each tick.)
    let shut = !s.complete && s.planned.is_some() && s.replan > 0.0;
    if s.planned.is_none() || (shift > loose && !shut) || due {
        let found = seen.way(w.at, to);
        s.planned = Some(to.to_array());
        s.checks = 0;
        match found {
            Some(p) => (s.path, s.complete) = (p.points, p.complete),
            None => {
                s.path.clear();
                s.complete = false;
            }
        }
        s.replan = if s.complete { RECHECK } else { RESEEK } + wait;
    } else if s.path.len() == 1 && s.complete && shift > 0.0 && seen.clear(w.at, to) {
        s.path[0].at = to.to_array();
    }
    let step = aim.speed * dt;
    while s.path.len() > 1 {
        let d = w.at.distance(Vec3::from_array(s.path[0].at));
        let cut = d < (w.agent.radius * 2.0).max(0.12 + step) && seen.clear(w.at, Vec3::from_array(s.path[1].at));
        if d >= 0.02 + step && !cut {
            break;
        }
        s.path.remove(0);
    }

    let mut from = w.at;
    s.remaining = 0.0;
    for p in &s.path {
        let at = Vec3::from_array(p.at);
        s.remaining += at.distance(from);
        from = at;
    }
    let within = if s.complete { aim.within } else { 0.0 };
    let slack = if resting { (w.agent.radius * 2.0).max(0.3) } else { 0.05 };
    if s.path.is_empty() || s.remaining <= within + slack {
        s.status = if s.complete { NavStatus::Arrived } else { NavStatus::Blocked };
        s.stuck = 0.0;
        return (was != s.status).then_some(if s.complete { "nav_arrived" } else { "nav_blocked" });
    }
    s.status = NavStatus::Moving;
    let slow = (2.0 * w.agent.acceleration.max(0.1) * (s.remaining - within).max(0.0)).sqrt();
    let speed = aim.speed.min(slow.max(0.3));
    if aim.speed > 0.0 && moved < 0.2 * speed {
        s.stuck += dt;
    } else {
        s.stuck = (s.stuck - 2.0 * dt).max(0.0);
    }
    let mut event = None;
    if s.stuck > 2.0 {
        (s.stuck, s.planned) = (0.0, None);
        event = Some("nav_stuck");
    }
    let way = (Vec3::from_array(s.path[0].at) - w.at).normalize_or_zero();
    // (To one side a little, as on the ground, for those who meet head on.)
    w.want = (flat(way) + Vec2::new(-way.z, way.x) * 0.02) * speed;
    w.rise = way.y * speed;
    event
}

/// [`go`], for one that flies or swims.
fn go_through(world: &mut World, space: &Space, w: Walker, dt: f32) {
    let who = w.traveller(world);
    let Walker { e, agent, mut state, at, legs, want, rise, .. } = w;
    let pace = agent.acceleration.max(0.1) * dt;
    let rise = state.rise + (rise - state.rise).clamp(-pace, pace);
    let to = match space.seen_by(world, who) {
        Some(seen) if want != Vec2::ZERO || rise != 0.0 => seen.slide(at, at + Vec3::new(want.x, rise, want.y) * dt),
        _ => at,
    };
    let v = (to - at) / dt;
    let active = agent.enabled || state.status != NavStatus::Idle || state.velocity != [0.0; 2] || state.rise != 0.0;
    state.velocity = flat(v).to_array();
    state.rise = if v.y.abs() > 1e-4 { v.y } else { 0.0 };
    if state.heading.is_none() && flat(v).length() > 0.2 && state.status == NavStatus::Moving {
        state.heading = Some(exact::atan2(-v.x, -v.z));
    }
    match legs {
        // (Gravity is the controller's own: as much as it takes this tick is given back.)
        Legs::Character if active => {
            let mut c = world.get::<CharacterController>(e).unwrap();
            let mut s = world.get::<CharacterState>(e).unwrap_or_default();
            if agent.enabled {
                s.vertical_speed = v.y + c.gravity * dt;
                world.insert(e, s);
            }
            c.disabled = true;
            c.external_velocity = [v.x, 0.0, v.z];
            world.insert(e, c);
        }
        Legs::Body if active => {
            let falls = world.view::<velay_sim::PhysicsSettings>().values().first().map_or(-9.81, |s| s.gravity[1]);
            let falls = falls * world.view::<RigidBody>().get(e).map_or(1.0, |b| b.gravity_scale);
            push(world, e, flat(v), agent.enabled.then_some(v.y - falls * dt));
        }
        Legs::Free if active && to != at => put(world, e, to, None),
        _ => {}
    }
    if world.view::<NavState>().get(e) != Some(&state) {
        world.insert(e, state);
    }
}

/// Whether someone else stands right next to a walker.
fn beside(world: &World, me: EntityId, at: Vec3, radius: f32) -> bool {
    let (agents, characters) = (world.view::<NavAgent>(), world.view::<CharacterController>());
    let mut all = agents.entities().iter().chain(characters.entities());
    all.any(|&e| e != me && place(world, e).2.distance(at) < radius + girth(world, e) + 0.3)
}

/// A leap long and high enough to land where it should.
fn leap(world: &World, e: EntityId, from: Vec3, to: Vec3, speed: f32) -> Leap {
    let g = gravity(world, e);
    let run = flat(to - from).length() / speed.max(3.0);
    let fall = if to.y < from.y { (2.0 * (from.y - to.y) / g).sqrt() + 0.1 } else { 0.0 };
    let rise = if to.y > from.y { 2.0 * (2.0 * (to.y - from.y + 0.2) / g).sqrt() } else { 0.0 };
    let seconds = run.max(fall).max(rise).clamp(0.3, 3.0);
    Leap { from: from.to_array(), to: to.to_array(), seconds, elapsed: 0.0 }
}

fn gravity(world: &World, e: EntityId) -> f32 {
    world.view::<CharacterController>().get(e).map_or(20.0, |c| c.gravity).max(1.0)
}

/// Bends every walker's velocity around the others.
fn steer(world: &World, walkers: &mut [Walker], dt: f32) {
    struct Other {
        e: EntityId,
        mover: Mover,
        y: f32,
        height: f32,
        /// How little it gives way.
        weight: f32,
    }
    let mut others: Vec<Other> = walkers
        .iter()
        .filter(|w| w.state.leap.is_none())
        .map(|w| Other {
            e: w.e,
            mover: Mover { at: flat(w.at), velocity: Vec2::from_array(w.state.velocity), radius: w.agent.radius },
            y: w.stands().0,
            height: w.stands().1,
            weight: w.agent.priority.clamp(0.01, 100.0),
        })
        .collect();
    let (agents, states) = (world.view::<NavAgent>(), world.view::<CharacterState>());
    for e in sorted(&world.view::<CharacterController>()) {
        if agents.contains(e) {
            continue;
        }
        let v = states.get(e).map_or([0.0; 3], |s| s.velocity);
        let at = place(world, e).2;
        others.push(Other {
            e,
            mover: Mover { at: flat(at), velocity: Vec2::new(v[0], v[2]), radius: girth(world, e) },
            y: at.y,
            height: 1.8,
            // A player goes where the player likes; it is for the others to step aside.
            weight: f32::MAX,
        });
    }
    drop((agents, states));
    others.sort_by(|a, b| a.mover.at.x.total_cmp(&b.mover.at.x).then(a.e.cmp(&b.e)));

    for w in walkers.iter_mut().filter(|w| w.state.leap.is_none()) {
        let v = Vec2::from_array(w.state.velocity);
        let pace = w.agent.acceleration.max(0.1) * dt;
        let want = v + (w.want - v).clamp_length_max(pace);
        let me = Mover { at: flat(w.at), velocity: v, radius: w.agent.radius };
        let mut near: Vec<(f32, EntityId, Mover, f32)> = Vec::new();
        if w.agent.avoid && w.agent.enabled {
            let start = others.partition_point(|o| o.mover.at.x < me.at.x - NOTICE);
            for o in others[start..].iter().take_while(|o| o.mover.at.x <= me.at.x + NOTICE) {
                let d = o.mover.at.distance(me.at);
                let (foot, tall) = w.stands();
                let (lo, hi) = (o.y - tall, o.y + o.height);
                if o.e == w.e || d > NOTICE || foot < lo || foot > hi {
                    continue;
                }
                let own = w.agent.priority.clamp(0.01, 100.0);
                let share = if o.weight == f32::MAX { 1.0 } else { o.weight / (own + o.weight) };
                near.push((d, o.e, o.mover, share));
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.truncate(NEIGHBOURS);
        let near: Vec<(Mover, f32)> = near.into_iter().map(|(_, _, m, s)| (m, s)).collect();
        // Standing about, it still steps aside, at a walk.
        let max = w.top_speed.max(w.agent.speed * 0.5).max(want.length());
        let v = if near.is_empty() { want } else { dodge(&me, &near, want, max, dt) };
        w.want = if v.is_finite() { v } else { want };
    }
}

/// Moves a walker for this tick.
fn go(world: &mut World, map: &mut NavMap, w: Walker, dt: f32) {
    let Walker { e, agent, mut state, profile, at, legs, want, .. } = w;
    if let Some(mut l) = state.leap {
        let (from, to) = (Vec3::from_array(l.from), Vec3::from_array(l.to));
        let g = gravity(world, e);
        let rise = (to.y - from.y) / l.seconds + 0.5 * g * l.seconds;
        let over = flat(to - from) / l.seconds;
        let starting = l.elapsed == 0.0;
        l.elapsed += dt;
        let mut done = l.elapsed >= l.seconds;
        match legs {
            Legs::Character => {
                let mut c = world.get::<CharacterController>(e).unwrap();
                let mut s = world.get::<CharacterState>(e).unwrap_or_default();
                if starting {
                    s.vertical_speed = rise;
                    s.grounded = false;
                    world.insert(e, s);
                }
                // Until it lands; or gives up, if something is in the way.
                done = done && (s.grounded || l.elapsed > l.seconds + 1.0);
                let v = if l.elapsed <= l.seconds + dt { over } else { Vec2::ZERO };
                c.disabled = true;
                c.external_velocity = [v.x, 0.0, v.y];
                world.insert(e, c);
            }
            Legs::Body => {
                if starting {
                    let g = world.view::<velay_sim::PhysicsSettings>().values().first().map_or(9.81, |s| -s.gravity[1]);
                    let up = (to.y - from.y) / l.seconds + 0.5 * g * l.seconds;
                    push(world, e, over, Some(up));
                }
            }
            Legs::Free => {
                let t = l.elapsed.min(l.seconds);
                let y = from.y + rise * t - 0.5 * g * t * t;
                let p = from + Vec3::new(over.x, 0.0, over.y) * t;
                put(world, e, Vec3::new(p.x, y, p.z), None);
            }
        }
        state.velocity = over.to_array();
        if state.heading.is_none() && over != Vec2::ZERO {
            state.heading = Some(exact::atan2(-over.x, -over.y));
        }
        state.leap = if done { None } else { Some(l) };
        if done {
            state.replan = 0.0;
        }
        world.insert(e, state);
        return;
    }

    let step = Vec3::new(want.x, 0.0, want.y) * dt;
    let to = if step == Vec3::ZERO { at } else { map.slide(profile, at, at + step) };
    let v = flat(to - at) / dt;
    // Switched off, it comes to a stand, and is then left alone for whoever takes it over.
    let active = agent.enabled || state.status != NavStatus::Idle || state.velocity != [0.0; 2];
    state.velocity = v.to_array();
    if state.heading.is_none() && v.length() > 0.2 && state.status == NavStatus::Moving {
        state.heading = Some(exact::atan2(-v.x, -v.y));
    }
    match legs {
        Legs::Character => {
            let mut c = world.get::<CharacterController>(e).unwrap();
            let push = [v.x, 0.0, v.y];
            if active && (!c.disabled || c.external_velocity != push) {
                c.disabled = true;
                c.external_velocity = push;
                world.insert(e, c);
            }
        }
        Legs::Body => {
            if active && (state.status == NavStatus::Moving || !agent.enabled || v.length() > 0.01) {
                push(world, e, v, None);
            }
        }
        Legs::Free => {
            if active {
                let y = ground(world, e, to, &agent).unwrap_or(to.y);
                if to != at || (y - at.y).abs() > 1e-4 {
                    put(world, e, Vec3::new(to.x, y, to.z), None);
                }
            }
        }
    }
    if world.view::<NavState>().get(e) != Some(&state) {
        world.insert(e, state);
    }
}

/// Sets a dynamic body going. (Straight to the body: this tick's `Velocity` has been read already,
/// and the step writes it from the body.)
fn push(world: &mut World, e: EntityId, over: Vec2, up: Option<f32>) {
    let Some(physics) = world.resource_mut::<velay_sim::PhysicsState>() else { return };
    let Some(handle) = physics.body_handle(e) else { return };
    if let Some(b) = physics.rapier.bodies.get_mut(handle) {
        let up = up.unwrap_or(b.linvel().y);
        b.set_linvel(velay_sim::rapier3d::math::Vector::new(over.x, up, over.y), true);
    }
}

/// The height of the ground under a walker's feet: what stays put, not what it might push.
fn ground(world: &World, e: EntityId, at: Vec3, agent: &NavAgent) -> Option<f32> {
    use velay_sim::rapier3d::prelude::{Group, InteractionGroups, InteractionTestMode, QueryFilter, Ray};
    let physics = world.resource::<velay_sim::PhysicsState>()?;
    let mut filter = QueryFilter::only_fixed().exclude_sensors();
    if let Some(c) = world.view::<Collider>().get(e) {
        filter = filter.groups(InteractionGroups::new(
            Group::from_bits_retain(c.layers),
            Group::from_bits_retain(c.collides_with),
            InteractionTestMode::And,
        ));
    }
    // Its own collider, if it has one without a body, counts as something that stays put, and so
    // do its fellows'.
    let agents = world.view::<NavAgent>();
    let own = |_: velay_sim::rapier3d::prelude::ColliderHandle, c: &velay_sim::rapier3d::prelude::Collider| {
        !agents.contains(EntityId(c.user_data as u64))
    };
    let up = agent.step_height.max(0.05) + 0.05;
    let v = velay_sim::rapier3d::math::Vector::new;
    let ray = Ray::new(v(at.x, at.y + up, at.z), v(0.0, -1.0, 0.0));
    let (_, d) = physics.rapier.query_pipeline_with_filter(filter.predicate(&own)).cast_ray(&ray, up + 3.0, true)?;
    // It comes down no faster than a fall.
    Some((at.y + up - d).max(at.y - 0.2))
}

/// System: turns every agent toward its heading. Runs after characters have moved, since a
/// character's own move keeps the rotation it had when the tick began.
pub fn turn(world: &mut World) {
    if world.view::<NavAgent>().is_empty() || velay_core::held_still(world) {
        return;
    }
    let dt = dt(world);
    let turns: BTreeMap<EntityId, (Option<f32>, Option<f32>, f32)> = {
        let (agents, states) = (world.view::<NavAgent>(), world.view::<NavState>());
        states
            .iter()
            .filter_map(|(e, s)| {
                let a = agents.get(e).filter(|a| a.enabled)?;
                // One that flies or swims points its nose where it goes, but never straight up or down.
                let nose = (!is_ground(&a.through)).then(|| {
                    let along = Vec2::from_array(s.velocity).length();
                    exact::atan2(s.rise, along.max(0.3)).clamp(-1.0, 1.0)
                });
                (s.heading.is_some() || nose.is_some()).then_some((e, (s.heading, nose, a.turn_speed)))
            })
            .collect()
    };
    for (e, (to, nose, speed)) in turns {
        let (_, rotation, at) = place(world, e);
        let from = heading(rotation);
        let tau = std::f32::consts::TAU;
        let left = to.map_or(0.0, |to| (to - from + tau * 1.5).rem_euclid(tau) - tau * 0.5);
        let most = speed.max(0.0).to_radians() * dt;
        let f = rotation * Vec3::NEG_Z;
        let up = exact::atan2(f.y, flat(f).length());
        // (Gently: a small change of height is no dive.)
        let tip = nose.map_or(0.0, |n| ((n - up) * (dt * 6.0).min(1.0)).clamp(-most, most));
        if (left.abs() < 1e-4 && tip.abs() < 1e-4) || most == 0.0 {
            continue;
        }
        let turned = Quat::from_rotation_y(from + left.clamp(-most, most));
        let turned = if nose.is_some() { turned * Quat::from_rotation_x(up + tip) } else { turned };
        put(world, e, at, Some(turned));
    }
}
