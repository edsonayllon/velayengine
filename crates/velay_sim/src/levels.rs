//! Levels in a world ([`LevelInstance`]): part of a world kept in a file of its own, put in as
//! often as it is wanted, and there only while someone is near.

use crate::events::emit;
use crate::util::{active_camera, sorted};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Mutex;

mod ahead;
use velay_core::{AssetRoot, Component, EntityId, Parent, Scatter, Time, World, place_of};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_none(v: &u32) -> bool {
    *v == 0
}
fn is_open(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

/// Which layers of the world are on: the war that has come, the market of the day, what only an editor sees. A
/// `LevelInstance {layer}` is there only while its layer is on, and `level.partition {layers}` cuts a world so.
/// Put it on any entity, and patch `active` to turn one on or off; where there are several, one active in any is on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Layers {
    /// Their names.
    pub active: Vec<String>,
}

impl Component for Layers {
    const NAME: &'static str = "Layers";
}

/// On a [`LevelInstance`] whose level is coming in over several ticks: how far it is. Kept by the simulation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Arriving {
    pub level: String,
    /// Its entities, in the order of the file.
    pub made: Vec<EntityId>,
    /// How many of them have all that they are made of.
    pub done: u32,
}

impl Component for Arriving {
    const NAME: &'static str = "Arriving";
}

/// Puts what a level file holds into the world, under this entity: a house that stands in ten
/// places, a room that is only there while the player is close, the night's market that `loaded`
/// turns on and off as one. `level.save` makes such a file from entities of the world and
/// `level.partition` cuts a whole wide world into them.
///
/// Its entities are called `<this entity's name>/<their own name>` and are moved, turned and scaled
/// with it. They are there while the game runs; what happened to them is forgotten when they
/// go. A level may hold levels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct LevelInstance {
    /// The file, a project path: `assets/levels/house.json`.
    pub level: String,
    /// Whether it may be there at all. Turn it off and everything in it goes.
    pub loaded: bool,
    /// Come in when the camera or a `CharacterController` is this many metres near. 0 is always.
    #[serde(skip_serializing_if = "is_zero")]
    pub near: f32,
    /// Go again beyond this many metres; unset, a quarter further than `near`, so that someone at
    /// the edge doesn't make it come and go.
    #[serde(skip_serializing_if = "is_zero")]
    pub far: f32,
    /// How many metres along x and z it takes up, this entity in the middle: `near` and `far` are
    /// counted from its edge, and however high or low someone is over or under it.
    #[serde(skip_serializing_if = "is_open")]
    pub size: [f32; 2],
    /// The layer it belongs to: it is there only while that is on in a `Layers {active}`. Empty, always.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub layer: String,
    /// Bring in at most this many of its entities a tick, so that a large level doesn't hold up the one it comes
    /// in on: 20 to 100. What moves comes last. Someone closer than half of `near` gets the rest of it at
    /// once. 0 is all at once.
    #[serde(skip_serializing_if = "is_none")]
    pub a_tick: u32,
    /// Which file's entities are in the world now; empty, none. Kept by the simulation.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub shown: String,
    /// Why it isn't there though it should be. Kept by the simulation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Default for LevelInstance {
    fn default() -> Self {
        LevelInstance {
            level: String::new(),
            loaded: true,
            near: 0.0,
            far: 0.0,
            size: [0.0; 2],
            layer: String::new(),
            a_tick: 0,
            shown: String::new(),
            error: None,
        }
    }
}

impl Component for LevelInstance {
    const NAME: &'static str = "LevelInstance";
}

/// On every entity a [`LevelInstance`] brought in: which one did. Put there by the simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FromLevel {
    pub instance: EntityId,
}

impl Component for FromLevel {
    const NAME: &'static str = "FromLevel";
}

/// A level file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Level {
    pub entities: Vec<LevelEntity>,
    /// The entities of the world it was made of, in the same order ([`Level::of`]).
    #[serde(skip)]
    pub made_of: Vec<EntityId>,
}

/// One entity of a [`Level`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LevelEntity {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Which entity of the file it hangs on, by its name or its place in the list from 0. Unset,
    /// the instance.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<Value>,
    /// Its components, as in `world.apply_ops`.
    pub components: BTreeMap<String, Value>,
}

/// The fields by which a component names another entity. (`shown` is a vehicle's wheel; a
/// `LevelInstance`'s own is a file, which no entity is called.)
const NAMING: [&str; 9] = ["target", "spline", "along", "on", "of", "entity", "shown", "scatter", "surface_of"];

/// The same for those of one component alone: in others such a field is something else.
const NAMING_IN: [(&str, &[&str]); 3] = [
    ("NavAgent", &["face"]),
    ("Senses", &["notices"]),
    // (`memory` and `remember` hold values under names, and a value may be an entity's.)
    ("Brain", &["like", "to", "from", "around", "points", "face", "about", "despawn", "memory", "remember"]),
];

/// The components that hold another entity's id, not its name, and where. In a level it is a string:
/// the other's name, or `#` and its place in the list from 0.
const HOLDING: [(&str, &str); 2] = [("Mist", "space"), ("UiPin", "entity")];

/// The id of another entity a component's value holds.
pub fn id_in(component: &str, v: &Value) -> Option<EntityId> {
    let (_, field) = HOLDING.iter().find(|(c, _)| *c == component)?;
    v.get(field)?.as_u64().map(EntityId)
}

/// Changes every name of another entity in the value of `component` by `to`.
fn rename(component: &str, v: &mut Value, to: &dyn Fn(&str) -> Option<String>) {
    fn change(s: &mut String, to: &dyn Fn(&str) -> Option<String>) {
        if let Some(n) = to(s) {
            *s = n;
        }
    }
    fn walk(v: &mut Value, own: &[&str], to: &dyn Fn(&str) -> Option<String>) {
        match v {
            Value::Object(m) => {
                for (k, v) in m.iter_mut() {
                    let k = k.as_str();
                    if NAMING.contains(&k) || own.contains(&k) {
                        match v {
                            // (A brain's `check` says under which name to look: that is no entity.)
                            Value::String(s) if k != "memory" => change(s, to),
                            Value::Array(a) => a.iter_mut().filter_map(text).for_each(|s| change(s, to)),
                            Value::Object(m) if matches!(k, "memory" | "remember") => {
                                m.values_mut().filter_map(text).for_each(|s| change(s, to));
                            }
                            _ => {}
                        }
                    }
                    if !v.is_string() {
                        walk(v, own, to);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|v| walk(v, own, to)),
            _ => {}
        }
    }
    fn text(v: &mut Value) -> Option<&mut String> {
        if let Value::String(s) = v { Some(s) } else { None }
    }
    let own = NAMING_IN.iter().find(|(c, _)| *c == component).map_or(&[][..], |(_, k)| k);
    walk(v, own, to);
}

/// The names of other entities the value of `component` holds.
pub fn names_in(component: &str, v: &Value) -> BTreeSet<String> {
    let found = Mutex::new(BTreeSet::new());
    rename(component, &mut v.clone(), &|n| {
        found.lock().unwrap().insert(n.to_string());
        None
    });
    found.into_inner().unwrap()
}

impl Level {
    /// The level that `entities` of the world and all that hangs on them make, with `origin` as its
    /// own middle.
    pub fn of(world: &World, entities: &[EntityId], origin: Vec3) -> Level {
        let mut list: Vec<EntityId> = Vec::new();
        let mut next: Vec<EntityId> = entities.to_vec();
        let parents = world.view::<Parent>();
        // Those above come before those that hang on them.
        while !next.is_empty() {
            // (What a level brought into it comes with that level again.)
            next.retain(|e| !list.contains(e) && !world.has::<FromLevel>(*e));
            next.sort_unstable();
            next.dedup();
            list.extend(&next);
            let above: BTreeSet<EntityId> = next.drain(..).collect();
            next = sorted(&parents).into_iter().filter(|e| above.contains(&parents.get(*e).unwrap().entity)).collect();
        }
        let place: BTreeMap<EntityId, usize> = list.iter().enumerate().map(|(i, e)| (*e, i)).collect();
        let instances = world.view::<LevelInstance>();
        let entities = list
            .iter()
            .map(|&e| {
                let mut components = world.components_json(e);
                components.remove(Parent::NAME);
                components.remove(Arriving::NAME);
                for (c, field) in HOLDING {
                    let Some(v) = components.get_mut(c) else { continue };
                    if let Some(i) = id_in(c, v).and_then(|o| place.get(&o)) {
                        v[field] = json!(format!("#{i}"));
                    }
                }
                let up = parents.get(e).and_then(|p| place.get(&p.entity));
                if up.is_none() {
                    // It hung on nothing, or on something that stays: it is put down where it is.
                    let m = glam::Mat4::from_translation(-origin) * place_of(world, e);
                    let (scale, rotation, translation) = m.to_scale_rotation_translation();
                    let t = velay_core::Transform { translation, rotation, scale };
                    components.insert("Transform".into(), serde_json::to_value(t).unwrap_or_default());
                }
                if let Some(i) = instances.get(e) {
                    let clean = LevelInstance { shown: String::new(), error: None, ..i.clone() };
                    components.insert(LevelInstance::NAME.into(), serde_json::to_value(clean).unwrap_or_default());
                }
                LevelEntity { name: world.name(e).map(String::from), parent: up.map(|i| json!(i)), components }
            })
            .collect();
        Level { entities, made_of: list }
    }

    /// The entity of the file called or counted `p`, by its place in the list.
    fn place(&self, p: &Value) -> Option<usize> {
        let i = match p.as_str() {
            Some(n) => self.entities.iter().position(|e| e.name.as_deref() == Some(n)),
            None => p.as_u64().map(|i| i as usize),
        };
        i.filter(|i| *i < self.entities.len())
    }

    /// In which order its entities get what they are made of, and how many of them only stand there. Those that
    /// move of themselves come last, so that the floor is there before what would fall through it.
    fn order(&self) -> (Vec<usize>, usize) {
        let moves = |i: &usize| MOVERS.iter().any(|m| self.entities[*i].components.contains_key(*m));
        let (last, mut first): (Vec<usize>, Vec<usize>) = (0..self.entities.len()).partition(moves);
        let still = first.len();
        first.extend(last);
        (first, still)
    }

    /// Spawns its entities under `on`, each with its name, its place and what it hangs on and nothing else yet.
    /// Either all of them or, with the reason, none.
    fn begin(&self, world: &mut World, on: EntityId) -> Result<Vec<EntityId>, String> {
        let prefix = world.name(on).map_or_else(|| on.to_string(), String::from);
        let made: Vec<EntityId> = self.entities.iter().map(|_| world.spawn()).collect();
        let fill = |world: &mut World| -> Result<(), String> {
            for (own, &e) in self.entities.iter().zip(&made) {
                let called = own.name.clone().unwrap_or_else(|| e.to_string());
                if let Some(n) = &own.name {
                    world.set_name(e, Some(format!("{prefix}/{n}"))).map_err(|e| format!("{called}: {e}"))?;
                }
                let up = match &own.parent {
                    None => on,
                    Some(p) => {
                        let up = self.place(p).map(|i| made[i]).filter(|up| *up != e);
                        up.ok_or_else(|| format!("{called}: there is no {p} in the level to hang it on"))?
                    }
                };
                match own.components.get("Transform") {
                    Some(t) => world.set_json(e, "Transform", t.clone()).map_err(|e| format!("{called}: {e}"))?,
                    None => world.insert(e, velay_core::Transform::default()),
                }
                world.insert(e, Parent { entity: up });
                world.insert(e, FromLevel { instance: on });
            }
            Ok(())
        };
        fill(world).inspect_err(|_| {
            for e in &made {
                world.despawn(*e);
            }
        })?;
        Ok(made)
    }

    /// Gives the entities `which` of those [`Level::begin`] made the rest of their components.
    fn fill(&self, world: &mut World, on: EntityId, made: &[EntityId], which: &[usize]) -> Result<(), String> {
        let prefix = world.name(on).map_or_else(|| on.to_string(), String::from);
        let names: BTreeMap<&str, usize> =
            self.entities.iter().enumerate().filter_map(|(i, e)| Some((e.name.as_deref()?, i))).collect();
        let full = |n: &str| names.contains_key(n).then(|| format!("{prefix}/{n}"));
        for &i in which {
            let (own, e) = (&self.entities[i], made[i]);
            // (The game may have taken it out again already.)
            if !world.contains(e) {
                continue;
            }
            let called = own.name.clone().unwrap_or_else(|| e.to_string());
            for (component, value) in own.components.iter().filter(|(c, _)| *c != "Transform") {
                let mut value = value.clone();
                if let Some((_, field)) = HOLDING.iter().find(|(c, _)| c == component)
                    && let Some(n) = value.get(field).and_then(Value::as_str)
                {
                    let i = n.strip_prefix('#').and_then(|i| i.parse().ok()).or_else(|| names.get(n).copied());
                    let other = i.and_then(|i| made.get(i));
                    let other =
                        other.ok_or_else(|| format!("{called}: {component} names {n:?}, which isn't in the level"))?;
                    value[field] = json!(other);
                }
                rename(component, &mut value, &full);
                world.set_json(e, component, value).map_err(|e| format!("{called}: {e}"))?;
            }
        }
        Ok(())
    }
}

/// Components of what moves of itself, or acts.
const MOVERS: [&str; 7] =
    ["RigidBody", "SoftBody", "Vehicle", "CharacterController", "NavAgent", "Brain", "LevelInstance"];

/// Brings in as much of a level as this tick may: `true` once all of it is there. Where it fails nothing of it is
/// left.
fn bring(world: &mut World, e: EntityId, own: &LevelInstance, path: &Path, whole: bool) -> Result<bool, String> {
    let level = ahead::read(path)?;
    let (order, still) = level.order();
    let arriving = world.get::<Arriving>(e).filter(|a| a.level == own.level && a.made.len() == order.len());
    let Arriving { made, done, .. } = match arriving {
        Some(a) => a,
        None => {
            // (One of another level, or of a file that has changed since.)
            if world.has::<Arriving>(e) {
                leave(world, e);
            }
            Arriving { level: own.level.clone(), made: level.begin(world, e)?, done: 0 }
        }
    };
    let from = (done as usize).min(order.len());
    // All that moves comes together, once all that it stands on is there.
    let to =
        if whole || own.a_tick == 0 || from >= still { order.len() } else { (from + own.a_tick as usize).min(still) };
    level.fill(world, e, &made, &order[from..to]).inspect_err(|_| leave(world, e))?;
    if to < order.len() {
        world.insert(e, Arriving { level: own.level.clone(), made, done: to as u32 });
        return Ok(false);
    }
    world.remove::<Arriving>(e);
    Ok(true)
}

/// How deep levels may lie in levels.
const DEEPEST: usize = 8;
/// How much further than `near` a level's file is read, to be at hand.
const AHEAD: f32 = 1.75;
/// Ticks before a file that couldn't be read is tried again (on the web it may still be coming).
const AGAIN: u64 = 30;

/// Takes out what an instance brought in, and what that brought in.
fn leave(world: &mut World, instance: EntityId) {
    let mut gone = vec![instance];
    for _ in 0..=DEEPEST {
        let from = world.view::<FromLevel>();
        let next: Vec<EntityId> =
            sorted(&from).into_iter().filter(|e| gone.contains(&from.get(*e).unwrap().instance)).collect();
        drop(from);
        if next.is_empty() {
            break;
        }
        for e in &next {
            world.despawn(*e);
        }
        gone = next;
    }
}

/// How many levels an instance lies in.
fn depth(world: &World, mut e: EntityId) -> usize {
    (0..=DEEPEST)
        .take_while(|_| {
            let up = world.get::<FromLevel>(e).map(|f| f.instance);
            e = up.unwrap_or(e);
            up.is_some()
        })
        .count()
}

/// Whether `level` is one that instance `e` itself came with, which would bring it again without end.
fn holds_itself(world: &World, mut e: EntityId, level: &str) -> bool {
    for _ in 0..=DEEPEST {
        let Some(f) = world.get::<FromLevel>(e) else { break };
        e = f.instance;
        if world.get::<LevelInstance>(e).is_some_and(|i| i.level == level) {
            return true;
        }
    }
    false
}

/// How far the nearest of `eyes` is from the edge of what an instance takes up.
fn distance(world: &World, e: EntityId, own: &LevelInstance, eyes: &[Vec3]) -> f32 {
    let into = place_of(world, e);
    let (scale, turn, at) = into.to_scale_rotation_translation();
    let half = Vec2::from(own.size) * 0.5 * Vec2::new(scale.x.abs(), scale.z.abs());
    eyes.iter()
        .map(|p| {
            let p = turn.inverse() * (*p - at);
            // One that says what ground it takes up is a square of a map: up on a hill or looking down from a
            // tower, one is still there.
            let up = if own.size == [0.0; 2] { p.y } else { 0.0 };
            Vec3::new((p.x.abs() - half.x).max(0.0), up, (p.z.abs() - half.y).max(0.0)).length()
        })
        .fold(f32::INFINITY, f32::min)
}

/// Brings levels in and out for someone at `eyes`. With `gently`, one that is still well off waits
/// while another comes in, so that a wide world doesn't come in all at once.
fn come_and_go(world: &mut World, eyes: &[Vec3], tick: u64, gently: bool) {
    // What a removed instance brought goes with it.
    let orphans: BTreeSet<EntityId> = {
        let from = world.view::<FromLevel>();
        from.iter().map(|(_, f)| f.instance).filter(|i| !world.has::<LevelInstance>(*i)).collect()
    };
    for e in orphans {
        leave(world, e);
    }
    let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
    let mut come = 0;
    let mut shared: BTreeSet<EntityId> = BTreeSet::new();
    let layers: BTreeSet<String> = world.view::<Layers>().iter().flat_map(|(_, l)| l.active.clone()).collect();
    // Those someone may soon be near enough to.
    let mut soon: Vec<(f32, EntityId)> = Vec::new();
    let everywhere = eyes.is_empty() && !gently;
    for _ in 0..DEEPEST {
        let all = sorted(&world.view::<LevelInstance>());
        let mut wanted: Vec<(f32, EntityId)> = Vec::new();
        for e in all {
            // (It may have gone with one before it.)
            let Some(own) = world.get::<LevelInstance>(e) else { continue };
            let away = if own.near > 0.0 && !everywhere { distance(world, e, &own, eyes) } else { 0.0 };
            let far = if own.far > 0.0 { own.far.max(own.near) } else { own.near * 1.25 };
            let here = !own.shown.is_empty();
            let may = own.loaded && !own.level.is_empty() && (own.layer.is_empty() || layers.contains(&own.layer));
            let arriving = world.has::<Arriving>(e);
            let stay = may && (own.near <= 0.0 || away <= if here || arriving { far } else { own.near });
            if may && !stay && away <= own.near * AHEAD && gently {
                soon.push((away, e));
            }
            if arriving && !stay {
                leave(world, e);
                world.remove::<Arriving>(e);
            }
            if here && (!stay || own.shown != own.level) {
                leave(world, e);
                emit(world, "level_left", Some(e), json!({"level": own.shown}));
                world.insert(e, LevelInstance { shown: String::new(), error: None, ..own.clone() });
            } else if !stay && own.error.is_some() {
                world.insert(e, LevelInstance { error: None, ..own.clone() });
            }
            let waits = own.error.is_some() && gently && !(tick + e.0).is_multiple_of(AGAIN);
            if stay && own.shown != own.level && !waits {
                wanted.push((if own.near > 0.0 { away / own.near } else { 0.0 }, e));
            }
        }
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut any = false;
        for (off, e) in wanted {
            // (Its share of this tick is in.)
            if shared.contains(&e) {
                continue;
            }
            if gently && off > 0.5 && come > 0 && !world.has::<Arriving>(e) {
                continue;
            }
            let Some(own) = world.get::<LevelInstance>(e) else { continue };
            let path = velay_assets::resolve(root.as_deref(), &own.level);
            let came = if depth(world, e) >= DEEPEST {
                Err(format!("levels lie in levels only {DEEPEST} deep"))
            } else if holds_itself(world, e, &own.level) {
                Err(format!("{} holds itself, in one of its own levels if not at once", own.level))
            } else {
                // (A level is off by 0 where it is always there, which is no reason to hurry.)
                bring(world, e, &own, &path, !gently || own.near > 0.0 && off < 0.5)
            };
            if came.is_err() && world.has::<Arriving>(e) {
                leave(world, e);
                world.remove::<Arriving>(e);
            }
            match came {
                // One more that is coming, for this tick.
                Ok(false) => {
                    shared.insert(e);
                    come += 1;
                }
                Ok(true) => {
                    world.insert(e, LevelInstance { shown: own.level.clone(), error: None, ..own.clone() });
                    emit(world, "level_came", Some(e), json!({"level": own.level}));
                    (any, come) = (true, come + 1);
                }
                Err(why) if own.error.as_deref() != Some(&why) => {
                    log::warn!("level {:?}: {why}", own.level);
                    world.insert(e, LevelInstance { error: Some(why), ..own });
                }
                Err(_) => {}
            }
        }
        if !any {
            break;
        }
    }
    if gently {
        ahead::ask(world, root.as_deref(), soon);
    }
}

/// System: brings each [`LevelInstance`] in when it is wanted and takes it out when it isn't.
pub fn levels(world: &mut World) {
    if world.view::<LevelInstance>().is_empty() && world.view::<FromLevel>().is_empty() {
        return;
    }
    let mut eyes: Vec<Vec3> = sorted(&world.view::<crate::CharacterController>())
        .into_iter()
        .chain(active_camera(world))
        .map(|e| place_of(world, e).w_axis.truncate())
        .collect();
    if let Some(head) = world.resource::<velay_core::Input>().and_then(|i| i.head) {
        eyes.push(Vec3::from_array(head.position));
    }
    let tick = world.resource::<Time>().map_or(0, |t| t.tick);
    come_and_go(world, &eyes, tick, true);
}

/// Brings in at once every level someone at `eyes` would find there: for a picture of a world that
/// isn't running. With no `eyes` to be near to, every level that may be there at all.
pub fn bring_in_levels(world: &mut World, eyes: &[Vec3]) {
    velay_assets::read_heights_for_terrains();
    if !world.view::<LevelInstance>().is_empty() {
        come_and_go(world, eyes, 0, false);
    }
}

/// One square of a world cut up by [`cut_up`].
pub struct Cell {
    pub name: String,
    /// The layer all in it belongs to; empty, none.
    pub layer: String,
    /// Its middle, on the ground plane.
    pub at: Vec3,
    pub level: Level,
}

/// Components that belong to the whole world, not to a place in it.
const EVERYWHERE: [&str; 16] = [
    "Layers",
    "Camera",
    "CharacterController",
    "Environment",
    "TimeOfDay",
    "Weather",
    "Terrain",
    "Spline",
    "Road",
    "WaterBody",
    "Scatter",
    // (What a bake lit stays lit while its square is away, and can be baked again.)
    "LightProbes",
    "ReflectionProbe",
    "AudioListener",
    "AudioMix",
    "MusicScore",
];

/// Cuts the world into squares `size` metres to a side, each a level of what stands in it. What is
/// everywhere stays (cameras, the sun, the ground, the player, the interface), and so does whatever another entity
/// names, or is named in `keep`. Returns the squares and what stayed.
///
/// What carries one of `layers` among its `Tags` goes into a square of that layer's own, beside the one of what is
/// always there.
pub fn cut_up(world: &World, size: f32, keep: &BTreeSet<EntityId>, layers: &[String]) -> (Vec<Cell>, Vec<EntityId>) {
    let parents = world.view::<Parent>();
    let mut below: BTreeMap<EntityId, Vec<EntityId>> = BTreeMap::new();
    for e in sorted(&parents) {
        below.entry(parents.get(e).unwrap().entity).or_default().push(e);
    }
    // Who is named by whom, by the topmost entity of each.
    let top = |mut e: EntityId| {
        for _ in 0..64 {
            let Some(p) = parents.get(e).map(|p| p.entity).filter(|p| world.contains(*p) && *p != e) else { break };
            e = p;
        }
        e
    };
    let mut stay: BTreeSet<EntityId> = keep.iter().map(|e| top(*e)).collect();
    for e in world.entities() {
        let own = world.components_json(e);
        let sun = own.get("Light").is_some_and(|l| l["kind"] == "directional");
        // One that comes and goes by itself is a square already, or as good as one.
        let comes = own.get("LevelInstance").is_some_and(|l| l["near"].as_f64().unwrap_or(0.0) > 0.0);
        let screen = own.keys().any(|k| k.starts_with("Ui"));
        if sun
            || screen
            || comes
            || own.keys().any(|k| EVERYWHERE.contains(&k.as_str()))
            || !own.contains_key("Transform")
        {
            stay.insert(top(e));
        }
        let named = own.iter().flat_map(|(c, v)| names_in(c, v)).filter_map(|n| world.find(&n));
        let held = own.iter().filter_map(|(c, v)| id_in(c, v)).filter(|o| world.contains(*o));
        stay.extend(named.chain(held).map(top).filter(|o| *o != top(e)));
    }
    let layer_of = |e: EntityId| {
        let tags = world.get::<velay_core::Tags>(e);
        tags.and_then(|t| layers.iter().find(|l| t.0.contains(l)).cloned()).unwrap_or_default()
    };
    let mut cells: BTreeMap<(i64, i64, String), Vec<EntityId>> = BTreeMap::new();
    for e in world.entities().filter(|e| top(*e) == *e && !stay.contains(e)) {
        let p = place_of(world, e).w_axis / size;
        cells.entry((p.x.floor() as i64, p.z.floor() as i64, layer_of(e))).or_default().push(e);
    }
    let cells = cells
        .into_iter()
        .map(|((x, z, layer), entities)| {
            let at = Vec3::new((x as f32 + 0.5) * size, 0.0, (z as f32 + 0.5) * size);
            let plain: String = layer.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
            let name = if layer.is_empty() { format!("cell_{x}_{z}") } else { format!("cell_{x}_{z}_{plain}") };
            Cell { name, layer, at, level: Level::of(world, &entities, at) }
        })
        .collect();
    (cells, stay.into_iter().collect())
}

/// The components of the instance that stands in for a [`Cell`] of `size` metres kept at `level`.
pub fn instance_of(cell: &Cell, level: &str, size: f32, near: f32) -> Map<String, Value> {
    let own =
        LevelInstance { level: level.into(), near, size: [size; 2], layer: cell.layer.clone(), ..Default::default() };
    let mut out = Map::new();
    out.insert("Transform".into(), json!({"translation": cell.at.to_array()}));
    out.insert(LevelInstance::NAME.into(), serde_json::to_value(own).unwrap_or_default());
    out
}

/// The part of a [`Scatter`] that stands on one square of a land.
pub struct Part {
    pub square: usize,
    /// Its middle, from the square's.
    pub at: Vec3,
    pub scatter: Scatter,
}

/// Shares out what scatter `e` sets out over the land `terrain` among the land's `squares`, or `None` where it stands
/// on something else. What can't be shared out says why.
pub fn share_out(
    world: &World,
    e: EntityId,
    terrain: EntityId,
    squares: &[velay_core::land::Square],
) -> Result<Option<Vec<Part>>, String> {
    let Some(s) = world.get::<Scatter>(e) else { return Ok(None) };
    let along_road = || world.find(&s.along).is_some_and(|l| world.has::<velay_core::Road>(l));
    if s.flat || velay_core::terrain_named(world, &s.on) != Some(terrain) || along_road() {
        return Ok(None);
    }
    if !s.along.is_empty() {
        return Err(
            "it is set out along a line that is no road: make it flat, with the line at the ground's height".into()
        );
    }
    let m = place_of(world, terrain).inverse() * place_of(world, e);
    let (scale, turn, at) = m.to_scale_rotation_translation();
    if (scale - Vec3::ONE).abs().max_element() > 1e-3 || turn.angle_between(glam::Quat::IDENTITY) > 1e-3 {
        return Err("it is turned or scaled against the ground: give it the ground's own turn and size".into());
    }
    let half = Vec2::from(s.area).abs() * 0.5;
    let middle = Vec2::new(at.x, at.z);
    let over: Vec<(usize, Vec2, Vec2)> = (squares.iter().enumerate())
        .filter_map(|(i, q)| {
            let own = Vec2::from(q.terrain.size) * 0.5;
            let (lo, hi) = ((middle - half).max(q.middle - own), (middle + half).min(q.middle + own));
            (hi - lo).cmpgt(Vec2::splat(1e-3)).all().then_some((i, lo, hi))
        })
        .collect();
    if s.round && over.len() > 1 {
        return Err("it is round and lies over several squares of the ground: make it a rectangle, or smaller".into());
    }
    let whole = (4.0 * half.x * half.y).max(1e-6);
    // (Counted from the whole so far, so that the shares come to what there was.)
    let (mut so_far, mut given) = (0.0f64, 0u32);
    let parts = (over.into_iter())
        .map(|(i, lo, hi)| {
            let size = hi - lo;
            so_far += s.count as f64 * (size.x * size.y / whole) as f64;
            let count = (so_far.round() as u32).saturating_sub(given);
            given += count;
            let at = (lo + hi) * 0.5;
            let moved = at - middle;
            let keep_out = (s.keep_out.iter())
                .map(|k| [k[0] - moved.x, k[1] - moved.y, k[2]])
                .filter(|k| k[0].abs() < size.x * 0.5 + k[2] && k[1].abs() < size.y * 0.5 + k[2])
                .collect();
            let own = at - squares[i].middle;
            Part {
                square: i,
                at: Vec3::new(own.x, 0.0, own.y),
                scatter: Scatter {
                    area: size.to_array(),
                    count,
                    seed: if moved == Vec2::ZERO && size == half * 2.0 {
                        s.seed
                    } else {
                        s.seed.wrapping_mul(1009).wrapping_add(i as u32 + 1)
                    },
                    keep_out,
                    on: GROUND.into(),
                    ..s.clone()
                },
            }
        })
        .filter(|p| p.scatter.count > 0)
        .collect();
    Ok(Some(parts))
}

/// What the ground is called in the level of each square of a land.
pub const GROUND: &str = "ground";
