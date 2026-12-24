//! Levels in a world ([`LevelInstance`]): part of a world kept in a file of its own, put in as
//! often as it is wanted, and there only while someone is near.

use crate::events::emit;
use crate::util::{active_camera, sorted};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use velay_core::{AssetRoot, Component, EntityId, Parent, Time, World, place_of};

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_open(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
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

    fn read(path: &Path) -> Result<Arc<Level>, String> {
        type Kept = BTreeMap<std::path::PathBuf, (Option<std::time::SystemTime>, Arc<Level>)>;
        static KEPT: Mutex<Kept> = Mutex::new(BTreeMap::new());
        let stamp = velay_assets::file_stamp(path);
        let lock = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((s, l)) = lock().get(path)
            && *s == stamp
        {
            return Ok(l.clone());
        }
        let bytes = velay_assets::read(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
        let level: Level = serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} is no level ({{\"entities\": [{{name, components}}]}}): {e}", path.display()))?;
        let level = Arc::new(level);
        lock().insert(path.to_path_buf(), (stamp, level.clone()));
        Ok(level)
    }

    /// Puts it into the world under `on`. Either all of it or, with the reason, nothing.
    fn enter(&self, world: &mut World, on: EntityId) -> Result<(), String> {
        let prefix = world.name(on).map_or_else(|| on.to_string(), String::from);
        let names: BTreeMap<&str, usize> =
            self.entities.iter().enumerate().filter_map(|(i, e)| Some((e.name.as_deref()?, i))).collect();
        let full = |n: &str| names.contains_key(n).then(|| format!("{prefix}/{n}"));
        let made: Vec<EntityId> = self.entities.iter().map(|_| world.spawn()).collect();
        let fill = |world: &mut World| -> Result<(), String> {
            for (own, &e) in self.entities.iter().zip(&made) {
                let called = own.name.clone().unwrap_or_else(|| e.to_string());
                if let Some(n) = &own.name {
                    world.set_name(e, full(n)).map_err(|e| format!("{called}: {e}"))?;
                }
                for (component, value) in &own.components {
                    let mut value = value.clone();
                    if let Some((_, field)) = HOLDING.iter().find(|(c, _)| c == component)
                        && let Some(n) = value.get(field).and_then(Value::as_str)
                    {
                        let i = n.strip_prefix('#').and_then(|i| i.parse().ok()).or_else(|| names.get(n).copied());
                        let other = i.and_then(|i| made.get(i));
                        let other = other
                            .ok_or_else(|| format!("{called}: {component} names {n:?}, which isn't in the level"))?;
                        value[field] = json!(other);
                    }
                    rename(component, &mut value, &full);
                    world.set_json(e, component, value).map_err(|e| format!("{called}: {e}"))?;
                }
                let up = match &own.parent {
                    None => on,
                    Some(p) => {
                        let i = p.as_u64().map(|i| i as usize).or_else(|| names.get(p.as_str()?).copied());
                        let up = i.and_then(|i| made.get(i)).copied().filter(|up| *up != e);
                        up.ok_or_else(|| format!("{called}: there is no {p} in the level to hang it on"))?
                    }
                };
                world.insert(e, Parent { entity: up });
                world.insert(e, FromLevel { instance: on });
                if !world.has::<velay_core::Transform>(e) {
                    world.insert(e, velay_core::Transform::default());
                }
            }
            Ok(())
        };
        fill(world).inspect_err(|_| {
            for e in &made {
                world.despawn(*e);
            }
        })
    }
}

/// How deep levels may lie in levels.
const DEEPEST: usize = 8;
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
            let stay =
                own.loaded && !own.level.is_empty() && (own.near <= 0.0 || away <= if here { far } else { own.near });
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
            if gently && off > 0.5 && come > 0 {
                break;
            }
            let Some(own) = world.get::<LevelInstance>(e) else { continue };
            let path = velay_assets::resolve(root.as_deref(), &own.level);
            let came = if depth(world, e) >= DEEPEST {
                Err(format!("levels lie in levels only {DEEPEST} deep"))
            } else if holds_itself(world, e, &own.level) {
                Err(format!("{} holds itself, in one of its own levels if not at once", own.level))
            } else {
                Level::read(&path).and_then(|l| l.enter(world, e))
            };
            match came {
                Ok(()) => {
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
    if !world.view::<LevelInstance>().is_empty() {
        come_and_go(world, eyes, 0, false);
    }
}

/// One square of a world cut up by [`cut_up`].
pub struct Cell {
    pub name: String,
    /// Its middle, on the ground plane.
    pub at: Vec3,
    pub level: Level,
}

/// Components that belong to the whole world, not to a place in it.
const EVERYWHERE: [&str; 15] = [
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
pub fn cut_up(world: &World, size: f32, keep: &BTreeSet<EntityId>) -> (Vec<Cell>, Vec<EntityId>) {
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
    let mut cells: BTreeMap<(i64, i64), Vec<EntityId>> = BTreeMap::new();
    for e in world.entities().filter(|e| top(*e) == *e && !stay.contains(e)) {
        let p = place_of(world, e).w_axis / size;
        cells.entry((p.x.floor() as i64, p.z.floor() as i64)).or_default().push(e);
    }
    let cells = cells
        .into_iter()
        .map(|((x, z), entities)| {
            let at = Vec3::new((x as f32 + 0.5) * size, 0.0, (z as f32 + 0.5) * size);
            Cell { name: format!("cell_{x}_{z}"), at, level: Level::of(world, &entities, at) }
        })
        .collect();
    (cells, stay.into_iter().collect())
}

/// The components of the instance that stands in for a [`Cell`] of `size` metres kept at `level`.
pub fn instance_of(cell: &Cell, level: &str, size: f32, near: f32) -> Map<String, Value> {
    let own = LevelInstance { level: level.into(), near, size: [size; 2], ..Default::default() };
    let mut out = Map::new();
    out.insert("Transform".into(), json!({"translation": cell.at.to_array()}));
    out.insert(LevelInstance::NAME.into(), serde_json::to_value(own).unwrap_or_default());
    out
}
