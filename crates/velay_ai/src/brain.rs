//! Behavior trees as data: a [`Brain`] holds a tree of [`Node`]s and the sim runs it, so an
//! agent writes and changes how a character behaves through ops, with nothing to compile.

use crate::agent::{NavAgent, NavOrder, NavState, NavStatus};
use crate::nav::{NavMap, heading};
use crate::senses::{Awareness, Senses, hear};
use crate::space::{Space, Through, Traveller};
use crate::{dt, find, place, sorted};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use velay_core::exact;
use velay_core::{Component, EntityId, Time, World};
use velay_sim::{Events, emit};

/// Decides what this entity does, by a behavior tree run every tick. Give it a `NavAgent` to
/// walk with and `Senses` to notice with.
///
/// A guard that chases, searches and goes back to its rounds:
/// ```json
/// {"tree": {"selector": [
///   {"named": {"name": "attack", "do": {"sequence": ["sees", {"near": {"to": "$target", "within": 1.6}},
///     {"cooldown": {"seconds": 1.2, "do": {"add": {"entity": "$target", "component": "Health", "field": "hp", "amount": -10}}}}]}}},
///   {"named": {"name": "chase", "do": {"sequence": ["sees", {"move_to": {"to": "$target", "within": 1.4, "speed": 4.5}}]}}},
///   {"named": {"name": "search", "do": {"sequence": ["knows", {"move_to": {"to": "$last_seen"}}, {"wait": {"seconds": 2}}]}}},
///   {"patrol": {"points": [[0, 0, 0], [8, 0, 0]], "wait": 1.5}}]}}
/// ```
///
/// Places are `[x, y, z]`, an entity's name, `$target`, `$last_seen`, `$noise`, `$home` (where it
/// was at first) or `$key` for something remembered. Entities are names, `$self`, `$target` or
/// `$key`. What it is doing is in `BrainState`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Brain {
    /// `false` stops it, and whatever it was doing.
    pub enabled: bool,
    pub tree: Node,
    /// Think like this entity: use its `Brain`'s tree instead. One tree then serves a whole
    /// squad, and a change to it reaches them all.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub like: String,
    /// What it remembers to begin with.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub memory: BTreeMap<String, Value>,
}
impl Component for Brain {
    const NAME: &'static str = "Brain";
}
impl Default for Brain {
    fn default() -> Self {
        Brain { enabled: true, tree: Node::Selector(Vec::new()), like: String::new(), memory: BTreeMap::new() }
    }
}

/// One step of a behavior tree. Each succeeds, fails or is still going.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Node {
    // ----- choosing -----
    /// One after another; fails when one fails. While a later one is still going, the plain
    /// conditions before it are checked again every tick, and it ends if one stops holding.
    Sequence(Vec<Node>),
    /// The first that doesn't fail. Those earlier in the list are tried again every tick, and
    /// take over from a later one that is still going.
    Selector(Vec<Node>),
    /// All at once, until all have succeeded or one fails.
    Parallel(Vec<Node>),
    /// All at once, until the first one ends; it ends the same way.
    Race(Vec<Node>),
    /// One of them, by chance.
    Random(Vec<Node>),
    // ----- around another -----
    /// Success for failure, and the other way round.
    Not(Box<Node>),
    /// Succeeds however it ends.
    Always(Box<Node>),
    Repeat(Repeat),
    Cooldown(Timed),
    /// Fails if it is still going after this many seconds.
    Limit(Timed),
    Named(Named),
    // ----- conditions -----
    /// Its target is in view, and it is sure of it.
    Sees,
    /// It has a target, in view or remembered.
    Knows,
    /// It heard something not long ago (`$noise` is where).
    Hears(Hears),
    Near(Near),
    Event(Heed),
    Check(Check),
    /// Succeeds this part of the time, 0 to 1. A roll holds for a second.
    Chance(f32),
    // ----- doing -----
    MoveTo(MoveTo),
    Flee(Flee),
    Wander(Wander),
    Patrol(Patrol),
    Circle(Circle),
    /// Turns to a place.
    Face(Place),
    Wait(Wait),
    /// Stands still.
    Stop,
    Emit(Emit),
    Set(SetComponent),
    Add(Add),
    /// Keeps values under names, for `$name` and `check` to use. A text that starts with `$` is
    /// looked up first: `{"post": "$last_seen"}`.
    Remember(BTreeMap<String, Value>),
    /// Forgets a name.
    Forget(String),
    /// Removes an entity from the world.
    Despawn(String),
}

/// `[x, y, z]`, or a name: see [`Brain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Place {
    At([f32; 3]),
    Of(String),
}

/// The fields of a node. Unknown ones are refused, so a slip is caught when it is written.
macro_rules! fields {
    ($(#[$m:meta])* $name:ident { $($(#[$f:meta])* $field:ident : $t:ty = $d:expr,)* }) => {
        $(#[$m])*
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
        #[serde(default, deny_unknown_fields)]
        pub struct $name { $($(#[$f])* pub $field: $t,)* }
        impl Default for $name {
            fn default() -> Self { $name { $($field: $d,)* } }
        }
    };
}

fn nothing() -> Box<Node> {
    Box::new(Node::Stop)
}
fn target() -> Place {
    Place::Of("$target".into())
}

fields! {
    /// Does it over and over; fails when it fails.
    Repeat {
        /// How many times; 0 goes on for ever.
        times: u32 = 0,
        r#do: Box<Node> = nothing(),
    }
}
fields! {
    /// A node and a time. As `cooldown`: once it has succeeded, fails for this many seconds.
    Timed {
        seconds: f32 = 1.0,
        r#do: Box<Node> = nothing(),
    }
}
fields! {
    /// Gives a branch a name, shown in `BrainState.doing`.
    Named {
        name: String = String::new(),
        r#do: Box<Node> = nothing(),
    }
}
fields! {
    /// It heard something within this many seconds.
    Hears { within_seconds: f32 = 3.0, }
}
fields! {
    /// A place is within this many metres.
    Near {
        to: Place = target(),
        within: f32 = 2.0,
    }
}
fields! {
    /// An event of this kind happened since the last tick.
    Heed {
        kind: String = String::new(),
        /// Only one about this entity (its subject, or its data's `other`). Empty: any.
        about: String = String::new(),
    }
}
fields! {
    /// Compares a component's field, or something remembered, with a value.
    Check {
        /// Whose; itself when empty.
        entity: String = String::new(),
        component: String = String::new(),
        /// Such as `hp`, or `translation.1` for an item of a list.
        field: String = String::new(),
        /// Compare what is remembered under this name instead.
        memory: String = String::new(),
        is: Cmp = Cmp::Eq,
        value: Value = Value::Bool(true),
    }
}
/// How `check` compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// There is such a value, whatever it is.
    Exists,
    Missing,
}
fields! {
    /// Walks to a place; succeeds there, and fails when no way leads there.
    MoveTo {
        to: Place = target(),
        /// Near enough, in metres (else the agent's `stop_distance`).
        within: Option<f32> = None,
        /// Metres per second (else the agent's own).
        speed: Option<f32> = None,
        /// Keep facing a place on the way.
        face: Option<Place> = None,
    }
}
fields! {
    /// Gets away from a place, until this far from it.
    Flee {
        from: Place = target(),
        distance: f32 = 12.0,
        speed: Option<f32> = None,
    }
}
fields! {
    /// Walks to somewhere by chance.
    Wander {
        /// At most this far from `around`.
        radius: f32 = 6.0,
        around: Place = Place::Of("$home".into()),
        speed: Option<f32> = None,
    }
}
fields! {
    /// Walks from place to place, round and round, and picks up where it left off.
    Patrol {
        points: Vec<Place> = Vec::new(),
        /// Seconds to stand at each.
        wait: f32 = 0.0,
        speed: Option<f32> = None,
    }
}
fields! {
    /// Moves around a place at a distance, facing it, for as long as it is let.
    Circle {
        around: Place = target(),
        distance: f32 = 3.0,
        clockwise: bool = false,
        speed: Option<f32> = None,
    }
}
fields! {
    /// Lets time pass: `seconds`, or anything from that to `up_to`.
    Wait {
        seconds: f32 = 1.0,
        up_to: f32 = 0.0,
    }
}
fields! {
    /// Sends an event, for the game, sounds and other brains.
    Emit {
        event: String = String::new(),
        /// Its data. `at` (where it is) and `other` (its target) are added when left out.
        data: Map<String, Value> = Map::new(),
    }
}
fields! {
    /// Changes fields of a component, as the `patch` op does.
    SetComponent {
        /// Whose; itself when empty.
        entity: String = String::new(),
        component: String = String::new(),
        value: Value = json!({}),
    }
}
fields! {
    /// Adds to a number in a component: damage, ammunition, a score.
    Add {
        /// Whose; itself when empty.
        entity: String = String::new(),
        component: String = String::new(),
        field: String = String::new(),
        amount: f64 = 1.0,
        min: Option<f64> = None,
        max: Option<f64> = None,
    }
}

/// How far a node that is still going has come.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Progress {
    /// Which child it is at, or how many times it has gone round.
    pub at: u32,
    /// Seconds.
    pub time: f32,
    /// Children that are done.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub done: Vec<u32>,
    /// Where it is going.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<[f32; 3]>,
}

/// An event a brain has yet to think about.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Heard {
    pub kind: String,
    pub entity: Option<EntityId>,
    pub other: Option<EntityId>,
}

/// What a [`Brain`] is doing and what it remembers, written by the sim. Remove it to start the
/// brain afresh; patch `memory` to tell it something.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct BrainState {
    /// The named branches and the steps at work, outermost first.
    pub doing: Vec<String>,
    /// What it remembers.
    pub memory: BTreeMap<String, Value>,
    /// Where it was at first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub home: Option<[f32; 3]>,
    /// Which tree the rest is about: when the tree changes, it starts from the top.
    pub tree: u64,
    /// Steps still going, by their place in the tree.
    pub going: BTreeMap<u32, Progress>,
    /// Seconds until a step may be taken again.
    pub cooling: BTreeMap<u32, f32>,
    /// What steps keep while they are not at work (a patrol's place, a roll).
    pub kept: BTreeMap<u32, u32>,
    /// Where its chances come from.
    pub seed: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub heard: Vec<Heard>,
}
impl Component for BrainState {
    const NAME: &'static str = "BrainState";
}

// ----- running -----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Yes,
    No,
    /// Still going.
    Going,
}

impl From<bool> for End {
    fn from(b: bool) -> End {
        if b { End::Yes } else { End::No }
    }
}

/// A tree made ready to run.
struct Tree {
    root: Node,
    /// How many nodes each one has under and including it, by its place counting from the root
    /// down and left to right.
    sizes: Vec<u32>,
    /// The kinds of events it waits for.
    heeds: Vec<String>,
    mark: u64,
}

impl Node {
    fn children(&self) -> &[Node] {
        match self {
            Node::Sequence(c) | Node::Selector(c) | Node::Parallel(c) | Node::Race(c) | Node::Random(c) => c,
            Node::Not(c) | Node::Always(c) => std::slice::from_ref(&**c),
            Node::Repeat(r) => std::slice::from_ref(&*r.r#do),
            Node::Cooldown(t) | Node::Limit(t) => std::slice::from_ref(&*t.r#do),
            Node::Named(n) => std::slice::from_ref(&*n.r#do),
            _ => &[],
        }
    }

    /// A question about how things stand, that can be asked again at any time.
    fn is_condition(&self) -> bool {
        match self {
            Node::Sees | Node::Knows | Node::Hears(_) | Node::Near(_) | Node::Check(_) => true,
            Node::Sequence(c) | Node::Selector(c) => !c.is_empty() && c.iter().all(Node::is_condition),
            Node::Not(c) => c.is_condition(),
            Node::Named(n) => n.r#do.is_condition(),
            _ => false,
        }
    }
}

impl Tree {
    fn new(root: &Node) -> Tree {
        fn walk(n: &Node, sizes: &mut Vec<u32>, heeds: &mut Vec<String>) {
            let i = sizes.len();
            sizes.push(1);
            if let Node::Event(h) = n
                && !heeds.contains(&h.kind)
            {
                heeds.push(h.kind.clone());
            }
            for c in n.children() {
                walk(c, sizes, heeds);
            }
            sizes[i] = (sizes.len() - i) as u32;
        }
        let (mut sizes, mut heeds) = (Vec::new(), Vec::new());
        walk(root, &mut sizes, &mut heeds);
        // (FNV-1a: the same on every machine, which the standard hasher doesn't promise. Kept to
        // 53 bits, so that a script reading it as a number gets it whole.)
        let text = serde_json::to_vec(root).unwrap_or_default();
        let mark = text.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3));
        Tree { root: root.clone(), sizes, heeds, mark: mark >> 11 }
    }
}

/// Trees made ready, by the entity whose `Brain` they are in and the stamp it had.
#[derive(Default)]
struct Trees(BTreeMap<EntityId, (u64, Arc<Tree>)>);

/// The tree an entity thinks by.
fn tree_of(world: &World, trees: &mut Trees, e: EntityId) -> Option<Arc<Tree>> {
    let brains = world.view::<Brain>();
    let own = brains.get(e)?;
    let from =
        if own.like.is_empty() { e } else { find(world, &own.like).filter(|&o| brains.contains(o)).unwrap_or(e) };
    let stamp = brains.stamp_of(from);
    if let Some((s, t)) = trees.0.get(&from)
        && *s == stamp
    {
        return Some(t.clone());
    }
    let t = Arc::new(Tree::new(&brains.get(from)?.tree));
    trees.0.insert(from, (stamp, t.clone()));
    Some(t)
}

/// System: runs every `Brain` for a tick.
pub fn think(world: &mut World) {
    if world.view::<Brain>().is_empty() {
        dismiss(world);
        return;
    }
    if velay_core::held_still(world) {
        return;
    }
    let dt = dt(world);
    let mut trees = world.take_resource::<Trees>().unwrap_or_default();
    if trees.0.len() > world.view::<Brain>().len() {
        let brains = world.view::<Brain>();
        trees.0.retain(|e, _| brains.contains(*e));
    }
    dismiss(world);
    let ids = sorted(&world.view::<Brain>());
    for e in ids {
        // (One brain may take another out of the world.)
        let Some(enabled) = world.view::<Brain>().get(e).map(|b| b.enabled) else { continue };
        if !enabled {
            continue;
        }
        let Some(tree) = tree_of(world, &mut trees, e) else { continue };
        let mut state = world.get::<BrainState>(e).unwrap_or_default();
        if state.home.is_none() {
            state.home = Some(place(world, e).2.to_array());
            state.seed = e.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 11;
            let first = world.view::<Brain>().get(e).map(|b| b.memory.clone()).unwrap_or_default();
            for (k, v) in first {
                state.memory.entry(k).or_insert(v);
            }
        }
        if state.tree != tree.mark {
            state.tree = tree.mark;
            state.going.clear();
            state.cooling.clear();
            state.kept.clear();
        }
        state.cooling.retain(|_, left| {
            *left -= dt;
            *left > 0.0
        });
        state.doing.clear();
        let before = std::mem::take(&mut state.going);
        let mut run = Run { world, e, dt, tree: &tree, before, state, order: NavOrder::default(), surveyed: false };
        run.node(0, &tree.root);
        let Run { mut state, order, .. } = run;
        state.heard.clear();
        if !world.contains(e) {
            continue;
        }
        world.insert(e, state);
        if world.has::<NavAgent>(e) {
            let mut nav = world.get::<NavState>(e).unwrap_or_default();
            if nav.order.as_ref() != Some(&order) {
                nav.order = Some(order);
                world.insert(e, nav);
            }
        }
    }
    world.insert_resource(trees);
}

/// Frees agents whose brain is gone or off from its last order.
fn dismiss(world: &mut World) {
    let left: Vec<EntityId> = {
        let (brains, states) = (world.view::<Brain>(), world.view::<NavState>());
        states
            .iter()
            .filter(|(e, s)| s.order.is_some() && brains.get(*e).is_none_or(|b| !b.enabled))
            .map(|(e, _)| e)
            .collect()
    };
    for e in left {
        if let Some(s) = world.view_mut::<NavState>().get_mut(e) {
            s.order = None;
        }
    }
}

/// System: hands this tick's events to the brains and ears that wait for them. Runs after
/// everything else, so none is missed, and they are thought about on the next tick.
pub fn listen(world: &mut World) {
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let events: Vec<velay_sim::Event> = match world.resource::<Events>() {
        Some(ev) => ev.events.iter().rev().take_while(|e| e.tick >= tick).cloned().collect(),
        None => return,
    };
    if events.is_empty() {
        return;
    }
    let noises: Vec<(Option<EntityId>, Vec3, f32)> = events
        .iter()
        .rev()
        .filter(|e| e.kind == "noise")
        .filter_map(|n| {
            let at = vec3(&n.data["at"]).or_else(|| n.entity.map(|e| place(world, e).2))?;
            Some((n.entity, at, n.data["radius"].as_f64().unwrap_or(10.0) as f32))
        })
        .collect();
    hear(world, &noises);
    if world.view::<Brain>().is_empty() {
        return;
    }
    let mut trees = world.take_resource::<Trees>().unwrap_or_default();
    let ids = sorted(&world.view::<Brain>());
    for e in ids {
        if world.view::<Brain>().get(e).is_none_or(|b| !b.enabled) {
            continue;
        }
        let Some(tree) = tree_of(world, &mut trees, e) else { continue };
        let new: Vec<Heard> = events
            .iter()
            .rev()
            .filter(|v| tree.heeds.contains(&v.kind))
            .map(|v| Heard {
                kind: v.kind.clone(),
                entity: v.entity,
                other: v.data["other_id"]
                    .as_u64()
                    .map(EntityId)
                    .or_else(|| v.data["other"].as_str().and_then(|n| find(world, n))),
            })
            .collect();
        if !new.is_empty() {
            let mut s = world.get::<BrainState>(e).unwrap_or_default();
            s.heard.extend(new);
            world.insert(e, s);
        }
    }
    world.insert_resource(trees);
}

fn vec3(v: &Value) -> Option<Vec3> {
    let a = v.as_array().filter(|a| a.len() == 3)?;
    let n = |i: usize| a[i].as_f64().map(|v| v as f32);
    Some(Vec3::new(n(0)?, n(1)?, n(2)?))
}

/// One brain's turn.
struct Run<'a> {
    world: &'a mut World,
    e: EntityId,
    dt: f32,
    tree: &'a Tree,
    /// Steps that were going last tick. One not reached this tick is over.
    before: BTreeMap<u32, Progress>,
    state: BrainState,
    order: NavOrder,
    /// The mesh is up to date with this tick.
    surveyed: bool,
}

impl Run<'_> {
    /// The places in the tree of a node's children.
    fn kids(&self, id: u32, n: usize) -> Vec<u32> {
        let mut at = id + 1;
        (0..n)
            .map(|_| {
                let me = at;
                at += self.tree.sizes[me as usize];
                me
            })
            .collect()
    }

    fn progress(&self, id: u32) -> Progress {
        self.before.get(&id).cloned().unwrap_or_default()
    }

    /// The step is still going; it carries on from `p` next tick.
    fn going(&mut self, id: u32, p: Progress) -> End {
        self.state.going.insert(id, p);
        End::Going
    }

    /// A number from 0 up to 1.
    fn chance(&mut self) -> f32 {
        // (SplitMix64, on a seed kept to 53 bits so that it survives being read as a number.)
        self.state.seed = (self.state.seed.wrapping_add(0x9e37_79b9_7f4a_7c15)) & ((1 << 53) - 1);
        let mut z = self.state.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u32 << 24) as f32
    }

    fn here(&self) -> Vec3 {
        place(self.world, self.e).2
    }

    fn knows(&self) -> Option<Awareness> {
        self.world.get::<Awareness>(self.e).filter(|_| self.world.has::<Senses>(self.e))
    }

    /// An entity as a tree names it.
    fn who(&self, name: &str) -> Option<EntityId> {
        match name {
            "" | "$self" => Some(self.e),
            "$target" => self.knows().filter(|a| a.spotted).and_then(|a| a.target),
            _ => match name.strip_prefix('$') {
                Some(key) => match self.state.memory.get(key)? {
                    Value::String(n) => find(self.world, n),
                    v => v.as_u64().map(EntityId).filter(|&e| self.world.contains(e)),
                },
                None => find(self.world, name),
            },
        }
    }

    /// Where a place is, and who stands there if it is someone. A target out of sight is where
    /// it was last seen: a brain knows no more than its eyes do.
    fn place(&self, p: &Place) -> Option<(Vec3, Option<EntityId>)> {
        let name = match p {
            Place::At(v) => return Some((Vec3::from_array(*v), None)),
            Place::Of(n) => n.as_str(),
        };
        match name {
            "$home" => self.state.home.map(|h| (Vec3::from_array(h), None)),
            "$noise" => self.knows()?.noise.map(|n| (Vec3::from_array(n), None)),
            "$last_seen" | "$target" => {
                let a = self.knows().filter(|a| a.spotted)?;
                Some((Vec3::from_array(a.at), a.target.filter(|_| a.visible && name == "$target")))
            }
            _ => {
                if let Some(v) = name.strip_prefix('$').and_then(|k| self.state.memory.get(k)).and_then(vec3) {
                    return Some((v, None));
                }
                let e = self.who(name)?;
                Some((place(self.world, e).2, Some(e)))
            }
        }
    }

    /// Asks about the space this agent flies or swims in. `None`: it walks.
    fn through<T>(&self, ask: impl FnOnce(&crate::space::Seen) -> T) -> Option<T> {
        let agent = self.world.get::<NavAgent>(self.e).filter(|a| a.through != Through::Ground)?;
        let (layers, collides_with) =
            self.world.view::<velay_sim::Collider>().get(self.e).map_or((1, u32::MAX), |c| (c.layers, c.collides_with));
        let who = Traveller { through: agent.through, radius: agent.radius, layers, collides_with };
        let space = Space::new(self.world);
        space.seen_by(self.world, who).map(|s| ask(&s))
    }

    /// Ground near a place that this agent can stand on; or room there, if it flies or swims.
    fn ground(&mut self, at: Vec3, reach: f32) -> Option<Vec3> {
        if let Some(room) = self.through(|s| s.nearest(at, reach)) {
            return room;
        }
        let profile = self.world.view::<NavAgent>().get(self.e)?.profile();
        let mut map = self.world.take_resource::<NavMap>().unwrap_or_default();
        if !self.surveyed {
            map.update(self.world);
            self.surveyed = true;
        }
        let out = map.nearest(profile, at, reach);
        self.world.insert_resource(map);
        out
    }

    /// Whether there is a way to a place no longer than `most` metres.
    fn way(&mut self, to: Vec3, most: f32) -> bool {
        let Some(profile) = self.world.view::<NavAgent>().get(self.e).map(|a| a.profile()) else { return false };
        let from = self.here();
        if let Some(way) = self.through(|s| s.way(from, to)) {
            return way.is_some_and(|w| w.complete && w.length <= most);
        }
        let mut map = self.world.take_resource::<NavMap>().unwrap_or_default();
        let ok = map.path(profile, from, to).is_some_and(|p| p.complete && p.length <= most);
        self.world.insert_resource(map);
        ok
    }

    /// Walks on toward a place. `first`: it has only now set out, so what the agent says is
    /// about somewhere else.
    fn walk(&mut self, to: (Vec3, Option<EntityId>), within: Option<f32>, speed: Option<f32>, first: bool) -> End {
        self.order.to = Some(to.0.to_array());
        self.order.entity = to.1;
        self.order.within = within;
        self.order.speed = speed;
        if first {
            return End::Going;
        }
        match self.world.view::<NavState>().get(self.e).map(|n| n.status) {
            Some(NavStatus::Arrived) => End::Yes,
            Some(NavStatus::Blocked) => End::No,
            _ => End::Going,
        }
    }

    /// There is nowhere to go. Looking costs several searches, so it fails for a while before it
    /// looks again.
    fn nowhere(&mut self, id: u32) -> End {
        self.state.cooling.insert(id, 0.5);
        End::No
    }

    fn halt(&mut self) {
        let face = self.order.face;
        self.order = NavOrder { face, ..Default::default() };
    }

    fn node(&mut self, id: u32, n: &Node) -> End {
        let depth = self.state.doing.len();
        let before = self.order.clone();
        let end = self.run(id, n);
        // What failed sends nobody anywhere: a step after it must not walk on its orders.
        if end == End::No {
            self.order = before;
        }
        // Only what is still going is being done.
        if end != End::Going {
            self.state.doing.truncate(depth);
        } else if n.children().is_empty() {
            let name = serde_json::to_value(n).ok().and_then(|v| match v {
                Value::String(s) => Some(s),
                Value::Object(o) => o.keys().next().cloned(),
                _ => None,
            });
            self.state.doing.extend(name);
        }
        end
    }

    fn run(&mut self, id: u32, n: &Node) -> End {
        let kids = self.kids(id, n.children().len());
        let mut p = self.progress(id);
        match n {
            Node::Sequence(c) => {
                for (i, child) in c.iter().enumerate() {
                    if i < p.at as usize && !child.is_condition() {
                        continue;
                    }
                    match self.node(kids[i], child) {
                        End::Yes => {}
                        End::No => return End::No,
                        End::Going => return self.going(id, Progress { at: i as u32, ..p }),
                    }
                }
                End::Yes
            }
            Node::Selector(c) => {
                for (i, child) in c.iter().enumerate() {
                    match self.node(kids[i], child) {
                        End::No => {}
                        End::Yes => return End::Yes,
                        End::Going => return self.going(id, p),
                    }
                }
                End::No
            }
            Node::Parallel(c) => {
                for (i, child) in c.iter().enumerate() {
                    if p.done.contains(&(i as u32)) {
                        continue;
                    }
                    match self.node(kids[i], child) {
                        End::Yes => p.done.push(i as u32),
                        End::No => return End::No,
                        End::Going => {}
                    }
                }
                if p.done.len() == c.len() { End::Yes } else { self.going(id, p) }
            }
            Node::Race(c) => {
                for (i, child) in c.iter().enumerate() {
                    let end = self.node(kids[i], child);
                    if end != End::Going {
                        return end;
                    }
                }
                if c.is_empty() { End::Yes } else { self.going(id, p) }
            }
            Node::Random(c) => {
                if c.is_empty() {
                    return End::No;
                }
                if p.at == 0 {
                    p.at = 1 + ((self.chance() * c.len() as f32) as u32).min(c.len() as u32 - 1);
                }
                let i = (p.at as usize - 1).min(c.len() - 1);
                match self.node(kids[i], &c[i]) {
                    End::Going => self.going(id, p),
                    end => end,
                }
            }
            Node::Not(c) => match self.node(kids[0], c) {
                End::Yes => End::No,
                End::No => End::Yes,
                End::Going => self.going(id, p),
            },
            Node::Always(c) => match self.node(kids[0], c) {
                End::Going => self.going(id, p),
                _ => End::Yes,
            },
            Node::Repeat(r) => match self.node(kids[0], &r.r#do) {
                End::No => End::No,
                End::Going => self.going(id, p),
                End::Yes => {
                    p.at = p.at.saturating_add(1);
                    // (Once a tick at most, so one that ends at once can't go round for ever.)
                    if r.times > 0 && p.at >= r.times { End::Yes } else { self.going(id, p) }
                }
            },
            Node::Cooldown(t) => {
                if self.state.cooling.contains_key(&id) {
                    return End::No;
                }
                match self.node(kids[0], &t.r#do) {
                    End::Going => self.going(id, p),
                    End::No => End::No,
                    End::Yes => {
                        self.state.cooling.insert(id, t.seconds);
                        End::Yes
                    }
                }
            }
            Node::Limit(t) => {
                p.time += self.dt;
                if p.time > t.seconds {
                    return End::No;
                }
                match self.node(kids[0], &t.r#do) {
                    End::Going => self.going(id, p),
                    end => end,
                }
            }
            Node::Named(named) => {
                self.state.doing.push(named.name.clone());
                match self.node(kids[0], &named.r#do) {
                    End::Going => self.going(id, p),
                    end => end,
                }
            }

            Node::Sees => self.knows().is_some_and(|a| a.spotted && a.visible).into(),
            Node::Knows => self.knows().is_some_and(|a| a.spotted).into(),
            Node::Hears(h) => self.knows().is_some_and(|a| a.noise.is_some() && a.quiet <= h.within_seconds).into(),
            Node::Near(near) => {
                let here = self.here();
                self.place(&near.to).is_some_and(|(at, _)| at.distance(here) <= near.within).into()
            }
            Node::Event(h) => {
                let about = if h.about.is_empty() { None } else { Some(self.who(&h.about)) };
                let fits = |v: &Heard| match about {
                    None => true,
                    Some(who) => who.is_some() && (v.entity == who || v.other == who),
                };
                self.state.heard.iter().any(|v| v.kind == h.kind && fits(v)).into()
            }
            Node::Check(c) => self.check(c).into(),
            Node::Chance(part) => {
                if !self.state.cooling.contains_key(&id) {
                    let yes = self.chance() < *part;
                    self.state.kept.insert(id, yes as u32);
                    self.state.cooling.insert(id, 1.0);
                }
                (self.state.kept.get(&id) == Some(&1)).into()
            }

            Node::MoveTo(m) => {
                let Some(to) = self.place(&m.to).filter(|_| self.world.has::<NavAgent>(self.e)) else {
                    return End::No;
                };
                if let Some(f) = &m.face {
                    self.order.face = self.place(f).map(|(v, _)| v.to_array());
                }
                let first = p.time == 0.0;
                p.time += self.dt;
                match self.walk(to, m.within, m.speed, first) {
                    End::Going => self.going(id, p),
                    end => {
                        self.halt();
                        end
                    }
                }
            }
            Node::Flee(f) => {
                let Some((from, _)) = self.place(&f.from) else { return End::No };
                let here = self.here();
                if here.distance(from) >= f.distance {
                    return End::Yes;
                }
                if self.state.cooling.contains_key(&id) {
                    return End::No;
                }
                // It thinks again about where to every so often, as whoever it is comes on.
                p.time += self.dt;
                let done = self.world.view::<NavState>().get(self.e).is_some_and(|n| n.status != NavStatus::Moving);
                if p.to.is_none() || p.time > 1.0 || (done && p.time > 0.2) {
                    p.time = 0.0;
                    match self.refuge(here, from) {
                        Some(to) => p.to = Some(to.to_array()),
                        None => return self.nowhere(id),
                    }
                }
                let to = Vec3::from_array(p.to.unwrap());
                self.walk((to, None), None, f.speed, true);
                self.going(id, p)
            }
            Node::Wander(w) => {
                let first = p.to.is_none();
                if first {
                    if self.state.cooling.contains_key(&id) {
                        return End::No;
                    }
                    let Some((around, _)) = self.place(&w.around) else { return End::No };
                    for _ in 0..8 {
                        let turn = self.chance() * std::f32::consts::TAU;
                        // (Even over the ground, not crowded in the middle.)
                        let far = self.chance().sqrt() * w.radius.max(0.0);
                        let at = around + Vec3::new(exact::cos(turn) * far, 0.0, exact::sin(turn) * far);
                        if let Some(at) = self.ground(at, 1.0)
                            && self.way(at, w.radius.max(1.0) * 6.0 + at.distance(self.here()))
                        {
                            p.to = Some(at.to_array());
                            break;
                        }
                    }
                }
                let Some(to) = p.to else { return self.nowhere(id) };
                match self.walk((Vec3::from_array(to), None), None, w.speed, first) {
                    End::Going => self.going(id, p),
                    end => {
                        self.halt();
                        end
                    }
                }
            }
            Node::Patrol(r) => {
                if r.points.is_empty() || !self.world.has::<NavAgent>(self.e) {
                    return End::No;
                }
                let i = self.state.kept.get(&id).copied().unwrap_or(0) as usize % r.points.len();
                // Standing at a point: `time` counts down.
                if p.time > 0.0 {
                    p.time -= self.dt;
                    if p.time <= 0.0 {
                        p = Progress::default();
                        self.state.kept.insert(id, i as u32 + 1);
                    }
                    return self.going(id, p);
                }
                let Some(to) = self.place(&r.points[i]) else {
                    self.state.kept.insert(id, i as u32 + 1);
                    return self.going(id, Progress::default());
                };
                let first = p.at == 0;
                p.at = 1;
                // (One that can't be reached is passed over like one it has been to.)
                if self.walk(to, None, r.speed, first) != End::Going {
                    self.halt();
                    p = Progress { time: r.wait.max(1e-3), ..Default::default() };
                }
                self.going(id, p)
            }
            Node::Circle(c) => {
                let Some((around, _)) = self.place(&c.around) else { return End::No };
                let here = self.here();
                let out = Vec2::new(here.x - around.x, here.z - around.z);
                let out = if out.length_squared() > 1e-4 { out.normalize() } else { Vec2::X };
                // Aim a little ahead round the circle, or the other way when that is shut.
                let side = if c.clockwise { 1.0 } else { -1.0 };
                let distance = c.distance.max(0.5);
                let ahead = (1.2 / distance).min(1.0);
                for turn in [side, -side] {
                    let d = Vec2::from_angle(turn * ahead).rotate(out) * distance;
                    let at = around + Vec3::new(d.x, 0.0, d.y);
                    if let Some(at) = self.ground(at, 0.5)
                        && self.way(at, distance * 2.0 + here.distance(at))
                    {
                        self.walk((at, None), None, c.speed, true);
                        self.order.face = Some(around.to_array());
                        return self.going(id, p);
                    }
                }
                End::No
            }
            Node::Face(to) => {
                let Some((at, _)) = self.place(to).filter(|_| self.world.has::<NavAgent>(self.e)) else {
                    return End::No;
                };
                let (_, turn, here) = place(self.world, self.e);
                let d = Vec2::new(at.x - here.x, at.z - here.z);
                self.order.face = Some(at.to_array());
                let ahead = Quat::from_rotation_y(heading(turn)) * Vec3::NEG_Z;
                let off = Vec2::new(ahead.x, ahead.z).angle_to(d).abs();
                if d.length_squared() < 1e-4 || off < 0.17 { End::Yes } else { self.going(id, p) }
            }
            Node::Wait(w) => {
                if p.at == 0 {
                    p.at = 1;
                    let more = (w.up_to - w.seconds).max(0.0);
                    p.time = w.seconds + if more > 0.0 { more * self.chance() } else { 0.0 };
                }
                p.time -= self.dt;
                if p.time <= 1e-6 { End::Yes } else { self.going(id, p) }
            }
            Node::Stop => {
                self.halt();
                End::Yes
            }
            Node::Emit(m) => {
                let mut data = m.data.clone();
                match data.get("at").and_then(Value::as_str).map(|s| Place::Of(s.into())) {
                    Some(p) => {
                        let at = self.place(&p).map(|(v, _)| json!(v.to_array())).unwrap_or(Value::Null);
                        data.insert("at".into(), at);
                    }
                    None => {
                        data.entry("at").or_insert(json!(self.here().to_array()));
                    }
                }
                if !data.contains_key("other")
                    && let Some(t) = self.who("$target")
                {
                    data.insert("other".into(), json!(self.world.name(t)));
                    data.insert("other_id".into(), json!(t));
                }
                emit(self.world, m.event.clone(), Some(self.e), Value::Object(data));
                End::Yes
            }
            Node::Set(s) => {
                let Some(e) = self.who(&s.entity) else { return End::No };
                let mut value = self.world.get_json(e, &s.component).unwrap_or_else(|| json!({}));
                velay_core::ops::merge_patch(&mut value, &s.value);
                self.write(e, &s.component, value)
            }
            Node::Add(a) => {
                let Some(e) = self.who(&a.entity) else { return End::No };
                let Some(mut value) = self.world.get_json(e, &a.component) else { return End::No };
                let Some(slot) = value.pointer_mut(&pointer(&a.field)) else { return End::No };
                let Some(old) = slot.as_f64() else { return End::No };
                let new = (old + a.amount).max(a.min.unwrap_or(f64::MIN)).min(a.max.unwrap_or(f64::MAX));
                // A whole number stays one: a component that counts in them takes nothing else.
                let whole = !slot.is_f64() && new.fract() == 0.0 && new.abs() < 9e15;
                *slot = if whole { json!(new as i64) } else { json!(new) };
                self.write(e, &a.component, value)
            }
            Node::Remember(what) => {
                for (k, v) in what {
                    let v = match v {
                        Value::String(s) if s.starts_with('$') => {
                            let Some((at, _)) = self.place(&Place::Of(s.clone())) else { return End::No };
                            json!(at.to_array())
                        }
                        v => v.clone(),
                    };
                    self.state.memory.insert(k.clone(), v);
                }
                End::Yes
            }
            Node::Forget(k) => {
                self.state.memory.remove(k);
                End::Yes
            }
            Node::Despawn(name) => match self.who(name) {
                Some(e) => self.world.despawn(e).into(),
                None => End::No,
            },
        }
    }

    fn write(&mut self, e: EntityId, component: &str, value: Value) -> End {
        // (Its own state is in hand, and would be written over.)
        if component.is_empty() || (e == self.e && component == BrainState::NAME) {
            return End::No;
        }
        match self.world.set_json(e, component, value) {
            Ok(()) => End::Yes,
            Err(err) => {
                velay_core::stderr_line(format_args!("the brain of {}: {err}", self.e));
                End::No
            }
        }
    }

    fn check(&self, c: &Check) -> bool {
        let found = if c.memory.is_empty() {
            self.who(&c.entity)
                .and_then(|e| self.world.get_json(e, &c.component))
                .and_then(|v| v.pointer(&pointer(&c.field)).cloned())
        } else {
            self.state.memory.get(&c.memory).cloned()
        };
        let Some(v) = found.filter(|v| !v.is_null()) else {
            return matches!(c.is, Cmp::Missing | Cmp::Ne);
        };
        let order = match (v.as_f64(), c.value.as_f64()) {
            (Some(a), Some(b)) => a.partial_cmp(&b),
            _ => v.as_str().zip(c.value.as_str()).map(|(a, b)| a.cmp(b)),
        };
        let equal = order.map_or(v == c.value, |o| o.is_eq());
        match c.is {
            Cmp::Exists => true,
            Cmp::Missing => false,
            Cmp::Eq => equal,
            Cmp::Ne => !equal,
            Cmp::Lt => order.is_some_and(|o| o.is_lt()),
            Cmp::Le => order.is_some_and(|o| o.is_le()),
            Cmp::Gt => order.is_some_and(|o| o.is_gt()),
            Cmp::Ge => order.is_some_and(|o| o.is_ge()),
        }
    }

    /// Somewhere to run to from `from`: of the ways round, the one that gets furthest from it
    /// without a long way about or running past it.
    fn refuge(&mut self, here: Vec3, from: Vec3) -> Option<Vec3> {
        let away = Vec2::new(here.x - from.x, here.z - from.z).normalize_or(Vec2::X);
        let mut ways: Vec<(f32, Vec3)> = Vec::new();
        for far in [7.0, 3.5] {
            for turn in [0.0f32, 0.6, -0.6, 1.2, -1.2, 1.9, -1.9] {
                let d = Vec2::from_angle(turn).rotate(away) * far;
                if let Some(at) = self.ground(here + Vec3::new(d.x, 0.0, d.y), 1.0) {
                    ways.push((at.distance(from) - turn.abs() * 0.5, at));
                }
            }
        }
        ways.sort_by(|a, b| b.0.total_cmp(&a.0));
        ways.into_iter().take(6).map(|(_, at)| at).find(|&at| at.distance(here) > 0.5 && self.way(at, 16.0))
    }
}

/// `a.b.0` as a JSON pointer; nothing is the whole component.
fn pointer(field: &str) -> String {
    if field.is_empty() { String::new() } else { format!("/{}", field.replace('.', "/")) }
}
