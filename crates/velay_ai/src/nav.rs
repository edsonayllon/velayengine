//! Navigation meshes and the paths over them.
//!
//! The mesh is made from the solid things that stay put (colliders without a body, and `fixed`
//! ones), so whatever stops a character shapes it: boxes, models, terrain, streamed-in levels.
//! Nothing is baked or saved. [`NavMap`] builds the tiles a search reaches, keeps them, and
//! drops those a change touches.
//!
//! Every answer depends only on the world as it stands, never on which tiles happened to be
//! built already, so a copy of a world finds the same paths as the one it was copied from.

use crate::agent::NavAgent;
use crate::tile::{Cell, Fit, SIDES, TILE, Tile, build};
use glam::{Quat, Vec2, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::Arc;
use velay_core::exact;
use velay_core::{Component, EntityId, Parent, World};
use velay_sim::PhysicsState;
use velay_sim::rapier3d::math::Pose;
use velay_sim::rapier3d::parry::bounding_volume::Aabb;
use velay_sim::rapier3d::prelude::{Collider, SharedShape};

/// A box on the ground that walkers avoid or can't enter: mud, a fire, a shut door, a parked
/// cart. It is centred on the entity and turns with it (about the vertical only), so a door's own
/// box shuts the way while the door stands there; set `blocked` false, or move it, and paths go
/// through again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NavArea {
    /// Width, height and depth in metres.
    pub size: [f32; 3],
    /// How much harder than plain ground it is to cross: 5 means a walker goes up to five times
    /// as far to stay out of it. Values under 1 count as 1.
    pub cost: f32,
    /// Nobody walks through it.
    pub blocked: bool,
}
impl Component for NavArea {
    const NAME: &'static str = "NavArea";
}
impl Default for NavArea {
    fn default() -> Self {
        NavArea { size: [1.0, 2.0, 1.0], cost: 5.0, blocked: false }
    }
}

/// A way across where the ground doesn't join: a jump over a gap, a drop from a ledge. Walkers
/// path from the entity's position to `to` and leap between them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct NavLink {
    /// Where it lands, in metres from the entity (world axes).
    pub to: [f32; 3],
    /// It can be taken back the other way.
    pub two_way: bool,
    /// Metres of walking it counts as, on top of its length: higher makes it a last resort.
    pub cost: f32,
}
impl Component for NavLink {
    const NAME: &'static str = "NavLink";
}
impl Default for NavLink {
    fn default() -> Self {
        NavLink { to: [0.0, 0.0, -3.0], two_way: true, cost: 2.0 }
    }
}

/// The size of a walker, as whole numbers so that two of one size share a mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Profile {
    radius_mm: u32,
    height_mm: u32,
    step_mm: u32,
    slope_ddeg: u32,
    /// Collision layers: ground and walls it doesn't collide with aren't there for it.
    layers: u32,
    collides_with: u32,
}

impl Profile {
    pub fn new(radius: f32, height: f32, step: f32, slope_deg: f32) -> Profile {
        let mm = |v: f32, lo: f32, hi: f32| (if v.is_finite() { v.clamp(lo, hi) } else { lo } * 1000.0).round() as u32;
        Profile {
            radius_mm: mm(radius, 0.05, 5.0),
            height_mm: mm(height, 0.1, 20.0),
            step_mm: mm(step, 0.01, 5.0),
            slope_ddeg: mm(slope_deg, 0.0, 85.0) / 100,
            layers: 1,
            collides_with: u32::MAX,
        }
    }

    /// The same walker on these collision layers (see `Collider`).
    pub fn on_layers(self, layers: u32, collides_with: u32) -> Profile {
        Profile { layers, collides_with, ..self }
    }

    pub(crate) fn radius(&self) -> f32 {
        self.radius_mm as f32 / 1000.0
    }
    pub(crate) fn height(&self) -> f32 {
        self.height_mm as f32 / 1000.0
    }
    /// The side of a cell: fine enough that a doorway a little wider than the walker is open.
    pub(crate) fn cell(&self) -> f32 {
        (self.radius_mm as f32 / 3000.0).clamp(0.05, 0.5)
    }
    /// The slope limit as the least height of a surface's normal, with half a degree to spare.
    pub(crate) fn slope_cos(&self) -> f32 {
        exact::cos((self.slope_ddeg as f32 / 10.0 + 0.5).to_radians())
    }
    /// The most two neighbouring cells' floors may differ by.
    pub(crate) fn climb(&self) -> f32 {
        let slope = self.cell() * exact::tan((self.slope_ddeg as f32 / 10.0).to_radians()) * 1.05;
        // (Never as much as its height, or it would step between storeys.)
        (self.step_mm as f32 / 1000.0).max(slope).min(self.height() * 0.9) + 0.005
    }
    pub(crate) fn fit(&self) -> Fit {
        Fit { climb: self.climb(), height: self.height() }
    }
    fn stands_on(&self, s: &Source) -> bool {
        self.layers & s.collides_with != 0 && s.layers & self.collides_with != 0
    }
}

/// A solid thing the mesh is made from.
pub(crate) struct Source {
    pub shape: SharedShape,
    pub pose: Pose,
    pub aabb: Aabb,
    layers: u32,
    collides_with: u32,
}

/// A [`NavArea`] where it stands.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AreaBox {
    center: Vec3,
    /// Cosine and sine of its heading.
    turn: Vec2,
    half: Vec3,
    pub cost: f32,
    pub blocked: bool,
}

impl AreaBox {
    pub fn contains(&self, p: [f32; 3], grow: f32, height: f32) -> bool {
        let d = Vec3::from_array(p) - self.center;
        let x = d.x * self.turn.x - d.z * self.turn.y;
        let z = d.x * self.turn.y + d.z * self.turn.x;
        x.abs() <= self.half.x + grow
            && z.abs() <= self.half.z + grow
            && d.y <= self.half.y
            && d.y + height >= -self.half.y
    }

    /// The ground it may cover.
    fn span(&self) -> [f32; 4] {
        let r = Vec2::new(self.half.x, self.half.z).length();
        [self.center.x - r, self.center.z - r, self.center.x + r, self.center.z + r]
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Link {
    a: Vec3,
    b: Vec3,
    two_way: bool,
    cost: f32,
}

/// What the mesh is made from, as the world stood when last looked at.
#[derive(Default)]
struct Ground {
    sources: BTreeMap<EntityId, Source>,
    areas: Vec<AreaBox>,
    links: Vec<Link>,
}

/// The navigation meshes of a world, one for each size of walker that asked. A resource: not
/// saved, not copied with the world, and rebuilt from it as needed.
#[derive(Default)]
pub struct NavMap {
    ground: Ground,
    meshes: BTreeMap<Profile, Mesh>,
}

/// One place on a path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PathPoint {
    pub at: [f32; 3],
    /// It is reached by a leap from the point before (a `NavLink`), not on foot.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub leap: bool,
}

/// A way from one place to another.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    /// The corners to walk through, the start left out and the end included.
    pub points: Vec<PathPoint>,
    /// It gets there. Otherwise it ends as near as can be reached.
    pub complete: bool,
    /// Metres along it.
    pub length: f32,
}

/// A place on a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spot {
    pub at: Vec3,
    cx: i32,
    cz: i32,
    cell: Cell,
}

impl Spot {
    fn node(&self) -> Node {
        (self.cx.div_euclid(TILE), self.cz.div_euclid(TILE), self.cell.rect)
    }
}

/// A rectangle of a tile.
type Node = (i32, i32, u16);

struct Mesh {
    profile: Profile,
    fit: Fit,
    /// Each with the look (how often the world was looked at) it was last used at.
    tiles: FxHashMap<(i32, i32), (u32, Tile)>,
    looks: u32,
    /// The ways out of each rectangle a search has been in.
    doors: FxHashMap<Node, Arc<[Door]>>,
}

/// With more tiles than this, those no one has used for `IDLE_LOOKS` looks are dropped. (A tile
/// is some 100 KB, and for a person 6.4 m wide.)
const MANY_TILES: usize = 2048;
const IDLE_LOOKS: u32 = 1200;
/// The most ways into rectangles one search opens. A path that needs more ends as near as it got.
const MAX_OPEN: usize = 20000;
/// The same, where the goal is known to be out of reach and only the nearest place is wanted.
const MAX_OPEN_SHUT: usize = 1000;
/// How many rectangles around a goal are looked at to tell whether it is on an island.
const ISLAND: usize = 48;
/// How far (metres) from the ground a place may be and still count as on it.
const REACH: f32 = 2.5;

impl NavMap {
    /// Takes in what changed in the world since the last look: cheap when nothing did.
    pub fn update(&mut self, world: &World) {
        let Some(physics) = world.resource::<PhysicsState>() else { return };
        let rapier = &physics.rapier;
        let mut stale: Vec<[f32; 4]> = Vec::new();
        let mut kept = 0;
        // An agent with a collider and no body to carry it isn't scenery, nor is what it wears: it
        // would stand in its own way, and make the ground anew with every step.
        let (agents, parents) = (world.view::<NavAgent>(), world.view::<Parent>());
        let walks = |mut e: EntityId| {
            for _ in 0..if agents.is_empty() { 0 } else { 64 } {
                if agents.contains(e) {
                    return true;
                }
                match parents.get(e) {
                    Some(p) if p.entity != e => e = p.entity,
                    _ => break,
                }
            }
            false
        };
        let ground = |c: &Collider| {
            !c.is_sensor()
                && c.is_enabled()
                && match c.parent().and_then(|b| rapier.bodies.get(b)) {
                    Some(b) => b.is_fixed(),
                    None => !walks(EntityId(c.user_data as u64)),
                }
        };
        let span = |a: &Aabb| [a.mins.x, a.mins.z, a.maxs.x, a.maxs.z];
        for (_, c) in rapier.colliders.iter() {
            if !ground(c) {
                continue;
            }
            let body = c.parent().and_then(|b| rapier.bodies.get(b));
            // (Worked out here: a collider on a body only learns its own place at the next step.)
            let pose = match (body, c.position_wrt_parent()) {
                (Some(b), Some(local)) => *b.position() * *local,
                _ => *c.position(),
            };
            let e = EntityId(c.user_data as u64);
            let groups = c.collision_groups();
            let (layers, collides_with) = (groups.memberships.bits(), groups.filter.bits());
            kept += 1;
            if let Some(s) = self.ground.sources.get(&e)
                && Arc::ptr_eq(&s.shape.0, &c.shared_shape().0)
                && s.pose == pose
                && (s.layers, s.collides_with) == (layers, collides_with)
            {
                continue;
            }
            let aabb = c.shape().compute_aabb(&pose);
            stale.push(span(&aabb));
            let new = Source { shape: c.shared_shape().clone(), pose, aabb, layers, collides_with };
            if let Some(old) = self.ground.sources.insert(e, new) {
                stale.push(span(&old.aabb));
            }
        }
        if self.ground.sources.len() > kept {
            let here: std::collections::BTreeSet<EntityId> =
                rapier.colliders.iter().filter(|(_, c)| ground(c)).map(|(_, c)| EntityId(c.user_data as u64)).collect();
            self.ground.sources.retain(|e, s| {
                let keep = here.contains(e);
                if !keep {
                    stale.push(span(&s.aabb));
                }
                keep
            });
        }

        let (areas, links) = marks(world);
        if areas != self.ground.areas {
            for a in self.ground.areas.iter().filter(|a| !areas.contains(a)) {
                stale.push(a.span());
            }
            for a in areas.iter().filter(|a| !self.ground.areas.contains(a)) {
                stale.push(a.span());
            }
            self.ground.areas = areas;
        }
        self.ground.links = links;
        // Someone who walks on and on over endless ground leaves tiles behind.
        for m in self.meshes.values_mut() {
            m.looks = m.looks.wrapping_add(1);
            if m.tiles.len() > MANY_TILES && m.looks.is_multiple_of(IDLE_LOOKS) {
                let now = m.looks;
                m.tiles.retain(|_, (used, _)| now.wrapping_sub(*used) < IDLE_LOOKS);
                m.doors.clear();
            }
        }
        if stale.is_empty() {
            return;
        }
        for m in self.meshes.values_mut() {
            let cell = m.profile.cell();
            let side = TILE as f32 * cell;
            // (A tile looks past its own edge by the walker's width.)
            let past = m.profile.radius() + 4.0 * cell;
            let before = m.tiles.len();
            m.tiles.retain(|&(x, z), _| {
                let (x0, z0) = (x as f32 * side - past, z as f32 * side - past);
                let (x1, z1) = ((x + 1) as f32 * side + past, (z + 1) as f32 * side + past);
                !stale.iter().any(|s| s[0] <= x1 && s[2] >= x0 && s[1] <= z1 && s[3] >= z0)
            });
            if m.tiles.len() < before {
                m.doors.clear();
            }
        }
    }

    fn mesh(&mut self, p: Profile) -> (&mut Mesh, &Ground) {
        (
            self.meshes.entry(p).or_insert_with(|| Mesh {
                profile: p,
                fit: p.fit(),
                tiles: FxHashMap::default(),
                looks: 0,
                doors: FxHashMap::default(),
            }),
            &self.ground,
        )
    }

    /// The nearest place a walker can stand, within `reach` metres to the side.
    pub fn nearest(&mut self, p: Profile, at: Vec3, reach: f32) -> Option<Vec3> {
        let (m, g) = self.mesh(p);
        m.nearest(g, at, reach).map(|s| s.at)
    }

    /// The way from one place to another, or as near as can be reached. `None` when there is no
    /// ground at one of them.
    pub fn path(&mut self, p: Profile, from: Vec3, to: Vec3) -> Option<Path> {
        let (m, g) = self.mesh(p);
        m.path(g, from, to)
    }

    /// Whether a walker can go straight from one place to another. Not from off the mesh: it has
    /// to come back onto it first.
    pub fn clear(&mut self, p: Profile, from: Vec3, to: Vec3) -> bool {
        let (m, g) = self.mesh(p);
        let slack = p.cell() * 0.05;
        m.nearest(g, from, slack)
            .is_some_and(|s| (s.at - from).with_y(0.0).length() <= slack && m.walk(g, s, to).arrived)
    }

    /// Where a walker going from `from` toward `to` ends up if it keeps to the ground: along the
    /// edge where the straight way would leave it. A walker already off the mesh moves freely.
    pub fn slide(&mut self, p: Profile, from: Vec3, to: Vec3) -> Vec3 {
        let (m, g) = self.mesh(p);
        let size = p.cell();
        let Some(s) = m.nearest(g, from, size) else { return to };
        if (s.cx, s.cz) != ((from.x / size).floor() as i32, (from.z / size).floor() as i32) {
            // Just off it, where something pushed it: it goes on, drawn back in.
            // What of its step leads further off is dropped, or the two could cancel out for good.
            let back = Vec3::new(s.at.x - from.x, 0.0, s.at.z - from.z);
            let (d, n) = (to - from, back.normalize_or_zero());
            return from + d - n * d.dot(n).min(0.0) + back.clamp_length_max(d.length().max(size * 0.1));
        }
        let s = Spot { at: from, ..s };
        if m.walk(g, s, to).arrived {
            return to;
        }
        let d = to - from;
        let mut ways = [Vec3::new(d.x, 0.0, 0.0), Vec3::new(0.0, 0.0, d.z)];
        if d.z.abs() > d.x.abs() {
            ways.swap(0, 1);
        }
        ways.into_iter().map(|w| from + w).find(|&w| w != from && m.walk(g, s, w).arrived).unwrap_or(from)
    }

    /// Every floor of the mesh over a square of ground, for drawing it: `f(x, z, height, cost,
    /// connected)`, where `connected` says a walker at `from` can reach it.
    pub(crate) fn survey(
        &mut self,
        p: Profile,
        min: Vec2,
        max: Vec2,
        from: Option<Vec3>,
        f: &mut dyn FnMut(f32, f32, f32, f32, bool),
    ) {
        let (m, g) = self.mesh(p);
        let side = TILE as f32 * p.cell();
        let at = |v: f32| (v / side).floor() as i32;
        let reached = from.and_then(|v| m.nearest(g, v, REACH)).map(|s| m.flood(g, s.node(), 200_000).0);
        for tz in at(min.y)..=at(max.y) {
            for tx in at(min.x)..=at(max.x) {
                let tile = m.tile(g, (tx, tz));
                for z in 0..TILE {
                    for x in 0..TILE {
                        for c in tile.column(x, z) {
                            let joined = reached.as_ref().is_none_or(|r| r.contains_key(&(tx, tz, c.rect)));
                            let w = |t: i32, i: i32| ((t * TILE + i) as f32 + 0.5) * p.cell();
                            f(w(tx, x), w(tz, z), c.y, c.cost, joined);
                        }
                    }
                }
            }
        }
    }

    /// The ground's extent, as `(min, max)` of x and z.
    pub(crate) fn extent(&self) -> Option<(Vec2, Vec2)> {
        self.ground.sources.values().map(|s| s.aabb).fold(None, |all: Option<(Vec2, Vec2)>, a| {
            let (lo, hi) = (Vec2::new(a.mins.x, a.mins.z), Vec2::new(a.maxs.x, a.maxs.z));
            Some(all.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))))
        })
    }
}

/// The areas and links in a world, in id order. Places are rounded to a few centimetres, so a
/// thing that trembles doesn't rebuild its ground every tick.
fn marks(world: &World) -> (Vec<AreaBox>, Vec<Link>) {
    let (areas, links) = (world.view::<NavArea>(), world.view::<NavLink>());
    if areas.is_empty() && links.is_empty() {
        return Default::default();
    }
    let mut ids = areas.entities().to_vec();
    ids.sort_unstable();
    let round = |v: f32| (v * 20.0).round() / 20.0;
    let boxes = ids
        .into_iter()
        .map(|e| {
            let a = areas.get(e).unwrap();
            let (scale, turn, at) = crate::place(world, e);
            let half = Vec3::from_array(a.size).abs() * scale.abs() * 0.5;
            let yaw = (heading(turn).to_degrees() / 2.0).round() * 2.0;
            let (s, c) = (exact::sin(yaw.to_radians()), exact::cos(yaw.to_radians()));
            AreaBox {
                center: Vec3::new(round(at.x), round(at.y), round(at.z)),
                turn: Vec2::new(c, s),
                half: Vec3::new(round(half.x), round(half.y), round(half.z)),
                cost: if a.cost.is_finite() { a.cost.clamp(1.0, 1000.0) } else { 1.0 },
                blocked: a.blocked,
            }
        })
        .collect();
    let mut ids = links.entities().to_vec();
    ids.sort_unstable();
    let ways = ids
        .into_iter()
        .map(|e| {
            let l = links.get(e).unwrap();
            let a = crate::place(world, e).2;
            Link { a, b: a + Vec3::from_array(l.to), two_way: l.two_way, cost: l.cost.max(0.0) }
        })
        .collect();
    (boxes, ways)
}

/// The turn about the vertical in a rotation, in radians.
pub(crate) fn heading(q: Quat) -> f32 {
    let f = q * Vec3::NEG_Z;
    exact::atan2(-f.x, -f.z)
}

/// Where a straight walk ended.
struct Walk {
    arrived: bool,
    /// Metres walked, each counted as often as its ground is hard to cross.
    cost: f32,
    /// Height of the ground where it ended.
    y: f32,
}

/// A rectangle's way into a neighbour: the stretch of its edge they share, from cell centre to
/// cell centre so that a path never brushes a corner.
#[derive(Clone, Copy, Debug)]
struct Door {
    to: Node,
    /// Its two ends. Going through, `l` is on the left.
    l: Vec3,
    r: Vec3,
    cost: f32,
}

#[derive(Clone, Copy)]
enum Via {
    Start,
    Door(Vec3, Vec3),
    Leap(Vec3, Vec3),
    /// Across the last rectangle to the goal itself.
    End,
}

/// A way into a rectangle: the one it comes out of, and which way out of that.
type Entry = (Node, usize);

struct Seen {
    g: f32,
    at: Vec3,
    into: Node,
    from: Entry,
    via: Via,
    closed: bool,
}

/// A float in a heap.
#[derive(PartialEq)]
struct Cost(f32);
impl Eq for Cost {}
impl PartialOrd for Cost {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cost {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

impl Mesh {
    fn tile(&mut self, g: &Ground, at: (i32, i32)) -> &Tile {
        let p = self.profile;
        let kept = self
            .tiles
            .entry(at)
            .or_insert_with(|| (0, build(&p, at, g.sources.values().filter(|s| p.stands_on(s)), &g.areas)));
        kept.0 = self.looks;
        &kept.1
    }

    fn column(&mut self, g: &Ground, cx: i32, cz: i32) -> &[Cell] {
        self.tile(g, (cx.div_euclid(TILE), cz.div_euclid(TILE))).column(cx.rem_euclid(TILE), cz.rem_euclid(TILE))
    }

    /// The floor next to `from` in a neighbouring column.
    fn step(&mut self, g: &Ground, from: Cell, cx: i32, cz: i32) -> Option<Cell> {
        let fit = self.fit;
        self.column(g, cx, cz).iter().copied().find(|c| fit.joins((from.y, from.top), (c.y, c.top)))
    }

    fn nearest(&mut self, g: &Ground, at: Vec3, reach: f32) -> Option<Spot> {
        if !at.is_finite() || at.abs().max_element() > 1e6 {
            return None;
        }
        let cell = self.profile.cell();
        let climb = self.fit.climb;
        let (cx, cz) = ((at.x / cell).floor() as i32, (at.z / cell).floor() as i32);
        let mut best: Option<(f32, Spot)> = None;
        for ring in 0..=(reach / cell).ceil() as i32 {
            if best.is_some_and(|(d, _)| (ring - 1) as f32 * cell > d) {
                break;
            }
            for dz in -ring..=ring {
                let edge = dz.abs() == ring;
                for dx in (-ring..=ring).step_by(if edge || ring == 0 { 1 } else { 2 * ring as usize }) {
                    let (x, z) = (cx + dx, cz + dz);
                    // The point of the cell nearest the place asked for.
                    let nx = at.x.clamp(x as f32 * cell, (x + 1) as f32 * cell);
                    let nz = at.z.clamp(z as f32 * cell, (z + 1) as f32 * cell);
                    let side = Vec2::new(nx - at.x, nz - at.z).length();
                    for &c in self.column(g, x, z) {
                        // Someone in the air is over a floor, not under one.
                        let dy = c.y - at.y;
                        let off = if dy > climb { 3.0 * dy } else { (dy.abs() - climb).max(0.0) };
                        let d = side + off + dy.abs() * 1e-3;
                        if dy.abs() <= REACH.max(reach) + climb && best.is_none_or(|(b, _)| d < b) {
                            best = Some((d, Spot { at: Vec3::new(nx, c.y, nz), cx: x, cz: z, cell: c }));
                        }
                    }
                }
            }
        }
        best.map(|(_, s)| s)
    }

    /// Walks the ground in a straight line, cell by cell.
    fn walk(&mut self, g: &Ground, from: Spot, to: Vec3) -> Walk {
        let size = self.profile.cell();
        let (a, b) = (Vec2::new(from.at.x, from.at.z), Vec2::new(to.x, to.z));
        let d = b - a;
        let len = d.length();
        let end = ((b.x / size).floor() as i32, (b.y / size).floor() as i32);
        let (mut cx, mut cz, mut cell) = (from.cx, from.cz, from.cell);
        let (sx, sz) = (if d.x >= 0.0 { 1 } else { -1 }, if d.y >= 0.0 { 1 } else { -1 });
        // How far along the line the next column and the next row begin, 0 to 1.
        let next = |c: i32, s: i32, a: f32, d: f32| {
            if d == 0.0 { f32::MAX } else { ((c + (s > 0) as i32) as f32 * size - a) / d }
        };
        let (mut t, mut cost) = (0.0f32, 0.0f32);
        // (Bounded by the cells the line can cross.)
        for _ in 0..((d.x.abs() + d.y.abs()) / size) as usize + 4 {
            if (cx, cz) == end {
                break;
            }
            let (tx, tz) = (next(cx, sx, a.x, d.x), next(cz, sz, a.y, d.y));
            let at = tx.min(tz);
            if at > 1.0 {
                break;
            }
            cost += (at - t).max(0.0) * len * cell.cost;
            t = t.max(at);
            if tx <= tz {
                cx += sx;
            } else {
                cz += sz;
            }
            match self.step(g, cell, cx, cz) {
                Some(c) => cell = c,
                None => return Walk { arrived: false, cost, y: cell.y },
            }
        }
        cost += (1.0 - t).max(0.0) * len * cell.cost;
        // Under or over the place, on another storey, is not there.
        Walk { arrived: (cell.y - to.y).abs() <= self.profile.height(), cost, y: cell.y }
    }

    /// The ways out of a rectangle on foot.
    fn doors(&mut self, g: &Ground, n: Node) -> Arc<[Door]> {
        if let Some(d) = self.doors.get(&n) {
            return d.clone();
        }
        let mut out = Vec::new();
        self.find_doors(g, n, &mut out);
        let out: Arc<[Door]> = out.into();
        self.doors.insert(n, out.clone());
        out
    }

    fn find_doors(&mut self, g: &Ground, n: Node, out: &mut Vec<Door>) {
        let size = self.profile.cell();
        let Some(&r) = self.tile(g, (n.0, n.1)).rects.get(n.2 as usize) else { return };
        for (dx, dz) in SIDES {
            // Along the edge, in the order that keeps the first end on the left going out.
            let along: Vec<(i32, i32)> = match (dx, dz) {
                (1, 0) => (r.z0..=r.z1).map(|z| (r.x1, z)).collect(),
                (-1, 0) => (r.z0..=r.z1).rev().map(|z| (r.x0, z)).collect(),
                (0, 1) => (r.x0..=r.x1).rev().map(|x| (x, r.z1)).collect(),
                _ => (r.x0..=r.x1).map(|x| (x, r.z0)).collect(),
            };
            let mut open: Option<Door> = None;
            for (x, z) in along {
                let (cx, cz) = (n.0 * TILE + x, n.1 * TILE + z);
                let next = self
                    .tile(g, (n.0, n.1))
                    .cell_of(n.2, x, z)
                    .and_then(|c| self.step(g, c, cx + dx, cz + dz).map(|o| (c, o)));
                let Some((c, o)) = next else {
                    out.extend(open.take());
                    continue;
                };
                let to: Node = ((cx + dx).div_euclid(TILE), (cz + dz).div_euclid(TILE), o.rect);
                // The middle of the edge the two cells share.
                let at = Vec3::new(
                    (cx as f32 + 0.5 + 0.5 * dx as f32) * size,
                    c.y.max(o.y),
                    (cz as f32 + 0.5 + 0.5 * dz as f32) * size,
                );
                match &mut open {
                    Some(d) if d.to == to => d.r = at,
                    _ => out.extend(open.replace(Door { to, l: at, r: at, cost: o.cost })),
                }
            }
            out.extend(open);
        }
    }

    /// Every rectangle that can be walked to from one, up to `most`, and whether that was all.
    /// Leaps don't count.
    fn flood(&mut self, g: &Ground, from: Node, most: usize) -> (FxHashMap<Node, ()>, bool) {
        let mut seen: FxHashMap<Node, ()> = FxHashMap::default();
        let mut todo = std::collections::VecDeque::from([from]);
        seen.insert(from, ());
        while let Some(n) = todo.pop_front() {
            for d in self.doors(g, n).iter() {
                if seen.contains_key(&d.to) {
                    continue;
                }
                if seen.len() >= most {
                    return (seen, false);
                }
                seen.insert(d.to, ());
                todo.push_back(d.to);
            }
        }
        (seen, true)
    }

    fn path(&mut self, g: &Ground, from: Vec3, to: Vec3) -> Option<Path> {
        let start = self.nearest(g, from, REACH)?;
        let goal = self.nearest(g, to, REACH)?;
        // A goal up on something, with no way up, is told apart early: searching for a way
        // would open everything there is.
        let (home, end) = (start.node(), goal.node());
        let mut links: Vec<(Node, Vec3, Node, Vec3, f32)> = Vec::new();
        for l in &g.links {
            if let (Some(a), Some(b)) = (self.nearest(g, l.a, 1.0), self.nearest(g, l.b, 1.0)) {
                let cost = l.cost + a.at.distance(b.at);
                links.push((a.node(), a.at, b.node(), b.at, cost));
                if l.two_way {
                    links.push((b.node(), b.at, a.node(), a.at, cost));
                }
            }
        }
        let (island, whole) = self.flood(g, end, ISLAND);
        let shut = whole && !island.contains_key(&home) && !links.iter().any(|l| island.contains_key(&l.2));

        // Kept by the way in, not by the rectangle: the best door into a wide one depends on
        // where the way out is. A door is left out only when another leads there so much sooner
        // that crossing the whole rectangle from it is no longer.
        let mut seen: FxHashMap<Entry, Seen> = FxHashMap::default();
        let mut soonest: FxHashMap<Node, f32> = FxHashMap::default();
        let mut open: BinaryHeap<Reverse<(Cost, Entry)>> = BinaryHeap::new();
        let left = |p: Vec3| p.distance(goal.at);
        let first: Entry = (home, usize::MAX);
        seen.insert(first, Seen { g: 0.0, at: start.at, into: home, from: first, via: Via::Start, closed: false });
        soonest.insert(home, 0.0);
        open.push(Reverse((Cost(left(start.at)), first)));
        let mut nearest = (left(start.at), first);
        let mut opened = 0;
        let mut arrived = false;
        while let Some(Reverse((_, e))) = open.pop() {
            let s = seen.get_mut(&e).unwrap();
            if s.closed {
                continue;
            }
            s.closed = true;
            let (g0, at, n) = (s.g, s.at, s.into);
            if let Via::End = s.via {
                arrived = true;
                nearest.1 = e;
                break;
            }
            let away = left(at);
            if away < nearest.0 {
                nearest = (away, e);
            }
            opened += 1;
            if opened >= if shut { MAX_OPEN_SHUT } else { MAX_OPEN } {
                break;
            }
            let size = self.profile.cell();
            let own = {
                let r = &self.tile(g, (n.0, n.1)).rects[n.2 as usize];
                let across = Vec2::new((r.x1 - r.x0 + 1) as f32, (r.z1 - r.z0 + 1) as f32).length() * size;
                if g0 > soonest[&n] + across * r.cost {
                    continue;
                }
                r.cost
            };
            let doors = self.doors(g, n);
            let mut reach = |i: usize, to: Node, g1: f32, at: Vec3, via: Via| {
                let way = (n, i);
                let old = seen.get(&way);
                if old.is_some_and(|o| o.closed || o.g <= g1) {
                    return;
                }
                seen.insert(way, Seen { g: g1, at, into: to, from: e, via, closed: false });
                let s = soonest.entry(to).or_insert(g1);
                *s = s.min(g1);
                open.push(Reverse((Cost(g1 + left(at)), way)));
            };
            if n == end {
                reach(usize::MAX - 1, n, g0 + at.distance(goal.at) * own, goal.at, Via::End);
            }
            for (i, d) in doors.iter().enumerate() {
                let through = crossing(at, goal.at, d.l, d.r);
                // (A step into hard ground is paid for in part at the door, so that the search
                // doesn't take a rectangle of it for free on the way in.)
                reach(i, d.to, g0 + at.distance(through) * own + (d.cost - 1.0) * 0.05, through, Via::Door(d.l, d.r));
            }
            for (i, l) in links.iter().enumerate().filter(|(_, l)| l.0 == n) {
                reach(doors.len() + i, l.2, g0 + at.distance(l.1) * own + l.4, l.3, Via::Leap(l.1, l.3));
            }
        }

        // Back from the end to the start, then the string pulled tight through the doors.
        let (last, aim) = if arrived {
            (nearest.1, goal.at)
        } else {
            let s = &seen[&nearest.1];
            let (at, n) = (s.at, s.into);
            (nearest.1, self.nearest_in(g, n, goal.at).unwrap_or(at))
        };
        let mut route = Vec::new();
        let mut n = last;
        loop {
            let s = &seen[&n];
            if matches!(s.via, Via::Start) {
                break;
            }
            route.push(s.via);
            n = s.from;
        }
        route.reverse();
        let mut points: Vec<PathPoint> = Vec::new();
        let mut from = start.at;
        let mut doors: Vec<(Vec3, Vec3)> = Vec::new();
        for via in route {
            match via {
                Via::Door(l, r) => doors.push((l, r)),
                Via::Leap(a, b) => {
                    self.leg(g, from, a, &doors, &mut points);
                    doors.clear();
                    points.push(PathPoint { at: b.to_array(), leap: true });
                    from = b;
                }
                Via::Start | Via::End => {}
            }
        }
        self.leg(g, from, aim, &doors, &mut points);
        let mut length = 0.0;
        let mut prev = start.at;
        for p in &points {
            let at = Vec3::from_array(p.at);
            length += prev.distance(at);
            prev = at;
        }
        // Got there: to where the goal stands on the mesh, and the goal stood near it.
        let near = Vec2::new(goal.at.x - to.x, goal.at.z - to.z).length() <= self.profile.radius() + 1.0;
        Some(Path { points, complete: arrived && near, length })
    }

    /// The place in a rectangle nearest a point.
    fn nearest_in(&mut self, g: &Ground, n: Node, to: Vec3) -> Option<Vec3> {
        let size = self.profile.cell();
        let tile = self.tile(g, (n.0, n.1));
        let r = tile.rects.get(n.2 as usize)?;
        let at = |t: i32, i: i32| ((t * TILE + i) as f32 + 0.5) * size;
        let x = to.x.clamp(at(n.0, r.x0), at(n.0, r.x1));
        let z = to.z.clamp(at(n.1, r.z0), at(n.1, r.z1));
        let (cx, cz) = ((x / size).floor() as i32 - n.0 * TILE, (z / size).floor() as i32 - n.1 * TILE);
        let c = tile.cell_of(n.2, cx.clamp(r.x0, r.x1), cz.clamp(r.z0, r.z1))?;
        Some(Vec3::new(x, c.y, z))
    }

    /// One stretch on foot: the shortest line through its doors, then drawn tight.
    fn leg(&mut self, g: &Ground, from: Vec3, to: Vec3, doors: &[(Vec3, Vec3)], out: &mut Vec<PathPoint>) {
        let mut line = vec![from];
        line.extend(pull(from, to, doors));
        self.tighten(g, &mut line);
        out.extend(line[1..].iter().map(|p| PathPoint { at: p.to_array(), leap: false }));
    }

    /// What it costs to walk straight from one place to another, and the height of the ground
    /// there. `None` when something is in the way.
    fn straight(&mut self, g: &Ground, a: Vec3, b: Vec3) -> Option<(f32, f32)> {
        let s = self.nearest(g, a, self.profile.cell())?;
        Some(self.walk(g, s, b)).filter(|w| w.arrived).map(|w| (w.cost, w.y))
    }

    /// Draws a line tight around what it bends about. A search opens each rectangle once, by one
    /// door, so its line can bend where nothing is in the way; here corners that aren't needed
    /// are left out, and the others slide in until something stops them.
    fn tighten(&mut self, g: &Ground, line: &mut Vec<Vec3>) {
        for pass in 0..PASSES {
            let mut moved = false;
            let mut i = 1;
            // (Further on doesn't matter yet: it is looked at again on the way.)
            while i + 1 < line.len() && i < CORNERS {
                let (a, v, b) = (line[i - 1], line[i], line[i + 1]);
                let price = |m: &mut Mesh, v: Vec3| Some(m.straight(g, a, v)?.0 + m.straight(g, v, b)?.0);
                let now = price(self, v).unwrap_or(f32::MAX);
                if self.straight(g, a, b).is_some_and(|(c, _)| c <= now + 0.01) {
                    line.remove(i);
                    moved = true;
                    continue;
                }
                // Toward the nearest place on the straight line, as far as it goes.
                let d = Vec2::new(b.x - a.x, b.z - a.z);
                let t = Vec2::new(v.x - a.x, v.z - a.z).dot(d) / d.length_squared().max(1e-6);
                let aim = a.lerp(b, t.clamp(0.0, 1.0));
                let (mut lo, mut hi, mut best) = (0.0f32, 1.0f32, now);
                let far = Vec2::new(aim.x - v.x, aim.z - v.z).length();
                while (hi - lo) * far > 0.04 {
                    let mid = (lo + hi) * 0.5;
                    let at = v.lerp(aim, mid);
                    match self.straight(g, a, at).and_then(|(c, y)| {
                        let at = Vec3::new(at.x, y, at.z);
                        Some((c + self.straight(g, at, b)?.0, at))
                    }) {
                        Some((c, at)) if c <= best => (lo, best, line[i]) = (mid, c, at),
                        _ => hi = mid,
                    }
                }
                // Not to the very edge: a walker that rounds it a hair too soon would be off it.
                if far * lo > 0.0 {
                    let at = line[i].lerp(v, (0.3 * self.profile.cell() / (far * lo)).min(1.0));
                    if self.straight(g, a, at).is_some() && self.straight(g, at, b).is_some() {
                        line[i] = at;
                    }
                }
                let went = lo * far > 0.02 + 0.3 * self.profile.cell();
                moved |= went;
                // Where the line should bend twice, one corner can't do for both: it gets
                // another to each side, which goes again if there was no need.
                if pass + 1 < PASSES && went && line.len() < 2 * CORNERS {
                    for (at, p, q) in [(i + 1, line[i], b), (i, a, line[i])] {
                        let mid = p.lerp(q, 0.5);
                        if p.distance(q) > 1.0
                            && let Some((_, y)) = self.straight(g, p, mid)
                        {
                            line.insert(at, Vec3::new(mid.x, y, mid.z));
                            i += 1;
                        }
                    }
                }
                i += 1;
            }
            if !moved {
                break;
            }
        }
    }
}

/// How often a line is gone over to draw it tight, and how many of its corners.
const PASSES: usize = 6;
const CORNERS: usize = 12;

/// Where a line from `a` to `b` by way of a door is shortest. Doors run along x or along z.
fn crossing(a: Vec3, b: Vec3, l: Vec3, r: Vec3) -> Vec3 {
    let d = Vec2::new(r.x - l.x, r.z - l.z);
    let len = d.length();
    if len < 1e-5 {
        return l;
    }
    let dir = d / len;
    let part = |p: Vec3| {
        let v = Vec2::new(p.x - l.x, p.z - l.z);
        (v.dot(dir), v.perp_dot(dir).abs())
    };
    let ((ta, da), (tb, db)) = (part(a), part(b));
    let t = if da + db < 1e-5 { tb } else { (ta * db + tb * da) / (da + db) };
    l.lerp(r, (t / len).clamp(0.0, 1.0))
}

/// The corners of the shortest line from `from` to `to` through a run of doors, `to` included
/// (the "funnel").
fn pull(from: Vec3, to: Vec3, doors: &[(Vec3, Vec3)]) -> Vec<Vec3> {
    // Twice the area of a triangle on the ground: positive when `c` is to the left of `a`-`b`.
    let turn = |a: Vec3, b: Vec3, c: Vec3| (c.x - a.x) * (b.z - a.z) - (b.x - a.x) * (c.z - a.z);
    let same = |a: Vec3, b: Vec3| (a.x - b.x).abs() < 1e-5 && (a.z - b.z).abs() < 1e-5;
    let mut out: Vec<Vec3> = Vec::new();
    let door = |i: usize| doors.get(i).copied().unwrap_or((to, to));
    let (mut tip, mut l, mut r) = (from, from, from);
    let (mut li, mut ri) = (0, 0);
    let mut i = 0;
    // (Each restart moves the tip on to a later door, so this ends; the bound is for safety.)
    let mut budget = (doors.len() + 2) * (doors.len() + 2);
    while i <= doors.len() && budget > 0 {
        budget -= 1;
        let (nl, nr) = door(i);
        if turn(tip, r, nr) >= 0.0 {
            if same(tip, r) || turn(tip, l, nr) < 0.0 {
                (r, ri) = (nr, i);
            } else {
                out.push(l);
                tip = l;
                i = li + 1;
                (r, ri) = (tip, li);
                continue;
            }
        }
        if turn(tip, l, nl) <= 0.0 {
            if same(tip, l) || turn(tip, r, nl) > 0.0 {
                (l, li) = (nl, i);
            } else {
                out.push(r);
                tip = r;
                i = ri + 1;
                (l, li) = (tip, ri);
                continue;
            }
        }
        i += 1;
    }
    out.push(to);
    out.dedup_by(|a, b| same(*a, *b));
    if out.len() > 1 && same(out[0], from) {
        out.remove(0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_left_behind_are_dropped_and_made_again_the_same() {
        let mut w = World::new();
        velay_sim::setup(&mut w);
        crate::setup(&mut w);
        let e = w.spawn();
        w.set_json(e, "Transform", serde_json::json!({"translation": [0.0, -0.5, 0.0]})).unwrap();
        let shape = serde_json::json!({"type": "box", "half_extents": [200.0, 0.5, 200.0]});
        w.set_json(e, "Collider", serde_json::json!({ "shape": shape })).unwrap();
        velay_sim::physics::physics_sync(&mut w);
        let mut m = NavMap::default();
        m.update(&w);
        let p = Profile::new(0.3, 1.8, 0.35, 45.0);
        let (a, b) = (Vec3::new(-20.0, 0.0, 3.0), Vec3::new(20.0, 0.0, -9.0));
        let way = m.path(p, a, b);
        m.survey(p, Vec2::splat(-155.0), Vec2::splat(155.0), None, &mut |_, _, _, _, _| {});
        assert!(m.meshes[&p].tiles.len() > MANY_TILES);
        for _ in 0..2 * IDLE_LOOKS {
            m.update(&w);
            m.nearest(p, a, 1.0);
        }
        let left = m.meshes[&p].tiles.len();
        assert!((1..=4).contains(&left), "{left}");
        assert_eq!(m.path(p, a, b), way);
    }

    #[test]
    fn a_line_is_pulled_tight_around_corners() {
        let v = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        // Going -z, left is -x.
        let straight = pull(v(0.0, 0.0), v(0.0, -10.0), &[(v(-1.0, -5.0), v(1.0, -5.0))]);
        assert_eq!(straight, [v(0.0, -10.0)]);
        let right = pull(v(0.0, 0.0), v(0.0, -10.0), &[(v(2.0, -5.0), v(4.0, -5.0))]);
        assert_eq!(right, [v(2.0, -5.0), v(0.0, -10.0)]);
        let left = pull(v(0.0, 0.0), v(0.0, -10.0), &[(v(-4.0, -5.0), v(-2.0, -5.0))]);
        assert_eq!(left, [v(-2.0, -5.0), v(0.0, -10.0)]);
        let zigzag =
            pull(v(0.0, 0.0), v(0.0, -30.0), &[(v(2.0, -10.0), v(4.0, -10.0)), (v(-4.0, -20.0), v(-2.0, -20.0))]);
        assert_eq!(zigzag, [v(2.0, -10.0), v(-2.0, -20.0), v(0.0, -30.0)]);
    }

    #[test]
    fn a_door_is_crossed_where_the_way_is_shortest() {
        let v = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        assert_eq!(crossing(v(0.0, 0.0), v(4.0, -4.0), v(-9.0, -2.0), v(9.0, -2.0)), v(2.0, -2.0));
        assert_eq!(crossing(v(0.0, 0.0), v(4.0, -4.0), v(-9.0, -2.0), v(1.0, -2.0)), v(1.0, -2.0));
    }
}
