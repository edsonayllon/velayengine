//! Rigid-body physics on rapier3d.
//!
//! Agents describe physics with components ([`RigidBody`], [`Collider`], [`Velocity`],
//! [`PhysicsSettings`], [`Trigger`]); the rapier world is a runtime cache in the
//! [`PhysicsState`] resource that is rebuilt from those components whenever a world is cloned
//! or reset. Each tick:
//!
//! 1. [`physics_sync`] creates, rebuilds or removes rapier bodies and colliders to match the
//!    components, and pushes edited `Transform`s and `Velocity`s into rapier;
//! 2. the character controller moves characters against the synced world (see `character`);
//! 3. [`physics_step`] steps rapier, writes dynamic bodies back to `Transform` and `Velocity`,
//!    and turns sensor overlaps into trigger events.
//!
//! Determinism: rapier is built with `enhanced-determinism`, and bodies are always created and
//! visited in entity-id order, so the same world and inputs give the same hash every run.

use crate::events::emit;
use crate::util::{WorldPose, gq, gv, rpose, rv, world_pose};
use glam::{Mat4, Quat, Vec3};
use rapier3d::prelude::{
    ActiveCollisionTypes, ColliderBuilder, ColliderHandle, Group, InteractionGroups, InteractionTestMode, PhysicsWorld,
    RigidBodyBuilder, RigidBodyHandle, RigidBodyType, SharedShape,
};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use velay_core::kept::Same;
use velay_core::mesh::MeshData;
use velay_core::storage::SparseSet;
use velay_core::{Component, EntityId, MeshRenderer, MeshSource, Parent, Primitive, Tags, Time, Transform, World};

// ----- components -----

/// How a [`RigidBody`] moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    /// Moved by gravity, forces and collisions. Physics writes its `Transform` and `Velocity`.
    #[default]
    Dynamic,
    /// Never moves (floors, walls). Editing its `Transform` teleports it.
    Fixed,
    /// Moved by its `Transform` (animate it with `Waypoints`, `Spin`, `Bob`, ...) or by a
    /// `Velocity` component; pushes dynamic bodies but is not pushed back. Moving platforms, doors.
    Kinematic,
}

/// Makes this entity a physics body. Without a [`Collider`] on the same entity, an `auto`
/// collider fitted to its `MeshRenderer` is used, so `{"RigidBody": {}}` on a cube just works.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct RigidBody {
    pub kind: BodyKind,
    /// Mass in kg. `0` derives mass from the collider's volume and `density` instead.
    pub mass: f32,
    /// Slows linear motion over time (air drag). 0 = none.
    pub linear_damping: f32,
    /// Slows spinning over time. 0 = none.
    pub angular_damping: f32,
    /// Multiplies world gravity for this body (0 = floats, 2 = falls twice as hard).
    pub gravity_scale: f32,
    /// Prevents the body from rotating (useful for upright NPCs and pickups).
    pub lock_rotation: bool,
    /// Keeps the body in the XY plane, for 2D games: it never moves along Z and turns only
    /// about Z, whatever hits it. Give a `Sprite` body an explicit box or sphere `Collider`
    /// sized to its picture (an `auto` collider fits a mesh, not a sprite), and set
    /// `PhysicsSettings.gravity` to suit the world's units (at one unit per pixel, something
    /// like `[0, -1500, 0]`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flat: bool,
    /// Continuous collision detection: stops fast, small bodies tunnelling through thin walls.
    pub ccd: bool,
}
impl Component for RigidBody {
    const NAME: &'static str = "RigidBody";
}

impl Default for RigidBody {
    fn default() -> Self {
        RigidBody {
            kind: BodyKind::Dynamic,
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.05,
            gravity_scale: 1.0,
            lock_rotation: false,
            flat: false,
            ccd: false,
        }
    }
}

/// A collision shape. Sizes are in meters before the entity's `Transform.scale`, which is applied
/// on top (so a scaled cube's `auto` box matches what you see).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ColliderShape {
    /// Fits the entity's `MeshRenderer`: a primitive gets its matching shape (cube → box, sphere →
    /// ball, plane → thin box under the surface, capsule, cylinder, cone; torus → its mesh); a mesh
    /// asset (`{asset: "assets/x.glb"}`) gets its triangles like `mesh_from_renderer`. No mesh, or
    /// an asset that can't be read → a 1 m box. A `Terrain` gets its ground, a `Road` its surface,
    /// and everything a `Scatter` sets out its own shape.
    #[default]
    Auto,
    /// A box with the given half sizes (a 2×1×2 m box has half_extents [1, 0.5, 1]).
    Box {
        #[serde(default = "half3")]
        half_extents: [f32; 3],
    },
    Sphere {
        #[serde(default = "half")]
        radius: f32,
    },
    /// Upright (Y) capsule; `height` is the total height including the caps, like the primitive.
    Capsule {
        #[serde(default = "quarter")]
        radius: f32,
        #[serde(default = "one")]
        height: f32,
    },
    /// Upright (Y) cylinder of total `height`.
    Cylinder {
        #[serde(default = "half")]
        radius: f32,
        #[serde(default = "one")]
        height: f32,
    },
    /// The renderer's actual triangles: exact triangle mesh for fixed/kinematic bodies, convex
    /// hull for dynamic ones. Mesh assets (`.glb`/`.gltf`) are read from the project (the
    /// `AssetRoot`) and rebuilt when the file changes; a missing or unreadable file → a 1 m box.
    MeshFromRenderer,
    /// The smallest solid without hollows round these points, in metres from the entity's origin.
    Hull {
        #[serde(default)]
        points: Vec<[f32; 3]>,
    },
    /// A height grid for terrain, centred on the entity: `rows` × `cols` heights in meters,
    /// row-major, rows running along +Z and columns along +X, spanning `size` = [x, z] meters.
    /// Cheaper and more robust than a triangle mesh for large ground. Fixed bodies only.
    Heightfield {
        #[serde(default)]
        heights: Vec<f32>,
        #[serde(default)]
        rows: u32,
        #[serde(default)]
        cols: u32,
        #[serde(default = "size2")]
        size: [f32; 2],
    },
}

fn size2() -> [f32; 2] {
    [10.0, 10.0]
}

fn half() -> f32 {
    0.5
}
fn quarter() -> f32 {
    0.25
}
fn one() -> f32 {
    1.0
}
fn half3() -> [f32; 3] {
    [0.5; 3]
}

/// The collision shape and surface of this entity. On an entity with a `RigidBody` (or a
/// `CharacterController`) it belongs to that body; on a child of one it is attached to the
/// ancestor's body (compound shapes); otherwise it is a static collider (level geometry).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Collider {
    pub shape: ColliderShape,
    /// 0 = ice, 0.5 = default, 1 = rubber on concrete.
    pub friction: f32,
    /// Bounciness: 0 = no bounce, 1 = perfectly elastic.
    pub restitution: f32,
    /// Detects overlaps without blocking anything. Use with `Trigger` to get enter/exit events.
    pub sensor: bool,
    /// Bitmask of the collision layers this collider is on (default layer 1).
    pub layers: u32,
    /// Bitmask of the layers it collides with (default: all). Two colliders interact only if
    /// each one's `layers` intersects the other's `collides_with`.
    pub collides_with: u32,
    /// kg per cubic meter, used when the body's `mass` is 0 and for colliders on child entities.
    pub density: f32,
    /// Shift of the shape from the entity's origin, in local meters (e.g. [0, 0.9, 0] for a
    /// capsule whose entity origin is at the feet).
    pub offset: [f32; 3],
}
impl Component for Collider {
    const NAME: &'static str = "Collider";
}

impl Default for Collider {
    fn default() -> Self {
        Collider {
            shape: ColliderShape::Auto,
            friction: 0.5,
            restitution: 0.0,
            sensor: false,
            layers: 1,
            collides_with: u32::MAX,
            density: 1.0,
            offset: [0.0; 3],
        }
    }
}

/// Linear velocity (m/s) and angular velocity (rad/s, axis × speed) in world space. Physics writes
/// it for dynamic bodies every tick; setting it (e.g. `{"linear": [0, 8, 0]}`) launches the body.
/// On a kinematic body it moves the `Transform` each tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Velocity {
    pub linear: [f32; 3],
    pub angular: [f32; 3],
}
impl Component for Velocity {
    const NAME: &'static str = "Velocity";
}

/// World-wide physics settings. Put it on one entity (the lowest id wins if there are several);
/// without one, defaults apply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PhysicsSettings {
    /// Gravity acceleration in m/s² (default [0, -9.81, 0]).
    pub gravity: [f32; 3],
    /// Solver iterations per tick; raise for tall stacks, lower for speed.
    pub solver_iterations: u32,
    /// `false` freezes all physics (bodies keep their transforms).
    pub enabled: bool,
}
impl Component for PhysicsSettings {
    const NAME: &'static str = "PhysicsSettings";
}

impl Default for PhysicsSettings {
    fn default() -> Self {
        PhysicsSettings { gravity: [0.0, -9.81, 0.0], solver_iterations: 4, enabled: true }
    }
}

/// Turns this entity's collider into a sensor that emits events when bodies (dynamic, kinematic
/// or characters) enter or leave it. Uses the entity's `Collider` (forced to `sensor`) or an
/// `auto` one. Events: `{"kind": "trigger_enter", "name": "<trigger>", "data": {"other": "<name>"}}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Trigger {
    /// Only react to entities with this name or tag. Empty = any body.
    pub filter: String,
    /// Fire the enter event only the first time, then never again.
    pub once: bool,
    /// Event kind emitted on enter.
    pub enter_event: String,
    /// Event kind emitted on exit (empty = no exit events).
    pub exit_event: String,
    /// Set by the sim after a `once` trigger fired.
    pub fired: bool,
}
impl Component for Trigger {
    const NAME: &'static str = "Trigger";
}

impl Default for Trigger {
    fn default() -> Self {
        Trigger {
            filter: String::new(),
            once: false,
            enter_event: "trigger_enter".into(),
            exit_event: "trigger_exit".into(),
            fired: false,
        }
    }
}

// ----- runtime state -----

/// Everything that decides how a collider is built. When any of it changes the collider is
/// rebuilt; otherwise it is left alone (rebuilding every tick would lose contact caches).
#[derive(Clone, Debug, PartialEq)]
struct ColliderKey {
    collider: Collider,
    mesh: Option<MeshSource>,
    /// Modification time of the mesh asset the shape was built from, so editing the file
    /// rebuilds the collider (hot reload). `None` for primitives and non-mesh shapes.
    asset_stamp: Option<std::time::SystemTime>,
    scale: Vec3,
    sensor: bool,
    /// The ancestor body this collider is attached to and its pose relative to that body.
    parent: Option<(EntityId, Vec3, Quat)>,
    /// The owning body's mass when this is the body's own collider (0 = use density).
    mass: f32,
    dynamic: bool,
    lie: Lie,
}

/// What the land makes of an entity: the ground or the road it is, and the places it is scattered
/// over.
#[derive(Clone, Debug, Default, PartialEq)]
struct Lie {
    ground: Option<Same<velay_core::Ground>>,
    road: Option<Same<velay_core::spline::Laid>>,
    places: Option<Same<Vec<Mat4>>>,
}

impl Lie {
    fn of(world: &World, e: EntityId) -> Lie {
        Lie {
            ground: velay_core::ground(world, e).map(Same),
            road: velay_core::road(world, e).map(Same),
            places: velay_core::scattered(world, e).map(Same),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BodyEntry {
    pub handle: RigidBodyHandle,
    pub collider: ColliderHandle,
    cfg: RigidBody,
    pub kind: BodyKind,
    key: ColliderKey,
    /// The world pose last written to or read from the ECS; a different ECS value means an
    /// agent or system moved the entity, which then teleports the body.
    pub last_pose: (Vec3, Quat),
    last_vel: Option<Velocity>,
    asleep: bool,
}

#[derive(Clone, Debug)]
struct StaticEntry {
    handle: ColliderHandle,
    key: ColliderKey,
    last_pose: (Vec3, Quat),
}

/// A character run into something.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knock {
    pub who: EntityId,
    pub on: EntityId,
    pub force: f32,
    pub at: Vec3,
    /// Away from what it ran into.
    pub faces: Vec3,
}

/// The rapier world and the mapping from entities to rapier handles. Runtime only: it is not
/// saved or cloned with the world and is rebuilt from components when missing.
pub struct PhysicsState {
    /// The rapier world. Exposed for game code that needs queries (ray casts, overlaps).
    /// Collider `user_data` holds the owning entity id.
    pub rapier: PhysicsWorld,
    pub(crate) bodies: BTreeMap<EntityId, BodyEntry>,
    pub(crate) softs: BTreeMap<EntityId, crate::soft::SoftEntry>,
    statics: BTreeMap<EntityId, StaticEntry>,
    inside: BTreeSet<(EntityId, EntityId)>,
    /// How each body moved before this tick's step, where something listens for hits: its middle,
    /// its speed and its spin.
    before: FxHashMap<RigidBodyHandle, (Vec3, Vec3, Vec3)>,
    /// What the characters ran into this tick.
    pub(crate) knocks: Vec<Knock>,
    /// Asset file times, re-read at most every [`ASSET_POLL_TICKS`] per path (tick last checked).
    asset_stamps: BTreeMap<String, (u64, Option<std::time::SystemTime>)>,
}

/// How often (in ticks) the sim checks mesh asset files for changes.
const ASSET_POLL_TICKS: u64 = 30;

impl Default for PhysicsState {
    fn default() -> Self {
        PhysicsState {
            rapier: PhysicsWorld::new(),
            bodies: BTreeMap::new(),
            softs: BTreeMap::new(),
            statics: BTreeMap::new(),
            inside: BTreeSet::new(),
            before: FxHashMap::default(),
            knocks: Vec::new(),
            asset_stamps: BTreeMap::new(),
        }
    }
}

impl PhysicsState {
    /// The entity owning a collider.
    pub fn collider_entity(&self, h: ColliderHandle) -> Option<EntityId> {
        self.rapier.colliders.get(h).map(|c| EntityId(c.user_data as u64))
    }

    /// How fast a body's place `at` moved before this tick's step. (One that is moved by hand has the
    /// speed of its move.)
    pub(crate) fn speed_before(&self, body: Option<RigidBodyHandle>, at: Vec3) -> Vec3 {
        let Some(h) = body else { return Vec3::ZERO };
        match self.rapier.bodies.get(h) {
            Some(b) if b.is_kinematic() => gv(b.velocity_at_point(rv(at))),
            _ => self.before.get(&h).map_or(Vec3::ZERO, |(middle, v, spin)| *v + spin.cross(at - *middle)),
        }
    }

    /// The rapier body of an entity, if it has one.
    pub fn body_handle(&self, e: EntityId) -> Option<RigidBodyHandle> {
        self.bodies.get(&e).map(|b| b.handle)
    }

    /// Casts a ray and returns the first entity hit and the distance, ignoring sensors and
    /// `exclude`'s own body.
    pub fn ray_cast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        exclude: Option<EntityId>,
    ) -> Option<(EntityId, f32)> {
        let counts = |_: ColliderHandle, c: &rapier3d::prelude::Collider| solid(c);
        let mut filter = rapier3d::prelude::QueryFilter::new().exclude_sensors().predicate(&counts);
        if let Some(h) = exclude.and_then(|e| self.body_handle(e)) {
            filter = filter.exclude_rigid_body(h);
        }
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        let ray = rapier3d::prelude::Ray::new(rv(origin), rv(dir));
        let qp = self.rapier.query_pipeline_with_filter(filter);
        let (h, toi) = qp.cast_ray(&ray, max_dist, true)?;
        Some((self.collider_entity(h)?, toi))
    }

    /// The first solid collider a ray meets whose entity `counts`, within `max_dist`, and how far
    /// off it is. A collider the ray starts inside is what the ray's owner is made of, not
    /// something in its way, and is passed over. `dir` is a unit vector.
    pub(crate) fn first_hit(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        counts: &dyn Fn(EntityId) -> bool,
    ) -> Option<(EntityId, f32)> {
        let ray = rapier3d::prelude::Ray::new(rv(origin), rv(dir));
        let mut around: Vec<ColliderHandle> = Vec::new();
        loop {
            let wanted = |h: ColliderHandle, c: &rapier3d::prelude::Collider| {
                !around.contains(&h) && solid(c) && counts(EntityId(c.user_data as u64))
            };
            let filter = rapier3d::prelude::QueryFilter::new().exclude_sensors().predicate(&wanted);
            let (h, far) = self.rapier.query_pipeline_with_filter(filter).cast_ray(&ray, max_dist, true)?;
            if far > 0.0 {
                return Some((self.collider_entity(h)?, far));
            }
            around.push(h);
        }
    }

    /// Where a ray first meets a solid collider whose entity `counts`, and which way it faces there.
    fn surface(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        counts: &dyn Fn(EntityId) -> bool,
    ) -> Option<(Vec3, Vec3)> {
        let wanted =
            |_: ColliderHandle, c: &rapier3d::prelude::Collider| solid(c) && counts(EntityId(c.user_data as u64));
        let filter = rapier3d::prelude::QueryFilter::new().exclude_sensors().predicate(&wanted);
        let ray = rapier3d::prelude::Ray::new(rv(origin), rv(dir));
        let (_, hit) = self.rapier.query_pipeline_with_filter(filter).cast_ray_and_get_normal(&ray, max_dist, true)?;
        (hit.time_of_impact > 0.0).then(|| (origin + dir * hit.time_of_impact, gv(hit.normal)))
    }

    /// Whether `e` has a body that moves.
    pub(crate) fn moves(&self, e: EntityId) -> bool {
        self.bodies.get(&e).is_some_and(|b| b.kind != BodyKind::Fixed)
    }
}

/// Whether the collider of `h` is part of the figure `who`: its own, one that hangs from it, or the
/// character or moving body it hangs from.
fn is_own(world: &World, st: &PhysicsState, h: EntityId, who: EntityId) -> bool {
    use crate::steps::within;
    within(world, h, who) || ((st.moves(h) || world.has::<crate::CharacterController>(h)) && within(world, who, h))
}

/// The first solid thing a ray from `origin` along the unit vector `dir` meets within `far`, other
/// than the figure `who` and characters: where, and which way its surface faces. For feet that look
/// for ground, so there is none while the character they belong to is in the air.
pub fn touch_ray(world: &World, who: EntityId, origin: Vec3, dir: Vec3, far: f32) -> Option<(Vec3, Vec3)> {
    let st = world.resource::<PhysicsState>()?;
    let mut e = Some(who);
    for _ in 0..64 {
        let Some(at) = e else { break };
        if world.get::<crate::CharacterState>(at).is_some_and(|c| !c.grounded) {
            return None;
        }
        e = world.get::<Parent>(at).map(|p| p.entity);
    }
    let counts = |h: EntityId| !world.has::<crate::CharacterController>(h) && !is_own(world, st, h, who);
    st.surface(origin, dir, far, &counts)
}

/// Where a ball that went from `from` to `at` has to be to have passed through nothing solid but the
/// figure `who`, and which way it is pushed. `None` when it is clear. For limbs that lie on things.
pub fn touch_push(world: &World, who: EntityId, from: Vec3, at: Vec3, radius: f32) -> Option<(Vec3, Vec3)> {
    let st = world.resource::<PhysicsState>()?;
    let counts = |h: EntityId| !is_own(world, st, h, who);
    let (mut p, mut pushed) = (at, None);
    // Ground made of a mesh or a height map has no inside, only sides: what has gone through is
    // found by the way it went.
    if let Some(way) = (at - from).try_normalize()
        && let Some((on, faces)) = st.surface(from, way, from.distance(at), &counts)
    {
        let faces = if faces.dot(way) > 0.0 { -faces } else { faces };
        p = at + faces * ((on - at).dot(faces) + radius);
        pushed = Some(faces);
    }
    let wanted = |_: ColliderHandle, c: &rapier3d::prelude::Collider| solid(c) && counts(EntityId(c.user_data as u64));
    let filter = rapier3d::prelude::QueryFilter::new().exclude_sensors().predicate(&wanted);
    // Out of one thing can be into another: a floor and a wall.
    for _ in 0..3 {
        let qp = st.rapier.query_pipeline_with_filter(filter);
        // Looked for further than the ball reaches: from deep inside, the way out is long.
        let Some((_, on)) = qp.project_point(rv(p), radius.max(2.0), false) else { break };
        let near = gv(on.point);
        let away = if on.is_inside { near - p } else { p - near };
        if !on.is_inside && away.length() >= radius {
            break;
        }
        let Some(faces) = away.try_normalize() else { break };
        p = near + faces * (radius + 1e-4);
        pushed = Some(faces);
    }
    pushed.map(|faces| (p, faces))
}

/// Runs `f` with the physics state taken out of the world, so `f` can borrow both.
pub(crate) fn with_state<R>(world: &mut World, f: impl FnOnce(&mut World, &mut PhysicsState) -> R) -> R {
    let mut state = world.take_resource::<PhysicsState>().unwrap_or_default();
    let r = f(world, &mut state);
    world.insert_resource(state);
    r
}

/// Set in a collider's `user_data`, over its entity's id: rays and characters go through it.
pub(crate) const THROUGH: u128 = 1 << 64;

/// Whether a collider stops rays and characters.
pub(crate) fn solid(c: &rapier3d::prelude::Collider) -> bool {
    c.user_data & THROUGH == 0
}

pub(crate) fn settings(world: &World) -> PhysicsSettings {
    let s = world.view::<PhysicsSettings>();
    s.iter().min_by_key(|(e, _)| *e).map(|(_, s)| s.clone()).unwrap_or_default()
}

// ----- shapes -----

fn max_xz(s: Vec3) -> f32 {
    s.x.abs().max(s.z.abs())
}

fn pos(v: f32) -> f32 {
    v.abs().max(0.001)
}

fn capsule(radius: f32, height: f32, s: Vec3) -> SharedShape {
    let r = pos(radius * max_xz(s));
    let h = height * s.y.abs();
    let half = (h * 0.5 - r).max(0.0);
    if half <= 0.0 { SharedShape::ball(r) } else { SharedShape::capsule_y(half, r) }
}

fn mesh_shape(mesh: &MeshData, s: Vec3, dynamic: bool) -> Option<SharedShape> {
    let pts: Vec<_> = mesh.positions.iter().map(|p| rv(Vec3::from_array(*p) * s)).collect();
    if dynamic {
        SharedShape::convex_hull(&pts)
    } else {
        let idx: Vec<[u32; 3]> = mesh.indices.as_chunks::<3>().0.to_vec();
        // Fixing internal edges stops characters and balls catching on the seams between
        // triangles of walkable ground.
        SharedShape::trimesh_with_flags(pts, idx, rapier3d::parry::shape::TriMeshFlags::FIX_INTERNAL_EDGES).ok()
    }
}

/// The triangles of a mesh asset, through `velay_assets`' cache (one parse per file version).
fn asset_mesh(root: Option<&std::path::Path>, key: &str) -> Option<std::sync::Arc<MeshData>> {
    velay_assets::load_mesh(&velay_assets::resolve(root, key)).ok()
}

fn heightfield(heights: &[f32], rows: u32, cols: u32, size: [f32; 2], s: Vec3) -> Option<SharedShape> {
    let (r, c) = (rows as usize, cols as usize);
    if r < 2 || c < 2 || heights.len() != r * c || heights.iter().any(|h| !h.is_finite()) {
        log::warn!(
            "heightfield needs rows, cols >= 2 and rows*cols finite heights (got {rows}x{cols}, {} heights)",
            heights.len()
        );
        return None;
    }
    // parry wants rows along Z and columns along X, column-major: element (i, j) at i + j * rows.
    let mut data = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            data[i + j * r] = heights[i * c + j];
        }
    }
    let grid = rapier3d::parry::utils::Array2::new(r, c, data);
    let scale = Vec3::new(pos(size[0] * s.x), s.y, pos(size[1] * s.z));
    Some(SharedShape::heightfield(grid, rv(scale)))
}

fn unit_box(s: Vec3) -> SharedShape {
    SharedShape::cuboid(pos(0.5 * s.x), pos(0.5 * s.y), pos(0.5 * s.z))
}

/// Half thickness of the slab that stands in for a plane (see [`offset_of`]).
const PLANE_HALF_THICKNESS: f32 = 0.05;

/// Builds the shape, centered on its own origin (see [`offset_of`] for where it sits). Mesh
/// assets resolve against `root` (the project's `AssetRoot`).
fn build_shape(key: &ColliderKey, root: Option<&std::path::Path>) -> SharedShape {
    let s = key.scale;
    if let Some(places) = &key.lie.places {
        return scattered_shape(key, &places.0, root);
    }
    if matches!(key.collider.shape, ColliderShape::Auto | ColliderShape::MeshFromRenderer) && !key.dynamic {
        if let Some(Same(g)) = &key.lie.ground {
            return heightfield(&g.heights, g.rows as u32, g.cols as u32, g.size, s).unwrap_or_else(|| unit_box(s));
        }
        if let Some(Same(r)) = &key.lie.road {
            return mesh_shape(&r.mesh, s, false).unwrap_or_else(|| unit_box(s));
        }
    }
    let prim = match &key.mesh {
        Some(MeshSource::Primitive(p)) => Some(p),
        _ => None,
    };
    if let ColliderShape::Heightfield { heights, rows, cols, size } = &key.collider.shape {
        if key.dynamic {
            log::warn!("heightfield colliders can't move; a dynamic body gets a 1 m box instead");
            return unit_box(s);
        }
        return heightfield(heights, *rows, *cols, *size, s).unwrap_or_else(|| unit_box(s));
    }
    if let (ColliderShape::Auto | ColliderShape::MeshFromRenderer, Some(MeshSource::Asset { asset })) =
        (&key.collider.shape, &key.mesh)
    {
        return asset_mesh(root, asset).and_then(|m| mesh_shape(&m, s, key.dynamic)).unwrap_or_else(|| unit_box(s));
    }
    match (&key.collider.shape, prim) {
        (ColliderShape::Box { half_extents: h }, _) => {
            SharedShape::cuboid(pos(h[0] * s.x), pos(h[1] * s.y), pos(h[2] * s.z))
        }
        (ColliderShape::Hull { points }, _) => {
            let points: Vec<_> = points.iter().map(|p| rv(Vec3::from_array(*p) * s)).collect();
            SharedShape::convex_hull(&points).unwrap_or_else(|| {
                log::warn!("a hull collider needs at least four points that aren't all in one plane");
                unit_box(s)
            })
        }
        (ColliderShape::Sphere { radius }, _) => SharedShape::ball(pos(radius * s.abs().max_element())),
        (ColliderShape::Capsule { radius, height }, _) => capsule(*radius, *height, s),
        (ColliderShape::Cylinder { radius, height }, _) => {
            SharedShape::cylinder(pos(height * 0.5 * s.y), pos(radius * max_xz(s)))
        }
        (ColliderShape::MeshFromRenderer, Some(p)) => {
            mesh_shape(&MeshData::from_primitive(p), s, key.dynamic).unwrap_or_else(|| unit_box(s))
        }
        (ColliderShape::Auto, Some(p)) => match *p {
            Primitive::Cube { size } => {
                SharedShape::cuboid(pos(size[0] * 0.5 * s.x), pos(size[1] * 0.5 * s.y), pos(size[2] * 0.5 * s.z))
            }
            Primitive::Sphere { radius } => SharedShape::ball(pos(radius * s.abs().max_element())),
            // A zero-thickness plane is a poor collider; use a 10 cm slab whose top is the plane.
            Primitive::Plane { size } => {
                SharedShape::cuboid(pos(size[0] * 0.5 * s.x), PLANE_HALF_THICKNESS, pos(size[1] * 0.5 * s.z))
            }
            Primitive::Capsule { radius, height } => capsule(radius, height, s),
            Primitive::Cylinder { radius, height } => {
                SharedShape::cylinder(pos(height * 0.5 * s.y), pos(radius * max_xz(s)))
            }
            Primitive::Cone { radius, height } => SharedShape::cone(pos(height * 0.5 * s.y), pos(radius * max_xz(s))),
            Primitive::Torus { .. } => {
                mesh_shape(&MeshData::from_primitive(p), s, key.dynamic).unwrap_or_else(|| unit_box(s))
            }
        },
        // No mesh at all (assets and heightfields returned above).
        (ColliderShape::Auto | ColliderShape::MeshFromRenderer, None) | (ColliderShape::Heightfield { .. }, _) => {
            unit_box(s)
        }
    }
}

/// The most things of one `Scatter` that are solid: what a wood has, not what a meadow has.
const MOST_SCATTERED: usize = 20_000;

/// One shape made of a scatter's many. Each is what its entity would have by itself, at its own
/// place and size.
fn scattered_shape(key: &ColliderKey, places: &[Mat4], root: Option<&std::path::Path>) -> SharedShape {
    if places.len() > MOST_SCATTERED {
        log::warn!("only the first {MOST_SCATTERED} of {} scattered things are solid", places.len());
    }
    // Sizes a sixteenth apart, so that a wood has a few dozen shapes and not thousands.
    let mut sizes: BTreeMap<u32, (SharedShape, Vec3)> = BTreeMap::new();
    let parts = places.iter().take(MOST_SCATTERED).map(|m| {
        let (size, turned, at) = m.to_scale_rotation_translation();
        let step = (size.x * 16.0).round().max(1.0) as u32;
        let (shape, offset) = sizes.entry(step).or_insert_with(|| {
            // (As for a moving body: a shape made of shapes takes no loose triangles.)
            let one = ColliderKey {
                scale: key.scale * (step as f32 / 16.0),
                dynamic: true,
                lie: Lie::default(),
                ..key.clone()
            };
            (build_shape(&one, root), offset_of(&one))
        });
        (rpose(at * key.scale + turned * *offset, turned), shape.clone())
    });
    SharedShape::compound(parts.collect())
}

/// The collider for `key`, plus its offset from the entity origin in local (scaled) meters, which
/// the caller composes with the attachment pose.
fn collider_builder(key: &ColliderKey, e: EntityId, root: Option<&std::path::Path>) -> (ColliderBuilder, Vec3) {
    let c = &key.collider;
    let shape = build_shape(key, root);
    let groups = InteractionGroups::new(
        Group::from_bits_retain(c.layers),
        Group::from_bits_retain(c.collides_with),
        InteractionTestMode::And,
    );
    let mut b = ColliderBuilder::new(shape)
        .friction(c.friction.max(0.0))
        .restitution(c.restitution.max(0.0))
        .sensor(key.sensor)
        .collision_groups(groups)
        .user_data(e.0 as u128);
    if key.mass > 0.0 {
        b = b.mass(key.mass);
    } else {
        b = b.density(c.density.max(0.0));
    }
    if key.sensor {
        // Sensors must also notice kinematic bodies (characters, platforms), not just dynamic ones.
        b = b.active_collision_types(
            ActiveCollisionTypes::default()
                | ActiveCollisionTypes::KINEMATIC_FIXED
                | ActiveCollisionTypes::KINEMATIC_KINEMATIC,
        );
    }
    (b, offset_of(key))
}

/// Where the shape sits relative to the entity origin: the agent's `offset` plus any shape-specific
/// shift (a plane's slab hangs below its surface).
fn offset_of(key: &ColliderKey) -> Vec3 {
    // Each of a scatter's things has its own offset already.
    if key.lie.places.is_some() {
        return Vec3::ZERO;
    }
    let plane = matches!(
        (&key.collider.shape, &key.mesh),
        (ColliderShape::Auto, Some(MeshSource::Primitive(Primitive::Plane { .. })))
    );
    let extra = if plane { Vec3::new(0.0, -PLANE_HALF_THICKNESS, 0.0) } else { Vec3::ZERO };
    Vec3::from_array(key.collider.offset) * key.scale + extra
}

fn static_pose(wp: &WorldPose, offset: Vec3) -> rapier3d::math::Pose {
    rpose(wp.translation + wp.rotation * offset, wp.rotation)
}

// ----- sync -----

fn body_type(kind: BodyKind) -> RigidBodyType {
    match kind {
        BodyKind::Dynamic => RigidBodyType::Dynamic,
        BodyKind::Fixed => RigidBodyType::Fixed,
        BodyKind::Kinematic => RigidBodyType::KinematicPositionBased,
    }
}

/// Walks up `Parent` links from `e` looking for an entity with a physics body. Returns it and
/// `e`'s pose relative to it (product of the local transforms in between, so it stays exact
/// while the body moves).
fn body_ancestor(
    transforms: &SparseSet<Transform>,
    parents: &SparseSet<Parent>,
    bodies: &BTreeMap<EntityId, BodyEntry>,
    e: EntityId,
) -> Option<(EntityId, Mat4)> {
    let mut rel = transforms.get(e).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY);
    let mut cur = e;
    for _ in 0..64 {
        let p = parents.get(cur)?.entity;
        if p == cur {
            return None;
        }
        if bodies.contains_key(&p) {
            return Some((p, rel));
        }
        rel = transforms.get(p).map(|t| t.matrix()).unwrap_or(Mat4::IDENTITY) * rel;
        cur = p;
    }
    None
}

/// System: makes the rapier world match the physics components.
pub fn physics_sync(world: &mut World) {
    with_state(world, sync);
}

fn sync(world: &mut World, st: &mut PhysicsState) {
    let s = settings(world);
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    st.rapier.gravity = rv(Vec3::from_array(s.gravity));
    st.rapier.integration_parameters.dt = dt;
    st.rapier.integration_parameters.num_solver_iterations = s.solver_iterations.max(1) as usize;

    integrate_kinematic_velocities(world, dt);
    let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);

    let rbs = world.view::<RigidBody>();
    let ccs = world.view::<crate::character::CharacterController>();
    let cols = world.view::<Collider>();
    let trig = world.view::<Trigger>();
    let meshes = world.view::<MeshRenderer>();
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let vels = world.view::<Velocity>();
    let PhysicsState { rapier, bodies, statics, asset_stamps, .. } = st;
    // The colliders that are new or have been moved this tick.
    let mut fresh = Vec::new();
    // The file time of a mesh asset a collider is built from (checked every ASSET_POLL_TICKS).
    let mut stamp_of = |collider: &Collider, mesh: Option<&MeshSource>| -> Option<std::time::SystemTime> {
        let (ColliderShape::Auto | ColliderShape::MeshFromRenderer, Some(MeshSource::Asset { asset })) =
            (&collider.shape, mesh)
        else {
            return None;
        };
        if let Some(&(checked, stamp)) = asset_stamps.get(asset)
            && tick.wrapping_sub(checked) < ASSET_POLL_TICKS
        {
            return stamp;
        }
        let stamp = velay_assets::file_stamp(&velay_assets::resolve(root.as_deref(), asset));
        asset_stamps.insert(asset.clone(), (tick, stamp));
        stamp
    };

    // Bodies whose components went away (or whose entity was despawned).
    let gone: Vec<EntityId> = bodies
        .keys()
        .copied()
        .filter(|e| (!rbs.contains(*e) && !ccs.contains(*e)) || crate::soft::is_soft(world, *e))
        .collect();
    for e in gone {
        let b = bodies.remove(&e).unwrap();
        rapier.remove_body_with_colliders(b.handle, true);
        // Child colliders went with the body; drop their entries so they get re-attached.
        statics.retain(|_, c| c.key.parent.is_none_or(|(p, _, _)| p != e));
    }

    let mut candidates: Vec<EntityId> = rbs.entities().iter().chain(ccs.entities()).copied().collect();
    candidates.sort_unstable();
    candidates.dedup();
    candidates.retain(|e| !crate::soft::is_soft(world, *e));

    for e in candidates {
        let is_char = ccs.contains(e);
        let cfg = rbs.get(e).cloned().unwrap_or_default();
        let kind = if is_char { BodyKind::Kinematic } else { cfg.kind };
        let wp = world_pose(&transforms, &parents, e);
        let collider = cols.get(e).cloned().unwrap_or_else(|| match is_char {
            // Characters default to a 1.8 m capsule standing on the entity origin (feet), rather
            // than fitting whatever mesh they show.
            true => Collider {
                shape: ColliderShape::Capsule { radius: 0.3, height: 1.8 },
                offset: [0.0, 0.9, 0.0],
                ..Default::default()
            },
            false => Collider::default(),
        });
        let mesh = meshes.get(e).map(|m| m.mesh.clone());
        let key = ColliderKey {
            sensor: collider.sensor || trig.contains(e),
            asset_stamp: stamp_of(&collider, mesh.as_ref()),
            mesh,
            scale: wp.scale,
            parent: None,
            mass: if kind == BodyKind::Dynamic { cfg.mass } else { 0.0 },
            dynamic: kind == BodyKind::Dynamic,
            // (What falls and turns is a shape of its own, not the land.)
            lie: if kind == BodyKind::Dynamic || is_char { Lie::default() } else { Lie::of(world, e) },
            collider,
        };

        let mut keep_vel = None;
        if let Some(entry) = bodies.get_mut(&e) {
            if entry.cfg == cfg && entry.kind == kind && entry.key == key {
                update_body(rapier, entry, &wp, vels.get(e));
                continue;
            }
            // Configuration changed: rebuild, carrying the motion over.
            let old = bodies.remove(&e).unwrap();
            if let Some(b) = rapier.bodies.get(old.handle) {
                keep_vel = Some(Velocity { linear: gv(b.linvel()).to_array(), angular: gv(b.angvel()).to_array() });
            }
            rapier.remove_body_with_colliders(old.handle, true);
            statics.retain(|_, c| c.key.parent.is_none_or(|(p, _, _)| p != e));
        }

        if kind == BodyKind::Dynamic && (world.has::<velay_core::Terrain>(e) || world.has::<velay_core::Road>(e)) {
            let name = world.name(e).map_or_else(|| e.to_string(), String::from);
            log::warn!("{name} is land and can't fall: take its RigidBody off, or make it kind \"fixed\"");
        }
        let vel = in_plane(&cfg, vels.get(e).copied().or(keep_vel).unwrap_or_default());
        let mut rb = RigidBodyBuilder::new(body_type(kind))
            .pose(rpose(wp.translation, wp.rotation))
            .linear_damping(cfg.linear_damping.max(0.0))
            .angular_damping(cfg.angular_damping.max(0.0))
            .gravity_scale(cfg.gravity_scale)
            .ccd_enabled(cfg.ccd)
            .user_data(e.0 as u128);
        if kind == BodyKind::Dynamic {
            rb = rb.linvel(rv(Vec3::from_array(vel.linear))).angvel(rv(Vec3::from_array(vel.angular)));
        }
        if cfg.flat {
            rb = rb.enabled_translations(true, true, false).enabled_rotations(false, false, true);
        }
        if cfg.lock_rotation || is_char {
            rb = rb.lock_rotations();
        }
        let handle = rapier.insert_body(rb);
        let (b, offset) = collider_builder(&key, e, root.as_deref());
        let collider = rapier.insert_collider(b.translation(rv(offset)), Some(handle));
        bodies.insert(
            e,
            BodyEntry {
                handle,
                collider,
                cfg,
                kind,
                key,
                last_pose: (wp.translation, wp.rotation),
                last_vel: vels.get(e).copied(),
                asleep: false,
            },
        );
        fresh.push(collider);
    }

    // Colliders without their own body: attached to an ancestor's body, or static.
    let mut wanted: Vec<EntityId> = cols.entities().iter().chain(trig.entities()).copied().collect();
    wanted.sort_unstable();
    wanted.dedup();
    wanted.retain(|e| !bodies.contains_key(e) && !crate::soft::is_soft(world, *e));
    // A scatter that found nowhere to stand has nothing to run into.
    wanted.retain(|e| velay_core::scattered(world, *e).is_none_or(|p| !p.is_empty()));
    let wanted_set: BTreeSet<EntityId> = wanted.iter().copied().collect();
    let gone: Vec<EntityId> = statics.keys().copied().filter(|e| !wanted_set.contains(e)).collect();
    for e in gone {
        let c = statics.remove(&e).unwrap();
        rapier.remove_collider(c.handle);
    }
    for e in wanted {
        let collider = cols.get(e).cloned().unwrap_or_default();
        let ancestor = body_ancestor(&transforms, &parents, bodies, e);
        let wp = world_pose(&transforms, &parents, e);
        let (scale, parent) = match ancestor {
            Some((p, rel)) => {
                let (sc, r, t) = rel.to_scale_rotation_translation();
                (sc * bodies[&p].key.scale, Some((p, t * bodies[&p].key.scale, r)))
            }
            None => (wp.scale, None),
        };
        let mesh = meshes.get(e).map(|m| m.mesh.clone());
        let key = ColliderKey {
            sensor: collider.sensor || trig.contains(e),
            asset_stamp: stamp_of(&collider, mesh.as_ref()),
            mesh,
            scale,
            parent,
            mass: 0.0,
            dynamic: parent.is_some_and(|(p, _, _)| bodies[&p].kind == BodyKind::Dynamic),
            lie: Lie::of(world, e),
            collider,
        };
        if let Some(entry) = statics.get_mut(&e) {
            if entry.key == key {
                if parent.is_none() && !wp.approx_eq_tr(entry.last_pose.0, entry.last_pose.1) {
                    if let Some(c) = rapier.colliders.get_mut(entry.handle) {
                        c.set_position(static_pose(&wp, offset_of(&entry.key)));
                    }
                    entry.last_pose = (wp.translation, wp.rotation);
                    fresh.push(entry.handle);
                }
                continue;
            }
            let old = statics.remove(&e).unwrap();
            rapier.remove_collider(old.handle);
        }
        let (b, offset) = collider_builder(&key, e, root.as_deref());
        let handle = match parent {
            // Attached: the pose relative to the ancestor body, then the collider's own offset.
            Some((p, t, r)) => rapier.insert_collider(b.position(rpose(t + r * offset, r)), Some(bodies[&p].handle)),
            None => rapier.insert_collider(b.position(static_pose(&wp, offset)), None),
        };
        statics.insert(e, StaticEntry { handle, key, last_pose: (wp.translation, wp.rotation) });
        fresh.push(handle);
    }

    drop((rbs, ccs, cols, trig, meshes, transforms, parents, vels));
    // New colliders only enter rapier's query structures during a step: they are put there now, so
    // that the character controller and ray casts see them this tick. (Not by a whole pass of
    // collision detection: that knows nothing of the simulation's islands, and fails rapier's own
    // checks, a panic in a development build, where a new body touches another.)
    for handle in fresh {
        if let Some(c) = rapier.colliders.get(handle) {
            rapier.broad_phase.set_aabb(&rapier.integration_parameters, handle, c.compute_aabb());
        }
    }
}

fn update_body(rapier: &mut PhysicsWorld, entry: &mut BodyEntry, wp: &WorldPose, vel: Option<&Velocity>) {
    let Some(body) = rapier.bodies.get_mut(entry.handle) else { return };
    if !wp.approx_eq_tr(entry.last_pose.0, entry.last_pose.1) {
        match entry.kind {
            BodyKind::Kinematic => body.set_next_kinematic_position(rpose(wp.translation, wp.rotation)),
            _ => body.set_position(rpose(wp.translation, wp.rotation), true),
        }
        entry.last_pose = (wp.translation, wp.rotation);
        entry.asleep = false;
    }
    if entry.kind == BodyKind::Dynamic
        && let Some(v) = vel
        && Some(*v) != entry.last_vel
    {
        let set = in_plane(&entry.cfg, *v);
        body.set_linvel(rv(Vec3::from_array(set.linear)), true);
        body.set_angvel(rv(Vec3::from_array(set.angular)), true);
        entry.last_vel = Some(*v);
        entry.asleep = false;
    }
}

/// A velocity as a body may take it: a `flat` body's has nothing along Z and turns only about Z.
/// Locked axes stop forces and contacts, not a velocity handed to the body, so that is cut here.
fn in_plane(cfg: &RigidBody, v: Velocity) -> Velocity {
    if !cfg.flat {
        return v;
    }
    Velocity { linear: [v.linear[0], v.linear[1], 0.0], angular: [0.0, 0.0, v.angular[2]] }
}

/// Kinematic bodies with a `Velocity` move their `Transform` by it (moving platforms, conveyors).
fn integrate_kinematic_velocities(world: &mut World, dt: f32) {
    let rbs = world.view::<RigidBody>();
    let vels = world.view::<Velocity>();
    let mut transforms = world.view_mut::<Transform>();
    // Filter before sorting: dynamic bodies all carry a Velocity, kinematic ones are few.
    let mut kinematic: Vec<EntityId> = vels
        .entities()
        .iter()
        .copied()
        .filter(|&e| rbs.get(e).is_some_and(|rb| rb.kind == BodyKind::Kinematic))
        .collect();
    kinematic.sort_unstable();
    for e in kinematic {
        let v = vels.get(e).unwrap();
        let Some(t) = transforms.get_mut(e) else { continue };
        t.translation += Vec3::from_array(v.linear) * dt;
        let w = Vec3::from_array(v.angular);
        if w != Vec3::ZERO {
            t.rotation = (Quat::from_scaled_axis(w * dt) * t.rotation).normalize();
        }
    }
}

// ----- saving -----

mod saved;

// ----- step -----

/// System: advances rapier one tick, writes dynamic bodies back, and emits trigger events.
pub fn physics_step(world: &mut World) {
    if !settings(world).enabled {
        return;
    }
    with_state(world, step);
}

fn step(world: &mut World, st: &mut PhysicsState) {
    st.before.clear();
    if !world.view::<crate::Impact>().is_empty() || !world.view::<crate::Breakable>().is_empty() {
        st.before.extend(st.bodies.values().filter_map(|b| {
            let body = st.rapier.bodies.get(b.handle).filter(|b| b.is_dynamic())?;
            Some((b.handle, (gv(body.center_of_mass()), gv(body.linvel()), gv(body.angvel()))))
        }));
    }
    st.rapier.step();

    {
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let mut vels = world.view_mut::<Velocity>();
        for (&e, entry) in st.bodies.iter_mut() {
            if entry.kind != BodyKind::Dynamic {
                continue;
            }
            let Some(body) = st.rapier.bodies.get(entry.handle) else { continue };
            let sleeping = body.is_sleeping();
            if sleeping && entry.asleep {
                continue;
            }
            entry.asleep = sleeping;
            let p = body.position();
            let (t, r) = (gv(p.translation), gq(p.rotation));
            if (t, r) != entry.last_pose {
                crate::util::set_world_tr(&mut transforms, &parents, e, t, r);
                entry.last_pose = (t, r);
            }
            let v = Velocity { linear: gv(body.linvel()).to_array(), angular: gv(body.angvel()).to_array() };
            if entry.last_vel != Some(v) {
                vels.insert(e, v);
                entry.last_vel = Some(v);
            }
        }
    }

    triggers(world, st);
}

fn passes(filter: &str, world: &World, tags: &SparseSet<Tags>, other: EntityId) -> bool {
    filter.is_empty()
        || world.name(other) == Some(filter)
        || tags.get(other).is_some_and(|t| t.0.iter().any(|x| x == filter))
}

fn triggers(world: &mut World, st: &mut PhysicsState) {
    let mut now = BTreeSet::new();
    {
        let trig = world.view::<Trigger>();
        if trig.is_empty() && st.inside.is_empty() {
            return;
        }
        let softs = world.view::<crate::SoftBody>();
        let enters = |e: EntityId| st.bodies.contains_key(&e) || softs.contains(e);
        for (h1, h2, intersecting) in st.rapier.narrow_phase.intersection_pairs() {
            if !intersecting {
                continue;
            }
            let (Some(a), Some(b)) = (st.collider_entity(h1), st.collider_entity(h2)) else { continue };
            // Overlaps with level geometry (static colliders) aren't interesting entries.
            if trig.contains(a) && enters(b) {
                now.insert((a, b));
            }
            if trig.contains(b) && enters(a) {
                now.insert((b, a));
            }
        }
    }
    let entered: Vec<_> = now.difference(&st.inside).copied().collect();
    let exited: Vec<_> = st.inside.difference(&now).copied().collect();
    st.inside = now;

    let mut out = Vec::new();
    {
        let tags = world.view::<Tags>();
        let mut trig = world.view_mut::<Trigger>();
        for (t, other) in entered {
            let Some(tr) = trig.get_mut(t) else { continue };
            if !passes(&tr.filter, world, &tags, other) || (tr.once && tr.fired) || tr.enter_event.is_empty() {
                continue;
            }
            tr.fired = true;
            out.push((tr.enter_event.clone(), t, other));
        }
        for (t, other) in exited {
            let Some(tr) = trig.get(t) else { continue };
            if !passes(&tr.filter, world, &tags, other) || tr.exit_event.is_empty() || tr.once {
                continue;
            }
            out.push((tr.exit_event.clone(), t, other));
        }
    }
    for (kind, t, other) in out {
        let other_name = world.name(other).map(String::from);
        emit(world, kind, Some(t), json!({"other": other_name, "other_id": other}));
    }
}
