//! Things that bend: [`Cloth`] and [`SoftBody`]. rapier works them out with the rest of the physics;
//! where each of their points is is kept in [`SoftState`], so that a world that is cloned or
//! saved goes on from where it was.

use crate::physics::{Collider, PhysicsState, THROUGH, settings, with_state};
use crate::util::{WorldPose, gv, rv, set_world_tr, sorted, world_pose};
use glam::{Mat3, Mat4, Quat, Vec3};
use rapier3d::prelude::{
    ColliderBuilder, Group, InteractionGroups, InteractionTestMode, SoftBodyBuilder, SoftBodyCellModel, SoftBodyHandle,
    SpringCoefficients,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::cloth::Cloth;
use velay_core::mesh::MeshData;
use velay_core::noise::noise;
use velay_core::{
    AssetRoot, Component, EntityId, Environment, MeshGeometry, MeshRenderer, MeshSource, Parent, Time, Transform,
    Weather, World, place_of,
};

/// Makes the entity's mesh soft: jelly, a cushion, a tyre, a rubber duck. It falls, squashes where it
/// lands, bounces and comes back to its shape. Its `Transform` goes with it, so other things can
/// follow it or hang on it. In place of a `RigidBody`; a `Collider` on the entity sets its
/// `friction`, `restitution` and layers (its shape is always its mesh's own). The mesh should be
/// closed, without holes; one that isn't is taken for the box round it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SoftBody {
    /// Kilograms. Much heavier things that come fast go right through a light soft one: give a
    /// cushion that is to catch a rock some of the rock's weight.
    pub mass: f32,
    /// How soft: 0 hard rubber, 0.5 jelly, 1 a half empty water balloon.
    pub softness: f32,
    /// How many cells it is cut into along its longest side, 2 to 12. More bends more finely and
    /// costs by the cube: each soft body costs as much as some hundred rigid ones until it lies
    /// still, so have few of them moving at once.
    pub detail: u32,
    /// How quickly its wobbling dies away: 0 for long (a rubber ball), 0.5 jelly, 1 at once.
    pub damping: f32,
    /// Multiplies gravity for it.
    pub gravity_scale: f32,
}

impl Default for SoftBody {
    fn default() -> Self {
        SoftBody { mass: 1.0, softness: 0.5, detail: 4, damping: 0.5, gravity_scale: 1.0 }
    }
}

impl Component for SoftBody {
    const NAME: &'static str = "SoftBody";
}

/// Where each point of a [`Cloth`] or [`SoftBody`] is and how it moves, in the world. Kept by the
/// simulation; take it away to have the thing start over from its own shape.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct SoftState {
    pub at: Vec<[f32; 3]>,
    pub going: Vec<[f32; 3]>,
    /// The place the entity had with them: `[x, y, z]` and a rotation as `[x, y, z, w]`.
    pub placed: [f32; 3],
    pub turned: [f32; 4],
}

impl Component for SoftState {
    const NAME: &'static str = "SoftState";
}

/// What a soft thing is made of: when any of it changes it is made anew.
#[derive(Clone, Debug, PartialEq)]
struct SoftKey {
    cloth: Option<Cloth>,
    body: Option<SoftBody>,
    collider: Option<Collider>,
    mesh: Option<MeshSource>,
    stamp: Option<std::time::SystemTime>,
    scale: Vec3,
}

/// A soft thing in the physics.
#[derive(Clone, Debug)]
pub(crate) struct SoftEntry {
    handle: SoftBodyHandle,
    key: SoftKey,
    /// Its points as it was made, in the entity's own space with its scale.
    rest: Vec<Vec3>,
    /// The mesh it draws, and which point of its skin each vertex is.
    drawn: MeshData,
    skin: Vec<u32>,
    /// How far under what is drawn its skin lies, in metres.
    under: f32,
    /// What was last written to the world: something else there now was put there by someone.
    written: Option<SoftState>,
    asleep: bool,
    /// Where its held points were last put.
    held: Option<Mat4>,
}

/// How far the place of a cloth may go in a tick and still pull it along, in metres; further, all of it
/// is taken there.
const JUMP: f32 = 1.5;

fn collider(own: Option<&Collider>, e: EntityId, through: bool) -> ColliderBuilder {
    let c = own.cloned().unwrap_or_default();
    let groups = InteractionGroups::new(
        Group::from_bits_retain(c.layers),
        Group::from_bits_retain(c.collides_with),
        InteractionTestMode::And,
    );
    ColliderBuilder::ball(0.5)
        .friction(c.friction.max(0.0))
        .restitution(c.restitution.max(0.0))
        .collision_groups(groups)
        .user_data(e.0 as u128 | if through { THROUGH } else { 0 })
}

/// A cloth's points through `place`, and how they hold together.
fn cloth(c: &Cloth, own: Option<&Collider>, e: EntityId, place: Mat4) -> SoftBodyBuilder {
    let [cols, rows] = c.points();
    let id = |col: usize, row: usize| (row * cols + col) as u32;
    let at: Vec<Vec3> = c.laid_out().iter().map(|p| place.transform_point3(*p)).collect();
    let (mut edges, mut bends) = (Vec::new(), Vec::new());
    for row in 0..rows {
        for col in 0..cols {
            let (right, down) = (col + 1 < cols, row + 1 < rows);
            if right {
                edges.push([id(col, row), id(col + 1, row)]);
            }
            if down {
                edges.push([id(col, row), id(col, row + 1)]);
            }
            if right && down {
                edges.push([id(col, row), id(col + 1, row + 1)]);
                edges.push([id(col + 1, row), id(col, row + 1)]);
            }
            if col + 2 < cols {
                bends.push([id(col, row), id(col + 2, row)]);
            }
            if row + 2 < rows {
                bends.push([id(col, row), id(col, row + 2)]);
            }
        }
    }
    let one = at[0].distance(at[1]).min(at[0].distance(at[cols]));
    let area = at[0].distance(at[cols - 1]) * at[0].distance(at[(rows - 1) * cols]);
    let mut b = SoftBodyBuilder::new(at.iter().map(|p| rv(*p)).collect())
        .edges(edges)
        .bend_edges(bends)
        .surface(c.triangles())
        .pinned_particles(c.held())
        .mass((area * c.weight.max(0.001)).max(1e-4))
        .particle_radius((c.thickness.max(0.002)).min(one * 0.5))
        // Air slows a cloth more than anything else that falls.
        .linear_damping(0.4)
        .surface_collider(collider(own, e, true));
    let give = c.stretch.clamp(0.0, 1.0);
    b.material.edge_softness = SpringCoefficients::new(60.0 * (1.0 - give) + 2.0 * give, 1.0);
    b.material.bend_softness = SpringCoefficients::new(0.4 + 20.0 * c.stiff.clamp(0.0, 1.0).powi(2), 1.0);
    b
}

/// The points of a mesh that are apart, each once, its triangles by those, and which each vertex is.
fn welded(m: &MeshData, scale: Vec3) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<u32>) {
    let size = m.positions.iter().fold(1e-6f32, |a, p| a.max(Vec3::from_array(*p).abs().max_element()));
    let mut known: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut at = Vec::new();
    let which: Vec<u32> = (m.positions.iter())
        .map(|p| {
            let key = p.map(|v| (v / size * 100_000.0).round() as i64);
            *known.entry(key).or_insert_with(|| {
                at.push(Vec3::from_array(*p) * scale);
                at.len() as u32 - 1
            })
        })
        .collect();
    let tris = (m.indices.as_chunks::<3>().0.iter())
        .map(|t| t.map(|i| which[i as usize]))
        .filter(|[a, b, c]| a != b && b != c && a != c)
        .collect();
    (at, tris, which)
}

/// `m` with its edges longer than `most` (with its scale) split, so that it can bend: a cube has only
/// its corners. An edge is split alike on both its sides, so it doesn't come apart.
fn refined(m: &MeshData, scale: Vec3, most: f32) -> MeshData {
    let mut m = MeshData {
        positions: m.positions.clone(),
        normals: m.normals.clone(),
        uvs: m.uvs.clone(),
        colors: m.colors.clone(),
        indices: m.indices.clone(),
        ..Default::default()
    };
    for _ in 0..8 {
        if m.positions.len() > 20_000 {
            break;
        }
        let mut middle: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut out = Vec::with_capacity(m.indices.len() * 2);
        for t in m.indices.as_chunks::<3>().0.iter().copied() {
            let place = |i: u32| Vec3::from_array(m.positions[i as usize]) * scale;
            let long = [0, 1, 2].map(|k| place(t[k]).distance(place(t[(k + 1) % 3])) > most);
            let mut half = |k: usize| {
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *middle.entry((a, b)).or_insert_with(|| {
                    let mid =
                        |v: &[[f32; 3]]| (Vec3::from_array(v[a as usize]) + Vec3::from_array(v[b as usize])) * 0.5;
                    let at = mid(&m.positions).to_array();
                    m.positions.push(at);
                    if m.normals.len() == m.positions.len() - 1 {
                        let n = mid(&m.normals).normalize_or(Vec3::Y).to_array();
                        m.normals.push(n);
                    }
                    if m.uvs.len() == m.positions.len() - 1 {
                        let (p, q) = (m.uvs[a as usize], m.uvs[b as usize]);
                        m.uvs.push([(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5]);
                    }
                    if m.colors.len() == m.positions.len() - 1 {
                        let c = mid(&m.colors).to_array();
                        m.colors.push(c);
                    }
                    m.positions.len() as u32 - 1
                })
            };
            match long.iter().filter(|l| **l).count() {
                0 => out.extend(t),
                3 => {
                    let [x, y, z] = [half(0), half(1), half(2)];
                    out.extend([t[0], x, z, x, t[1], y, z, y, t[2], x, y, z]);
                }
                n => {
                    // Turned so that the first edge is the only long one, or the third the only short.
                    let k = (0..3).find(|k| if n == 1 { long[*k] } else { !long[(*k + 2) % 3] }).unwrap();
                    let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                    let x = half(k);
                    if n == 1 {
                        out.extend([a, x, c, x, b, c]);
                    } else {
                        let y = half((k + 1) % 3);
                        out.extend([x, b, y, a, x, y, a, y, c]);
                    }
                }
            }
        }
        m.indices = out;
        if middle.is_empty() {
            break;
        }
    }
    m
}

/// How long a cell of it is.
fn cell_of(s: &SoftBody, m: &MeshData, scale: Vec3) -> f32 {
    let (lo, hi) = m.bounds();
    ((hi - lo) * scale.abs()).max_element().max(1e-3) / s.detail.clamp(2, 12) as f32
}

/// A soft body of mesh `m`, in the entity's own space with its scale.
fn body(
    s: &SoftBody,
    own: Option<&Collider>,
    e: EntityId,
    m: &MeshData,
    scale: Vec3,
) -> (SoftBodyBuilder, Vec<u32>, f32) {
    let (skin, tris, which) = welded(m, scale);
    let (lo, hi) = skin.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let size = (hi - lo).max(Vec3::splat(1e-3));
    let cell = cell_of(s, m, scale);
    let points: Vec<_> = skin.iter().map(|p| rv(*p)).collect();
    let filled = SoftBodyBuilder::volumetric(&points, &tris, cell).filter(|b| b.positions.len() < 6000);
    // It keeps this far from what it meets, or it would be pressed through too easily; so its skin
    // lies that much under what is seen, and `soft_write` puts it back.
    let under = (cell * 0.15).min(size.min_element() * 0.15);
    let outward = outward(&skin, &tris);
    let points = points.iter().zip(&outward).map(|(p, n)| *p - rv(*n * under)).collect();
    let filled = filled.unwrap_or_else(|| {
        let n = (size / cell).round().max(Vec3::ONE).as_uvec3() + 1;
        SoftBodyBuilder::cuboid(rv((lo + hi) * 0.5), rv(size * 0.5), n.x as usize, n.y as usize, n.z as usize)
    });
    // As stiff as makes its own weight squash it by so much of its height, whatever its size and mass.
    let mass = s.mass.max(1e-3);
    let sag = 0.004 * velay_core::exact::powf(50.0, s.softness.clamp(0.0, 1.0));
    let volume = (size.x * size.y * size.z * 0.6).max(1e-9);
    let damping = s.damping.clamp(0.0, 1.0);
    let mut b = filled
        .skin(points, tris)
        // (What it shows is what lies on the ground, not the cells round it.)
        .skin_collision(true)
        .particle_radius(under)
        .mass(mass)
        .cell_model(SoftBodyCellModel::Corotational)
        .gravity_scale(s.gravity_scale)
        .linear_damping(0.02)
        .surface_collider(collider(own, e, false));
    b.material.young_modulus = mass / volume * 9.81 * size.y / sag;
    b.material.poisson_ratio = 0.4;
    b.material.elastic_damping_ratio = 0.05 + damping;
    b.material.deformation_damping = damping * 4.0;
    (b, which, under)
}

/// Which way each point of a skin faces.
fn outward(at: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; at.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| at[i as usize]);
        let n = (b - a).cross(c - a);
        t.iter().for_each(|i| out[*i as usize] += n);
    }
    out.iter().map(|n| n.normalize_or_zero()).collect()
}

fn key_of(world: &World, e: EntityId, root: Option<&std::path::Path>) -> SoftKey {
    let cloth = world.get::<Cloth>(e);
    let mesh = if cloth.is_some() { None } else { world.get::<MeshRenderer>(e).map(|m| m.mesh) };
    let stamp = match &mesh {
        Some(MeshSource::Asset { asset }) => velay_assets::file_stamp(&velay_assets::resolve(root, asset)),
        _ => None,
    };
    let scale = pose(world, e).scale;
    let body = if cloth.is_some() { None } else { world.get::<SoftBody>(e) };
    SoftKey { cloth, body, collider: world.get::<Collider>(e), mesh, stamp, scale }
}

/// The place of `e` without its scale, which its points have in them.
fn stand(world: &World, e: EntityId) -> Mat4 {
    let p = pose(world, e);
    Mat4::from_rotation_translation(p.rotation, p.translation)
}

fn pose(world: &World, e: EntityId) -> WorldPose {
    world_pose(&world.view::<Transform>(), &world.view::<Parent>(), e)
}

/// Whether `e` is worked out here and not as a rigid thing.
pub(crate) fn is_soft(world: &World, e: EntityId) -> bool {
    world.has::<Cloth>(e) || world.has::<SoftBody>(e)
}

/// System: makes the soft things in the physics match the world's, moves what holds them, and blows
/// on them.
pub fn soft_sync(world: &mut World) {
    let none = world.view::<Cloth>().is_empty() && world.view::<SoftBody>().is_empty();
    let left = !world.view::<SoftState>().is_empty();
    if none && !left && world.resource::<PhysicsState>().is_none_or(|s| s.softs.is_empty()) {
        return;
    }
    with_state(world, sync);
}

fn sync(world: &mut World, st: &mut PhysicsState) {
    let mut all = sorted(&world.view::<Cloth>());
    all.extend(sorted(&world.view::<SoftBody>()));
    all.sort_unstable();
    all.dedup();
    let gone: Vec<EntityId> = st.softs.keys().copied().filter(|e| all.binary_search(e).is_err()).collect();
    for e in gone {
        let old = st.softs.remove(&e).unwrap();
        st.rapier.remove_soft_body(old.handle);
    }
    // What is no longer soft is drawn by its own mesh again.
    let states = sorted(&world.view::<SoftState>());
    for e in states.into_iter().filter(|e| all.binary_search(e).is_err()) {
        world.remove::<SoftState>(e);
        world.remove::<MeshGeometry>(e);
    }
    let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
    for e in all {
        let mut key = key_of(world, e, root.as_deref());
        // (Taken out of a turned parent's matrix, a scale differs in its last digits each time.)
        if let Some(old) = st.softs.get(&e).map(|s| s.key.scale)
            && old.abs_diff_eq(key.scale, old.abs().max_element() * 1e-4)
        {
            key.scale = old;
        }
        let place = stand(world, e);
        if st.softs.get(&e).is_none_or(|s| s.key != key) {
            if let Some(old) = st.softs.remove(&e) {
                st.rapier.remove_soft_body(old.handle);
                if old.key.cloth.is_some() != key.cloth.is_some() || old.key.mesh != key.mesh {
                    world.remove::<SoftState>(e);
                }
            }
            st.softs.insert(e, make(world, &mut st.rapier, e, key, place, root.as_deref()));
        }
        let entry = st.softs.get_mut(&e).unwrap();
        let known = world.get::<SoftState>(e);
        let Some(soft) = st.rapier.soft_bodies.get_mut(entry.handle) else { continue };
        if known != entry.written {
            // Made anew, or put elsewhere by hand: its points are where the world says.
            entry.asleep = false;
            match known.filter(|k| k.at.len() == soft.num_particles() && k.going.len() == k.at.len()) {
                Some(k) => {
                    for (i, (p, v)) in k.at.iter().zip(&k.going).enumerate() {
                        soft.set_particle_position(i, rv(Vec3::from_array(*p)));
                        soft.set_particle_velocity(i, rv(Vec3::from_array(*v)));
                    }
                    entry.written = Some(k);
                }
                None => {
                    for (i, p) in entry.rest.iter().enumerate() {
                        soft.set_particle_position(i, rv(place.transform_point3(*p)));
                        soft.set_particle_velocity(i, rv(Vec3::ZERO));
                    }
                    entry.written = None;
                }
            }
        }
        if let Some(w) = &entry.written {
            let was = Mat4::from_rotation_translation(Quat::from_array(w.turned), Vec3::from_array(w.placed));
            let (_, r, t) = place.to_scale_rotation_translation();
            let moved = t.distance(Vec3::from_array(w.placed));
            let carried = match entry.key.cloth {
                Some(_) => moved > JUMP,
                None => moved > 1e-4 || r.angle_between(Quat::from_array(w.turned)) > 1e-3,
            };
            if carried {
                let by = place * was.inverse();
                for i in 0..soft.num_particles() {
                    let (p, v) = (gv(soft.particle_position(i)), gv(soft.particle_velocity(i)));
                    soft.set_particle_position(i, rv(by.transform_point3(p)));
                    soft.set_particle_velocity(i, rv(by.transform_vector3(v)));
                }
                soft.wake_up();
                entry.asleep = false;
            }
        }
        if let Some(c) = &entry.key.cloth
            && !(entry.asleep && entry.held == Some(place))
        {
            entry.held = Some(place);
            for i in c.held() {
                soft.set_particle_kinematic_target(i as usize, rv(place.transform_point3(entry.rest[i as usize])));
            }
        }
        if let Some(c) = &entry.key.cloth {
            blow(world, c, soft);
        }
    }
}

fn make(
    world: &World,
    rapier: &mut rapier3d::prelude::PhysicsWorld,
    e: EntityId,
    key: SoftKey,
    place: Mat4,
    root: Option<&std::path::Path>,
) -> SoftEntry {
    let own = key.collider.as_ref();
    let (mut b, drawn, skin, under) = match (&key.cloth, &key.body) {
        (Some(c), _) => (cloth(c, own, e, Mat4::from_scale(key.scale)), MeshData::default(), Vec::new(), 0.0),
        (None, s) => {
            let mesh = match &key.mesh {
                Some(MeshSource::Primitive(p)) => MeshData::from_primitive(p),
                Some(MeshSource::Asset { asset }) => match velay_assets::load_mesh(&velay_assets::resolve(root, asset))
                {
                    Ok(m) => (*m).clone(),
                    Err(err) => {
                        log::warn!("{}: {err:#}; it is soft as a box", world.name(e).unwrap_or("a SoftBody"));
                        MeshData::from_primitive(&velay_core::Primitive::Cube { size: [1.0; 3] })
                    }
                },
                None => MeshData::from_primitive(&velay_core::Primitive::Cube { size: [1.0; 3] }),
            };
            let s = s.clone().unwrap_or_default();
            let mesh = refined(&mesh, key.scale, cell_of(&s, &mesh, key.scale) * 0.75);
            let (b, which, under) = body(&s, own, e, &mesh, key.scale);
            (b, mesh, which, under)
        }
    };
    let rest: Vec<Vec3> = b.positions.iter().map(|p| gv(*p)).collect();
    // It is made where it stands, so that nothing between there and the origin is in its way.
    b.positions.iter_mut().for_each(|p| *p = rv(place.transform_point3(gv(*p))));
    if let Some((points, _)) = &mut b.skin {
        points.iter_mut().for_each(|p| *p = rv(place.transform_point3(gv(*p))));
    }
    let handle = rapier.insert_soft_body(b);
    let (_, r, t) = place.to_scale_rotation_translation();
    let written = SoftState { placed: t.to_array(), turned: r.to_array(), ..Default::default() };
    SoftEntry { handle, key, rest, drawn, skin, under, written: Some(written), asleep: false, held: None }
}

/// The wind on a cloth: each patch is pushed the way it faces, by as much as it stands in the wind's
/// way, so it billows and flaps.
fn blow(world: &World, c: &Cloth, soft: &mut rapier3d::prelude::SoftBody) {
    let air = world.view::<Environment>().values().first().map(|v| v.wind.clone()).unwrap_or_default();
    let gusts = world.view::<Weather>().values().first().map_or(0.0, |w| w.now.gusts.max(0.0));
    let force = air.strength.max(0.0) * (1.0 + gusts) * c.wind.max(0.0) * 4.0;
    if force <= 0.0 {
        return;
    }
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let heading = air.heading_deg.to_radians();
    let toward = Vec3::new(velay_core::exact::cos(heading), 0.0, velay_core::exact::sin(heading));
    let n = soft.num_particles();
    let mass = (soft.mass() / n as f32).max(1e-6);
    let mut push = vec![Vec3::ZERO; n];
    for t in c.triangles() {
        let [a, b, d] = t.map(|i| gv(soft.particle_position(i as usize)));
        let v = t.map(|i| gv(soft.particle_velocity(i as usize))).iter().sum::<Vec3>() / 3.0;
        let faces = (b - a).cross(d - a);
        let (area, Some(faces)) = (faces.length() * 0.5, faces.try_normalize()) else { continue };
        // Gusts travel with the wind.
        let at = (a + b + d) / 3.0;
        // (At a pace of their own: were it the wind's, any change of it would shift them all at once.)
        let (along, across) = (at.dot(toward) - air.clock * 4.0, at.dot(toward.cross(Vec3::Y)) + at.y);
        let gust = 1.0 + 0.55 * noise(71, along * 0.35, across * 0.3) + 0.35 * noise(72, along * 1.3, across * 0.9);
        let swirl = Vec3::Y * noise(73, along * 0.6, across * 0.6)
            + toward.cross(Vec3::Y) * noise(74, along * 0.5, across * 0.7);
        let past = toward * force * gust + swirl * force * 0.35 - v;
        let through = past.dot(faces);
        // Never more than takes all of the wind's way out of it, or a light cloth would be thrown about.
        let dv =
            (0.8 * area * through.abs() * through / (mass * 3.0) * dt).clamp(-through.abs() * 0.3, through.abs() * 0.3);
        for i in t {
            push[i as usize] += faces * dv / 2.0;
        }
    }
    let held = c.held();
    for (i, p) in push.into_iter().enumerate() {
        if held.binary_search(&(i as u32)).is_err() {
            let v = soft.particle_velocity(i);
            soft.set_particle_velocity(i, v + rv(p));
        }
    }
}

/// How `now` is turned from `rest`, both about their middles, starting from the turn it had.
fn turn_of(rest: &[Vec3], from: Vec3, now: &[Vec3], to: Vec3, was: Quat) -> Quat {
    let mut a = Mat3::ZERO;
    for (r, n) in rest.iter().zip(now) {
        let (r, n) = (*r - from, *n - to);
        a += Mat3::from_cols(n * r.x, n * r.y, n * r.z);
    }
    let mut q = was;
    for _ in 0..12 {
        let r = Mat3::from_quat(q);
        let twist = r.x_axis.cross(a.x_axis) + r.y_axis.cross(a.y_axis) + r.z_axis.cross(a.z_axis);
        let hold = (r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis)).abs() + 1e-9;
        let by = twist / hold;
        if by.length_squared() < 1e-12 {
            break;
        }
        q = (Quat::from_scaled_axis(by) * q).normalize();
    }
    q
}

/// System: writes where the soft things have come to into the world.
pub fn soft_write(world: &mut World) {
    if !settings(world).enabled || world.resource::<PhysicsState>().is_none_or(|s| s.softs.is_empty()) {
        return;
    }
    with_state(world, |world, st| {
        let mut lost = Vec::new();
        for (&e, entry) in st.softs.iter_mut() {
            let Some(soft) = st.rapier.soft_bodies.get(entry.handle) else { continue };
            let asleep = soft.is_sleeping();
            if asleep && entry.asleep {
                continue;
            }
            entry.asleep = asleep;
            let now: Vec<Vec3> = soft.particle_positions().map(gv).collect();
            if !soft.is_enabled() || now.iter().any(|p| !p.is_finite()) {
                // Squeezed past all bearing, it starts over; rapier has turned it off by now, so it is
                // made anew.
                world.remove::<SoftState>(e);
                lost.push(e);
                continue;
            }
            let mut place = stand(world, e);
            let mesh = match &entry.key.cloth {
                Some(c) => {
                    let back = place_of(world, e).inverse();
                    let own: Vec<Vec3> = now.iter().map(|p| back.transform_point3(*p)).collect();
                    c.sheet(&own)
                }
                None => {
                    let n = now.len().max(1) as f32;
                    let from = entry.rest.iter().sum::<Vec3>() / n;
                    let to = now.iter().sum::<Vec3>() / n;
                    let (_, was, _) = place.to_scale_rotation_translation();
                    let turned = turn_of(&entry.rest, from, &now, to, was);
                    let at = to - turned * from;
                    {
                        let parents = world.view::<Parent>();
                        let mut transforms = world.view_mut::<Transform>();
                        set_world_tr(&mut transforms, &parents, e, at, turned);
                    }
                    place = stand(world, e);
                    let back = place_of(world, e).inverse();
                    let mut skin: Vec<Vec3> = (soft.cluster(0).and_then(|c| c.mesh(0)))
                        .map(|m| m.vertex_positions(soft).map(gv).collect())
                        .unwrap_or_default();
                    if skin.len() > entry.skin.iter().max().map_or(0, |i| *i as usize) {
                        let tris: Vec<[u32; 3]> = (entry.drawn.indices.as_chunks::<3>().0.iter())
                            .map(|t| t.map(|i| entry.skin[i as usize]))
                            .collect();
                        let faces = outward(&skin, &tris);
                        skin.iter_mut().zip(faces).for_each(|(p, n)| *p += n * entry.under);
                    }
                    skin.iter_mut().for_each(|p| *p = back.transform_point3(*p));
                    skinned(&entry.drawn, &entry.skin, &skin)
                }
            };
            let version = world.get::<MeshGeometry>(e).map_or(1, |g| g.version + 1);
            let MeshData { positions, normals, uvs, colors, indices, .. } = mesh;
            world.insert(e, MeshGeometry { positions, normals, uvs, colors, indices, version, smooth_deg: 0.0 });
            let (_, r, t) = place.to_scale_rotation_translation();
            let state = SoftState {
                at: now.iter().map(|p| p.to_array()).collect(),
                going: soft.particle_velocities().map(|v| gv(v).to_array()).collect(),
                placed: t.to_array(),
                turned: r.to_array(),
            };
            entry.written = Some(state.clone());
            world.insert(e, state);
        }
        for e in lost {
            let old = st.softs.remove(&e).unwrap();
            st.rapier.remove_soft_body(old.handle);
        }
    });
}

/// The drawn mesh with its vertices where the skin's points are.
fn skinned(drawn: &MeshData, which: &[u32], skin: &[Vec3]) -> MeshData {
    let at = |v: usize| skin.get(which[v] as usize).copied().unwrap_or(Vec3::from_array(drawn.positions[v]));
    let mut faces = vec![Vec3::ZERO; drawn.positions.len()];
    for t in drawn.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| at(i as usize));
        let n = (b - a).cross(c - a);
        t.iter().for_each(|i| faces[*i as usize] += n);
    }
    MeshData {
        positions: (0..drawn.positions.len()).map(|v| at(v).to_array()).collect(),
        normals: (faces.iter().zip(&drawn.normals))
            .map(|(n, old)| n.try_normalize().map_or(*old, |n| n.to_array()))
            .collect(),
        uvs: drawn.uvs.clone(),
        colors: drawn.colors.clone(),
        indices: drawn.indices.clone(),
        ..Default::default()
    }
}
