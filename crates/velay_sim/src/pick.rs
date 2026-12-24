//! Picking: which entity, which triangle and where on it a ray or a screen position lands.
//!
//! Picking runs on the CPU against the same meshes the renderer draws (`MeshRenderer`
//! primitives and mesh assets), so it works headless, in playtests and inside `Schedule::step`,
//! and gives the same answer on every run. Skinned meshes are tested in their rest pose; shadow
//! catchers (invisible receivers) and hidden renderers never pick.

use glam::{Mat4, Quat, Vec2, Vec3};
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::sync::{Arc, Mutex, OnceLock};
use velay_core::mesh::MeshData;
use velay_core::{
    Camera, Cloth, EntityId, MeshGeometry, MeshRenderer, MeshSource, Primitive, Road, Terrain, World, global_transforms,
};

/// A ray in world space. `dir` is normalized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    /// A ray from `origin` along `dir` (normalized here; a zero `dir` points down -Z).
    pub fn new(origin: Vec3, dir: Vec3) -> Ray {
        Ray { origin, dir: dir.normalize_or(Vec3::NEG_Z) }
    }
}

/// Where a ray landed.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    pub entity: EntityId,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The hit point in world space.
    pub point: [f32; 3],
    /// The triangle's world-space normal, facing the ray.
    pub normal: [f32; 3],
    /// Distance along the ray, in meters.
    pub distance: f32,
    /// The triangle's index in the mesh.
    pub triangle: u32,
    /// The mesh's texture coordinates at the hit point.
    pub uv: [f32; 2],
    /// For a `Cube` primitive, the face that was hit: `+x`, `-x`, `+y`, `-y`, `+z` or `-z` (in
    /// the entity's own axes).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face: Option<&'static str>,
    /// The hit is on a `Sprite`, not a mesh: `uv` is then where on the picture's box it
    /// landed, `[0, 0]` its top-left corner to `[1, 1]` its bottom-right as it is drawn.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sprite: bool,
}

/// The faces of [`velay_core::mesh::cube`] in the order it builds them, two triangles each.
const CUBE_FACES: [&str; 6] = ["+x", "-x", "+y", "-y", "+z", "-z"];

/// The ray through a screen position seen from a camera at `eye` with `rotation` (looking down its
/// -Z) and a vertical field of view. `pos` is in pixels from the top-left of a `screen`-sized view.
pub fn screen_ray(eye: Vec3, rotation: Quat, fov_y_deg: f32, pos: [f32; 2], screen: [f32; 2]) -> Ray {
    let (w, h) = (screen[0].max(1.0), screen[1].max(1.0));
    let ndc = Vec2::new(pos[0] / w * 2.0 - 1.0, 1.0 - pos[1] / h * 2.0);
    let t = (fov_y_deg.to_radians() * 0.5).tan();
    let local = Vec3::new(ndc.x * t * (w / h), ndc.y * t, -1.0);
    Ray::new(eye, rotation * local)
}

/// The ray through a screen position for an orthographic camera whose screen height shows
/// `height` world units (`Camera::ortho_height`): it starts on the camera's plane, under the
/// position, and runs straight along the camera's -Z, parallel to every other.
pub fn screen_ray_ortho(eye: Vec3, rotation: Quat, height: f32, pos: [f32; 2], screen: [f32; 2]) -> Ray {
    let (w, h) = (screen[0].max(1.0), screen[1].max(1.0));
    let ndc = Vec2::new(pos[0] / w * 2.0 - 1.0, 1.0 - pos[1] / h * 2.0);
    let local = Vec3::new(ndc.x * height * 0.5 * (w / h), ndc.y * height * 0.5, 0.0);
    Ray::new(eye + rotation * local, rotation * Vec3::NEG_Z)
}

/// The ray through a screen position from the world's first active [`Camera`]. `None` when the
/// world has no active camera (the renderer's auto-framed view is a preview, not a game camera).
pub fn camera_ray(world: &World, pos: [f32; 2], screen: [f32; 2]) -> Option<Ray> {
    let cams = world.view::<Camera>();
    let (e, cam) = cams.iter().find(|(_, c)| c.active)?;
    let m = global_transforms(world).get(&e).copied().unwrap_or(Mat4::IDENTITY);
    let (_, rot, pos3) = m.to_scale_rotation_translation();
    // The lens for this screen (a framed camera's depends on its shape), then the lens shift
    // undone: the ray goes through the point as the unshifted lens saw it.
    let aspect = screen[0].max(1.0) / screen[1].max(1.0);
    let unshift =
        |shift: [f32; 2]| [pos[0] - shift[0] * screen[0].max(1.0) * 0.5, pos[1] + shift[1] * screen[1].max(1.0) * 0.5];
    if cam.ortho_height > 0.0 {
        let (height, shift) = velay_core::ortho_lens(cam.ortho_height, cam.shift, cam.frame, aspect);
        return Some(screen_ray_ortho(pos3, rot, height, unshift(shift), screen));
    }
    let (fov, shift) = cam.lens(aspect);
    Some(screen_ray(pos3, rot, fov.to_degrees(), unshift(shift), screen))
}

/// The topmost `Sprite` drawn under a screen position, seen from the world's first active
/// [`Camera`]: the one a player would say they tapped. A sprite's whole box counts, clear texels
/// included. `image_size` gives a texture path's pixel size (as `velay_ui::sprite_quads` takes).
pub fn sprite_at(
    world: &World,
    pos: [f32; 2],
    screen: [f32; 2],
    image_size: &mut dyn FnMut(&str) -> Option<(u32, u32)>,
) -> Option<Hit> {
    if world.view::<velay_core::Sprite>().is_empty() {
        return None;
    }
    let (w, h) = (screen[0].max(1.0), screen[1].max(1.0));
    let vp = velay_ui::camera_view_proj(world, w, h)?;
    let quads = velay_ui::sprite_quads(world, vp, w, h, image_size);
    let q = quads.iter().rev().find(|q| q.contains(pos[0], pos[1]))?;
    // Where on the picture, in its own upright axes.
    let (s, c) = q.angle.sin_cos();
    let (dx, dy) = (pos[0] - q.centre[0], pos[1] - q.centre[1]);
    let uv = [(dx * c + dy * s) / q.size[0] + 0.5, (dy * c - dx * s) / q.size[1] + 0.5];
    // Where the pointer's ray meets the sprite's plane.
    let m = global_transforms(world).get(&q.entity).copied().unwrap_or(Mat4::IDENTITY);
    let at = m.w_axis.truncate();
    let ray = camera_ray(world, pos, screen)?;
    let mut normal = m.z_axis.truncate().normalize_or(Vec3::Z);
    if normal.dot(ray.dir) > 0.0 {
        normal = -normal;
    }
    let facing = normal.dot(ray.dir);
    let distance =
        if facing.abs() > 1e-6 { (at - ray.origin).dot(normal) / facing } else { (at - ray.origin).dot(ray.dir) };
    Some(Hit {
        entity: q.entity,
        name: world.name(q.entity).map(str::to_string),
        point: (ray.origin + ray.dir * distance).into(),
        normal: normal.into(),
        distance,
        triangle: 0,
        uv,
        face: None,
        sprite: true,
    })
}

/// A hit so far: how far, what, which triangle, where, which way it faces, its uv, whether on a cube.
type Best = (f32, EntityId, u32, Vec3, Vec3, Vec2, bool);

/// The nearest visible mesh along `ray` within `max_distance`. The ray's start is taken for the eye: what
/// `DrawDistance` leaves out from there isn't hit, and a `Billboard` is hit as it is seen from there
/// (unless the ray is one of an orthographic camera's, which all run its way). Ties go to the lower entity id, so
/// the answer never depends on storage order.
pub fn raycast(world: &World, ray: Ray, max_distance: f32) -> Option<Hit> {
    let globals = global_transforms(world);
    let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
    let renderers = world.view::<MeshRenderer>();
    let mut best: Option<Best> = None;
    let (ranges, parents) = (world.view::<velay_core::DrawDistance>(), world.view::<velay_core::Parent>());
    let (billboards, transforms) = (world.view::<velay_core::Billboard>(), world.view::<velay_core::Transform>());
    let impostors = world.view::<velay_core::Impostor>();
    let flat = (!ranges.is_empty() || !billboards.is_empty() || !impostors.is_empty()) && {
        let cams = world.view::<Camera>();
        cams.iter().find(|(_, c)| c.active).filter(|(_, c)| c.ortho_height > 0.0).is_some_and(|(e, _)| {
            let m = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
            m.transform_vector3(Vec3::NEG_Z).normalize_or_zero().dot(ray.dir) > 0.99999
        })
    };
    let viewer = velay_core::Viewer { eye: ray.origin, forward: ray.dir, ortho: flat };
    // Ground and roads are there with or without a renderer.
    let own = |e: &EntityId| !renderers.contains(*e);
    let mut bare: Vec<EntityId> = world.view::<Terrain>().entities().iter().copied().filter(own).collect();
    bare.extend(world.view::<Road>().entities().iter().copied().filter(own));
    bare.extend(world.view::<Cloth>().entities().iter().copied().filter(own));
    bare.sort_unstable();
    bare.dedup();
    let plain = MeshRenderer::default();
    for (e, r) in renderers.iter().chain(bare.into_iter().map(|e| (e, &plain))) {
        if !r.visible
            || r.material.shadow_catcher > 0.0
            || world.has::<velay_core::NoPick>(e)
            || velay_core::throws_solids(world, e)
        {
            continue;
        }
        let whole = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
        // (A scatter's own range counts for each of its things.)
        let each = ranges.get(e).copied().filter(|_| world.has::<velay_core::Scatter>(e));
        let there = velay_core::draw_ranges(e, &ranges, &parents)
            .filter(|(_, whose)| each.is_none() || *whose != e)
            .map(|(r, whose)| r.at(viewer.distance(globals.get(&whose).map_or(Vec3::ZERO, |m| m.w_axis.truncate()))));
        if !there.fold(velay_core::Shown::Whole, velay_core::Shown::and).mostly() {
            continue;
        }
        let better = |best: &Option<Best>, dist: f32| match best {
            None => true,
            Some(b) => dist < b.0 - 1e-6 || (dist <= b.0 + 1e-6 && e < b.1),
        };
        if let Some(t) = world.get::<Terrain>(e) {
            // Along the ground from cell to cell: it has too many triangles to try each.
            let Some(g) = velay_core::ground(world, e).filter(|_| t.visible) else { continue };
            let inv = whole.inverse();
            let (o, d) = (inv.transform_point3(ray.origin), inv.transform_vector3(ray.dir));
            let limit = best.as_ref().map_or(max_distance, |b| b.0 + 1e-6);
            if let Some((dist, n)) = g.raycast(o, d, limit).filter(|h| better(&best, h.0)) {
                let mut n = inv.transpose().transform_vector3(n).normalize_or_zero();
                if n.dot(ray.dir) > 0.0 {
                    n = -n;
                }
                let p = o + d * dist;
                let uv = Vec2::new(p.x / g.size[0] + 0.5, p.z / g.size[1] + 0.5);
                best = Some((dist, e, 0, whole.transform_point3(p), n, uv, false));
            }
            continue;
        }
        let road = velay_core::road(world, e);
        if world.has::<Road>(e) && (road.is_none() || !world.get::<Road>(e).unwrap().visible) {
            continue;
        }
        let of_file = match &road {
            Some(_) => None,
            // What is worked out as the game runs (cloth, jelly, the pieces of something broken) is
            // hit where it is now.
            None => (worked_out(world, e).then(|| world.get::<MeshGeometry>(e)).flatten())
                .map(|g| {
                    Arc::new(MeshData { positions: g.positions, uvs: g.uvs, indices: g.indices, ..Default::default() })
                })
                .or_else(|| velay_core::laid_out_at_first(world, e))
                .or_else(|| mesh_for(&r.mesh, root.as_deref())),
        };
        let Some(mesh) = road.as_ref().map(|r| &r.mesh).or(of_file.as_deref()) else { continue };
        let (lo, hi) = mesh.bounds();
        let places = velay_core::scattered(world, e);
        for place in places.as_ref().map_or(&[Mat4::IDENTITY][..], |p| &p[..]) {
            let mut m = whole * *place;
            if each.is_some_and(|r| !r.at(viewer.distance(m.w_axis.truncate())).mostly()) {
                continue;
            }
            if let Some(b) = billboards.get(e).filter(|_| road.is_none()) {
                m = viewer.turned(m, transforms.get(e).map_or(Quat::IDENTITY, |t| t.rotation), b);
            }
            // Broad phase: the mesh's bounding sphere in world space.
            let center = m.transform_point3((lo + hi) * 0.5);
            let scale =
                m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length());
            let radius = (hi - lo).length() * 0.5 * scale;
            let limit = best.as_ref().map(|b| b.0).unwrap_or(max_distance);
            let oc = center - ray.origin;
            let along = oc.dot(ray.dir);
            if along + radius < 0.0 || along - radius > limit || oc.length_squared() - along * along > radius * radius {
                continue;
            }
            // Narrow phase in the mesh's own space; distances measured back in world space.
            let inv = m.inverse();
            let lo_o = inv.transform_point3(ray.origin);
            let lo_d = inv.transform_vector3(ray.dir);
            // Of an impostor's cards only the one that is seen from there (they all face different ways).
            let card = impostors.get(e).map(|p| {
                let to = if viewer.ortho { -viewer.forward } else { viewer.eye - center };
                p.direction(p.nearest(inv.transform_vector3(to)))
            });
            let tris = mesh.indices.len() / 3;
            for t in 0..tris {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.indices[t * 3 + k] as usize);
                let (Some(pa), Some(pb), Some(pc)) =
                    (mesh.positions.get(a), mesh.positions.get(b), mesh.positions.get(c))
                else {
                    continue;
                };
                let (pa, pb, pc) = (Vec3::from(*pa), Vec3::from(*pb), Vec3::from(*pc));
                if card.is_some_and(|way| (pb - pa).cross(pc - pa).normalize_or_zero().dot(way) < 0.9999) {
                    continue;
                }
                let Some((s, u, v)) = intersect(lo_o, lo_d, pa, pb, pc) else { continue };
                let local_hit = lo_o + lo_d * s;
                let world_hit = m.transform_point3(local_hit);
                let dist = (world_hit - ray.origin).dot(ray.dir);
                if dist < 0.0 || dist > max_distance {
                    continue;
                }
                if better(&best, dist) {
                    let n_local = (pb - pa).cross(pc - pa);
                    let mut n = inv.transpose().transform_vector3(n_local).normalize_or_zero();
                    if n.dot(ray.dir) > 0.0 {
                        n = -n;
                    }
                    let uv_at = |i: usize| mesh.uvs.get(i).map(|uv| Vec2::from(*uv)).unwrap_or(Vec2::ZERO);
                    let uv = uv_at(a) * (1.0 - u - v) + uv_at(b) * u + uv_at(c) * v;
                    let is_cube = matches!(r.mesh, MeshSource::Primitive(Primitive::Cube { .. }));
                    best = Some((dist, e, t as u32, world_hit, n, uv, is_cube));
                }
            }
        }
    }
    best.map(|(distance, entity, triangle, point, normal, uv, is_cube)| Hit {
        entity,
        name: world.name(entity).map(String::from),
        point: point.to_array(),
        normal: normal.to_array(),
        distance,
        triangle,
        uv: uv.to_array(),
        face: is_cube.then(|| CUBE_FACES.get(triangle as usize / 2).copied()).flatten(),
        sprite: false,
    })
}

/// Picks the entity under a screen position through the world's active camera.
pub fn pick_screen(world: &World, pos: [f32; 2], screen: [f32; 2]) -> Option<Hit> {
    raycast(world, camera_ray(world, pos, screen)?, f32::MAX)
}

/// Möller–Trumbore: the ray parameter and barycentrics (u for b, v for c) of a hit on the
/// triangle, from either side.
fn intersect(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t >= 0.0).then_some((t, u, v))
}

/// The CPU mesh for a renderer's source: primitives built once per shape, assets through
/// `velay_assets`' cache.
/// Whether the simulation makes its `MeshGeometry` (a game's own is the game's to test).
fn worked_out(world: &World, e: EntityId) -> bool {
    crate::soft::is_soft(world, e)
        || world.has::<velay_core::Liquid>(e)
        || world.get::<crate::Collider>(e).is_some_and(|c| matches!(c.shape, crate::ColliderShape::Hull { .. }))
}

fn mesh_for(src: &MeshSource, root: Option<&std::path::Path>) -> Option<Arc<MeshData>> {
    match src {
        MeshSource::Asset { asset } => velay_assets::load_mesh(&velay_assets::resolve(root, asset)).ok(),
        MeshSource::Primitive(p) => {
            static CACHE: OnceLock<Mutex<FxHashMap<String, Arc<MeshData>>>> = OnceLock::new();
            let key = serde_json::to_string(p).ok()?;
            let cache = CACHE.get_or_init(Default::default);
            let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = c.get(&key) {
                return Some(m.clone());
            }
            if c.len() > 512 {
                c.clear();
            }
            let m = Arc::new(MeshData::from_primitive(p));
            c.insert(key, m.clone());
            Some(m)
        }
    }
}

/// Where a ray meets a world-space UI panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelHit {
    pub panel: EntityId,
    pub distance: f32,
    /// 0..1 across the panel from its top-left corner (as its UI is laid out).
    pub uv: [f32; 2],
}

/// The nearest visible `UiWorld` panel the ray meets from the front (its +Z side).
pub fn raycast_panels(world: &World, ray: Ray, max_distance: f32) -> Option<PanelHit> {
    let panels = world.view::<velay_core::UiWorld>();
    if panels.is_empty() {
        return None;
    }
    let globals = global_transforms(world);
    let mut best: Option<PanelHit> = None;
    for (e, p) in panels.iter() {
        // A layer of another panel (`UiWorld::blend`) is part of that panel's picture.
        if !p.visible || !p.blend.is_empty() || world.has::<velay_core::NoPick>(e) {
            continue;
        }
        let m = globals.get(&e).copied().unwrap_or(Mat4::IDENTITY);
        let inv = m.inverse();
        let o = inv.transform_point3(ray.origin);
        let d = inv.transform_vector3(ray.dir);
        // Only from the front: the ray must travel toward -Z in the panel's space.
        if d.z >= -1e-6 {
            continue;
        }
        let t = -o.z / d.z;
        if t < 0.0 {
            continue;
        }
        let hit = o + d * t;
        let (w, h) = (p.size[0], p.size[1]);
        if hit.x.abs() > w * 0.5 || hit.y.abs() > h * 0.5 {
            continue;
        }
        let dist = (m.transform_point3(hit) - ray.origin).length();
        if dist > max_distance || best.is_some_and(|b| b.distance < dist || (b.distance == dist && b.panel < e)) {
            continue;
        }
        best = Some(PanelHit { panel: e, distance: dist, uv: [hit.x / w + 0.5, 0.5 - hit.y / h] });
    }
    best
}
