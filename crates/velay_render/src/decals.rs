//! Decals ([`velay_core::Decal`]) as models: the triangles under each one's box, clipped to it, are a
//! mesh of its own with the box's coordinates, drawn blended over what it lies on. It is made again
//! only when the decal or something under it has moved or changed.

use crate::resources::Resources;
use glam::{Mat3, Mat4, Vec3, Vec4};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;
use velay_core::mesh::MeshData;
use velay_core::storage::SparseSet;
use velay_core::{Decal, EntityId, MeshGeometry, MeshRenderer, MeshSource, Parent, Road, Terrain, World};

/// Something drawn this frame that a decal can lie on: a model where an entity has it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Met {
    pub entity: EntityId,
    /// Which of the entity's models: a terrain is drawn in pieces.
    pub piece: u32,
    /// The model, by its id and when it was made.
    pub model: (u32, u64),
    pub place: Mat4,
    /// Its bounding sphere in the world.
    pub sphere: Vec4,
}

impl Met {
    fn is(&self, other: &Met) -> bool {
        (self.entity, self.piece) == (other.entity, other.piece)
    }
}

/// A thing under a decal: which, and where it is in the decal's space.
#[derive(Clone, Copy)]
struct Under {
    entity: EntityId,
    piece: u32,
    model: (u32, u64),
    place: Mat4,
}

impl Under {
    /// Whether it lies as it did, to within what the arithmetic of two places in the world is good to.
    fn same(&self, other: &Under, slack: f32) -> bool {
        (self.entity, self.piece, self.model) == (other.entity, other.piece, other.model)
            && self.place.abs_diff_eq(other.place, slack)
    }
}

/// A decal as it was last made.
struct Lying {
    /// Its size, depth and steepest angle.
    shape: [f32; 4],
    on: String,
    place: Mat4,
    under: Vec<Under>,
    /// Whether anything was left of what is under it: there is then a model to draw.
    any: bool,
    road: bool,
}

/// Every decal of the world as it is drawn.
#[derive(Default)]
pub(crate) struct Decals {
    lying: FxHashMap<EntityId, Lying>,
    before: Vec<Met>,
}

/// A decal to draw: the entity, its component, where it is and the key of its model.
pub(crate) struct Laid {
    pub entity: EntityId,
    pub decal: Decal,
    pub place: Mat4,
    pub key: String,
    /// Some of it lies on a road, which is itself drawn a little nearer than it is.
    pub road: bool,
}

fn key(e: EntityId) -> String {
    format!("decal:{}", e.0)
}

/// Whether two spheres (xyz, w the radius) touch.
fn touch(a: Vec4, b: Vec4) -> bool {
    let r = a.w + b.w;
    a.truncate().distance_squared(b.truncate()) <= r * r
}

impl Decals {
    /// What the decal `e` was last laid on.
    pub fn under(&self, e: EntityId) -> impl Iterator<Item = EntityId> + '_ {
        self.lying.get(&e).into_iter().flat_map(|l| l.under.iter().map(|u| u.entity))
    }

    /// Nothing is drawn of any: for a world that has none.
    pub fn clear(&mut self, res: &mut Resources) {
        for (e, l) in self.lying.drain() {
            if l.any {
                res.unregister(&key(e));
            }
        }
        self.before = Vec::new();
    }

    /// The decals to draw, bottom first, each with its model made again if it has to be. `met` is what
    /// this frame draws that they can lie on; `place_of` says where an entity is.
    pub fn lay(
        &mut self,
        res: &mut Resources,
        gpu: (&wgpu::Device, &wgpu::Queue),
        world: &World,
        met: Vec<Met>,
        mut place_of: impl FnMut(EntityId) -> Mat4,
    ) -> Vec<Laid> {
        let parents = world.view::<Parent>();
        // What has changed since the last frame, as it was and as it is. When not even the list is the
        // same, anything may have.
        let aligned = met.len() == self.before.len() && met.iter().zip(&self.before).all(|(a, b)| a.is(b));
        let changed: Vec<Vec4> = if aligned {
            (met.iter().zip(&self.before)).filter(|(a, b)| a != b).flat_map(|(a, b)| [a.sphere, b.sphere]).collect()
        } else {
            Vec::new()
        };
        let mut seen = FxHashSet::default();
        let mut out: Vec<Laid> = Vec::new();
        for (e, d) in world.view::<Decal>().iter() {
            let half = Vec3::new(d.size[0], d.depth, d.size[1]).abs() * 0.5;
            let place = place_of(e);
            let cover = d.material.base_color[3] * d.material.tint[3] * d.material.opacity;
            if !d.visible
                || cover <= 0.0
                || !half.is_finite()
                || half.min_element() <= 0.0
                || place.determinant().abs() < 1e-12
            {
                continue;
            }
            seen.insert(e);
            let corner = Mat3::from_mat4(place).abs() * half;
            let sphere = place.w_axis.truncate().extend(corner.length());
            let shape = [d.size[0], d.size[1], d.depth, d.max_angle];
            let old = self.lying.get(&e);
            // (What has a name, and what hangs from it, may change with nothing moving.)
            let still = aligned
                && d.on.is_empty()
                && old.is_some_and(|l| l.shape == shape && l.on.is_empty() && l.place == place)
                && !changed.iter().any(|s| touch(*s, sphere));
            if !still {
                let only = (!d.on.is_empty()).then(|| world.find(&d.on));
                let into = place.inverse();
                let under: Vec<Under> = met
                    .iter()
                    .filter(|m| touch(m.sphere, sphere) && only.is_none_or(|on| hangs_from(m.entity, on, &parents)))
                    .map(|m| Under { entity: m.entity, piece: m.piece, model: m.model, place: into * m.place })
                    .collect();
                // The further from the middle of the world, the less two places can be told apart.
                let slack = 1e-5 + 1e-6 * place.w_axis.truncate().length();
                let same = old.is_some_and(|l| {
                    l.shape == shape
                        && l.under.len() == under.len()
                        && l.under.iter().zip(&under).all(|(a, b)| a.same(b, slack))
                });
                if same {
                    let l = self.lying.get_mut(&e).unwrap();
                    (l.place, l.on) = (place, d.on.clone());
                } else {
                    let most = d.max_angle.clamp(0.0, 180.0).to_radians().cos();
                    let mut mesh = MeshData::default();
                    for u in &under {
                        lay_over(&mut mesh, world, u, half, most, res);
                    }
                    if place.determinant() < 0.0 {
                        // Its own scale mirrors it, which turns its triangles over once more.
                        mesh.indices.as_chunks_mut::<3>().0.iter_mut().for_each(|t| t.swap(1, 2));
                    }
                    let any = !mesh.indices.is_empty();
                    let road = under.iter().any(|u| world.has::<Road>(u.entity));
                    if any {
                        res.register(gpu.0, gpu.1, &key(e), &mesh);
                    } else if old.is_some_and(|l| l.any) {
                        res.unregister(&key(e));
                    }
                    self.lying.insert(e, Lying { shape, on: d.on.clone(), place, under, any, road });
                }
            }
            if self.lying[&e].any {
                out.push(Laid { entity: e, decal: d.clone(), place, key: key(e), road: self.lying[&e].road });
            }
        }
        self.before = met;
        self.lying.retain(|e, l| {
            let stays = seen.contains(e);
            if !stays && l.any {
                res.unregister(&key(*e));
            }
            stays
        });
        out.sort_by_key(|l| (l.decal.order, l.entity));
        out
    }
}

/// Whether `e` is `on` or hangs from it.
fn hangs_from(e: EntityId, on: Option<EntityId>, parents: &SparseSet<Parent>) -> bool {
    let mut at = Some(e);
    // (Bounded, in case of a ring of parents.)
    for _ in 0..64 {
        if at.is_none() || at == on {
            break;
        }
        at = at.and_then(|e| parents.get(e)).map(|p| p.entity);
    }
    at.is_some() && at == on
}

/// Adds what the box of a decal, `half` its size each way, holds of the thing `u`.
fn lay_over(into: &mut MeshData, world: &World, u: &Under, half: Vec3, most: f32, res: &Resources) {
    if world.get::<Terrain>(u.entity).is_some() {
        let Some(g) = velay_core::ground(world, u.entity) else { return };
        let Some([mut cols, mut rows]) = g.pieces().into_iter().nth(u.piece as usize) else { return };
        // Only the cells the box is over.
        let back = u.place.inverse();
        let (at, reach) = (back.w_axis.truncate(), Mat3::from_mat4(back).abs() * half);
        let cell = |v: f32, size: f32, n: usize| (v / size + 0.5) * (n - 1) as f32;
        let narrow = |r: &mut std::ops::Range<usize>, mid: f32, reach: f32, size: f32, n: usize| {
            let from = cell(mid - reach, size, n).floor().max(0.0) as usize;
            let to = cell(mid + reach, size, n).ceil().max(0.0) as usize + 1;
            *r = r.start.max(from)..r.end.min(to);
        };
        narrow(&mut cols, at.x, reach.x, g.size[0], g.cols);
        narrow(&mut rows, at.z, reach.z, g.size[1], g.rows);
        if cols.len() > 1 && rows.len() > 1 {
            clip(into, &g.piece(&[cols, rows], 0.0), u.place, half, most);
        }
        return;
    }
    if world.get::<Road>(u.entity).is_some() {
        if let Some(laid) = velay_core::road(world, u.entity) {
            clip(into, &laid.mesh, u.place, half, most);
        }
        return;
    }
    if let Some(g) = world.view::<MeshGeometry>().get(u.entity) {
        let (positions, normals) = (g.positions.clone(), g.normals.clone());
        clip(
            into,
            &MeshData { positions, normals, indices: g.indices.clone(), ..Default::default() },
            u.place,
            half,
            most,
        );
        return;
    }
    if let Some(m) = crate::land::raised_triangles(world, u.entity, res) {
        clip(into, &m, u.place, half, most);
        return;
    }
    let mesh = match world.view::<MeshRenderer>().get(u.entity).map(|r| r.mesh.clone()) {
        Some(MeshSource::Primitive(p)) => Arc::new(MeshData::from_primitive(&p)),
        // (One that can't be read isn't drawn either, and that is told of there.)
        Some(MeshSource::Asset { asset }) => {
            let own = res.registered(&asset).cloned();
            match own.or_else(|| velay_assets::load_mesh(&res.resolve(&asset)).ok()) {
                Some(m) => m,
                None => return,
            }
        }
        None => return,
    };
    clip(into, &mesh, u.place, half, most);
}

/// Adds the triangles of `mesh`, brought into the box's space by `place`, that face its +Y to within
/// the angle whose cosine is `most`, cut off at its sides.
fn clip(into: &mut MeshData, mesh: &MeshData, place: Mat4, half: Vec3, most: f32) {
    let turn = Mat3::from_mat4(place).inverse().transpose();
    let flipped = place.determinant() < 0.0;
    let at: Vec<Vec3> = mesh.positions.iter().map(|p| place.transform_point3(Vec3::from_array(*p))).collect();
    let mut cut: Vec<(Vec3, Vec3)> = Vec::new();
    let mut next: Vec<(Vec3, Vec3)> = Vec::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        let [Some(&a), Some(&b), Some(&c)] = t.map(|i| at.get(i as usize)) else { continue };
        if a.min(b).min(c).cmpgt(half).any() || a.max(b).max(c).cmplt(-half).any() {
            continue;
        }
        let face = (b - a).cross(c - a) * if flipped { -1.0 } else { 1.0 };
        let face = face.normalize_or_zero();
        if face == Vec3::ZERO || face.y < most {
            continue;
        }
        let normal = |i: u32| {
            let n = mesh.normals.get(i as usize).map(|n| turn * Vec3::from_array(*n));
            n.map_or(face, |n| n.normalize_or(face))
        };
        cut.clear();
        cut.extend([(a, normal(t[0])), (b, normal(t[1])), (c, normal(t[2]))]);
        if a.abs().max(b.abs()).max(c.abs()).cmpgt(half).any() {
            for side in 0..6 {
                let (axis, way) = (side / 2, if side % 2 == 0 { 1.0 } else { -1.0 });
                // How far inside this side of the box.
                let inside = |p: Vec3| half[axis] - p[axis] * way;
                next.clear();
                for (i, &(p, n)) in cut.iter().enumerate() {
                    let (q, m) = cut[(i + 1) % cut.len()];
                    let (d, f) = (inside(p), inside(q));
                    if d >= 0.0 {
                        next.push((p, n));
                    }
                    if (d >= 0.0) != (f >= 0.0) {
                        let s = d / (d - f);
                        next.push((p.lerp(q, s), n.lerp(m, s).normalize_or(face)));
                    }
                }
                std::mem::swap(&mut cut, &mut next);
            }
        }
        if cut.len() < 3 {
            continue;
        }
        let first = into.positions.len() as u32;
        for &(p, n) in &cut {
            into.positions.push(p.to_array());
            into.normals.push(n.to_array());
            into.uvs.push([p.x / half.x * 0.5 + 0.5, p.z / half.z * 0.5 + 0.5]);
        }
        for k in 1..cut.len() as u32 - 1 {
            into.indices.extend(if flipped {
                [first, first + k + 1, first + k]
            } else {
                [first, first + k, first + k + 1]
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(m: &MeshData) -> f32 {
        let p = |i: u32| Vec3::from_array(m.positions[i as usize]);
        m.indices.as_chunks::<3>().0.iter().map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() * 0.5).sum()
    }

    #[test]
    fn what_a_box_holds_is_cut_at_its_sides() {
        let floor = velay_core::mesh::cube(Vec3::new(10.0, 1.0, 10.0));
        let place = Mat4::from_translation(Vec3::new(0.3, -0.5, 0.0));
        let half = Vec3::new(1.0, 0.25, 0.5);
        let mut m = MeshData::default();
        clip(&mut m, &floor, place, half, 0.3);
        assert!((area(&m) - 2.0).abs() < 1e-4, "{}", area(&m));
        assert!(m.positions.iter().all(|p| p[0].abs() <= 1.0001 && p[1].abs() < 1e-4 && p[2].abs() <= 0.5001));
        assert!(m.uvs.iter().flatten().all(|v| (-1e-4..=1.0001).contains(v)));
        assert!(m.normals.iter().all(|n| n[1] > 0.999));
        // Turned over by a mirroring scale, it still faces up.
        let mut over = MeshData::default();
        clip(&mut over, &floor, Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * place, half, 0.3);
        let p = |i: u32| Vec3::from_array(over.positions[i as usize]);
        for t in over.indices.as_chunks::<3>().0 {
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).y > 0.0);
        }
        assert!((area(&over) - 2.0).abs() < 1e-4);
        // At the edge of a block it stops, and goes down its side only when asked to.
        let edge = Mat4::from_translation(Vec3::new(-5.0, -0.5, 0.0));
        let (mut top, mut all) = (MeshData::default(), MeshData::default());
        clip(&mut top, &floor, edge, half, 0.3);
        clip(&mut all, &floor, edge, half, -0.01);
        assert!((area(&top) - 1.0).abs() < 1e-4);
        assert!((area(&all) - 1.25).abs() < 1e-4, "{}", area(&all));
    }
}
