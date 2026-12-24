//! Real shape from a picture ([`Displace`]): a mesh cut finer and its surface moved in and out by a height map,
//! or rounded where its corners are smoothed over.

use crate::Component;
use crate::mesh::MeshData;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

/// On an entity with a `MeshRenderer`: its mesh is cut into triangles no larger than `detail`, and its surface
/// moves out where the height map is light and in where it is dark. Unlike `Surface.relief` the shape is real: its
/// outline shows it, it throws shadows and other things sink into it. Use it for cobbles, rock faces, thatch, bark
/// and snow seen from near by, and leave the finest grain to `relief` or a normal map.
///
/// With `round` above 0 and no map it takes the corners off a mesh of few triangles, wherever it is already shaded
/// as if it were round. The mesh is made once and gets simpler with distance (`Environment::lod_pixels`), so what
/// it costs is memory: a wall of 4 by 3 m at a `detail` of 0.02 is some 60 000 triangles, and past 800 000 it is cut
/// no finer. Colliders keep the plain shape, and so do parts that are skinned or have blend shapes, terrains, roads
/// and a `MeshGeometry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Displace {
    /// The height map's project path; its red channel is read, by the mesh's own texture coordinates. Empty: none.
    pub map: String,
    /// How far apart black and white come to lie, in metres of the mesh's own space. Below 0 light goes in.
    pub height: f32,
    /// The shade that stays where it is, 0 black to 1 white. 0 only ever adds to the shape.
    pub level: f32,
    /// How many times the map repeats for each repeat of the mesh's texture coordinates.
    pub tiles: f32,
    /// No edge is longer than this once it is cut, in metres of the mesh's own space.
    pub detail: f32,
    /// How far each cut edge bows out to follow the normals at its ends: 0 not at all, 1 as round as it is shaded.
    /// Edges that are sharp stay straight.
    #[serde(skip_serializing_if = "is_zero")]
    pub round: f32,
}

impl Component for Displace {
    const NAME: &'static str = "Displace";
}

impl Default for Displace {
    fn default() -> Self {
        Displace { map: String::new(), height: 0.05, level: 0.5, tiles: 1.0, detail: 0.05, round: 0.0 }
    }
}

/// A mesh is cut no finer than into so many triangles.
const MOST: usize = 800_000;

/// A place, which vertices that only differ in their texture coordinates or normals share. A ball's seam ends a
/// hair's breadth from where it begins, so places are told apart no finer than `grain`.
fn place(p: [f32; 3], grain: f32) -> [i32; 3] {
    p.map(|v| (v / grain).round() as i32)
}

/// The finest part of a mesh this large that means anything.
fn grain_of(m: &MeshData) -> f32 {
    let (lo, hi) = m.bounds();
    ((hi - lo).max_element() / 1e5).max(1e-9)
}

impl MeshData {
    /// This mesh as `d` shapes it, where `high` gives the height map at a texture coordinate, 0 to 1. Its tangents are
    /// left to be made anew. A mesh with a skeleton is returned as it is.
    pub fn raised(&self, d: &Displace, high: Option<&dyn Fn(Vec2) -> f32>) -> MeshData {
        if self.is_skinned() || self.positions.is_empty() {
            return self.clone();
        }
        let (lo, hi) = self.bounds();
        // (Nothing asks for a thousandth of a thing's breadth.)
        let finest = ((hi - lo).max_element() / 2000.0).max(1e-5);
        let detail = if d.detail.is_finite() { d.detail.max(finest) } else { return self.clone() };
        let round = if d.round.is_finite() { d.round.clamp(0.0, 1.0) } else { 0.0 };
        let mut m = self.split(detail, round);
        if let Some(high) = high.filter(|_| d.height != 0.0 && d.height.is_finite()) {
            m.move_out(d, high);
        }
        m
    }

    /// Cut until no edge is longer than `most`. An edge is cut alike on both its sides, so nothing comes apart.
    fn split(&self, most: f32, round: f32) -> MeshData {
        let n = self.positions.len();
        let mut m = MeshData {
            positions: self.positions.clone(),
            normals: self.normals.clone(),
            uvs: self.uvs.clone(),
            colors: self.colors.clone(),
            indices: self.indices.clone(),
            ..Default::default()
        };
        m.normals.resize(n, [0.0, 1.0, 0.0]);
        m.uvs.resize(n, [0.0; 2]);
        if m.colors.len() != n {
            m.colors.clear();
        }
        let grain = grain_of(self);
        for _ in 0..16 {
            // Places where faces meet at an edge: none for those that are smooth.
            let mut sharp: HashMap<[i32; 3], Option<[f32; 3]>> = HashMap::new();
            if round > 0.0 {
                for (p, n) in m.positions.iter().zip(&m.normals) {
                    let seen = sharp.entry(place(*p, grain)).or_insert(Some(*n));
                    if seen.is_some_and(|s| Vec3::from(s).dot(Vec3::from(*n)) < 0.999) {
                        *seen = None;
                    }
                }
            }
            let mut middle: HashMap<(u32, u32), u32> = HashMap::new();
            let mut out = Vec::with_capacity(m.indices.len() * 2);
            // (From the lengths before this round, whatever it has cut so far.)
            let at: Vec<Vec3> = m.positions.iter().map(|p| Vec3::from(*p)).collect();
            for t in m.indices.as_chunks::<3>().0.iter().copied() {
                if t.iter().any(|i| *i as usize >= at.len()) {
                    continue;
                }
                let long =
                    [0, 1, 2].map(|k| at[t[k] as usize].distance_squared(at[t[(k + 1) % 3] as usize]) > most * most);
                let mut half = |k: usize| {
                    let (i, j) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                    *middle.entry((i, j)).or_insert_with(|| {
                        let (i, j) = (i as usize, j as usize);
                        let (a, b) = (at[i], at[j]);
                        let (na, nb) = (Vec3::from(m.normals[i]), Vec3::from(m.normals[j]));
                        let mut p = (a + b) * 0.5;
                        let smooth = |i: usize| sharp.get(&place(m.positions[i], grain)).is_some_and(|s| s.is_some());
                        if round > 0.0 && smooth(i) && smooth(j) {
                            // The middle of a curve square to both normals (a PN triangle's edge, Vlachos 2001).
                            p -= (na * (b - a).dot(na) + nb * (a - b).dot(nb)) * (round / 8.0);
                        }
                        m.positions.push(p.to_array());
                        m.normals.push((na + nb).normalize_or(na).to_array());
                        m.uvs.push(((Vec2::from(m.uvs[i]) + Vec2::from(m.uvs[j])) * 0.5).to_array());
                        if !m.colors.is_empty() {
                            m.colors.push(((Vec3::from(m.colors[i]) + Vec3::from(m.colors[j])) * 0.5).to_array());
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
            if middle.is_empty() || m.indices.len() / 3 > MOST / 4 {
                break;
            }
        }
        m
    }

    /// Moves every vertex along its normal by the map, and works out how the surface lies now.
    fn move_out(&mut self, d: &Displace, high: &dyn Fn(Vec2) -> f32) {
        let grain = grain_of(self);
        // Vertices in one place go one way by one height, so that seams and corners stay closed.
        let mut whole: HashMap<[i32; 3], (Vec3, f32, f32)> = HashMap::new();
        for ((p, n), uv) in self.positions.iter().zip(&self.normals).zip(&self.uvs) {
            let w = whole.entry(place(*p, grain)).or_default();
            let h = high(Vec2::from(*uv) * d.tiles);
            *w = (w.0 + Vec3::from(*n), w.1 + if h.is_finite() { h } else { d.level }, w.2 + 1.0);
        }
        // Smooth where it was smooth: what shares a place and a normal goes on sharing one.
        let shared = |p: [f32; 3], n: [f32; 3]| (place(p, grain), n.map(|v| (v * 512.0).round() as i32));
        let keys: Vec<_> = self.positions.iter().zip(&self.normals).map(|(p, n)| shared(*p, *n)).collect();
        for p in &mut self.positions {
            let (n, h, count) = whole[&place(*p, grain)];
            *p = (Vec3::from(*p) + n.normalize_or_zero() * ((h / count - d.level) * d.height)).to_array();
        }
        let mut lies: HashMap<_, Vec3> = HashMap::new();
        for t in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| Vec3::from(self.positions[i as usize]));
            let n = (b - a).cross(c - a);
            for i in t {
                *lies.entry(keys[*i as usize]).or_default() += n;
            }
        }
        for (n, key) in self.normals.iter_mut().zip(&keys) {
            if let Some(new) = lies.get(key).and_then(|v| v.try_normalize()) {
                *n = new.to_array();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{cube, plane, uv_sphere};

    /// Every edge has a triangle on each side of it, by where its ends are.
    fn closed(m: &MeshData) -> bool {
        let grain = grain_of(m);
        let mut edges: HashMap<([i32; 3], [i32; 3]), i32> = HashMap::new();
        for t in m.indices.as_chunks::<3>().0 {
            let p = t.map(|i| place(m.positions[i as usize], grain));
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                if a != b {
                    *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
                }
            }
        }
        edges.values().all(|n| *n == 0)
    }

    #[test]
    fn a_wall_takes_the_shape_of_its_map() {
        let d = Displace { height: 0.2, level: 0.0, detail: 0.05, ..Default::default() };
        // Light on its right half.
        let m = plane(Vec2::splat(1.0)).raised(&d, Some(&|uv: Vec2| (uv.x > 0.5) as u32 as f32));
        let (lo, hi) = m.bounds();
        assert!((lo.y, hi.y) == (0.0, 0.2), "{lo} {hi}");
        let long = m.indices.as_chunks::<3>().0.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]);
        let flat = |i: u32| Vec3::from(m.positions[i as usize]) * Vec3::new(1.0, 0.0, 1.0);
        assert!(long.into_iter().all(|(a, b)| flat(a).distance(flat(b)) <= 0.0501));
        // Its slope lies aslant, and the flats still look up.
        assert!(m.normals.iter().any(|n| n[1] < 0.7) && m.normals.iter().any(|n| n[1] > 0.999));
    }

    #[test]
    fn corners_and_seams_stay_closed() {
        let d = Displace { height: 0.1, detail: 0.07, tiles: 3.0, round: 1.0, ..Default::default() };
        let bumps = |uv: Vec2| (uv.x * 9.0).sin() * 0.5 + (uv.y * 7.0).cos() * 0.5;
        for m in [cube(Vec3::ONE), uv_sphere(0.5, 8, 5)] {
            assert!(closed(&m));
            assert!(closed(&m.raised(&d, Some(&bumps))));
        }
    }

    #[test]
    fn few_corners_shaded_round_become_round() {
        let ball = uv_sphere(1.0, 8, 4);
        let off = |m: &MeshData| {
            let middles = m.indices.as_chunks::<3>().0.iter();
            let middles =
                middles.map(|t| (t.iter().map(|i| Vec3::from(m.positions[*i as usize])).sum::<Vec3>() / 3.0).length());
            middles.map(|r| (1.0 - r).abs()).fold(0.0, f32::max)
        };
        let d = Displace { detail: 0.1, round: 1.0, ..Default::default() };
        assert!(
            off(&ball) > 0.1 && off(&ball.raised(&d, None)) < 0.03,
            "{} {}",
            off(&ball),
            off(&ball.raised(&d, None))
        );
        // A box's edges are sharp, and it stays a box.
        let (lo, hi) = cube(Vec3::ONE).raised(&d, None).bounds();
        assert_eq!((lo, hi), (Vec3::splat(-0.5), Vec3::splat(0.5)));
    }
}
