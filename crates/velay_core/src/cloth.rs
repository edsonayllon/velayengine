//! [`Cloth`]: flags, curtains, capes and table cloths.

use crate::component::Component;
use crate::entity::EntityId;
use crate::flow::Liquid;
use crate::kept::Kept;
use crate::mesh::MeshData;
use crate::world::World;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The most points a cloth is made of: past this its `spacing` is widened.
const MOST: f32 = 2500.0;

/// Which of a [`Cloth`]'s edges are held where its entity is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Pinned {
    /// None: it falls and lies on what is under it, as a table cloth does.
    None,
    /// All along the top: a curtain, a banner, a cape.
    #[default]
    Top,
    /// Its two upper corners, sagging between: washing on a line.
    Corners,
    /// All along its left (-x) edge: a flag on its pole.
    Left,
    /// All four corners: an awning, a hammock.
    AllCorners,
}

/// A piece of cloth that hangs, folds, blows in the wind (`Environment.wind`) and lies on what it
/// meets. It hangs from the entity, `size` across x and down from the origin, facing +z; turn the
/// entity by -90 degrees about x to lay it out flat. Where it is pinned it goes with the entity, so
/// a cape is an entity whose `Parent` is the figure. It draws itself in the entity's `MeshRenderer`
/// material (whose `mesh` it takes the place of), alike on both sides, and moves while the game
/// runs.
///
/// Characters and rays go through it, and it gives way to them; other bodies push it and are held by
/// it. A `Collider` on the entity sets its `friction` and layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Cloth {
    /// Metres across and down.
    pub size: [f32; 2],
    /// Metres between the points it is worked out at: the smallest fold. Half of it costs four
    /// times as much, and most where it lies on something: a flag may be fine, a cloth over a
    /// table is better left at 0.1.
    pub spacing: f32,
    /// Which edges are held.
    pub pinned: Pinned,
    /// More points that are held, each `[across, down]` from 0 to 1.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<[f32; 2]>,
    /// Kilograms a square metre: silk 0.05, cotton 0.2, canvas 0.5, a carpet 2.
    pub weight: f32,
    /// How hard it is to fold: 0 silk, 0.5 canvas, 1 leather.
    pub stiff: f32,
    /// How much it gives when pulled, 0 (cotton) to 1 (rubber).
    pub stretch: f32,
    /// How much of the wind takes hold of it. 0 for a cloth indoors.
    pub wind: f32,
    /// Metres it is thick, and keeps from what it lies on.
    pub thickness: f32,
}

impl Default for Cloth {
    fn default() -> Self {
        Cloth {
            size: [1.0, 1.5],
            spacing: 0.1,
            pinned: Pinned::Top,
            pins: Vec::new(),
            weight: 0.2,
            stiff: 0.1,
            stretch: 0.0,
            wind: 1.0,
            thickness: 0.01,
        }
    }
}

impl Component for Cloth {
    const NAME: &'static str = "Cloth";
}

impl Cloth {
    /// How many points it has across and down.
    pub fn points(&self) -> [usize; 2] {
        let size = self.sides();
        let least = (size[0] * size[1] / MOST).sqrt();
        let spacing = if self.spacing.is_finite() { self.spacing.max(0.01) } else { 0.1 }.max(least);
        size.map(|v| ((v / spacing).round() as usize + 1).clamp(2, 256))
    }

    fn sides(&self) -> [f32; 2] {
        self.size.map(|v| if v.is_finite() { v.abs().clamp(0.01, 200.0) } else { 1.0 })
    }

    /// Its points as it was cut, in the entity's own space: row by row down, each along +x.
    pub fn laid_out(&self) -> Vec<Vec3> {
        let ([cols, rows], [w, h]) = (self.points(), self.sides());
        let at = |i: usize| {
            let (u, v) = ((i % cols) as f32 / (cols - 1) as f32, (i / cols) as f32 / (rows - 1) as f32);
            Vec3::new((u - 0.5) * w, -v * h, 0.0)
        };
        (0..cols * rows).map(at).collect()
    }

    /// Which of its points are held, rising.
    pub fn held(&self) -> Vec<u32> {
        let [cols, rows] = self.points();
        let mut out: Vec<usize> = match self.pinned {
            Pinned::None => Vec::new(),
            Pinned::Top => (0..cols).collect(),
            Pinned::Corners => vec![0, cols - 1],
            Pinned::Left => (0..rows).map(|r| r * cols).collect(),
            Pinned::AllCorners => vec![0, cols - 1, (rows - 1) * cols, rows * cols - 1],
        };
        let near = |v: f32, n: usize| (v.clamp(0.0, 1.0) * (n - 1) as f32).round() as usize;
        out.extend(self.pins.iter().map(|[u, v]| near(*v, rows) * cols + near(*u, cols)));
        out.sort_unstable();
        out.dedup();
        out.into_iter().map(|i| i as u32).collect()
    }

    /// Its triangles, by its points, seen from the front.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        let [cols, rows] = self.points();
        let mut out = Vec::with_capacity((cols - 1) * (rows - 1) * 2);
        for r in 0..rows - 1 {
            for c in 0..cols - 1 {
                let a = (r * cols + c) as u32;
                let (b, c2, d) = (a + 1, a + cols as u32, a + cols as u32 + 1);
                // The other way in every second square, or it would fold more easily one way.
                out.extend(if (r + c) % 2 == 0 { [[a, c2, d], [a, d, b]] } else { [[a, c2, b], [b, c2, d]] });
            }
        }
        out
    }

    /// The mesh of it with its points at `at`: a front and a back, `thickness` apart.
    pub fn sheet(&self, at: &[Vec3]) -> MeshData {
        let [cols, rows] = self.points();
        let tris = self.triangles();
        let mut faces = vec![Vec3::ZERO; at.len()];
        for t in &tris {
            let [a, b, c] = t.map(|i| at[i as usize]);
            let n = (b - a).cross(c - a);
            t.iter().for_each(|i| faces[*i as usize] += n);
        }
        let half = self.thickness.clamp(0.0, 0.1) * 0.5;
        let mut m = MeshData::default();
        for side in [1.0, -1.0] {
            for (i, (p, n)) in at.iter().zip(&faces).enumerate() {
                let n = n.normalize_or(Vec3::Z) * side;
                m.positions.push((*p + n * half).to_array());
                m.normals.push(n.to_array());
                let (u, v) = ((i % cols) as f32 / (cols - 1) as f32, (i / cols) as f32 / (rows - 1) as f32);
                m.uvs.push([u, v]);
            }
        }
        let back = at.len() as u32;
        m.indices.extend(tris.iter().flatten());
        m.indices.extend(tris.iter().flat_map(|[a, b, c]| [a + back, c + back, b + back]));
        m
    }
}

/// What is drawn of entity `e`, a `Cloth` or a `Liquid`, in a world that hasn't run: the cloth as it was cut, the
/// box as far as it is filled.
pub fn laid_out_at_first(world: &World, e: EntityId) -> Option<Arc<MeshData>> {
    static SHEETS: Kept<Cloth, MeshData> = Kept::new();
    static POOLS: Kept<Liquid, MeshData> = Kept::new();
    if let Some(l) = world.get::<Liquid>(e) {
        return Some(POOLS.get_alike(world, e, l, Liquid::laid_out));
    }
    let c = world.get::<Cloth>(e)?;
    Some(SHEETS.get_alike(world, e, c, |c| c.sheet(&c.laid_out())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_cut_to_size_and_held_where_it_says() {
        let c = Cloth { size: [2.0, 1.0], spacing: 0.25, pinned: Pinned::Left, ..Default::default() };
        assert_eq!(c.points(), [9, 5]);
        let at = c.laid_out();
        assert_eq!((at[0], at[44]), (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(1.0, -1.0, 0.0)));
        assert_eq!(c.held(), [0, 9, 18, 27, 36]);
        let c = Cloth { pinned: Pinned::None, pins: vec![[1.0, 0.0], [0.5, 0.5], [1.0, 0.0]], ..c };
        assert_eq!(c.held(), [8, 22]);
        let m = c.sheet(&at);
        // Its front faces +z, and its area is right on both sides.
        let area = |t: &[u32]| {
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from_array(m.positions[t[k] as usize]));
            (b - a).cross(c - a).z * 0.5
        };
        let (front, back) = m.indices.split_at(m.indices.len() / 2);
        assert!((front.chunks(3).map(area).sum::<f32>() - 2.0).abs() < 1e-4);
        assert!((back.chunks(3).map(area).sum::<f32>() + 2.0).abs() < 1e-4);
        // However fine it is asked for, it stays within what can be worked out.
        let [cols, rows] = Cloth { size: [50.0, 40.0], spacing: 0.01, ..Default::default() }.points();
        assert!(cols * rows < 2700, "{cols} by {rows}");
    }
}
