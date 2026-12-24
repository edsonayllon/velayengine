//! One square of a navigation mesh: the solid shapes over it become columns of floor and
//! ceiling, the floors a walker of one size fits on are kept, and what is left is cut into
//! rectangles (the mesh's convex pieces).
//!
//! A tile depends on nothing but the shapes, areas and walker given to [`build`], so one built
//! on demand, rebuilt after a change or built again in a copy of the world is always the same.

use crate::nav::{AreaBox, Profile, Source};
use velay_sim::rapier3d::math::Vector;
use velay_sim::rapier3d::parry::bounding_volume::Aabb;
use velay_sim::rapier3d::parry::shape::{Shape, TypedShape};

/// Cells along a tile's side.
pub(crate) const TILE: i32 = 64;

/// A floor in one column, that a walker's centre may stand on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cell {
    /// Height of the floor.
    pub y: f32,
    /// Height of what is above it.
    pub top: f32,
    /// How much harder than plain ground it is to cross (1 = plain).
    pub cost: f32,
    /// The rectangle of its tile it belongs to.
    pub rect: u16,
}

/// A rectangle of cells, all walkable from one to the next. Bounds are inclusive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    pub x0: i32,
    pub z0: i32,
    pub x1: i32,
    pub z1: i32,
    pub cost: f32,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Tile {
    /// Where each column's cells start in `cells`, by `x + z * TILE`, with one more at the end.
    first: Vec<u32>,
    cells: Vec<Cell>,
    pub rects: Vec<Rect>,
}

impl Tile {
    /// The floors at a column of this tile, lowest first.
    pub fn column(&self, x: i32, z: i32) -> &[Cell] {
        let i = (x + z * TILE) as usize;
        match (self.first.get(i), self.first.get(i + 1)) {
            (Some(&a), Some(&b)) => &self.cells[a as usize..b as usize],
            _ => &[],
        }
    }

    /// The cell of `rect` at a column it covers.
    pub fn cell_of(&self, rect: u16, x: i32, z: i32) -> Option<Cell> {
        self.column(x, z).iter().copied().find(|c| c.rect == rect)
    }
}

/// What a walker can step up and fit under, worked out once for the many times it is asked.
#[derive(Clone, Copy)]
pub(crate) struct Fit {
    pub climb: f32,
    pub height: f32,
}

impl Fit {
    /// Whether it can step between two neighbouring floors, each given with what is above it.
    pub fn joins(&self, a: (f32, f32), b: (f32, f32)) -> bool {
        (a.0 - b.0).abs() <= self.climb && a.1.min(b.1) - a.0.max(b.0) >= self.height
    }
}

/// A stretch of solid in a column.
#[derive(Clone, Copy)]
struct Solid {
    col: u32,
    lo: f32,
    hi: f32,
    walkable: bool,
}

/// How near (in cells) a shape's edge must come to a cell's to count as only touching it. Level
/// geometry sits on round numbers, and so do cells.
const TOUCH: f32 = 0.01;
/// Tops this near each other in a column (metres) are one surface.
const LEVEL: f32 = 0.02;

pub(crate) fn build<'a>(
    p: &Profile,
    at: (i32, i32),
    sources: impl Iterator<Item = &'a Source>,
    areas: &[AreaBox],
) -> Tile {
    let cell = p.cell();
    let fit = p.fit();
    let slope = p.slope_cos();
    let reach = p.radius() / cell;
    let pad = reach.ceil() as i32 + 2;
    let n = TILE + 2 * pad;
    // The padded tile's first cell, in cells from the world's origin.
    let (ox, oz) = (at.0 * TILE - pad, at.1 * TILE - pad);

    let mut solids: Vec<Solid> = Vec::new();
    let mut scratch = Scratch { n, seen: Vec::new(), cols: Vec::new() };
    let (lo, hi) = (
        Vector::new(ox as f32 * cell, f32::MIN / 4.0, oz as f32 * cell),
        Vector::new((ox + n) as f32 * cell, f32::MAX / 4.0, (oz + n) as f32 * cell),
    );
    for s in sources {
        if s.aabb.maxs.x < lo.x || s.aabb.mins.x > hi.x || s.aabb.maxs.z < lo.z || s.aabb.mins.z > hi.z {
            continue;
        }
        let world = Aabb::new(Vector::new(lo.x, s.aabb.mins.y, lo.z), Vector::new(hi.x, s.aabb.maxs.y, hi.z));
        each_triangle(s, &world, &mut |t, closed| {
            // (Which way a triangle was wound says nothing about whether it holds a walker up.)
            let normal = (t[1] - t[0]).cross(t[2] - t[0]);
            let len = normal.length();
            let walkable = len > 0.0 && normal.y.abs() / len >= slope;
            let v = t.map(|v| [v.x / cell - ox as f32, v.y, v.z / cell - oz as f32]);
            scratch.triangle(v, walkable, closed, &mut solids);
        });
        scratch.fill(&mut solids);
    }
    if solids.is_empty() {
        return Tile::default();
    }

    // Columns, lowest first, with overlapping solids run together. The order the shapes came in
    // makes no difference past here.
    solids.sort_unstable_by(|a, b| a.col.cmp(&b.col).then(a.lo.total_cmp(&b.lo)));
    let mut merged: Vec<Solid> = Vec::with_capacity(solids.len());
    let mut start = 0;
    while start < solids.len() {
        let col = solids[start].col;
        let end = start + solids[start..].iter().take_while(|s| s.col == col).count();
        let mut i = start;
        while i < end {
            let (lo, mut hi) = (solids[i].lo, solids[i].hi);
            let mut j = i + 1;
            while j < end && solids[j].lo <= hi + 1e-3 {
                hi = hi.max(solids[j].hi);
                j += 1;
            }
            // What is on top decides: a floor at the foot of a wall is under the wall.
            let walkable = solids[i..j].iter().any(|s| s.walkable && s.hi >= hi - LEVEL);
            merged.push(Solid { col, lo, hi, walkable });
            i = j;
        }
        start = end;
    }

    // Floors with room to stand.
    let cols = (n * n) as usize;
    let mut first = vec![0u32; cols + 1];
    let mut floors: Vec<(f32, f32, f32)> = Vec::new();
    let mut m = 0;
    for (col, start) in first.iter_mut().take(cols).enumerate() {
        *start = floors.len() as u32;
        while m < merged.len() && merged[m].col as usize == col {
            let s = merged[m];
            let top = merged.get(m + 1).filter(|o| o.col == s.col).map_or(f32::MAX, |o| o.lo);
            m += 1;
            if !s.walkable || top - s.hi < fit.height {
                continue;
            }
            let at = [((col as i32 % n + ox) as f32 + 0.5) * cell, s.hi, ((col as i32 / n + oz) as f32 + 0.5) * cell];
            let mut cost = 1.0f32;
            let mut blocked = false;
            for a in areas {
                if a.contains(at, if a.blocked { cell * 0.5 } else { 0.0 }, fit.height) {
                    blocked |= a.blocked;
                    cost = cost.max(a.cost);
                }
            }
            if !blocked {
                floors.push((s.hi, top, cost));
            }
        }
    }
    first[cols] = floors.len() as u32;

    // How far each floor is from an edge, a wall or a drop, in cells; those nearer than the
    // walker is wide are given up, so that what is left is where its centre may go.
    let column = |x: i32, z: i32| -> std::ops::Range<usize> {
        let i = (x + z * n) as usize;
        first[i] as usize..first[i + 1] as usize
    };
    const NONE: u32 = u32::MAX;
    let mut near = vec![[NONE; 4]; floors.len()];
    let mut dist = vec![f32::MAX; floors.len()];
    for z in 0..n {
        for x in 0..n {
            for i in column(x, z) {
                let me = (floors[i].0, floors[i].1);
                for (d, (dx, dz)) in SIDES.into_iter().enumerate() {
                    let (nx, nz) = (x + dx, z + dz);
                    if nx < 0 || nz < 0 || nx >= n || nz >= n {
                        continue;
                    }
                    match column(nx, nz).find(|&j| fit.joins(me, (floors[j].0, floors[j].1))) {
                        Some(j) => near[i][d] = j as u32,
                        None => dist[i] = 0.0,
                    }
                }
            }
        }
    }
    let mut edge: Vec<u32> = (0..floors.len() as u32).filter(|&i| dist[i as usize] == 0.0).collect();
    while !edge.is_empty() {
        let mut next = Vec::new();
        for i in edge {
            let from = dist[i as usize];
            let mut reached = |k: u32, d: f32| {
                // (Beyond the walker's width it no longer matters how far.)
                if d < dist[k as usize] && d <= reach + 1.0 {
                    dist[k as usize] = d;
                    next.push(k);
                }
            };
            for d in 0..4 {
                let j = near[i as usize][d];
                if j == NONE {
                    continue;
                }
                reached(j, from + 1.0);
                let k = near[j as usize][(d + 1) % 4];
                if k != NONE {
                    reached(k, from + std::f32::consts::SQRT_2);
                }
            }
        }
        edge = next;
    }

    let mut tile = Tile { first: Vec::with_capacity((TILE * TILE + 1) as usize), ..Default::default() };
    const UNSET: u16 = u16::MAX;
    for z in 0..TILE {
        for x in 0..TILE {
            tile.first.push(tile.cells.len() as u32);
            for i in column(x + pad, z + pad) {
                if dist[i] + 0.5 >= reach - 0.05 {
                    let (y, top, cost) = floors[i];
                    tile.cells.push(Cell { y, top, cost, rect: UNSET });
                }
            }
        }
    }
    tile.first.push(tile.cells.len() as u32);
    if tile.cells.is_empty() {
        return Tile::default();
    }
    cut_rects(&fit, &mut tile, UNSET);
    tile
}

/// The four neighbours of a cell, going round.
pub(crate) const SIDES: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

/// Covers a tile's cells with rectangles, each as wide and then as deep as it can be.
fn cut_rects(fit: &Fit, tile: &mut Tile, unset: u16) {
    let index = |tile: &Tile, x: i32, z: i32, from: &Cell| -> Option<usize> {
        if x >= TILE || z >= TILE {
            return None;
        }
        let a = tile.first[(x + z * TILE) as usize] as usize;
        let col = tile.column(x, z);
        col.iter()
            .position(|c| c.rect == unset && c.cost == from.cost && fit.joins((from.y, from.top), (c.y, c.top)))
            .map(|i| a + i)
    };
    for z in 0..TILE {
        for x in 0..TILE {
            let (a, b) = (tile.first[(x + z * TILE) as usize], tile.first[(x + z * TILE) as usize + 1]);
            for i in a as usize..b as usize {
                if tile.cells[i].rect != unset || tile.rects.len() >= unset as usize {
                    continue;
                }
                let mut row = vec![i];
                while let Some(j) = index(tile, x + row.len() as i32, z, &tile.cells[*row.last().unwrap()]) {
                    row.push(j);
                }
                let mut all = row.clone();
                let mut z1 = z;
                'deeper: loop {
                    let mut next: Vec<usize> = Vec::with_capacity(row.len());
                    for (k, &above) in row.iter().enumerate() {
                        let Some(j) = index(tile, x + k as i32, z1 + 1, &tile.cells[above]) else { break 'deeper };
                        if let Some(&left) = next.last() {
                            let (l, c) = (tile.cells[left], tile.cells[j]);
                            if !fit.joins((l.y, l.top), (c.y, c.top)) {
                                break 'deeper;
                            }
                        }
                        next.push(j);
                    }
                    all.extend(&next);
                    row = next;
                    z1 += 1;
                }
                let id = tile.rects.len() as u16;
                let cost = tile.cells[i].cost;
                tile.rects.push(Rect { x0: x, z0: z, x1: x + row.len() as i32 - 1, z1, cost });
                for j in all {
                    tile.cells[j].rect = id;
                }
            }
        }
    }
}

/// Calls `f` with every triangle of `s` that may lie over `world`, in world space, and whether
/// the shape is closed and convex (so that everything between its lowest and its highest point
/// in a column is solid).
fn each_triangle(s: &Source, world: &Aabb, f: &mut dyn FnMut([Vector; 3], bool)) {
    each_of_shape(s.shape.as_ref(), &s.pose, world, f);
}

fn each_of_shape(
    shape: &dyn Shape,
    pose: &velay_sim::rapier3d::math::Pose,
    world: &Aabb,
    f: &mut dyn FnMut([Vector; 3], bool),
) {
    let put = |v: Vector| pose.rotation * v + pose.translation;
    let mut convex = |(v, idx): (Vec<Vector>, Vec<[u32; 3]>)| {
        for t in idx {
            f(t.map(|i| put(v[i as usize])), true);
        }
    };
    match shape.as_typed_shape() {
        TypedShape::Cuboid(c) => convex(c.to_trimesh()),
        TypedShape::Ball(b) => convex(b.to_trimesh(16, 12)),
        TypedShape::Capsule(c) => convex(c.to_trimesh(16, 8)),
        TypedShape::Cylinder(c) => convex(c.to_trimesh(24)),
        TypedShape::Cone(c) => convex(c.to_trimesh(24)),
        TypedShape::ConvexPolyhedron(c) => convex(c.to_trimesh()),
        TypedShape::TriMesh(m) => {
            let near = world.transform_by(&pose.inverse());
            for i in m.bvh().intersect_aabb(&near) {
                let t = m.triangle(i);
                f([put(t.a), put(t.b), put(t.c)], false);
            }
        }
        TypedShape::HeightField(h) => {
            let near = world.transform_by(&pose.inverse());
            h.map_elements_in_local_aabb(&near, &mut |_, t| f([put(t.a), put(t.b), put(t.c)], false));
        }
        TypedShape::Compound(c) => {
            for (at, part) in c.shapes() {
                each_of_shape(part.as_ref(), &(*pose * *at), world, f);
            }
        }
        // Nothing the engine builds; its box stands in.
        _ => convex(shape.compute_local_aabb().to_trimesh()),
    }
}

/// Fills columns from triangles. A closed shape's triangles are gathered first, so that its
/// inside is solid too.
struct Scratch {
    n: i32,
    /// The columns the closed shape in hand covers: its lowest point, its highest, and whether
    /// that one can be walked on.
    cols: Vec<Option<(f32, f32, bool)>>,
    seen: Vec<u32>,
}

/// A triangle cut by a square has at most this many corners.
type Poly = ([[f32; 3]; 8], usize);

impl Scratch {
    /// `v` is in cells from the padded tile's corner, with heights in metres.
    fn triangle(&mut self, v: [[f32; 3]; 3], walkable: bool, closed: bool, out: &mut Vec<Solid>) {
        let n = self.n;
        let mut poly: Poly = ([[0.0; 3]; 8], 3);
        poly.0[..3].copy_from_slice(&v);
        let (z_lo, z_hi) = bounds(&poly, 2);
        let (y_lo, y_hi) = bounds(&poly, 1);
        // How its height changes per cell along x and z, unless it stands on edge.
        let slope = {
            let (a, b) = ([0, 1, 2].map(|i| v[1][i] - v[0][i]), [0, 1, 2].map(|i| v[2][i] - v[0][i]));
            let up = a[2] * b[0] - a[0] * b[2];
            let (nx, nz) = (a[1] * b[2] - a[2] * b[1], a[0] * b[1] - a[1] * b[0]);
            (up.abs() > 1e-3).then_some((-nx / up, -nz / up))
        };
        for z in cells(z_lo, z_hi, n) {
            let Some(row) = cut(&poly, 2, z) else { continue };
            if only_touches(&row, 2, z, walkable || closed) {
                continue;
            }
            let (x_lo, x_hi) = bounds(&row, 0);
            // The cells the triangle covers from edge to edge need no cutting: its height at
            // their corners says it all. On wide ground that is nearly every cell.
            let whole = slope.and_then(|s| Some((covered(&row, z)?, s)));
            for x in cells(x_lo, x_hi, n) {
                let (lo, hi) = match whole {
                    Some(((from, to), (gx, gz))) if x as f32 >= from && (x + 1) as f32 <= to => {
                        let mid = v[0][1] + gx * (x as f32 + 0.5 - v[0][0]) + gz * (z as f32 + 0.5 - v[0][2]);
                        let half = (gx.abs() + gz.abs()) * 0.5;
                        ((mid - half).max(y_lo), (mid + half).min(y_hi))
                    }
                    _ => {
                        let Some(bit) = cut(&row, 0, x) else { continue };
                        if only_touches(&bit, 0, x, walkable || closed) {
                            continue;
                        }
                        bounds(&bit, 1)
                    }
                };
                self.put((x + z * n) as u32, lo, hi, walkable, closed, out);
            }
        }
    }

    fn put(&mut self, col: u32, lo: f32, hi: f32, walkable: bool, closed: bool, out: &mut Vec<Solid>) {
        if !closed {
            out.push(Solid { col, lo, hi, walkable });
            return;
        }
        if self.cols.is_empty() {
            self.cols = vec![None; (self.n * self.n) as usize];
        }
        match &mut self.cols[col as usize] {
            Some((a, b, w)) => {
                if hi > *b + LEVEL {
                    *w = walkable;
                } else if hi >= *b - LEVEL {
                    *w |= walkable;
                }
                *a = a.min(lo);
                *b = b.max(hi);
            }
            empty => {
                *empty = Some((lo, hi, walkable));
                self.seen.push(col);
            }
        }
    }

    /// Ends a closed shape: its columns are solid from bottom to top.
    fn fill(&mut self, out: &mut Vec<Solid>) {
        for col in self.seen.drain(..) {
            if let Some((lo, hi, walkable)) = self.cols[col as usize].take() {
                out.push(Solid { col, lo, hi, walkable });
            }
        }
    }
}

fn bounds(p: &Poly, axis: usize) -> (f32, f32) {
    p.0[..p.1].iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v[axis]), hi.max(v[axis])))
}

/// The cells of a padded tile `n` wide that a stretch reaches into.
fn cells(lo: f32, hi: f32, n: i32) -> std::ops::RangeInclusive<i32> {
    // (A stretch ending on a cell's edge touches the next one; `only_touches` settles whose it is.)
    (lo.max(-1.0).floor() as i32).max(0)..=(hi.min(n as f32).floor() as i32).min(n - 1)
}

/// Whether what is left of a shape in cell `i` only runs along the cell's edge. A wall with no
/// thickness, exactly between two cells, belongs to the later one.
fn only_touches(p: &Poly, axis: usize, i: i32, both: bool) -> bool {
    let (lo, hi) = bounds(p, axis);
    (i + 1) as f32 - lo < TOUCH || (both && hi - (i as f32) < TOUCH)
}

/// The stretch along x that a polygon cut to row `z` covers through the whole of the row.
fn covered(row: &Poly, z: i32) -> Option<(f32, f32)> {
    let along = |edge: f32| {
        row.0[..row.1]
            .iter()
            .filter(|v| v[2] == edge)
            .fold(None, |s: Option<(f32, f32)>, v| Some(s.map_or((v[0], v[0]), |(a, b)| (a.min(v[0]), b.max(v[0])))))
    };
    let (a, b) = (along(z as f32)?, along((z + 1) as f32)?);
    Some((a.0.max(b.0), a.1.min(b.1)))
}

/// The part of a polygon between `i` and `i + 1` along an axis.
fn cut(p: &Poly, axis: usize, i: i32) -> Option<Poly> {
    let a = clip(p, axis, i as f32, 1.0);
    let b = clip(&a, axis, (i + 1) as f32, -1.0);
    (b.1 > 0).then_some(b)
}

fn clip(p: &Poly, axis: usize, edge: f32, keep: f32) -> Poly {
    let mut out: Poly = ([[0.0; 3]; 8], 0);
    let mut put = |v: [f32; 3]| {
        if out.1 < 8 {
            out.0[out.1] = v;
            out.1 += 1;
        }
    };
    for i in 0..p.1 {
        let (a, b) = (p.0[i], p.0[(i + 1) % p.1]);
        let (da, db) = ((a[axis] - edge) * keep, (b[axis] - edge) * keep);
        if da >= 0.0 {
            put(a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (da - db);
            let mut v = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
            v[axis] = edge;
            put(v);
        }
    }
    out
}
