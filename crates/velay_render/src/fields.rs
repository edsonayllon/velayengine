//! Distance fields (`RayTracing::fields`): the sun's soft shadows and the dimness of corners on devices whose cards
//! trace no rays, or instead of them.
//!
//! For each mesh it is worked out once, away from the frame, how far its surface is from every point of a grid over it;
//! boxes and balls need none, a formula says it. A frame then only lists what stands where ([`Fields::lay`]), and
//! rt_field.wgsl steps through it. What is in here stays out of the sun's shadow maps, so a shadow is never drawn twice.

use glam::{Mat4, UVec3, Vec2, Vec3};
use rustc_hash::FxHashMap;
use std::path::PathBuf;
use std::sync::Arc;
use velay_core::mesh::MeshData;
use velay_core::{MeshSource, Primitive};

/// Cells along a mesh's longest side.
const CELLS: f32 = 40.0;
/// A cell larger than this, in metres in the world, says too little: such a thing stays in the shadow maps.
const COARSE: f32 = 0.5;
/// The most cells all the grids together may have, 16 bytes each.
const MOST_CELLS: usize = 4 << 20;
/// The most things a frame holds; more stay in the shadow maps.
const MOST_THINGS: usize = 1 << 14;
/// Squares along each side of the grids that things are looked up by.
const SQUARES: usize = 96;
/// The most things a square lists.
const MOST_LISTED: u32 = 255;
/// How far about the eye corners are dimmed, in metres.
const DIM_REACH: f32 = 100.0;
/// Frames a mesh that nothing shows is kept for.
const KEPT: u64 = 600;
/// Rows of 16 bytes before the things.
const HEAD: usize = 8;
/// Rows a thing takes.
const ROWS: usize = 7;

/// A mesh's shape, in its own space.
#[derive(Clone, Debug)]
pub(crate) enum Shape {
    Box {
        half: Vec3,
    },
    Ball {
        radius: f32,
    },
    Grid(Arc<Grid>),
    /// It has none to speak of.
    None,
}

/// How far a mesh's surface is from each point of a grid over it.
#[derive(Debug)]
pub(crate) struct Grid {
    pub lo: Vec3,
    pub cell: f32,
    /// Cells each way; the points are one more.
    pub size: UVec3,
    /// What the eight corners of each cell say, as `shape_distance` in rt_field.wgsl reads them.
    pub cells: Vec<[u32; 4]>,
}

impl Grid {
    fn half(&self) -> Vec3 {
        self.size.as_vec3() * self.cell * 0.5
    }
}

/// What a shape is made from.
struct Ask {
    serial: u64,
    mesh: MeshSource,
    own: Option<Arc<MeshData>>,
    root: PathBuf,
}

enum State {
    Asked,
    Made { shape: Shape, place: u32 },
}

struct Worker {
    asks: std::sync::mpsc::Sender<Ask>,
    made: std::sync::mpsc::Receiver<(u64, Shape)>,
}

/// A thing of this frame.
#[derive(PartialEq)]
struct Thing {
    rows: [[f32; 4]; 3],
    center: Vec3,
    radius: f32,
    half: [f32; 4],
    middle: [f32; 4],
    grid: [u32; 4],
}

/// The sun as the fields need it.
pub(crate) struct Sun {
    pub to: Vec3,
    /// How far its shadows reach from the eye, as with the shadow maps.
    pub reach: f32,
    /// The tangent of its angular radius.
    pub wide: f32,
}

/// Every mesh's distances, and where this frame's things stand.
pub(crate) struct Fields {
    /// By the model's serial number.
    shapes: FxHashMap<u64, (State, u64)>,
    worker: Option<Worker>,
    frame: u64,
    things: Vec<Thing>,
    /// The last frame's, and what they were laid down for.
    was: (Vec<Thing>, [f32; 12]),
    /// This frame's are in the buffer.
    laid: bool,
    /// The grids one after the other, as the buffer has them after the frame's own rows.
    cells: Vec<[u32; 4]>,
    /// Cells of it that nothing uses any more.
    gone: usize,
    /// Cells the buffer holds already.
    sent: usize,
    /// Rows the buffer keeps for the frame.
    room: usize,
    buf: wgpu::Buffer,
    words: Vec<[u32; 4]>,
    /// The most cells this device can hold.
    most_cells: usize,
    /// Goes up when a shape comes in.
    pub epoch: u64,
}

fn buffer(device: &wgpu::Device, rows: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("distance fields"),
        size: rows as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Fields {
    pub fn new(device: &wgpu::Device) -> Fields {
        Fields {
            shapes: FxHashMap::default(),
            worker: None,
            frame: 0,
            things: Vec::new(),
            was: (Vec::new(), [f32::NAN; 12]),
            laid: false,
            cells: Vec::new(),
            gone: 0,
            sent: 0,
            room: HEAD,
            buf: buffer(device, HEAD),
            words: Vec::new(),
            // (What is over is the frame's own rows.)
            most_cells: MOST_CELLS.min(device.limits().max_storage_buffer_binding_size as usize / 32),
            epoch: 0,
        }
    }

    /// What the shaders read.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// How many things this frame holds.
    pub fn live(&self) -> usize {
        self.things.len()
    }

    /// Call before a frame's things are gone through.
    pub fn begin(&mut self) {
        self.frame += 1;
        if !std::mem::take(&mut self.laid) {
            // (The buffer holds an older frame's.)
            self.was.1 = [f32::NAN; 12];
        }
        std::mem::swap(&mut self.things, &mut self.was.0);
        self.things.clear();
        while let Some((serial, shape)) = self.worker.as_ref().and_then(|w| w.made.try_recv().ok()) {
            self.keep(serial, shape);
        }
    }

    fn keep(&mut self, serial: u64, shape: Shape) {
        self.epoch += 1;
        let (mut shape, mut place) = (shape, 0);
        if let Shape::Grid(g) = &shape {
            if self.cells.len() - self.gone + g.cells.len() > self.most_cells {
                log::warn!("distance fields: no room for another mesh's, so it goes on casting by the shadow maps");
                shape = Shape::None;
            } else {
                place = self.cells.len() as u32;
                self.cells.extend_from_slice(&g.cells);
            }
        }
        self.shapes.insert(serial, (State::Made { shape, place }, self.frame));
    }

    /// Adds the thing that `world` places, of the model with this serial number, which `mesh` is (`own` where a game
    /// registered it). False if it has no shape (yet) that says enough of it. With `at_once` it is waited for.
    pub fn add(
        &mut self,
        serial: u64,
        mesh: &MeshSource,
        own: impl FnOnce() -> Option<Arc<MeshData>>,
        root: impl FnOnce() -> PathBuf,
        world: &Mat4,
        at_once: bool,
    ) -> bool {
        if self.things.len() >= MOST_THINGS {
            return false;
        }
        if !self.shapes.contains_key(&serial) {
            self.shapes.insert(serial, (State::Asked, self.frame));
            let ask = Ask { serial, mesh: mesh.clone(), own: own(), root: root() };
            if let Some(shape) = exact(&ask.mesh) {
                self.keep(serial, shape);
            } else if at_once || !self.send(&ask) {
                self.keep(serial, made(&ask));
            }
        }
        if at_once && matches!(self.shapes[&serial].0, State::Asked) {
            while let Some((serial, shape)) = self.worker.as_ref().and_then(|w| w.made.recv().ok()) {
                self.keep(serial, shape);
                if !matches!(self.shapes[&serial].0, State::Asked) && !self.waiting() {
                    break;
                }
            }
        }
        let now = self.frame;
        let Some((State::Made { shape, place }, seen)) = self.shapes.get_mut(&serial) else { return false };
        *seen = now;
        let Some(thing) = placed(shape, *place, world) else { return false };
        self.things.push(thing);
        true
    }

    fn waiting(&self) -> bool {
        self.shapes.values().any(|s| matches!(s.0, State::Asked))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send(&mut self, ask: &Ask) -> bool {
        if self.worker.is_none() {
            let (asks, asked) = std::sync::mpsc::channel::<Ask>();
            let (tell, told) = std::sync::mpsc::channel();
            let run = move || {
                while let Ok(a) = asked.recv() {
                    if tell.send((a.serial, made(&a))).is_err() {
                        break;
                    }
                }
            };
            if std::thread::Builder::new().name("velay fields".into()).spawn(run).is_err() {
                return false;
            }
            self.worker = Some(Worker { asks, made: told });
        }
        let copy = Ask { serial: ask.serial, mesh: ask.mesh.clone(), own: ask.own.clone(), root: ask.root.clone() };
        self.worker.as_ref().is_some_and(|w| w.asks.send(copy).is_ok())
    }

    /// (A page has one thread.)
    #[cfg(target_arch = "wasm32")]
    fn send(&mut self, _: &Ask) -> bool {
        false
    }

    /// Writes this frame's things down. True if the buffer is another, and what binds it must be made again.
    pub fn lay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        eye: Vec3,
        sun: Option<Sun>,
        dims: Option<f32>,
    ) -> bool {
        self.laid = true;
        self.sweep();
        // The grids stay where they are while the eye moves about a little, and so does all that is in them.
        let step = sun.as_ref().map_or(DIM_REACH, |s| s.reach.min(DIM_REACH)) * 0.125;
        let eye = (eye / step).round() * step;
        let mut now = [eye.x, eye.y, eye.z, step, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, self.room as f32, 0.0];
        if let Some(s) = &sun {
            (now[4], now[5], now[6], now[7], now[8]) = (s.to.x, s.to.y, s.to.z, s.reach, s.wide);
        }
        now[9] = dims.unwrap_or(-1.0);
        if self.sent == self.cells.len() && now == self.was.1 && self.things == self.was.0 {
            return false;
        }
        self.was.1 = now;
        self.words.clear();
        self.words.resize(HEAD, [0; 4]);
        let first = HEAD as u32;
        self.words[0] = [first, self.things.len() as u32, 0, 0];
        // (Where the grids begin is known once all the rest is laid: the things are written last.)
        self.words.resize(HEAD + self.things.len() * ROWS, [0; 4]);
        if let Some(sun) = sun {
            let (u, v) = sun.to.any_orthonormal_pair();
            self.words[4] = u.extend(0.0).to_array().map(f32::to_bits);
            self.words[5] = v.extend(0.0).to_array().map(f32::to_bits);
            // (The sun's edge spreads with the way its shadow falls.)
            let spread = sun.wide.max(1e-3) * sun.reach * 2.0;
            self.squares(2, eye, sun.reach + step, |p| Vec2::new(p.dot(u), p.dot(v)), spread);
        }
        if let Some(radius) = dims {
            self.squares(6, eye, DIM_REACH + step, |p| Vec2::new(p.x, p.z), radius);
        }
        let mut replaced = false;
        if self.words.len() > self.room || self.room + self.cells.len() > self.buf.size() as usize / 16 {
            let room = self.words.len().next_power_of_two().max(1024);
            let most = device.limits().max_storage_buffer_binding_size as usize / 16;
            let rows =
                (room + (self.cells.len() * 5 / 4).next_multiple_of(4096)).min(most).max(room + self.cells.len());
            self.room = room;
            self.was.1[10] = room as f32;
            self.buf = buffer(device, rows);
            self.sent = 0;
            replaced = true;
        }
        for (i, t) in self.things.iter().enumerate() {
            let rows = &mut self.words[HEAD + i * ROWS..][..ROWS];
            for (out, row) in rows.iter_mut().zip(t.rows) {
                *out = row.map(f32::to_bits);
            }
            rows[3] = t.center.extend(t.radius).to_array().map(f32::to_bits);
            rows[4] = t.half.map(f32::to_bits);
            rows[5] = t.middle.map(f32::to_bits);
            rows[6] = [t.grid[0], t.grid[1], t.grid[2], t.grid[3] + self.room as u32];
        }
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(&self.words));
        if self.sent < self.cells.len() {
            let at = (self.room + self.sent) as u64 * 16;
            queue.write_buffer(&self.buf, at, bytemuck::cast_slice(&self.cells[self.sent..]));
            self.sent = self.cells.len();
        }
        replaced
    }

    /// Lists, for each square of a grid about `eye`, the things over it that are `more` metres from it or less.
    /// Rows `g` and the next tell the shader where it is.
    fn squares(&mut self, g: usize, eye: Vec3, reach: f32, on: impl Fn(Vec3) -> Vec2, more: f32) {
        let eye = on(eye);
        let spots: Vec<(Vec2, f32)> = self.things.iter().map(|t| (on(t.center) - eye, t.radius + more)).collect();
        // No wider than what stands there.
        let needed = spots.iter().map(|(p, r)| p.abs().max_element() + r).fold(0.0, f32::max);
        let half = needed.min(reach).max(1e-3);
        let per = SQUARES as f32 / (2.0 * half);
        // What each square lists, as (square, thing) in the order of the things.
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut many = vec![0u32; SQUARES * SQUARES];
        let mut full = false;
        for (i, (p, r)) in spots.iter().enumerate() {
            let to = |v: f32| ((v + half) * per).floor();
            let (lo, hi) = (*p - *r, *p + *r);
            let last = SQUARES as f32 - 1.0;
            if to(hi.x) < 0.0 || to(hi.y) < 0.0 || to(lo.x) > last || to(lo.y) > last {
                continue;
            }
            for y in to(lo.y).max(0.0) as usize..=to(hi.y).min(last) as usize {
                for x in to(lo.x).max(0.0) as usize..=to(hi.x).min(last) as usize {
                    // (The square's place nearest to its middle.)
                    let a = Vec2::new(x as f32, y as f32) / per - half;
                    let near = p.clamp(a, a + 1.0 / per);
                    if near.distance_squared(*p) > r * r {
                        continue;
                    }
                    let square = y * SQUARES + x;
                    if many[square] < MOST_LISTED {
                        many[square] += 1;
                        pairs.push((square as u32, i as u32));
                    } else {
                        full = true;
                    }
                }
            }
        }
        if full {
            log::debug!("distance fields: more than {MOST_LISTED} things over one place, and some are left out");
        }
        let corner = eye - half;
        self.words[g] = [corner.x, corner.y, per, SQUARES as f32].map(f32::to_bits);
        let heads = self.words.len();
        self.words[g + 1][0] = heads as u32;
        let begin = (heads + (SQUARES * SQUARES).div_ceil(4)) * 4;
        let mut next = 0;
        let (mut head, mut free) = (Vec::with_capacity(many.len()), Vec::with_capacity(many.len()));
        for n in &many {
            head.push((begin as u32 + next) << 8 | n);
            free.push(next);
            next += n;
        }
        let mut flat = vec![0u32; pairs.len()];
        for (square, i) in pairs {
            let at = &mut free[square as usize];
            flat[*at as usize] = i;
            *at += 1;
        }
        for list in [head, flat] {
            self.words.extend(list.chunks(4).map(|c| std::array::from_fn(|i| c.get(i).copied().unwrap_or(0))));
        }
    }

    /// Forgets meshes that nothing has shown for a while, and closes the gaps they leave once those are large.
    fn sweep(&mut self) {
        let now = self.frame;
        let (gone, cells) = (&mut self.gone, self.cells.len());
        self.shapes.retain(|_, (state, seen)| {
            let keep = matches!(state, State::Asked) || now - *seen < KEPT;
            if let (false, State::Made { shape: Shape::Grid(g), .. }) = (keep, &*state) {
                *gone += g.cells.len();
            }
            keep
        });
        // (Moved together when half is gone, and whenever they would not fit in the buffer otherwise.)
        let wasteful = *gone * 2 > cells && *gone >= 1 << 16;
        if *gone == 0 || !(wasteful || cells > self.most_cells) {
            return;
        }
        let mut moved: FxHashMap<u32, u32> = FxHashMap::default();
        self.cells.clear();
        for (state, _) in self.shapes.values_mut() {
            if let State::Made { shape: Shape::Grid(g), place } = state {
                let new = self.cells.len() as u32;
                moved.insert(*place, new);
                *place = new;
                self.cells.extend_from_slice(&g.cells);
            }
        }
        for t in self.things.iter_mut().filter(|t| t.middle[3] > 0.0) {
            t.grid[3] = moved[&t.grid[3]];
        }
        (self.gone, self.sent) = (0, 0);
    }
}

/// The shape of a mesh that a formula gives.
fn exact(mesh: &MeshSource) -> Option<Shape> {
    match mesh {
        MeshSource::Primitive(Primitive::Cube { size }) => {
            Some(Shape::Box { half: Vec3::from_array(*size).abs() * 0.5 })
        }
        MeshSource::Primitive(Primitive::Plane { size }) => {
            Some(Shape::Box { half: Vec3::new(size[0].abs() * 0.5, 0.0, size[1].abs() * 0.5) })
        }
        MeshSource::Primitive(Primitive::Sphere { radius }) => Some(Shape::Ball { radius: radius.abs() }),
        _ => None,
    }
}

fn made(ask: &Ask) -> Shape {
    let model = match crate::land::plain(&ask.mesh, ask.own.as_deref(), Some(&ask.root)) {
        Ok(m) => m,
        // (The model itself is told of where it is loaded.)
        Err(_) => return Shape::None,
    };
    let mut at: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for p in model.parts.iter().filter(|p| !p.mesh.is_skinned()) {
        let first = at.len() as u32;
        at.extend(p.mesh.positions.iter().map(|p| Vec3::from_array(*p)));
        triangles.extend(p.mesh.indices.as_chunks::<3>().0.iter().map(|t| t.map(|i| first + i)));
    }
    grid_of(&at, &triangles).map_or(Shape::None, |g| Shape::Grid(Arc::new(g)))
}

/// How `world` places a shape, if it can be told from the distances in its own space how far it is in the world.
fn placed(shape: &Shape, place: u32, world: &Mat4) -> Option<Thing> {
    let axes = [world.x_axis, world.y_axis, world.z_axis].map(|a| a.truncate());
    let long = axes.map(|a| a.length());
    let least = long[0].min(long[1]).min(long[2]);
    if !(least > 1e-6 && world.is_finite()) {
        return None;
    }
    let square = |a: usize, b: usize| (axes[a].dot(axes[b]) / (long[a] * long[b])).abs() < 1e-3;
    if !(square(0, 1) && square(1, 2) && square(2, 0)) {
        return None;
    }
    let scale = Vec3::from_array(long);
    // (A box is as well known stretched as not; of the others only the least of it is.)
    let (own, half, middle, least, grid) = match shape {
        Shape::Box { half } => {
            let turned = Mat4::from_cols(
                (axes[0] / long[0]).extend(0.0),
                (axes[1] / long[1]).extend(0.0),
                (axes[2] / long[2]).extend(0.0),
                world.w_axis,
            );
            (turned.inverse(), *half * scale, Vec3::ZERO.extend(0.0), 1.0, [0; 4])
        }
        Shape::Ball { radius } => (world.inverse(), Vec3::splat(*radius), Vec3::ZERO.extend(-1.0), least, [0; 4]),
        Shape::Grid(g) => {
            if g.cell * scale.max_element() > COARSE {
                return None;
            }
            let UVec3 { x, y, z } = g.size;
            (world.inverse(), g.half(), (g.lo + g.half()).extend(g.cell), least, [x, y, z, place])
        }
        Shape::None => return None,
    };
    let (center, radius) = match shape {
        Shape::Box { .. } => (world.w_axis.truncate(), half.length()),
        Shape::Ball { .. } => (world.w_axis.truncate(), half.x * scale.max_element()),
        _ => (world.transform_point3(middle.truncate()), (half * scale).length()),
    };
    let rows = own.transpose().to_cols_array_2d();
    Some(Thing {
        rows: [rows[0], rows[1], rows[2]],
        center,
        radius,
        half: half.extend(least).to_array(),
        middle: middle.to_array(),
        grid,
    })
}

/// The place of a triangle nearest to `p` (Ericson, Real-Time Collision Detection, 5.1.5).
fn nearest_on([a, b, c]: [Vec3; 3], p: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3).max(1e-30));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6).max(1e-30));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-30));
    }
    let k = 1.0 / (va + vb + vc);
    a + ab * (vb * k) + ac * (vc * k)
}

/// Works out how far the surface is from the points of a grid over a mesh. `None` for one without any triangles.
fn grid_of(at: &[Vec3], triangles: &[[u32; 3]]) -> Option<Grid> {
    let corners = |t: &[u32; 3]| Some([*at.get(t[0] as usize)?, *at.get(t[1] as usize)?, *at.get(t[2] as usize)?]);
    let sound: Vec<[Vec3; 3]> =
        (triangles.iter().filter_map(corners)).filter(|t| t.iter().all(|p| p.is_finite())).collect();
    let (lo, hi) =
        (sound.iter().flatten()).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let long = (hi - lo).max_element();
    // (Larger, and squares of distances in it are more than an `f32` holds.)
    if !(long > 1e-6 && long < 1e9) {
        return None;
    }
    let cell = long / CELLS;
    let size = ((hi - lo) / cell - 1e-3).ceil().max(Vec3::ONE).as_uvec3() + 2;
    // (The mesh in the middle, so that a flat one doesn't lie in a plane of its points.)
    let lo = (lo + hi) * 0.5 - size.as_vec3() * cell * 0.5;
    let n = (size + 1).as_usizevec3();
    let many = n.x * n.y * n.z;
    let index = |x: usize, y: usize, z: usize| x + n.x * (y + n.y * z);
    let point = |x: usize, y: usize, z: usize| lo + Vec3::new(x as f32, y as f32, z as f32) * cell;

    // The nearest triangle: each tells the points about it, and those tell the rest.
    let mut near: Vec<(f32, u32)> = vec![(f32::INFINITY, u32::MAX); many];
    let last = Vec3::new(n.x as f32, n.y as f32, n.z as f32) - 1.0;
    for (i, t) in sound.iter().enumerate() {
        let a = ((t[0].min(t[1]).min(t[2]) - lo) / cell - 1.0).ceil().max(Vec3::ZERO).as_usizevec3();
        let b = ((t[0].max(t[1]).max(t[2]) - lo) / cell + 1.0).floor().min(last).as_usizevec3();
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let p = point(x, y, z);
                    let d = nearest_on(*t, p).distance_squared(p);
                    let here = &mut near[index(x, y, z)];
                    if d < here.0 {
                        *here = (d, i as u32);
                    }
                }
            }
        }
    }
    for _ in 0..2 {
        for way in 0..8 {
            let turn = |v: usize, n: usize, bit: usize| if way & bit == 0 { v } else { n - 1 - v };
            for z in 0..n.z {
                for y in 0..n.y {
                    for x in 0..n.x {
                        let (x, y, z) = (turn(x, n.x, 1), turn(y, n.y, 2), turn(z, n.z, 4));
                        let back = |v: usize, n: usize, bit: usize| {
                            if way & bit == 0 { v.checked_sub(1) } else { (v + 1 < n).then_some(v + 1) }
                        };
                        let (bx, by, bz) = (back(x, n.x, 1), back(y, n.y, 2), back(z, n.z, 4));
                        let from = [
                            bx.map(|x| index(x, y, z)),
                            by.map(|y| index(x, y, z)),
                            bz.map(|z| index(x, y, z)),
                            bx.zip(by).map(|(x, y)| index(x, y, z)),
                            by.zip(bz).map(|(y, z)| index(x, y, z)),
                            bx.zip(bz).map(|(x, z)| index(x, y, z)),
                        ];
                        let p = point(x, y, z);
                        let mut here = near[index(x, y, z)];
                        for i in from.into_iter().flatten().map(|f| near[f].1) {
                            if i != u32::MAX && i != here.1 {
                                let d = nearest_on(sound[i as usize], p).distance_squared(p);
                                if d < here.0 {
                                    here = (d, i);
                                }
                            }
                        }
                        near[index(x, y, z)] = here;
                    }
                }
            }
        }
    }

    // What lies inside: looked along each axis, a closed mesh is entered as often as it is left. Two of the three say.
    let mut votes = vec![0u8; many];
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let (across, up, deep) = (n[u], n[v], n[axis]);
        let mut met: Vec<(u32, f32, i8)> = Vec::new();
        for t in &sound {
            // (A hair aside, or a ray would run along an edge where two triangles meet.)
            let flat = t.map(|p| ((p - lo) / cell).to_array()).map(|p| Vec2::new(p[u] - 1.37e-3, p[v] - 2.11e-3));
            let area = (flat[1] - flat[0]).perp_dot(flat[2] - flat[0]);
            if area == 0.0 {
                continue;
            }
            let (a, b) = (flat[0].min(flat[1]).min(flat[2]), flat[0].max(flat[1]).max(flat[2]));
            for y in a.y.ceil().max(0.0) as usize..=b.y.floor().clamp(0.0, up as f32 - 1.0) as usize {
                for x in a.x.ceil().max(0.0) as usize..=b.x.floor().clamp(0.0, across as f32 - 1.0) as usize {
                    let p = Vec2::new(x as f32, y as f32);
                    let w = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| (flat[i] - p).perp_dot(flat[j] - p) / area);
                    if w.iter().all(|w| *w >= 0.0) {
                        let depth: f32 = (0..3).map(|i| w[i] * ((t[i] - lo) / cell)[axis]).sum();
                        met.push(((y * across + x) as u32, depth, if area > 0.0 { 1 } else { -1 }));
                    }
                }
            }
        }
        met.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        for line in met.chunk_by(|a, b| a.0 == b.0) {
            if line.iter().map(|m| m.2 as i32).sum::<i32>() != 0 {
                continue; // (Open: it says nothing.)
            }
            let (x, y) = (line[0].0 as usize % across, line[0].0 as usize / across);
            let mut turns = 0;
            for pair in line.windows(2) {
                turns += pair[0].2 as i32;
                if turns == 0 {
                    continue;
                }
                for z in pair[0].1.ceil().max(0.0) as usize..deep.min((pair[1].1.floor() + 1.0).max(0.0) as usize) {
                    let mut c = [0; 3];
                    (c[axis], c[u], c[v]) = (z, x, y);
                    votes[index(c[0], c[1], c[2])] += 1;
                }
            }
        }
    }
    let inside = |x: usize, y: usize, z: usize| votes[index(x, y, z)] >= 2;

    // What is thinner than a cell has no point inside it, and light would pass: it is held a little thicker.
    let distance = |i: usize| {
        let (x, y, z) = (i % n.x, i / n.x % n.y, i / (n.x * n.y));
        let d = near[i].0.sqrt();
        if inside(x, y, z) {
            return -d;
        }
        let p = point(x, y, z);
        let on = ((nearest_on(sound[near[i].1 as usize], p) - lo) / cell).floor().max(Vec3::ZERO).as_usizevec3();
        let solid = (on.z.saturating_sub(1)..=(on.z + 2).min(n.z - 1)).any(|z| {
            (on.y.saturating_sub(1)..=(on.y + 2).min(n.y - 1))
                .any(|y| (on.x.saturating_sub(1)..=(on.x + 2).min(n.x - 1)).any(|x| inside(x, y, z)))
        });
        if solid { d } else { d - 0.55 * cell }
    };
    let far: Vec<f32> = (0..many).map(distance).collect();
    let range = size.as_vec3().length() * cell;
    let whole = |v: f32| ((v / range).clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let mut cells = Vec::with_capacity((size.x * size.y * size.z) as usize);
    for z in 0..size.z as usize {
        for y in 0..size.y as usize {
            for x in 0..size.x as usize {
                let two = |y, z| whole(far[index(x, y, z)]) | whole(far[index(x + 1, y, z)]) << 16;
                cells.push([two(y, z), two(y + 1, z), two(y, z + 1), two(y + 1, z + 1)]);
            }
        }
    }
    Some(Grid { lo, cell, size, cells })
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Grid {
        fn at(&self, p: Vec3) -> f32 {
            let q = (p - self.lo) / self.cell;
            let c = q.floor().max(Vec3::ZERO).as_uvec3().min(self.size - 1);
            let f = q - c.as_vec3();
            let v = self.cells[(c.x + self.size.x * (c.y + self.size.y * c.z)) as usize];
            let range = self.size.as_vec3().length() * self.cell;
            let own = |w: u32| {
                let [a, b] = [w as u16 as i16, (w >> 16) as u16 as i16].map(|v| v as f32 / 32767.0 * range);
                a + (b - a) * f.x
            };
            let [a, b, c, d] = v.map(own);
            let (a, b) = (a + (b - a) * f.y, c + (d - c) * f.y);
            a + (b - a) * f.z
        }
    }

    fn of(m: &MeshData) -> Grid {
        let at: Vec<Vec3> = m.positions.iter().map(|p| (*p).into()).collect();
        grid_of(&at, m.indices.as_chunks::<3>().0).unwrap()
    }

    /// Against what a formula says, in and about the mesh.
    #[test]
    fn a_grid_says_how_far_the_surface_is() {
        let ball = of(&MeshData::from_primitive(&Primitive::Sphere { radius: 1.0 }));
        let (length, r) = (2.0, 0.4);
        let tin = of(&MeshData::from_primitive(&Primitive::Cylinder { radius: r, height: length }));
        for i in 0..2000 {
            let v = Vec3::new((i * 37 % 200) as f32, (i * 91 % 200) as f32, (i * 53 % 200) as f32) / 100.0 - 1.0;
            let d = ball.at(v) - (v.length() - 1.0);
            assert!(d.abs() < 0.02, "a ball at {v}: {d}");
            let p = v * Vec3::new(0.42, 1.0, 0.42);
            let off = Vec2::new(Vec2::new(p.x, p.z).length() - r, p.y.abs() - length * 0.5);
            let true_d = off.max(Vec2::ZERO).length() + off.max_element().min(0.0);
            let d = tin.at(p) - true_d;
            assert!(d.abs() < 0.03, "a cylinder at {p}: {d} from {true_d}");
        }
    }

    /// A card has no inside. Light must not get through it all the same, wherever in a cell it lies.
    #[test]
    fn a_card_is_held_thick_enough_to_stop_light() {
        for turn in [0.0f32, 0.3, 0.785, 1.1] {
            let q = glam::Quat::from_euler(glam::EulerRot::XYZ, turn, turn * 0.7, 0.2);
            let at = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
                .map(|p| q * Vec3::from_array(p));
            let g = grid_of(&at, &[[0, 1, 2], [0, 2, 3]]).unwrap();
            for i in 0..400 {
                let p = q * (Vec3::new((i % 20) as f32, 0.0, (i / 20) as f32) / 10.5 - Vec3::new(0.9, 0.0, 0.9));
                assert!(g.at(p) < 0.0, "turned {turn}, at {p}: {}", g.at(p));
            }
        }
    }

    #[test]
    fn a_mesh_out_of_all_measure_has_no_grid() {
        for far in [1e12f32, 1e25, f32::MAX] {
            let at = [Vec3::ZERO, Vec3::X * far, Vec3::Z * far];
            assert!(grid_of(&at, &[[0, 1, 2]]).is_none(), "{far}");
        }
    }

    #[test]
    fn what_a_grid_says_too_little_of_stays_out() {
        let tin =
            Shape::Grid(Arc::new(of(&MeshData::from_primitive(&Primitive::Cylinder { radius: 0.5, height: 1.0 }))));
        assert!(placed(&tin, 0, &Mat4::IDENTITY).is_some());
        assert!(placed(&tin, 0, &Mat4::from_scale(Vec3::splat(40.0))).is_none(), "its cells are a metre");
        let leaning = Mat4::from_cols_array(&[1., 0., 0., 0., 0.7, 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]);
        assert!(placed(&tin, 0, &leaning).is_none());
        let long = placed(&Shape::Box { half: Vec3::ONE }, 0, &Mat4::from_scale(Vec3::new(50.0, 1.0, 2.0))).unwrap();
        assert_eq!(long.half, [50.0, 1.0, 2.0, 1.0]);
    }
}
