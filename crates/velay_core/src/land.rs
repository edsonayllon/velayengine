//! Ground ([`Terrain`]): hills from noise, worn by water, sculpted and painted by strokes, and cut
//! by the roads that cross it.

use crate::component::Component;
use crate::entity::EntityId;
use crate::heights::{self, Heights};
use crate::kept::{Kept, Same};
use crate::mesh::MeshData;
use crate::noise::{Chance, noise, smoothstep};
use crate::spline::{Line, Road, STEP, Spline, place_of};
use crate::world::World;
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}
fn is_false(v: &bool) -> bool {
    !*v
}
fn is_here(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}
fn is_first(v: &usize) -> bool {
    *v == 0
}

/// The most samples a terrain has along a side.
const MOST: u32 = 1025;

/// Ground, with the entity's origin in its middle: say how hilly it is, then sculpt it with
/// `strokes`. It is drawn by itself and needs no mesh; its heights are worked out from this, so
/// nothing large is ever saved. A `Collider {}` on the same entity makes it solid. `Road`s that
/// cross it are cut into it, and `Scatter` stands things on it.
///
/// `paint` colours it: grass, earth and rock by how steep it is, unless you give your own. A
/// `MeshRenderer` on it can say what else the material is: its `base_color` tints the paint.
/// Pictures go in `paint`, a texture each.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Terrain {
    /// Metres along the entity's x and z.
    pub size: [f32; 2],
    /// Metres between the places its height is known at. Finer than the narrowest thing sculpted;
    /// at most 1024 of them fit along a side, so a larger ground is coarser.
    pub spacing: f32,
    /// Another seed, another land.
    pub seed: u32,
    /// Hills and hollows, each laid over the ones before. None is flat.
    pub hills: Vec<Hills>,
    /// How much rain has worn it, 0 to 1: gullies down the slopes, and what they carried down
    /// spread at their feet. It takes a moment to work out on a large ground.
    #[serde(skip_serializing_if = "is_zero")]
    pub erosion: f32,
    /// Sculpting, in order, over the hills.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub strokes: Vec<Stroke>,
    /// What covers it, each over the ones before.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub paint: Vec<Paint>,
    /// Where its middle is in a wider land it is a square of, in metres: hills, patches and pictures go on
    /// from there, so that squares side by side meet.
    #[serde(skip_serializing_if = "is_here")]
    pub offset: [f32; 2],
    /// A file its heights are read from in place of `hills` and `erosion`, a project path. `level.partition
    /// {ground}` makes one for each square it cuts a land into; `strokes` still go over them.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub heights: String,
    /// It is only what is seen of a wide land from afar, where its squares aren't in: nothing stands on it
    /// unless it names it.
    #[serde(skip_serializing_if = "is_false")]
    pub backdrop: bool,
    pub visible: bool,
}

impl Default for Terrain {
    fn default() -> Self {
        Terrain {
            size: [200.0, 200.0],
            spacing: 1.0,
            seed: 0,
            hills: vec![Hills::default()],
            erosion: 0.0,
            strokes: Vec::new(),
            paint: Vec::new(),
            offset: [0.0; 2],
            heights: String::new(),
            backdrop: false,
            visible: true,
        }
    }
}

impl Component for Terrain {
    const NAME: &'static str = "Terrain";
}

/// Hills of one size, in [`Terrain::hills`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Hills {
    /// Metres from the lowest hollow to the highest top, about.
    pub height: f32,
    /// Metres from one hill to the next, about.
    pub breadth: f32,
    /// How much smaller ups and downs they carry, 0 (smooth downs) to 1 (broken ground).
    pub rough: f32,
    /// Sharp crests and valleys between, as mountains have, instead of rounded hills.
    #[serde(skip_serializing_if = "is_false")]
    pub ridged: bool,
}

impl Default for Hills {
    fn default() -> Self {
        Hills { height: 6.0, breadth: 80.0, rough: 0.35, ridged: false }
    }
}

/// One stroke of a round brush over a [`Terrain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Stroke {
    pub tool: StrokeTool,
    /// Where it is put down, along the entity's x and z.
    pub at: [f32; 2],
    /// Where it is drawn to in a straight line, for a ridge, a river bed or a wall. Unset, a dab.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<[f32; 2]>,
    /// Metres from the middle of the brush to its edge.
    pub radius: f32,
    /// `raise`: metres up, or down below 0. `flatten`: the height it is brought to; unset, the
    /// height that is there at `at`. `roughen`: metres from low to high of the bumps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    /// `flatten` along a line: the height it is brought to at `to`, for a ramp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height_to: Option<f32>,
    /// How much of its work it does, 0 to 1.
    pub strength: f32,
    /// How much of the brush is soft edge, 0 (a cliff round it) to 1 (it falls off from the
    /// middle).
    pub soft: f32,
    /// `paint`: which of the terrain's `paint` it lays on, counted from 0.
    #[serde(skip_serializing_if = "is_first")]
    pub layer: usize,
}

impl Default for Stroke {
    fn default() -> Self {
        Stroke {
            tool: StrokeTool::Raise,
            at: [0.0; 2],
            to: None,
            radius: 10.0,
            height: None,
            height_to: None,
            strength: 1.0,
            soft: 0.7,
            layer: 0,
        }
    }
}

/// What a [`Stroke`] does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StrokeTool {
    /// Lifts the ground by `height` metres (2 unless set), or digs.
    #[default]
    Raise,
    /// Makes it level: a building plot, a plateau, a ramp.
    Flatten,
    /// Takes off bumps and edges.
    Smooth,
    /// Adds bumps a metre or a few across.
    Roughen,
    /// Lays one of `paint` on it whatever its slope and height.
    Paint,
}

/// Something that covers a [`Terrain`] where the ground is right for it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Paint {
    /// Linear RGB. It multiplies `texture`, if there is one.
    pub color: [f32; 3],
    /// A picture of it from above that repeats, a project path.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub texture: String,
    /// Metres one repeat of `texture` covers.
    pub tile: f32,
    /// It lies where the ground is this steep, in degrees from level, from and to.
    pub slope_deg: [f32; 2],
    /// It lies this high, in metres, from and to: snow on the tops, sand by the water. Unset, at
    /// every height.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<[f32; 2]>,
    /// It lies in patches about this many metres across, over about half the ground. 0 is all of it.
    #[serde(skip_serializing_if = "is_zero")]
    pub patches: f32,
    /// Only where a `paint` stroke puts it.
    #[serde(skip_serializing_if = "is_false")]
    pub by_hand: bool,
}

impl Default for Paint {
    fn default() -> Self {
        Paint {
            color: [0.075, 0.12, 0.03],
            texture: String::new(),
            tile: 4.0,
            slope_deg: [0.0, 90.0],
            height: None,
            patches: 0.0,
            by_hand: false,
        }
    }
}

impl Terrain {
    /// What covers it: its own `paint`, or grass, earth and rock.
    pub fn covers(&self) -> Vec<Paint> {
        if !self.paint.is_empty() {
            return self.paint.clone();
        }
        vec![
            Paint::default(),
            Paint { color: [0.12, 0.125, 0.04], patches: 14.0, ..Default::default() },
            Paint { color: [0.13, 0.088, 0.05], slope_deg: [24.0, 90.0], ..Default::default() },
            Paint { color: [0.165, 0.145, 0.115], slope_deg: [34.0, 90.0], ..Default::default() },
        ]
    }

    /// The part of it the hills and the rain make, before anyone sculpts it.
    fn wild(&self) -> Terrain {
        Terrain { strokes: Vec::new(), paint: Vec::new(), visible: true, ..self.clone() }
    }

    fn grid(&self) -> Grid {
        self.grid_of(MOST)
    }

    /// Its samples, at most `most` of them along a side.
    fn grid_of(&self, most: u32) -> Grid {
        let size = self.size.map(|v| if v.is_finite() { v.clamp(0.1, 100_000.0) } else { 200.0 });
        let spacing = if self.spacing.is_finite() { self.spacing.max(0.01) } else { 1.0 };
        let [cols, rows] = size.map(|v| ((v / spacing).round() as u32 + 1).clamp(2, most) as usize);
        Grid { cols, rows, size }
    }
}

/// Where a terrain's heights are known.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Grid {
    cols: usize,
    rows: usize,
    size: [f32; 2],
}

impl Grid {
    fn cell(&self) -> Vec2 {
        Vec2::new(self.size[0] / (self.cols - 1) as f32, self.size[1] / (self.rows - 1) as f32)
    }

    fn at(&self, col: usize, row: usize) -> Vec2 {
        Vec2::new(col as f32, row as f32) * self.cell() - Vec2::from(self.size) * 0.5
    }

    /// The samples no further than `far` from the box `lo` to `hi`, as columns and rows.
    fn near(&self, lo: Vec2, hi: Vec2, far: f32) -> [std::ops::Range<usize>; 2] {
        let half = Vec2::from(self.size) * 0.5;
        let a = (lo - far + half) / self.cell();
        let b = (hi + far + half) / self.cell();
        let span = |a: f32, b: f32, n: usize| {
            let from = (a.ceil().max(0.0) as usize).min(n);
            from..((b.floor() + 1.0).max(0.0) as usize).clamp(from, n)
        };
        [span(a.x, b.x, self.cols), span(a.y, b.y, self.rows)]
    }
}

/// A road's place in the ground.
#[derive(Clone, Debug, PartialEq)]
pub struct Bed {
    pub road: EntityId,
    /// Its middle, in the terrain's space.
    pub line: Line,
    /// How far its left and right edges stand above or below its middle at each point: 0 but where
    /// it crosses a road that was there before, which slopes its own way.
    pub edges: Vec<[f32; 2]>,
}

/// A [`Terrain`] as it is: its heights, and where strokes painted it.
#[derive(Clone, Debug, PartialEq)]
pub struct Ground {
    /// Samples along x and along z.
    pub cols: usize,
    pub rows: usize,
    /// Metres along x and z, the origin in the middle.
    pub size: [f32; 2],
    /// Row by row along +z, each along +x, in metres.
    pub heights: Vec<f32>,
    /// What covers it.
    pub covers: Vec<Paint>,
    /// For each of `covers` that strokes laid on, how much at each sample, 0 to 1.
    pub painted: Vec<Option<Vec<f32>>>,
    /// How firmly roads hold each sample, 0 (not at all) to 1 (it is under one); empty without any.
    pub firm: Vec<f32>,
    /// The roads on it, in the order they were laid.
    pub beds: Vec<Bed>,
    seed: u32,
    offset: Vec2,
    /// The heights of its file, where it has one, which know the ground just beside it too.
    file: Option<Arc<Heights>>,
}

/// A road as a terrain sees it: whose, what, along which curve, and that curve's place.
type Crossing = (EntityId, Road, Spline, Mat4);

/// The roads that lie on terrain `t`, in the order of their ids.
fn crossings(world: &World, t: EntityId) -> Vec<Crossing> {
    let roads = world.view::<Road>();
    if roads.is_empty() {
        return Vec::new();
    }
    let splines = world.view::<Spline>();
    let into = place_of(world, t).inverse();
    let mut out: Vec<Crossing> = roads
        .iter()
        .filter_map(|(e, r)| Some((e, r.clone(), splines.get(e)?.clone())))
        .filter(|(e, r, _)| terrain_of_road(world, *e, r) == Some(t))
        .map(|(e, r, s)| {
            (e, Road { color: [0.0; 3], texture: String::new(), lines: None, ..r }, s, into * place_of(world, e))
        })
        .collect();
    out.sort_by_key(|c| c.0);
    out
}

/// The terrain a road is on: the one it names, or else the first that one of its points is over.
fn terrain_of_road(world: &World, e: EntityId, road: &Road) -> Option<EntityId> {
    let terrains = world.view::<Terrain>();
    if !road.on.is_empty() {
        return world.find(&road.on).filter(|t| terrains.contains(*t));
    }
    // (One that goes its own way and leaves the ground alone has nothing to do with it.)
    if road.own_height && road.uncut {
        return None;
    }
    let spline = world.get::<Spline>(e)?;
    let here = place_of(world, e);
    let mut all: Vec<EntityId> = terrains.iter().filter(|(_, t)| !t.backdrop).map(|(e, _)| e).collect();
    all.sort_unstable();
    all.into_iter().find(|t| {
        let into = place_of(world, *t).inverse() * here;
        let half = Vec2::from(terrains.get(*t).unwrap().grid().size) * 0.5;
        spline.points.iter().any(|p| {
            let p = into.transform_point3(Vec3::from_array(*p));
            p.x.abs() <= half.x && p.z.abs() <= half.y
        })
    })
}

/// The ground a road is on, and whose it is.
pub(crate) fn ground_of_road(world: &World, e: EntityId, road: &Road) -> Option<(EntityId, Arc<Ground>)> {
    let t = terrain_of_road(world, e, road)?;
    Some((t, ground(world, t)?))
}

/// The terrain called `name`, or with no name the first there is that isn't a backdrop.
pub fn terrain_named(world: &World, name: &str) -> Option<EntityId> {
    let terrains = world.view::<Terrain>();
    if name.is_empty() {
        terrains.iter().filter(|(_, t)| !t.backdrop).map(|(e, _)| e).min()
    } else {
        world.find(name).filter(|t| terrains.contains(*t))
    }
}

/// The ground of terrain entity `e`, roads cut in, or `None` where `e` has no `Terrain`.
pub fn ground(world: &World, e: EntityId) -> Option<Arc<Ground>> {
    static WILD: Kept<Terrain, Vec<f32>> = Kept::new();
    type Key = (Terrain, Vec<Crossing>, Option<Same<Heights>>);
    static GROUND: Kept<Key, Ground> = Kept::new();
    let terrain = Terrain { visible: true, ..world.get::<Terrain>(e)? };
    let roads = crossings(world, e);
    // (A file that can't be read leaves the ground its hills.)
    let file = (!terrain.heights.is_empty())
        .then(|| heights::read(world.resource::<crate::AssetRoot>().map(|r| r.0.as_path()), &terrain.heights))
        .flatten();
    Some(GROUND.get(world, e, (terrain, roads, file.map(Same)), |(terrain, roads, file)| {
        if let Some(Same(file)) = file {
            let grid = Grid { cols: file.cols, rows: file.rows, ..terrain.grid() };
            return build(terrain, grid, file.own(), Some(file.clone()), roads);
        }
        // Rain takes far longer than sculpting, which is done stroke by stroke.
        let wild = WILD.get_alike(world, e, terrain.wild(), |t| wild_heights(t, t.grid()));
        build(terrain, terrain.grid(), (*wild).clone(), None, roads)
    }))
}

/// One square of a land cut up by [`cut`].
pub struct Square {
    /// Its column and row.
    pub at: [usize; 2],
    /// Its middle in the land's own space.
    pub middle: Vec2,
    /// What it is without its heights, which the caller keeps in a file and names here.
    pub terrain: Terrain,
    pub heights: Heights,
}

/// A land cut into squares.
pub struct Cut {
    pub squares: Vec<Square>,
    /// All of it, coarse and everywhere a little lower than the squares are: what is seen of it from afar.
    pub backdrop: Terrain,
    pub backdrop_heights: Heights,
    /// Where the roads on it lie now that they are part of it: whose, and the middle in the land's space.
    pub roads: Vec<(EntityId, Vec<Vec3>, bool)>,
}

/// The most samples a land to be cut has along a side.
const MOST_CUT: u32 = 8193;
/// The most samples a backdrop has along a side.
const MOST_FAR: usize = 513;
/// Metres a backdrop keeps under the lowest ground near each of its samples.
const UNDER: f32 = 0.25;

/// Works out the land of terrain `e` at its full `spacing`, however wide it is, with its rain, strokes and roads,
/// and cuts it into squares about `square` metres to a side.
pub fn cut(world: &World, e: EntityId, square: f32) -> Result<Cut, String> {
    let t = world.get::<Terrain>(e).ok_or("it has no Terrain")?;
    if !t.heights.is_empty() {
        return Err("it is cut already: its heights are in a file".into());
    }
    let coarse = t.grid();
    let spacing = if t.spacing.is_finite() { t.spacing.max(0.01) } else { 1.0 };
    let n = coarse.size.map(|s| (s / square.max(1.0)).round().max(1.0) as usize);
    let per = [0, 1].map(|i| ((coarse.size[i] / n[i] as f32 / spacing).ceil() as usize).max(2));
    let [cols, rows] = [0, 1].map(|i| n[i] * per[i] + 1);
    if cols.max(rows) > MOST_CUT as usize {
        let fits = coarse.size[0].max(coarse.size[1]) / (MOST_CUT - 1) as f32;
        return Err(format!(
            "{cols} by {rows} heights are more than can be worked out at once: make its spacing {fits:.2} or more"
        ));
    }
    if per[0].max(per[1]) >= MOST as usize {
        return Err(format!(
            "squares of {square} m hold too many heights at a spacing of {spacing}: make them smaller"
        ));
    }
    let grid = Grid { cols, rows, size: coarse.size };
    let g = build(&t, grid, wild_heights(&t, grid), None, &crossings(world, e));
    let cell = grid.cell();
    let crop = |of: &[f32], c: usize, r: usize| -> Vec<f32> {
        (r..=r + per[1]).flat_map(|r| &of[r * cols + c..=r * cols + c + per[0]]).copied().collect()
    };
    let plain = Terrain { strokes: Vec::new(), erosion: 0.0, ..t.clone() };
    let mut squares = Vec::new();
    for j in 0..n[1] {
        for i in 0..n[0] {
            let (c, r) = (i * per[0], j * per[1]);
            let size = Vec2::new(per[0] as f32, per[1] as f32) * cell;
            let middle = grid.at(c, r) + size * 0.5;
            let near = |v: usize, by: usize, n: usize| (v + by).saturating_sub(1).min(n - 1);
            let around = (0..per[1] + 3)
                .flat_map(|y| (0..per[0] + 3).map(move |x| [x, y]))
                .map(|[x, y]| g.heights[near(r, y, rows) * cols + near(c, x, cols)])
                .collect();
            let painted = (g.painted.iter().enumerate())
                .filter_map(|(k, p)| Some((k, crop(p.as_ref()?, c, r))))
                .filter(|(_, p)| p.iter().any(|v| *v > 0.0))
                .collect();
            let firm = if g.firm.is_empty() { Vec::new() } else { crop(&g.firm, c, r) };
            squares.push(Square {
                at: [i, j],
                middle,
                terrain: Terrain {
                    size: size.to_array(),
                    spacing: cell.max_element(),
                    offset: (middle + Vec2::from(t.offset)).to_array(),
                    ..plain.clone()
                },
                heights: Heights {
                    cols: per[0] + 1,
                    rows: per[1] + 1,
                    around,
                    painted,
                    firm: if firm.iter().any(|f| *f > 0.0) { firm } else { Vec::new() },
                },
            });
        }
    }
    let far = [cols, rows].map(|n| n.min(MOST_FAR));
    // The sample of the land at place `i` of `n` along its `of`.
    let at = |i: usize, n: usize, of: usize| (i * (of - 1)).div_euclid(n - 1);
    let span = |i: usize, n: usize, of: usize| at(i.saturating_sub(1), n, of)..=at((i + 1).min(n - 1), n, of);
    let mut low = Vec::with_capacity(far[0] * far[1]);
    for r in 0..far[1] {
        for c in 0..far[0] {
            let least = span(r, far[1], rows)
                .flat_map(|y| span(c, far[0], cols).map(move |x| y * cols + x))
                .map(|k| g.heights[k])
                .fold(f32::MAX, f32::min);
            low.push(least - UNDER);
        }
    }
    let pick = |p: &[f32]| -> Vec<f32> {
        (0..far[1])
            .flat_map(|r| (0..far[0]).map(move |c| at(r, far[1], rows) * cols + at(c, far[0], cols)))
            .map(|k| p[k])
            .collect()
    };
    let edge = |v: usize, n: usize| v.saturating_sub(1).min(n - 1);
    let backdrop_heights = Heights {
        cols: far[0],
        rows: far[1],
        around: (0..far[1] + 2)
            .flat_map(|y| (0..far[0] + 2).map(move |x| edge(y, far[1]) * far[0] + edge(x, far[0])))
            .map(|k| low[k])
            .collect(),
        painted: g.painted.iter().enumerate().filter_map(|(k, p)| Some((k, pick(p.as_ref()?)))).collect(),
        firm: Vec::new(),
    };
    let backdrop = Terrain { spacing: coarse.size[0] / (far[0] - 1) as f32, backdrop: true, ..plain };
    let roads = g.beds.iter().map(|b| (b.road, b.line.points.clone(), b.line.closed)).collect();
    Ok(Cut { squares, backdrop, backdrop_heights, roads })
}

/// The height of the ground of terrain `e` under the world's point `at`, in the world, or `None`
/// beside it. (For an upright terrain, as one always is.)
pub fn height_under(world: &World, e: EntityId, at: Vec3) -> Option<f32> {
    let g = ground(world, e)?;
    let place = place_of(world, e);
    let p = place.inverse().transform_point3(at);
    let h = g.height(p.x, p.z)?;
    Some(place.transform_point3(Vec3::new(p.x, h, p.z)).y)
}

fn wild_heights(t: &Terrain, grid: Grid) -> Vec<f32> {
    let cell = grid.cell();
    let mut out = vec![0.0f32; grid.cols * grid.rows];
    for (n, hills) in t.hills.iter().enumerate() {
        let breadth = hills.breadth.max(cell.max_element() * 2.0);
        let rough = hills.rough.clamp(0.0, 1.0) * 0.65;
        // Ups and downs too small for the samples would only be jagged.
        let octaves = (1..9).take_while(|o| breadth / (1 << o) as f32 >= cell.max_element() * 2.0).count() + 1;
        let whole: f32 = std::iter::successors(Some(1.0), |s| Some(s * rough)).take(octaves).sum();
        for row in 0..grid.rows {
            for col in 0..grid.cols {
                let p = (grid.at(col, row) + Vec2::from(t.offset)) / breadth;
                let (mut v, mut share, mut times) = (0.0, 1.0, 1.0);
                for o in 0..octaves {
                    let seed = t.seed.wrapping_mul(31).wrapping_add((n * 16 + o) as u32);
                    let wave = noise(seed, p.x * times + 0.37 * o as f32, p.y * times - 0.61 * o as f32);
                    v += share * if hills.ridged { 0.6 - 1.6 * wave.abs() } else { wave };
                    (share, times) = (share * rough, times * 2.0);
                }
                out[row * grid.cols + col] += v / whole * hills.height * 0.5;
            }
        }
    }
    if t.erosion > 0.0 {
        rain(&mut out, &grid, t.erosion.min(1.0), t.seed);
    }
    out
}

/// Lets drops of water run down the ground, each taking earth where it runs fast and leaving it
/// where it slows.
fn rain(h: &mut [f32], grid: &Grid, amount: f32, seed: u32) {
    let (cols, rows) = (grid.cols, grid.rows);
    if cols < 8 || rows < 8 {
        return;
    }
    let cell = grid.cell().max_element();
    let drops = ((cols * rows) as f32 * amount * 1.5) as u32;
    let mut chance = Chance::new(seed, 0x7261_696e);
    // What a drop takes, it takes from round about, or it would cut a slot one sample wide.
    let brush: Vec<(isize, isize, f32)> = (-2isize..=2)
        .flat_map(|y| (-2isize..=2).map(move |x| (x, y, (2.5 - ((x * x + y * y) as f32).sqrt()).max(0.0))))
        .filter(|b| b.2 > 0.0)
        .collect();
    let whole: f32 = brush.iter().map(|b| b.2).sum();
    for _ in 0..drops {
        let mut p = Vec2::new(chance.between(2.0, cols as f32 - 3.0), chance.between(2.0, rows as f32 - 3.0));
        let (mut dir, mut speed, mut water, mut load) = (Vec2::ZERO, 1.0f32, 1.0f32, 0.0f32);
        for _ in 0..40 {
            let (x, y) = (p.x as usize, p.y as usize);
            let f = p - Vec2::new(x as f32, y as f32);
            let i = y * cols + x;
            let [a, b, c, d] = [h[i], h[i + 1], h[i + cols], h[i + cols + 1]];
            let slope = Vec2::new((b - a) * (1.0 - f.y) + (d - c) * f.y, (c - a) * (1.0 - f.x) + (d - b) * f.x) / cell;
            let was = (a + (b - a) * f.x) * (1.0 - f.y) + (c + (d - c) * f.x) * f.y;
            dir = (dir * 0.1 - slope * 0.9).normalize_or_zero();
            if dir == Vec2::ZERO {
                break;
            }
            let to = p + dir;
            if to.x < 2.0 || to.y < 2.0 || to.x >= cols as f32 - 3.0 || to.y >= rows as f32 - 3.0 {
                break;
            }
            let (tx, ty) = (to.x as usize, to.y as usize);
            let g = to - Vec2::new(tx as f32, ty as f32);
            let j = ty * cols + tx;
            let now = (h[j] + (h[j + 1] - h[j]) * g.x) * (1.0 - g.y)
                + (h[j + cols] + (h[j + cols + 1] - h[j + cols]) * g.x) * g.y;
            let fall = was - now;
            let can = (fall / cell).max(0.01) * speed * water * cell * 0.5;
            if fall < 0.0 || load > can {
                // Uphill it fills the hollow it is in; slowing, it lets some of its load go.
                let leave = if fall < 0.0 { load.min(-fall) } else { (load - can) * 0.3 };
                load -= leave;
                for (k, w) in [
                    (i, (1.0 - f.x) * (1.0 - f.y)),
                    (i + 1, f.x * (1.0 - f.y)),
                    (i + cols, (1.0 - f.x) * f.y),
                    (i + cols + 1, f.x * f.y),
                ] {
                    h[k] += leave * w;
                }
            } else {
                let take = ((can - load) * 0.12).min(fall);
                load += take;
                for (bx, by, w) in &brush {
                    let k = (y as isize + by) as usize * cols + (x as isize + bx) as usize;
                    h[k] -= take * w / whole;
                }
            }
            speed = (speed * speed + fall / cell * 4.0).max(0.0).sqrt().min(6.0);
            water *= 0.97;
            p = to;
        }
    }
}

/// How much of a brush reaches `p`, 0 to 1, and how far along its line that is, 0 to 1.
fn reach(s: &Stroke, p: Vec2) -> (f32, f32) {
    let a = Vec2::from(s.at);
    let b = s.to.map_or(a, Vec2::from);
    let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
    let far = p.distance(a.lerp(b, t));
    let r = s.radius.max(1e-3);
    let whole = 1.0 - smoothstep(r * (1.0 - s.soft.clamp(0.0, 1.0)), r, far);
    (if far > r { 0.0 } else { whole * s.strength.clamp(0.0, 1.0) }, t)
}

fn build(t: &Terrain, grid: Grid, heights: Vec<f32>, file: Option<Arc<Heights>>, roads: &[Crossing]) -> Ground {
    let covers = t.covers();
    let mut g = Ground {
        cols: grid.cols,
        rows: grid.rows,
        size: grid.size,
        heights,
        painted: vec![None; covers.len()],
        covers,
        firm: Vec::new(),
        beds: Vec::new(),
        seed: t.seed,
        offset: Vec2::from(t.offset),
        file,
    };
    let mut firm = Vec::new();
    if let Some(f) = g.file.clone() {
        for (i, layer) in &f.painted {
            if let Some(own) = g.painted.get_mut(*i) {
                *own = Some(layer.clone());
            }
        }
        firm = f.firm.clone();
    }
    for (n, s) in t.strokes.iter().enumerate() {
        g.stroke(&grid, s, t.seed.wrapping_add(977 * (n as u32 + 1)));
    }
    // Where roads already lie, and how firmly: a road that crosses another meets it at its height.
    if firm.is_empty() && !roads.is_empty() {
        firm = vec![0.0f32; g.heights.len()];
    }
    for (e, road, spline, place) in roads {
        g.lay(&grid, *e, road, spline.line(*place, STEP), &mut firm);
    }
    g.firm = firm;
    g
}

/// Degrees from level, of ground that faces up by `up` (the y of its normal). The same on every
/// machine: what stands where, and so what is solid, depends on it.
pub(crate) fn steepness(up: f32) -> f32 {
    let up = up.clamp(-1.0, 1.0);
    crate::exact::atan2((1.0 - up * up).sqrt(), up).to_degrees()
}

impl Ground {
    fn stroke(&mut self, grid: &Grid, s: &Stroke, seed: u32) {
        let a = Vec2::from(s.at);
        let b = s.to.map_or(a, Vec2::from);
        if !(a.is_finite() && b.is_finite() && s.radius.is_finite()) {
            return;
        }
        let [cols, rows] = grid.near(a.min(b), a.max(b), s.radius);
        let own = |g: &Ground, p: Vec2| g.held(p.x, p.y);
        let level =
            (s.height.unwrap_or_else(|| own(self, a)), s.height_to.or(s.height).unwrap_or_else(|| own(self, b)));
        // (Unset, a line levels to where it began.)
        let level = if s.height.is_none() && s.height_to.is_none() { (level.0, level.0) } else { level };
        if s.tool == StrokeTool::Smooth {
            return self.smooth(grid, s, cols, rows);
        }
        if s.tool == StrokeTool::Paint {
            let n = self.heights.len();
            let Some(layer) = self.painted.get_mut(s.layer) else { return };
            let layer = layer.get_or_insert_with(|| vec![0.0; n]);
            for row in rows {
                for col in cols.clone() {
                    let v = &mut layer[row * grid.cols + col];
                    *v = v.max(reach(s, grid.at(col, row)).0);
                }
            }
            // What is laid on last lies on top: it covers what was laid on before.
            return;
        }
        for row in rows {
            for col in cols.clone() {
                let p = grid.at(col, row);
                let (w, along) = reach(s, p);
                let h = &mut self.heights[row * grid.cols + col];
                *h += match s.tool {
                    StrokeTool::Raise => s.height.unwrap_or(2.0) * w,
                    StrokeTool::Flatten => (level.0 + (level.1 - level.0) * along - *h) * w,
                    StrokeTool::Roughen => {
                        let fine = (s.radius * 0.35).clamp(grid.cell().max_element() * 2.5, 6.0);
                        let q = (p + self.offset) / fine;
                        (noise(seed, q.x, q.y) + 0.5 * noise(seed ^ 1, q.x * 2.0, q.y * 2.0))
                            * s.height.unwrap_or(0.5)
                            * 0.4
                            * w
                    }
                    StrokeTool::Smooth | StrokeTool::Paint => 0.0,
                };
            }
        }
    }

    /// Evens out what a brush covers, over about a third of its breadth.
    fn smooth(&mut self, grid: &Grid, s: &Stroke, cols: std::ops::Range<usize>, rows: std::ops::Range<usize>) {
        if cols.is_empty() || rows.is_empty() {
            return;
        }
        let times = (s.radius / grid.cell().max_element() / 2.0).powi(2).clamp(2.0, 60.0) as usize;
        let wide = cols.len();
        let mut now: Vec<f32> =
            rows.clone().flat_map(|r| self.heights[r * grid.cols..][cols.clone()].to_vec()).collect();
        for _ in 0..times {
            for down in [false, true] {
                let was = now.clone();
                let (step, n) = if down { (wide, rows.len()) } else { (1, wide) };
                for (i, v) in now.iter_mut().enumerate() {
                    let k = if down { i / wide } else { i % wide };
                    let before = was[if k > 0 { i - step } else { i }];
                    let after = was[if k + 1 < n { i + step } else { i }];
                    *v = was[i] * 0.5 + (before + after) * 0.25;
                }
            }
        }
        for (r, row) in rows.enumerate() {
            for (c, col) in cols.clone().enumerate() {
                let w = reach(s, grid.at(col, row)).0;
                let h = &mut self.heights[row * grid.cols + col];
                *h += (now[r * wide + c] - *h) * w;
            }
        }
    }

    /// Lays a road along `line`: finds the heights it goes at, and brings the ground to it.
    fn lay(&mut self, grid: &Grid, e: EntityId, road: &Road, mut line: Line, firm: &mut [f32]) {
        let n = line.points.len();
        if n < 2 || line.points.iter().any(|p| !p.is_finite()) {
            return;
        }
        if !road.own_height {
            let over: Vec<f32> = line.points.iter().map(|p| self.held(p.x, p.z)).collect();
            let even = evened(&over, &line, road.level.max(0.0));
            for (p, h) in line.points.iter_mut().zip(even) {
                p.y = h;
            }
            for p in &mut line.points {
                let held = self.sampled(firm, p.x, p.z);
                p.y += (self.held(p.x, p.z) + BELOW - p.y) * held;
            }
            line = Line::new(line.points, line.closed);
        }
        let mut edges = vec![[0.0f32; 2]; n];
        if !road.own_height {
            for (i, sides) in edges.iter_mut().enumerate() {
                let p = line.points[i];
                let ahead = line.points[(i + 1).min(n - 1)] - line.points[i.saturating_sub(1)];
                let right = ahead.with_y(0.0).cross(Vec3::Y).normalize_or_zero() * road.width * 0.5;
                for (edge, q) in sides.iter_mut().zip([p - right, p + right]) {
                    // Just under the older road's surface, or the two would flicker through each other.
                    *edge = (self.held(q.x, q.z) + BELOW * 0.7 - p.y) * self.sampled(firm, q.x, q.z);
                }
            }
        }
        if !road.uncut {
            let half = road.width.max(0.0) * 0.5 + grid.cell().max_element() * 0.75;
            let far = half + road.shoulder.max(grid.cell().max_element());
            let mut nearest = vec![(f32::MAX, 0.0f32); self.heights.len()];
            for leg in line.points.windows(2) {
                let (a, b) = (Vec2::new(leg[0].x, leg[0].z), Vec2::new(leg[1].x, leg[1].z));
                let [cols, rows] = grid.near(a.min(b), a.max(b), far);
                for row in rows {
                    for col in cols.clone() {
                        let p = grid.at(col, row);
                        let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-12)).clamp(0.0, 1.0);
                        let away = p.distance(a.lerp(b, t));
                        let best = &mut nearest[row * grid.cols + col];
                        if away < best.0 {
                            *best = (away, leg[0].y + (leg[1].y - leg[0].y) * t);
                        }
                    }
                }
            }
            for (i, (away, level)) in nearest.into_iter().enumerate() {
                if away < far {
                    // The road that was there first keeps its bed.
                    let w = (1.0 - smoothstep(half, far, away)) * (1.0 - firm[i]);
                    // Just under the road, so the ground between two samples doesn't come through.
                    self.heights[i] += (level - BELOW - self.heights[i]) * w;
                    firm[i] = (firm[i] + w).min(1.0);
                }
            }
        }
        self.beds.push(Bed { road: e, line, edges });
    }

    fn grid(&self) -> Grid {
        Grid { cols: self.cols, rows: self.rows, size: self.size }
    }

    /// Values known at the samples, at `x`, `z` between them, as the triangles of the ground lie;
    /// beside the ground, as at its edge.
    fn sampled(&self, of: &[f32], x: f32, z: f32) -> f32 {
        let cell = self.grid().cell();
        let u = ((x + self.size[0] * 0.5) / cell.x).clamp(0.0, (self.cols - 1) as f32);
        let v = ((z + self.size[1] * 0.5) / cell.y).clamp(0.0, (self.rows - 1) as f32);
        let (col, row) = ((u as usize).min(self.cols - 2), (v as usize).min(self.rows - 2));
        let (u, v) = (u - col as f32, v - row as f32);
        let i = row * self.cols + col;
        let [a, b, c, d] = [of[i], of[i + 1], of[i + self.cols], of[i + self.cols + 1]];
        // Each cell is cut from its (+x) corner to its (+z) one, as the physics cuts it too.
        if u + v <= 1.0 { a + (b - a) * u + (c - a) * v } else { d + (c - d) * (1.0 - u) + (b - d) * (1.0 - v) }
    }

    fn held(&self, x: f32, z: f32) -> f32 {
        self.sampled(&self.heights, x, z)
    }

    /// Whether its heights were read from a file (`Terrain.heights`).
    pub fn is_from_file(&self) -> bool {
        self.file.is_some()
    }

    /// Where the point `p` of its own space is in the wider land it is a square of.
    pub fn in_the_land(&self, p: Vec2) -> Vec2 {
        p + self.offset
    }

    /// How high the ground beside it stands above its edge where the file says so, `c` and `r` samples from its
    /// corner and outside it.
    fn beside(&self, c: isize, r: isize) -> Option<f32> {
        let f = self.file.as_ref()?;
        let (c, r) = (usize::try_from(c + 1).ok()?, usize::try_from(r + 1).ok()?);
        (c < f.cols + 2 && r < f.rows + 2).then(|| f.around[r * (f.cols + 2) + c])
    }

    /// What its noise is made from.
    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Its height at `x`, `z` in its own space, or `None` beside it.
    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        (x.abs() <= self.size[0] * 0.5 && z.abs() <= self.size[1] * 0.5).then(|| self.held(x, z))
    }

    /// Which way it faces at `x`, `z`, smoothly from sample to sample.
    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let c = self.grid().cell();
        let half = Vec2::from(self.size) * 0.5;
        let high = |x: f32, z: f32| {
            let edge = (half.x - x.abs()).min(half.y - z.abs());
            if edge < -1e-3 * c.min_element() && self.file.is_some() {
                let p = (Vec2::new(x, z) + half) / c;
                let (i, j) = (p.x.floor(), p.y.floor());
                let [u, v] = [p.x - i, p.y - j];
                let at = |a: isize, b: isize| {
                    let c = (i as isize + a).clamp(-1, self.cols as isize);
                    let r = (j as isize + b).clamp(-1, self.rows as isize);
                    let inside = c >= 0 && r >= 0 && (c as usize) < self.cols && (r as usize) < self.rows;
                    if inside { Some(self.heights[r as usize * self.cols + c as usize]) } else { self.beside(c, r) }
                };
                if let (Some(a), Some(b), Some(d), Some(e)) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1)) {
                    return (a + (b - a) * u) * (1.0 - v) + (d + (e - d) * u) * v;
                }
            }
            self.held(x, z)
        };
        let dx = high(x + c.x, z) - high(x - c.x, z);
        let dz = high(x, z + c.y) - high(x, z - c.y);
        Vec3::new(-dx / (2.0 * c.x), 1.0, -dz / (2.0 * c.y)).normalize()
    }

    /// How much of the ground at `x`, `z` each of its `covers` is, together 1.
    pub fn covered(&self, x: f32, z: f32, out: &mut Vec<f32>) {
        out.clear();
        let up = self.normal(x, z).y;
        let steep = steepness(up);
        let height = self.held(x, z);
        let Vec2 { x: lx, y: lz } = self.in_the_land(Vec2::new(x, z));
        for (i, c) in self.covers.iter().enumerate() {
            // Edges wander and run into each other over a few metres and degrees.
            let stray = noise(self.seed ^ 0x51ed ^ i as u32, lx * 0.35, lz * 0.35)
                + 0.6 * noise(self.seed ^ 0x2b1 ^ i as u32, lx * 1.7, lz * 1.7);
            let within = |v: f32, [lo, hi]: [f32; 2], soft: f32, least: f32, most: f32| {
                let v = v + stray * soft;
                let from = if lo <= least { 1.0 } else { smoothstep(lo - soft, lo + soft, v) };
                let to = if hi >= most { 1.0 } else { 1.0 - smoothstep(hi - soft, hi + soft, v) };
                from * to
            };
            let mut share = if c.by_hand { 0.0 } else { within(steep, c.slope_deg, 3.0, 0.0, 90.0) };
            if let Some(h) = c.height {
                share *= within(height, h, ((h[1] - h[0]).abs() * 0.1).clamp(0.05, 1.5), f32::MIN, f32::MAX);
            }
            if c.patches > 0.0 {
                let seed = self.seed ^ 0x9a7c ^ i as u32;
                let q = Vec2::new(lx, lz) / c.patches;
                share *= smoothstep(-0.25, 0.35, noise(seed, q.x, q.y) + 0.35 * noise(seed ^ 1, q.x * 3.1, q.y * 3.1));
            }
            if let Some(Some(by_hand)) = self.painted.get(i) {
                share = share.max(self.sampled(by_hand, x, z));
            }
            for o in out.iter_mut() {
                *o *= 1.0 - share;
            }
            out.push(share);
        }
        // The first lies under all the others wherever nothing else does.
        let whole: f32 = out.iter().sum();
        if let Some(first) = out.first_mut() {
            *first += (1.0 - whole).max(0.0);
        }
    }

    /// The rows and columns of the pieces it is drawn in, about [`PIECE`] cells to a side.
    pub fn pieces(&self) -> Vec<[std::ops::Range<usize>; 2]> {
        let cut = |n: usize| {
            (0..(n - 1).div_ceil(PIECE)).map(move |i| i * PIECE..((i + 1) * PIECE).min(n - 1) + 1).collect::<Vec<_>>()
        };
        let cols = cut(self.cols);
        cut(self.rows).into_iter().flat_map(|r| cols.iter().map(move |c| [c.clone(), r.clone()])).collect()
    }

    /// One of its [`Ground::pieces`] as triangles, in the terrain's space. `uvs` go from `margin` to
    /// `1 - margin` over the piece.
    pub fn piece(&self, [cols, rows]: &[std::ops::Range<usize>; 2], margin: f32) -> MeshData {
        let grid = self.grid();
        let (wide, deep) = (cols.len(), rows.len());
        let mut m = MeshData::default();
        for (r, row) in rows.clone().enumerate() {
            for (c, col) in cols.clone().enumerate() {
                let p = grid.at(col, row);
                m.positions.push([p.x, self.heights[row * self.cols + col], p.y]);
                m.normals.push(self.normal(p.x, p.y).to_array());
                m.uvs.push(
                    [c as f32 / (wide - 1) as f32, r as f32 / (deep - 1) as f32]
                        .map(|t| margin + t * (1.0 - 2.0 * margin)),
                );
            }
        }
        for r in 0..deep - 1 {
            for c in 0..wide - 1 {
                let a = (r * wide + c) as u32;
                let (b, c, d) = (a + 1, a + wide as u32, a + wide as u32 + 1);
                m.indices.extend([a, c, b, c, d, b]);
            }
        }
        m
    }

    /// Where a ray in its space first meets it within `far` lengths of `dir`: how many of them, and
    /// which way it faces there. From above or below.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, far: f32) -> Option<(f32, Vec3)> {
        if !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let grid = self.grid();
        let (cell, half) = (grid.cell(), Vec2::from(self.size) * 0.5);
        // In cells, from the corner.
        let o = (Vec2::new(origin.x, origin.z) + half) / cell;
        let d = Vec2::new(dir.x, dir.z) / cell;
        let most = [(self.cols - 1) as f32, (self.rows - 1) as f32];
        let (mut from, mut to) = (0.0f32, far);
        for (o, d, most) in [(o.x, d.x, most[0]), (o.y, d.y, most[1])] {
            if d.abs() < 1e-12 {
                if o < 0.0 || o > most {
                    return None;
                }
                continue;
            }
            let (a, b) = (-o / d, (most - o) / d);
            (from, to) = (from.max(a.min(b)), to.min(a.max(b)));
        }
        if from > to {
            return None;
        }
        let start = o + d * from;
        let (mut col, mut row) =
            ((start.x as usize).min(self.cols - 2) as isize, (start.y as usize).min(self.rows - 2) as isize);
        let next = |o: f32, d: f32, i: isize| {
            if d > 0.0 {
                ((i + 1) as f32 - o) / d
            } else if d < 0.0 {
                (i as f32 - o) / d
            } else {
                f32::MAX
            }
        };
        loop {
            if let Some(hit) = self.cell_hit(&grid, col as usize, row as usize, origin, dir).filter(|h| h.0 <= far) {
                return Some(hit);
            }
            let (x, y) = (next(o.x, d.x, col), next(o.y, d.y, row));
            if x.min(y) >= to {
                return None;
            }
            if x < y {
                col += d.x.signum() as isize
            } else {
                row += d.y.signum() as isize
            }
            if col < 0 || row < 0 || col as usize > self.cols - 2 || row as usize > self.rows - 2 {
                return None;
            }
        }
    }

    fn cell_hit(&self, grid: &Grid, col: usize, row: usize, o: Vec3, d: Vec3) -> Option<(f32, Vec3)> {
        let at = |c: usize, r: usize| {
            let p = grid.at(col + c, row + r);
            Vec3::new(p.x, self.heights[(row + r) * self.cols + col + c], p.y)
        };
        let (a, b, c, e) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
        let one = |p: Vec3, q: Vec3, r: Vec3| {
            let n = (q - p).cross(r - p);
            let down = n.dot(d);
            if down.abs() < 1e-12 {
                return None;
            }
            let t = n.dot(p - o) / down;
            let x = o + d * t;
            let inside =
                [(p, q), (q, r), (r, p)].iter().all(|(u, v)| (*v - *u).cross(x - *u).dot(n) >= -1e-5 * n.dot(n));
            (t >= 0.0 && inside).then(|| (t, n.normalize()))
        };
        match (one(a, c, b), one(c, e, b)) {
            (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
            (x, y) => x.or(y),
        }
    }
}

/// Cells to a side of a piece of ground that is drawn by itself.
pub const PIECE: usize = 64;
/// Metres the ground stands below a road that is cut into it.
const BELOW: f32 = 0.06;

/// The heights `over` a line, each the mean of those within `level / 2` metres of it either way.
fn evened(over: &[f32], line: &Line, level: f32) -> Vec<f32> {
    let n = over.len();
    let long = line.length();
    // Twice, so that the way it bends is even too.
    let mut now = over.to_vec();
    for _ in 0..2 {
        let was = now.clone();
        for i in 0..n {
            let here = line.lengths[i];
            // An open road keeps its own height at its ends: it has to meet something there.
            let far = if line.closed { level.min(long * 0.5) } else { level.min(here * 2.0).min((long - here) * 2.0) };
            let (mut sum, mut whole) = (was[i], 1.0f32);
            for way in [1isize, -1] {
                let mut k = i as isize;
                loop {
                    k += way;
                    if line.closed {
                        k = k.rem_euclid(n as isize - 1);
                    }
                    if k < 0 || k as usize >= n || k as usize == i {
                        break;
                    }
                    let away = (line.lengths[k as usize] - here).abs();
                    let away = if line.closed { away.min(long - away) } else { away };
                    if away > far * 0.5 {
                        break;
                    }
                    let w = 1.0 - away / (far * 0.5 + 1e-3);
                    (sum, whole) = (sum + was[k as usize] * w, whole + w);
                }
            }
            now[i] = sum / whole;
        }
    }
    now
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::Transform;

    fn flat(size: f32) -> Terrain {
        Terrain { size: [size, size], hills: Vec::new(), ..Default::default() }
    }

    fn of(t: &Terrain) -> Ground {
        build(t, t.grid(), wild_heights(t, t.grid()), None, &[])
    }

    #[test]
    fn hills_are_as_high_as_they_say_and_the_same_each_time() {
        let t =
            Terrain { hills: vec![Hills { height: 20.0, breadth: 40.0, rough: 0.3, ridged: false }], ..flat(300.0) };
        let g = of(&t);
        let (lo, hi) = g.heights.iter().fold((f32::MAX, f32::MIN), |(a, b), h| (a.min(*h), b.max(*h)));
        assert!(hi - lo > 13.0 && hi - lo < 22.0, "{}", hi - lo);
        assert_eq!(g, of(&t));
        assert_ne!(g.heights, of(&Terrain { seed: 1, ..t }).heights);
    }

    #[test]
    fn strokes_raise_level_and_smooth() {
        let hill = Stroke { radius: 10.0, height: Some(5.0), ..Default::default() };
        let mut t = Terrain { strokes: vec![hill], ..flat(60.0) };
        let g = of(&t);
        assert!((g.height(0.0, 0.0).unwrap() - 5.0).abs() < 1e-4);
        assert_eq!(g.height(12.0, 0.0), Some(0.0));
        assert_eq!(g.height(40.0, 0.0), None, "beside it there is no ground");
        let ramp = Stroke {
            tool: StrokeTool::Flatten,
            at: [-20.0, 0.0],
            to: Some([20.0, 0.0]),
            radius: 4.0,
            height: Some(0.0),
            height_to: Some(4.0),
            soft: 0.0,
            ..Default::default()
        };
        t.strokes.push(ramp);
        let g = of(&t);
        for x in [-15.0, 0.0, 15.0] {
            assert!((g.height(x, 1.0).unwrap() - (x + 20.0) * 0.1).abs() < 1e-3);
        }
        let steepest = |g: &Ground| g.heights.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        let was = steepest(&g);
        t.strokes.push(Stroke { tool: StrokeTool::Smooth, radius: 29.0, soft: 0.2, ..Default::default() });
        assert!(steepest(&of(&t)) < was * 0.5);
    }

    #[test]
    fn rain_cuts_gullies_and_moves_earth_rather_than_taking_it() {
        let hills = vec![Hills { height: 40.0, breadth: 90.0, rough: 0.2, ridged: true }];
        let dry = Terrain { hills, ..flat(200.0) };
        let wet = Terrain { erosion: 1.0, ..dry.clone() };
        let (a, b) = (of(&dry), of(&wet));
        let mean = |g: &Ground| g.heights.iter().sum::<f32>() / g.heights.len() as f32;
        assert!((mean(&a) - mean(&b)).abs() < 1.0, "{} and {}", mean(&a), mean(&b));
        let moved = a.heights.iter().zip(&b.heights).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(moved > 1.0 && moved < 15.0, "{moved}");
        assert!(b.heights.iter().all(|h| h.is_finite()));
    }

    #[test]
    fn a_ray_meets_the_ground_where_it_is() {
        let t = Terrain { hills: vec![Hills { height: 12.0, breadth: 30.0, ..Default::default() }], ..flat(100.0) };
        let g = of(&t);
        for (o, d) in [
            (Vec3::new(3.3, 50.0, -7.1), Vec3::NEG_Y),
            (Vec3::new(-80.0, 30.0, 11.0), Vec3::new(0.9, -0.35, 0.1).normalize()),
            (Vec3::new(20.0, -40.0, 20.0), Vec3::new(-0.2, 0.9, 0.3).normalize()),
        ] {
            let (far, n) = g.raycast(o, d, 500.0).unwrap();
            let p = o + d * far;
            assert!((g.height(p.x, p.z).unwrap() - p.y).abs() < 2e-3, "{p}");
            assert!(n.y > 0.5);
            // Nothing of it is nearer.
            for i in 0..200 {
                let q = o + d * far * (i as f32 / 200.0);
                let side = g.height(q.x, q.z).map(|h| (q.y - h) * -d.y.signum());
                assert!(side.is_none_or(|s| s > -2e-3));
            }
            assert!(g.raycast(o, d, far * 0.99).is_none());
        }
        assert!(g.raycast(Vec3::new(90.0, 10.0, 0.0), Vec3::NEG_Y, 100.0).is_none());
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(g.raycast(Vec3::Y * 9.0, Vec3::new(bad, -1.0, 0.0), 100.0).is_none());
        }
    }

    #[test]
    fn covers_go_by_slope_height_and_hand() {
        let cliff = Stroke { height: Some(20.0), radius: 20.0, soft: 0.3, ..Default::default() };
        let by_hand = Stroke { tool: StrokeTool::Paint, layer: 2, at: [35.0, 0.0], radius: 5.0, ..Default::default() };
        let t = Terrain {
            strokes: vec![cliff, by_hand],
            paint: vec![
                Paint::default(),
                Paint { slope_deg: [35.0, 90.0], ..Default::default() },
                Paint { by_hand: true, ..Default::default() },
                Paint { height: Some([15.0, 100.0]), slope_deg: [0.0, 30.0], ..Default::default() },
            ],
            ..flat(100.0)
        };
        let g = of(&t);
        let most = |x: f32| {
            let mut s = Vec::new();
            g.covered(x, 0.0, &mut s);
            assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            s.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
        };
        assert_eq!([most(-40.0), most(17.0), most(35.0), most(0.0)], [0, 1, 2, 3]);
    }

    fn world(t: Terrain, roads: &[(Road, Vec<[f32; 3]>)]) -> (World, EntityId, Vec<EntityId>) {
        let mut w = World::new();
        let ground = w.spawn();
        w.insert(ground, t);
        w.insert(ground, Transform { translation: Vec3::new(5.0, 2.0, 0.0), ..Default::default() });
        let roads = roads
            .iter()
            .map(|(r, points)| {
                let e = w.spawn();
                w.insert(e, r.clone());
                w.insert(e, Spline { points: points.clone(), ..Default::default() });
                w.insert(e, Transform { translation: Vec3::new(0.0, 30.0, 1.0), ..Default::default() });
                e
            })
            .collect();
        (w, ground, roads)
    }

    #[test]
    fn a_road_lies_on_the_ground_it_is_cut_into() {
        let hills = vec![Hills { height: 14.0, breadth: 40.0, ..Default::default() }];
        let t = Terrain { hills, ..flat(200.0) };
        let straight = vec![[-60.0, 0.0, 0.0], [60.0, 0.0, 5.0]];
        let across = vec![[0.0, 0.0, -60.0], [8.0, 0.0, 60.0]];
        let (mut w, ground_of, roads) =
            world(t, &[(Road::default(), straight), (Road { width: 3.0, ..Default::default() }, across)]);
        for e in &roads {
            let laid = crate::spline::road(&w, *e).unwrap();
            let place = place_of(&w, *e);
            let mut steepest = 0.0f32;
            for q in laid.mesh.positions.as_chunks::<4>().0 {
                for p in [q[1], q[2]] {
                    let p = place.transform_point3(Vec3::from_array(p));
                    let under = height_under(&w, ground_of, p).unwrap();
                    assert!(p.y - under > -0.02 && p.y - under < 0.4, "{} over the ground at {p}", p.y - under);
                }
            }
            for l in laid.line.points.windows(2) {
                steepest = steepest.max((l[1].y - l[0].y).abs() / l[1].distance(l[0]));
            }
            assert!(steepest < 0.45, "{steepest}");
        }
        // Where they cross they are at one height.
        let lines: Vec<_> = roads.iter().map(|e| crate::spline::road(&w, *e).unwrap().line.clone()).collect();
        let gap = lines[0]
            .points
            .iter()
            .flat_map(|a| {
                lines[1].points.iter().map(move |b| (a.with_y(0.0).distance(b.with_y(0.0)), (a.y - b.y).abs()))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        assert!(gap.1 < 0.15, "{gap:?}");
        // The road gone, the ground is whole again.
        let with = ground(&w, ground_of).unwrap();
        for e in &roads {
            w.remove::<Road>(*e);
        }
        assert_ne!(with.heights, ground(&w, ground_of).unwrap().heights);
        assert!(ground(&w, ground_of).unwrap().beds.is_empty());
    }

    #[test]
    fn a_causeway_brings_the_ground_up_to_it_and_a_bridge_does_not() {
        let line = vec![[-20.0, -25.0, 0.0], [20.0, -25.0, 0.0]];
        let road = Road { own_height: true, ..Default::default() };
        let bridge = Road { uncut: true, ..road.clone() };
        for (road, up) in [(road, true), (bridge, false)] {
            let (w, g, roads) = world(flat(100.0), &[(road, line.clone())]);
            let h = height_under(&w, g, Vec3::new(0.0, 0.0, 1.0)).unwrap();
            assert!((h - if up { 5.0 - BELOW } else { 2.0 }).abs() < 1e-3, "{h}");
            let y = crate::spline::road(&w, roads[0]).unwrap().line.points[5].y;
            assert!((y + 25.0).abs() < 1e-3);
        }
    }

    #[test]
    fn pieces_make_up_the_whole() {
        let g = of(&Terrain { size: [150.0, 70.0], ..flat(1.0) });
        let pieces = g.pieces();
        assert_eq!(pieces.len(), 3 * 2);
        let triangles: usize = pieces.iter().map(|p| g.piece(p, 0.0).indices.len() / 3).sum();
        assert_eq!(triangles, 150 * 70 * 2);
        let m = g.piece(&pieces[5], 0.1);
        for t in m.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| Vec3::from_array(m.positions[i as usize]));
            assert!((b - a).cross(c - a).y > 0.0);
        }
        assert!(m.uvs.iter().flatten().all(|u| (0.0999..=0.9001).contains(u)));
    }

    /// The land of `t` cut up, and each of its squares as the ground it is once its file is read.
    fn cut_of(t: Terrain, side: f32) -> (Ground, Cut, Vec<Ground>) {
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Transform::default());
        w.insert(e, t.clone());
        let c = cut(&w, e, side).unwrap();
        let squares = (c.squares.iter())
            .map(|s| {
                let h = Heights::from_bytes(&s.heights.to_bytes()).unwrap();
                let grid = Grid { cols: h.cols, rows: h.rows, ..s.terrain.grid() };
                build(&s.terrain, grid, h.own(), Some(Arc::new(h)), &[])
            })
            .collect();
        (of(&t), c, squares)
    }

    #[test]
    fn a_land_cut_up_is_the_land_it_was_and_its_squares_meet() {
        let paint = vec![
            Paint::default(),
            Paint { by_hand: true, ..Default::default() },
            Paint { patches: 9.0, ..Default::default() },
        ];
        let strokes = vec![
            Stroke { at: [3.0, 2.0], radius: 14.0, height: Some(6.0), ..Default::default() },
            Stroke { tool: StrokeTool::Paint, at: [0.0, 0.0], radius: 12.0, layer: 1, ..Default::default() },
        ];
        let t = Terrain { strokes, paint, erosion: 0.4, hills: vec![Hills::default()], ..flat(128.0) };
        let (whole, c, squares) = cut_of(t, 64.0);
        assert_eq!(squares.len(), 4);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (g, s) in squares.iter().zip(&c.squares) {
            for p in [[-31.9, -7.3], [0.0, 0.0], [32.0, 11.5], [20.2, 32.0], [-32.0, -32.0]] {
                let p = Vec2::from(p);
                let q = p + s.middle;
                assert!((g.height(p.x, p.y).unwrap() - whole.height(q.x, q.y).unwrap()).abs() < 1e-3);
                // At an edge too it faces as it did in the middle of the land.
                assert!(g.normal(p.x, p.y).distance(whole.normal(q.x, q.y)) < 2e-3, "{p} of {:?}", s.at);
                g.covered(p.x, p.y, &mut a);
                whole.covered(q.x, q.y, &mut b);
                assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 0.02), "{a:?} {b:?}");
            }
        }
        // What is seen from afar lies under all of it.
        let h = &c.backdrop_heights;
        let far = build(&c.backdrop, Grid { cols: h.cols, rows: h.rows, size: whole.size }, h.own(), None, &[]);
        for i in 0..400 {
            let (x, z) = ((i % 20) as f32 * 6.7 - 64.0, (i / 20) as f32 * 6.7 - 64.0);
            assert!(far.held(x, z) < whole.held(x, z) - 0.2, "{x} {z}");
        }
    }

    #[test]
    fn a_land_wider_than_one_terrain_can_be_is_cut_at_its_full_spacing() {
        let t = Terrain { hills: vec![Hills::default()], size: [1600.0, 40.0], ..Default::default() };
        let (whole, c, squares) = cut_of(t, 400.0);
        assert!(whole.cols == 1025 && squares.iter().all(|g| g.cols == 401), "{}", whole.cols);
        assert_eq!(c.squares[1].terrain.offset, [-200.0, 0.0]);
        let wide = Terrain { size: [20_000.0, 20_000.0], ..Default::default() };
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, wide);
        assert!(cut(&w, e, 256.0).err().unwrap().contains("spacing 2.44 or more"));
    }

    #[test]
    fn a_height_file_that_is_none_is_refused() {
        assert!(Heights::from_bytes(b"glTF").is_err());
        let good = Heights { cols: 2, rows: 2, around: vec![1.0; 16], ..Default::default() }.to_bytes();
        assert!(Heights::from_bytes(&good).is_ok());
        assert!(Heights::from_bytes(&good[..good.len() - 1]).is_err());
        let mut vast = good.clone();
        vast[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Heights::from_bytes(&vast).is_err());
    }
}
