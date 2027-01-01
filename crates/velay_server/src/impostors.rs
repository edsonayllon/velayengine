//! `impostor.bake`: takes pictures of a thing from all round it and stands them in for it from far off, so a
//! tree, or a whole house with all that is in it, costs a card and a texture there.
//!
//! What a picture keeps is not how the thing looked in some light but what it is made of (colour, shape,
//! roughness, glow), so the card is lit as the thing would be, at any hour and in any weather. The cards go
//! into one `.glb`: first one for each view, then one for each to cast its shadow (`velay_core::Impostor`).

use crate::engine::{Engine, Target, png};
use anyhow::{Context, Result, bail, ensure};
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use std::time::Instant;
use velay_core::glam::{Mat4, Vec3};
use velay_core::mesh::MeshData;
use velay_core::{DrawDistance, EntityId, Impostor, MeshGeometry, MeshRenderer, MeshSource, World};
use velay_forge::glb::{Asset, Part, PbrMaterial, write_glb};
use velay_render::{DebugView, View};

/// Pictures are drawn this many times larger each way than they are kept, so edges come out even.
const FINER: u32 = 2;
/// Of a card's texel this much must be covered for it to be drawn. Under a half, or twigs would go.
const CUT: f32 = 0.4;
/// A card is cut into this many slices, each as wide as what it shows: next to no empty picture is drawn,
/// and the shadow, which knows nothing of the picture, has the thing's outline.
const SLICES: u32 = 12;
/// Lens and screen the distance is worked out for when none is given: this many pixels to a metre a metre off
/// (50° of view over 1080 pixels).
const PIXELS: f32 = 1158.0;

/// What is drawn of each view, in this order.
const CHANNELS: [DebugView; 8] = [
    DebugView::Silhouette,
    DebugView::BaseColor,
    DebugView::Normal,
    DebugView::Occlusion,
    DebugView::Roughness,
    DebugView::Metallic,
    DebugView::Emissive,
    DebugView::Unlit,
];

impl Engine {
    /// `impostor.bake {entity, around?, above?, grid?, below?, size?, from?, branch?|session?}`: see the module.
    pub(crate) fn impostor_bake(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let t: Target = serde_json::from_value(p.clone())?;
        self.project.as_ref().context("impostor.bake needs a project")?;
        let world = self.whole_scene(&t)?;
        let asked = p.get("entity").context("impostor.bake needs {entity: the thing's name or id}")?;
        let r: velay_core::EntityRef = serde_json::from_value(asked.clone()).context("entity is a name or an id")?;
        let e = world.resolve(&r)?;
        Self::not_from_level(&t, &world, e)?;
        ensure!(
            world.get::<Impostor>(e).is_none(),
            "{asked} is itself the stand-in of another: bake that one again instead"
        );
        let whole = |k: &str, usual: u32, lo: u32, hi: u32| match p.get(k) {
            None | Some(Value::Null) => Ok(usual),
            Some(v) => (v.as_u64().filter(|n| (lo as u64..=hi as u64).contains(n)).map(|n| n as u32))
                .with_context(|| format!("{k} is a whole number from {lo} to {hi}, not {v}")),
        };
        let views = Impostor {
            around: whole("around", 12, 4, Impostor::MOST)?,
            above: whole("above", 4, 1, Impostor::MOST)?,
            grid: if p.get("grid").and_then(Value::as_u64) == Some(0) {
                0
            } else {
                whole("grid", 0, 3, Impostor::MOST)?
            },
            below: p.get("below").and_then(Value::as_bool).unwrap_or(false),
        };
        ensure!(
            views.grid > 0 || !views.below,
            "pictures from below come with a grid of them: give `grid` too, such as 9"
        );
        let size = whole("size", 128, 16, 1024)?;
        let (wide, high) = (views.sheet().0 * size, views.sheet().1 * size);
        ensure!(
            wide.max(high) <= 8192,
            "the pictures side by side would be {wide} by {high} pixels and a texture holds 8192: give fewer views or a smaller size"
        );
        let from = match p.get("from") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|d| *d > 0.0 && d.is_finite())
                    .with_context(|| format!("from is a distance in metres above 0, not {v}"))? as f32,
            ),
        };
        // The stand-in of an earlier bake is kept, and only its pictures are new.
        let called = world.name(e).map_or_else(|| format!("thing_{}", e.0), String::from);
        let far_name = format!("{called}_far");
        let far = world.find(&far_name);
        ensure!(
            far.is_none_or(|f| world.get::<Impostor>(f).is_some()),
            "{far_name} is there already and is no stand-in: rename it, since the stand-in goes by that name"
        );

        let Alone { world: alone, painted, casts, see_through } = alone(&world, e)?;
        let gpu = self.gpu()?;
        let found = measure(&gpu, &alone, self.project.as_ref().map(|p| p.root.as_path()));
        // (Told of first: with nothing drawn it is why.)
        let used: String = alone.entities().map(|i| json!(alone.components_json(i)).to_string()).collect();
        let missing: Vec<String> = (gpu.asset_errors.lock().map(|e| e.clone()).unwrap_or_default().into_iter())
            .filter(|err| err.split(": ").next().is_some_and(|asset| used.contains(asset)))
            .collect();
        ensure!(missing.is_empty(), "not baked, since some of it can't be drawn: {}", missing.join("; "));
        let (lo, hi) = found?
            .with_context(|| format!("{asked} has nothing to take a picture of: no mesh is seen on it or under it"))?;
        let shots = Shots::new(lo, hi, views);

        // From where a texel of the picture is about a pixel of the screen.
        let place = velay_core::place_of(&world, e).to_scale_rotation_translation().0.abs().max_element();
        let had = world.get::<DrawDistance>(e).unwrap_or(DrawDistance { to: 0.0, ..Default::default() });
        let far_had = far.and_then(|f| world.get::<DrawDistance>(f));
        let kept = far_had.map(|d| d.from).filter(|d| *d > 0.0);
        let from = from.or(kept).unwrap_or_else(|| (PIXELS * shots.across * place / size as f32).max(1.0).round());
        // A thing that was drawn only so far is drawn no further.
        let end = far_had.map(|d| d.to).or(had.ended).unwrap_or(had.to);
        ensure!(
            end <= 0.0 || end > from,
            "{asked} is drawn only to {end} m, which is nearer than its stand-in begins ({from} m): give a smaller `from`"
        );
        ensure!(had.from < from, "{asked} is drawn only from {} m on: give a `from` past that", had.from);

        let mut sheet = Sheet::new(views, size);
        for i in 0..views.count() {
            let shots = CHANNELS.map(|c| (shots.view(i), c)).to_vec();
            let drawn = gpu.render_channels(alone.clone(), shots, Vec::new(), 1.0, size * FINER, size * FINER)?;
            sheet.keep(i, &drawn.images.iter().map(|(img, _)| img).collect::<Vec<_>>());
        }
        let asset = sheet.asset(&called, &shots)?;
        let bytes = write_glb(&asset)?;
        // (A file for each number of cards: what an `Impostor` says of its mesh stays so when a bake is undone.)
        let (columns, rows) = views.sheet();
        let even = if views.grid == 0 { "" } else { ["-even", "-all"][views.below as usize] };
        let which = format!("-{columns}x{rows}{even}");
        let path = self.keep_file(&t, &world, e, ("impostors", "glb"), &which, &bytes)?;

        let shown = json!({"mesh": {"asset": path}, "cast_shadows": casts, "material": {"painted": painted}});
        let range = json!({"from": from, "to": end, "fade": had.fade});
        let mut ops = vec![json!({"op": "patch", "entity": e, "component": "DrawDistance",
            "value": {"to": from, "fade": had.fade, "ended": end}})];
        // It stands where the thing does, and as often.
        let same = ["Transform", "Parent", "Scatter"].map(|c| (c, world.get_json(e, c)));
        match far {
            Some(f) => {
                for (component, value) in [("MeshRenderer", shown), ("Impostor", json!(views)), ("DrawDistance", range)]
                {
                    ops.push(json!({"op": "patch", "entity": f, "component": component, "value": value}));
                }
                for (component, value) in same {
                    match value {
                        Some(v) => ops.push(json!({"op": "set", "entity": f, "component": component, "value": v})),
                        None if world.get_json(f, component).is_some() => {
                            ops.push(json!({"op": "remove", "entity": f, "component": component}));
                        }
                        None => {}
                    }
                }
            }
            None => {
                let mut on = json!({"MeshRenderer": shown, "Impostor": views, "DrawDistance": range});
                for (component, value) in same {
                    if let Some(v) = value {
                        on[component] = v;
                    }
                }
                ops.push(json!({"op": "spawn", "name": far_name, "components": on}));
            }
        }
        let mut set = json!({"ops": ops});
        for k in ["author", "branch", "session"] {
            if let Some(v) = p.get(k) {
                set[k] = v.clone();
            }
        }
        self.apply_ops(set)?;
        let mut out = json!({
            "entity": asked, "stand_in": far_name, "asset": path, "from": from, "views": views.count(),
            "texture": [wide, high], "bytes": bytes.len(),
            "triangles": asset.parts.iter().take(views.count()).map(|p| p.mesh.indices.len() / 3).max(),
            "ms": (t0.elapsed().as_secs_f64() * 1000.0).round(),
        });
        if !see_through.is_empty() {
            out["see_through"] = json!(see_through);
            out["note"] = json!(
                "a card is there or not, so what is see-through is solid on the stand-in where half of it or more \
                 is left, and else missing"
            );
        }
        // Those of things that have been renamed or are gone.
        let left: Vec<&str> = (world.view::<Impostor>().entities().iter())
            .filter_map(|i| world.name(*i))
            .filter(|n| n.strip_suffix("_far").is_some_and(|of| world.find(of).is_none() && !of.starts_with("thing_")))
            .collect();
        if !left.is_empty() {
            out["stand_ins_for_nothing"] = json!(left);
        }
        Ok(out)
    }
}

/// What the pictures are taken of.
struct Alone {
    world: World,
    /// Most of its parts are `Material::painted`.
    painted: bool,
    /// Any of it casts a shadow.
    casts: bool,
    /// What isn't solid, which cards can't show.
    see_through: Vec<String>,
}

/// `e` and what is under it, and nothing else: standing at the origin, still, and one of it.
fn alone(world: &World, e: EntityId) -> Result<Alone> {
    let mut w = world.clone();
    let (parents, ranges) = (world.view::<velay_core::Parent>(), world.view::<DrawDistance>());
    let under = |at: EntityId| {
        // (Bounded, in case of a ring of parents.)
        std::iter::successors(Some(at), |at| parents.get(*at).map(|p| p.entity)).take(64).any(|at| at == e)
    };
    let all: Vec<EntityId> = world.entities().collect();
    let (mut parts, mut painted, mut casts, mut see_through) = (0, 0, false, Vec::new());
    for i in all {
        if !under(i) {
            w.despawn(i);
            continue;
        }
        if world.has::<velay_core::Terrain>(i) || world.has::<velay_core::Road>(i) {
            bail!("a stand-in is for a thing, and {} is ground", named(world, i));
        }
        if i != e && world.has::<velay_core::Scatter>(i) {
            bail!("{} scatters its mesh, and a stand-in is of one thing: bake that one by itself", named(world, i));
        }
        w.remove::<DrawDistance>(i);
        w.remove::<velay_core::Billboard>(i);
        w.remove::<velay_core::Sway>(i);
        w.remove::<velay_core::Scatter>(i);
        w.remove::<velay_core::Decal>(i);
        w.remove::<velay_core::UiWorld>(i);
        // (Nor is what flies from it the thing.)
        if velay_core::throws_solids(world, i) {
            w.remove::<MeshRenderer>(i);
        }
        w.remove::<velay_core::ParticleEmitter>(i);
        w.remove::<velay_core::Trail>(i);
        // A further version of a part isn't the part; what is there from near by is.
        let further = velay_core::draw_ranges(i, &ranges, &parents)
            .take_while(|(_, whose)| *whose != e && under(*whose))
            .any(|(r, _)| r.from > 0.0);
        if further {
            w.remove::<MeshRenderer>(i);
            w.remove::<velay_core::Cloth>(i);
        }
        let Some(mut r) = w.get::<MeshRenderer>(i).filter(|r| r.visible) else {
            casts |= w.has::<velay_core::Cloth>(i);
            continue;
        };
        parts += 1;
        painted += r.material.painted as usize;
        casts |= r.cast_shadows;
        let glass = r.material.surface.as_ref().and_then(|s| s.glass).map_or(0.0, |g| g.clear);
        let gone = (1.0 - r.material.opacity).max(glass);
        if gone > 0.0 {
            see_through.push(named(world, i));
            r.material.opacity = 1.0;
            r.visible = gone <= 0.5;
            w.insert(i, r);
        }
    }
    w.remove::<velay_core::Parent>(e);
    w.insert(e, velay_core::Transform::default());
    Ok(Alone { world: w, painted: painted * 2 > parts, casts, see_through })
}

fn named(world: &World, e: EntityId) -> String {
    world.name(e).map_or_else(|| e.0.to_string(), String::from)
}

/// The box round all that is drawn: looked at, since what bends, hangs or is posed is drawn elsewhere than its
/// file has it.
fn measure(gpu: &crate::gpu::GpuWorker, world: &World, root: Option<&std::path::Path>) -> Result<Option<(Vec3, Vec3)>> {
    const PIXELS: u32 = 512;
    let guess = extent(world, root);
    let (mut center, mut across) =
        guess.map_or((Vec3::ZERO, 4.0), |(lo, hi)| ((lo + hi) * 0.5, ((hi - lo).max_element() * 1.2).max(1e-3)));
    for _ in 0..8 {
        let view = |way: Vec3| ortho(center, way, across, across * 4.0);
        let views = [Vec3::Z, Vec3::X].map(|way| (view(way), DebugView::Silhouette)).to_vec();
        let drawn = gpu.render_channels(world.clone(), views, Vec::new(), 1.0, PIXELS, PIXELS)?;
        let boxes: Vec<Option<[u32; 4]>> = (drawn.images.iter())
            .map(|(img, _)| {
                let back = img.get_pixel(0, 0)[0];
                (img.enumerate_pixels()).filter(|(_, _, p)| p[0] < back.saturating_sub(8)).fold(None, |b, (x, y, _)| {
                    let [x0, x1, y0, y1] = b.unwrap_or([x, x, y, y]);
                    Some([x0.min(x), x1.max(x), y0.min(y), y1.max(y)])
                })
            })
            .collect();
        let edge = |b: &[u32; 4]| b[0] == 0 || b[2] == 0 || b[1] == PIXELS - 1 || b[3] == PIXELS - 1;
        let (Some(front), Some(side)) = (boxes[0], boxes[1]) else {
            across *= 4.0;
            continue;
        };
        if edge(&front) || edge(&side) {
            across *= 2.0;
            continue;
        }
        let at = |px: u32| (px as f32 / PIXELS as f32 - 0.5) * across;
        // (Seen from +X, +Z is on the left.)
        let lo = center + Vec3::new(at(front[0]), -at(front[3].max(side[3]) + 1), -at(side[1] + 1));
        let hi = center + Vec3::new(at(front[1] + 1), -at(front[2].min(side[2])), -at(side[0]));
        let size = (hi - lo).max_element();
        if size > across * 0.4 {
            return Ok(Some((lo, hi)));
        }
        // Small in the picture, and so not well measured.
        (center, across) = ((lo + hi) * 0.5, size * 1.3);
    }
    Ok(None)
}

/// A view square on to `center` from `way`, `across` metres wide and high, that sees `deep` either way.
fn ortho(center: Vec3, way: Vec3, across: f32, deep: f32) -> View {
    let mut v = View::look_at(center + way * deep * 1.1, center, 50.0);
    v.ortho_height = across;
    v.near = deep * 0.1;
    v.far = deep * 2.1;
    v
}

/// About where what is drawn is, by its meshes as they lie in their files.
fn extent(world: &World, root: Option<&std::path::Path>) -> Option<(Vec3, Vec3)> {
    let places = velay_core::global_transforms(world);
    let mut out: Option<(Vec3, Vec3)> = None;
    let mut take = |e: EntityId, points: &[[f32; 3]]| {
        let m = places.get(&e).copied().unwrap_or(Mat4::IDENTITY);
        for p in points {
            let p = m.transform_point3(Vec3::from(*p));
            out = Some(out.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
        }
    };
    for e in world.view::<velay_core::Cloth>().entities() {
        if let Some(sheet) = velay_core::laid_out_at_first(world, *e) {
            take(*e, &sheet.positions);
        }
    }
    for (e, r) in world.view::<MeshRenderer>().iter().filter(|(_, r)| r.visible) {
        if velay_core::throws_solids(world, e) {
            continue;
        }
        if let Some(g) = world.get::<MeshGeometry>(e).filter(|g| !g.positions.is_empty()) {
            take(e, &g.positions);
            continue;
        }
        if let Some(m) = velay_core::laid_out_at_first(world, e) {
            take(e, &m.positions);
            continue;
        }
        match &r.mesh {
            MeshSource::Primitive(p) => take(e, &MeshData::from_primitive(p).positions),
            MeshSource::Asset { asset } => {
                // (One that can't be read is told of when it is drawn.)
                if let Ok(mesh) = velay_assets::load_mesh(&velay_assets::resolve(root, asset)) {
                    take(e, &mesh.positions);
                }
            }
        }
    }
    out
}

/// From where the pictures are taken, and how the cards stand in the thing.
struct Shots {
    views: Impostor,
    lo: Vec3,
    center: Vec3,
    /// How wide and high every picture is, in metres.
    across: f32,
}

impl Shots {
    fn new(lo: Vec3, hi: Vec3, views: Impostor) -> Shots {
        let half = (hi - lo) * 0.5;
        let reach = half.x.hypot(half.z);
        // Seen from the side it is as high as it is; from above its depth counts as height too.
        let tall = (0..views.count())
            .map(|i| {
                let to = views.direction(i);
                half.y * to.x.hypot(to.z) + reach * to.y.abs()
            })
            .fold(0.0, f32::max);
        // A little air, so no edge of it is an edge of the picture.
        Shots { views, lo, center: (lo + hi) * 0.5, across: (2.0 * reach.max(tall) * 1.04).max(1e-3) }
    }

    fn view(&self, i: usize) -> View {
        ortho(self.center, self.views.direction(i), self.across, self.across * 2.0)
    }

    /// A card that shows picture `i`, or one that stands where it casts the thing's shadow.
    fn card(&self, i: usize, sheet: &Sheet, shadow: bool) -> MeshData {
        let to = self.views.direction(i);
        let turn = velay_core::look_rotation(-to, Vec3::Y);
        let (right, up) = (turn * Vec3::X, turn * Vec3::Y);
        let slices = &sheet.slices[i];
        let at = |px: f32| px / sheet.size as f32;
        let across = |x: u32| (at(x as f32) - 0.5) * self.across;
        let above = |y: u32| (0.5 - at(y as f32)) * self.across;
        let mut middle = self.center;
        // (The one for the shadow stands right across the middle, where a ray past the thing's edge meets it.
        // The card that is looked at takes no shadow from it: `card_of` in scene.wgsl.)
        if let (false, Some(low), true) = (shadow, slices.iter().map(|s| s[3]).max(), to.y > 0.01) {
            // Tilted, its foot would go into the ground the thing stands on: brought as much nearer.
            middle += to * ((self.lo.y - middle.y - up.y * above(low)) / to.y).max(0.0);
        }
        let mut m = MeshData::default();
        let (tx, ty) = sheet.corner(i);
        for &[x0, x1, y0, y1] in slices {
            let first = m.positions.len() as u32;
            for (x, y) in [(x0, y1), (x1, y1), (x1, y0), (x0, y0)] {
                m.positions.push((middle + right * across(x) + up * above(y)).to_array());
                m.normals.push(to.to_array());
                m.tangents.push([right.x, right.y, right.z, 1.0]);
                m.uvs.push([
                    (tx + x) as f32 / sheet.color.width() as f32,
                    (ty + y) as f32 / sheet.color.height() as f32,
                ]);
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|k| first + k));
        }
        m
    }
}

/// All the pictures, side by side: a column for each way round, a row for each height, the lowest at the top.
struct Sheet {
    views: Impostor,
    size: u32,
    /// Colour, and how much of the texel is covered.
    color: RgbaImage,
    normal: RgbaImage,
    /// Occlusion, roughness, metallic.
    orm: RgbaImage,
    /// Linear, its brightest first scaled to 1 as it is written.
    glow: Vec<[f32; 3]>,
    /// Each picture's slices: left, right, top, bottom, in its own texels.
    slices: Vec<Vec<[u32; 4]>>,
}

fn srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let v = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0).round() as u8
}

/// What a texel is made of.
#[derive(Clone, Copy, Default)]
struct Texel {
    color: Vec3,
    normal: Vec3,
    orm: Vec3,
    glow: Vec3,
}

impl Sheet {
    fn new(views: Impostor, size: u32) -> Sheet {
        let (w, h) = (views.sheet().0 * size, views.sheet().1 * size);
        Sheet {
            views,
            size,
            color: RgbaImage::new(w, h),
            normal: RgbaImage::from_pixel(w, h, Rgba([128, 128, 255, 255])),
            orm: RgbaImage::from_pixel(w, h, Rgba([255, 255, 0, 255])),
            glow: vec![[0.0; 3]; (w * h) as usize],
            slices: Vec::new(),
        }
    }

    /// Where picture `i` begins.
    fn corner(&self, i: usize) -> (u32, u32) {
        let columns = self.views.sheet().0;
        (i as u32 % columns * self.size, i as u32 / columns * self.size)
    }

    /// Takes in what was drawn of view `i` (`CHANNELS`).
    fn keep(&mut self, i: usize, drawn: &[&RgbaImage]) {
        let size = self.size as usize;
        let at = |x: usize, y: usize| y * size + x;
        let (mut covered, mut texels) = (vec![0.0f32; size * size], vec![Texel::default(); size * size]);
        for y in 0..size {
            for x in 0..size {
                let (mut all, mut weight, mut sum) = (0.0, 0.0, Texel::default());
                for k in 0..(FINER * FINER) as usize {
                    let (px, py) = (x as u32 * FINER + k as u32 % FINER, y as u32 * FINER + k as u32 / FINER);
                    let there = drawn[0].get_pixel(0, 0)[0].max(1) as f32;
                    let here = 1.0 - drawn[0].get_pixel(px, py)[0] as f32 / there;
                    all += here;
                    if here < 0.02 {
                        continue;
                    }
                    // A pixel at an edge has some of what is behind the thing in it, which is taken out again (a
                    // picture's corner is always empty); and what is left of a sliver is coarse, so it counts for
                    // little beside a whole one.
                    let w = here * here;
                    weight += w;
                    let [base, normal, occlusion, rough, metal, glow, unlit] = std::array::from_fn(|c| {
                        let (p, back) = (drawn[c + 1].get_pixel(px, py), drawn[c + 1].get_pixel(0, 0));
                        let own = |k: usize| (p[k] as f32 - back[k] as f32 * (1.0 - here)) / here / 255.0;
                        Vec3::new(own(0), own(1), own(2)).clamp(Vec3::ZERO, Vec3::ONE)
                    });
                    let color = base.powf(2.2);
                    // (`DebugView::Emissive`)
                    let glow = glow.powf(2.2).map(|v| v / (1.0 - v.min(0.99)));
                    // What isn't lit shows its colour as it is, which is a glow to a card that is lit.
                    let unlit = unlit.x > 0.5;
                    sum.color += if unlit { Vec3::ZERO } else { color * w };
                    sum.glow += (if unlit { color + glow } else { glow }) * w;
                    sum.normal += (normal * 2.0 - 1.0) * w;
                    sum.orm += Vec3::new(occlusion.x, rough.x, metal.x) * w;
                }
                covered[at(x, y)] = all / (FINER * FINER) as f32;
                if weight > 1e-6 {
                    let t = &mut texels[at(x, y)];
                    *t = Texel {
                        color: sum.color / weight,
                        normal: sum.normal.normalize_or(Vec3::Z),
                        orm: sum.orm / weight,
                        glow: sum.glow / weight,
                    };
                }
            }
        }
        self.slices.push(slices(&covered, self.size));
        // The empty texels take after the nearest that aren't: filtering, and a coarser mip more so, reads
        // across the edge.
        let mut full: Vec<bool> = covered.iter().map(|c| *c > 0.5).collect();
        if !full.contains(&true) {
            full = covered.iter().map(|c| *c > 0.0).collect();
        }
        let mut edge: std::collections::VecDeque<usize> = (0..size * size).filter(|i| full[*i]).collect();
        while let Some(i) = edge.pop_front() {
            let (x, y) = (i % size, i / size);
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < size && ny < size && !full[at(nx, ny)] {
                    full[at(nx, ny)] = true;
                    texels[at(nx, ny)] = texels[i];
                    edge.push_back(at(nx, ny));
                }
            }
        }
        let (cx, cy) = self.corner(i);
        for (k, t) in texels.iter().enumerate() {
            let (x, y) = (cx + (k % size) as u32, cy + (k / size) as u32);
            let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            let [r, g, b] = t.color.to_array().map(srgb);
            self.color.put_pixel(x, y, Rgba([r, g, b, byte(covered[k])]));
            let [nx, ny, nz] = (t.normal * 0.5 + 0.5).to_array().map(byte);
            self.normal.put_pixel(x, y, Rgba([nx, ny, nz, 255]));
            let [o, r, m] = t.orm.to_array().map(byte);
            self.orm.put_pixel(x, y, Rgba([o, r, m, 255]));
            let w = self.color.width();
            self.glow[(y * w + x) as usize] = t.glow.to_array();
        }
    }

    /// The cards: one to be seen for each picture, then one for each to cast a shadow with.
    fn asset(&self, name: &str, shots: &Shots) -> Result<Asset> {
        let mut textures = vec![png(&self.color)?, png(&self.normal)?, png(&self.orm)?];
        let brightest = self.glow.iter().flatten().fold(0.0f32, |a, b| a.max(*b));
        let glows = brightest > 0.01;
        if glows {
            let of = |x: u32, y: u32| self.glow[(y * self.color.width() + x) as usize].map(|v| srgb(v / brightest));
            textures.push(png(&RgbaImage::from_fn(self.color.width(), self.color.height(), |x, y| {
                let [r, g, b] = of(x, y);
                Rgba([r, g, b, 255])
            }))?);
        }
        let n = self.views.count();
        // (The loader makes one part of what shares a material, and each card must stay its own.)
        let material = |i: usize| PbrMaterial {
            name: format!("{} {}", if i < n { "seen" } else { "shadow" }, i % n),
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            emissive: if glows { [brightest; 3] } else { [0.0; 3] },
            texture: Some(0),
            normal_texture: Some(1),
            orm_texture: Some(2),
            emissive_texture: glows.then_some(3),
            alpha_cutoff: CUT,
            ..PbrMaterial::default()
        };
        Ok(Asset {
            name: format!("{name} from afar"),
            parts: (0..2 * n)
                .map(|i| Part {
                    name: material(i).name,
                    mesh: shots.card(i % n, self, i >= n),
                    material: i,
                    morphs: Vec::new(),
                })
                .collect(),
            materials: (0..2 * n).map(material).collect(),
            textures,
            ..Asset::default()
        })
    }
}

/// The slices of a picture with anything in them, as wide as that is.
fn slices(covered: &[f32], size: u32) -> Vec<[u32; 4]> {
    let row = |y: u32| &covered[(y * size) as usize..((y + 1) * size) as usize];
    // (Filtered, a texel shows a little beyond its own edges.)
    let there = |c: &f32| *c > CUT * 0.25;
    let filled: Vec<u32> = (0..size).filter(|y| row(*y).iter().any(there)).collect();
    let (Some(&top), Some(&last)) = (filled.first(), filled.last()) else {
        // Nothing of it is as wide as a texel: a speck, that the part is there all the same.
        let m = size / 2;
        return vec![[m, m + 1, m, m + 1]];
    };
    let rows = last + 1 - top;
    let cuts = SLICES.min(rows);
    let mut out: Vec<[u32; 4]> = Vec::new();
    for k in 0..cuts {
        let (y0, y1) = (top + rows * k / cuts, top + rows * (k + 1) / cuts);
        // (With the rows it touches: those are filtered into it.)
        let near = y0.saturating_sub(1)..(y1 + 1).min(size);
        let left = near.clone().filter_map(|y| row(y).iter().position(there)).min();
        let right = near.filter_map(|y| row(y).iter().rposition(there)).max();
        let (Some(left), Some(right)) = (left, right) else { continue };
        let (left, right) = ((left as u32).saturating_sub(1), (right as u32 + 2).min(size));
        match out.last_mut() {
            Some(o) if o[0] == left && o[1] == right && o[3] == y0 => o[3] = y1,
            _ => out.push([left, right, y0, y1]),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_hold_all_there_is_and_little_else() {
        // A trunk two texels wide under a crown of twenty.
        let size = 64u32;
        let covered: Vec<f32> = (0..size * size)
            .map(|i| {
                let (x, y) = (i % size, i / size);
                let half = if y < 10 {
                    0
                } else if y < 34 {
                    10
                } else if y < 58 {
                    1
                } else {
                    0
                };
                if x >= 32 - half && x < 32 + half { 1.0 } else { 0.0 }
            })
            .collect();
        let s = slices(&covered, size);
        assert!(s.len() <= SLICES as usize);
        for i in (0..size * size).filter(|i| covered[*i as usize] > 0.0) {
            let (x, y) = (i % size, i / size);
            assert!(s.iter().any(|s| x >= s[0] && x < s[1] && y >= s[2] && y < s[3]), "({x}, {y}) is in no slice");
        }
        let area: u32 = s.iter().map(|s| (s[1] - s[0]) * (s[3] - s[2])).sum();
        assert!(area < 900, "{area} texels for the 528 there are");
        assert_eq!(slices(&[0.0; 16], 4).len(), 1, "nothing at all is still a card");
    }

    #[test]
    fn a_card_seen_from_above_stays_out_of_the_ground() {
        let shots = Shots::new(Vec3::new(-5.0, 0.0, -5.0), Vec3::new(5.0, 4.0, 5.0), Impostor::default());
        let mut sheet = Sheet::new(shots.views, 32);
        sheet.slices = vec![vec![[1, 31, 4, 30]]; shots.views.count()];
        for i in 12..shots.views.count() {
            let low = shots.card(i, &sheet, false).positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            assert!(low > -1e-3, "view {i} goes down to {low}");
        }
    }
}
