//! Light baked onto one thing that stands still ([`LightMap`]): a picture of the bounce light that reaches each
//! place of its surface, finer than a grid of probes can hold.
//!
//! The mesh is laid out flat by itself: its triangles are gathered into sheets that face much the same way, each
//! put down as it is seen from the front, at so many texels a metre. Every texel then asks the scene the probes
//! are baked from (probes.rs) what light arrives there. The file holds the picture and how the mesh is cut, so
//! the model it was made from stays as it was, and drawing it needs the two to match.

use crate::assets::ModelData;
use crate::ibl::f16;
use crate::probes::{BakeSettings, Scene, random};
use anyhow::{Context, Result, bail};
use glam::{Mat3, Mat4, Vec2, Vec3};
use rustc_hash::FxHashMap;
use std::f32::consts::TAU;
use std::path::Path;
use velay_core::{EntityId, LightMap, MeshRenderer, World};

const MAGIC: &[u8; 8] = b"VLIGHTM1";
/// The most texels along a side of the picture.
const MAX_SIDE: u32 = 2048;
/// Texels round each sheet that carry its edge on, so that no other shows through when it is smoothed.
const PAD: u32 = 2;
/// How far the triangles of one sheet may turn from the axis of the mesh it goes by: the cosine. (Just enough for
/// six sheets to hold a ball between them.)
const TURN: f32 = 0.55;

/// A mesh's part, cut into sheets.
#[derive(Clone, Debug, Default, PartialEq)]
struct Sheets {
    /// How many vertices and indices the part has in the model.
    of: [u32; 2],
    /// Which of those each vertex is.
    was: Vec<u32>,
    /// Where it lies on the picture (65535 = 1).
    at: Vec<[u16; 2]>,
    indices: Vec<u32>,
}

/// The light baked onto one entity's mesh, as `light.bake` writes it.
#[derive(Clone, Debug, PartialEq)]
pub struct LightMapFile {
    /// The picture's width and height in texels.
    pub size: [u32; 2],
    /// Texels to a metre, which is fewer than asked for where the picture would have been too large.
    pub texels: f32,
    /// The light a white surface would show there, half floats, row by row.
    light: Vec<[u16; 3]>,
    parts: Vec<Sheets>,
}

impl LightMapFile {
    /// The light at a texel.
    pub fn at(&self, x: u32, y: u32) -> Vec3 {
        Vec3::from_array(self.light[(y * self.size[0] + x) as usize].map(from_f16))
    }

    /// The picture as a texture holds it, `k` times as bright.
    pub(crate) fn texels_of(&self, k: f32) -> Vec<[u16; 4]> {
        let own = |v: u16| if k == 1.0 { v } else { f16(from_f16(v) * k) };
        self.light.iter().map(|l| [own(l[0]), own(l[1]), own(l[2]), f16(1.0)]).collect()
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let mut word = |v: u32| out.extend(v.to_le_bytes());
        word(self.size[0]);
        word(self.size[1]);
        word(self.texels.to_bits());
        word(self.parts.len() as u32);
        for p in &self.parts {
            [p.of[0], p.of[1], p.was.len() as u32, p.indices.len() as u32].into_iter().for_each(&mut word);
            p.was.iter().for_each(|v| word(*v));
            p.at.iter().for_each(|[u, v]| word(*u as u32 | (*v as u32) << 16));
            p.indices.iter().for_each(|v| word(*v));
        }
        for v in self.light.iter().flatten() {
            out.extend(v.to_le_bytes());
        }
        out
    }

    /// Reads [`LightMapFile::to_bytes`] back.
    pub fn from_bytes(b: &[u8]) -> Result<LightMapFile> {
        if b.get(..8) != Some(MAGIC) {
            bail!("not a light map (light.bake writes them)");
        }
        let mut rest = &b[8..];
        let mut take = |n: usize| -> Result<&[u8]> {
            let (head, tail) = rest.split_at_checked(n).context("the file is cut short")?;
            rest = tail;
            Ok(head)
        };
        fn words(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
            b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w))
        }
        let head: Vec<u32> = words(take(16)?).collect();
        let size = [head[0], head[1]];
        if size.iter().any(|s| *s == 0 || *s > MAX_SIDE) {
            bail!("a light map of {} x {} texels", size[0], size[1]);
        }
        let mut parts = Vec::new();
        for _ in 0..head[3] {
            let h: Vec<u32> = words(take(16)?).collect();
            let (n, m) = (h[2] as usize, h[3] as usize);
            let was: Vec<u32> = words(take(n.checked_mul(4).context("the file is damaged")?)?).collect();
            let at = words(take(n * 4)?).map(|w| [w as u16, (w >> 16) as u16]).collect();
            let indices: Vec<u32> = words(take(m.checked_mul(4).context("the file is damaged")?)?).collect();
            if was.iter().any(|v| *v >= h[0]) || indices.iter().any(|i| *i as usize >= n) {
                bail!("the file is damaged");
            }
            parts.push(Sheets { of: [h[0], h[1]], was, at, indices });
        }
        let light = take(size[0] as usize * size[1] as usize * 6)?
            .as_chunks::<6>()
            .0
            .iter()
            .map(|w| [0, 2, 4].map(|i| u16::from_le_bytes([w[i], w[i + 1]])))
            .collect();
        Ok(LightMapFile { size, texels: f32::from_bits(head[2]), light, parts })
    }

    /// Cuts `model`, the one this was baked for, as the picture has it.
    pub(crate) fn lay(self: std::sync::Arc<Self>, model: &mut ModelData) -> Result<()> {
        let fits = model.parts.len() == self.parts.len()
            && model.parts.iter().zip(&self.parts).all(|(m, s)| sizes(&m.mesh) == s.of);
        if !fits {
            bail!("the mesh has changed since its light was baked: call light.bake again");
        }
        for (part, s) in model.parts.iter_mut().zip(&self.parts) {
            let m = &mut part.mesh;
            fn cut<T: Copy>(v: &mut Vec<T>, was: &[u32]) {
                // (A list the mesh doesn't have, or has too little of.)
                *v = was.iter().map(|i| v.get(*i as usize).copied()).collect::<Option<_>>().unwrap_or_default();
            }
            let mut copies = vec![0u32; m.positions.len()];
            s.was.iter().for_each(|i| copies[*i as usize] += 1);
            cut(&mut m.positions, &s.was);
            cut(&mut m.normals, &s.was);
            cut(&mut m.uvs, &s.was);
            cut(&mut m.tangents, &s.was);
            m.colors.clear();
            m.indices.clone_from(&s.indices);
            // Where sheets meet, the coarser levels of detail keep them together.
            part.fixed =
                s.was.iter().map(|i| copies[*i as usize] > 1 || part.fixed.get(*i as usize) == Some(&true)).collect();
            part.light_at.clone_from(&s.at);
        }
        model.light = Some(self);
        Ok(())
    }
}

fn sizes(m: &velay_core::mesh::MeshData) -> [u32; 2] {
    [m.positions.len() as u32, m.indices.len() as u32]
}

/// A half float's value (none of these are infinite).
fn from_f16(v: u16) -> f32 {
    let (e, m) = ((v >> 10 & 31) as i32, (v & 1023) as f32 / 1024.0);
    let k = if e == 0 { m * 2f32.powi(-14) } else { (1.0 + m) * 2f32.powi(e - 15) };
    if v >> 15 == 1 { -k } else { k }
}

/// A sheet: which triangles of which part, and how it is put down.
struct Sheet {
    part: usize,
    triangles: Vec<u32>,
    /// The ways its picture's two sides run, in the world.
    along: [Vec3; 2],
    lo: Vec2,
    hi: Vec2,
    /// Its corner on the picture, in texels.
    place: [u32; 2],
}

impl Sheet {
    fn flat(&self, p: Vec3) -> Vec2 {
        Vec2::new(p.dot(self.along[0]), p.dot(self.along[1]))
    }

    /// Where `p` lies on the picture, in texels (the middle of one is at .5).
    fn on(&self, p: Vec3, texels: f32) -> Vec2 {
        Vec2::new(self.place[0] as f32, self.place[1] as f32) + PAD as f32 + 0.5 + (self.flat(p) - self.lo) * texels
    }

    fn room(&self, texels: f32) -> [u32; 2] {
        ((self.hi - self.lo) * texels).to_array().map(|v| v.ceil().min(1e6) as u32 + 1 + 2 * PAD)
    }
}

/// Gathers a part's triangles (where its vertices stand in the world) into sheets. `axes` are the mesh's own.
fn sheets_of(part: usize, at: &[Vec3], indices: &[u32], axes: [Vec3; 3], out: &mut Vec<Sheet>) {
    let triangles = indices.as_chunks::<3>().0;
    let normals: Vec<Vec3> = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| at[i as usize]);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    // Vertices in the same place (or so near it that only rounding can have parted them, as along a ball's seam) are
    // one to walk over, whatever else differs at them.
    let mut same: FxHashMap<[i64; 3], u32> = FxHashMap::default();
    let (lo, hi) = at.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let near = ((hi - lo).max_element() * 1e-5).max(1e-9);
    let one: Vec<u32> = at
        .iter()
        .enumerate()
        .map(|(i, p)| *same.entry(((*p - lo) / near).to_array().map(|v| v.round() as i64)).or_insert(i as u32))
        .collect();
    let edges = |t: &[u32; 3]| {
        let v = t.map(|i| one[i as usize]);
        [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])].map(|(a, b)| (a.min(b), a.max(b)))
    };
    let mut over: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    for (i, t) in triangles.iter().enumerate() {
        for e in edges(t) {
            over.entry(e).or_default().push(i as u32);
        }
    }
    let mut taken = vec![false; triangles.len()];
    for first in 0..triangles.len() {
        if taken[first] {
            continue;
        }
        let first_way = normals[first];
        let axis = (axes.into_iter().flat_map(|a| [a, -a]))
            .max_by(|a, b| a.dot(first_way).total_cmp(&b.dot(first_way)))
            .unwrap_or(Vec3::Y);
        let mut all = vec![first as u32];
        taken[first] = true;
        let mut next = 0;
        while next < all.len() {
            for e in edges(&triangles[all[next] as usize]) {
                for &o in &over[&e] {
                    let own = normals[o as usize];
                    if !taken[o as usize] && (own.dot(axis) > TURN || own == Vec3::ZERO) {
                        taken[o as usize] = true;
                        all.push(o);
                    }
                }
            }
            next += 1;
        }
        // Upright things lie upright, so that a wall's sheet is as large as the wall.
        let mean = all.iter().map(|t| normals[*t as usize]).sum::<Vec3>().normalize_or(axis);
        let folds = all.iter().any(|t| normals[*t as usize].dot(mean) < 0.3);
        let n = if folds { axis } else { mean };
        let side = if n.y.abs() < 0.99 { Vec3::Y.cross(n).normalize() } else { Vec3::X };
        let along = [side, n.cross(side).normalize()];
        let mut s = Sheet {
            part,
            triangles: all,
            along,
            lo: Vec2::splat(f32::INFINITY),
            hi: Vec2::splat(f32::NEG_INFINITY),
            place: [0; 2],
        };
        for t in &s.triangles {
            for i in triangles[*t as usize] {
                let p = s.flat(at[i as usize]);
                (s.lo, s.hi) = (s.lo.min(p), s.hi.max(p));
            }
        }
        out.push(s);
    }
}

/// Finds each sheet a place on one picture, row by row with the tallest first. None if it grows too large.
fn pack(sheets: &mut [Sheet], texels: f32) -> Option<[u32; 2]> {
    let rooms: Vec<[u32; 2]> = sheets.iter().map(|s| s.room(texels)).collect();
    let area: f64 = rooms.iter().map(|r| r[0] as f64 * r[1] as f64).sum();
    let widest = rooms.iter().map(|r| r[0]).max()?;
    if area > (MAX_SIDE as f64).powi(2) || widest > MAX_SIDE {
        return None;
    }
    let width = widest.max((area.sqrt() * 1.1).ceil() as u32).min(MAX_SIDE);
    let mut order: Vec<usize> = (0..sheets.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(rooms[*i][1]));
    let (mut x, mut y, mut tall, mut used) = (0, 0, 0, 0);
    for i in order {
        let [w, h] = rooms[i];
        if x + w > width {
            (x, y, tall) = (0, y + tall, 0);
        }
        sheets[i].place = [x, y];
        x += w;
        used = used.max(x);
        tall = tall.max(h);
    }
    (y + tall <= MAX_SIDE).then_some([used, y + tall])
}

/// A texel that shows something.
#[derive(Clone, Copy)]
struct Spot {
    /// How far its middle is from the triangle it shows, in texels.
    off: f32,
    sheet: u32,
    at: Vec3,
    normal: Vec3,
    face: Vec3,
}

/// The place of triangle `t` nearest to `p`, as shares of its corners.
fn nearest(t: [Vec2; 3], p: Vec2) -> Vec3 {
    let (ab, ac, ap) = (t[1] - t[0], t[2] - t[0], p - t[0]);
    let area = ab.perp_dot(ac);
    if area.abs() > 1e-9 {
        let (v, w) = (ap.perp_dot(ac) / area, ab.perp_dot(ap) / area);
        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
            return Vec3::new(1.0 - v - w, v, w);
        }
    }
    let mut best = (f32::INFINITY, Vec3::X);
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        let d = t[b] - t[a];
        let k = ((p - t[a]).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let far = (t[a] + d * k).distance_squared(p);
        if far < best.0 {
            let mut w = Vec3::ZERO;
            w[a] = 1.0 - k;
            w[b] = k;
            best = (far, w);
        }
    }
    best.1
}

/// Bakes the light onto each of `maps`, things of `world` that stand still. Entities `skip` says so of (things that
/// move) neither block nor colour the light.
pub fn bake_maps(
    world: &World,
    root: Option<&Path>,
    maps: &[(EntityId, LightMap)],
    settings: BakeSettings,
    skip: &dyn Fn(EntityId) -> bool,
) -> Result<Vec<LightMapFile>> {
    let scene = Scene::new(world, root, skip)?;
    let places = velay_core::global_transforms(world);
    let of = |e: EntityId, map: &LightMap| -> Result<LightMapFile> {
        let r = world.get::<MeshRenderer>(e).context("it has no MeshRenderer")?;
        for (has, what) in [
            (world.has::<velay_core::MeshGeometry>(e), "MeshGeometry"),
            (world.has::<velay_core::Displace>(e), "Displace"),
            (world.has::<velay_core::Trim>(e), "Trim"),
            (world.has::<velay_core::Scatter>(e), "Scatter"),
            (world.has::<velay_core::Terrain>(e), "Terrain"),
            (world.has::<velay_core::Road>(e), "Road"),
            (world.has::<velay_core::Cloth>(e), "Cloth"),
            (world.has::<velay_core::Liquid>(e), "Liquid"),
            (world.has::<velay_core::Billboard>(e), "Billboard"),
        ] {
            if has {
                bail!(
                    "a LightMap lies on a shape or a .glb that stands as it is, and this has a {what}: use LightProbes"
                );
            }
        }
        let finer = r.material.surface.as_deref();
        if finer.is_some_and(|f| f.relief.as_ref().is_some_and(|r| !r.map.is_empty())) {
            bail!("its material has a relief map, whose place the light would take: leave out one of the two");
        }
        if !(map.texels > 0.0 && map.texels.is_finite()) {
            bail!("LightMap.texels is {}: texels to a metre, above 0", map.texels);
        }
        let model = crate::land::plain(&r.mesh, None, root)?;
        let colored = model.parts.iter().any(|p| !p.mesh.colors.is_empty());
        if colored && (r.material.keeps_asset_materials() || finer.is_some_and(|f| f.corners_place)) {
            bail!("its vertices have colours, which say what the light's places would: use LightProbes");
        }
        bake(&scene, &model, places.get(&e).copied().unwrap_or(Mat4::IDENTITY), map.texels, settings)
    };
    maps.iter()
        .map(|(e, map)| {
            let name = || world.name(*e).map_or_else(|| e.0.to_string(), String::from);
            of(*e, map).with_context(|| format!("can't bake light onto \"{}\"", name()))
        })
        .collect()
}

fn bake(scene: &Scene, model: &ModelData, to_world: Mat4, texels: f32, s: BakeSettings) -> Result<LightMapFile> {
    if model.parts.iter().any(|p| p.mesh.is_skinned() || !p.morph_positions.is_empty()) {
        bail!("its mesh bends (a skin or blend shapes): use LightProbes");
    }
    if to_world.determinant().abs() < 1e-12 {
        bail!("it is scaled to nothing");
    }
    let at: Vec<Vec<Vec3>> = (model.parts.iter())
        .map(|p| p.mesh.positions.iter().map(|v| to_world.transform_point3((*v).into())).collect())
        .collect();
    let mut sheets = Vec::new();
    let axes = [to_world.x_axis, to_world.y_axis, to_world.z_axis].map(|a| a.truncate().normalize_or_zero());
    for (i, p) in model.parts.iter().enumerate() {
        sheets_of(i, &at[i], &p.mesh.indices, axes, &mut sheets);
    }
    if sheets.is_empty() {
        bail!("its mesh has no triangles");
    }
    let mut texels = texels.min(1e4);
    let size = loop {
        if let Some(size) = pack(&mut sheets, texels) {
            break size;
        }
        texels *= 0.85;
        if texels < 1e-3 {
            bail!("its mesh falls into {} pieces, too many to lay out on one picture: use LightProbes", sheets.len());
        }
    };

    // What each texel shows: the triangle it lies on, or is nearest to, just past its sheet's edge.
    let turn = Mat3::from_mat4(to_world.inverse()).transpose();
    let mut spots: Vec<Option<Spot>> = vec![None; (size[0] * size[1]) as usize];
    for (k, sheet) in sheets.iter().enumerate() {
        let mesh = &model.parts[sheet.part].mesh;
        let triangles = mesh.indices.as_chunks::<3>().0;
        for t in &sheet.triangles {
            let corners = triangles[*t as usize].map(|i| i as usize);
            let p = corners.map(|i| at[sheet.part][i]);
            let on = p.map(|p| sheet.on(p, texels));
            let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            let n =
                corners.map(|i| mesh.normals.get(i).map_or(face, |n| (turn * Vec3::from_array(*n)).normalize_or(face)));
            let lo = on[0].min(on[1]).min(on[2]) - PAD as f32;
            let hi = on[0].max(on[1]).max(on[2]) + PAD as f32;
            for y in lo.y.max(0.0) as u32..(hi.y.ceil() as u32).min(size[1]) {
                for x in lo.x.max(0.0) as u32..(hi.x.ceil() as u32).min(size[0]) {
                    let middle = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let w = nearest(on, middle);
                    let off = (on[0] * w.x + on[1] * w.y + on[2] * w.z).distance(middle);
                    let spot = &mut spots[(y * size[0] + x) as usize];
                    if off > PAD as f32 || spot.is_some_and(|s| s.off <= off) {
                        continue;
                    }
                    let normal = (n[0] * w.x + n[1] * w.y + n[2] * w.z).normalize_or(face);
                    let face = if face.dot(normal) < 0.0 { -face } else { face };
                    // (A hair in from the edge, which may stand in a wall.)
                    let w = w.lerp(Vec3::splat(1.0 / 3.0), 1e-3);
                    let at = p[0] * w.x + p[1] * w.y + p[2] * w.z;
                    *spot = Some(Spot { off, sheet: k as u32, at, normal, face });
                }
            }
        }
    }

    // None: a texel that shows nothing, or stands inside something.
    let mut light: Vec<Option<Vec3>> = vec![None; spots.len()];
    let (rays, bounces) = (s.rays.clamp(16, 1 << 16), s.bounces.clamp(1, 16));
    crate::path::by_rows(&mut light, size[0] as usize, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = y * size[0] as usize + x;
            *out = spots[i].and_then(|s| gather(scene, &s, rays, bounces, i as u32));
        }
    });
    fill(&mut light, &spots, size);
    smooth(&mut light, &spots, size);

    let light = light.iter().map(|l| l.unwrap_or_default().to_array().map(|v| f16(v.max(0.0)))).collect();
    let mut parts: Vec<Sheets> =
        model.parts.iter().map(|p| Sheets { of: sizes(&p.mesh), ..Default::default() }).collect();
    let whole = Vec2::new(size[0] as f32, size[1] as f32);
    for sheet in &sheets {
        let part = &mut parts[sheet.part];
        let triangles = model.parts[sheet.part].mesh.indices.as_chunks::<3>().0;
        let mut here: FxHashMap<u32, u32> = FxHashMap::default();
        for i in sheet.triangles.iter().flat_map(|t| triangles[*t as usize]) {
            let new = *here.entry(i).or_insert_with(|| {
                let on = sheet.on(at[sheet.part][i as usize], texels) / whole;
                part.was.push(i);
                part.at.push(on.to_array().map(|v| (v * 65535.0).round() as u16));
                part.was.len() as u32 - 1
            });
            part.indices.push(new);
        }
    }
    Ok(LightMapFile { size, texels, light, parts })
}

/// The light that arrives at a spot, or `None` if it stands inside something.
fn gather(scene: &Scene, s: &Spot, rays: u32, bounces: u32, seed: u32) -> Option<Vec3> {
    let mut rng = seed.wrapping_mul(2_654_435_761) ^ 0x51ED;
    let (a, b) = s.normal.any_orthonormal_pair();
    let o = s.at + s.face * 2e-3;
    let (mut sum, mut used, mut backs) = (Vec3::ZERO, 0u32, 0u32);
    let start = random(&mut rng);
    for i in 0..rays {
        // Spread as a matt surface gathers: evenly over the disc under the half sphere.
        let u = (i as f32 + random(&mut rng)) / rays as f32;
        let (sin, cos) = (TAU * (start + i as f32 * 0.618_034).fract()).sin_cos();
        let d = (a * cos + b * sin) * u.sqrt() + s.normal * (1.0 - u).max(1e-6).sqrt();
        if d.dot(s.face) <= 0.0 {
            continue;
        }
        let (l, inside) = scene.trace(o, d, bounces, Some(s.normal), &mut rng);
        sum += l + scene.through_portals(o, s.normal, &mut rng);
        used += 1;
        backs += inside as u32;
    }
    (used > 0 && backs * 4 <= used).then(|| sum / used as f32)
}

fn around(i: usize, size: [u32; 2], reach: i32) -> impl Iterator<Item = (usize, i32, i32)> {
    let (w, h) = (size[0] as i32, size[1] as i32);
    let (x, y) = (i as i32 % w, i as i32 / w);
    (-reach..=reach).flat_map(move |dy| (-reach..=reach).map(move |dx| (dx, dy))).filter_map(move |(dx, dy)| {
        let (x, y) = (x + dx, y + dy);
        (x >= 0 && y >= 0 && x < w && y < h).then_some(((y * w + x) as usize, dx, dy))
    })
}

/// What lies under a wall or in the ground is black, and would show at its foot: such texels take after the nearest
/// of their sheet in the open.
fn fill(light: &mut [Option<Vec3>], spots: &[Option<Spot>], size: [u32; 2]) {
    let mut missing: Vec<usize> = (0..light.len()).filter(|i| light[*i].is_none() && spots[*i].is_some()).collect();
    while !missing.is_empty() {
        let mut found = Vec::new();
        missing.retain(|&i| {
            let sheet = spots[i].map(|s| s.sheet);
            let (mut sum, mut n) = (Vec3::ZERO, 0.0);
            for (j, ..) in around(i, size, 1) {
                if let (Some(l), true) = (light[j], spots[j].map(|s| s.sheet) == sheet) {
                    sum += l;
                    n += 1.0;
                }
            }
            if n > 0.0 {
                found.push((i, sum / n));
            }
            n == 0.0
        });
        if found.is_empty() {
            break;
        }
        for (i, l) in found {
            light[i] = Some(l);
        }
    }
}

/// Evens out the grain that a few hundred rays leave, within a sheet and as far as it faces one way.
fn smooth(light: &mut [Option<Vec3>], spots: &[Option<Spot>], size: [u32; 2]) {
    let was = light.to_vec();
    crate::path::by_rows(light, size[0] as usize, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = y * size[0] as usize + x;
            let Some(s) = spots[i] else { continue };
            let (mut sum, mut all) = (Vec3::ZERO, 0.0);
            for (j, dx, dy) in around(i, size, 2) {
                let (Some(l), Some(o)) = (was[j], spots[j]) else { continue };
                if o.sheet == s.sheet {
                    let w = (-(dx * dx + dy * dy) as f32 / 2.5).exp() * o.normal.dot(s.normal).max(0.0).powi(16);
                    sum += l * w;
                    all += w;
                }
            }
            if all > 0.0 {
                *out = Some(sum / all);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::mesh::MeshData;

    fn world(ops: serde_json::Value) -> World {
        let mut w = World::new();
        let ops: Vec<velay_core::Op> = serde_json::from_value(ops).unwrap();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        w
    }

    fn baked(w: &World, name: &str) -> Result<LightMapFile> {
        let (e, map) =
            w.view::<LightMap>().iter().find(|(e, _)| w.name(*e) == Some(name)).map(|(e, m)| (e, m.clone())).unwrap();
        let s = BakeSettings { rays: 128, bounces: 2 };
        Ok(bake_maps(w, None, &[(e, map)], s, &|_| false)?.remove(0))
    }

    #[test]
    fn half_floats_come_back() {
        for v in [0.0, 1.0, 0.1, 3.75, 1e-5, 900.0] {
            assert!((from_f16(f16(v)) - v).abs() <= v * 1e-3 + 1e-7, "{v}: {}", from_f16(f16(v)));
        }
    }

    /// Every triangle has room of its own, as large as it is.
    #[test]
    fn a_ball_is_laid_out_flat_without_overlaps() {
        let m = MeshData::from_primitive(&velay_core::Primitive::Sphere { radius: 1.0 });
        let at: Vec<Vec3> = m.positions.iter().map(|p| (*p).into()).collect();
        let mut sheets = Vec::new();
        sheets_of(0, &at, &m.indices, [Vec3::X, Vec3::Y, Vec3::Z], &mut sheets);
        assert!((6..10).contains(&sheets.len()), "{} sheets", sheets.len());
        let size = pack(&mut sheets, 16.0).unwrap();
        let all: usize = sheets.iter().map(|s| s.triangles.len()).sum();
        assert_eq!(all, m.indices.len() / 3);
        let mut used = vec![0u8; (size[0] * size[1]) as usize];
        for s in &sheets {
            let [w, h] = s.room(16.0);
            for y in s.place[1]..s.place[1] + h {
                for x in s.place[0]..s.place[0] + w {
                    used[(y * size[0] + x) as usize] += 1;
                }
            }
        }
        assert!(used.iter().all(|n| *n <= 1));
        assert!(pack(&mut sheets, 1e12).is_none(), "more texels than can be counted is too many");
    }

    #[test]
    fn the_file_reads_back_and_a_damaged_one_is_refused() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "block", "components": {"Transform": {}, "LightMap": {"texels": 4},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}}}}]));
        let f = baked(&w, "block").unwrap();
        let bytes = f.to_bytes();
        assert_eq!(LightMapFile::from_bytes(&bytes).unwrap(), f);
        for n in [0, 7, 20, 40, bytes.len() - 1] {
            assert!(LightMapFile::from_bytes(&bytes[..n]).is_err());
        }
        // An index past the vertices.
        let mut bad = bytes.clone();
        let indices = 8 + 16 + 16 + 24 * 8;
        bad[indices..indices + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(LightMapFile::from_bytes(&bad).is_err());
        // And a mesh that isn't the one it was baked for.
        let mut other = ModelData::from_mesh(&MeshData::from_primitive(&velay_core::Primitive::Sphere { radius: 1.0 }));
        let why = std::sync::Arc::new(f).lay(&mut other).unwrap_err().to_string();
        assert!(why.contains("light.bake"), "{why}");
    }

    /// Under an even sky of 1 a floor in the open gets 1, and less the nearer it is to a wall.
    #[test]
    fn a_floor_is_dark_at_the_foot_of_a_wall() {
        let w = world(serde_json::json!([
            {"op": "spawn", "components": {"Environment": {"sky_zenith": [1, 1, 1], "sky_horizon": [1, 1, 1], "ground": [1, 1, 1], "ambient_intensity": 1}}},
            {"op": "spawn", "name": "floor", "components": {"Transform": {}, "LightMap": {"texels": 4},
                "MeshRenderer": {"mesh": {"shape": "plane", "size": [8, 8]}}}},
            {"op": "spawn", "components": {"Transform": {"translation": [0, 2, -3]},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 4, 0.5]}, "material": {"base_color": [0, 0, 0, 1]}}}}]));
        let f = baked(&w, "floor").unwrap();
        assert_eq!(f.size, [32 + 1 + 4, 32 + 1 + 4]);
        let mean = |y: u32| (10..26).map(|x| f.at(x, y).x).sum::<f32>() / 16.0;
        // (Which end the wall stands at is the layout's to choose.)
        let ends = [mean(8), mean(28)];
        let (dark, open) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
        assert!(open > 0.85 && dark < open - 0.2, "{ends:?}");
    }

    /// A small window in a dark room: asked by itself it brings the same light with less grain.
    #[test]
    fn a_portal_brings_the_same_light_evenly() {
        let room = |portal: bool| {
            let wall = |at: [f32; 3], size: [f32; 3]| {
                serde_json::json!({"op": "spawn", "components": {"Transform": {"translation": at},
                    "MeshRenderer": {"mesh": {"shape": "cube", "size": size}, "material": {"base_color": [0.5, 0.5, 0.5, 1]}}}})
            };
            let mut ops = vec![
                serde_json::json!({"op": "spawn", "components": {"Environment": {"sky_zenith": [1, 1, 1], "sky_horizon": [1, 1, 1], "ground": [1, 1, 1], "ambient_intensity": 1}}}),
                serde_json::json!({"op": "spawn", "name": "floor", "components": {"Transform": {}, "LightMap": {"texels": 4},
                    "MeshRenderer": {"mesh": {"shape": "plane", "size": [3.9, 3.9]}}}}),
                wall([0.0, 3.1, 0.0], [4.4, 0.2, 4.4]),
                wall([-2.1, 1.5, 0.0], [0.2, 3.0, 4.4]),
                wall([2.1, 1.5, 0.0], [0.2, 3.0, 4.4]),
                wall([0.0, 1.5, -2.1], [4.4, 3.0, 0.2]),
                // The wall with the window: 0.4 m across, 1.3 to 1.7 m up.
                wall([0.0, 0.65, 2.1], [4.4, 1.3, 0.2]),
                wall([0.0, 2.35, 2.1], [4.4, 1.3, 0.2]),
                wall([-1.2, 1.5, 2.1], [2.0, 0.4, 0.2]),
                wall([1.2, 1.5, 2.1], [2.0, 0.4, 0.2]),
            ];
            if portal {
                ops.push(serde_json::json!({"op": "spawn", "components": {
                    "Transform": {"translation": [0, 1.5, 2.1]}, "LightPortal": {"size": [0.4, 0.4]}}}));
            }
            let w = world(ops.into());
            let scene = Scene::new(&w, None, &|_| false).unwrap();
            // The middle of the floor, over and over.
            let s = Spot { off: 0.0, sheet: 0, at: Vec3::new(0.0, 0.0, -0.5), normal: Vec3::Y, face: Vec3::Y };
            let all: Vec<f32> = (0..200).map(|i| gather(&scene, &s, 64, 2, i).unwrap().x).collect();
            let mean = all.iter().sum::<f32>() / 200.0;
            (mean, (all.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 200.0).sqrt())
        };
        let (plain, portal) = (room(false), room(true));
        assert!((plain.0 - portal.0).abs() < plain.0 * 0.12, "{plain:?} {portal:?}");
        assert!(portal.1 < plain.1 * 0.7, "{plain:?} {portal:?}");
    }

    #[test]
    fn what_it_cannot_lie_on_is_told_of() {
        let w = world(serde_json::json!([
            {"op": "spawn", "name": "meadow", "components": {"Transform": {}, "LightMap": {}, "Scatter": {},
                "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}}}}]));
        let why = format!("{:#}", baked(&w, "meadow").unwrap_err());
        assert!(why.contains("meadow") && why.contains("Scatter"), "{why}");
    }
}
