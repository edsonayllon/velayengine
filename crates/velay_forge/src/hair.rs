//! Sculpted hair and beards.
//!
//! Hair is a volume, not a cap: a mass that lies on the skull and thins to nothing at a
//! hairline that frames the face (dipping at the temples, down in front of the ears, around
//! them and low at the nape), carrying locks on top. Locks are built in code as chains of
//! tapered capsules — spiral curls for `curly`, flowing strands for `wavy` and `long`, short
//! combed clumps for `short` — and smooth-unioned so they clump the way hair does. A spatial
//! grid keeps hundreds of locks cheap to evaluate.
//!
//! Hair is UV-mapped around the crown: `v` runs away from the crown whorl, `u` around it, so a
//! texture of long vertical strokes reads as strands growing from the crown and falling.

use crate::face::{Head, beard_region};
use crate::humanoid::HairSpec;
use crate::noise::{fbm3, hash, unit};
use crate::sdf::{Compiled, Field, Kind, MaterialSpec, Node, smin};
use glam::{Quat, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use velay_core::mesh::MeshData;

/// Height of the hairline above the cranium centre, in head units, at azimuth `theta` (0 at
/// the front, ±π at the nape) for a figure of sex `fem` (0..1) and age blend `old` (0..1).
pub fn hairline(theta: f32, fem: f32, old: f32) -> f32 {
    let a = theta.abs().to_degrees();
    let male = 1.0 - fem;
    // (azimuth, height): forehead, the temples' corners, temple, sideburn, over and behind the
    // ear, nape.
    let recess = male * (0.004 + 0.016 * old);
    let pts: [(f32, f32); 12] = [
        (0.0, 0.052 + 0.006 * old * male),
        (22.0, 0.051 + 0.004 * old * male),
        (36.0, 0.047 + recess),
        (48.0, 0.034 + recess * 0.6),
        (60.0, 0.013),
        (70.0, -0.012),
        (79.0, -0.042 * male - 0.016 * fem),
        (86.0, -0.004),
        (96.0, 0.004),
        (112.0, 0.0),
        (128.0, -0.05),
        (180.0, -0.088),
    ];
    for w in pts.windows(2) {
        if a <= w[1].0 {
            let t = (a - w[0].0) / (w[1].0 - w[0].0);
            let t = t * t * (3.0 - 2.0 * t);
            return w[0].1 + (w[1].1 - w[0].1) * t;
        }
    }
    pts[11].1
}

/// How much hair grows at head-unit point `q` (0..1): 1 well inside the hairline, fading over a
/// few millimetres, with a ragged edge so it reads as hair rather than a cut.
pub fn scalp(q: Vec3, fem: f32, old: f32) -> f32 {
    smooth(-0.003, 0.006, above_hairline(q, fem, old))
}

/// Height of head-unit point `q` above the (ragged) hairline.
pub fn above_hairline(q: Vec3, fem: f32, old: f32) -> f32 {
    let theta = q.x.atan2(-q.z);
    let rag = fbm3(q * 180.0, 2, 41) * 0.0018;
    q.y - hairline(theta, fem, old) + rag
}

/// How far the hair mass stands off the skull at `q` (head units): nothing at the hairline,
/// growing over a few centimetres to `thick`, plus volume at the crown.
fn mass_extra(q: Vec3, fem: f32, old: f32, thick: f32, crown: f32) -> f32 {
    let d = above_hairline(q, fem, old);
    let grow = smooth(-0.002, 0.03, d);
    thick * grow + crown * smooth(0.0, 0.09, q.y) * grow
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rnd(i: u32, salt: u32) -> f32 {
    unit(hash(i.wrapping_mul(0x9e37_79b9) ^ salt.wrapping_mul(0x85eb_ca6b)))
}

/// Tapered capsule segments with a uniform grid over them, smooth-unioned.
struct Segments {
    segs: Vec<(Vec3, Vec3, f32, f32)>,
    cell: f32,
    lo: Vec3,
    dims: [usize; 3],
    grid: Vec<Vec<u32>>,
    k: f32,
}

impl Segments {
    fn new(segs: Vec<(Vec3, Vec3, f32, f32)>, cell: f32, k: f32) -> Segments {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for (a, b, ra, rb) in &segs {
            let r = ra.max(*rb) + k;
            lo = lo.min(a.min(*b) - Vec3::splat(r));
            hi = hi.max(a.max(*b) + Vec3::splat(r));
        }
        if segs.is_empty() {
            lo = Vec3::ZERO;
            hi = Vec3::ZERO;
        }
        let ext = ((hi - lo) / cell).ceil().max(Vec3::ONE);
        let dims = [ext.x as usize, ext.y as usize, ext.z as usize];
        let mut grid = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        for (i, (a, b, ra, rb)) in segs.iter().enumerate() {
            let r = ra.max(*rb) + k;
            let l = ((a.min(*b) - Vec3::splat(r) - lo) / cell).floor().max(Vec3::ZERO);
            let h = ((a.max(*b) + Vec3::splat(r) - lo) / cell).floor();
            for z in l.z as usize..=(h.z as usize).min(dims[2] - 1) {
                for y in l.y as usize..=(h.y as usize).min(dims[1] - 1) {
                    for x in l.x as usize..=(h.x as usize).min(dims[0] - 1) {
                        grid[x + dims[0] * (y + dims[1] * z)].push(i as u32);
                    }
                }
            }
        }
        Segments { segs, cell, lo, dims, grid, k }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        (self.lo, self.lo + Vec3::new(self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32) * self.cell)
    }

    /// Distance to the union; far from every segment it returns a safe lower bound (the
    /// distance to the grid cell's edge).
    fn dist(&self, p: Vec3) -> f32 {
        let g = (p - self.lo) / self.cell;
        let far = self.cell;
        if g.min_element() < 0.0
            || g.x >= self.dims[0] as f32
            || g.y >= self.dims[1] as f32
            || g.z >= self.dims[2] as f32
        {
            let (lo, hi) = self.bounds();
            return (lo - p).max(p - hi).max(Vec3::ZERO).length().max(far * 0.05);
        }
        let cell = &self.grid[g.x as usize + self.dims[0] * (g.y as usize + self.dims[1] * g.z as usize)];
        if cell.is_empty() {
            // Nothing within this cell's padded reach: at least the distance to the cell edge.
            let f = g - g.floor();
            let edge = f.min(Vec3::ONE - f).min_element() * self.cell;
            return edge + self.k.max(1e-4);
        }
        // Segments registered elsewhere are at least this far (their padded bounds miss this
        // cell), so the result stays a lower bound away from the local ones.
        let f = g - g.floor();
        let bound = f.min(Vec3::ONE - f).min_element() * self.cell + self.k;
        let mut d = f32::INFINITY;
        for &i in cell {
            let (a, b, ra, rb) = self.segs[i as usize];
            let e = capsule(p, a, b, ra, rb);
            d = if d.is_infinite() { e } else { smin(d, e, self.k).0 };
        }
        d.min(bound)
    }
}

fn capsule(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (p - (a + ab * t)).length() - (ra + (rb - ra) * t)
}

/// A point on the skull's surface (inflated by `lift`) along the direction `dir` from `C`.
fn on_skull(sk: &Compiled, h: &Head, dir: Vec3, lift: f32) -> Vec3 {
    let mut r = 0.0;
    for _ in 0..64 {
        let d = sk.sdf.dist(h.c + dir * r) - lift;
        if d > -1e-5 {
            break;
        }
        r += (-d).max(1e-4);
    }
    h.c + dir * r
}

fn gradient(f: &impl Fn(Vec3) -> f32, p: Vec3, e: f32) -> Vec3 {
    Vec3::new(
        f(p + Vec3::X * e) - f(p - Vec3::X * e),
        f(p + Vec3::Y * e) - f(p - Vec3::Y * e),
        f(p + Vec3::Z * e) - f(p - Vec3::Z * e),
    )
    .normalize_or(Vec3::Y)
}

/// Directions over the sphere (Fibonacci), `n` of them.
fn fib(n: usize) -> impl Iterator<Item = Vec3> {
    let ga = PI * (3.0 - 5f32.sqrt());
    (0..n).map(move |i| {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let r = (1.0 - y * y).sqrt();
        let a = ga * i as f32;
        Vec3::new(r * a.cos(), y, r * a.sin())
    })
}

/// Hair on the scalp as one SDF node, or `None` for `none`/`bald`. `body` is the skin's field,
/// which flowing locks stay clear of.
pub fn hair_node(h: &Head, spec: &HairSpec, body: Arc<Compiled>) -> anyhow::Result<Option<Node>> {
    let style = spec.style.as_str();
    let (fem, old) = (h.fem, h.old);
    let hs = h.hs;
    let (thick, crown) = match style {
        "none" | "bald" => return Ok(None),
        "short" => (0.0065, 0.004),
        "curly" => (0.002, 0.002),
        "wavy" => (0.009, 0.006),
        "long" => (0.0065, 0.0055),
        other => anyhow::bail!("hair.style must be none, short, curly, wavy or long, got {other:?}"),
    };
    // Hair lies on the skin itself (not an idealised skull), so it meets the forehead exactly.
    let sk = body.clone();
    let mut segs: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
    let k = match style {
        "curly" => {
            // Spiral curls packed over the scalp, like a Baroque sculptor's drilled locks.
            // Two layers: curls close on the scalp, and fewer, larger ones on top of them.
            let inner = fib(900).map(|d| (d, 0.0f32));
            let outer = fib(300).map(|d| (d, 1.0f32));
            for (i, (dir, layer)) in inner.chain(outer).enumerate() {
                let i = i as u32 + (layer as u32) * 7919;
                let on = on_skull(&sk, h, dir, 0.0);
                let q = h.local(on);
                if dir.y < -0.75 || scalp(q, fem, old) < 0.2 {
                    continue;
                }
                let tube = (0.0039 + 0.0008 * rnd(i, 3)) * hs;
                // Curls sit on the mass, half proud of it; the outer layer rides on the inner.
                let lift =
                    mass_extra(q, fem, old, thick, crown) * hs + tube * 0.6 + layer * 0.0055 * hs * scalp(q, fem, old);
                let base = on_skull(&sk, h, dir, lift);
                let n = gradient(&|p| sk.sdf.dist(p), base, 1e-3 * hs);
                let t0 = n.any_orthonormal_vector();
                let t0 = Quat::from_axis_angle(n, rnd(i, 1) * TAU) * t0;
                let t1 = n.cross(t0);
                let rad = (0.0062 + 0.0022 * rnd(i, 2)) * hs;
                let turns = 0.85 + 0.4 * rnd(i, 4);
                let steps = 7;
                let mut prev = None;
                for s in 0..=steps {
                    let u = s as f32 / steps as f32;
                    let ang = u * turns * TAU;
                    let rr = rad * (1.0 - 0.55 * u);
                    let p = base + (t0 * ang.cos() + t1 * ang.sin()) * rr + n * (0.0035 * hs * u);
                    let tr = tube * (1.0 - 0.4 * u);
                    if let Some((a, ta)) = prev {
                        segs.push((a, p, ta, tr));
                    }
                    prev = Some((p, tr));
                }
            }
            0.0014 * hs
        }
        "short" => {
            // Short clumps combed back from the brow and down from the crown.
            for (i, dir) in fib(700).enumerate() {
                let q = dir * 0.1;
                if dir.y < -0.75 || scalp(q, fem, old) < 0.3 {
                    continue;
                }
                let i = i as u32;
                let a = on_skull(&sk, h, dir, thick * 0.7 * hs);
                let n = gradient(&|p| sk.sdf.dist(p), a, 1e-3 * hs);
                let flow = (Vec3::new(0.0, -0.35, 1.0) - n * n.dot(Vec3::new(0.0, -0.35, 1.0))).normalize_or(Vec3::Z);
                let b = a + (flow * 0.022 + n * 0.0015) * hs * (0.7 + 0.5 * rnd(i, 5));
                segs.push((a, b, 0.0042 * hs, 0.0018 * hs));
            }
            0.002 * hs
        }
        _ => {
            // Strands from a middle parting, over the skull and down, waving as they fall.
            let long = style == "long";
            let len = if long { 0.46 } else { 0.2 } * hs;
            let wave = if long { 0.012 } else { 0.016 } * hs;
            let body2 = body.clone();
            let skin = |p: Vec3| body2.sdf.dist(p);
            for (i, dir) in fib(if long { 950 } else { 560 }).enumerate() {
                if dir.y < -0.6 || scalp(h.local(on_skull(&sk, h, dir, 0.0)), fem, old) < 0.5 {
                    continue;
                }
                let i = i as u32;
                // Fine at the hairline and full behind it, so the hair rises off the forehead
                // instead of ending there in a thick edge.
                let root = above_hairline(h.local(on_skull(&sk, h, dir, 0.0)), fem, old);
                let r0 = (0.0064 + 0.0026 * rnd(i, 6)) * (0.45 + 0.55 * smooth(0.0, 0.035, root)) * hs;
                let clear = |rr: f32| (thick * 0.5) * hs + rr * 0.8;
                let mut p = on_skull(&sk, h, dir, clear(r0));
                let side = if dir.x.abs() < 0.03 { if rnd(i, 7) < 0.5 { -1.0 } else { 1.0 } } else { dir.x.signum() };
                // Swept back from the parting and behind the ears, so the face stays open.
                let mut d = Vec3::new(side * 0.75, -0.35, 0.55 + 0.4 * dir.z.max(0.0)).normalize();
                let steps = 26;
                let step = len * (0.82 + 0.3 * rnd(i, 8)) / steps as f32;
                let phase = rnd(i, 9) * TAU;
                let mut prev: Option<(Vec3, f32)> = None;
                for s in 0..=steps {
                    let u = s as f32 / steps as f32;
                    let rr = r0 * (1.0 - 0.4 * u);
                    // Keep clear of the head and body.
                    for _ in 0..4 {
                        let ds = sk.sdf.dist(p).min(skin(p));
                        let need = clear(rr);
                        if ds >= need {
                            break;
                        }
                        let g = gradient(&|x: Vec3| sk.sdf.dist(x).min(skin(x)), p, 1e-3 * hs);
                        p += g * (need - ds);
                    }
                    // Keep the face open: nothing falls in front of the cheeks or ears.
                    let ql = h.local(p);
                    if ql.z < -0.012 && ql.y < 0.03 && ql.y > -0.2 {
                        let _ = side;
                        p.z = h.c.z - 0.012 * hs;
                    }
                    // The wave: a lateral offset across the strand.
                    let across = d.cross(Vec3::Y).normalize_or(Vec3::X);
                    let w = across * (wave * (u * 2.0).min(1.0) * (u * 9.0 + phase).sin());
                    if let Some((a, ta)) = prev {
                        segs.push((a, p + w, ta, rr));
                    }
                    prev = Some((p + w, rr));
                    // Fall: gravity takes over once the strand leaves the crown.
                    d = (d * 0.72 + Vec3::NEG_Y * (0.28 + 0.4 * u)).normalize();
                    p += d * step;
                }
            }
            0.0058 * hs
        }
    };
    let locks = Arc::new(Segments::new(segs, 0.02 * hs, k));
    // The mass the locks lie on: the skull inflated, thinning to nothing at the hairline, with
    // more volume at the crown.
    let mass_extra = move |q: Vec3, fem: f32, old: f32| mass_extra(q, fem, old, thick, crown);
    let hc = *h;
    let sk2 = sk.clone();
    let locks2 = locks.clone();
    let (llo, lhi) = locks.bounds();
    let (slo, shi) = sk.sdf.bounds();
    let pad = Vec3::splat(0.03 * hs);
    let lo = llo.min(slo - pad);
    let hi = lhi.max(shi + pad);
    let field = Field::new(lo, hi, 3.5, move |p| {
        let q = hc.local(p);
        let s = scalp(q, hc.fem, hc.old);
        // Below the hairline the mass doesn't exist (it would be a cap); a millimetre's margin.
        let base = sk2.sdf.dist(p) - (mass_extra(q, hc.fem, hc.old) + 0.0012) * hc.hs;
        let gate = (0.35 - s) * 0.02 * hc.hs;
        let mass = base.max(gate) + 0.0012 * hc.hs * fbm3(q * 160.0, 2, 3);
        let d = locks2.dist(p);
        smin(mass, d, 0.003 * hc.hs).0
    });
    Ok(Some(Node { kind: Kind::Field(field), material: None }))
}

/// A beard (`short` or `full`) as an SDF node, or `None`.
pub fn beard_node(h: &Head, spec: &HairSpec, face: Arc<Compiled>) -> anyhow::Result<Option<Node>> {
    let (depth, curls) = match spec.beard.as_str() {
        "none" | "" => return Ok(None),
        "short" => (0.003, false),
        "full" => (0.016, true),
        other => anyhow::bail!("hair.beard must be none, short or full, got {other:?}"),
    };
    let region = Arc::new(Compiled::new(&beard_region(h), MaterialSpec::default())?);
    let hs = h.hs;
    let mut segs = Vec::new();
    if curls {
        for (i, dir) in fib(1600).enumerate() {
            let i = i as u32;
            let p0 = h.c + dir * 0.13 * hs;
            // Project onto the skin, then out to the beard's surface.
            let mut p = p0;
            for _ in 0..24 {
                let d = face.sdf.dist(p);
                p -= gradient(&|x| face.sdf.dist(x), p, 1e-3 * hs) * d;
            }
            if region.sdf.dist(p) > -0.004 * hs {
                continue;
            }
            let ql = h.local(p);
            let lift = depth * (0.55 + 0.6 * smooth(-0.07, -0.14, ql.y)) * hs;
            let n = gradient(&|x| face.sdf.dist(x), p, 1e-3 * hs);
            let a = p + n * lift;
            let down = (Vec3::NEG_Y - n * n.dot(Vec3::NEG_Y)).normalize_or(Vec3::NEG_Y);
            let b = a + down * 0.014 * hs + n * 0.002 * hs;
            let tw = Quat::from_axis_angle(n, (rnd(i, 11) - 0.5) * 1.2);
            segs.push((a, a + tw * (b - a), 0.0042 * hs, 0.002 * hs));
        }
    }
    let locks = Arc::new(Segments::new(segs, 0.02 * hs, 0.0018 * hs));
    let hc = *h;
    let (flo, fhi) = region.sdf.bounds();
    let pad = Vec3::splat(0.04 * hs);
    let field = Field::new(flo - pad, fhi + pad, 1.8, move |p| {
        let q = hc.local(p);
        let rd = region.sdf.dist(p) + crate::face::beard_ragged(q) * hc.hs;
        // Fuller under the chin and along the jaw, thinning to the cheeks' edge.
        let t = depth * smooth(0.0, 0.012 * hc.hs, -rd) * (0.6 + 0.6 * smooth(-0.07, -0.13, q.y)) * hc.hs;
        let shell = face.sdf.dist(p) - t - 0.0008 * hc.hs;
        let band = shell.max(-face.sdf.dist(p) - 0.003 * hc.hs);
        let inside = band.max(rd - 0.001 * hc.hs);
        // A short beard stops at the jaw's underside; a full one hangs below the chin.
        let inside = if curls { inside } else { inside.max((-0.148 - q.y) * hc.hs) };
        let d = inside + 0.0009 * hc.hs * fbm3(q * 300.0, 2, 13);
        if curls { smin(d, locks.dist(p).max(rd - 0.002 * hc.hs), 0.002 * hc.hs).0 } else { d }
    });
    Ok(Some(Node { kind: Kind::Field(field), material: None }))
}

/// How many texture repeats `u` spans once around the crown (the seam period of [`crown_uv`]).
pub fn crown_period(h: &Head, per_m: f32) -> f32 {
    (TAU * 0.1 * h.hs * per_m).round().max(1.0)
}

/// UVs around the crown: `u` is the azimuth around the crown axis (whole repeats), `v` the
/// angle down from the crown, both scaled to about `per_m` repeats per meter.
pub fn crown_uv(h: &Head, p: Vec3, per_m: f32) -> [f32; 2] {
    let axis = Vec3::new(0.0, 1.0, 0.35).normalize();
    let e1 = Vec3::NEG_Z.reject_from(axis).normalize();
    let e2 = axis.cross(e1);
    let d = (p - h.c).normalize_or(axis);
    let phi = d.dot(axis).clamp(-1.0, 1.0).acos();
    let lam = d.dot(e2).atan2(d.dot(e1));
    let r = 0.1 * h.hs;
    let nu = crown_period(h, per_m);
    [0.5 * nu + lam / TAU * nu, phi * r * per_m]
}

/// Applies `uv` to every vertex, duplicating vertices where a triangle wraps across the
/// seam at `u` = multiples of `period`, so nothing stretches across the texture.
pub fn with_seam_uvs(m: &MeshData, period: f32, uv: impl Fn(Vec3) -> [f32; 2]) -> MeshData {
    let base: Vec<[f32; 2]> = m.positions.iter().map(|p| uv(Vec3::from_array(*p))).collect();
    let mut out = m.clone();
    out.uvs = base.clone();
    let mut dup: std::collections::HashMap<(u32, i32), u32> = Default::default();
    for t in 0..m.indices.len() / 3 {
        let tri = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]];
        let us = tri.map(|i| base[i as usize][0]);
        let hi = us.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lo = us.iter().copied().fold(f32::INFINITY, f32::min);
        if hi - lo < period * 0.5 {
            continue;
        }
        for (k, &i) in tri.iter().enumerate() {
            let shift = ((hi - us[k]) / period).round() as i32;
            if shift == 0 {
                continue;
            }
            let ni = *dup.entry((i, shift)).or_insert_with(|| {
                let j = i as usize;
                out.positions.push(m.positions[j]);
                out.normals.push(m.normals[j]);
                out.uvs.push([base[j][0] + shift as f32 * period, base[j][1]]);
                if let Some(x) = m.joints.get(j) {
                    out.joints.push(*x);
                }
                if let Some(x) = m.weights.get(j) {
                    out.weights.push(*x);
                }
                (out.positions.len() - 1) as u32
            });
            out.indices[3 * t + k] = ni;
        }
    }
    out
}

/// The hair texture: long strokes running down `v` in the hair's colours, darker between
/// clumps, with warm lights.
pub fn hair_texture(color: Vec3, seed: u32) -> serde_json::Value {
    let c = color.max(Vec3::splat(0.012));
    let pal: Vec<[f32; 3]> =
        [c * 0.45, c * 0.8, c * 1.15 + Vec3::new(0.01, 0.006, 0.003), c * 1.9 + Vec3::new(0.035, 0.022, 0.01)]
            .iter()
            .map(|v| v.min(Vec3::splat(0.8)).to_array())
            .collect();
    serde_json::json!({"size": 512, "palette": pal, "scale": 6, "contrast": 0.9,
        "strokes": {"angle": 90, "angle_jitter": 7, "length": 0.32, "width": 0.007, "strength": 0.95, "density": 3.0},
        "grime": 0.3, "seed": seed})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup(hair: serde_json::Value) -> (HairSpec, Head, Arc<Compiled>) {
        let p: crate::humanoid::HumanoidParams =
            serde_json::from_value(serde_json::json!({"name": "a", "hair": hair})).unwrap();
        let r = crate::humanoid::Rig::new(&p);
        (p.hair, Head::new(&r), Arc::new(crate::humanoid::skin_field(&r).unwrap()))
    }

    #[test]
    fn hairline_frames_the_face() {
        // High on the forehead, down in front of the ears, low at the nape.
        assert!(hairline(0.0, 0.0, 0.0) > 0.04);
        assert!(hairline(79f32.to_radians(), 0.0, 0.0) < -0.03, "a man's sideburn");
        assert!(hairline(PI, 0.0, 0.0) < -0.08);
        assert!(scalp(Vec3::new(0.0, 0.09, 0.0), 0.0, 0.0) > 0.99);
        assert!(scalp(Vec3::new(0.0, -0.03, -0.09), 0.0, 0.0) < 0.01, "no hair on the face");
    }

    #[test]
    fn curly_hair_has_curls_and_a_short_beard_hugs_the_jaw() {
        let (spec, h, skin) = setup(serde_json::json!({"style": "curly", "beard": "short"}));
        let hair =
            Compiled::new(&hair_node(&h, &spec, skin.clone()).unwrap().unwrap(), MaterialSpec::default()).unwrap();
        // Around the crown, just above the mass, the field changes sign from curl to gap.
        let (mut inside, mut outside) = (0, 0);
        for i in 0..90 {
            let a = i as f32 / 90.0 * TAU;
            let d = hair.sdf.dist(h.p(0.03 * a.cos(), 0.11, 0.01 + 0.03 * a.sin()));
            if d < 0.0 { inside += 1 } else { outside += 1 }
        }
        assert!(inside > 5 && outside > 5, "curls: {inside} in, {outside} out");
        // The beard is a few millimetres proud of the jaw, and never wraps round the nape.
        let beard =
            Compiled::new(&beard_node(&h, &spec, skin.clone()).unwrap().unwrap(), MaterialSpec::default()).unwrap();
        let on_jaw = h.p(0.04, -0.11, -0.06);
        let out = gradient(&|p| skin.sdf.dist(p), on_jaw, 1e-3);
        let surf = on_jaw - out * skin.sdf.dist(on_jaw);
        assert!(beard.sdf.dist(surf + out * 0.001) < 0.0);
        assert!(beard.sdf.dist(surf + out * 0.012) > 0.0, "a short beard is short");
        assert!(beard.sdf.dist(h.p(0.0, -0.1, 0.09)) > 0.0, "no beard on the nape");
    }
}
