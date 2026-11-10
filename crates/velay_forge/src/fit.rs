//! `forge.fit`: the agent picks the structure, an optimizer does the numbers. Given a
//! `forge.model` request, the user's own reference image (a photo, a drawing, a portrait), the
//! view it shows and the parameters the agent frees, it finds the values whose silhouette best
//! matches the reference.
//!
//! - The reference mask comes from the image's alpha, or from keying out its border colour, or
//!   from the subject being darker or lighter than the background.
//! - Each candidate is built coarsely and rasterized on the CPU from the view.
//! - Both masks are framed by their bounds (same height, centred), so the fit matches
//!   proportions and shape, not where the subject sits in the photo or how far away it was.
//! - The score is 1 − IoU plus the mean distance between the two outlines (as a share of the
//!   frame), minimized by Nelder–Mead over the freed parameters scaled to 0..1. Deterministic:
//!   same request, same answer.

use crate::defs::Library;
use crate::model::{Bake, ModelParams, build};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use glam::{Mat4, Vec2, Vec3};
use serde_json::{Value, json};
use std::path::Path;

/// Mask frame height in pixels (width follows the reference's aspect).
const FRAME: u32 = 160;

/// A binary image, row-major.
#[derive(Clone)]
struct Mask {
    w: u32,
    h: u32,
    px: Vec<bool>,
}

impl Mask {
    fn at(&self, x: u32, y: u32) -> bool {
        self.px[(y * self.w + x) as usize]
    }

    fn bounds(&self) -> Option<(u32, u32, u32, u32)> {
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for y in 0..self.h {
            for x in 0..self.w {
                if self.at(x, y) {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        (x0 != u32::MAX).then_some((x0, y0, x1, y1))
    }

    /// The mask cropped to its bounds and scaled to `FRAME` tall, centred in a `fw`-wide frame.
    fn framed(&self, fw: u32) -> Mask {
        let mut out = Mask { w: fw, h: FRAME, px: vec![false; (fw * FRAME) as usize] };
        let Some((x0, y0, x1, y1)) = self.bounds() else { return out };
        let (bw, bh) = ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32);
        let s = bh / FRAME as f32;
        let cx = (x0 as f32 + x1 as f32 + 1.0) * 0.5;
        for y in 0..FRAME {
            for x in 0..fw {
                let sx = cx + (x as f32 + 0.5 - fw as f32 * 0.5) * s;
                let sy = y0 as f32 + (y as f32 + 0.5) * s;
                if sx >= x0 as f32 && sx < x0 as f32 + bw && sy < y0 as f32 + bh {
                    out.px[(y * fw + x) as usize] = self.at(sx as u32, sy as u32);
                }
            }
        }
        out
    }

    fn outline(&self) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        for y in 0..self.h as i32 {
            for x in 0..self.w as i32 {
                if !self.at(x as u32, y as u32) {
                    continue;
                }
                let edge = [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().any(|(dx, dy)| {
                    let (nx, ny) = (x + dx, y + dy);
                    nx < 0 || ny < 0 || nx >= self.w as i32 || ny >= self.h as i32 || !self.at(nx as u32, ny as u32)
                });
                if edge {
                    out.push((x, y));
                }
            }
        }
        out
    }

    /// Distance (in pixels, 3-4 chamfer) from every pixel to the nearest outline pixel.
    fn distance(&self) -> Vec<f32> {
        let (w, h) = (self.w as i32, self.h as i32);
        let mut d = vec![f32::MAX / 4.0; (w * h) as usize];
        for (x, y) in self.outline() {
            d[(y * w + x) as usize] = 0.0;
        }
        let idx = |x: i32, y: i32| (y * w + x) as usize;
        for y in 0..h {
            for x in 0..w {
                let mut v = d[idx(x, y)];
                for (dx, dy, c) in
                    [(-1, 0, 1.0), (0, -1, 1.0), (-1, -1, std::f32::consts::SQRT_2), (1, -1, std::f32::consts::SQRT_2)]
                {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w {
                        v = v.min(d[idx(nx, ny)] + c);
                    }
                }
                d[idx(x, y)] = v;
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let mut v = d[idx(x, y)];
                for (dx, dy, c) in
                    [(1, 0, 1.0), (0, 1, 1.0), (1, 1, std::f32::consts::SQRT_2), (-1, 1, std::f32::consts::SQRT_2)]
                {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < w && ny < h && nx >= 0 {
                        v = v.min(d[idx(nx, ny)] + c);
                    }
                }
                d[idx(x, y)] = v;
            }
        }
        d
    }
}

/// The reference's mask: its alpha, or its pixels that differ from the border colour, or that
/// are darker / lighter than the border.
fn reference_mask(img: &image::RgbaImage, mode: &str) -> Result<Mask> {
    let (w, h) = img.dimensions();
    let lum = |p: &image::Rgba<u8>| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
    // The border's mean colour stands in for the background.
    let mut border = Vec::new();
    for x in 0..w {
        border.push(*img.get_pixel(x, 0));
        border.push(*img.get_pixel(x, h - 1));
    }
    for y in 0..h {
        border.push(*img.get_pixel(0, y));
        border.push(*img.get_pixel(w - 1, y));
    }
    let n = border.len() as f32;
    let bg: [f32; 3] = std::array::from_fn(|c| border.iter().map(|p| p[c] as f32).sum::<f32>() / n);
    let bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2];
    let px: Vec<bool> = match mode {
        "alpha" => img.pixels().map(|p| p[3] > 127).collect(),
        "dark" => img.pixels().map(|p| lum(p) < bg_lum - 25.0).collect(),
        "light" => img.pixels().map(|p| lum(p) > bg_lum + 25.0).collect(),
        "auto" => {
            if img.pixels().any(|p| p[3] < 128) {
                img.pixels().map(|p| p[3] > 127).collect()
            } else {
                img.pixels().map(|p| (0..3).map(|c| (p[c] as f32 - bg[c]).powi(2)).sum::<f32>().sqrt() > 40.0).collect()
            }
        }
        other => bail!("mask must be \"auto\", \"alpha\", \"dark\" or \"light\", got {other:?}"),
    };
    let m = Mask { w, h, px };
    let covered = m.px.iter().filter(|p| **p).count() as f32 / (w * h) as f32;
    if !(0.005..0.95).contains(&covered) {
        bail!(
            "the reference mask covers {:.1}% of the image; the subject must stand out from its background \
(try mask \"dark\", \"light\" or \"alpha\", or a cleaner photo)",
            covered * 100.0
        );
    }
    Ok(m)
}

/// Where the camera looks from: a named orthographic view, or `{eye, target, fov}` perspective.
fn view_matrix(view: &Value, lo: Vec3, hi: Vec3) -> Result<(Mat4, bool)> {
    let c = (lo + hi) * 0.5;
    let r = (hi - lo).length().max(1e-3);
    Ok(match view {
        Value::String(s) => {
            // Assets face -Z: the front view looks from -Z toward +Z.
            let eye = match s.as_str() {
                "front" => c - Vec3::Z * r * 3.0,
                "back" => c + Vec3::Z * r * 3.0,
                "side" | "right" => c + Vec3::X * r * 3.0,
                "left" => c - Vec3::X * r * 3.0,
                other => bail!("view must be front, back, side, left or {{eye, target, fov}}, got {other:?}"),
            };
            (glam::camera::rh::view::look_at_mat4(eye, c, Vec3::Y), true)
        }
        Value::Object(_) => {
            let v3 = |k: &str| -> Result<Vec3> {
                let a: [f32; 3] = serde_json::from_value(view.get(k).cloned().unwrap_or(Value::Null))
                    .with_context(|| format!("view.{k} is [x, y, z]"))?;
                Ok(Vec3::from_array(a))
            };
            let fov = view.get("fov").and_then(Value::as_f64).unwrap_or(40.0) as f32;
            let proj = glam::camera::rh::proj::directx::perspective(fov.to_radians(), 1.0, 0.01, 1000.0);
            (proj * glam::camera::rh::view::look_at_mat4(v3("eye")?, v3("target")?, Vec3::Y), false)
        }
        _ => bail!("view must be front, back, side, left or {{eye, target, fov}}"),
    })
}

/// The candidate's silhouette from the view, rasterized into a square canvas.
fn silhouette(params: &Value, lib: &Library, view: &Value, root: Option<&Path>) -> Result<Mask> {
    let expanded = lib.expand(params)?;
    let mut mp: ModelParams = serde_json::from_value(expanded).context("bad forge.model params")?;
    // Coarse and plain: the outline is all that counts.
    mp.resolution = mp.resolution.min(56);
    mp.voxel_size = None;
    mp.triangle_budget = None;
    mp.bake = Some(Bake::On(false));
    let asset = build(&mp, root)?;
    let mesh = asset.merged_mesh();
    let (lo, hi) = mesh.bounds();
    let (m, _ortho) = view_matrix(view, lo, hi)?;
    let pts: Vec<Vec2> = mesh
        .positions
        .iter()
        .map(|p| {
            let q = m.project_point3(Vec3::from_array(*p));
            Vec2::new(q.x, -q.y)
        })
        .collect();
    let (mut a, mut b) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for p in &pts {
        a = a.min(*p);
        b = b.max(*p);
    }
    let size = 256u32;
    let span = (b - a).max_element().max(1e-6);
    let to_px = |p: Vec2| (p - a) / span * (size as f32 - 4.0) + Vec2::splat(2.0);
    let mut out = Mask { w: size, h: size, px: vec![false; (size * size) as usize] };
    for t in mesh.indices.as_chunks::<3>().0 {
        let (p0, p1, p2) = (to_px(pts[t[0] as usize]), to_px(pts[t[1] as usize]), to_px(pts[t[2] as usize]));
        let area = (p1 - p0).perp_dot(p2 - p0);
        if area.abs() < 1e-9 {
            continue;
        }
        let lo = p0.min(p1).min(p2).floor().max(Vec2::ZERO);
        let hi = p0.max(p1).max(p2).ceil().min(Vec2::splat(size as f32));
        for y in lo.y as u32..hi.y as u32 {
            for x in lo.x as u32..hi.x as u32 {
                let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w0 = (p1 - c).perp_dot(p2 - c) / area;
                let w1 = (p2 - c).perp_dot(p0 - c) / area;
                if w0 >= 0.0 && w1 >= 0.0 && w0 + w1 <= 1.0 {
                    out.px[(y * size + x) as usize] = true;
                }
            }
        }
    }
    Ok(out)
}

/// 1 − IoU plus the mean outline distance as a share of the frame height.
fn score(cand: &Mask, reference: &Mask, ref_dist: &[f32]) -> f32 {
    let (mut inter, mut union) = (0u32, 0u32);
    for (a, b) in cand.px.iter().zip(&reference.px) {
        inter += (*a && *b) as u32;
        union += (*a || *b) as u32;
    }
    if union == 0 {
        return 2.0;
    }
    let iou = inter as f32 / union as f32;
    let co = cand.outline();
    if co.is_empty() {
        return 2.0;
    }
    let cd = cand.distance();
    let ro = reference.outline();
    let a: f32 =
        co.iter().map(|&(x, y)| ref_dist[(y as u32 * reference.w + x as u32) as usize]).sum::<f32>() / co.len() as f32;
    let b: f32 =
        ro.iter().map(|&(x, y)| cd[(y as u32 * cand.w + x as u32) as usize]).sum::<f32>() / ro.len().max(1) as f32;
    (1.0 - iou) + (a + b) * 0.5 / FRAME as f32
}

/// One freed parameter: a JSON pointer into the request and its range.
struct Free {
    path: String,
    lo: f64,
    hi: f64,
}

fn set(params: &mut Value, path: &str, v: f64) -> Result<()> {
    let slot = params.pointer_mut(path).with_context(|| format!("free path {path:?} is not in params"))?;
    *slot = json!((v * 1e5).round() / 1e5);
    Ok(())
}

/// Nelder–Mead on the unit cube (values clamped to it). Returns the best point and its score.
fn nelder_mead(
    dim: usize,
    start: Vec<f64>,
    max_evals: usize,
    f: &mut dyn FnMut(&[f64]) -> f64,
) -> (Vec<f64>, f64, usize) {
    let clamp = |v: Vec<f64>| v.into_iter().map(|x| x.clamp(0.0, 1.0)).collect::<Vec<_>>();
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(dim + 1);
    let mut evals = 0;
    let mut eval = |p: Vec<f64>, evals: &mut usize| {
        *evals += 1;
        let s = f(&p);
        (p, s)
    };
    simplex.push(eval(clamp(start.clone()), &mut evals));
    for i in 0..dim {
        let mut p = start.clone();
        p[i] = if p[i] > 0.5 { p[i] - 0.25 } else { p[i] + 0.25 };
        simplex.push(eval(clamp(p), &mut evals));
    }
    while evals < max_evals {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best, worst) = (simplex[0].1, simplex[dim].1);
        if (worst - best).abs() < 1e-5 {
            break;
        }
        let centroid: Vec<f64> =
            (0..dim).map(|k| simplex[..dim].iter().map(|p| p.0[k]).sum::<f64>() / dim as f64).collect();
        let along = |t: f64| clamp((0..dim).map(|k| centroid[k] + t * (simplex[dim].0[k] - centroid[k])).collect());
        let r = eval(along(-1.0), &mut evals);
        if r.1 < simplex[0].1 {
            let e = eval(along(-2.0), &mut evals);
            simplex[dim] = if e.1 < r.1 { e } else { r };
        } else if r.1 < simplex[dim - 1].1 {
            simplex[dim] = r;
        } else {
            let c = eval(along(if r.1 < simplex[dim].1 { -0.5 } else { 0.5 }), &mut evals);
            if c.1 < simplex[dim].1.min(r.1) {
                simplex[dim] = c;
            } else {
                // Shrink toward the best.
                let b0 = simplex[0].0.clone();
                for v in simplex.iter_mut().skip(1) {
                    let p: Vec<f64> = (0..dim).map(|k| b0[k] + 0.5 * (v.0[k] - b0[k])).collect();
                    *v = eval(clamp(p), &mut evals);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (p, s) = simplex.swap_remove(0);
    (p, s, evals)
}

/// Draws a framed mask in grey with the reference outline in red over it.
fn panel(cand: &Mask, reference: &Mask) -> image::RgbaImage {
    let mut img = image::RgbaImage::from_fn(cand.w, cand.h, |x, y| {
        if cand.at(x, y) { image::Rgba([150, 140, 125, 255]) } else { image::Rgba([30, 28, 26, 255]) }
    });
    for (x, y) in reference.outline() {
        img.put_pixel(x as u32, y as u32, image::Rgba([230, 60, 40, 255]));
    }
    img
}

/// `forge.fit`.
pub fn fit(params: &Value, root: Option<&Path>) -> Result<Value> {
    let method = params.get("method").and_then(Value::as_str).unwrap_or("forge.model");
    if method != "forge.model" {
        bail!("forge.fit fits forge.model requests (got {method:?})");
    }
    let base = params.get("params").cloned().context("forge.fit needs \"params\": the forge.model request to fit")?;
    let root_dir = root.context("forge.fit reads the reference image from the project; open a project first")?;
    let ref_path = params
        .get("reference")
        .and_then(Value::as_str)
        .context("forge.fit needs \"reference\": a project image path")?;
    let bytes = std::fs::read(root_dir.join(ref_path)).with_context(|| format!("no image at {ref_path:?}"))?;
    let img =
        image::load_from_memory(&bytes).with_context(|| format!("{ref_path:?} is not a readable image"))?.to_rgba8();
    let raw_ref = reference_mask(&img, params.get("mask").and_then(Value::as_str).unwrap_or("auto"))?;
    let (bx0, by0, bx1, by1) = raw_ref.bounds().context("empty reference mask")?;
    let aspect = (bx1 - bx0 + 1) as f32 / (by1 - by0 + 1) as f32;
    let fw = ((FRAME as f32 * aspect * 1.6).ceil() as u32).clamp(FRAME / 2, FRAME * 3);
    let reference = raw_ref.framed(fw);
    let ref_dist = reference.distance();
    let view = params.get("view").cloned().unwrap_or(json!("front"));

    let free: Vec<Free> = params
        .get("free")
        .and_then(Value::as_array)
        .context("forge.fit needs \"free\": [{path, min?, max?}] (JSON pointers into params)")?
        .iter()
        .map(|f| {
            let path = f.get("path").and_then(Value::as_str).context("each free entry needs \"path\"")?.to_string();
            let cur = base
                .pointer(&path)
                .and_then(Value::as_f64)
                .with_context(|| format!("free path {path:?} must point at a number in params"))?;
            let span = cur.abs().max(0.05) * 0.5;
            let lo = f.get("min").and_then(Value::as_f64).unwrap_or(cur - span);
            let hi = f.get("max").and_then(Value::as_f64).unwrap_or(cur + span);
            if hi <= lo {
                bail!("free {path:?}: max must be above min");
            }
            Ok(Free { path, lo, hi })
        })
        .collect::<Result<_>>()?;
    if free.is_empty() || free.len() > 12 {
        bail!("free between 1 and 12 parameters (got {})", free.len());
    }
    let lib = Library::load(root)?.with_request(&base)?;
    let candidate = |u: &[f64]| -> Result<Value> {
        let mut p = base.clone();
        for (f, x) in free.iter().zip(u) {
            set(&mut p, &f.path, f.lo + x * (f.hi - f.lo))?;
        }
        Ok(p)
    };
    let mask_of = |p: &Value| -> Result<Mask> { Ok(silhouette(p, &lib, &view, root)?.framed(fw)) };
    let start: Vec<f64> = free
        .iter()
        .map(|f| {
            ((base.pointer(&f.path).and_then(Value::as_f64).unwrap_or(f.lo) - f.lo) / (f.hi - f.lo)).clamp(0.0, 1.0)
        })
        .collect();
    let before = mask_of(&base)?;
    let before_score = score(&before, &reference, &ref_dist);
    let iterations = params.get("iterations").and_then(Value::as_u64).unwrap_or(120).clamp(10, 600) as usize;
    let mut failure: Option<String> = None;
    let mut objective = |u: &[f64]| -> f64 {
        match candidate(u).and_then(|p| mask_of(&p)) {
            Ok(m) => score(&m, &reference, &ref_dist) as f64,
            Err(e) => {
                failure.get_or_insert_with(|| format!("{e:#}"));
                10.0
            }
        }
    };
    let (best, best_score, evals) = nelder_mead(free.len(), start, iterations, &mut objective);
    let fitted = candidate(&best)?;
    let after = mask_of(&fitted)?;

    // before | after | reference, each with the reference outline over it.
    let gap = 6;
    let mut sheet = image::RgbaImage::from_pixel(fw * 3 + gap * 4, FRAME + gap * 2, image::Rgba([16, 16, 18, 255]));
    let reference_panel = image::RgbaImage::from_fn(fw, FRAME, |x, y| {
        if reference.at(x, y) { image::Rgba([120, 150, 170, 255]) } else { image::Rgba([30, 28, 26, 255]) }
    });
    for (i, p) in [panel(&before, &reference), panel(&after, &reference), reference_panel].iter().enumerate() {
        image::imageops::replace(&mut sheet, p, (gap + i as u32 * (fw + gap)) as i64, gap as i64);
    }
    // Doubled, crisp: the masks are coarse and a person reads them too.
    let sheet =
        image::imageops::resize(&sheet, sheet.width() * 2, sheet.height() * 2, image::imageops::FilterType::Nearest);
    let png = crate::bake::png(&sheet);

    let values: Vec<Value> = free
        .iter()
        .zip(&best)
        .map(|(f, x)| {
            let v = ((f.lo + x * (f.hi - f.lo)) * 1e5).round() / 1e5;
            let was = base.pointer(&f.path).cloned().unwrap_or(Value::Null);
            json!({"path": f.path, "value": v, "was": was, "min": f.lo, "max": f.hi, "at_limit": *x < 0.01 || *x > 0.99})
        })
        .collect();
    let r3 = |v: f32| (v as f64 * 1000.0).round() / 1000.0;
    let mut out = json!({
        "params": fitted,
        "values": values,
        "score": {"before": r3(before_score), "after": r3(best_score as f32), "note": "1 - IoU + outline distance; 0 is a perfect match"},
        "evaluations": evals,
        "images": [{"png_base64": base64::engine::general_purpose::STANDARD.encode(png), "kind": "fit",
            "note": "before | after | reference; the reference outline in red"}],
    });
    if let Some(e) = failure {
        out["warnings"] = json!([format!("some candidates failed to build and were skipped: {e}")]);
    }
    if values.iter().any(|v| v["at_limit"] == true) {
        let w = out.as_object_mut().unwrap().entry("warnings").or_insert_with(|| json!([]));
        w.as_array_mut()
            .unwrap()
            .push(json!("a fitted value sits at the edge of its range; widen min/max and fit again"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reference drawn from known proportions is fitted back from a wrong start.
    #[test]
    fn fits_a_capsule_to_its_own_silhouette() {
        let root = std::env::temp_dir().join(format!("velay_fit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("refs")).unwrap();
        // The reference: a dark upright ellipse 1 wide, 3 tall on a light background.
        let img = image::RgbaImage::from_fn(300, 400, |x, y| {
            let (u, v) = ((x as f32 - 150.0) / 45.0, (y as f32 - 200.0) / 135.0);
            if u * u + v * v < 1.0 { image::Rgba([40, 30, 25, 255]) } else { image::Rgba([235, 230, 220, 255]) }
        });
        img.save(root.join("refs/egg.png")).unwrap();
        let req = json!({
            "params": {"name": "egg", "resolution": 40, "sdf": {"type": "ellipsoid", "radii": [0.5, 0.5, 0.5]}},
            "reference": "refs/egg.png",
            "view": "front",
            "free": [{"path": "/sdf/radii/1", "min": 0.2, "max": 3.0}],
            "iterations": 60
        });
        let r = fit(&req, Some(&root)).unwrap();
        let ry = r["values"][0]["value"].as_f64().unwrap();
        // Width 0.5*2 = 1 against a 1:3 reference: the height radius comes out near 1.5.
        assert!((ry - 1.5).abs() < 0.15, "fitted {ry}: {r}");
        assert!(r["score"]["after"].as_f64().unwrap() < r["score"]["before"].as_f64().unwrap());
        assert_eq!(r["params"]["sdf"]["radii"][1].as_f64().unwrap(), ry);
        // Deterministic.
        let again = fit(&req, Some(&root)).unwrap();
        assert_eq!(again["values"], r["values"]);
        let _ = std::fs::remove_dir_all(root);
    }
}
