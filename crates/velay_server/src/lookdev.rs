//! Lookdev contact sheets: what a human artist turns a model around to see, in one image an agent
//! can judge. A fixed studio rig (warm key, cool fill, rim, neutral sky, a shadow catcher under
//! the asset) and a turntable, so changes between two sheets are changes to the asset:
//!
//! - top row: front, side, back and three-quarter beauty views, with a metric grid on the
//!   orthographic-like views and part names on the front;
//! - bottom row: the front silhouette, then base colour, normal, roughness, occlusion and
//!   curvature of the three-quarter view.
//!
//! The JSON beside it carries the measures (`velay_forge::measure`), so the agent can reason with
//! exact numbers and not only by eye.

use crate::engine::{Engine, image_json, png};
use crate::visual::draw_label;
use anyhow::{Context, Result};
use glam::{Quat, Vec3};
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use velay_core::{Op, World, ops::apply_batch};
use velay_forge::measure::{Measures, measure_glb};
use velay_render::{DebugView, View};

/// A narrow lens: close to orthographic, so the grid reads true, with a little depth left in.
const FOV: f32 = 18.0;
const GAP: u32 = 4;
const BACKDROP: Rgba<u8> = Rgba([24, 24, 28, 255]);

/// The turntable: (label, yaw of the asset in degrees, metric grid drawn). Assets face -Z (the
/// forge's convention) and the camera looks down -Z, so the front view turns the asset half way.
const VIEWS: [(&str, f32, bool); 4] =
    [("FRONT", 180.0, true), ("SIDE", 270.0, true), ("BACK", 0.0, true), ("3/4", 215.0, false)];

/// The channel strips (bottom row after the silhouette).
const CHANNELS: [(&str, DebugView); 5] = [
    ("BASE COLOR", DebugView::BaseColor),
    ("NORMAL", DebugView::Normal),
    ("ROUGHNESS", DebugView::Roughness),
    ("AO", DebugView::Occlusion),
    ("CURVATURE", DebugView::Curvature),
];

/// A measured asset placed on the turntable.
struct Stage {
    center: Vec3,
    size: Vec3,
    floor: f32,
    /// Largest horizontal reach from the turning axis.
    reach: f32,
}

impl Stage {
    fn new(m: &Measures) -> Stage {
        let size = (m.max - m.min).max(Vec3::splat(0.01));
        let center = (m.min + m.max) * 0.5;
        Stage { center, size, floor: m.min.y, reach: (size.x * size.x + size.z * size.z).sqrt() * 0.5 }
    }

    /// The asset's translation that puts its bounds' vertical axis on the turntable's at `yaw`.
    fn offset(&self, yaw: f32) -> Vec3 {
        let c = Quat::from_rotation_y(yaw.to_radians()) * Vec3::new(self.center.x, 0.0, self.center.z);
        Vec3::new(-c.x, 0.0, -c.z)
    }

    /// The camera for a cell of aspect `aspect`, framing the asset at any yaw with a margin.
    fn view(&self, aspect: f32) -> View {
        let t = (FOV.to_radians() * 0.5).tan();
        let half_h = self.size.y * 0.5 * 1.12;
        let half_w = self.reach * 1.08;
        let dist = (half_h / t).max(half_w / (t * aspect)) + self.reach;
        let target = Vec3::new(0.0, self.center.y, 0.0);
        let mut v = View::look_at(target + Vec3::new(0.0, 0.0, dist), target, FOV);
        v.near = (dist - self.reach * 2.0).max(0.01);
        v.far = dist + self.reach * 4.0 + 10.0;
        v
    }

    /// The studio world with the asset at `yaw`.
    fn world(&self, asset: &str, yaw: f32) -> Result<World> {
        let r = self.reach.max(self.size.y * 0.5).max(0.05);
        let c = Vec3::new(0.0, self.center.y, 0.0);
        let point = |name: &str, at: Vec3, color: [f32; 3], lux: f32| {
            let d = (at - c).length();
            json!({"op": "spawn", "name": name, "components": {
                "Transform": {"translation": at.to_array()},
                // `intensity / (d² + 1)` lands on the subject (see the scene shader's falloff).
                "Light": {"kind": "point", "color": color, "intensity": lux * (d * d + 1.0), "range": d * 4.0, "cast_shadows": false}
            }})
        };
        let t = self.offset(yaw);
        let ops = json!([
            {"op": "spawn", "name": "studio", "components": {"Environment": {
                "sky_zenith": [0.30, 0.32, 0.36], "sky_horizon": [0.40, 0.39, 0.38], "ground": [0.18, 0.17, 0.16],
                "ambient_intensity": 0.55, "fog_density": 0.0, "painterly": 0.0, "bloom": 0.0, "vignette": 0.0
            }}},
            // Key: warm, high camera-left, the only shadow caster.
            {"op": "spawn", "name": "key", "components": {
                "Transform": {"rotation": [-40.0, -35.0, 0.0]},
                "Light": {"color": [1.0, 0.9, 0.78], "intensity": 3.0, "cast_shadows": true, "disc": 0.0}
            }},
            point("fill", c + Vec3::new(2.2, 0.3, 1.6) * r * 3.0, [0.62, 0.72, 0.95], 0.45),
            point("rim", c + Vec3::new(-0.8, 0.9, -2.2) * r * 3.0, [1.0, 0.95, 0.88], 1.6),
            {"op": "spawn", "name": "floor", "components": {
                "Transform": {"translation": [0.0, self.floor, 0.0]},
                "MeshRenderer": {"mesh": {"shape": "plane", "size": [r * 20.0, r * 20.0]}, "material": {"shadow_catcher": 0.45}}
            }},
            {"op": "spawn", "name": "asset", "components": {
                "Transform": {"translation": t.to_array(), "rotation": [0.0, yaw, 0.0]},
                "MeshRenderer": {"mesh": {"asset": asset}}
            }},
        ]);
        let ops: Vec<Op> = serde_json::from_value(ops)?;
        let mut w = World::new();
        apply_batch(&mut w, &ops).map_err(|e| anyhow::anyhow!("lookdev stage: {e:#}"))?;
        Ok(w)
    }
}

/// A step for the metric grid that gives at most a dozen lines over `height`.
fn grid_step(height: f32) -> f32 {
    [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
        .into_iter()
        .find(|s| height / s <= 12.0)
        .unwrap_or(250.0)
}

/// Where a world point lands in a `w`×`h` render from `view`.
fn project(view: &View, w: u32, h: u32, p: Vec3) -> Option<(f32, f32)> {
    let c = (view.proj_matrix(w as f32 / h as f32) * view.view_matrix()).project_point3(p);
    (c.z > 0.0 && c.z < 1.0).then_some(((c.x * 0.5 + 0.5) * w as f32, (0.5 - c.y * 0.5) * h as f32))
}

/// Blends a horizontal line of light grey into `img` at row `y`.
fn grid_line(img: &mut RgbaImage, y: u32) {
    if y >= img.height() {
        return;
    }
    for x in 0..img.width() {
        // Dashed, so it never reads as part of the model.
        if (x / 6) % 2 == 1 {
            continue;
        }
        let p = img.get_pixel_mut(x, y);
        for c in p.0.iter_mut().take(3) {
            *c = ((*c as u32 * 3 + 220) / 4) as u8;
        }
    }
}

fn label_scale(h: u32) -> u32 {
    (h / 220).clamp(1, 3)
}

impl Engine {
    /// `forge.preview`: the lookdev sheet and measures of any mesh asset in the project.
    pub(crate) fn forge_preview(&self, p: Value) -> Result<Value> {
        let asset = match (p.get("path").and_then(Value::as_str), p.get("name").and_then(Value::as_str)) {
            (Some(path), _) => path.to_string(),
            (None, Some(name)) => format!("assets/forge/{name}.glb"),
            (None, None) => anyhow::bail!("forge.preview needs \"path\" (a project .glb) or \"name\" (a forge asset)"),
        };
        let (measures, sheet) = self.lookdev(&asset, p.get("width").and_then(Value::as_u64).map(|w| w as u32));
        let measures = measures?;
        let mut out = json!({"path": asset, "measures": measures.to_json()});
        match sheet {
            Ok(img) => out["images"] = json!([image_json(&png(&img)?, json!({"kind": "lookdev"}))]),
            Err(e) => out["preview_error"] = json!(format!("{e:#}")),
        }
        Ok(out)
    }

    /// Adds the lookdev sheet and measures to a forge result (unless `preview: false`). A
    /// missing GPU costs only the picture: the measures are computed on the CPU.
    pub(crate) fn attach_preview(&self, mut result: Value) -> Value {
        let Some(path) = result.get("path").and_then(Value::as_str).filter(|p| p.ends_with(".glb")).map(str::to_string)
        else {
            return result;
        };
        let (measures, sheet) = self.lookdev(&path, None);
        match measures {
            Ok(m) => {
                let mj = m.to_json();
                if let Some(w) = mj.get("warnings").and_then(Value::as_array) {
                    let list = result.as_object_mut().unwrap().entry("warnings").or_insert_with(|| json!([]));
                    if let Some(a) = list.as_array_mut() {
                        a.extend(w.iter().cloned());
                    }
                }
                result["measures"] = mj;
            }
            Err(e) => result["preview_error"] = json!(format!("{e:#}")),
        }
        match sheet.and_then(|img| png(&img)) {
            Ok(bytes) => result["images"] = json!([image_json(&bytes, json!({"kind": "lookdev"}))]),
            Err(e) => {
                result["preview_error"] = json!(format!("{e:#}"));
            }
        }
        result
    }

    /// Measures `asset` and renders its sheet (`width` px wide, default 1200).
    fn lookdev(&self, asset: &str, width: Option<u32>) -> (Result<Measures>, Result<RgbaImage>) {
        let measures = (|| {
            let project = self.project().context("forge.preview reads project assets; open a project first")?;
            let bytes = std::fs::read(project.root.join(asset)).with_context(|| format!("no asset at {asset:?}"))?;
            measure_glb(&bytes).with_context(|| format!("cannot measure {asset:?}"))
        })();
        let sheet = match &measures {
            Ok(m) => self.lookdev_sheet(asset, m, width.unwrap_or(1200).clamp(480, 2400)),
            Err(e) => Err(anyhow::anyhow!("{e:#}")),
        };
        (measures, sheet)
    }

    fn lookdev_sheet(&self, asset: &str, m: &Measures, width: u32) -> Result<RgbaImage> {
        let gpu = self.gpu()?;
        let stage = Stage::new(m);
        // Tall subjects (figures, columns) get portrait cells; everything else landscape.
        let tall = stage.size.y > stage.reach * 2.0 * 1.2;
        let cw = (width - GAP * 5) / 4;
        let ch = if tall { cw * 3 / 2 } else { cw * 3 / 4 };
        let sw = (width - GAP * 7) / 6;
        let sh = sw * ch / cw;
        let big_view = stage.view(cw as f32 / ch as f32);
        let small_view = stage.view(sw as f32 / sh as f32);
        let refresh = vec![asset.to_string()];
        let scale = stage.size.max_element();

        let mut top = Vec::new();
        for (i, (label, yaw, grid)) in VIEWS.iter().enumerate() {
            let world = stage.world(asset, *yaw)?;
            let fresh = if i == 0 { refresh.clone() } else { vec![] };
            let r = gpu.render_channels(world, vec![(big_view, DebugView::Lit)], fresh, scale, cw, ch)?;
            let mut img = r.images.into_iter().next().context("no image")?.0;
            if *grid {
                let step = grid_step(stage.size.y);
                let first = (m.min.y / step).floor() as i32;
                let last = (m.max.y / step).ceil() as i32;
                for k in first..=last {
                    let y = k as f32 * step;
                    if let Some((_, py)) = project(&big_view, cw, ch, Vec3::new(0.0, y, 0.0)) {
                        grid_line(&mut img, py.round() as u32);
                        let text = if step < 0.1 { format!("{y:.2}M") } else { format!("{y:.1}M") };
                        draw_label(&mut img, 2, (py as u32).saturating_sub(9 * label_scale(ch) + 1), &text, 1);
                    }
                }
            }
            if i == 0 {
                // Part names at their centres, biggest parts first, at most ten.
                let mut parts: Vec<_> = m.parts.iter().collect();
                let vol = |p: &&velay_forge::measure::PartMeasure| {
                    let s = p.max - p.min;
                    s.x.max(0.01) * s.y.max(0.01) * s.z.max(0.01)
                };
                parts.sort_by(|a, b| vol(b).total_cmp(&vol(a)));
                let turn = Quat::from_rotation_y(yaw.to_radians());
                let off = stage.offset(*yaw);
                // Labels whose spots overlap stack downward instead of printing over each other.
                let mut placed: Vec<(u32, u32, u32)> = Vec::new();
                for p in parts.into_iter().take(10).filter(|_| m.parts.len() > 1) {
                    let at = turn * ((p.min + p.max) * 0.5) + off;
                    if let Some((x, y)) = project(&big_view, cw, ch, at) {
                        let text = p.name.to_uppercase();
                        let w = text.chars().count() as u32 * 6 + 2;
                        let x = (x as u32).saturating_sub(w / 2);
                        let mut y = y as u32;
                        while placed.iter().any(|&(px, py, pw)| x < px + pw && px < x + w && y < py + 10 && py < y + 10)
                        {
                            y += 10;
                        }
                        placed.push((x, y, w));
                        draw_label(&mut img, x, y, &text, 1);
                    }
                }
                let mut foot = format!("H {:.2}M", m.max.y - m.min.y);
                if let Some(head) = m.head_height() {
                    foot += &format!("  {:.1} HEADS", (m.max.y - m.min.y) / head);
                }
                // Bottom right: the grid's labels own the left edge.
                let s = label_scale(ch).min(2);
                let w = (foot.chars().count() as u32 * 6 + 2) * s;
                draw_label(&mut img, cw.saturating_sub(w + 4), ch.saturating_sub(9 * s + 4), &foot, s);
            }
            draw_label(
                &mut img,
                cw.saturating_sub(label.len() as u32 * 6 * label_scale(ch) + 6),
                4,
                label,
                label_scale(ch),
            );
            top.push(img);
        }

        let mut bottom = Vec::new();
        let front = stage.world(asset, VIEWS[0].1)?;
        let r = gpu.render_channels(front, vec![(small_view, DebugView::Silhouette)], vec![], scale, sw, sh)?;
        bottom.push(("SILHOUETTE", r.images.into_iter().next().context("no image")?.0));
        let three_q = stage.world(asset, VIEWS[3].1)?;
        let views = CHANNELS.iter().map(|(_, d)| (small_view, *d)).collect();
        let r = gpu.render_channels(three_q, views, vec![], scale, sw, sh)?;
        for ((label, _), (img, _)) in CHANNELS.iter().zip(r.images) {
            bottom.push((label, img));
        }

        let height = GAP * 3 + ch + sh;
        let mut sheet = RgbaImage::from_pixel(width, height, BACKDROP);
        for (i, img) in top.iter().enumerate() {
            image::imageops::replace(&mut sheet, img, (GAP + i as u32 * (cw + GAP)) as i64, GAP as i64);
        }
        for (i, (label, img)) in bottom.into_iter().enumerate() {
            let mut img = img;
            draw_label(&mut img, 3, 3, label, label_scale(sh));
            image::imageops::replace(&mut sheet, &img, (GAP + i as u32 * (sw + GAP)) as i64, (GAP * 2 + ch) as i64);
        }
        Ok(sheet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_steps_stay_readable() {
        assert_eq!(grid_step(1.8), 0.25);
        assert_eq!(grid_step(0.3), 0.05);
        assert_eq!(grid_step(30.0), 5.0);
    }
}
