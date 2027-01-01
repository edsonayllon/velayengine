//! `view.inspect`: what is on screen, as facts instead of a picture (plan: AI-first verification,
//! move 1). For entities: how many pixels show, how much is hidden and by what, whether it's off
//! screen, and which UI covers it. For pixels: the entity, world point and triangle under them.
//! For UI: every geometric layout problem (`velay_ui::check`) plus text contrast measured on the
//! rendered frame. An image comes back only when asked for, cropped to the question.

use crate::engine::{CameraSpec, Engine, Target, image_json, png};
use crate::stats::round3;
use anyhow::{Context, Result, bail};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use velay_core::{EntityId, EntityRef, UiText, World};
use velay_render::{IdBuffer, View};
use velay_ui::{CheckOptions, Fonts, Layout};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    #[serde(default)]
    branch: Option<String>,
    #[serde(default)]
    session: Option<String>,
    #[serde(default)]
    camera: Option<CameraSpec>,
    #[serde(default = "w")]
    width: u32,
    #[serde(default = "h")]
    height: u32,
    #[serde(default)]
    entities: Vec<EntityRef>,
    #[serde(default)]
    points: Vec<[f32; 2]>,
    #[serde(default = "yes")]
    ui: bool,
    #[serde(default)]
    min_glyph_px: Option<f32>,
    #[serde(default)]
    min_contrast: Option<f32>,
    /// `"full"` or `"crop"` (to the requested entities); default none.
    #[serde(default)]
    image: Option<String>,
}

fn w() -> u32 {
    1280
}
fn h() -> u32 {
    720
}
fn yes() -> bool {
    true
}

/// Lays out a world's UI the way the renderer will, without a GPU.
pub(crate) fn layout_for(world: &World, root: Option<&std::path::Path>, width: f32, height: f32) -> Layout {
    let mut fonts = Fonts::new(root.map(|r| r.to_path_buf()));
    velay_ui::layout_world(world, &mut fonts, width, height, &mut |path| {
        image::image_dimensions(match root {
            Some(r) => r.join(path),
            None => path.into(),
        })
        .ok()
    })
}

/// sRGB (0..1) to relative luminance, as WCAG defines it.
fn luminance(c: [f32; 3]) -> f32 {
    let l = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    0.2126 * l(c[0]) + 0.7152 * l(c[1]) + 0.0722 * l(c[2])
}

fn contrast(a: f32, b: f32) -> f32 {
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// The contrast ratio of a text element against what is drawn behind it in `img`. The glyphs are
/// in the image too, so the background is read from the far end of the rect's luminance range
/// (the 20th percentile under light text, the 80th under dark).
fn text_contrast(img: &image::RgbaImage, rect: [f32; 4], color: [f32; 4], opacity: f32) -> Option<f32> {
    let (iw, ih) = img.dimensions();
    let x0 = rect[0].max(0.0) as u32;
    let y0 = rect[1].max(0.0) as u32;
    let x1 = ((rect[0] + rect[2]).max(0.0) as u32).min(iw);
    let y1 = ((rect[1] + rect[3]).max(0.0) as u32).min(ih);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let mut lums: Vec<f32> = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y).0;
            lums.push(luminance([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]));
        }
    }
    lums.sort_by(|a, b| a.total_cmp(b));
    let text = luminance([color[0], color[1], color[2]]);
    let median = lums[lums.len() / 2];
    let q = if text > median { 0.2 } else { 0.8 };
    let bg = lums[((lums.len() - 1) as f32 * q) as usize];
    let a = (color[3] * opacity).clamp(0.0, 1.0);
    Some(contrast(text * a + bg * (1.0 - a), bg))
}

fn r1(v: f32) -> f64 {
    (v as f64 * 10.0).round() / 10.0
}

impl Engine {
    pub(crate) fn inspect(&self, p: Value) -> Result<Value> {
        let t0 = std::time::Instant::now();
        let params: Params = serde_json::from_value(p).context(
            "view.inspect params: {camera?, width?, height?, entities?: [name|id], points?: [[x, y]], ui?, min_glyph_px?, min_contrast?, image?: 'full'|'crop', branch?, session?}",
        )?;
        let (width, height) = (params.width.clamp(16, 4096), params.height.clamp(16, 4096));
        let t = Target { branch: params.branch.clone(), session: params.session.clone() };
        let specs: Vec<CameraSpec> = params.camera.iter().cloned().collect();
        let world = self.scene(&t, &specs)?;
        let ids: Vec<EntityId> = params.entities.iter().map(|r| world.resolve(r)).collect::<Result<_, _>>()?;
        let view: View = Engine::views(&world, &specs)?.remove(0);
        let root = self.project.as_ref().map(|p| p.root.clone());
        let layout = layout_for(&world, root.as_deref(), width as f32, height as f32);
        // Sprites as they land on screen, in draw order (the last is on top).
        let aspect = width as f32 / height as f32;
        let sprites = velay_ui::sprite_quads(
            &world,
            view.proj_matrix(aspect) * view.view_matrix(),
            width as f32,
            height as f32,
            &mut |path| {
                image::image_dimensions(match &root {
                    Some(r) => r.join(path),
                    None => path.into(),
                })
                .ok()
            },
        );
        let is_sprite = |e: EntityId| world.has::<velay_core::Sprite>(e);
        let mesh_ids: Vec<EntityId> =
            ids.iter().copied().filter(|e| layout.get(*e).is_none() && !is_sprite(*e)).collect();
        let solo: Vec<Vec<EntityId>> = mesh_ids.iter().map(|e| vec![*e]).collect();
        let rendered = self.gpu()?.inspect(world.clone(), view, solo, width, height)?;
        let img = &rendered.images[0].0;
        let (full, solos) = rendered.ids.context("the GPU thread returned no ID buffer")?;

        let name = |e: EntityId| world.name(e).map(String::from);
        let coverage = full.coverage();
        let mut entities = Vec::new();
        let mut crop: Option<[u32; 4]> = None;
        let mut grow = |b: [u32; 4]| {
            crop = Some(match crop {
                None => b,
                Some(c) => [c[0].min(b[0]), c[1].min(b[1]), c[2].max(b[2]), c[3].max(b[3])],
            })
        };
        for (i, &e) in mesh_ids.iter().enumerate() {
            entities.push(self.entity_report(&world, &view, e, &full, &solos[i], &coverage, &layout, width, height));
            if let Some(s) = solos[i].coverage().get(&e) {
                grow(s.bbox);
            }
        }
        for &e in ids.iter().filter(|e| layout.get(**e).is_none() && is_sprite(**e)) {
            // A sprite that isn't among those drawn is hidden, clear, or outside the camera's depth.
            let Some(q) = sprites.iter().find(|q| q.entity == e) else {
                entities.push(json!({"entity": e, "name": name(e), "sprite": true, "state": "not_drawn"}));
                continue;
            };
            // Its box on screen (of the turned picture), and how much of that the screen shows.
            let (s, c) = q.angle.sin_cos();
            let (hw, hh) = (q.size[0] * 0.5, q.size[1] * 0.5);
            let (ex, ey) = ((hw * c).abs() + (hh * s).abs(), (hw * s).abs() + (hh * c).abs());
            let bbox = [q.centre[0] - ex, q.centre[1] - ey, ex * 2.0, ey * 2.0];
            let shown = velay_ui::intersect(bbox, [0.0, 0.0, width as f32, height as f32]);
            let fraction = shown.map(|s| s[2] * s[3]).unwrap_or(0.0) / (bbox[2] * bbox[3]).max(1e-6);
            let state = if shown.is_none() {
                "off_screen"
            } else if fraction < 0.999 {
                "partly_off_screen"
            } else {
                "on_screen"
            };
            // Sprites drawn after it whose boxes reach its middle are over it there.
            let after = sprites.iter().skip_while(|o| o.entity != e).skip(1);
            let over: Vec<Value> = after
                .filter(|o| o.contains(q.centre[0], q.centre[1]))
                .map(|o| json!({"entity": o.entity, "name": name(o.entity)}))
                .collect();
            let mut r = json!({
                "entity": e, "name": name(e), "sprite": true, "state": state,
                "center_px": q.centre.map(r1), "size_px": q.size.map(r1), "turn_deg": r1(q.angle.to_degrees()),
                "bbox": bbox.map(r1), "shown_fraction": r1(fraction * 10.0) / 10.0, "layer": q.layer,
            });
            if !over.is_empty() {
                r["covered_at_center_by"] = json!(over);
            }
            if let Some(b) = shown {
                grow([b[0] as u32, b[1] as u32, (b[0] + b[2]) as u32, (b[1] + b[3]) as u32]);
            }
            entities.push(r);
        }
        for &e in ids.iter().filter(|e| layout.get(**e).is_some()) {
            let el = layout.get(e).unwrap();
            let rect = el.text_rect.unwrap_or(el.rect);
            let shown = match el.clip {
                Some(c) => velay_ui::intersect(rect, c),
                None => Some(rect),
            }
            .and_then(|r| velay_ui::intersect(r, [0.0, 0.0, width as f32, height as f32]));
            let area = rect[2] * rect[3];
            let mut r = json!({
                "entity": e, "name": name(e), "ui": true,
                "rect": el.rect.map(r1), "visible": el.visible && el.opacity > 0.0,
                "opacity": r1(el.opacity),
                "shown_fraction": if area > 0.0 { r1(shown.map(|s| s[2] * s[3]).unwrap_or(0.0) / area * 10.0) / 10.0 } else { 0.0 },
            });
            if let Some(tr) = el.text_rect {
                r["text_rect"] = json!(tr.map(r1));
            }
            if let Some(b) = &el.text {
                r["glyph_px"] = json!(r1(b.px));
                r["lines"] = json!(b.lines.len());
            }
            if let Some(c) = el.scroll_content {
                r["scroll_content"] = json!(c.map(r1));
                r["scrolls"] = json!(velay_ui::scroll_limit(el, layout.unit) != [0.0, 0.0]);
            }
            if let (Some(tr), Some(t)) = (el.text_rect, world.get::<UiText>(e))
                && let Some(c) = text_contrast(img, tr, t.color, el.opacity)
            {
                r["contrast"] = json!(r1(c));
            }
            let b = [
                rect[0].max(0.0) as u32,
                rect[1].max(0.0) as u32,
                (rect[0] + rect[2]).max(0.0) as u32,
                (rect[1] + rect[3]).max(0.0) as u32,
            ];
            grow(b);
            entities.push(r);
        }

        let points: Vec<Value> = params
            .points
            .iter()
            .map(|&[x, y]| {
                let (px, py) = (x.max(0.0) as u32, y.max(0.0) as u32);
                let mut r = json!({"pos": [x, y]});
                if let Some(ui) = layout.hit(x, y) {
                    r["ui"] = json!({"entity": ui, "name": name(ui)});
                }
                // The topmost sprite there: sprites are drawn over the meshes reported below.
                if let Some(q) = sprites.iter().rev().find(|q| q.contains(x, y)) {
                    r["sprite"] = json!({"entity": q.entity, "name": name(q.entity), "layer": q.layer});
                }
                match full.id_at(px, py) {
                    Some(e) => {
                        r["entity"] = json!(e);
                        r["name"] = json!(name(e));
                        r["point"] = json!(full.position_at(px, py).map(|v| v.to_array().map(r3)));
                        r["depth"] = json!(full.depth_at(px, py).map(r3));
                        if let Some(tri) = full.primitive_at(px, py) {
                            r["triangle"] = json!(tri);
                        }
                    }
                    None => r["entity"] = Value::Null,
                }
                r
            })
            .collect();

        let mut issues: Vec<Value> = Vec::new();
        let mut ui_summary = Value::Null;
        if params.ui && !layout.elements.is_empty() {
            let opts = CheckOptions { min_glyph_px: params.min_glyph_px.unwrap_or(9.0) };
            for i in velay_ui::check(&world, &layout, &opts) {
                issues.push(serde_json::to_value(i)?);
            }
            let min_contrast = params.min_contrast.unwrap_or(3.0);
            let texts = world.view::<UiText>();
            for el in layout.elements.iter().filter(|el| el.drawn()) {
                if let (Some(tr), Some(t)) = (el.text_rect, texts.get(el.entity))
                    && t.visible
                    && let Some(c) = text_contrast(img, tr, t.color, el.opacity)
                    && c < min_contrast
                {
                    issues.push(json!({"kind": "low_contrast", "entity": el.entity, "name": name(el.entity),
                        "detail": format!("contrast {:.1}:1 (minimum {min_contrast}:1)", c)}));
                }
            }
            ui_summary = json!({"elements": layout.elements.len(), "drawn": layout.elements.iter().filter(|e| e.drawn()).count()});
        }

        let mut out = json!({
            "target": t.label(), "width": width, "height": height,
            "camera": if view.is_ortho() {
                json!({"eye": view.eye.to_array().map(r3), "ortho_height": view.ortho_height})
            } else {
                json!({"eye": view.eye.to_array().map(r3), "fov": view.fov_y_deg})
            },
            "entities": entities, "points": points, "ui": ui_summary,
            "issues": issues, "ms": round3(t0.elapsed().as_secs_f64() * 1000.0),
        });
        match params.image.as_deref() {
            None => {}
            Some("full") => out["images"] = json!([image_json(&png(img)?, json!({"kind": "full"}))]),
            Some("crop") => {
                let Some(c) = crop else { bail!("image: 'crop' needs entities that are on screen") };
                let pad = 16;
                let (x0, y0) = (c[0].saturating_sub(pad), c[1].saturating_sub(pad));
                let (x1, y1) = ((c[2] + pad).min(width - 1), (c[3] + pad).min(height - 1));
                let cut = image::imageops::crop_imm(img, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image();
                out["images"] = json!([image_json(&png(&cut)?, json!({"kind": "crop", "origin": [x0, y0]}))]);
            }
            Some(other) => bail!("image must be 'full' or 'crop' (got {other:?})"),
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn entity_report(
        &self,
        world: &World,
        view: &View,
        e: EntityId,
        full: &IdBuffer,
        solo: &IdBuffer,
        coverage: &BTreeMap<EntityId, velay_render::PixelStats>,
        layout: &Layout,
        width: u32,
        height: u32,
    ) -> Value {
        let name = |e: EntityId| world.name(e).map(String::from);
        let visible = coverage.get(&e).map(|s| s.pixels).unwrap_or(0);
        let solo_cov = solo.coverage();
        let alone = solo_cov.get(&e).map(|s| s.pixels).unwrap_or(0);
        let origin = velay_core::global_transforms(world).get(&e).map(|m| m.w_axis.truncate()).unwrap_or(Vec3::ZERO);
        let projected = view.project(width, height, origin);
        let state = if alone == 0 {
            match projected {
                None => "behind_camera",
                Some(p) if p.x < 0.0 || p.y < 0.0 || p.x >= width as f32 || p.y >= height as f32 => "off_screen",
                Some(_) => "not_drawn",
            }
        } else {
            let b = solo_cov[&e].bbox;
            if b[0] == 0 || b[1] == 0 || b[2] + 1 >= width || b[3] + 1 >= height {
                "partly_off_screen"
            } else {
                "on_screen"
            }
        };
        // What hides it: wherever it would show alone but something else shows in the full frame.
        let mut by: BTreeMap<EntityId, u32> = BTreeMap::new();
        let mut ui_over: BTreeMap<EntityId, u32> = BTreeMap::new();
        let drawn_ui: Vec<(EntityId, [f32; 4], Option<[f32; 4]>)> = layout
            .elements
            .iter()
            .filter(|el| el.drawn() && ui_shows(world, el.entity))
            .map(|el| (el.entity, el.rect, el.clip))
            .collect();
        for y in 0..solo.height {
            for x in 0..solo.width {
                let i = (y * solo.width + x) as usize;
                if solo.ids[i] as u64 != e.0 & 0xffff_ffff {
                    continue;
                }
                let f = full.ids[i];
                if f != 0 && f as u64 != e.0 & 0xffff_ffff {
                    *by.entry(EntityId(f as u64)).or_default() += 1;
                }
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                for (u, r, clip) in &drawn_ui {
                    if velay_ui::contains(*r, fx, fy) && clip.is_none_or(|c| velay_ui::contains(c, fx, fy)) {
                        *ui_over.entry(*u).or_default() += 1;
                    }
                }
            }
        }
        let mut occluders: Vec<(EntityId, u32)> = by.into_iter().collect();
        occluders.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut r = json!({
            "entity": e, "name": name(e), "state": state,
            "pixels": visible, "pixels_alone": alone,
            "occluded_fraction": if alone > 0 { r3(1.0 - visible as f32 / alone as f32) } else { 0.0 },
            "distance": r3((origin - view.eye).length()),
        });
        if let Some(s) = coverage.get(&e) {
            r["bbox"] = json!(s.bbox);
        }
        if let Some(p) = projected {
            r["origin_px"] = json!([r1(p.x), r1(p.y)]);
        }
        if !occluders.is_empty() {
            r["occluded_by"] = json!(
                occluders
                    .iter()
                    .take(5)
                    .map(|(o, n)| json!({"entity": o, "name": name(*o), "pixels": n}))
                    .collect::<Vec<_>>()
            );
        }
        if !ui_over.is_empty() {
            r["ui_over"] = json!(
                ui_over.iter().map(|(u, n)| json!({"entity": u, "name": name(*u), "pixels": n})).collect::<Vec<_>>()
            );
        }
        r
    }
}

/// Whether a UI element paints anything (a transparent layout panel covers nothing).
fn ui_shows(world: &World, e: EntityId) -> bool {
    world.has::<UiText>(e)
        || world.has::<velay_core::UiImage>(e)
        || world
            .get::<velay_core::UiPanel>(e)
            .is_some_and(|p| p.color[3] > 0.01 || (p.border_width > 0.0 && p.border_color[3] > 0.01))
}

fn r3(v: f32) -> f64 {
    (v as f64 * 1000.0).round() / 1000.0
}
