//! Numbers an agent can reason with exactly, for any `.glb` (forged or imported): bounds per part
//! in the pose the renderer draws, height (in head units for figures), triangle counts and texel
//! density per material, plus lint warnings about what would look wrong.
//!
//! Geometry is placed as the renderer places it: static primitives by their node transforms,
//! skinned ones by their skeleton's rest pose (`joint global × inverse bind`).

use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The texel density assets aim for (px/m): sharp at a few metres, cheap enough for Quest.
pub const TARGET_TEXEL_DENSITY: f32 = 512.0;

/// One part of the measured asset, in drawn space.
#[derive(Clone, Debug)]
pub struct PartMeasure {
    /// The forge part name (`extras.part`), else the material name, else `part<i>`.
    pub name: String,
    pub material: String,
    pub min: Vec3,
    pub max: Vec3,
    pub triangles: usize,
}

/// Everything [`measure_glb`] found, before it is written as JSON.
#[derive(Clone, Debug, Default)]
pub struct Measures {
    pub parts: Vec<PartMeasure>,
    pub min: Vec3,
    pub max: Vec3,
    pub triangles: usize,
    /// Per material: (name, base colour texture size, px/m).
    pub texel_density: Vec<(String, (u32, u32), f32)>,
    pub warnings: Vec<String>,
}

impl Measures {
    /// Height of the `head` part, when the asset has one (forged humanoids do).
    pub fn head_height(&self) -> Option<f32> {
        self.parts.iter().find(|p| p.name == "head").map(|p| p.max.y - p.min.y).filter(|h| *h > 1e-4)
    }

    pub fn to_json(&self) -> Value {
        // Millimetres are plenty; rounding in f64 keeps the JSON free of float noise.
        let r = |v: f32| (v as f64 * 1000.0).round() / 1000.0;
        let v3 = |v: Vec3| [r(v.x), r(v.y), r(v.z)];
        let height = self.max.y - self.min.y;
        let mut out = json!({
            "height": r(height),
            "bounds": {"min": v3(self.min), "max": v3(self.max), "size": v3(self.max - self.min)},
            "triangles": self.triangles,
            "parts": self.parts.iter().map(|p| json!({
                "name": p.name,
                "material": p.material,
                "bounds": {"min": v3(p.min), "max": v3(p.max), "size": v3(p.max - p.min)},
                "triangles": p.triangles,
            })).collect::<Vec<_>>(),
            "texel_density": self.texel_density.iter().map(|(m, (w, h), d)| json!({
                "material": m, "texture": [w, h], "px_per_m": r(*d), "target": TARGET_TEXEL_DENSITY,
            })).collect::<Vec<_>>(),
        });
        if let Some(head) = self.head_height() {
            out["head_height"] = json!(r(head));
            out["height_in_heads"] = json!((height as f64 / head as f64 * 100.0).round() / 100.0);
        }
        if !self.warnings.is_empty() {
            out["warnings"] = json!(self.warnings);
        }
        out
    }
}

/// Measures a `.glb`/`.gltf` held in memory (external buffers are not resolved).
pub fn measure_glb(bytes: &[u8]) -> Result<Measures> {
    let bytes = velay_assets::normalize_gltf(bytes);
    let g = gltf::Gltf::from_slice(&bytes).context("not a glTF file")?;
    let blob = g.blob.clone().unwrap_or_default();
    let buffers =
        |b: gltf::Buffer| if matches!(b.source(), gltf::buffer::Source::Bin) { Some(&blob[..]) } else { None };

    // Global node matrices of the drawn scene.
    let n_nodes = g.nodes().len();
    let mut global = vec![Mat4::IDENTITY; n_nodes];
    let mut drawn = vec![false; n_nodes];
    let roots: Vec<gltf::Node> = match g.default_scene().or_else(|| g.scenes().next()) {
        Some(s) => s.nodes().collect(),
        None => g.nodes().collect(),
    };
    let mut stack: Vec<(gltf::Node, Mat4)> = roots.into_iter().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut order = Vec::new();
    while let Some((n, pm)) = stack.pop() {
        if drawn[n.index()] {
            continue;
        }
        let m = pm * Mat4::from_cols_array_2d(&n.transform().matrix());
        global[n.index()] = m;
        drawn[n.index()] = true;
        order.push(n.index());
        for c in n.children() {
            stack.push((c, m));
        }
    }
    order.sort_unstable();

    // Base colour texture sizes, read from the image headers only.
    let image_size = |img: gltf::image::Image| -> Option<(u32, u32)> {
        let data = match img.source() {
            gltf::image::Source::View { view, .. } => blob.get(view.offset()..view.offset() + view.length())?,
            gltf::image::Source::Uri { .. } => return None,
        };
        image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format().ok()?.into_dimensions().ok()
    };

    let mut out =
        Measures { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY), ..Default::default() };
    // Per material: (texture size, surface area m², UV area).
    // Keyed by (material index, name): two materials may share a name (two bakes of one
    // preset) but not their maps.
    type Coverage = ((u32, u32), f64, f64);
    let mut density: BTreeMap<(usize, String), Coverage> = BTreeMap::new();
    // Per material: (UV scale per metre, surface area) of every textured triangle, for stretch.
    let mut scales: BTreeMap<(usize, String), Vec<(f32, f32)>> = BTreeMap::new();
    let mut flipped = 0usize;
    let mut checked = 0usize;
    let mut missing_uvs: Vec<String> = Vec::new();
    for ni in order {
        let node = g.nodes().nth(ni).expect("node index");
        let Some(mesh) = node.mesh() else { continue };
        let skin: Option<Vec<Mat4>> = node.skin().map(|s| {
            let ibm: Vec<Mat4> = s
                .reader(buffers)
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();
            s.joints()
                .enumerate()
                .map(|(k, j)| global[j.index()] * ibm.get(k).copied().unwrap_or(Mat4::IDENTITY))
                .collect()
        });
        for (pi, prim) in mesh.primitives().enumerate() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let r = prim.reader(buffers);
            let Some(pos) = r.read_positions() else { continue };
            let mut p: Vec<Vec3> = pos.map(Vec3::from_array).collect();
            let joints: Option<Vec<[u16; 4]>> = r.read_joints(0).map(|j| j.into_u16().collect());
            let weights: Option<Vec<[f32; 4]>> = r.read_weights(0).map(|w| w.into_f32().collect());
            match (&skin, joints, weights) {
                (Some(skin), Some(j), Some(w)) if j.len() == p.len() && w.len() == p.len() => {
                    for (i, v) in p.iter_mut().enumerate() {
                        let mut acc = Vec3::ZERO;
                        let mut sum = 0.0;
                        for k in 0..4 {
                            if w[i][k] > 0.0
                                && let Some(m) = skin.get(j[i][k] as usize)
                            {
                                acc += m.transform_point3(*v) * w[i][k];
                                sum += w[i][k];
                            }
                        }
                        *v = if sum > 1e-6 { acc / sum } else { *v };
                    }
                }
                _ => {
                    for v in p.iter_mut() {
                        *v = global[ni].transform_point3(*v);
                    }
                }
            }
            let n = p.len();
            let idx: Vec<u32> = match r.read_indices() {
                Some(i) => i.into_u32().filter(|&i| (i as usize) < n).collect(),
                None => (0..n as u32).collect(),
            };
            let normals: Option<Vec<Vec3>> = r.read_normals().map(|it| it.map(Vec3::from_array).collect());
            let uvs: Option<Vec<Vec2>> = r.read_tex_coords(0).map(|t| t.into_f32().map(Vec2::from_array).collect());
            let mat = prim.material();
            let mat_name =
                mat.name().map(str::to_string).unwrap_or_else(|| format!("material{}", mat.index().unwrap_or(0)));
            let mat_key = (mat.index().unwrap_or(usize::MAX), mat_name.clone());
            let part_name = prim
                .extras()
                .as_ref()
                .and_then(|e| serde_json::from_str::<Value>(e.get()).ok())
                .and_then(|e| e.get("part").and_then(Value::as_str).map(str::to_string))
                .unwrap_or_else(|| if mat.name().is_some() { mat_name.clone() } else { format!("part{pi}") });

            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for &i in &idx {
                lo = lo.min(p[i as usize]);
                hi = hi.max(p[i as usize]);
            }
            if !lo.x.is_finite() {
                continue;
            }
            let tris = idx.len() / 3;
            // Density follows the base colour map, or the normal map of a bake without one.
            let density_tex = mat
                .pbr_metallic_roughness()
                .base_color_texture()
                .map(|t| t.texture())
                .or_else(|| mat.normal_texture().map(|t| t.texture()));
            let textured = density_tex.is_some();
            let (mut area, mut uv_area) = (0.0f64, 0.0f64);
            for t in idx.as_chunks::<3>().0 {
                let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
                let face = (p[b] - p[a]).cross(p[c] - p[a]);
                area += face.length() as f64 * 0.5;
                if let Some(uv) = &uvs {
                    let ua = ((uv[b] - uv[a]).perp_dot(uv[c] - uv[a])).abs() * 0.5;
                    uv_area += ua as f64;
                    let fa = face.length() * 0.5;
                    if textured && fa > 1e-10 {
                        scales.entry(mat_key.clone()).or_default().push(((ua / fa).sqrt(), fa));
                    }
                }
                // Flipped normals: the stored normals point against the winding (skinned
                // normals move with their faces, so the bind-space check holds).
                if let Some(nr) = &normals
                    && face.length_squared() > 1e-14
                {
                    checked += 1;
                    if face.dot(nr[a] + nr[b] + nr[c]) < 0.0 {
                        flipped += 1;
                    }
                }
            }
            let tex_size = density_tex.and_then(|t| image_size(t.source()));
            if let Some(size) = tex_size {
                if uvs.is_none() {
                    missing_uvs.push(part_name.clone());
                }
                let e = density.entry(mat_key.clone()).or_insert((size, 0.0, 0.0));
                e.1 += area;
                e.2 += uv_area;
            }
            out.min = out.min.min(lo);
            out.max = out.max.max(hi);
            out.triangles += tris;
            match out.parts.iter_mut().find(|q| q.name == part_name) {
                Some(q) => {
                    q.min = q.min.min(lo);
                    q.max = q.max.max(hi);
                    q.triangles += tris;
                }
                None => out.parts.push(PartMeasure {
                    name: part_name,
                    material: mat_name,
                    min: lo,
                    max: hi,
                    triangles: tris,
                }),
            }
        }
    }
    if out.parts.is_empty() {
        anyhow::bail!("no triangle meshes in the drawn scene");
    }

    for ((_, name), ((w, h), area, uv_area)) in density {
        if area <= 1e-9 {
            continue;
        }
        // Texels covering the surface, per metre along it.
        let d = ((w as f64 * h as f64 * uv_area / area).sqrt()) as f32;
        out.texel_density.push((name.clone(), (w, h), d));
        if d < TARGET_TEXEL_DENSITY * 0.25 {
            out.warnings.push(format!(
                "material {name:?}: {d:.0} px/m is blurry up close (target {TARGET_TEXEL_DENSITY:.0}); use a larger texture or tile its UVs"
            ));
        } else if d > TARGET_TEXEL_DENSITY * 8.0 {
            out.warnings.push(format!(
                "material {name:?}: {d:.0} px/m is far above the target {TARGET_TEXEL_DENSITY:.0}; a smaller texture would look the same"
            ));
        }
    }
    // Stretch: texture density that differs across one material by more than 2x either way
    // from its area-weighted median, over a sizeable share of its surface.
    for ((_, name), mut s) in scales {
        let total: f32 = s.iter().map(|x| x.1).sum();
        if total <= 0.0 {
            continue;
        }
        s.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0.0;
        let median = s.iter().find(|x| {
            acc += x.1;
            acc >= total * 0.5
        });
        let Some(&(med, _)) = median else { continue };
        if med <= 0.0 {
            continue; // collapsed UVs are reported by the forge's own UV check
        }
        let off: f32 = s.iter().filter(|x| x.0 < med * 0.5 || x.0 > med * 2.0).map(|x| x.1).sum();
        if off > total * 0.15 {
            out.warnings.push(format!(
                "material {name:?}: {:.0}% of its surface has texture stretched or squashed more than 2x (UV stretch); \
re-map that part or split it into another material",
                off / total * 100.0
            ));
        }
    }
    for part in missing_uvs {
        out.warnings.push(format!("part {part:?} has a texture but no UVs; it will draw one flat colour"));
    }
    if checked > 0 && flipped * 20 > checked {
        out.warnings.push(format!(
            "{flipped} of {checked} triangles have normals pointing against their winding (flipped normals: they shade dark and inside out)"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{Asset, Part, PbrMaterial, write_glb};
    use velay_core::mesh::cube;

    #[test]
    fn measures_parts_heads_and_flipped_normals() {
        let mut body = cube(Vec3::new(0.4, 1.4, 0.3));
        for p in &mut body.positions {
            p[1] += 0.7;
        }
        let mut head = cube(Vec3::splat(0.24));
        for p in &mut head.positions {
            p[1] += 1.52;
        }
        let asset = Asset {
            name: "figure".into(),
            parts: vec![
                Part { name: "body".into(), mesh: body, material: 0, morphs: vec![] },
                Part { name: "head".into(), mesh: head, material: 0, morphs: vec![] },
            ],
            materials: vec![PbrMaterial::default()],
            ..Default::default()
        };
        let m = measure_glb(&write_glb(&asset).unwrap()).unwrap();
        let j = m.to_json();
        assert_eq!(j["parts"].as_array().unwrap().len(), 2, "{j}");
        assert_eq!(j["parts"][1]["name"], "head");
        assert!((j["height"].as_f64().unwrap() - 1.64).abs() < 1e-3, "{j}");
        assert!((j["head_height"].as_f64().unwrap() - 0.24).abs() < 1e-3, "{j}");
        assert!((j["height_in_heads"].as_f64().unwrap() - 6.83).abs() < 0.01, "{j}");
        assert_eq!(j["triangles"], 24);
        assert!(j.get("warnings").is_none(), "{j}");

        // Turn every normal inward: the lint notices.
        let mut inside_out = asset.clone();
        for p in &mut inside_out.parts {
            for n in &mut p.mesh.normals {
                *n = n.map(|c| -c);
            }
        }
        let m = measure_glb(&write_glb(&inside_out).unwrap()).unwrap();
        assert!(m.warnings.iter().any(|w| w.contains("flipped normals")), "{:?}", m.warnings);

        // A textured cube whose top face squeezes the texture 10x: stretch, and its density.
        let mut png = Vec::new();
        image::RgbaImage::from_pixel(256, 256, image::Rgba([200, 150, 100, 255]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let mut cubed = cube(Vec3::ONE);
        let squash = cubed.uvs.clone();
        let mut box_asset = Asset {
            name: "box".into(),
            parts: vec![Part { name: "box".into(), mesh: cubed.clone(), material: 0, morphs: vec![] }],
            materials: vec![PbrMaterial { texture: Some(0), ..Default::default() }],
            textures: vec![png],
            ..Default::default()
        };
        let even = measure_glb(&write_glb(&box_asset).unwrap()).unwrap();
        assert!(even.warnings.iter().all(|w| !w.contains("stretch")), "{:?}", even.warnings);
        assert!((even.texel_density[0].2 - 256.0).abs() < 1.0, "{:?}", even.texel_density);
        // Faces are 4 vertices each; the third face (+Y) gets a tenth of the UV range.
        for (i, uv) in cubed.uvs.iter_mut().enumerate().skip(8).take(4) {
            *uv = [squash[i][0] * 0.1, squash[i][1] * 0.1];
        }
        box_asset.parts[0].mesh = cubed;
        let squashed = measure_glb(&write_glb(&box_asset).unwrap()).unwrap();
        assert!(squashed.warnings.iter().any(|w| w.contains("UV stretch")), "{:?}", squashed.warnings);
    }
}
