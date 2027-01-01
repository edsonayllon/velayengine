//! `forge.model`: parts (SDF trees or explicit generators) → one multi-material `.glb`.

use crate::generators::{Cards, Extrude, Lathe, Loft, Sweep};
use crate::glb::{Asset, Part, PbrMaterial};
use crate::mesher::{box_uvs, compact, decimate, mesh_sdf};
use crate::sdf::{Compiled, MaterialSpec, Node};
use crate::texture::{TextureParams, paint_png};
use anyhow::{Context, Result, bail};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use velay_core::mesh::MeshData;

fn d_resolution() -> u32 {
    96
}
fn d_uv_scale() -> f32 {
    1.0
}
fn d_one() -> f32 {
    1.0
}
fn d_density() -> f32 {
    512.0
}
fn d_max_size() -> u32 {
    2048
}

/// `forge.model`'s `bake`: on, off, or on with settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Bake {
    On(bool),
    With(BakeParams),
}

/// How SDF parts are baked into normal and ORM maps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BakeParams {
    /// Texels per metre of surface.
    pub texel_density: f32,
    /// Largest map side in texels (the density drops to fit).
    pub max_size: u32,
}

impl Default for BakeParams {
    fn default() -> Self {
        BakeParams { texel_density: d_density(), max_size: d_max_size() }
    }
}

/// Placement of an explicit-generator part.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PartTransform {
    #[serde(default)]
    pub translate: [f32; 3],
    /// Euler degrees `[pitch, yaw, roll]`.
    #[serde(default)]
    pub rotate: [f32; 3],
    #[serde(default = "d_one")]
    pub scale: f32,
}

/// One part of a model: exactly one of the geometry keys.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PartSpec {
    #[serde(default)]
    pub sdf: Option<Node>,
    #[serde(default)]
    pub lathe: Option<Lathe>,
    #[serde(default)]
    pub loft: Option<Loft>,
    #[serde(default)]
    pub sweep: Option<Sweep>,
    #[serde(default)]
    pub extrude: Option<Extrude>,
    /// Flat cut-out cards (see [`Cards`]): never decimated, never baked.
    #[serde(default)]
    pub cards: Option<Cards>,
    #[serde(default)]
    pub material: Option<MaterialSpec>,
    #[serde(default)]
    pub transform: Option<PartTransform>,
}

/// `forge.model` params.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    pub name: String,
    #[serde(default)]
    pub parts: Vec<PartSpec>,
    /// Shorthand for a single SDF part.
    #[serde(default)]
    pub sdf: Option<Node>,
    /// Voxels along the longest side of each SDF part's bounds.
    #[serde(default = "d_resolution")]
    pub resolution: u32,
    /// Voxel edge in meters; overrides `resolution`.
    #[serde(default)]
    pub voxel_size: Option<f32>,
    /// Total triangle budget; parts are decimated proportionally to fit.
    #[serde(default)]
    pub triangle_budget: Option<u32>,
    /// Material for parts and SDF nodes that set none.
    #[serde(default)]
    pub material: Option<MaterialSpec>,
    /// UV repeats per meter for every part (box-mapped SDF parts, parametric generator parts).
    #[serde(default = "d_uv_scale")]
    pub uv_scale: f32,
    /// Bake SDF parts' full field (with `detail`) into normal and ORM maps over an atlas.
    /// Default: on for parts that have `detail` nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bake: Option<Bake>,
}

/// Collects materials and textures into an [`Asset`], de-duplicating identical ones.
pub struct AssetBuilder<'a> {
    pub asset: Asset,
    project_root: Option<&'a Path>,
    mat_keys: HashMap<String, usize>,
    tex_keys: HashMap<String, usize>,
}

impl<'a> AssetBuilder<'a> {
    pub fn new(name: &str, project_root: Option<&'a Path>) -> AssetBuilder<'a> {
        AssetBuilder {
            asset: Asset { name: name.to_string(), ..Default::default() },
            project_root,
            mat_keys: HashMap::new(),
            tex_keys: HashMap::new(),
        }
    }

    /// The glTF material index for a spec.
    pub fn material(&mut self, m: &MaterialSpec) -> Result<usize> {
        let key = crate::store::canonical(&serde_json::to_value(m)?);
        if let Some(&i) = self.mat_keys.get(&key) {
            return Ok(i);
        }
        let texture = match &m.texture {
            Some(t) => Some(self.texture(t)?),
            None => None,
        };
        let c = m.rgb();
        let alpha = m.color.get(3).copied().unwrap_or(1.0);
        let base = if texture.is_some() { [1.0, 1.0, 1.0, alpha] } else { [c.x, c.y, c.z, alpha] };
        let i = self.asset.materials.len();
        self.asset.materials.push(PbrMaterial {
            name: m.name.clone().unwrap_or_else(|| format!("material_{i}")),
            base_color: base,
            metallic: m.metallic.clamp(0.0, 1.0),
            roughness: m.roughness.clamp(0.04, 1.0),
            texture,
            subsurface: m.subsurface.clamp(0.0, 1.0),
            emissive: m.emissive.map(|c| c.max(0.0)),
            alpha_cutoff: m.alpha_cutoff.clamp(0.0, 1.0),
            ..Default::default()
        });
        self.mat_keys.insert(key, i);
        Ok(i)
    }

    /// Embeds a texture given as `forge.texture` params or a project PNG path.
    pub fn texture(&mut self, t: &Value) -> Result<usize> {
        let key = crate::store::canonical(t);
        if let Some(&i) = self.tex_keys.get(&key) {
            return Ok(i);
        }
        let png = match t {
            Value::String(path) => {
                let root = self.project_root.context("texture paths need a project")?;
                let bytes =
                    std::fs::read(root.join(path)).with_context(|| format!("no texture at {path:?} in the project"))?;
                image::load_from_memory(&bytes).with_context(|| format!("{path:?} is not a readable image"))?;
                bytes
            }
            Value::Object(_) => {
                let p: TextureParams = serde_json::from_value(t.clone()).context("bad texture params")?;
                paint_png(&p)?
            }
            _ => bail!("texture must be forge.texture params ({{\"preset\": \"wool\"}}) or a project PNG path"),
        };
        self.asset.textures.push(png);
        let i = self.asset.textures.len() - 1;
        self.tex_keys.insert(key, i);
        Ok(i)
    }

    /// A material whose base color comes from an already-encoded PNG (a texture painted for one
    /// specific mesh, like a face, rather than a tiling `forge.texture`).
    pub fn material_png(&mut self, m: &MaterialSpec, png: Vec<u8>) -> Result<usize> {
        self.asset.textures.push(png);
        let t = self.asset.textures.len() - 1;
        let i = self.asset.materials.len();
        self.asset.materials.push(PbrMaterial {
            name: m.name.clone().unwrap_or_else(|| format!("material_{i}")),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: m.metallic.clamp(0.0, 1.0),
            roughness: m.roughness.clamp(0.04, 1.0),
            texture: Some(t),
            subsurface: m.subsurface.clamp(0.0, 1.0),
            emissive: m.emissive.map(|c| c.max(0.0)),
            alpha_cutoff: m.alpha_cutoff.clamp(0.0, 1.0),
            ..Default::default()
        });
        Ok(i)
    }

    /// A material of its own for one baked part: its normal and ORM maps, and a baked base
    /// colour map when there is one (otherwise the spec's colour). With `absolute`, the ORM map
    /// holds the final roughness and metallic (painted layers) and the factors are 1; otherwise
    /// it holds 1 there and the spec's factors apply.
    pub fn material_baked(
        &mut self,
        m: &MaterialSpec,
        base: Option<Vec<u8>>,
        normal: Vec<u8>,
        orm: Vec<u8>,
        absolute: bool,
    ) -> Result<usize> {
        let mut push = |png: Vec<u8>| {
            self.asset.textures.push(png);
            self.asset.textures.len() - 1
        };
        let texture = base.map(&mut push);
        let normal_texture = Some(push(normal));
        let orm_texture = Some(push(orm));
        let c = m.rgb();
        let alpha = m.color.get(3).copied().unwrap_or(1.0);
        let i = self.asset.materials.len();
        self.asset.materials.push(PbrMaterial {
            name: m.name.clone().unwrap_or_else(|| format!("material_{i}")),
            base_color: if texture.is_some() { [1.0, 1.0, 1.0, alpha] } else { [c.x, c.y, c.z, alpha] },
            metallic: if absolute { 1.0 } else { m.metallic.clamp(0.0, 1.0) },
            roughness: if absolute { 1.0 } else { m.roughness.clamp(0.04, 1.0) },
            texture,
            normal_texture,
            orm_texture,
            subsurface: m.subsurface.clamp(0.0, 1.0),
            emissive: m.emissive.map(|c| c.max(0.0)),
            alpha_cutoff: m.alpha_cutoff.clamp(0.0, 1.0),
            ..Default::default()
        });
        Ok(i)
    }

    pub fn push(&mut self, name: &str, mesh: MeshData, material: usize) {
        self.push_morphed(name, mesh, material, vec![]);
    }

    /// Like [`AssetBuilder::push`], with morph target deltas (see [`Part::morphs`]).
    pub fn push_morphed(&mut self, name: &str, mesh: MeshData, material: usize, morphs: Vec<Vec<[f32; 3]>>) {
        if !mesh.indices.is_empty() {
            self.asset.parts.push(Part { name: name.to_string(), mesh, material, morphs });
        }
    }
}

fn transform_mesh(m: &mut MeshData, t: &PartTransform) {
    let rot =
        Quat::from_euler(EulerRot::YXZ, t.rotate[1].to_radians(), t.rotate[0].to_radians(), t.rotate[2].to_radians());
    let tr = Vec3::from_array(t.translate);
    for p in &mut m.positions {
        *p = (rot * (Vec3::from_array(*p) * t.scale) + tr).to_array();
    }
    for n in &mut m.normals {
        *n = (rot * Vec3::from_array(*n)).to_array();
    }
}

/// A geometry part before materials are resolved.
struct Raw {
    mesh: MeshData,
    /// Per-vertex material index into `mats` (SDF parts) or empty (single material).
    ids: Vec<u16>,
    mats: Vec<MaterialSpec>,
    sdf: bool,
    /// SDF parts: the field, its part transform and the voxel size, for the bake.
    field: Option<(Compiled, Option<PartTransform>, f32)>,
    /// A card part: its quads are kept whole (decimation would tear them apart).
    cards: bool,
}

/// An SDF part's full field in model space (its part transform undone), and how far the fine
/// surface can sit from the meshed one.
fn world_field<'a>(c: &'a Compiled, t: Option<&PartTransform>, voxel: f32) -> (impl Fn(Vec3) -> f32 + Sync + 'a, f32) {
    let (rot, tr, scale) = match t {
        Some(t) => (
            Quat::from_euler(
                EulerRot::YXZ,
                t.rotate[1].to_radians(),
                t.rotate[0].to_radians(),
                t.rotate[2].to_radians(),
            ),
            Vec3::from_array(t.translate),
            t.scale.abs().max(1e-6),
        ),
        None => (Quat::IDENTITY, Vec3::ZERO, 1.0),
    };
    let inv = rot.inverse();
    let reach = (c.sdf.detail_reach() * scale + voxel * 0.75) * 1.5;
    (move |p: Vec3| c.sdf.fine(inv * (p - tr) / scale) * scale, reach)
}

/// A tiling texture as a colour source for the bake: linear RGBA at a point and normal, mapped
/// the way [`box_uvs`] maps unbaked parts (by the normal's axis, `uv_scale` repeats per metre),
/// bilinear and wrapping.
fn box_sampler(png: &[u8], uv_scale: f32) -> Result<impl Fn(Vec3, Vec3) -> [f32; 4] + Sync + use<>> {
    use crate::layers::to_linear;
    let img = image::load_from_memory(png).context("a material texture is not a readable image")?.to_rgba8();
    let (w, h) = img.dimensions();
    // Linear texels, so filtering and layer mixing happen in linear light.
    let lin: Vec<[f32; 4]> =
        img.pixels().map(|p| [to_linear(p[0]), to_linear(p[1]), to_linear(p[2]), p[3] as f32 / 255.0]).collect();
    Ok(move |p: Vec3, n: Vec3| {
        let p = p * uv_scale;
        let a = n.abs();
        let uv = if a.x >= a.y && a.x >= a.z {
            if n.x >= 0.0 { [-p.z, -p.y] } else { [p.z, -p.y] }
        } else if a.y >= a.z {
            if n.y >= 0.0 { [p.x, p.z] } else { [p.x, -p.z] }
        } else if n.z >= 0.0 {
            [p.x, -p.y]
        } else {
            [-p.x, -p.y]
        };
        let (x, y) = (uv[0] * w as f32 - 0.5, uv[1] * h as f32 - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let px = |dx: i64, dy: i64| {
            let xi = (x0 as i64 + dx).rem_euclid(w as i64) as usize;
            let yi = (y0 as i64 + dy).rem_euclid(h as i64) as usize;
            lin[yi * w as usize + xi]
        };
        let (a, b, c, d) = (px(0, 0), px(1, 0), px(0, 1), px(1, 1));
        std::array::from_fn(|k| (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy)
    })
}

/// Builds the asset for `forge.model`.
pub fn build(p: &ModelParams, project_root: Option<&Path>) -> Result<Asset> {
    let mut parts = p.parts.clone();
    if let Some(s) = &p.sdf {
        parts.insert(0, PartSpec { sdf: Some(s.clone()), ..Default::default() });
    }
    if parts.is_empty() {
        bail!("forge.model needs \"parts\" (a list of {{sdf|lathe|loft|sweep|extrude, material}}) or an \"sdf\" tree");
    }
    let default_mat = p.material.clone().unwrap_or_default();
    let mut raws = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let mat = part.material.clone().unwrap_or_else(|| default_mat.clone());
        let given = [
            part.sdf.is_some(),
            part.lathe.is_some(),
            part.loft.is_some(),
            part.sweep.is_some(),
            part.extrude.is_some(),
            part.cards.is_some(),
        ];
        if given.iter().filter(|&&g| g).count() != 1 {
            bail!("part {i} must have exactly one of sdf, lathe, loft, sweep, extrude, cards");
        }
        let ctx = |e: anyhow::Error| e.context(format!("part {i}"));
        let mut raw = if let Some(node) = &part.sdf {
            let c = Compiled::new(node, mat.clone()).map_err(ctx)?;
            let (lo, hi) = c.sdf.bounds();
            let ext = (hi - lo).max_element();
            if !ext.is_finite() || ext <= 0.0 {
                bail!("part {i}: the SDF has empty or infinite bounds");
            }
            let voxel = p.voxel_size.unwrap_or(ext / p.resolution.clamp(16, 512) as f32).max(ext / 600.0);
            let m = mesh_sdf(&c, lo, hi, voxel);
            if m.mesh.indices.is_empty() {
                bail!(
                    "part {i}: the SDF produced no surface (is everything subtracted away, or too thin for the voxel size {voxel:.4} m?)"
                );
            }
            Raw {
                ids: m.surfs.iter().map(|s| s.id).collect(),
                mesh: m.mesh,
                mats: c.materials.clone(),
                sdf: true,
                field: Some((c, part.transform.clone(), voxel)),
                cards: false,
            }
        } else {
            // UVs stay metric after the part transform scales the mesh.
            let uv = p.uv_scale * part.transform.as_ref().map_or(1.0, |t| t.scale.abs().max(1e-6));
            let mesh = if let Some(g) = &part.lathe {
                g.build_uv(uv)
            } else if let Some(g) = &part.loft {
                g.build_uv(uv)
            } else if let Some(g) = &part.sweep {
                g.build_uv(uv)
            } else if let Some(g) = &part.cards {
                g.build()
            } else {
                part.extrude.as_ref().unwrap().build_uv(uv)
            }
            .map_err(ctx)?;
            Raw { mesh, ids: vec![], mats: vec![mat], sdf: false, field: None, cards: part.cards.is_some() }
        };
        if let Some(t) = &part.transform {
            transform_mesh(&mut raw.mesh, t);
        }
        raws.push(raw);
    }

    // Fit the triangle budget proportionally.
    // Cards are never decimated and don't count against the budget.
    let total: usize = raws.iter().filter(|r| !r.cards).map(|r| r.mesh.triangle_count()).sum();
    if let Some(budget) = p.triangle_budget
        && total > budget as usize
    {
        for r in raws.iter_mut().filter(|r| !r.cards) {
            let target = (r.mesh.triangle_count() as f64 * budget as f64 / total as f64) as usize;
            let (m, kept) = decimate(&r.mesh, target.max(8));
            if !r.ids.is_empty() {
                r.ids = kept.iter().map(|&k| r.ids[k as usize]).collect();
            }
            r.mesh = m;
        }
    }

    let mut b = AssetBuilder::new(&p.name, project_root);
    let mut bakes = Vec::new();
    let mut layer_notes: Vec<String> = Vec::new();
    for (i, r) in raws.into_iter().enumerate() {
        if r.ids.is_empty() {
            let spec = crate::layers::resolve(&r.mats[0]).with_context(|| format!("part {i}"))?;
            if !spec.layers.is_empty() {
                layer_notes.push(format!(
                    "part \"part{i}\": material layers are baked from an SDF field, so they show only on sdf parts; this part is a generator"
                ));
            }
            let mi = b.material(&spec)?;
            b.push(&format!("part{i}"), r.mesh, mi);
            continue;
        }
        // Split SDF parts by the dominant material of each triangle.
        let mut groups: std::collections::BTreeMap<u16, Vec<u32>> = Default::default();
        for t in r.mesh.indices.as_chunks::<3>().0 {
            let ids = [r.ids[t[0] as usize], r.ids[t[1] as usize], r.ids[t[2] as usize]];
            let id = if ids[1] == ids[2] { ids[1] } else { ids[0] };
            groups.entry(id).or_default().extend_from_slice(t);
        }
        for (id, idx) in groups {
            let (m, _) = compact(&r.mesh, &idx);
            let name = format!("part{i}_{id}");
            let spec = &crate::layers::resolve(&r.mats[id as usize]).with_context(|| format!("part {i}"))?;
            if let Some((c, t, voxel)) = &r.field {
                let settings = match &p.bake {
                    Some(Bake::On(false)) => None,
                    Some(Bake::With(bp)) => Some(bp.clone()),
                    Some(Bake::On(true)) => Some(BakeParams::default()),
                    None => (c.sdf.has_detail() || !spec.layers.is_empty()).then(BakeParams::default),
                };
                if let Some(bp) = settings {
                    let (field, reach) = world_field(c, t.as_ref(), *voxel);
                    let s = crate::bake::BakeSettings {
                        density: bp.texel_density.clamp(16.0, 4096.0),
                        max_size: bp.max_size.clamp(64, 4096),
                        ..Default::default()
                    };
                    let baked = crate::bake::bake(&m, &field, reach, s);
                    let normal = crate::bake::png(&baked.normal);
                    let mi = if spec.texture.is_none() && spec.layers.is_empty() {
                        // Shape only: occlusion in the ORM map, the material's own factors.
                        let ones = vec![1.0; (baked.size * baked.size) as usize];
                        let orm = crate::bake::orm_image(baked.size, &baked.channels.ao, &ones, &ones);
                        b.material_baked(spec, None, normal, crate::bake::png(&orm), false)?
                    } else {
                        // Painted: the base texture (or colour) and every layer, per texel.
                        let decode = |b: &mut AssetBuilder, t: &Value| -> Result<_> {
                            let ti = b.texture(t)?;
                            box_sampler(&b.asset.textures[ti], p.uv_scale)
                        };
                        let base_s = spec.texture.as_ref().map(|t| decode(&mut b, t)).transpose()?;
                        let layer_s = spec
                            .layers
                            .iter()
                            .map(|l| l.texture.as_ref().map(|t| decode(&mut b, t)).transpose())
                            .collect::<Result<Vec<_>>>()?;
                        let base_ref = base_s.as_ref().map(|f| f as crate::layers::Sampler);
                        let layer_refs: Vec<Option<crate::layers::Sampler>> =
                            layer_s.iter().map(|f| f.as_ref().map(|f| f as crate::layers::Sampler)).collect();
                        let painted = crate::layers::paint(spec, &baked.channels, baked.size, base_ref, &layer_refs);
                        let orm = crate::bake::orm_image(
                            baked.size,
                            &baked.channels.ao,
                            &painted.roughness,
                            &painted.metallic,
                        );
                        b.material_baked(
                            spec,
                            Some(crate::bake::png(&painted.base)),
                            normal,
                            crate::bake::png(&orm),
                            true,
                        )?
                    };
                    bakes.push(json!({
                        "part": name, "size": baked.size, "texel_density": baked.density.round(),
                        "charts": baked.charts, "overlap": (baked.overlap * 1e4).round() / 1e4,
                    }));
                    b.push(&name, baked.mesh, mi);
                    continue;
                }
            }
            if !spec.layers.is_empty() {
                layer_notes.push(format!(
                    "part {name:?}: material layers are baked from an SDF field, so they show only on sdf parts{}",
                    if r.sdf { " that are baked (bake is false here)" } else { "; this part is a generator" }
                ));
            }
            let (m, _) = if r.sdf { box_uvs(&m, p.uv_scale) } else { (m.clone(), vec![]) };
            let mi = b.material(spec)?;
            b.push(&name, m, mi);
        }
    }
    b.asset.extras = json!({"forge": "model"});
    if !bakes.is_empty() {
        b.asset.extras["bake"] = json!(bakes);
    }
    if !layer_notes.is_empty() {
        b.asset.extras["warnings"] = json!(layer_notes);
    }
    Ok(b.asset)
}

/// Problems an agent should hear about: a material texture on a part whose UVs can't show it
/// (none at all, or collapsed so most triangles sample one texel). Without this the texture
/// silently does nothing and the part renders in its flat tint.
pub fn uv_warnings(a: &Asset) -> Vec<String> {
    let mut out = Vec::new();
    for p in &a.parts {
        let Some(mat) = a.materials.get(p.material) else { continue };
        if mat.texture.is_none() || p.mesh.indices.is_empty() {
            continue;
        }
        let m = &p.mesh;
        if m.uvs.len() != m.positions.len() {
            out.push(format!(
                "part {:?} has a texture on material {:?} but no UVs, so it renders untextured; use an sdf, lathe, loft, sweep or extrude part (all are UV-mapped)",
                p.name, mat.name
            ));
            continue;
        }
        let tris = m.indices.as_chunks::<3>().0;
        let flat = tris
            .iter()
            .filter(|t| {
                let uv = |i: u32| glam::Vec2::from_array(m.uvs[i as usize]);
                (uv(t[1]) - uv(t[0])).perp_dot(uv(t[2]) - uv(t[0])).abs() < 1e-12
            })
            .count();
        if flat * 2 > tris.len() {
            out.push(format!(
                "part {:?}: {flat} of {} triangles have collapsed UVs, so material {:?}'s texture shows as one smeared color",
                p.name,
                tris.len(),
                mat.name
            ));
        }
    }
    out
}

/// Summary facts about an asset for tool results and the manifest.
pub fn info(a: &Asset) -> Value {
    let m = a.merged_mesh();
    let (lo, hi) = m.bounds();
    let warnings = uv_warnings(a);
    let mut v = json!({
        "triangles": m.triangle_count(),
        "vertices": m.vertex_count(),
        "bounds": {"min": lo.to_array(), "max": hi.to_array()},
        "materials": a.materials.iter().map(|m| m.name.clone()).collect::<Vec<_>>(),
        "textures": a.textures.len(),
        "bones": a.skeleton.as_ref().map_or(0, |s| s.bones.len()),
        "clips": a.clips.iter().map(|c| json!({"name": c.name, "duration": c.duration, "loop": c.looping, "speed": c.speed})).collect::<Vec<_>>(),
    });
    if !a.morph_targets.is_empty() {
        v["morph_targets"] = json!(a.morph_targets);
    }
    for k in ["strands", "chains"] {
        if let Some(x) = a.extras.get(k) {
            v[k] = x.clone();
        }
    }
    let mut warnings = warnings;
    if let Some(w) = a.extras.get("warnings").and_then(Value::as_array) {
        warnings.extend(w.iter().filter_map(Value::as_str).map(str::to_string));
    }
    if let Some(bakes) = a.extras.get("bake").and_then(Value::as_array) {
        v["bake"] = json!(bakes);
        for bk in bakes {
            if bk["overlap"].as_f64().unwrap_or(0.0) > 0.01 {
                warnings.push(format!(
                    "part {}: {:.1}% of its baked texels are claimed twice (overlapping UVs); its maps smear there",
                    bk["part"],
                    bk["overlap"].as_f64().unwrap_or(0.0) * 100.0
                ));
            }
        }
    }
    if !warnings.is_empty() {
        v["warnings"] = json!(warnings);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Step 4: layers land where their masks say, in the baked base colour and ORM maps.
    #[test]
    fn layers_paint_tops_and_cavities() {
        let p: ModelParams = serde_json::from_value(json!({
            "name": "block", "voxel_size": 0.04,
            "sdf": {"type": "round_box", "size": [0.8, 0.8, 0.8], "radius": 0.05},
            "material": {"color": [0.4, 0.35, 0.3], "roughness": 0.8, "layers": [
                {"color": [0.05, 0.4, 0.02], "roughness": 0.3, "mask": {"up": [0.5, 0.9]}}
            ]},
            "bake": {"texel_density": 96}
        }))
        .unwrap();
        let a = build(&p, None).unwrap();
        let part = &a.parts[0];
        let mat = &a.materials[part.material];
        assert_eq!((mat.roughness, mat.metallic), (1.0, 1.0), "painted maps hold absolute values");
        let base = image::load_from_memory(&a.textures[mat.texture.unwrap()]).unwrap().to_rgba8();
        let orm = image::load_from_memory(&a.textures[mat.orm_texture.unwrap()]).unwrap().to_rgba8();
        let at = |img: &image::RgbaImage, uv: [f32; 2]| {
            let s = img.width() as f32;
            *img.get_pixel(((uv[0] * s) as u32).min(img.width() - 1), ((uv[1] * s) as u32).min(img.height() - 1))
        };
        let (mut tops, mut sides) = (0, 0);
        for (n, uv) in part.mesh.normals.iter().zip(&part.mesh.uvs) {
            let (b, o) = (at(&base, *uv), at(&orm, *uv));
            if n[1] > 0.95 {
                assert!(b[1] > b[0] * 2, "a top is mossy green: {b:?}");
                assert!(o[1] < 110, "and glossier: roughness {}", o[1]);
                tops += 1;
            } else if n[1].abs() < 0.05 {
                assert!(b[0] > b[1], "a side keeps the stone colour: {b:?}");
                assert!(o[1] > 180, "and its roughness: {}", o[1]);
                sides += 1;
            }
        }
        assert!(tops > 10 && sides > 10, "{tops} tops, {sides} sides checked");

        // A preset alone bakes (its layers turn the bake on) and stays well below white.
        let p: ModelParams = serde_json::from_value(json!({
            "name": "plinth", "voxel_size": 0.05,
            "sdf": {"type": "box", "size": [0.6, 0.3, 0.6]},
            "material": {"preset": "stone"},
            "bake": {"texel_density": 64}
        }))
        .unwrap();
        let a = build(&p, None).unwrap();
        let mat = &a.materials[a.parts[0].material];
        assert_eq!(mat.name, "stone");
        let base = image::load_from_memory(&a.textures[mat.texture.unwrap()]).unwrap().to_rgba8();
        assert!(base.pixels().all(|p| p[0] < 245 && p[1] < 245 && p[2] < 245));
        assert!(a.extras["bake"][0]["size"].as_u64().unwrap() > 0);
    }

    #[test]
    fn builds_a_multi_material_urn() {
        let p: ModelParams = serde_json::from_value(json!({
            "name": "urn",
            "resolution": 48,
            "triangle_budget": 3000,
            "parts": [
                {"sdf": {"type": "union", "k": 0.05, "children": [
                    {"type": "ellipsoid", "radii": [0.3, 0.35, 0.3], "material": {"color": [0.5, 0.3, 0.15], "name": "clay"}},
                    {"type": "transform", "translate": [0, 0.4, 0], "child": {"type": "torus", "radius": 0.15, "tube": 0.04},
                     "material": {"color": [0.8, 0.6, 0.2], "metallic": 1.0, "roughness": 0.3, "name": "gold"}}
                ]}},
                {"lathe": {"profile": [[0, 0], [0.2, 0], [0.22, 0.05], [0, 0.05]]}, "transform": {"translate": [0, -0.4, 0]},
                 "material": {"color": [0.2, 0.15, 0.1], "texture": {"preset": "bark", "size": 32}}}
            ]
        })).unwrap();
        let a = build(&p, None).unwrap();
        assert!(a.triangle_count() <= 3100, "{}", a.triangle_count());
        let names: Vec<_> = a.materials.iter().map(|m| m.name.as_str()).collect();
        assert!(names.contains(&"clay") && names.contains(&"gold"));
        assert_eq!(a.textures.len(), 1);
        let bytes = crate::glb::write_glb(&a).unwrap();
        let back = crate::glb::read_glb(&bytes).unwrap();
        assert_eq!(back.parts.len(), a.parts.len());
    }

    #[test]
    fn generator_parts_are_uv_mapped_and_unmappable_textures_warn() {
        let p: ModelParams = serde_json::from_value(json!({
            "name": "rope", "uv_scale": 2.0,
            "parts": [{"sweep": {"path": [[0, 0, 0], [0, 1, 0], [0, 2, 0]], "radius": 0.1},
                       "material": {"texture": {"preset": "bark", "size": 32}}}]
        }))
        .unwrap();
        let a = build(&p, None).unwrap();
        assert!(uv_warnings(&a).is_empty());
        // v runs 2 m × 2 repeats/m along the rope; u wraps a whole number of times.
        let m = &a.parts[0].mesh;
        let vmax = m.uvs.iter().map(|uv| uv[1]).fold(0.0f32, f32::max);
        assert!((vmax - 4.0).abs() < 0.05, "{vmax}");
        let umax = m.uvs.iter().map(|uv| uv[0]).fold(0.0f32, f32::max);
        assert_eq!(umax.fract(), 0.0);

        let mut bad = a.clone();
        bad.parts[0].mesh.uvs.clear();
        let w = uv_warnings(&bad);
        assert!(w.len() == 1 && w[0].contains("no UVs"), "{w:?}");
        bad.parts[0].mesh.uvs = vec![[0.5, 0.5]; m.positions.len()];
        assert!(uv_warnings(&bad)[0].contains("collapsed"));
        assert!(info(&bad)["warnings"].is_array());
    }

    #[test]
    fn explains_missing_geometry() {
        let p: ModelParams = serde_json::from_value(json!({"name": "x", "parts": [{"material": {}}]})).unwrap();
        assert!(build(&p, None).unwrap_err().to_string().contains("exactly one of"));
    }
}
