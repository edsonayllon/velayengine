//! CPU-side asset loading: glTF/GLB models and PNG/JPG images.
//!
//! Loading is pure (bytes in, data out) so it can be tested without a GPU; the renderer owns
//! caching, hot reload and upload.

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use glam::{Mat4, Vec3};
use std::path::Path;
use velay_core::Transform;
use velay_core::mesh::{Bone, MeshData, Skeleton};

/// A material as the asset describes it. Texture indices point into [`ModelData::images`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AssetMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub unlit: bool,
    /// Fragments with base alpha below this are discarded (glTF `MASK`); 0 disables it.
    pub alpha_cutoff: f32,
    /// Base colour map (sRGB).
    pub texture: Option<usize>,
    /// Tangent-space normal map (linear, glTF `normalTexture`).
    pub normal_texture: Option<usize>,
    /// How strongly the normal map bends the surface (glTF `normalTexture.scale`).
    pub normal_scale: f32,
    /// Occlusion, roughness and metallic in R, G and B (linear). glTF keeps occlusion and
    /// metallic-roughness as separate textures; the loader packs them into one when they differ.
    pub orm_texture: Option<usize>,
    /// Emissive map (sRGB), multiplied by `emissive`.
    pub emissive_texture: Option<usize>,
    /// Light scattered under the surface, 0..1 (`extras.subsurface`; skin).
    pub subsurface: f32,
}

impl Default for AssetMaterial {
    fn default() -> Self {
        // glTF's default material: white, fully metallic factor 1 is the spec default, but a
        // primitive with no material at all reads better as a neutral dielectric.
        AssetMaterial {
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.6,
            emissive: [0.0; 3],
            unlit: false,
            alpha_cutoff: 0.0,
            texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            orm_texture: None,
            emissive_texture: None,
            subsurface: 0.0,
        }
    }
}

/// One drawable piece of a model: every primitive that shares a material, merged.
#[derive(Clone, Debug)]
pub(crate) struct ModelPart {
    pub mesh: MeshData,
    pub material: AssetMaterial,
    /// Morph target POSITION deltas, one list per target, each aligned with `mesh.positions`
    /// (empty when the part has no targets). Primitives merged into a part without targets of
    /// their own get zero deltas, so indices stay aligned.
    pub morph_positions: Vec<Vec<[f32; 3]>>,
    /// Morph target NORMAL deltas, the same shape as `morph_positions`, or empty if the file has
    /// none.
    pub morph_normals: Vec<Vec<[f32; 3]>>,
    /// The vertices every level of detail keeps where they are; empty for none.
    pub fixed: Vec<bool>,
    /// Where each vertex lies on [`ModelData::light`], 65535 = 1; empty without one.
    pub light_at: Vec<[u16; 2]>,
}

/// A decoded texture image and how its texels are stored.
#[derive(Clone, Debug)]
pub(crate) struct AssetImage {
    pub pixels: image::RgbaImage,
    /// Data, not colour (normal and ORM maps): uploaded without sRGB decoding.
    pub linear: bool,
    /// How to read it from the model's file again; `None` for one that was made in memory.
    pub recipe: Option<ImageRecipe>,
}

/// Which of a glTF file's images a texture is made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageRecipe {
    /// One as it is.
    One(usize),
    /// Occlusion, its strength's bits, and metallic-roughness, packed into one (`pack_orm`).
    Packed(Option<usize>, u32, Option<usize>),
}

/// A loaded model: parts in mesh space plus the skeleton skinned parts bind to.
#[derive(Clone, Debug, Default)]
pub(crate) struct ModelData {
    pub parts: Vec<ModelPart>,
    pub skeleton: Option<Skeleton>,
    pub images: Vec<AssetImage>,
    /// The light baked onto it (lightmap.rs).
    pub light: Option<std::sync::Arc<crate::lightmap::LightMapFile>>,
    /// How much brighter than baked that is drawn.
    pub light_scale: f32,
    /// Where each vertex's branch and leaf turn (swing.rs), for a plant they move on by themselves.
    pub swing: Option<Vec<[f32; 4]>>,
}

impl ModelData {
    /// A single-part model from a plain mesh (primitives and `Renderer::register_mesh`).
    pub fn from_mesh(mesh: &MeshData) -> ModelData {
        let mut mesh = mesh.clone();
        let skeleton = mesh.skeleton.take();
        let part = ModelPart {
            mesh,
            material: AssetMaterial::default(),
            morph_positions: Vec::new(),
            morph_normals: Vec::new(),
            fixed: Vec::new(),
            light_at: Vec::new(),
        };
        ModelData { parts: vec![part], skeleton, images: Vec::new(), light: None, light_scale: 1.0, swing: None }
    }
}

/// Decodes a PNG or JPG file to RGBA8; of a picture cut by `picture.cut`, the small one of all of it.
pub(crate) fn load_image(path: &Path) -> Result<image::RgbaImage> {
    if crate::mosaic_file::is_mosaic(path) {
        crate::mosaic_file::Mosaic::open(path)?;
        return crate::mosaic_file::Mosaic::overview(path);
    }
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let img = image::load_from_memory(&bytes).with_context(|| format!("cannot decode image {}", path.display()))?;
    Ok(img.to_rgba8())
}

/// Loads a `.glb` or `.gltf` file. External buffers and images resolve next to the file.
pub(crate) fn load_gltf(path: &Path) -> Result<ModelData> {
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    load_gltf_bytes(&bytes, path.parent()).with_context(|| format!("bad glTF {}", path.display()))
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest.split_once(";base64,").ok_or_else(|| anyhow!("unsupported data URI"))?;
        return base64::engine::general_purpose::STANDARD.decode(data).context("bad base64 in data URI");
    }
    let decoded = uri.replace("%20", " ");
    let p = base.map(|b| b.join(&decoded)).unwrap_or_else(|| decoded.clone().into());
    velay_assets::read(&p).with_context(|| format!("cannot read {}", p.display()))
}

/// A glTF file's document and its buffers.
fn open_gltf(bytes: &[u8], base: Option<&Path>) -> Result<(gltf::Document, Vec<Vec<u8>>)> {
    let bytes = velay_assets::normalize_gltf(bytes);
    let gltf::Gltf { document: doc, mut blob } = gltf::Gltf::from_slice(&bytes)?;
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for b in doc.buffers() {
        let data = match b.source() {
            gltf::buffer::Source::Bin => blob.take().ok_or_else(|| anyhow!("missing GLB binary chunk"))?,
            gltf::buffer::Source::Uri(uri) => read_uri(uri, base)?,
        };
        if data.len() < b.length() {
            bail!("buffer {} is {} bytes, expected {}", b.index(), data.len(), b.length());
        }
        buffers.push(data);
    }
    Ok((doc, buffers))
}

/// One of a glTF file's images, decoded.
fn decode_image(img: &gltf::image::Image<'_>, buffers: &[Vec<u8>], base: Option<&Path>) -> Result<image::RgbaImage> {
    let bytes = match img.source() {
        gltf::image::Source::View { view, .. } => {
            let buf = buffers.get(view.buffer().index()).ok_or_else(|| anyhow!("image buffer missing"))?;
            buf.get(view.offset()..view.offset() + view.length())
                .ok_or_else(|| anyhow!("image view out of range"))?
                .to_vec()
        }
        gltf::image::Source::Uri { uri, .. } => read_uri(uri, base)?,
    };
    if crate::ktx2::is_ktx2(&bytes) {
        return crate::ktx2::decode(&bytes).with_context(|| format!("cannot decode KTX2 image {}", img.index()));
    }
    Ok(image::load_from_memory(&bytes).with_context(|| format!("cannot decode image {}", img.index()))?.to_rgba8())
}

/// Reads one of a model's textures from its file again.
pub(crate) fn load_gltf_image(path: &Path, recipe: ImageRecipe) -> Result<image::RgbaImage> {
    let bytes = velay_assets::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let (doc, buffers) = open_gltf(&bytes, path.parent())?;
    let read = |i: usize| -> Result<image::RgbaImage> {
        let img = doc.images().nth(i).ok_or_else(|| anyhow!("{} has no image {i}", path.display()))?;
        decode_image(&img, &buffers, path.parent())
    };
    match recipe {
        ImageRecipe::One(i) => read(i),
        ImageRecipe::Packed(occ, strength, mr) => {
            pack_orm(occ.map(read).transpose(), mr.map(read).transpose(), f32::from_bits(strength))
        }
    }
}

/// Loads a glTF from memory. `base` is where relative URIs resolve.
pub(crate) fn load_gltf_bytes(bytes: &[u8], base: Option<&Path>) -> Result<ModelData> {
    let (doc, buffers) = open_gltf(bytes, base)?;
    let get = |b: gltf::Buffer<'_>| buffers.get(b.index()).map(|v| v.as_slice());

    // Node parents and global matrices for the scene we draw.
    let n_nodes = doc.nodes().len();
    let mut parent: Vec<Option<usize>> = vec![None; n_nodes];
    for n in doc.nodes() {
        for c in n.children() {
            parent[c.index()] = Some(n.index());
        }
    }
    let mut global: Vec<Mat4> = vec![Mat4::IDENTITY; n_nodes];
    let mut in_scene: Vec<bool> = vec![false; n_nodes];
    let roots: Vec<gltf::Node<'_>> = match doc.default_scene().or_else(|| doc.scenes().next()) {
        Some(s) => s.nodes().collect(),
        None => doc.nodes().filter(|n| parent[n.index()].is_none()).collect(),
    };
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = roots.into_iter().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut order: Vec<usize> = Vec::new();
    while let Some((n, pm)) = stack.pop() {
        if in_scene[n.index()] {
            continue; // malformed graphs can share children; draw each node once
        }
        let m = pm * Mat4::from_cols_array_2d(&n.transform().matrix());
        global[n.index()] = m;
        in_scene[n.index()] = true;
        order.push(n.index());
        for c in n.children() {
            stack.push((c, m));
        }
    }

    // The skeleton: the first skin used by a drawn node. Bones are reordered parent-first.
    let skin = order.iter().filter_map(|&i| doc.nodes().nth(i)).find_map(|n| n.skin().filter(|_| n.mesh().is_some()));
    let mut joint_remap: Vec<u16> = Vec::new();
    let mut skeleton = None;
    if let Some(skin) = &skin {
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        if joints.len() > u16::MAX as usize {
            bail!("skin has {} joints; at most 65535 are supported", joints.len());
        }
        let ibms: Vec<Mat4> = match skin.reader(get).read_inverse_bind_matrices() {
            Some(it) => it.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
            None => vec![Mat4::IDENTITY; joints.len()],
        };
        let depth = |mut i: usize| {
            let mut d = 0;
            while let Some(p) = parent[i] {
                d += 1;
                i = p;
            }
            d
        };
        // Keep the skin's own joint order when it is already parent-first (as the forge and most
        // exporters write it), so `Pose.joints` indices mean the same thing to every producer;
        // only unordered skins are re-sorted by depth.
        let joint_parent = |k: usize| {
            let mut p = parent[joints[k]];
            while let Some(pi) = p {
                if let Some(pk) = joints.iter().position(|&j| j == pi) {
                    return Some(pk);
                }
                p = parent[pi];
            }
            None
        };
        let mut sorted: Vec<usize> = (0..joints.len()).collect();
        if !(0..joints.len()).all(|k| joint_parent(k).is_none_or(|pk| pk < k)) {
            sorted.sort_by_key(|&k| (depth(joints[k]), k));
        }
        joint_remap = vec![0; joints.len()];
        for (bone, &k) in sorted.iter().enumerate() {
            joint_remap[k] = bone as u16;
        }
        let mut bones = Vec::with_capacity(joints.len());
        for &k in &sorted {
            let node = joints[k];
            // Nearest ancestor that is also a joint; anything in between folds into the rest pose.
            let mut p = parent[node];
            let mut parent_bone = None;
            while let Some(pi) = p {
                if let Some(pk) = joints.iter().position(|&j| j == pi) {
                    parent_bone = Some(pk);
                    break;
                }
                p = parent[pi];
            }
            let local = match parent_bone {
                Some(pk) => global[joints[pk]].inverse() * global[node],
                None => global[node],
            };
            let (s, r, t) = local.to_scale_rotation_translation();
            let name =
                doc.nodes().nth(node).and_then(|n| n.name().map(str::to_string)).unwrap_or_else(|| format!("joint{k}"));
            bones.push(Bone {
                name,
                parent: parent_bone.map(|pk| joint_remap[pk]),
                rest: Transform { translation: t, rotation: r.normalize(), scale: s },
                inverse_bind: ibms.get(k).copied().unwrap_or(Mat4::IDENTITY).to_cols_array(),
            });
        }
        skeleton = Some(Skeleton { bones });
    }

    // Images are decoded lazily, only those a material uses, once per colour space (an image
    // used as both colour and data would need both uploads).
    let mut images: Vec<AssetImage> = Vec::new();
    let mut image_slot: Vec<[Option<usize>; 2]> = vec![[None; 2]; doc.images().len()];
    let decode = |img: &gltf::image::Image<'_>| decode_image(img, &buffers, base);
    let mut load_image = |img: gltf::image::Image<'_>, linear: bool, images: &mut Vec<AssetImage>| -> Result<usize> {
        if let Some(i) = image_slot[img.index()][linear as usize] {
            return Ok(i);
        }
        images.push(AssetImage { pixels: decode(&img)?, linear, recipe: Some(ImageRecipe::One(img.index())) });
        image_slot[img.index()][linear as usize] = Some(images.len() - 1);
        Ok(images.len() - 1)
    };
    // Packed occlusion-roughness-metallic maps, by (occlusion image, its strength bits,
    // metallic-roughness image), so materials that share the pair share the upload.
    type OrmKey = (Option<usize>, u32, Option<usize>);
    let mut packed_orm: Vec<(OrmKey, usize)> = Vec::new();

    // Parts keyed by (material index, skinned): primitives that share both merge into one draw.
    let mut parts: Vec<(Option<usize>, bool, ModelPart)> = Vec::new();
    for &ni in &order {
        let node = doc.nodes().nth(ni).expect("node index");
        let Some(mesh) = node.mesh() else { continue };
        let skinned_node =
            node.skin().is_some() && skin.as_ref().is_some_and(|s| node.skin().unwrap().index() == s.index());
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                log::warn!("glTF primitive mode {:?} skipped; only triangles are drawn", prim.mode());
                continue;
            }
            let r = prim.reader(get);
            let Some(pos) = r.read_positions() else { continue };
            let mut m = MeshData { positions: pos.collect(), ..Default::default() };
            let n = m.positions.len();
            m.indices = match r.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..n as u32).collect(),
            };
            if m.indices.iter().any(|&i| i as usize >= n) {
                bail!("primitive index out of range in mesh {:?}", mesh.name());
            }
            m.colors = r.read_colors(0).map(|c| c.into_rgb_f32().collect()).unwrap_or_default();
            if m.colors.len() != n || m.colors.iter().all(|c| *c == [1.0; 3]) {
                m.colors.clear();
            }
            m.uvs = r.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_else(|| vec![[0.0; 2]; n]);
            match r.read_normals() {
                Some(nr) => m.normals = nr.collect(),
                None => m.recompute_normals(),
            }
            let skinned = skinned_node && r.read_joints(0).is_some() && r.read_weights(0).is_some();
            // Morph targets: deltas in the primitive's own (bind) space, like its positions.
            let mut morph_positions: Vec<Vec<[f32; 3]>> = Vec::new();
            let mut morph_normals: Vec<Vec<[f32; 3]>> = Vec::new();
            for (pd, nd, _) in r.read_morph_targets() {
                let fit = |d: Option<Vec<[f32; 3]>>| match d {
                    Some(d) if d.len() == n => d,
                    _ => vec![[0.0; 3]; n],
                };
                morph_positions.push(fit(pd.map(|it| it.collect())));
                morph_normals.push(fit(nd.map(|it| it.collect())));
            }
            if morph_normals.iter().all(|d| d.iter().all(|v| *v == [0.0; 3])) {
                morph_normals.clear();
            }
            if skinned {
                m.joints = r
                    .read_joints(0)
                    .unwrap()
                    .into_u16()
                    .map(|j| j.map(|k| joint_remap.get(k as usize).copied().unwrap_or(0)))
                    .collect();
                m.weights = r
                    .read_weights(0)
                    .unwrap()
                    .into_f32()
                    .map(|w| {
                        let s = w[0] + w[1] + w[2] + w[3];
                        if s > 1e-6 { w.map(|x| x / s) } else { [1.0, 0.0, 0.0, 0.0] }
                    })
                    .collect();
            } else {
                // Static meshes bake their node transform; skinned ones are placed by their joints.
                let g = global[ni];
                let nm = glam::Mat3::from_mat4(g).inverse().transpose();
                for p in &mut m.positions {
                    *p = g.transform_point3(Vec3::from_array(*p)).to_array();
                }
                for nrm in &mut m.normals {
                    *nrm = (nm * Vec3::from_array(*nrm)).normalize_or(Vec3::Y).to_array();
                }
                for d in morph_positions.iter_mut().flatten() {
                    *d = g.transform_vector3(Vec3::from_array(*d)).to_array();
                }
                for d in morph_normals.iter_mut().flatten() {
                    *d = (nm * Vec3::from_array(*d)).to_array();
                }
                if g.determinant() < 0.0 {
                    for t in m.indices.as_chunks_mut::<3>().0 {
                        t.swap(1, 2);
                    }
                }
            }

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let e = mat.emissive_factor();
            let es = mat.emissive_strength().unwrap_or(1.0);
            let mut tex = |info: Option<gltf::texture::Texture<'_>>, linear: bool, what: &str| {
                let img = info?.source();
                load_image(img, linear, &mut images)
                    .map_err(|err| log::warn!("glTF {what} texture skipped: {err:#}"))
                    .ok()
            };
            let texture = tex(pbr.base_color_texture().map(|i| i.texture()), false, "base colour");
            let emissive_texture = tex(mat.emissive_texture().map(|i| i.texture()), false, "emissive");
            let normal = mat.normal_texture();
            let normal_scale = normal.as_ref().map_or(1.0, |n| n.scale());
            let normal_texture = tex(normal.map(|n| n.texture()), true, "normal");
            let occ = mat.occlusion_texture();
            let occ_strength = occ.as_ref().map_or(1.0, |o| o.strength());
            let occ_img = occ.map(|o| o.texture().source());
            let mr_img = pbr.metallic_roughness_texture().map(|i| i.texture().source());
            let orm_texture = match (occ_img, mr_img) {
                (None, None) => None,
                // One image already packed the glTF way (R occlusion): use it as is.
                (Some(o), Some(m)) if o.index() == m.index() && occ_strength == 1.0 => load_image(m, true, &mut images)
                    .map_err(|err| log::warn!("glTF occlusion-roughness-metallic texture skipped: {err:#}"))
                    .ok(),
                (o, m) => {
                    let key = (o.as_ref().map(|i| i.index()), occ_strength.to_bits(), m.as_ref().map(|i| i.index()));
                    match packed_orm.iter().find(|(k, _)| *k == key) {
                        Some(&(_, i)) => Some(i),
                        None => match pack_orm(
                            o.map(|i| decode(&i)).transpose(),
                            m.map(|i| decode(&i)).transpose(),
                            occ_strength,
                        ) {
                            Ok(img) => {
                                images.push(AssetImage {
                                    pixels: img,
                                    linear: true,
                                    recipe: Some(ImageRecipe::Packed(key.0, key.1, key.2)),
                                });
                                packed_orm.push((key, images.len() - 1));
                                Some(images.len() - 1)
                            }
                            Err(err) => {
                                log::warn!("glTF occlusion/metallic-roughness textures skipped: {err:#}");
                                None
                            }
                        },
                    }
                }
            };
            // Tangents follow the normal map: read when the file has them, generated (MikkTSpace,
            // what bakers assume) when it doesn't. Parts without a normal map don't need them.
            if normal_texture.is_some() {
                m.tangents = match r.read_tangents() {
                    Some(t) if !skinned => {
                        let g = global[ni];
                        let flip = if g.determinant() < 0.0 { -1.0 } else { 1.0 };
                        t.map(|t| {
                            let v = g.transform_vector3(Vec3::new(t[0], t[1], t[2])).normalize_or(Vec3::X);
                            [v.x, v.y, v.z, t[3] * flip]
                        })
                        .collect()
                    }
                    Some(t) => t.collect(),
                    None => velay_assets::generate_tangents(&m),
                };
            }
            let material = AssetMaterial {
                base_color: pbr.base_color_factor(),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                emissive: [e[0] * es, e[1] * es, e[2] * es],
                unlit: mat.unlit(),
                alpha_cutoff: match mat.alpha_mode() {
                    gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
                    _ => 0.0,
                },
                texture,
                normal_texture,
                normal_scale,
                orm_texture,
                emissive_texture,
                subsurface: subsurface(&mat),
            };
            let key = (mat.index(), skinned);
            let piece = ModelPart {
                mesh: m,
                material,
                morph_positions,
                morph_normals,
                fixed: Vec::new(),
                light_at: Vec::new(),
            };
            match parts.iter_mut().find(|(k, s, _)| (*k, *s) == key) {
                Some((_, _, part)) => append_part(part, &piece),
                None => parts.push((key.0, key.1, piece)),
            }
        }
    }
    if parts.is_empty() {
        bail!("no triangle meshes in the scene");
    }
    let skinned_any = parts.iter().any(|(_, s, _)| *s);
    Ok(ModelData {
        parts: parts.into_iter().map(|(_, _, p)| p).collect(),
        skeleton: if skinned_any { skeleton } else { None },
        images,
        light: None,
        light_scale: 1.0,
        swing: None,
    })
}

/// Appends `other`'s geometry and morph deltas to `part`, keeping every per-vertex list aligned.
fn append_part(part: &mut ModelPart, other: &ModelPart) {
    let (n0, n1) = (part.mesh.positions.len(), other.mesh.positions.len());
    append_morphs(&mut part.morph_positions, &other.morph_positions, n0, n1);
    append_morphs(&mut part.morph_normals, &other.morph_normals, n0, n1);
    append_mesh(&mut part.mesh, &other.mesh);
}

/// Concatenates per-target delta lists of two vertex ranges (`n0` then `n1` vertices); a side
/// with fewer targets contributes zeros.
fn append_morphs(dst: &mut Vec<Vec<[f32; 3]>>, src: &[Vec<[f32; 3]>], n0: usize, n1: usize) {
    if dst.is_empty() && src.is_empty() {
        return;
    }
    let targets = dst.len().max(src.len());
    dst.resize_with(targets, || vec![[0.0; 3]; n0]);
    for (t, d) in dst.iter_mut().enumerate() {
        match src.get(t) {
            Some(s) => d.extend_from_slice(s),
            None => d.resize(n0 + n1, [0.0; 3]),
        }
    }
}

/// Appends `other` to `m`, keeping skin attributes aligned with positions.
fn append_mesh(m: &mut MeshData, other: &MeshData) {
    let base = m.positions.len() as u32;
    if !m.colors.is_empty() || !other.colors.is_empty() {
        // (A piece without any is white.)
        m.colors.resize(m.positions.len(), [1.0; 3]);
        m.colors.extend_from_slice(&other.colors);
        m.colors.resize(m.positions.len() + other.positions.len(), [1.0; 3]);
    }
    m.positions.extend_from_slice(&other.positions);
    m.normals.extend_from_slice(&other.normals);
    m.uvs.extend_from_slice(&other.uvs);
    // Pieces of one part share a material, so they have tangents together or not at all.
    if m.tangents.len() + other.tangents.len() == m.positions.len() {
        m.tangents.extend_from_slice(&other.tangents);
    } else {
        m.tangents.clear();
    }
    m.joints.extend_from_slice(&other.joints);
    m.weights.extend_from_slice(&other.weights);
    m.indices.extend(other.indices.iter().map(|i| i + base));
}

/// Model-space rest matrices for each bone (parents come first, so one pass suffices).
pub(crate) fn rest_model_matrices(skel: &Skeleton) -> Vec<Mat4> {
    let mut out: Vec<Mat4> = Vec::with_capacity(skel.bones.len());
    for b in &skel.bones {
        let local = b.rest.matrix();
        let m = match b.parent {
            Some(p) if (p as usize) < out.len() => out[p as usize] * local,
            _ => local,
        };
        out.push(m);
    }
    out
}

/// Skinning matrices for the rest pose: `rest_model * inverse_bind` per bone. These are only
/// identity when the bind pose equals the rest pose, which exported files don't guarantee.
pub(crate) fn rest_skin_matrices(skel: &Skeleton) -> Vec<Mat4> {
    rest_model_matrices(skel)
        .into_iter()
        .zip(&skel.bones)
        .map(|(m, b)| m * Mat4::from_cols_array(&b.inverse_bind))
        .collect()
}

/// Where a skinned vertex lands under `skin` (linear blend skinning, as the GPU does it).
pub(crate) fn skin_point(skin: &[Mat4], p: Vec3, joints: [u16; 4], weights: [f32; 4]) -> Vec3 {
    let mut out = Vec3::ZERO;
    for k in 0..4 {
        if weights[k] > 0.0
            && let Some(m) = skin.get(joints[k] as usize)
        {
            out += m.transform_point3(p) * weights[k];
        }
    }
    out
}

/// The model as it stands in a pose and with its blend shapes, its skin gone (for work off the GPU).
pub(crate) fn posed(
    mut model: ModelData,
    pose: Option<&velay_core::Pose>,
    weights: Option<&velay_core::MorphWeights>,
) -> ModelData {
    let skin = model.skeleton.as_ref().map(|skel| {
        let mut skin = rest_skin_matrices(skel);
        for (m, own) in skin.iter_mut().zip(pose.iter().flat_map(|p| &p.joints)) {
            *m = Mat4::from_cols_array(own);
        }
        skin
    });
    for part in &mut model.parts {
        let mesh = &mut part.mesh;
        for (k, w) in weights.iter().flat_map(|w| w.weights.iter().enumerate()).filter(|(_, w)| **w != 0.0) {
            for (to, by) in [(&mut mesh.positions, &part.morph_positions), (&mut mesh.normals, &part.morph_normals)] {
                for (p, d) in to.iter_mut().zip(by.get(k).into_iter().flatten()) {
                    *p = (Vec3::from(*p) + Vec3::from(*d) * *w).to_array();
                }
            }
        }
        if let Some(skin) = skin.as_ref().filter(|_| mesh.is_skinned()) {
            for i in 0..mesh.positions.len() {
                let (j, w) = (mesh.joints[i], mesh.weights[i]);
                mesh.positions[i] = skin_point(skin, mesh.positions[i].into(), j, w).to_array();
                if let Some(n) = mesh.normals.get_mut(i) {
                    let turned = (0..4).filter(|k| w[*k] > 0.0).filter_map(|k| Some((skin.get(j[k] as usize)?, w[k])));
                    let turned: Vec3 = turned.map(|(m, w)| m.transform_vector3(Vec3::from(*n)) * w).sum();
                    *n = turned.normalize_or(Vec3::from(*n)).to_array();
                }
            }
            (mesh.joints, mesh.weights) = (Vec::new(), Vec::new());
        }
    }
    model
}

/// Per-bone bounding spheres of the vertices each bone moves, in bind (mesh) space. Posed
/// bounds are then each sphere moved by its skin matrix, which is cheap per frame and exact
/// enough for culling.
pub(crate) fn bone_spheres(parts: &[ModelPart], bones: usize) -> Vec<(Vec3, f32)> {
    let mut lo = vec![Vec3::splat(f32::INFINITY); bones];
    let mut hi = vec![Vec3::splat(f32::NEG_INFINITY); bones];
    for part in parts {
        let m = &part.mesh;
        for (i, j) in m.joints.iter().enumerate() {
            let p = Vec3::from_array(m.positions[i]);
            for k in 0..4 {
                if m.weights[i][k] > 0.0 && (j[k] as usize) < bones {
                    lo[j[k] as usize] = lo[j[k] as usize].min(p);
                    hi[j[k] as usize] = hi[j[k] as usize].max(p);
                }
            }
        }
    }
    lo.into_iter()
        .zip(hi)
        .map(|(a, b)| if a.x.is_finite() { ((a + b) * 0.5, (b - a).length() * 0.5) } else { (Vec3::ZERO, -1.0) })
        .collect()
}

/// Packs glTF occlusion (R of its own image, scaled by `strength`) and metallic-roughness (G and
/// B of theirs) into one ORM image the size of the larger. A missing side reads as 1 (no
/// occlusion; the factors alone).
fn pack_orm(
    occ: Result<Option<image::RgbaImage>>,
    mr: Result<Option<image::RgbaImage>>,
    strength: f32,
) -> Result<image::RgbaImage> {
    let (occ, mr) = (occ?, mr?);
    let size = |i: &Option<image::RgbaImage>| i.as_ref().map_or((1, 1), |i| i.dimensions());
    let (ow, oh) = size(&occ);
    let (mw, mh) = size(&mr);
    let (w, h) = (ow.max(mw), oh.max(mh));
    // Nearest texel of `img` for output texel (x, y); images of different sizes line up by UV.
    let at = |img: &image::RgbaImage, x: u32, y: u32| {
        let (iw, ih) = img.dimensions();
        img.get_pixel((x as u64 * iw as u64 / w as u64) as u32, (y as u64 * ih as u64 / h as u64) as u32).0
    };
    let s = strength.clamp(0.0, 1.0);
    Ok(image::RgbaImage::from_fn(w, h, |x, y| {
        let o = occ.as_ref().map_or(255.0, |i| at(i, x, y)[0] as f32);
        let r = (255.0 + s * (o - 255.0)).round() as u8;
        let [_, g, b, _] = mr.as_ref().map_or([255; 4], |i| at(i, x, y));
        image::Rgba([r, g, b, 255])
    }))
}

/// A material's `extras.subsurface` (0..1), or 0.
fn subsurface(mat: &gltf::Material) -> f32 {
    mat.extras()
        .as_ref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|v| v.get("subsurface").and_then(serde_json::Value::as_f64))
        .map_or(0.0, |x| (x as f32).clamp(0.0, 1.0))
}

#[cfg(test)]
mod size_tests {
    /// `velay_assets::image_size` reads sizes from headers (no decode, no `image` crate there);
    /// it must agree with what the renderer decodes.
    #[test]
    fn header_sizes_match_encoded_images() {
        let img = image::RgbaImage::from_pixel(37, 21, image::Rgba([200, 30, 30, 255]));
        let dir = std::env::temp_dir().join(format!("velay_sizes_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for ext in ["png", "jpg", "webp"] {
            let p = dir.join(format!("a.{ext}"));
            if ext == "jpg" {
                image::DynamicImage::ImageRgba8(img.clone()).to_rgb8().save(&p).unwrap();
            } else {
                img.save(&p).unwrap();
            }
            assert_eq!(velay_assets::image_size(&p), Some((37, 21)), "{ext}");
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
