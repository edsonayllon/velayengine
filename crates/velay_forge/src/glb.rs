//! The forge's output format: one glTF 2.0 binary (`.glb`) per asset.
//!
//! An [`Asset`] is a set of parts (one glTF primitive each, with its own PBR material), an
//! optional skeleton shared by every part, animation clips on that skeleton, and embedded PNG
//! textures. Everything lives in the single binary chunk, so an asset is one file to copy,
//! hash and hot-reload.

use crate::clip::Clip;
use anyhow::{Result, bail};
use glam::{Mat4, Vec3};
use serde_json::{Value, json};
use velay_core::mesh::{MeshData, Skeleton};

/// A physically based material, written as glTF `pbrMetallicRoughness`.
#[derive(Clone, Debug, PartialEq)]
pub struct PbrMaterial {
    pub name: String,
    /// Linear RGBA.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// Index into [`Asset::textures`], used as the base-color texture.
    pub texture: Option<usize>,
    /// Tangent-space normal map (index into [`Asset::textures`]). Parts using it should carry
    /// [`MeshData::tangents`]; the renderer generates MikkTSpace tangents when they don't.
    pub normal_texture: Option<usize>,
    /// Occlusion (R), roughness (G) and metallic (B) in one image, written as both glTF
    /// `occlusionTexture` and `metallicRoughnessTexture`.
    pub orm_texture: Option<usize>,
    /// Emissive map, multiplied by `emissive`.
    pub emissive_texture: Option<usize>,
    pub double_sided: bool,
    /// Above 0: texels whose alpha is below it are cut out (`alphaMode: MASK`).
    pub alpha_cutoff: f32,
    /// Light scattered under the surface, 0..1 (skin). Written as `extras.subsurface`; the
    /// renderer softens and warms the terminator by it.
    pub subsurface: f32,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        PbrMaterial {
            name: "material".into(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.7,
            emissive: [0.0; 3],
            texture: None,
            normal_texture: None,
            orm_texture: None,
            emissive_texture: None,
            double_sided: false,
            alpha_cutoff: 0.0,
            subsurface: 0.0,
        }
    }
}

/// One drawable piece of an asset with its own material.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    /// Joint indices (if any) point into [`Asset::skeleton`].
    pub mesh: MeshData,
    /// Index into [`Asset::materials`].
    pub material: usize,
    /// Morph target position deltas, one list per [`Asset::morph_targets`] entry (each one delta
    /// per vertex, in the mesh's bind space). Empty means the part doesn't move with any
    /// target; it is written as all-zero targets so every primitive has the same target count,
    /// as glTF requires.
    pub morphs: Vec<Vec<[f32; 3]>>,
}

/// Everything one `.glb` file holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asset {
    pub name: String,
    pub parts: Vec<Part>,
    pub materials: Vec<PbrMaterial>,
    /// PNG-encoded images.
    pub textures: Vec<Vec<u8>>,
    pub skeleton: Option<Skeleton>,
    pub clips: Vec<Clip>,
    /// Free-form metadata stored in the glTF `asset.extras` (forge params, version).
    pub extras: Value,
    /// Morph target (blend shape) names, written to the mesh's `extras.targetNames`.
    pub morph_targets: Vec<String>,
}

impl Asset {
    /// All parts merged into one mesh (materials dropped), e.g. for a single-color preview.
    pub fn merged_mesh(&self) -> MeshData {
        let mut out = MeshData::default();
        for p in &self.parts {
            let base = out.positions.len() as u32;
            out.positions.extend_from_slice(&p.mesh.positions);
            out.normals.extend_from_slice(&p.mesh.normals);
            out.uvs.extend_from_slice(&p.mesh.uvs);
            out.tangents.extend_from_slice(&p.mesh.tangents);
            out.joints.extend_from_slice(&p.mesh.joints);
            out.weights.extend_from_slice(&p.mesh.weights);
            out.indices.extend(p.mesh.indices.iter().map(|i| i + base));
        }
        if out.tangents.len() != out.positions.len() {
            out.tangents.clear();
        }
        if out.joints.len() != out.positions.len() {
            out.joints.clear();
            out.weights.clear();
        } else {
            out.skeleton = self.skeleton.clone();
        }
        out
    }

    pub fn triangle_count(&self) -> usize {
        self.parts.iter().map(|p| p.mesh.triangle_count()).sum()
    }
}

// glTF constants.
const FLOAT: u32 = 5126;
const UNSIGNED_SHORT: u32 = 5123;
const UNSIGNED_INT: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

/// Accumulates the binary chunk and the bufferView/accessor JSON that index into it.
#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Builder {
    fn view(&mut self, bytes: &[u8], target: Option<u32>, stride: Option<usize>) -> usize {
        // Every accessor component is at most 4 bytes, so 4-byte alignment satisfies glTF.
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        if let Some(s) = stride {
            v["byteStride"] = json!(s);
        }
        self.bin.extend_from_slice(bytes);
        self.views.push(v);
        self.views.len() - 1
    }

    fn accessor(
        &mut self,
        view: usize,
        ctype: u32,
        count: usize,
        ty: &str,
        minmax: Option<(Vec<f32>, Vec<f32>)>,
    ) -> usize {
        let mut a = json!({"bufferView": view, "componentType": ctype, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = json!(lo);
            a["max"] = json!(hi);
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }

    fn floats<const N: usize>(&mut self, data: &[[f32; N]], ty: &str, target: Option<u32>, minmax: bool) -> usize {
        let bytes: Vec<u8> = data.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        let mm = minmax.then(|| {
            let mut lo = vec![f32::INFINITY; N];
            let mut hi = vec![f32::NEG_INFINITY; N];
            for v in data {
                for k in 0..N {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            (lo, hi)
        });
        let view = self.view(&bytes, target, None);
        self.accessor(view, FLOAT, data.len(), ty, mm)
    }
}

/// Serializes an asset to a `.glb` byte buffer.
pub fn write_glb(asset: &Asset) -> Result<Vec<u8>> {
    let mut b = Builder::default();
    let bone_count = asset.skeleton.as_ref().map_or(0, |s| s.bones.len());

    // Meshes: one glTF mesh holding a primitive per part.
    let mut primitives = Vec::new();
    for part in &asset.parts {
        let m = &part.mesh;
        let n = m.positions.len();
        if n == 0 || m.indices.is_empty() {
            continue;
        }
        if m.normals.len() != n
            || (!m.uvs.is_empty() && m.uvs.len() != n)
            || (!m.tangents.is_empty() && m.tangents.len() != n)
        {
            bail!("part {:?}: normals/uvs/tangents must have one entry per position", part.name);
        }
        if let Some(&bad) = m.indices.iter().find(|&&i| i as usize >= n) {
            bail!("part {:?}: index {bad} out of range ({n} vertices)", part.name);
        }
        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".into(), json!(b.floats(&m.positions, "VEC3", Some(ARRAY_BUFFER), true)));
        attrs.insert("NORMAL".into(), json!(b.floats(&m.normals, "VEC3", Some(ARRAY_BUFFER), false)));
        if !m.uvs.is_empty() {
            attrs.insert("TEXCOORD_0".into(), json!(b.floats(&m.uvs, "VEC2", Some(ARRAY_BUFFER), false)));
        }
        if m.colors.len() == n {
            attrs.insert("COLOR_0".into(), json!(b.floats(&m.colors, "VEC3", Some(ARRAY_BUFFER), false)));
        }
        if !m.tangents.is_empty() {
            attrs.insert("TANGENT".into(), json!(b.floats(&m.tangents, "VEC4", Some(ARRAY_BUFFER), false)));
        }
        if bone_count > 0 && m.joints.len() == n && m.weights.len() == n {
            if let Some(j) = m.joints.iter().flatten().find(|&&j| j as usize >= bone_count) {
                bail!("part {:?}: joint {j} out of range ({bone_count} bones)", part.name);
            }
            let jb: Vec<u8> = m.joints.iter().flatten().flat_map(|j| j.to_le_bytes()).collect();
            let jv = b.view(&jb, Some(ARRAY_BUFFER), None);
            attrs.insert("JOINTS_0".into(), json!(b.accessor(jv, UNSIGNED_SHORT, n, "VEC4", None)));
            // glTF requires weights that sum to 1.
            let w: Vec<[f32; 4]> = m
                .weights
                .iter()
                .map(|w| {
                    let s: f32 = w.iter().sum();
                    if s > 1e-6 { w.map(|x| x / s) } else { [1.0, 0.0, 0.0, 0.0] }
                })
                .collect();
            attrs.insert("WEIGHTS_0".into(), json!(b.floats(&w, "VEC4", Some(ARRAY_BUFFER), false)));
        }
        let (ib, ctype) = if n <= u16::MAX as usize {
            (m.indices.iter().flat_map(|&i| (i as u16).to_le_bytes()).collect::<Vec<u8>>(), UNSIGNED_SHORT)
        } else {
            (m.indices.iter().flat_map(|i| i.to_le_bytes()).collect(), UNSIGNED_INT)
        };
        let iv = b.view(&ib, Some(ELEMENT_ARRAY_BUFFER), None);
        let ia = b.accessor(iv, ctype, m.indices.len(), "SCALAR", None);
        let mut prim = json!({"attributes": attrs, "indices": ia, "mode": 4});
        // glTF primitives have no names; the part's travels in extras (lookdev labels, measures).
        if !part.name.is_empty() {
            prim["extras"] = json!({"part": part.name});
        }
        if !asset.morph_targets.is_empty() {
            let mut targets = Vec::new();
            let mut zero: Option<usize> = None;
            for t in 0..asset.morph_targets.len() {
                let acc = match part.morphs.get(t).filter(|d| d.iter().any(|v| v.iter().any(|x| *x != 0.0))) {
                    Some(d) if d.len() == n => b.floats(d, "VEC3", Some(ARRAY_BUFFER), true),
                    Some(d) => bail!("part {:?}: morph target {t} has {} deltas for {n} vertices", part.name, d.len()),
                    // One shared all-zero accessor per part for every target it doesn't move
                    // with (glTF allows omitting the bufferView, but common loaders reject it).
                    None => {
                        *zero.get_or_insert_with(|| b.floats(&vec![[0.0f32; 3]; n], "VEC3", Some(ARRAY_BUFFER), true))
                    }
                };
                targets.push(json!({"POSITION": acc}));
            }
            prim["targets"] = json!(targets);
        }
        if part.material < asset.materials.len() {
            prim["material"] = json!(part.material);
        }
        primitives.push(prim);
    }
    if primitives.is_empty() {
        bail!("asset {:?} has no geometry", asset.name);
    }

    // Images and textures.
    let mut images = Vec::new();
    for png in &asset.textures {
        let v = b.view(png, None, None);
        images.push(json!({"bufferView": v, "mimeType": "image/png"}));
    }
    let textures: Vec<Value> = (0..images.len()).map(|i| json!({"sampler": 0, "source": i})).collect();

    let materials: Vec<Value> = asset
        .materials
        .iter()
        .map(|m| {
            let mut pbr = json!({
                "baseColorFactor": m.base_color,
                "metallicFactor": m.metallic,
                "roughnessFactor": m.roughness,
            });
            let tex = |t: Option<usize>| t.filter(|&t| t < textures.len());
            if let Some(t) = tex(m.texture) {
                pbr["baseColorTexture"] = json!({"index": t});
            }
            if let Some(t) = tex(m.orm_texture) {
                pbr["metallicRoughnessTexture"] = json!({"index": t});
            }
            let mut v = json!({"name": m.name, "pbrMetallicRoughness": pbr, "doubleSided": m.double_sided});
            if m.alpha_cutoff > 0.0 {
                v["alphaMode"] = json!("MASK");
                v["alphaCutoff"] = json!(m.alpha_cutoff);
            }
            if let Some(t) = tex(m.normal_texture) {
                v["normalTexture"] = json!({"index": t});
            }
            if let Some(t) = tex(m.orm_texture) {
                v["occlusionTexture"] = json!({"index": t});
            }
            if m.emissive.iter().any(|&e| e > 0.0) {
                v["emissiveFactor"] = json!(m.emissive);
            }
            if let Some(t) = tex(m.emissive_texture) {
                v["emissiveTexture"] = json!({"index": t});
            }
            if m.subsurface > 0.0 {
                v["extras"] = json!({"subsurface": m.subsurface.min(1.0)});
            }
            v
        })
        .collect();

    // Nodes: bones first (so joint i is node i), then the mesh node, then the scene root.
    let mut nodes: Vec<Value> = Vec::new();
    let mut skins = Vec::new();
    let mut root_children = Vec::new();
    if let Some(skel) = &asset.skeleton {
        for (i, bone) in skel.bones.iter().enumerate() {
            if let Some(p) = bone.parent
                && p as usize >= i
            {
                bail!("bone {:?} is listed before its parent", bone.name);
            }
            let t = &bone.rest;
            nodes.push(json!({
                "name": bone.name,
                "translation": t.translation.to_array(),
                "rotation": t.rotation.to_array(),
                "scale": t.scale.to_array(),
            }));
        }
        for (i, bone) in skel.bones.iter().enumerate() {
            match bone.parent {
                Some(p) => {
                    let children =
                        nodes[p as usize].as_object_mut().unwrap().entry("children").or_insert_with(|| json!([]));
                    children.as_array_mut().unwrap().push(json!(i));
                }
                None => root_children.push(i),
            }
        }
        let ibm: Vec<[f32; 16]> = skel.bones.iter().map(|b| b.inverse_bind).collect();
        let ibm_acc = b.floats(&ibm, "MAT4", None, false);
        skins.push(json!({
            "inverseBindMatrices": ibm_acc,
            "joints": (0..skel.bones.len()).collect::<Vec<_>>(),
            "skeleton": root_children.first().copied().unwrap_or(0),
        }));
    }
    let mesh_node = nodes.len();
    let mut mn = json!({"name": asset.name, "mesh": 0});
    if !skins.is_empty() {
        mn["skin"] = json!(0);
    }
    nodes.push(mn);
    root_children.push(mesh_node);
    let root = nodes.len();
    nodes.push(json!({"name": format!("{}_root", asset.name), "children": root_children}));

    // Animations.
    let mut animations = Vec::new();
    if let Some(skel) = &asset.skeleton {
        for clip in &asset.clips {
            let mut samplers = Vec::new();
            let mut channels = Vec::new();
            for track in &clip.tracks {
                let Some(node) = skel.bones.iter().position(|b| b.name == track.bone) else {
                    bail!("clip {:?} animates unknown bone {:?}", clip.name, track.bone);
                };
                if track.times.is_empty() {
                    continue;
                }
                let times: Vec<[f32; 1]> = track.times.iter().map(|&t| [t]).collect();
                let input = b.floats(&times, "SCALAR", None, true);
                if track.rotations.len() == track.times.len() {
                    let r: Vec<[f32; 4]> = track.rotations.iter().map(|q| q.normalize().to_array()).collect();
                    let out = b.floats(&r, "VEC4", None, false);
                    samplers.push(json!({"input": input, "output": out, "interpolation": "LINEAR"}));
                    channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": node, "path": "rotation"}}));
                }
                if track.translations.len() == track.times.len() {
                    let tr: Vec<[f32; 3]> = track.translations.iter().map(|v| v.to_array()).collect();
                    let out = b.floats(&tr, "VEC3", None, false);
                    samplers.push(json!({"input": input, "output": out, "interpolation": "LINEAR"}));
                    channels
                        .push(json!({"sampler": samplers.len() - 1, "target": {"node": node, "path": "translation"}}));
                }
            }
            if channels.is_empty() {
                continue;
            }
            animations.push(json!({
                "name": clip.name,
                "samplers": samplers,
                "channels": channels,
                "extras": {"loop": clip.looping, "duration": clip.duration, "speed": clip.speed},
            }));
        }
    }

    while !b.bin.len().is_multiple_of(4) {
        b.bin.push(0);
    }
    let mut mesh_json = json!({"name": asset.name, "primitives": primitives});
    if !asset.morph_targets.is_empty() {
        // Default weights are all zero (the neutral face); `targetNames` is the de-facto
        // standard every major tool reads for blend shape names.
        mesh_json["weights"] = json!(vec![0.0; asset.morph_targets.len()]);
        mesh_json["extras"] = json!({"targetNames": asset.morph_targets});
    }
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "velay_forge", "extras": asset.extras},
        "scene": 0,
        "scenes": [{"nodes": [root]}],
        "nodes": nodes,
        "meshes": [mesh_json],
        "buffers": [{"byteLength": b.bin.len()}],
        "bufferViews": b.views,
        "accessors": b.accessors,
    });
    if !materials.is_empty() {
        doc["materials"] = json!(materials);
    }
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        // Linear filtering with mipmaps, repeat wrap: tiling textures and atlases both work.
        doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]);
    }
    if !skins.is_empty() {
        doc["skins"] = json!(skins);
    }
    if !animations.is_empty() {
        doc["animations"] = json!(animations);
    }

    let mut json_bytes = serde_json::to_vec(&doc)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + b.bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&b.bin);
    Ok(out)
}

/// Fills in each bone's `inverse_bind` from the rest transforms (parents before children).
pub fn compute_inverse_binds(skel: &mut Skeleton) {
    let mut globals: Vec<Mat4> = Vec::with_capacity(skel.bones.len());
    for i in 0..skel.bones.len() {
        let local = skel.bones[i].rest.matrix();
        let g = match skel.bones[i].parent {
            Some(p) => globals[p as usize] * local,
            None => local,
        };
        globals.push(g);
        skel.bones[i].inverse_bind = g.inverse().to_cols_array();
    }
}

/// Model-space rest position of every bone's head.
pub fn rest_heads(skel: &Skeleton) -> Vec<Vec3> {
    let mut globals: Vec<Mat4> = Vec::with_capacity(skel.bones.len());
    for b in &skel.bones {
        let g = match b.parent {
            Some(p) => globals[p as usize] * b.rest.matrix(),
            None => b.rest.matrix(),
        };
        globals.push(g);
    }
    globals.iter().map(|g| g.w_axis.truncate()).collect()
}

/// Everything read back from a `.glb`: the skeleton and clips (for the animation runtime) and
/// the merged geometry. Used by the animator to drive forged characters and by tests.
pub struct LoadedGlb {
    pub skeleton: Option<Skeleton>,
    pub clips: Vec<Clip>,
    pub parts: Vec<(String, MeshData, [f32; 4])>,
    /// Morph target names (`extras.targetNames` of the first mesh).
    pub morph_targets: Vec<String>,
    /// Per part (same order as `parts`), each target's position deltas.
    pub morphs: Vec<Vec<Vec<[f32; 3]>>>,
}

/// The values at a channel's `n` key times. A cubic spline has three for each, of which the middle
/// one is the value and the others say how it is passed.
fn keys<T: Copy>(values: Vec<T>, n: usize) -> Vec<T> {
    if n > 0 && values.len() == n * 3 { values.chunks(3).map(|v| v[1]).collect() } else { values }
}

/// Reads a `.glb` (from this forge or any glTF tool that uses one skin).
pub fn read_glb(bytes: &[u8]) -> Result<LoadedGlb> {
    use velay_core::Transform;
    use velay_core::mesh::Bone;
    let g = gltf::Gltf::from_slice(bytes)?;
    let blob = g.blob.clone().unwrap_or_default();
    let buffers = |b: gltf::Buffer| if b.index() == 0 { Some(&blob[..]) } else { None };

    let mut skeleton = None;
    let mut overs: Vec<Mat4> = Vec::new();
    let mut node_to_bone = std::collections::HashMap::new();
    if let Some(skin) = g.skins().next() {
        let joints: Vec<gltf::Node> = skin.joints().collect();
        for (i, j) in joints.iter().enumerate() {
            node_to_bone.insert(j.index(), i);
        }
        let reader = skin.reader(buffers);
        let ibms: Vec<[[f32; 4]; 4]> = reader.read_inverse_bind_matrices().map(|r| r.collect()).unwrap_or_default();
        // Parent lookup through the node graph.
        let mut parent_of = std::collections::HashMap::new();
        for n in g.nodes() {
            for c in n.children() {
                parent_of.insert(c.index(), n.index());
            }
        }
        let mut bones = Vec::new();
        for (i, j) in joints.iter().enumerate() {
            // Nodes between this joint and the next one up (or the scene) are part of its place: an
            // exporter's "Armature" that turns the figure upright and scales it.
            let mut over = Mat4::IDENTITY;
            let mut up = parent_of.get(&j.index()).copied();
            // (Counted, in case a broken file has nodes in a ring.)
            let mut left = g.nodes().len();
            while let Some(p) = up.filter(|p| left > 0 && !node_to_bone.contains_key(p)) {
                left -= 1;
                over = Mat4::from_cols_array_2d(&g.nodes().nth(p).unwrap().transform().matrix()) * over;
                up = parent_of.get(&p).copied();
            }
            let parent = up.and_then(|p| node_to_bone.get(&p)).map(|&p| p as u16);
            let (mut t, mut r, mut s) = j.transform().decomposed();
            if over != Mat4::IDENTITY {
                let own = over * Mat4::from_cols_array_2d(&j.transform().matrix());
                let (scale, rotation, translation) = own.to_scale_rotation_translation();
                (t, r, s) = (translation.to_array(), rotation.normalize().to_array(), scale.to_array());
            }
            overs.push(over);
            if let Some(p) = parent
                && p as usize >= i
            {
                bail!("glb joints are not parent-before-child ordered");
            }
            let ib = ibms
                .get(i)
                .map(|m| Mat4::from_cols_array_2d(m).to_cols_array())
                .unwrap_or(Mat4::IDENTITY.to_cols_array());
            bones.push(Bone {
                name: j.name().unwrap_or("bone").to_string(),
                parent,
                rest: Transform {
                    translation: Vec3::from_array(t),
                    rotation: glam::Quat::from_array(r),
                    scale: Vec3::from_array(s),
                },
                inverse_bind: ib,
            });
        }
        skeleton = Some(Skeleton { bones });
    }

    let mut clips = Vec::new();
    for anim in g.animations() {
        let extras: Value =
            anim.extras().as_ref().and_then(|r| serde_json::from_str(r.get()).ok()).unwrap_or(Value::Null);
        let mut tracks: Vec<Track> = Vec::new();
        // A bone's translations have key times of their own.
        let mut moved: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut duration: f32 = 0.0;
        for ch in anim.channels() {
            let node = ch.target().node().index();
            let Some(&bi) = node_to_bone.get(&node) else { continue };
            let bone = skeleton.as_ref().unwrap().bones[bi].name.clone();
            let reader = ch.reader(buffers);
            let times: Vec<f32> = reader.read_inputs().map(|r| r.collect()).unwrap_or_default();
            duration = duration.max(times.last().copied().unwrap_or(0.0));
            let at = tracks.iter().position(|t| t.bone == bone).unwrap_or_else(|| {
                tracks.push(Track { bone, ..Default::default() });
                tracks.len() - 1
            });
            let track = &mut tracks[at];
            let over = overs[bi];
            let straight = over == Mat4::IDENTITY;
            let turn = over.to_scale_rotation_translation().1;
            use gltf::animation::util::ReadOutputs;
            match reader.read_outputs() {
                Some(ReadOutputs::Rotations(r)) => {
                    let r = r.into_f32().map(glam::Quat::from_array).map(|q| if straight { q } else { turn * q });
                    track.rotations = keys(r.collect(), times.len());
                    track.times = times;
                }
                Some(ReadOutputs::Translations(t)) => {
                    let t = t.map(Vec3::from_array).map(|t| if straight { t } else { over.transform_point3(t) });
                    track.translations = keys(t.collect(), times.len());
                    moved.push((at, times));
                }
                _ => {}
            }
        }
        for (i, times) in moved {
            tracks[i].place(times);
        }
        tracks.retain(|t| !t.times.is_empty());
        clips.push(Clip {
            name: anim.name().unwrap_or("clip").to_string(),
            duration: extras.get("duration").and_then(Value::as_f64).map_or(duration, |d| d as f32),
            looping: extras.get("loop").and_then(Value::as_bool).unwrap_or(false),
            speed: extras.get("speed").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            tracks,
        });
    }

    let mut parts = Vec::new();
    let mut morphs = Vec::new();
    let morph_targets: Vec<String> = g
        .meshes()
        .next()
        .and_then(|m| m.extras().as_ref().and_then(|r| serde_json::from_str::<Value>(r.get()).ok()))
        .and_then(|e| serde_json::from_value(e["targetNames"].clone()).ok())
        .unwrap_or_default();
    for mesh in g.meshes() {
        for prim in mesh.primitives() {
            let r = prim.reader(buffers);
            let n = r.read_positions().map_or(0, |p| p.len());
            morphs.push(
                r.read_morph_targets()
                    .map(|(p, _, _)| p.map(|it| it.collect()).unwrap_or_else(|| vec![[0.0; 3]; n]))
                    .collect::<Vec<Vec<[f32; 3]>>>(),
            );
            let positions: Vec<[f32; 3]> = r.read_positions().map(|p| p.collect()).unwrap_or_default();
            let normals: Vec<[f32; 3]> = r.read_normals().map(|p| p.collect()).unwrap_or_default();
            let uvs: Vec<[f32; 2]> = r.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_default();
            let tangents: Vec<[f32; 4]> = r.read_tangents().map(|t| t.collect()).unwrap_or_default();
            let indices: Vec<u32> = r.read_indices().map(|i| i.into_u32().collect()).unwrap_or_default();
            let joints: Vec<[u16; 4]> = r.read_joints(0).map(|j| j.into_u16().collect()).unwrap_or_default();
            let weights: Vec<[f32; 4]> = r.read_weights(0).map(|w| w.into_f32().collect()).unwrap_or_default();
            let colors = r.read_colors(0).map(|c| c.into_rgb_f32().collect()).unwrap_or_default();
            let color = prim.material().pbr_metallic_roughness().base_color_factor();
            let name = prim.material().name().unwrap_or("part").to_string();
            parts.push((
                name,
                MeshData { positions, normals, uvs, indices, tangents, colors, joints, weights, skeleton: None },
                color,
            ));
        }
    }
    Ok(LoadedGlb { skeleton, clips, parts, morph_targets, morphs })
}

use crate::clip::Track;

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use velay_core::Transform;
    use velay_core::mesh::{Bone, cube};

    fn bone(name: &str, parent: Option<u16>, t: Vec3) -> Bone {
        Bone {
            name: name.into(),
            parent,
            rest: Transform { translation: t, ..Default::default() },
            inverse_bind: [0.0; 16],
        }
    }

    #[test]
    fn round_trips_through_gltf() {
        let mut skel = Skeleton { bones: vec![bone("hips", None, Vec3::Y), bone("spine", Some(0), Vec3::Y * 0.2)] };
        compute_inverse_binds(&mut skel);
        let mut mesh = cube(Vec3::splat(0.5));
        let n = mesh.positions.len();
        mesh.joints = vec![[0, 1, 0, 0]; n];
        mesh.weights = vec![[0.5, 0.5, 0.0, 0.0]; n];
        let png = {
            let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 100, 50, 255]));
            let mut buf = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
            buf
        };
        let clip = Clip {
            name: "wave".into(),
            duration: 1.0,
            looping: true,
            speed: 0.0,
            tracks: vec![Track {
                bone: "spine".into(),
                times: vec![0.0, 0.5, 1.0],
                rotations: vec![Quat::IDENTITY, Quat::from_rotation_z(0.5), Quat::IDENTITY],
                translations: vec![],
            }],
        };
        let asset = Asset {
            name: "test".into(),
            parts: vec![Part { name: "body".into(), mesh: mesh.clone(), material: 0, morphs: vec![] }],
            materials: vec![PbrMaterial {
                name: "skin".into(),
                base_color: [0.9, 0.6, 0.5, 1.0],
                texture: Some(0),
                ..Default::default()
            }],
            textures: vec![png],
            skeleton: Some(skel.clone()),
            clips: vec![clip.clone()],
            extras: json!({"kind": "test"}),
            morph_targets: vec![],
        };
        let bytes = write_glb(&asset).unwrap();

        // The reference loader accepts it and sees what we wrote.
        let g = gltf::Gltf::from_slice(&bytes).expect("valid glb");
        assert_eq!(g.meshes().count(), 1);
        assert_eq!(g.skins().count(), 1);
        assert_eq!(g.animations().count(), 1);
        assert_eq!(g.images().count(), 1);
        let mat = g.materials().next().unwrap();
        assert!(mat.pbr_metallic_roughness().base_color_texture().is_some());

        let back = read_glb(&bytes).unwrap();
        assert_eq!(back.parts.len(), 1);
        let (_, m, color) = &back.parts[0];
        assert_eq!(m.positions, mesh.positions);
        assert_eq!(m.normals, mesh.normals);
        assert_eq!(m.uvs, mesh.uvs);
        assert_eq!(m.indices, mesh.indices);
        assert_eq!(m.joints, mesh.joints);
        assert_eq!(color, &[0.9, 0.6, 0.5, 1.0]);
        let s = back.skeleton.unwrap();
        assert_eq!(s.bones.len(), 2);
        assert_eq!(s.bones[1].parent, Some(0));
        for (a, b) in s.bones.iter().zip(&skel.bones) {
            for k in 0..16 {
                assert!((a.inverse_bind[k] - b.inverse_bind[k]).abs() < 1e-6);
            }
        }
        let c = &back.clips[0];
        assert_eq!(c.name, "wave");
        assert!(c.looping);
        assert_eq!(c.tracks[0].times, vec![0.0, 0.5, 1.0]);
        assert!(c.tracks[0].rotations[1].abs_diff_eq(Quat::from_rotation_z(0.5), 1e-6));
    }

    #[test]
    fn nodes_above_the_bones_are_part_of_the_pose() {
        let mut skel = Skeleton {
            bones: ["hips", "chest"]
                .iter()
                .enumerate()
                .map(|(i, n)| velay_core::mesh::Bone {
                    name: n.to_string(),
                    parent: i.checked_sub(1).map(|p| p as u16),
                    rest: velay_core::Transform { translation: Vec3::new(0.0, 0.0, 90.0), ..Default::default() },
                    inverse_bind: Mat4::IDENTITY.to_cols_array(),
                })
                .collect(),
        };
        compute_inverse_binds(&mut skel);
        let asset = Asset {
            parts: vec![Part { mesh: cube(Vec3::ONE), ..Default::default() }],
            skeleton: Some(skel.clone()),
            clips: vec![Clip {
                name: "nod".into(),
                duration: 1.0,
                looping: true,
                tracks: vec![crate::clip::Track {
                    bone: "hips".into(),
                    times: vec![0.0, 1.0],
                    rotations: vec![Quat::IDENTITY, Quat::from_rotation_z(1.0)],
                    translations: vec![Vec3::Z * 90.0, Vec3::Z * 80.0],
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let bytes = write_glb(&asset).unwrap();
        // The way some tools export: made lying down in centimetres, and stood up by its armature.
        let over = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.01),
            Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            Vec3::X,
        );
        let long = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut doc: Value = serde_json::from_slice(&bytes[20..20 + long]).unwrap();
        doc["nodes"].as_array_mut().unwrap().last_mut().unwrap()["matrix"] = json!(over.to_cols_array());
        let mut head = serde_json::to_vec(&doc).unwrap();
        head.resize(head.len().next_multiple_of(4), b' ');
        let mut stood = bytes[..8].to_vec();
        stood.extend(((20 + head.len() + bytes.len() - 20 - long) as u32).to_le_bytes());
        stood.extend((head.len() as u32).to_le_bytes());
        stood.extend(b"JSON");
        stood.extend(&head);
        stood.extend(&bytes[20 + long..]);

        let back = read_glb(&stood).unwrap();
        let s = back.skeleton.unwrap();
        for t in [0.0, 0.5, 0.99] {
            let plain = asset.clips[0].sample(&skel, t).model_matrices(&skel);
            let read = back.clips[0].sample(&s, t).model_matrices(&s);
            for (a, b) in plain.iter().zip(&read) {
                assert!((over * *a).abs_diff_eq(*b, 1e-4), "{} is not {b}", over * *a);
            }
        }
        assert!((rest_heads(&s)[1] - Vec3::new(1.0, 1.8, 0.0)).length() < 1e-4);
    }

    #[test]
    fn rejects_bad_indices() {
        let mut mesh = cube(Vec3::ONE);
        mesh.indices.push(999);
        let asset =
            Asset { name: "bad".into(), parts: vec![Part { mesh, ..Default::default() }], ..Default::default() };
        assert!(write_glb(&asset).unwrap_err().to_string().contains("out of range"));
    }
}
