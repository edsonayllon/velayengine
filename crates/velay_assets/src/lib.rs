//! CPU-side asset loading for systems that need geometry without a GPU: glTF/GLB files become one
//! [`MeshData`] (every triangle primitive of the default scene, node transforms baked in).
//!
//! The simulation uses it to build mesh colliders from the same `.glb` the renderer draws
//! (`Collider {shape: mesh_from_renderer}` on `MeshRenderer {mesh: {asset: ...}}`). Loads are
//! cached by path and file modification time, so many entities sharing one asset parse it once,
//! and an edited file is re-read on the next [`load_mesh`] (hot reload).
//!
//! Only geometry is read: positions, normals and indices. Skinned primitives keep their bind-pose
//! positions (the mesh as authored), which is what a collider wants.

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;
use velay_core::mesh::MeshData;

/// The modification time of a file, or `None` when it doesn't exist (or the OS can't say).
pub fn file_stamp(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Resolves an asset key (`assets/forge/ground.glb`) against the project root, as the renderer
/// does. Absolute keys and a missing root leave the key as is.
pub fn resolve(root: Option<&Path>, key: &str) -> PathBuf {
    match root {
        Some(r) => r.join(key),
        None => PathBuf::from(key),
    }
}

struct Entry {
    stamp: Option<SystemTime>,
    mesh: Result<Arc<MeshData>, String>,
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Entry>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Entry>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Loads the mesh of a `.glb`/`.gltf` file, from the process-wide cache when the file hasn't
/// changed since it was last read. Errors (missing file, bad glTF) are cached the same way, so a
/// broken asset costs one `stat` per call, not a parse.
pub fn load_mesh(path: &Path) -> Result<Arc<MeshData>> {
    let stamp = file_stamp(path);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = c.get(path)
        && e.stamp == stamp
    {
        return e.mesh.clone().map_err(|s| anyhow!(s));
    }
    let mesh = if stamp.is_none() {
        Err(format!("asset file not found: {}", path.display()))
    } else {
        load_gltf_mesh(path).map(Arc::new).map_err(|e| format!("{e:#}"))
    };
    if let Err(e) = &mesh {
        log::warn!("{e}");
    }
    c.insert(path.to_path_buf(), Entry { stamp, mesh: mesh.clone() });
    mesh.map_err(|s| anyhow!(s))
}

/// Reads and parses a glTF file without the cache. Buffers with relative URIs resolve next to it.
pub fn load_gltf_mesh(path: &Path) -> Result<MeshData> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    mesh_from_gltf_bytes(&bytes, path.parent()).with_context(|| format!("bad glTF {}", path.display()))
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest.split_once(";base64,").ok_or_else(|| anyhow!("unsupported data URI"))?;
        return base64::engine::general_purpose::STANDARD.decode(data).context("bad base64 in data URI");
    }
    let decoded = uri.replace("%20", " ");
    let p = base.map(|b| b.join(&decoded)).unwrap_or_else(|| decoded.clone().into());
    std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))
}

/// Rewrites what the `gltf` crate can't parse into plain glTF, and returns the input untouched
/// when there is nothing to rewrite. Today that is `EXT_texture_webp`: generators such as
/// TRELLIS.2 name a texture's image only inside the extension and mark it required, which the
/// parser rejects. The extension's image becomes the texture's `source` (the renderer decodes
/// WebP), and the extension is dropped from `extensionsRequired`. Works on `.glb` and `.gltf`.
pub fn normalize_gltf(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    use std::borrow::Cow;
    let glb = bytes.len() >= 20 && &bytes[0..4] == b"glTF";
    let json_len = if glb { u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize } else { bytes.len() };
    let json_end = if glb { 20 + json_len } else { json_len };
    let Some(json) = bytes.get(if glb { 20 } else { 0 }..json_end) else { return Cow::Borrowed(bytes) };
    if !json.windows(16).any(|w| w == b"EXT_texture_webp") {
        return Cow::Borrowed(bytes);
    }
    let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(json) else { return Cow::Borrowed(bytes) };
    let mut changed = false;
    if let Some(textures) = v.get_mut("textures").and_then(|t| t.as_array_mut()) {
        for t in textures {
            if t.get("source").is_none()
                && let Some(src) = t.pointer("/extensions/EXT_texture_webp/source").cloned()
            {
                t["source"] = src;
                changed = true;
            }
        }
    }
    if let Some(req) = v.get_mut("extensionsRequired").and_then(|r| r.as_array_mut()) {
        let before = req.len();
        req.retain(|e| e != "EXT_texture_webp");
        changed |= req.len() != before;
    }
    if !changed {
        return Cow::Borrowed(bytes);
    }
    let mut text = serde_json::to_vec(&v).expect("JSON values serialize");
    if !glb {
        return Cow::Owned(text);
    }
    // GLB chunks stay 4-byte aligned: the JSON chunk is padded with spaces.
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let rest = &bytes[json_end..];
    let total = 12 + 8 + text.len() + rest.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&bytes[0..8]);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(rest);
    Cow::Owned(out)
}

/// Parses glTF/GLB bytes into one merged mesh. `base` is where relative buffer URIs resolve.
pub fn mesh_from_gltf_bytes(bytes: &[u8], base: Option<&Path>) -> Result<MeshData> {
    let bytes = normalize_gltf(bytes);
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
    let get = |b: gltf::Buffer<'_>| buffers.get(b.index()).map(|v| v.as_slice());

    let n_nodes = doc.nodes().len();
    let mut has_parent = vec![false; n_nodes];
    for n in doc.nodes() {
        for c in n.children() {
            has_parent[c.index()] = true;
        }
    }
    let roots: Vec<gltf::Node<'_>> = match doc.default_scene().or_else(|| doc.scenes().next()) {
        Some(s) => s.nodes().collect(),
        None => doc.nodes().filter(|n| !has_parent[n.index()]).collect(),
    };
    // Depth-first in document order, so the merged mesh is the same every load.
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = roots.into_iter().rev().map(|n| (n, Mat4::IDENTITY)).collect();
    let mut seen = vec![false; n_nodes];
    let mut out = MeshData::default();
    while let Some((node, pm)) = stack.pop() {
        if std::mem::replace(&mut seen[node.index()], true) {
            continue; // malformed graphs can share children
        }
        let m = pm * Mat4::from_cols_array_2d(&node.transform().matrix());
        let children: Vec<_> = node.children().collect();
        for c in children.into_iter().rev() {
            stack.push((c, m));
        }
        let Some(mesh) = node.mesh() else { continue };
        // Skinned meshes ignore their node transform (glTF spec); their bind pose is the shape.
        let g = if node.skin().is_some() { Mat4::IDENTITY } else { m };
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let r = prim.reader(get);
            let Some(pos) = r.read_positions() else { continue };
            let positions: Vec<[f32; 3]> = pos.map(|p| g.transform_point3(Vec3::from_array(p)).to_array()).collect();
            let n = positions.len();
            let mut indices: Vec<u32> = match r.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..n as u32).collect(),
            };
            if indices.iter().any(|&i| i as usize >= n) {
                bail!("primitive index out of range in mesh {}", mesh.index());
            }
            indices.truncate(indices.len() / 3 * 3);
            if g.determinant() < 0.0 {
                for t in indices.as_chunks_mut::<3>().0 {
                    t.swap(1, 2);
                }
            }
            let nm = glam::Mat3::from_mat4(g).inverse().transpose();
            let normals: Vec<[f32; 3]> = match r.read_normals() {
                Some(nr) => nr.map(|v| (nm * Vec3::from_array(v)).normalize_or(Vec3::Y).to_array()).collect(),
                None => Vec::new(),
            };
            let base = out.positions.len() as u32;
            let had_normals = out.normals.len() == out.positions.len();
            out.positions.extend_from_slice(&positions);
            if had_normals && normals.len() == n {
                out.normals.extend_from_slice(&normals);
            } else {
                out.normals.clear();
            }
            out.indices.extend(indices.iter().map(|i| i + base));
        }
    }
    if out.indices.is_empty() {
        bail!("no triangle meshes in the scene");
    }
    if out.normals.len() != out.positions.len() {
        out.recompute_normals();
    }
    Ok(out)
}

/// Encodes a mesh's positions and indices as a minimal GLB (one node, one primitive, no
/// material). For tests and tools that need a real file on disk.
pub fn glb_from_mesh(mesh: &MeshData) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    for p in &mesh.positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len();
    for i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - pos_len;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let (lo, hi) = mesh.bounds();
    let json = serde_json::json!({
        "asset": {"version": "2.0", "generator": "velay_assets"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len, "byteLength": idx_len, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": mesh.positions.len(), "type": "VEC3",
             "min": lo.to_array(), "max": hi.to_array()},
            {"bufferView": 1, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR"},
        ],
    });
    let mut js = serde_json::to_vec(&json).expect("json");
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

/// MikkTSpace tangents for an indexed triangle mesh, one per vertex (the layout of
/// [`MeshData::tangents`]). This is the tangent basis normal-map bakers assume, so maps baked
/// elsewhere line up. Where vertices are shared between faces that disagree, the face tangents
/// are averaged; a mesh without usable UVs gets an arbitrary basis around its normals, which is
/// harmless because a flat normal map ignores it.
pub fn generate_tangents(mesh: &MeshData) -> Vec<[f32; 4]> {
    struct Geo<'a> {
        m: &'a MeshData,
        acc: Vec<[f32; 4]>,
    }
    impl Geo<'_> {
        fn vertex(&self, face: usize, vert: usize) -> usize {
            self.m.indices[face * 3 + vert] as usize
        }
    }
    impl bevy_mikktspace::Geometry for Geo<'_> {
        fn num_faces(&self) -> usize {
            self.m.indices.len() / 3
        }
        fn num_vertices_of_face(&self, _face: usize) -> usize {
            3
        }
        fn position(&self, face: usize, vert: usize) -> [f32; 3] {
            self.m.positions[self.vertex(face, vert)]
        }
        fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
            self.m.normals.get(self.vertex(face, vert)).copied().unwrap_or([0.0, 1.0, 0.0])
        }
        fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
            self.m.uvs.get(self.vertex(face, vert)).copied().unwrap_or([0.0; 2])
        }
        fn set_tangent(&mut self, ts: Option<bevy_mikktspace::TangentSpace>, face: usize, vert: usize) {
            let Some(ts) = ts else { return };
            let t = ts.tangent_encoded();
            let a = &mut self.acc[self.m.indices[face * 3 + vert] as usize];
            for k in 0..3 {
                a[k] += t[k];
            }
            a[3] += t[3];
        }
    }
    let n = mesh.positions.len();
    let mut geo = Geo { m: mesh, acc: vec![[0.0; 4]; n] };
    if mesh.indices.iter().all(|&i| (i as usize) < n) && bevy_mikktspace::generate_tangents(&mut geo).is_err() {
        geo.acc = vec![[0.0; 4]; n];
    }
    geo.acc
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let nrm = Vec3::from_array(mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]));
            let mut t = Vec3::new(a[0], a[1], a[2]);
            t -= nrm * nrm.dot(t);
            if t.length_squared() < 1e-12 {
                // Any direction perpendicular to the normal.
                t = nrm.any_orthonormal_vector();
            }
            let w = if a[3] < 0.0 { -1.0 } else { 1.0 };
            let t = t.normalize_or(Vec3::X);
            [t.x, t.y, t.z, w]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tangents_follow_u_and_stay_perpendicular() {
        let mut quad = velay_core::mesh::plane(glam::Vec2::new(2.0, 2.0));
        quad.tangents = generate_tangents(&quad);
        assert_eq!(quad.tangents.len(), quad.positions.len());
        for (t, nrm) in quad.tangents.iter().zip(&quad.normals) {
            let tv = Vec3::new(t[0], t[1], t[2]);
            assert!((tv.length() - 1.0).abs() < 1e-4, "{t:?}");
            assert!(tv.dot(Vec3::from_array(*nrm)).abs() < 1e-4, "{t:?}");
            // The plane's U runs along +X.
            assert!(tv.x > 0.99, "{t:?}");
            assert!(t[3].abs() == 1.0);
        }
        // A mesh with no UVs still gets a valid, perpendicular basis.
        let mut blob = velay_core::mesh::uv_sphere(1.0, 8, 4);
        blob.uvs = vec![[0.0; 2]; blob.positions.len()];
        for (t, nrm) in generate_tangents(&blob).iter().zip(&blob.normals) {
            let tv = Vec3::new(t[0], t[1], t[2]);
            assert!((tv.length() - 1.0).abs() < 1e-3 && tv.dot(Vec3::from_array(*nrm)).abs() < 1e-3);
        }
    }

    #[test]
    fn glb_round_trip_and_cache_reloads_on_change() {
        let cube = velay_core::mesh::cube(Vec3::splat(2.0));
        let bytes = glb_from_mesh(&cube);
        let m = mesh_from_gltf_bytes(&bytes, None).unwrap();
        assert_eq!(m.positions, cube.positions);
        assert_eq!(m.indices, cube.indices);
        assert_eq!(m.normals.len(), m.positions.len());

        let dir = std::env::temp_dir().join(format!("velay_assets_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cube.glb");
        std::fs::write(&path, &bytes).unwrap();
        let a = load_mesh(&path).unwrap();
        let b = load_mesh(&path).unwrap();
        assert!(Arc::ptr_eq(&a, &b), "unchanged file comes from the cache");

        let big = velay_core::mesh::cube(Vec3::splat(4.0));
        std::fs::write(&path, glb_from_mesh(&big)).unwrap();
        // Make sure the stamp differs even on filesystems with coarse times.
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(later).unwrap();
        let c = load_mesh(&path).unwrap();
        assert_eq!(c.bounds().1, Vec3::splat(2.0), "edited file is re-read");
        assert!(load_mesh(&dir.join("missing.glb")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn webp_textures_named_only_in_their_extension_parse() {
        let json = br#"{"asset":{"version":"2.0"},"extensionsUsed":["EXT_texture_webp"],"extensionsRequired":["EXT_texture_webp"],"images":[{"uri":"a.webp"}],"textures":[{"extensions":{"EXT_texture_webp":{"source":0}}}]}"#;
        assert!(gltf::Gltf::from_slice(json).is_err(), "the parser rejects it as written");
        let fixed = super::normalize_gltf(json);
        let doc = gltf::Gltf::from_slice(&fixed).expect("parses once normalized").document;
        assert_eq!(doc.textures().next().unwrap().source().index(), 0);
        // The same document inside a GLB, with a binary chunk after it that must survive.
        let mut glb = Vec::new();
        let mut j = json.to_vec();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let bin = [1u8, 2, 3, 4];
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((12 + 8 + j.len() + 8 + 4) as u32).to_le_bytes());
        glb.extend_from_slice(&(j.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&j);
        glb.extend_from_slice(&4u32.to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        let fixed = super::normalize_gltf(&glb);
        let g = gltf::Gltf::from_slice(&fixed).expect("GLB parses once normalized");
        assert_eq!(g.blob.as_deref(), Some(&bin[..]));
        assert_eq!(u32::from_le_bytes(fixed[8..12].try_into().unwrap()) as usize, fixed.len());
        // Files without the extension come back untouched (no copy).
        assert!(matches!(super::normalize_gltf(b"{}"), std::borrow::Cow::Borrowed(_)));
    }
}
