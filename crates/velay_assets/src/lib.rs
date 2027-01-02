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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;
use velay_core::heights::Heights;
use velay_core::mesh::MeshData;

// The asset file layer. Every loader reads through [`read`] and [`file_stamp`]: files put in
// memory ([`put`]) first, then the disk. In the browser there is no disk: a miss asks the host's
// fetcher ([`set_fetcher`]) for the file and reports it missing until it arrives; it then gets
// a stamp, so the loaders' usual change check picks it up (assets stream in after the first
// frame instead of being downloaded up front).

struct Stored {
    bytes: Arc<Vec<u8>>,
    /// When it was put, as a stamp the change checks compare.
    stamp: SystemTime,
}

type Fetcher = Box<dyn Fn(&Path) + Send + Sync>;

#[derive(Default)]
struct Files {
    stored: HashMap<PathBuf, Stored>,
    /// Asked of the fetcher already (each path once).
    asked: std::collections::HashSet<PathBuf>,
    /// What the fetcher couldn't get.
    lost: std::collections::HashSet<PathBuf>,
    fetcher: Option<Fetcher>,
    puts: u64,
}

fn files() -> &'static Mutex<Files> {
    static FILES: OnceLock<Mutex<Files>> = OnceLock::new();
    FILES.get_or_init(Default::default)
}

/// Keeps a file's bytes in memory under `path` (as [`resolve`] spells it), for every loader.
/// The web player puts what it fetches here; tests and tools can too.
pub fn put(path: impl Into<PathBuf>, bytes: Vec<u8>) {
    let mut f = files().lock().unwrap_or_else(|e| e.into_inner());
    f.puts += 1;
    let stamp = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(f.puts);
    let path = path.into();
    f.lost.remove(&path);
    f.stored.insert(path, Stored { bytes: Arc::new(bytes), stamp });
}

/// Says that the file asked of the fetcher isn't coming: [`read`] then answers `NotFound`, and
/// what waited for it goes on without. ([`put`] still brings it.)
pub fn lost(path: impl Into<PathBuf>) {
    files().lock().unwrap_or_else(|e| e.into_inner()).lost.insert(path.into());
}

/// Sets what a miss asks for the file (the web player fetches it over HTTP and [`put`]s it, or
/// says it is [`lost`]).
/// Each path is asked once.
pub fn set_fetcher(fetch: impl Fn(&Path) + Send + Sync + 'static) {
    files().lock().unwrap_or_else(|e| e.into_inner()).fetcher = Some(Box::new(fetch));
}

/// Asks the fetcher for `path` once; true while the file may still come.
fn ask(path: &Path) -> bool {
    let mut f = files().lock().unwrap_or_else(|e| e.into_inner());
    if f.fetcher.is_none() || f.lost.contains(path) {
        return false;
    }
    if f.asked.insert(path.to_path_buf())
        && let Some(fetch) = &f.fetcher
    {
        fetch(path);
    }
    true
}

/// A file's bytes: from memory, else the disk (natively), else asked of the fetcher (an error
/// of kind `WouldBlock` while it is on its way).
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    if let Some(s) = files().lock().unwrap_or_else(|e| e.into_inner()).stored.get(path) {
        return Ok(s.bytes.as_ref().clone());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let disk = std::fs::read(path);
        if disk.is_ok() || !ask(path) {
            return disk;
        }
    }
    #[cfg(target_arch = "wasm32")]
    if !ask(path) {
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound, format!("{} isn't loaded", path.display())));
    }
    Err(std::io::Error::new(std::io::ErrorKind::WouldBlock, format!("fetching {}", path.display())))
}

/// The modification time of a file (or when it was put in memory), or `None` when it doesn't
/// exist yet (or the OS can't say).
pub fn file_stamp(path: &Path) -> Option<SystemTime> {
    if let Some(s) = files().lock().unwrap_or_else(|e| e.into_inner()).stored.get(path) {
        return Some(s.stamp);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(t) = std::fs::metadata(path).and_then(|m| m.modified()) {
        return Some(t);
    }
    ask(path);
    None
}

static LISTING: std::sync::RwLock<Vec<String>> = std::sync::RwLock::new(Vec::new());

/// The project's files (paths relative to the project, `assets/cards/topsy/Ah.png`), for
/// [`list_dir`] where there is no disk to list (the web player loads the export's manifest).
pub fn set_listing(files: Vec<String>) {
    if let Ok(mut l) = LISTING.write() {
        *l = files;
    }
}

/// What's in a project folder (`assets/cards`): each entry's name and whether it's a folder,
/// sorted. From the disk natively; from the export's listing on the web (or when the folder
/// isn't on disk). Empty when the folder is unknown.
pub fn list_dir(root: Option<&Path>, dir: &str) -> Vec<(String, bool)> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(r) = std::fs::read_dir(resolve(root, dir)) {
        let mut out: Vec<(String, bool)> =
            r.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path().is_dir())).collect();
        out.sort();
        return out;
    }
    let _ = root;
    let prefix = format!("{}/", dir.trim_end_matches('/'));
    let mut out = std::collections::BTreeMap::new();
    for f in LISTING.read().map(|l| l.clone()).unwrap_or_default() {
        if let Some(rest) = f.strip_prefix(&prefix) {
            match rest.split_once('/') {
                Some((folder, _)) => out.insert(folder.to_string(), true),
                None => out.insert(rest.to_string(), false),
            };
        }
    }
    out.into_iter().collect()
}

/// An image file's pixel size, read from its header.
pub fn image_size(path: &Path) -> Option<(u32, u32)> {
    let bytes = read(path).ok()?;
    image_header_size(&bytes)
}

/// The pixel size in a PNG, JPEG or WebP header, without decoding the image.
fn image_header_size(b: &[u8]) -> Option<(u32, u32)> {
    let be32 = |i: usize| Some(u32::from_be_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let le16 = |i: usize| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?) as u32);
    if b.starts_with(b"\x89PNG") {
        return Some((be32(16)?, be32(20)?));
    }
    if b.starts_with(b"RIFF") && b.get(8..12) == Some(b"WEBP") {
        return match b.get(12..16)? {
            b"VP8X" => {
                let le24 = |i: usize| Some(u32::from_le_bytes([*b.get(i)?, *b.get(i + 1)?, *b.get(i + 2)?, 0]));
                Some((le24(24)? + 1, le24(27)? + 1))
            }
            b"VP8L" => {
                let bits = u32::from_le_bytes(b.get(21..25)?.try_into().ok()?);
                Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
            }
            b"VP8 " => Some((le16(26)? & 0x3fff, le16(28)? & 0x3fff)),
            _ => None,
        };
    }
    if b.starts_with(&[0xff, 0xd8]) {
        // Walk the JPEG segments to a start-of-frame marker.
        let mut i = 2;
        while i + 9 < b.len() {
            if b[i] != 0xff {
                return None;
            }
            let marker = b[i + 1];
            let len = u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
            if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
                let h = u16::from_be_bytes([b[i + 5], b[i + 6]]) as u32;
                let w = u16::from_be_bytes([b[i + 7], b[i + 8]]) as u32;
                return Some((w, h));
            }
            i += 2 + len;
        }
    }
    None
}

/// The prefix of a key in the player's own content folder (downloaded art, made at run time):
/// `user://cosmetics/cards/suprematist/Ah.webp`.
pub const USER: &str = "user://";

static USER_ROOT: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// Sets the folder `user://` keys resolve in (the host sets it beside the game's save: the
/// per-user data folder on a device, the project's `.velay/user` while developing).
pub fn set_user_root(dir: PathBuf) {
    if let Ok(mut r) = USER_ROOT.write() {
        *r = Some(dir);
    }
}

/// The folder `user://` keys resolve in, if one is set.
pub fn user_root() -> Option<PathBuf> {
    USER_ROOT.read().ok().and_then(|r| r.clone())
}

/// Resolves an asset key (`assets/forge/ground.glb`) against the project root, as the renderer
/// does. A `user://` key resolves in [`user_root`] (or, before one is set, the project's
/// `.velay/user`). Absolute keys and a missing root leave the key as is.
pub fn resolve(root: Option<&Path>, key: &str) -> PathBuf {
    if let Some(rest) = key.strip_prefix(USER) {
        if let Some(u) = user_root() {
            return u.join(rest);
        }
        return match root {
            Some(r) => r.join(".velay/user").join(rest),
            None => PathBuf::from(".velay/user").join(rest),
        };
    }
    match root {
        Some(r) => r.join(key),
        None => PathBuf::from(key),
    }
}

struct Entry {
    stamp: Option<SystemTime>,
    mesh: Result<Arc<MeshData>, String>,
    /// The count of [`ASKED`] when it was last asked for.
    asked: u64,
}

/// How often a mesh was asked for.
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static WATCH: AtomicBool = AtomicBool::new(true);

/// Whether files can change while the process runs (default on): an editor's or a development
/// build's hot reload, or the web's late arrivals; a file is then looked at on every use, so an
/// edit is seen at once. Off (a shipped native game), a file once read is trusted and never
/// looked at again: picking reads the mesh of every visible entity each tick a pointer is down,
/// and on an iPhone the stamp of every garden piece, read that often, was most of a tick
/// (2026-12-19).
pub fn set_watch_files(on: bool) {
    WATCH.store(on, Ordering::Relaxed);
}

/// See [`set_watch_files`].
pub fn watching_files() -> bool {
    WATCH.load(Ordering::Relaxed)
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Entry>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Entry>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Loads the mesh of a `.glb`/`.gltf` file, from the process-wide cache when the file hasn't
/// changed since it was last read. Errors (missing file, bad glTF) are cached the same way, so a
/// broken asset costs one `stat` per call, not a parse.
pub fn load_mesh(path: &Path) -> Result<Arc<MeshData>> {
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if !watching_files()
        && let Some(e) = cache().lock().unwrap_or_else(|e| e.into_inner()).get_mut(path)
    {
        e.asked = asked;
        return e.mesh.clone().map_err(|s| anyhow!(s));
    }
    let stamp = file_stamp(path);
    if let Some(e) = cache().lock().unwrap_or_else(|e| e.into_inner()).get_mut(path)
        && e.stamp == stamp
    {
        e.asked = asked;
        return e.mesh.clone().map_err(|s| anyhow!(s));
    }
    // (Read with the cache open to others: a level being read ahead mustn't hold up a tick that wants what is here.)
    let mesh = if stamp.is_none() {
        Err(format!("asset file not found: {}", path.display()))
    } else {
        load_gltf_mesh(path).map(Arc::new).map_err(|e| format!("{e:#}"))
    };
    if let Err(e) = &mesh {
        log::warn!("{e}");
    }
    cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(path.to_path_buf(), Entry { stamp, mesh: mesh.clone(), asked });
    mesh.map_err(|s| anyhow!(s))
}

/// Forgets meshes [`load_mesh`] keeps that nobody holds, the one not asked for the longest first, until those kept
/// take at most `most` bytes. One asked for again is read again.
pub fn forget_meshes_over(most: usize) {
    let bytes = |m: &MeshData| {
        std::mem::size_of_val(&m.positions[..])
            + std::mem::size_of_val(&m.normals[..])
            + std::mem::size_of_val(&m.uvs[..])
            + std::mem::size_of_val(&m.indices[..])
    };
    let mut cache = cache().lock().unwrap_or_else(|e| e.into_inner());
    let mut held: usize = cache.values().filter_map(|e| e.mesh.as_ref().ok()).map(|m| bytes(m)).sum();
    if held <= most {
        return;
    }
    let mut idle: Vec<(u64, PathBuf, usize)> = (cache.iter())
        .filter_map(|(p, e)| Some((e.asked, p.clone(), e.mesh.as_ref().ok().filter(|m| Arc::strong_count(m) == 1)?)))
        .map(|(asked, p, m)| (asked, p, bytes(m)))
        .collect();
    idle.sort_unstable();
    for (_, path, size) in idle {
        if held <= most {
            break;
        }
        cache.remove(&path);
        held -= size;
    }
}

/// The heights in a `Terrain.heights` file, from the process-wide cache when it hasn't changed since. At most
/// [`MOST_HEIGHTS`] are kept: past that, those not asked for the longest go.
pub fn heights(path: &Path) -> Result<Arc<Heights>> {
    struct Kept {
        stamp: Option<SystemTime>,
        /// `None` for a file that is no height file, which is told of once.
        heights: Option<Arc<Heights>>,
        asked: u64,
    }
    static KEPT: Mutex<(u64, std::collections::BTreeMap<PathBuf, Kept>)> =
        Mutex::new((0, std::collections::BTreeMap::new()));
    let lock = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let bad = || anyhow!("{} can't be read as heights", path.display());
    let stamp = file_stamp(path);
    {
        let mut kept = lock();
        kept.0 += 1;
        let now = kept.0;
        if let Some(k) = kept.1.get_mut(path).filter(|k| k.stamp == stamp) {
            k.asked = now;
            return k.heights.clone().ok_or_else(bad);
        }
    }
    let read = read(path).map_err(|e| e.to_string()).and_then(|b| Heights::from_bytes(&b)).map(Arc::new);
    if let Err(e) = &read {
        log::warn!("{}: {e}", path.display());
    }
    let mut kept = lock();
    let asked = kept.0;
    kept.1.insert(path.to_path_buf(), Kept { stamp, heights: read.clone().ok(), asked });
    while kept.1.len() > MOST_HEIGHTS {
        let Some(oldest) = kept.1.iter().min_by_key(|(_, k)| k.asked).map(|(p, _)| p.clone()) else { break };
        kept.1.remove(&oldest);
    }
    drop(kept);
    read.map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// How many height files are kept read.
const MOST_HEIGHTS: usize = 128;

/// Lets terrains read the height files they name. Whoever runs or draws a world calls it once; again does nothing.
pub fn read_heights_for_terrains() {
    velay_core::heights::set_reader(|root, key| heights(&resolve(root, key)).ok());
}

/// Reads and parses a glTF file without the cache. Buffers with relative URIs resolve next to it.
pub fn load_gltf_mesh(path: &Path) -> Result<MeshData> {
    let bytes = read(path).with_context(|| format!("cannot read {}", path.display()))?;
    mesh_from_gltf_bytes(&bytes, path.parent()).with_context(|| format!("bad glTF {}", path.display()))
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest.split_once(";base64,").ok_or_else(|| anyhow!("unsupported data URI"))?;
        return base64::engine::general_purpose::STANDARD.decode(data).context("bad base64 in data URI");
    }
    let decoded = uri.replace("%20", " ");
    let p = base.map(|b| b.join(&decoded)).unwrap_or_else(|| decoded.clone().into());
    read(&p).with_context(|| format!("cannot read {}", p.display()))
}

/// Texture extensions that name a texture's image only inside themselves.
const IMAGE_EXTENSIONS: [&str; 2] = ["EXT_texture_webp", "KHR_texture_basisu"];

/// Rewrites what the `gltf` crate can't parse into plain glTF, and returns the input untouched
/// when there is nothing to rewrite: texture extensions that name a texture's image only inside
/// themselves and are marked required, which the parser rejects. `EXT_texture_webp` (generators
/// such as TRELLIS.2) and `KHR_texture_basisu` (KTX2: an XR runtime's controller models). The
/// extension's image becomes the texture's `source`, and the extension is dropped from
/// `extensionsRequired`; an image the renderer can't decode leaves its material untextured.
/// Works on `.glb` and `.gltf`.
pub fn normalize_gltf(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    use std::borrow::Cow;
    let glb = bytes.len() >= 20 && &bytes[0..4] == b"glTF";
    let json_len = if glb { u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize } else { bytes.len() };
    let json_end = if glb { 20 + json_len } else { json_len };
    let Some(json) = bytes.get(if glb { 20 } else { 0 }..json_end) else { return Cow::Borrowed(bytes) };
    if !IMAGE_EXTENSIONS.iter().any(|x| json.windows(x.len()).any(|w| w == x.as_bytes())) {
        return Cow::Borrowed(bytes);
    }
    let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(json) else { return Cow::Borrowed(bytes) };
    let mut changed = false;
    if let Some(textures) = v.get_mut("textures").and_then(|t| t.as_array_mut()) {
        for t in textures {
            if t.get("source").is_none()
                && let Some(src) =
                    IMAGE_EXTENSIONS.iter().find_map(|x| t.pointer(&format!("/extensions/{x}/source")).cloned())
            {
                t["source"] = src;
                changed = true;
            }
        }
    }
    if let Some(req) = v.get_mut("extensionsRequired").and_then(|r| r.as_array_mut()) {
        let before = req.len();
        req.retain(|e| !IMAGE_EXTENSIONS.iter().any(|x| e == x));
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
            // (A primitive without colours is white.)
            let colors: Vec<[f32; 3]> = r.read_colors(0).map(|c| c.into_rgb_f32().collect()).unwrap_or_default();
            if colors.len() == n || !out.colors.is_empty() {
                out.colors.resize(out.positions.len(), [1.0; 3]);
                out.colors.extend(if colors.len() == n { colors } else { vec![[1.0; 3]; n] });
            }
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

        // Not watching (a shipped game), a file once read is trusted: an edit isn't looked for.
        // (In this test rather than its own: the switch is process-wide, and tests run at once.)
        set_watch_files(false);
        std::fs::write(&path, glb_from_mesh(&cube)).unwrap();
        let even_later = SystemTime::now() + std::time::Duration::from_secs(10);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(even_later).unwrap();
        let d = load_mesh(&path).unwrap();
        set_watch_files(true);
        assert!(Arc::ptr_eq(&c, &d), "not watching, the cached mesh is used without looking at the file");
        assert_eq!(load_mesh(&path).unwrap().bounds().1, Vec3::splat(1.0), "watching again, the edit is seen");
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

#[cfg(test)]
mod file_tests {
    use super::*;

    #[test]
    fn put_files_read_first_and_get_a_stamp() {
        let p = PathBuf::from("no/such/dir/streamed.png");
        assert!(file_stamp(&p).is_none());
        // A 3 × 2 PNG header is enough for its size.
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend_from_slice(&3u32.to_be_bytes());
        png.extend_from_slice(&2u32.to_be_bytes());
        put(&p, png.clone());
        assert_eq!(read(&p).unwrap(), png);
        assert!(file_stamp(&p).is_some(), "a put file has a stamp, so loaders see it arrive");
        assert_eq!(image_size(&p), Some((3, 2)));
    }

    #[test]
    fn a_listing_answers_for_folders_not_on_disk() {
        set_listing(vec![
            "assets/zz_listed/a/1.png".into(),
            "assets/zz_listed/a/2.png".into(),
            "assets/zz_listed/b.png".into(),
        ]);
        assert_eq!(list_dir(None, "assets/zz_listed"), vec![("a".to_string(), true), ("b.png".to_string(), false)]);
        assert_eq!(
            list_dir(None, "assets/zz_listed/a/"),
            vec![("1.png".to_string(), false), ("2.png".to_string(), false)]
        );
        assert!(list_dir(None, "assets/zz_nowhere").is_empty());
    }

    #[test]
    fn image_sizes_come_from_headers() {
        // JPEG: SOI, then SOF0 with height 5 and width 7.
        let jpg = [0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x05, 0x00, 0x07, 0x03, 0, 0, 0, 0];
        assert_eq!(image_header_size(&jpg), Some((7, 5)));
        assert_eq!(image_header_size(b"nope"), None);
    }
}
