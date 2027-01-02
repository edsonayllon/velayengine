//! Where forged files go and how repeat requests are recognised.
//!
//! Every output lands in `<project>/assets/forge/<name>.<ext>`. The manifest
//! `assets/forge/forge.json` records, per name, the method and params that made it plus a hash
//! of the request. Asking for the same thing again returns the existing file without redoing
//! the work; changing any param rewrites the file in place, so a renderer watching the path
//! hot-reloads it.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Bumped when generators change output for the same params, so stale cache entries rebuild.
pub const FORGE_VERSION: &str = "forge-1";

/// One forged file, as recorded in the manifest and returned by `forge.list`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    /// The forge method that made it, e.g. `"forge.model"`.
    pub method: String,
    /// Project-relative path, e.g. `assets/forge/urn.glb`.
    pub path: String,
    /// Hash of the request (method + params + forge version).
    pub request_hash: String,
    /// Hash of the file bytes.
    pub content_hash: String,
    /// The params as given, so an agent can re-forge with tweaks.
    pub params: Value,
    /// Facts about the output (triangle count, bounds, clips...).
    #[serde(default)]
    pub info: Value,
}

/// The project's forge folder.
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// A store rooted at a project directory.
    pub fn new(project_root: &Path) -> Store {
        Store { root: project_root.to_path_buf() }
    }

    /// `<project>/assets/forge`.
    pub fn dir(&self) -> PathBuf {
        self.root.join("assets").join("forge")
    }

    fn manifest_path(&self) -> PathBuf {
        self.dir().join("forge.json")
    }

    /// Absolute path for a project-relative path.
    pub fn abs(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    /// Everything forged so far, keyed by name.
    pub fn manifest(&self) -> BTreeMap<String, Entry> {
        fs::read_to_string(self.manifest_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    fn save_manifest(&self, m: &BTreeMap<String, Entry>) -> Result<()> {
        fs::create_dir_all(self.dir())?;
        fs::write(self.manifest_path(), serde_json::to_string_pretty(m)?)?;
        Ok(())
    }

    /// The existing entry for `name` if it was made by exactly this request and its file is
    /// still on disk.
    pub fn cached(&self, name: &str, request_hash: &str) -> Option<Entry> {
        let e = self.manifest().remove(name)?;
        (e.request_hash == request_hash && self.abs(&e.path).is_file()).then_some(e)
    }

    /// Writes a file and records it.
    pub fn put(&self, name: &str, ext: &str, bytes: &[u8], req: &Request, info: Value) -> Result<Entry> {
        check_name(name)?;
        let rel = format!("assets/forge/{name}.{ext}");
        let abs = self.abs(&rel);
        fs::create_dir_all(abs.parent().unwrap())?;
        // Write then rename, so a watcher never reads a half-written file.
        let tmp = abs.with_extension(format!("{ext}.tmp"));
        fs::write(&tmp, bytes).with_context(|| format!("could not write {}", tmp.display()))?;
        fs::rename(&tmp, &abs)?;
        let entry = Entry {
            name: name.to_string(),
            method: req.method.clone(),
            path: rel,
            request_hash: req.hash.clone(),
            content_hash: blake3::hash(bytes).to_hex()[..16].to_string(),
            params: req.params.clone(),
            info,
        };
        let mut m = self.manifest();
        m.insert(name.to_string(), entry.clone());
        self.save_manifest(&m)?;
        Ok(entry)
    }
}

/// A forge request: the method, its params, and their hash.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub params: Value,
    pub hash: String,
}

impl Request {
    pub fn new(method: &str, params: &Value) -> Request {
        Request { method: method.to_string(), params: params.clone(), hash: request_hash(method, params) }
    }
}

/// Names become file names, so keep them portable.
pub fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        bail!(
            "name {name:?} must be 1-64 characters of letters, digits, '_' or '-' (it becomes assets/forge/<name>.glb)"
        );
    }
    Ok(())
}

/// Raised when a method makes something visibly different from the same params, so files made
/// before are made again when asked for. Kept per method, apart from [`FORGE_VERSION`]: that one
/// covers `forge.generate` too, whose results are paid for and must not be thrown away.
fn method_revision(method: &str) -> &'static str {
    match method {
        // 2: softer brow, nose and lips, shoulders that slope, open armholes, ragged beards.
        "forge.humanoid" => "2",
        // 2: the source's roughness, metal and relief come along.
        "forge.rig" => "2",
        _ => "",
    }
}

/// Hash of a request: stable across key order and runs.
pub fn request_hash(method: &str, params: &Value) -> String {
    let mut h = blake3::Hasher::new();
    h.update(FORGE_VERSION.as_bytes());
    h.update(method.as_bytes());
    h.update(method_revision(method).as_bytes());
    h.update(canonical(params).as_bytes());
    h.finalize().to_hex()[..16].to_string()
}

/// JSON with object keys sorted, so `{"a":1,"b":2}` and `{"b":2,"a":1}` hash the same.
pub fn canonical(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> =
                keys.iter().map(|k| format!("{}:{}", serde_json::to_string(k).unwrap(), canonical(&m[*k]))).collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canonical).collect::<Vec<_>>().join(",")),
        _ => v.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hash_ignores_key_order() {
        assert_eq!(request_hash("m", &json!({"a": 1, "b": [1, 2]})), request_hash("m", &json!({"b": [1, 2], "a": 1})));
        assert_ne!(request_hash("m", &json!({"a": 1})), request_hash("m", &json!({"a": 2})));
        // What was paid for keeps its hash, whatever the other methods' revisions do.
        assert_eq!(request_hash("forge.generate", &json!({"a": 1})), "4c506a45349f69a4");
    }

    #[test]
    fn put_then_cached() {
        let dir = std::env::temp_dir().join(format!("velay_store_{}", std::process::id()));
        let s = Store::new(&dir);
        let req = Request::new("forge.test", &json!({"x": 1}));
        let h = req.hash.clone();
        assert!(s.cached("thing", &h).is_none());
        let e = s.put("thing", "bin", b"hello", &req, Value::Null).unwrap();
        assert_eq!(e.path, "assets/forge/thing.bin");
        assert_eq!(s.cached("thing", &h).unwrap(), e);
        assert!(s.cached("thing", "other").is_none());
        assert!(check_name("../evil").is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
