//! [`LocalSave`] on disk: loaded into the world before the game's first tick, written back
//! (atomically, through a temporary file) whenever the values change.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use velay_core::{LocalSave, Op, World};

/// One world's save file.
pub struct SaveFile {
    path: Option<PathBuf>,
    seen: Option<BTreeMap<String, Value>>,
}

impl SaveFile {
    /// A save at `path` (`None` keeps the save in memory only, e.g. on a platform without a
    /// writable folder).
    pub fn at(path: Option<PathBuf>) -> SaveFile {
        SaveFile { path, seen: None }
    }

    /// The save for game `name` in the platform's per-user data folder:
    /// `~/Library/Application Support/<name>/save.json` on Apple platforms,
    /// `$XDG_DATA_HOME/<name>` (or `~/.local/share/<name>`) on Linux, `%APPDATA%\\<name>` on
    /// Windows.
    pub fn for_game(name: &str) -> SaveFile {
        SaveFile::at(data_dir().map(|d| d.join(name).join("save.json")))
    }

    /// The file it reads and writes.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Loads the file into the world's `LocalSave` (once), then writes changes back. Returns the
    /// ops it applied (only the load), for recording.
    pub fn pump(&mut self, world: &mut World) -> Vec<Op> {
        let Some((e, save)) = world.view::<LocalSave>().iter().next().map(|(e, s)| (e, s.clone())) else {
            return Vec::new();
        };
        if !save.loaded {
            let mut values = save.values.clone();
            if let Some(disk) = self.path.as_deref().and_then(read) {
                // What the game set before the load (defaults) gives way to what was saved.
                values.extend(disk);
            }
            let install_id = match values.get(INSTALL_KEY).and_then(Value::as_str) {
                Some(id) if !id.is_empty() => id.to_string(),
                _ => new_id(),
            };
            values.insert(INSTALL_KEY.into(), json!(install_id));
            let ops = vec![Op::Set {
                entity: e.into(),
                component: "LocalSave".into(),
                value: json!({"values": values, "loaded": true, "install_id": install_id}),
            }];
            self.seen = Some(values);
            return match velay_core::ops::apply_batch(world, &ops) {
                Ok(_) => ops,
                Err(err) => {
                    log::warn!("local save couldn't be loaded: {err}");
                    Vec::new()
                }
            };
        }
        if self.seen.as_ref() != Some(&save.values) {
            if let Some(p) = &self.path
                && let Err(err) = write(p, &save.values)
            {
                log::warn!("local save couldn't be written to {}: {err}", p.display());
            }
            self.seen = Some(save.values);
        }
        Vec::new()
    }
}

/// Where the install id is kept in the file.
const INSTALL_KEY: &str = "_install_id";

/// 128 random bits as hex, from the OS-seeded hasher keys, the clock and the process id.
fn new_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::new();
    for i in 0..2u64 {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        h.write_u32(std::process::id());
        h.write_u64(i);
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

fn read(path: &Path) -> Option<BTreeMap<String, Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str(&text) {
        Ok(v) => Some(v),
        Err(e) => {
            log::warn!("local save {} isn't JSON ({e}); starting empty", path.display());
            None
        }
    }
}

fn write(path: &Path, values: &BTreeMap<String, Value>) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(values)?)?;
    std::fs::rename(tmp, path)
}

fn data_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(target_vendor = "apple") {
        env("HOME").map(|h| h.join("Library/Application Support"))
    } else if cfg!(windows) {
        env("APPDATA")
    } else {
        env("XDG_DATA_HOME").or_else(|| env("HOME").map(|h| h.join(".local/share")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_once_then_writes_changes() {
        let dir = std::env::temp_dir().join(format!("velay_save_{}", std::process::id()));
        let path = dir.join("save.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, r#"{"device":"abc","volume":0.5}"#).unwrap();

        let mut w = World::new();
        let e = w.spawn();
        let defaults = [("volume".to_string(), json!(1.0)), ("theme".to_string(), json!("day"))];
        w.insert(e, LocalSave { values: defaults.into(), ..Default::default() });
        let mut f = SaveFile::at(Some(path.clone()));
        assert_eq!(f.pump(&mut w).len(), 1, "the load is one op");
        let s = w.get::<LocalSave>(e).unwrap();
        assert!(s.loaded);
        assert_eq!(s.values["device"], "abc");
        assert_eq!(s.values["volume"], 0.5, "saved beats default");
        assert_eq!(s.values["theme"], "day", "defaults stay for what wasn't saved");
        assert_eq!(s.install_id.len(), 32, "an install id is made once");
        let id = s.install_id.clone();

        let mut s = s;
        s.values.insert("volume".into(), json!(0.25));
        w.insert(e, s);
        assert!(f.pump(&mut w).is_empty(), "writing isn't an op");
        let disk: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(disk["volume"], 0.25);
        assert_eq!(disk["_install_id"], id.as_str(), "kept with the save");
        let mut w2 = World::new();
        let e2 = w2.spawn();
        w2.insert(e2, LocalSave::default());
        SaveFile::at(Some(path.clone())).pump(&mut w2);
        assert_eq!(w2.get::<LocalSave>(e2).unwrap().install_id, id, "the next launch has the same id");
        std::fs::remove_dir_all(dir).ok();
    }
}
