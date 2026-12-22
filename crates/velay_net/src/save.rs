//! [`LocalSave`] on disk: loaded into the world before the game's first tick, written back
//! (atomically, through a temporary file) whenever the values change. Keys the game names in
//! [`LocalSave::files`] are files of their own beside the save, in the folder
//! [`LocalSave::folder`] names: another engine's save files, read and written in place.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use velay_core::{LocalSave, Op, World};

/// One world's save file.
pub struct SaveFile {
    path: Option<PathBuf>,
    /// The platform's data folder, for a save whose [`LocalSave::folder`] moves it (games opened
    /// with [`SaveFile::for_game`]).
    data_root: Option<PathBuf>,
    seen: Option<BTreeMap<String, Value>>,
    /// The preferences [`LocalSave::preferences`] are kept in: the app's own, or a named set
    /// ([`SaveFile::with_preferences`]).
    preferences: Option<String>,
    /// A fixed install id instead of a random one (playtests: the same script, the same world).
    fixed_id: Option<String>,
}

impl SaveFile {
    /// A save at `path` (`None` keeps the save in memory only, e.g. on a platform without a
    /// writable folder).
    pub fn at(path: Option<PathBuf>) -> SaveFile {
        // The player's own content (`user://` keys: downloads) lives beside the save.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = path.as_deref().and_then(Path::parent) {
            velay_assets::set_user_root(dir.join("user"));
        }
        SaveFile { path, data_root: None, seen: None, preferences: None, fixed_id: None }
    }

    /// A fresh install every time, kept in memory, with this install id: what a deterministic
    /// playtest of a game with a `LocalSave` runs on.
    pub fn ephemeral(install_id: &str) -> SaveFile {
        SaveFile { path: None, data_root: None, seen: None, preferences: None, fixed_id: Some(install_id.into()) }
    }

    /// Keeps [`LocalSave::preferences`] in the set named `suite` instead of the app's own (tests).
    pub fn with_preferences(mut self, suite: &str) -> SaveFile {
        self.preferences = Some(suite.into());
        self
    }

    /// The save for game `name` in the platform's per-user data folder:
    /// `~/Library/Application Support/<name>/save.json` on Apple platforms,
    /// `$XDG_DATA_HOME/<name>` (or `~/.local/share/<name>`) on Linux, `%APPDATA%\\<name>` on
    /// Windows, the app's own files on Android ([`set_data_dir`]). In the browser, the page's
    /// `localStorage` under `velay.save.<name>`. A [`LocalSave::folder`] puts it in that folder
    /// of the data folder instead.
    pub fn for_game(name: &str) -> SaveFile {
        #[cfg(target_arch = "wasm32")]
        return SaveFile::at(Some(PathBuf::from(name)));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let root = data_dir();
            let mut save = SaveFile::at(root.as_ref().map(|d| d.join(name).join("save.json")));
            save.data_root = root;
            save
        }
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
            self.use_folder(save.folder.as_deref());
            let mut values = save.values.clone();
            let disk = self.path.as_deref().and_then(read);
            let had_id = disk.as_ref().is_some_and(|d| d.contains_key(INSTALL_KEY));
            if let Some(disk) = disk {
                // What the game set before the load (defaults) gives way to what was saved.
                values.extend(disk);
            }
            let mut backups = BTreeMap::new();
            if let Some(dir) = self.dir() {
                for name in files_of(&save) {
                    if let Some(text) = read_text(&dir.join(name)) {
                        values.insert(name.clone(), Value::String(text));
                    }
                    if let Some(text) = read_text(&dir.join(format!("{name}.bak"))) {
                        backups.insert(name.clone(), text);
                    }
                }
            }
            let kept = self.preferences_of(&save);
            if !kept.is_empty() {
                values.extend(crate::preferences::read(self.preferences.as_deref(), kept));
            }
            let install_id = match (values.get(INSTALL_KEY).and_then(Value::as_str), &self.fixed_id) {
                (_, Some(fixed)) => fixed.clone(),
                (Some(id), None) if !id.is_empty() => id.to_string(),
                _ => new_id(),
            };
            values.insert(INSTALL_KEY.into(), json!(install_id));
            let loaded = LocalSave { values: values.clone(), loaded: true, install_id, backups, ..save.clone() };
            let ops = vec![Op::Set {
                entity: e.into(),
                component: "LocalSave".into(),
                value: serde_json::to_value(&loaded).expect("a save is JSON"),
            }];
            // A save kept in files of its own has nothing else to change for a long while: a new
            // install id goes to the save file on the next write rather than waiting for one.
            if !had_id && !(files_of(&save).is_empty() && kept.is_empty()) {
                values.remove(INSTALL_KEY);
            }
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
            let seen = self.seen.take().unwrap_or_default();
            let files = files_of(&save);
            if let Some(dir) = self.dir() {
                for name in files {
                    let result = match save.values.get(name) {
                        Some(v) if seen.get(name) != Some(v) => write_file(&dir, name, &text_of(v)),
                        None if seen.contains_key(name) => remove_file(&dir, name),
                        _ => Ok(()),
                    };
                    if let Err(err) = result {
                        log::warn!("local save couldn't write {name} in {}: {err}", dir.display());
                    }
                }
            }
            let kept = self.preferences_of(&save);
            for name in kept.iter().filter(|name| seen.get(*name) != save.values.get(*name)) {
                crate::preferences::write(self.preferences.as_deref(), name, save.values.get(name));
            }
            let rest = |m: &BTreeMap<String, Value>| -> BTreeMap<String, Value> {
                m.iter()
                    .filter(|(k, _)| !files.contains(k) && !kept.contains(k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            };
            let mine = rest(&save.values);
            if rest(&seen) != mine
                && let Some(p) = &self.path
                && let Err(err) = write(p, &mine)
            {
                log::warn!("local save couldn't be written to {}: {err}", p.display());
            }
            self.seen = Some(save.values);
        }
        Vec::new()
    }

    /// The keys kept in the platform's preferences: none where there are no preferences, nor for
    /// a save in memory only (a playtest must not read or change the player's).
    fn preferences_of<'a>(&self, save: &'a LocalSave) -> &'a [String] {
        let on = cfg!(target_vendor = "apple") && (self.path.is_some() || self.preferences.is_some());
        if on { &save.preferences } else { &[] }
    }

    /// Moves the save into `folder` of the platform's data folder (`for_game` saves only).
    fn use_folder(&mut self, folder: Option<&str>) {
        let (Some(folder), Some(root)) = (folder, &self.data_root) else { return };
        let dir = folder.split('/').filter(|p| !p.is_empty()).fold(root.clone(), |d, part| d.join(part));
        #[cfg(not(target_arch = "wasm32"))]
        velay_assets::set_user_root(dir.join("user"));
        self.path = Some(dir.join("save.json"));
    }

    /// The folder the save and its files are in, where files of their own are kept (not on the web).
    fn dir(&self) -> Option<PathBuf> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        self.path.as_deref().and_then(Path::parent).map(Path::to_path_buf)
    }
}

/// The keys kept as files of their own (none on the web).
fn files_of(save: &LocalSave) -> &[String] {
    if cfg!(target_arch = "wasm32") { &[] } else { &save.files }
}

/// A value as its file's text: a string as it is, anything else as JSON.
fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn read_text(path: &Path) -> Option<String> {
    if cfg!(target_arch = "wasm32") {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

/// Writes `dir/name` as Godot's `file_storage.gd` does: the new text goes to `<name>.tmp`, the
/// current file becomes `<name>.bak`, then the `.tmp` is renamed into place. A crash at any point
/// leaves the old file, or no file and the old one as the `.bak`.
fn write_file(dir: &Path, name: &str, text: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let target = dir.join(name);
    let temp = dir.join(format!("{name}.tmp"));
    let backup = dir.join(format!("{name}.bak"));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&temp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    if target.exists() {
        if backup.exists() {
            std::fs::remove_file(&backup)?;
        }
        std::fs::rename(&target, &backup)?;
    }
    std::fs::rename(temp, target)
}

/// Removes `dir/name`, its `.bak` and any unfinished `.tmp` (a game's "delete my data").
fn remove_file(dir: &Path, name: &str) -> std::io::Result<()> {
    for path in [dir.join(name), dir.join(format!("{name}.bak")), dir.join(format!("{name}.tmp"))] {
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// Where the install id is kept in the file.
const INSTALL_KEY: &str = "_install_id";

/// 128 random bits as hex, from the browser's `crypto` (the clock can't be read in wasm).
#[cfg(target_arch = "wasm32")]
fn new_id() -> String {
    let mut bytes = [0u8; 16];
    let filled = web_sys::window()
        .and_then(|w| w.crypto().ok())
        .is_some_and(|c| c.get_random_values_with_u8_array(&mut bytes).is_ok());
    if !filled {
        for b in &mut bytes {
            *b = (js_sys::Math::random() * 256.0) as u8;
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 128 random bits as hex, from the OS-seeded hasher keys, the clock and the process id.
#[cfg(not(target_arch = "wasm32"))]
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

/// The page's `localStorage`, where a web save lives.
#[cfg(target_arch = "wasm32")]
fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

fn read(path: &Path) -> Option<BTreeMap<String, Value>> {
    #[cfg(target_arch = "wasm32")]
    let text = storage()?.get_item(&format!("velay.save.{}", path.display())).ok()??;
    #[cfg(not(target_arch = "wasm32"))]
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str(&text) {
        Ok(v) => Some(v),
        Err(e) => {
            log::warn!("local save {} isn't JSON ({e}); starting empty", path.display());
            None
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn write(path: &Path, values: &BTreeMap<String, Value>) -> std::io::Result<()> {
    let text = serde_json::to_string(values)?;
    let key = format!("velay.save.{}", path.display());
    storage()
        .ok_or_else(|| std::io::Error::other("no localStorage"))?
        .set_item(&key, &text)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))
}

#[cfg(not(target_arch = "wasm32"))]
fn write(path: &Path, values: &BTreeMap<String, Value>) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(values)?)?;
    std::fs::rename(tmp, path)
}

/// The platform's data folder where the environment doesn't name one: an Android app's own files
/// (`internal_data_path`, which the player sets before the game starts). Set once; later calls
/// are ignored.
pub fn set_data_dir(path: PathBuf) {
    let _ = DATA_DIR.set(path);
}

static DATA_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
fn data_dir() -> Option<PathBuf> {
    if let Some(dir) = DATA_DIR.get() {
        return Some(dir.clone());
    }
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

    /// A save kept in another engine's files: they load as they are, writes go through `.tmp` and
    /// keep a `.bak`, removing a key deletes its files, and the rest stays in `save.json`.
    #[test]
    fn keeps_named_keys_as_files_of_their_own() {
        let dir = std::env::temp_dir().join(format!("velay_save_files_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let progress = r#"{"schema":1,"solved":{}}"#;
        std::fs::write(dir.join("progress.json"), progress).unwrap();
        std::fs::write(dir.join("progress.json.bak"), r#"{"schema":1}"#).unwrap();
        std::fs::write(dir.join("settings.json"), "{}").unwrap();
        let files = vec!["progress.json".to_string(), "settings.json".to_string(), "platform.json".to_string()];

        let mut w = World::new();
        let e = w.spawn();
        w.insert(
            e,
            LocalSave { files: files.clone(), folder: Some("ignored/without/a/root".into()), ..Default::default() },
        );
        let mut f = SaveFile::at(Some(dir.join("save.json")));
        f.pump(&mut w);
        let s = w.get::<LocalSave>(e).unwrap();
        assert!(s.loaded);
        assert_eq!(s.values["progress.json"], progress, "the file's text is the value");
        assert_eq!(s.backups["progress.json"], r#"{"schema":1}"#, "the backup is there to fall back on");
        assert!(!s.values.contains_key("platform.json"), "a missing file is a missing value");
        assert_eq!(s.files, files, "the load keeps the layout");

        let mut s = s;
        s.values.insert("progress.json".into(), json!(r#"{"schema":1,"solved":{"e1":{}}}"#));
        s.values.remove("settings.json");
        s.values.insert("volume".into(), json!(0.5));
        w.insert(e, s);
        f.pump(&mut w);
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
        assert_eq!(read("progress.json").as_deref(), Some(r#"{"schema":1,"solved":{"e1":{}}}"#));
        assert_eq!(read("progress.json.bak").as_deref(), Some(progress), "the replaced file is the backup");
        assert!(read("progress.json.tmp").is_none());
        assert!(
            read("settings.json").is_none() && read("settings.json.bak").is_none(),
            "a removed key takes its files"
        );
        let rest: Value = serde_json::from_str(&read("save.json").unwrap()).unwrap();
        assert_eq!(rest["volume"], 0.5);
        assert!(rest.get("progress.json").is_none(), "a file's value isn't also in the save");
        assert_eq!(rest["_install_id"].as_str().map(str::len), Some(32), "a new install id is written");

        // Unchanged files aren't written again: the backup stays the copy before the last change.
        let mut s = w.get::<LocalSave>(e).unwrap();
        s.values.insert("volume".into(), json!(0.75));
        w.insert(e, s);
        f.pump(&mut w);
        assert_eq!(read("progress.json.bak").as_deref(), Some(progress));
        std::fs::remove_dir_all(dir).ok();
    }

    /// Keys an earlier native build kept in its preferences: read and written there, not in the
    /// save file, and a removed key is a removed preference.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn keeps_named_keys_in_the_platforms_preferences() {
        let suite = format!("velay.test.preferences.{}", std::process::id());
        let dir = std::env::temp_dir().join(format!("velay_save_prefs_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let bytes = json!({"$data": "AQID"});
        for (key, value) in [
            ("soundOn", json!(false)),
            ("ink", json!("forest")),
            ("palettes", json!({"slate": "dawn"})),
            ("owned", json!(["a", "b"])),
            ("count", json!(3)),
            ("volume", json!(0.25)),
            ("blob", bytes.clone()),
            ("private", json!("not asked for")),
        ] {
            crate::preferences::write(Some(&suite), key, Some(&value));
        }
        let named: Vec<String> =
            ["soundOn", "ink", "palettes", "owned", "count", "volume", "blob", "missing"].map(String::from).into();
        let open = |w: &mut World| {
            let e = w.spawn();
            w.insert(e, LocalSave { preferences: named.clone(), ..Default::default() });
            let mut f = SaveFile::at(Some(dir.join("save.json"))).with_preferences(&suite);
            f.pump(w);
            (e, f)
        };
        let mut w = World::new();
        let (e, mut f) = open(&mut w);
        let mut s = w.get::<LocalSave>(e).unwrap();
        assert_eq!(s.values["soundOn"], json!(false), "a switch is a boolean, not a number");
        assert_eq!(s.values["ink"], "forest");
        assert_eq!(s.values["palettes"], json!({"slate": "dawn"}));
        assert_eq!(s.values["owned"], json!(["a", "b"]));
        assert_eq!((s.values["count"].clone(), s.values["volume"].clone()), (json!(3), json!(0.25)));
        assert_eq!(s.values["blob"], bytes);
        assert!(!s.values.contains_key("missing") && !s.values.contains_key("private"));

        s.values.insert("soundOn".into(), json!(true));
        s.values.remove("ink");
        s.values.insert("score".into(), json!(9));
        w.insert(e, s);
        f.pump(&mut w);
        let disk = std::fs::read_to_string(dir.join("save.json")).unwrap();
        assert!(disk.contains("score") && !disk.contains("soundOn"), "{disk}");
        let mut again = World::new();
        let (e, _) = open(&mut again);
        let s = again.get::<LocalSave>(e).unwrap();
        assert_eq!(s.values["soundOn"], json!(true));
        assert!(!s.values.contains_key("ink"), "a removed key is a removed preference");
        assert_eq!(s.values["score"], 9);
        crate::preferences::forget(&suite);
        std::fs::remove_dir_all(dir).ok();
    }

    /// `LocalSave::folder` moves a game's save into that folder of the data folder.
    #[test]
    fn a_folder_moves_the_save() {
        let root = std::env::temp_dir().join(format!("velay_save_root_{}", std::process::id()));
        std::fs::remove_dir_all(&root).ok();
        let old = root.join("OtherEngine/app_userdata/A Game");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("progress.json"), "old").unwrap();
        let mut f = SaveFile::at(Some(root.join("game/save.json")));
        f.data_root = Some(root.clone());
        let mut w = World::new();
        let e = w.spawn();
        w.insert(
            e,
            LocalSave {
                files: vec!["progress.json".into()],
                folder: Some("OtherEngine/app_userdata/A Game".into()),
                ..Default::default()
            },
        );
        f.pump(&mut w);
        assert_eq!(w.get::<LocalSave>(e).unwrap().values["progress.json"], "old");
        assert_eq!(f.path(), Some(old.join("save.json").as_path()));

        // "" is the data folder itself.
        let mut f = SaveFile::at(None);
        f.data_root = Some(root.clone());
        f.use_folder(Some(""));
        assert_eq!(f.path(), Some(root.join("save.json").as_path()));
        std::fs::remove_dir_all(root).ok();
    }
}
