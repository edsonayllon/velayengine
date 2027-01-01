//! Level files read before they are wanted, away from the tick.
//!
//! What is read here only ever fills the stores a tick looks in first. A level that is wanted and isn't read yet is
//! read then and there, so a game runs the same whether the reader was quick or slow.

use super::{Level, LevelInstance};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use velay_core::{Coming, EntityId, World};

/// How many level files are remembered. Past it those nobody asked for the longest are forgotten.
const MOST: usize = 256;

struct Kept {
    stamp: Option<SystemTime>,
    level: Arc<Level>,
    asked: u64,
}

#[derive(Default)]
struct Store {
    levels: BTreeMap<PathBuf, Kept>,
    asked: u64,
    /// Those on their way or come, by their project root and path, so that each is asked for once.
    sent: BTreeSet<PathBuf>,
}

static STORE: Mutex<Store> = Mutex::new(Store { levels: BTreeMap::new(), asked: 0, sent: BTreeSet::new() });

fn store() -> std::sync::MutexGuard<'static, Store> {
    STORE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The level at `path`, from the store where the file is still the one that was read.
pub(super) fn read(path: &Path) -> Result<Arc<Level>, String> {
    let stamp = velay_assets::file_stamp(path);
    {
        let mut s = store();
        s.asked += 1;
        let now = s.asked;
        if let Some(k) = s.levels.get_mut(path).filter(|k| k.stamp == stamp) {
            k.asked = now;
            return Ok(k.level.clone());
        }
    }
    let bytes = velay_assets::read(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    let level: Level = serde_json::from_slice(&bytes)
        .map_err(|e| format!("{} is no level ({{\"entities\": [{{name, components}}]}}): {e}", path.display()))?;
    let level = Arc::new(level);
    let mut s = store();
    let asked = s.asked;
    s.levels.insert(path.to_path_buf(), Kept { stamp, level: level.clone(), asked });
    while s.levels.len() > MOST {
        let Some(oldest) = s.levels.iter().min_by_key(|(_, k)| k.asked).map(|(p, _)| p.clone()) else { break };
        s.levels.remove(&oldest);
        s.sent.remove(&oldest);
    }
    Ok(level)
}

/// The meshes a level's entities are drawn with.
fn meshes(level: &Level) -> impl Iterator<Item = &str> {
    level.entities.iter().filter_map(|e| e.components.get("MeshRenderer")?.get("mesh")?.get("asset")?.as_str())
}

/// Reads a level file, and what the tick it comes in on would have to read for it: the meshes its colliders are
/// cut from and the heights of its ground.
fn fetch(root: Option<&Path>, path: &Path) {
    // (What can't be read is told of when it is wanted.)
    let Ok(level) = read(path) else { return };
    for e in &level.entities {
        if let Some(heights) = e.components.get("Terrain").and_then(|t| t.get("heights")?.as_str()) {
            let _ = velay_assets::heights(&velay_assets::resolve(root, heights));
        }
        let solid = ["Collider", "Breakable"].iter().any(|c| e.components.contains_key(*c));
        let mesh = e.components.get("MeshRenderer").and_then(|m| m.get("mesh")?.get("asset")?.as_str());
        if let Some(mesh) = mesh.filter(|_| solid) {
            let _ = velay_assets::load_mesh(&velay_assets::resolve(root, mesh));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn send(root: Option<PathBuf>, path: PathBuf) {
    use std::sync::mpsc::{Sender, channel};
    type Job = (Option<PathBuf>, PathBuf);
    static READER: Mutex<Option<Sender<Job>>> = Mutex::new(None);
    let mut reader = READER.lock().unwrap_or_else(|e| e.into_inner());
    let tell = reader.get_or_insert_with(|| {
        let (tell, jobs) = channel::<Job>();
        let run = move || jobs.iter().for_each(|(root, path)| fetch(root.as_deref(), &path));
        // (Without a thread the sending fails, and levels are read when they are wanted.)
        let _ = std::thread::Builder::new().name("velay levels".into()).spawn(run);
        tell
    });
    let _ = tell.send((root, path));
}

/// In a browser there is no thread to read on: asking for the file is what takes the time there.
#[cfg(target_arch = "wasm32")]
fn send(root: Option<PathBuf>, path: PathBuf) {
    fetch(root.as_deref(), &path);
}

/// Has the levels of `near` read (each with how far off it is), the nearest first, and says which meshes they will
/// want drawn.
pub(super) fn ask(world: &mut World, root: Option<&Path>, mut near: Vec<(f32, EntityId)>) {
    near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut coming: Vec<String> = Vec::new();
    for (_, e) in near {
        let Some(own) = world.get::<LevelInstance>(e) else { continue };
        let path = velay_assets::resolve(root, &own.level);
        let (new, level) = {
            let mut s = store();
            (s.sent.insert(path.clone()), s.levels.get(&path).map(|k| k.level.clone()))
        };
        if new && level.is_none() {
            send(root.map(Path::to_path_buf), path);
        }
        for m in level.iter().flat_map(|l| meshes(l)) {
            if !coming.iter().any(|c| c == m) {
                coming.push(m.to_string());
            }
        }
    }
    let same = world.resource::<Coming>().map_or(coming.is_empty(), |c| *c.meshes == *coming);
    if !same {
        world.insert_resource(Coming { meshes: coming.into() });
    }
}
