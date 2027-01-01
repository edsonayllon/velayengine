//! What the GPU's driver compiled, and which of the scene's pipelines a game came to need, kept in a folder between
//! its runs, so that the next one starts sooner and doesn't stop to compile when something new comes into view.
//!
//! [`Gpu::keep_compiled`](crate::Gpu::keep_compiled) names the folder before the renderer is made. Two things go
//! there: the driver's own store, where wgpu can read it out (Vulkan: Linux, Windows, Android, a Quest; Metal and
//! Direct3D keep theirs by themselves), and `pipelines.json`, the list of pipelines drawn with. The next run makes
//! those on threads of their own while the game goes on, before anything asks for them.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The list's name in the folder.
pub const PIPELINES: &str = "pipelines.json";
/// Runs that a pipeline stays on the list without being drawn with, and the most of them there are.
const RUNS: u32 = 10;
const MOST: usize = 200;

/// A device whose work is kept.
struct Kept {
    device: wgpu::Device,
    folder: PathBuf,
    /// The driver's store, and its file.
    store: Option<(wgpu::PipelineCache, PathBuf)>,
}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

fn all() -> std::sync::MutexGuard<'static, Vec<Kept>> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The driver's store on `device`, for a pipeline that is being made.
pub(crate) fn store(device: &wgpu::Device) -> Option<wgpu::PipelineCache> {
    all().iter().find(|k| k.device == *device)?.store.as_ref().map(|s| s.0.clone())
}

/// The folder that what is compiled on `device` is kept in.
pub(crate) fn folder(device: &wgpu::Device) -> Option<PathBuf> {
    all().iter().find(|k| k.device == *device).map(|k| k.folder.clone())
}

/// See [`Gpu::keep_compiled`](crate::Gpu::keep_compiled).
pub(crate) fn keep(gpu: &crate::Gpu, folder: &Path) {
    let file = wgpu::util::pipeline_cache_key(&gpu.adapter.get_info())
        .filter(|_| gpu.device.features().contains(wgpu::Features::PIPELINE_CACHE))
        .map(|name| folder.join(name));
    let store = file.map(|file| {
        let data = std::fs::read(&file).ok();
        // SAFETY: the data was written by `save` below from `PipelineCache::get_data`, into the player's own files,
        // under a name that holds the maker and model of the GPU; wgpu and the driver check its header besides, and
        // with `fallback` start afresh where it isn't theirs.
        let store = unsafe {
            gpu.device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("kept between runs"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        (store, file)
    });
    let mut all = all();
    all.retain(|k| k.device != gpu.device);
    all.push(Kept { device: gpu.device.clone(), folder: folder.to_path_buf(), store });
}

/// Keeps no more of what is compiled on `device`.
pub(crate) fn forget(device: &wgpu::Device) {
    all().retain(|k| k.device != *device);
}

/// Writes the driver's store to its file: on a thread, as reading it out can take some milliseconds, or `now`.
pub(crate) fn save_store(device: &wgpu::Device, now: bool) {
    let Some((store, file)) = all().iter().find(|k| k.device == *device).and_then(|k| k.store.clone()) else { return };
    let save = move || {
        if let Some(data) = store.get_data() {
            write(&file, &data);
        }
    };
    if now {
        save();
    } else {
        std::thread::spawn(save);
    }
}

/// Puts `data` in `file` in one go, so that a game closed meanwhile leaves the old file or the new one. A folder that
/// can't be written to only costs the next run its time.
fn write(file: &Path, data: &[u8]) {
    let aside = file.with_extension(format!("{}.tmp", std::process::id()));
    let done = file
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|_| std::fs::write(&aside, data))
        .and_then(|_| std::fs::rename(&aside, file));
    if let Err(e) = done {
        let _ = std::fs::remove_file(&aside);
        log::info!("what was compiled isn't kept: {}: {e}", file.display());
    }
}

/// One pipeline on the list: what tells it from the others (`LeanKey` in renderer.rs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Listed {
    pub samples: u32,
    #[serde(default)]
    pub skinned: bool,
    #[serde(default)]
    pub cut: bool,
    #[serde(default)]
    pub maps: bool,
    pub frame: u32,
    /// The format of the window it draws straight into, if it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out: Option<String>,
    /// How many runs ago it was last drawn with.
    #[serde(default)]
    pub ago: u32,
}

/// The list as it is on disk.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct List {
    /// Which engine's (`stamp`): another's pipelines mean nothing to this one.
    stamp: u64,
    pub pipelines: Vec<Listed>,
}

impl List {
    /// The list in `file`, if there is one and it is of this engine.
    pub fn read(file: &Path, stamp: u64) -> Option<List> {
        let list: List = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
        (list.stamp == stamp).then_some(list)
    }

    /// What this run drew with, in that order, and after it what runs before did, until none has for a while.
    pub fn after(before: &[Listed], drawn: Vec<Listed>, stamp: u64) -> List {
        let mut pipelines = drawn;
        for l in before {
            let same = |p: &Listed| Listed { ago: 0, ..p.clone() } == Listed { ago: 0, ..l.clone() };
            if l.ago + 1 < RUNS && !pipelines.iter().any(same) {
                pipelines.push(Listed { ago: l.ago + 1, ..l.clone() });
            }
        }
        pipelines.truncate(MOST);
        List { stamp, pipelines }
    }

    pub fn write(&self, file: &Path) {
        write(file, &serde_json::to_vec_pretty(self).unwrap_or_default());
    }
}

/// A number that differs where the text does (FNV-1a).
pub(crate) fn stamp(texts: &[&str]) -> u64 {
    texts
        .iter()
        .flat_map(|t| t.bytes().chain([0]))
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listed(frame: u32, ago: u32) -> Listed {
        Listed { samples: 4, skinned: false, cut: false, maps: false, frame, out: None, ago }
    }

    #[test]
    fn the_list_keeps_what_was_drawn_lately() {
        let before = [listed(1, 0), listed(2, 3), listed(3, RUNS - 1)];
        let after = List::after(&before, vec![listed(9, 0), listed(2, 0)], 7);
        assert_eq!(after.pipelines, [listed(9, 0), listed(2, 0), listed(1, 1)], "the last was too long ago");

        let folder = std::env::temp_dir().join(format!("velay_kept_{}", std::process::id()));
        let file = folder.join(PIPELINES);
        after.write(&file);
        assert_eq!(List::read(&file, 7), Some(after));
        assert_eq!(List::read(&file, 8), None, "another engine's");
        std::fs::write(&file, "{").unwrap();
        assert_eq!(List::read(&file, 7), None);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
