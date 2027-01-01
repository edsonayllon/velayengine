//! Models read from files: made ready before they are seen, and let go when they no longer are.

use crate::assets::ModelData;
use crate::resources::{Resources, load_model_file};
use rustc_hash::{FxHashMap, FxHashSet};
use std::path::PathBuf;
use std::time::SystemTime;

/// A model read, and when its file was last written just before.
type Found = (Option<SystemTime>, anyhow::Result<ModelData>);

/// Where to ask for a model by its key and path, and where it comes back.
#[cfg(not(target_arch = "wasm32"))]
type Reader = (std::sync::mpsc::Sender<(String, PathBuf)>, std::sync::mpsc::Receiver<(String, Found)>);

/// Reads the models the world says are coming (`velay_core::Coming`) away from the frame, so that the first frame
/// one is in only has to send it to the GPU.
#[derive(Default)]
pub(crate) struct Ahead {
    #[cfg(not(target_arch = "wasm32"))]
    reader: Option<Reader>,
    /// What was last asked for, and is on its way or here.
    asked: FxHashSet<String>,
    ready: FxHashMap<String, Found>,
}

/// The most models read ahead that wait to be seen.
const MOST: usize = 64;

impl Ahead {
    /// What was read of `key`, if its file is still as it was then (`stamp`).
    pub fn take(&mut self, key: &str, stamp: Option<SystemTime>) -> Option<anyhow::Result<ModelData>> {
        self.collect();
        self.asked.remove(key);
        self.ready.remove(key).filter(|(s, _)| *s == stamp).map(|(_, data)| data)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn collect(&mut self) {
        let Some((_, done)) = &self.reader else { return };
        for (key, found) in done.try_iter() {
            // (Nobody waits for it any more.)
            if self.asked.contains(&key) {
                self.ready.insert(key, found);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn collect(&mut self) {}

    #[cfg(not(target_arch = "wasm32"))]
    fn send(&mut self, key: &str, path: PathBuf) -> bool {
        use std::sync::mpsc::channel;
        if self.reader.is_none() {
            let (jobs, asked) = channel::<(String, PathBuf)>();
            let (tell, done) = channel();
            let run = move || {
                for (key, path) in asked {
                    let stamp = velay_assets::file_stamp(&path);
                    if tell.send((key, (stamp, load_model_file(&path)))).is_err() {
                        break;
                    }
                }
            };
            if std::thread::Builder::new().name("velay models".into()).spawn(run).is_err() {
                return false;
            }
            self.reader = Some((jobs, done));
        }
        self.reader.as_ref().is_some_and(|(jobs, _)| jobs.send((key.to_string(), path)).is_ok())
    }

    /// (In a browser the level that names them has asked for the files already.)
    #[cfg(target_arch = "wasm32")]
    fn send(&mut self, _: &str, _: PathBuf) -> bool {
        false
    }
}

impl Resources {
    /// Has the models at `keys` read, those there is none of yet; what was asked for before and isn't among them
    /// is let go.
    pub fn read_ahead(&mut self, keys: &[String]) {
        if keys.is_empty() && self.ahead.asked.is_empty() {
            return;
        }
        self.ahead.collect();
        let keys = &keys[..keys.len().min(MOST)];
        let wanted: FxHashSet<&str> = keys.iter().map(String::as_str).collect();
        self.ahead.asked.retain(|k| wanted.contains(k.as_str()));
        self.ahead.ready.retain(|k, _| wanted.contains(k.as_str()));
        for key in keys {
            if !self.ahead.asked.contains(key) && !self.has_asset(key) {
                let path = self.resolve(key);
                if self.ahead.send(key, path) {
                    self.ahead.asked.insert(key.clone());
                }
            }
        }
    }

    /// How many models read ahead wait to be seen.
    pub fn models_ready(&mut self) -> usize {
        self.ahead.collect();
        self.ahead.ready.len()
    }

    /// Bytes on the GPU of the models read from files, and how many they are.
    pub fn file_models(&self) -> (u64, usize) {
        let held = self.file_slots().map(|(_, id, _)| self.model_bytes(id));
        held.fold((0, 0), |(bytes, n), b| (bytes + b, n + 1))
    }

    fn model_bytes(&self, id: u32) -> u64 {
        let m = self.model(id);
        let pictures: u64 = m.textures.iter().map(|t| self.texture_bytes(*t)).sum();
        m.vertices.size() + m.indices.size() + m.skin_vertices.as_ref().map_or(0, |b| b.size()) + pictures
    }

    /// Lets go of models read from files until those left take at most `budget` bytes: of those the world doesn't
    /// name (`named`), the one not drawn for the longest first. One wanted again is read again.
    pub fn free_models_over(&mut self, budget: u64, named: impl Fn(&str) -> bool) {
        let (mut held, _) = self.file_models();
        if held <= budget {
            return;
        }
        let mut idle: Vec<(u64, String, u32)> = self
            .file_slots()
            .filter(|(key, ..)| !named(key))
            .map(|(key, id, asked)| (asked, key.to_string(), id))
            .collect();
        idle.sort_unstable();
        for (asked, key, id) in idle {
            // (One drawn in this frame is in use, whatever names it.)
            if held <= budget || asked >= self.frame {
                break;
            }
            held -= self.model_bytes(id);
            self.unregister(&key);
        }
    }
}
