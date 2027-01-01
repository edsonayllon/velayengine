//! Making the scene's pipelines before they are needed, from the list an earlier run left (kept.rs).

use super::{LeanKey, PipelineKit, Renderer, lean_pipeline, lean_shader};
use crate::Gpu;
use crate::kept::{self, List, Listed};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};

/// How long a picture has needed no new pipeline when what was compiled is written down.
const CALM: std::time::Duration = std::time::Duration::from_secs(4);
/// The formats windows have, by the names they go by on the list.
const FORMATS: [(&str, wgpu::TextureFormat); 6] = [
    ("bgra8-srgb", wgpu::TextureFormat::Bgra8UnormSrgb),
    ("rgba8-srgb", wgpu::TextureFormat::Rgba8UnormSrgb),
    ("bgra8", wgpu::TextureFormat::Bgra8Unorm),
    ("rgba8", wgpu::TextureFormat::Rgba8Unorm),
    ("rgba16f", wgpu::TextureFormat::Rgba16Float),
    ("rgb10a2", wgpu::TextureFormat::Rgb10a2Unorm),
];

/// The variants of the scene shader made on one thread, and the pipelines made from each.
type Made = (LeanKey, Option<(wgpu::ShaderModule, Vec<(LeanKey, wgpu::RenderPipeline)>)>);

/// Pipelines being made on threads of their own.
pub(super) struct Warming {
    made: mpsc::Receiver<Made>,
    /// By the shader they come from, those not yet in.
    left: FxHashMap<LeanKey, Vec<LeanKey>>,
}

/// The list of what this run draws with.
pub(super) struct Drawn {
    device: wgpu::Device,
    stamp: u64,
    file: PathBuf,
    before: Vec<Listed>,
    keys: Vec<LeanKey>,
    known: FxHashSet<LeanKey>,
    /// When the last was added or compiled, if that is not written down yet.
    since: Option<web_time::Instant>,
}

impl Drawn {
    pub fn with(&mut self, key: LeanKey) {
        if self.known.insert(key) {
            self.keys.push(key);
            self.since = Some(web_time::Instant::now());
        }
    }

    /// Writes down what was compiled, once nothing has been for a little while, or `now`.
    pub fn write(&mut self, now: bool) {
        if self.since.is_none_or(|s| !now && s.elapsed() < CALM) {
            return;
        }
        self.since = None;
        List::after(&self.before, self.keys.iter().filter_map(listed).collect(), self.stamp).write(&self.file);
        kept::save_store(&self.device, now);
    }
}

impl Drop for Drawn {
    fn drop(&mut self) {
        self.write(true);
        kept::forget(&self.device);
    }
}

fn listed(key: &LeanKey) -> Option<Listed> {
    let out = match key.out {
        Some(f) => Some(FORMATS.iter().find(|(_, g)| *g == f)?.0.to_string()),
        None => None,
    };
    let LeanKey { samples, skinned, cut, maps, frame, .. } = *key;
    Some(Listed { samples, skinned, cut, maps, frame, out, ago: 0 })
}

/// Which engine a list is of: its bits mean what this one's shader and marks say.
fn stamp(kit: &PipelineKit) -> u64 {
    let marks = LeanKey::ALL.parts().map(|(name, _)| name).join(" ");
    kept::stamp(&[kit.scene_source, &marks])
}

impl Renderer {
    /// Starts to make the pipelines on the list in `file`, a game's `pipelines.json` from a run on another
    /// machine, on threads of their own. `out` is the format of the window. Without a list, or with another
    /// engine's, each pipeline is made when it is first drawn with, as always. Returns how many it makes.
    pub fn warm(&mut self, gpu: &Gpu, file: &Path, out: Option<wgpu::TextureFormat>) -> usize {
        let Some(list) = List::read(file, stamp(&self.kit)) else { return 0 };
        self.warm_up(gpu, &list.pipelines, out)
    }

    /// How many of the pipelines being made ahead of time aren't in yet.
    pub fn warming(&self) -> usize {
        self.warming.iter().flat_map(|w| w.left.values()).map(Vec::len).sum()
    }

    /// Goes on from what an earlier run left in the device's folder ([`Gpu::keep_compiled`]), if it has one.
    pub(super) fn start_warm(&mut self, gpu: &Gpu) {
        let Some(folder) = kept::folder(&gpu.device) else { return };
        let file = folder.join(kept::PIPELINES);
        let stamp = stamp(&self.kit);
        let before = List::read(&file, stamp).unwrap_or_default().pipelines;
        self.warm_up(gpu, &before, None);
        let (device, keys, known) = (gpu.device.clone(), Vec::new(), FxHashSet::default());
        self.drawn = Some(Drawn { device, stamp, file, before, keys, known, since: None });
    }

    fn warm_up(&mut self, gpu: &Gpu, list: &[Listed], out: Option<wgpu::TextureFormat>) -> usize {
        if self.warming.is_some() {
            return 0;
        }
        let rays = LeanKey::BOUNCE | LeanKey::LAMP_RAYS;
        let fits = |l: &Listed| {
            let window = match &l.out {
                Some(name) => Some(out.or(FORMATS.iter().find(|(n, _)| n == name).map(|f| f.1))?),
                None => None,
            };
            let usable = l.frame & LeanKey::DEBUG == 0
                && (l.frame & rays == 0 || gpu.ray_tracing())
                && (l.frame & LeanKey::GLASS_FOG == 0 || self.kit.glass_fog_pl.is_some())
                && window.is_some() == (l.frame & LeanKey::DIRECT != 0);
            let samples = self.samples_for(l.samples);
            let Listed { skinned, cut, maps, frame, .. } = *l;
            usable.then_some(LeanKey { samples, skinned, cut, maps, frame, out: window })
        };
        let mut work: VecDeque<(LeanKey, Vec<LeanKey>)> = VecDeque::new();
        for key in list.iter().filter_map(fits) {
            match work.iter_mut().find(|(shader, _)| *shader == key.shader()) {
                _ if self.lean.contains_key(&key) => {}
                Some((_, keys)) if keys.contains(&key) => {}
                Some((_, keys)) => keys.push(key),
                None => work.push_back((key.shader(), vec![key])),
            }
        }
        let left: FxHashMap<_, _> = work.iter().cloned().collect();
        let count = left.values().map(Vec::len).sum();
        if count == 0 {
            return 0;
        }
        let (send, made) = mpsc::channel();
        let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 4)).min(work.len());
        let work = Arc::new(Mutex::new(work));
        for _ in 0..threads {
            let (device, kit, work, send) = (gpu.device.clone(), self.kit.clone(), work.clone(), send.clone());
            let next = move || work.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            std::thread::spawn(move || {
                while let Some((shader, keys)) = next() {
                    // (What this device won't have is left to be made when it is drawn with, where an error is
                    // told as any other.)
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let module = lean_shader(&device, &kit, shader);
                    let pipes = keys.into_iter().map(|k| (k, lean_pipeline(&device, &kit, &module, k))).collect();
                    let fine = pollster::block_on(scope.pop()).is_none();
                    if send.send((shader, fine.then_some((module, pipes)))).is_err() {
                        return;
                    }
                }
            });
        }
        self.warming = Some(Warming { made, left });
        count
    }

    /// Takes in what the threads have made so far, and waits for those of `needed` that they are still at: to make
    /// them here as well would take as long.
    pub(super) fn take_warm(&mut self, needed: &mut Vec<LeanKey>) {
        let Some(w) = &mut self.warming else { return };
        loop {
            let waits = needed.iter().any(|k| w.left.get(&k.shader()).is_some_and(|l| l.contains(k)));
            let got = if waits { w.made.recv().ok() } else { w.made.try_recv().ok() };
            match got {
                Some((shader, made)) => {
                    w.left.remove(&shader);
                    if let Some((module, pipes)) = made {
                        self.lean_shaders.entry(shader).or_insert(module);
                        self.lean.extend(pipes);
                    }
                }
                None if waits => w.left.clear(), // (A thread died: the rest are made here.)
                None => break,
            }
        }
        if w.left.is_empty() {
            self.warming = None;
            // (The driver has compiled them: that is worth keeping too.)
            self.drawn.iter_mut().for_each(|d| d.since = Some(web_time::Instant::now()));
        }
        needed.retain(|k| !self.lean.contains_key(k));
    }
}
