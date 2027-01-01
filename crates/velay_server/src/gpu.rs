//! The GPU thread. One thread owns the headless device and renderer; captures from every agent
//! queue on it. Callers clone the world they want under its lock and hand the clone over, so
//! rendering never holds an engine lock and never blocks commits, queries or sim steps.

use anyhow::{Context, Result, anyhow};
use glam::Vec3;
use std::path::PathBuf;
use std::sync::mpsc;
use velay_core::EntityId;
use velay_core::{ReflectionProbe, World};
use velay_render::{DebugView, FrameStats, Gpu, GpuTimes, IdBuffer, MirrorCube, Renderer, View};

/// What one capture job produced: one image per view, with the GPU time each took.
pub(crate) struct Rendered {
    pub images: Vec<(image::RgbaImage, f64)>,
    /// Each image's GPU time by stage (`None` without timestamp queries).
    pub gpu: Vec<Option<GpuTimes>>,
    pub stats: FrameStats,
    /// For an inspect job: the first view's ID buffer, then one solo buffer per requested set.
    pub ids: Option<(IdBuffer, Vec<IdBuffer>)>,
    /// For a reflection bake: what the probe saw.
    pub mirror: Option<Baked>,
}

/// What a reflection probe saw, and the meshes it left out itself.
pub(crate) type Baked = (MirrorCube, Vec<EntityId>);

struct Job {
    world: World,
    /// Each view with what to show (the lit image, or a surface channel).
    views: Vec<(View, DebugView)>,
    /// Mesh assets to re-check before rendering (just rewritten by the caller).
    refresh: Vec<String>,
    /// The subject's size for the curvature channel (`Renderer::debug_scale`).
    scale: f32,
    width: u32,
    height: u32,
    /// Also capture the first view's ID buffer, and a solo ID buffer per entity set.
    inspect: Option<Vec<Vec<EntityId>>>,
    /// Above zero: draw the first view this many times back to back and return only the frames'
    /// GPU times (`Renderer::bench`), no images.
    bench: u32,
    /// The frames of the same run that come after the first view of `world`: each is blurred by
    /// what moved since the one before it. (Every other picture stands alone.)
    then: Vec<(World, View)>,
    /// Bake this probe's reflections from this place, and draw nothing else.
    mirror: Option<(ReflectionProbe, Vec3)>,
    /// A traced picture of the first view, to lay over it.
    traced: Option<velay_render::Traced>,
    reply: mpsc::Sender<Result<Rendered>>,
}

/// A handle to the GPU thread.
pub(crate) struct GpuWorker {
    tx: mpsc::Sender<Job>,
    /// The adapter's name and backend, e.g. `Apple M2 (Metal)`.
    pub adapter: String,
    /// Missing or broken assets seen by the last render (`"<asset>: <reason>"`).
    pub asset_errors: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl GpuWorker {
    /// Starts the GPU thread and waits until the device is ready (or fails).
    pub fn start(asset_root: Option<PathBuf>) -> Result<GpuWorker> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<String>>();
        let asset_errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let errors_out = asset_errors.clone();
        std::thread::Builder::new().name("velay-gpu".into()).spawn(move || {
            let gpu = match Gpu::headless() {
                Ok(g) => g,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut renderer = Renderer::new(&gpu);
            if let Some(root) = asset_root {
                renderer.set_asset_root(root);
            }
            let _ = ready_tx.send(Ok(gpu.adapter_name()));
            for job in rx {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut images = Vec::with_capacity(job.views.len());
                    let mut gpu_times = Vec::with_capacity(job.views.len());
                    for key in &job.refresh {
                        renderer.refresh_asset(key);
                    }
                    renderer.debug_scale = job.scale;
                    renderer.cut();
                    if let Some((probe, at)) = &job.mirror {
                        let cube = renderer.bake_reflection(&gpu, &job.world, probe, *at)?;
                        if let Ok(mut e) = errors_out.lock() {
                            *e = renderer.asset_errors();
                        }
                        let (images, gpu) = (Vec::new(), Vec::new());
                        return Ok(Rendered { images, gpu, stats: renderer.stats, ids: None, mirror: Some(cube) });
                    }
                    if let (true, Some((view, debug))) = (job.bench > 0, job.views.first()) {
                        renderer.debug = *debug;
                        let times = renderer.bench(&gpu, &job.world, view, job.width, job.height, job.bench);
                        renderer.debug = DebugView::Lit;
                        if let Ok(mut e) = errors_out.lock() {
                            *e = renderer.asset_errors();
                        }
                        let gpu_times = times.into_iter().map(Some).collect();
                        return Ok(Rendered {
                            images: Vec::new(),
                            gpu: gpu_times,
                            stats: renderer.stats,
                            ids: None,
                            mirror: None,
                        });
                    }
                    if let (Some(sets), Some((view, _))) = (&job.inspect, job.views.first()) {
                        let t0 = std::time::Instant::now();
                        let (img, ids) =
                            renderer.capture_with_ids(&gpu, &job.world, view, job.width, job.height, None)?;
                        let solos = sets
                            .iter()
                            .map(|set| renderer.capture_ids(&gpu, &job.world, view, job.width, job.height, Some(set)))
                            .collect::<Result<Vec<_>>>()?;
                        images.push((img, t0.elapsed().as_secs_f64() * 1000.0));
                        gpu_times.push(renderer.gpu_times().cloned());
                        if let Ok(mut e) = errors_out.lock() {
                            *e = renderer.asset_errors();
                        }
                        return Ok(Rendered {
                            images,
                            gpu: gpu_times,
                            stats: renderer.stats,
                            ids: Some((ids, solos)),
                            mirror: None,
                        });
                    }
                    if let (Some(traced), Some((view, _))) = (&job.traced, job.views.first()) {
                        let t0 = std::time::Instant::now();
                        let img = renderer.capture_over(&gpu, &job.world, view, job.width, job.height, traced)?;
                        images.push((img, t0.elapsed().as_secs_f64() * 1000.0));
                        gpu_times.push(None);
                        renderer.cut();
                    }
                    for (view, debug) in job.views.iter().filter(|_| job.traced.is_none()) {
                        let t0 = std::time::Instant::now();
                        renderer.debug = *debug;
                        let img = renderer.capture(&gpu, &job.world, view, job.width, job.height);
                        renderer.debug = DebugView::Lit;
                        images.push((img?, t0.elapsed().as_secs_f64() * 1000.0));
                        gpu_times.push(renderer.gpu_times().cloned());
                        if job.then.is_empty() {
                            renderer.cut();
                        }
                    }
                    for (world, view) in &job.then {
                        let t0 = std::time::Instant::now();
                        let img = renderer.capture(&gpu, world, view, job.width, job.height)?;
                        images.push((img, t0.elapsed().as_secs_f64() * 1000.0));
                        gpu_times.push(renderer.gpu_times().cloned());
                    }
                    if let Ok(mut e) = errors_out.lock() {
                        *e = renderer.asset_errors();
                    }
                    Ok(Rendered { images, gpu: gpu_times, stats: renderer.stats, ids: None, mirror: None })
                }))
                .unwrap_or_else(|p| Err(anyhow!("the renderer panicked: {}", crate::engine::panic_message(&*p))));
                let _ = job.reply.send(result);
            }
        })?;
        let adapter = ready_rx.recv().map_err(|_| anyhow!("the GPU thread exited during start-up"))??;
        Ok(GpuWorker { tx, adapter, asset_errors })
    }

    /// Renders `world` from each view. Blocks until the GPU thread has done it.
    pub fn render(&self, world: World, views: Vec<View>, width: u32, height: u32) -> Result<Rendered> {
        let views = views.into_iter().map(|v| (v, DebugView::Lit)).collect();
        self.render_channels(world, views, Vec::new(), 1.0, width, height)
    }

    /// Renders `world` from `view` with a traced picture of it in place of its surfaces. Blocks until the GPU
    /// thread has done it.
    pub fn over(&self, world: World, view: View, traced: velay_render::Traced) -> Result<image::RgbaImage> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(Job {
                world,
                views: vec![(view, DebugView::Lit)],
                refresh: Vec::new(),
                scale: 1.0,
                width: traced.width,
                height: traced.height,
                inspect: None,
                bench: 0,
                then: Vec::new(),
                mirror: None,
                traced: Some(traced),
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        let done = rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))??;
        done.images.into_iter().next().map(|(img, _)| img).context("the GPU thread drew no picture")
    }

    /// Renders the frames of one run in order, each blurred by what moved since the one before it
    /// (`Environment::motion_blur`). Blocks until the GPU thread has done it.
    pub fn run(&self, frames: Vec<(World, View)>, width: u32, height: u32) -> Result<Rendered> {
        let mut frames = frames.into_iter();
        let (world, view) = frames.next().context("a run has at least one frame")?;
        let (reply, rx) = mpsc::channel();
        let views = vec![(view, DebugView::Lit)];
        let (refresh, then) = (Vec::new(), frames.collect());
        self.tx
            .send(Job {
                world,
                views,
                refresh,
                scale: 1.0,
                width,
                height,
                inspect: None,
                bench: 0,
                then,
                mirror: None,
                traced: None,
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))?
    }

    /// What `probe` sees of `world` from `at`. Blocks until the GPU thread has done it.
    pub fn bake_reflection(&self, world: World, probe: ReflectionProbe, at: Vec3) -> Result<Baked> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(Job {
                world,
                views: Vec::new(),
                refresh: Vec::new(),
                scale: 1.0,
                width: 0,
                height: 0,
                inspect: None,
                bench: 0,
                then: Vec::new(),
                mirror: Some((probe, at)),
                traced: None,
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        let done = rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))??;
        done.mirror.context("the GPU thread drew no reflection")
    }

    /// Renders `world` from each view showing its channel, after re-checking the `refresh`
    /// assets' files; `scale` is the subject's size in metres (the curvature channel's range).
    /// Blocks until the GPU thread has done it.
    pub fn render_channels(
        &self,
        world: World,
        views: Vec<(View, DebugView)>,
        refresh: Vec<String>,
        scale: f32,
        width: u32,
        height: u32,
    ) -> Result<Rendered> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(Job {
                world,
                views,
                refresh,
                scale,
                width,
                height,
                inspect: None,
                bench: 0,
                then: Vec::new(),
                mirror: None,
                traced: None,
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))?
    }

    /// Draws `world` from `view` `frames` times back to back, showing `debug`, and returns each
    /// frame's GPU times in `Rendered::gpu` (no images). Blocks until the GPU thread has done it.
    pub fn bench(
        &self,
        world: World,
        view: View,
        debug: DebugView,
        width: u32,
        height: u32,
        frames: u32,
    ) -> Result<Rendered> {
        let (reply, rx) = mpsc::channel();
        let views = vec![(view, debug)];
        self.tx
            .send(Job {
                world,
                views,
                refresh: Vec::new(),
                scale: 1.0,
                width,
                height,
                inspect: None,
                bench: frames.max(1),
                then: Vec::new(),
                mirror: None,
                traced: None,
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))?
    }

    /// Renders `world` from `view` with its ID buffer, plus one solo ID buffer per entity set
    /// (each set drawn alone, so nothing hides it). Blocks until the GPU thread has done it.
    pub fn inspect(
        &self,
        world: World,
        view: View,
        solo: Vec<Vec<EntityId>>,
        width: u32,
        height: u32,
    ) -> Result<Rendered> {
        let (reply, rx) = mpsc::channel();
        let views = vec![(view, DebugView::Lit)];
        self.tx
            .send(Job {
                world,
                views,
                refresh: Vec::new(),
                scale: 1.0,
                width,
                height,
                inspect: Some(solo),
                bench: 0,
                then: Vec::new(),
                mirror: None,
                traced: None,
                reply,
            })
            .map_err(|_| anyhow!("the GPU thread has stopped"))?;
        rx.recv().map_err(|_| anyhow!("the GPU thread has stopped"))?
    }
}
