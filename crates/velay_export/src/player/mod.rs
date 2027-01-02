//! The player: the runtime every exported game runs.
//!
//! It is `velay play` without the dev tooling: load the bundled project, run the game's
//! schedule on its fixed tick, feed it keyboard/touch input, and draw with the same
//! [`Renderer`] the editor and agents use. It is written to run on every target:
//!
//! - **desktop and web** through a winit window ([`shell`]); on the web the GPU and the
//!   project files are fetched asynchronously;
//! - **iOS and visionOS** inside a native host view ([`embed`]): the generated Xcode project's
//!   Swift code owns the `CAMetalLayer` and calls the C entry points from [`entry_points!`];
//! - **Android** through winit's NativeActivity backend, with the project extracted from the
//!   APK's assets; **Quest** through `velay_xr` (feature `xr`).
//!
//! `--smoke N` renders N frames offscreen and exits 0, so a build can be checked without
//! opening a window.

#[cfg(target_os = "android")]
mod android;
pub mod auth;
#[cfg(feature = "dev")]
pub mod dev;
#[cfg(target_vendor = "apple")]
pub mod embed;
#[cfg(target_os = "android")]
pub mod google;
mod input;
#[cfg(all(target_os = "android", not(feature = "xr")))]
mod keyboard;
pub mod links;
pub mod look;
#[cfg(target_vendor = "apple")]
pub mod metal_eye;
#[cfg(any(target_os = "ios", target_os = "visionos"))]
mod metal_queue;
pub mod pace;
#[cfg(all(target_os = "android", not(feature = "xr")))]
pub mod play;
mod requests;
#[cfg(not(target_os = "visionos"))]
pub mod shell;
pub mod store;
pub mod typing;
// The Meta Platform SDK: used on Quest; compiled (and its loader tested) on every Unix.
#[cfg(unix)]
pub mod meta;
#[cfg(feature = "steam")]
pub mod steam;
#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(target_arch = "wasm32")]
mod web_auth;
#[cfg(target_arch = "wasm32")]
mod web_keys;

pub use input::{InputState, Key, TouchPhase};
#[cfg(target_os = "android")]
pub use winit::platform::android::activity::AndroidApp;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use velay_core::{Game, Input, Schedule, Time, World, WorldSnapshot};
use velay_render::{Gpu, Renderer, View, wgpu};
use web_time::Instant;

/// The stock game; the same one `velay play` and the dev server run.
pub use velay_std::standard_game;

/// A loaded project: what the game starts from.
#[derive(Clone, Debug)]
pub struct Bundle {
    /// The project's display name (`velay.json` `name`).
    pub name: String,
    /// The saved trunk world.
    pub world: WorldSnapshot,
    /// Folder that project asset paths resolve against, where there is a file system.
    pub root: Option<PathBuf>,
    /// The headset display rate the project asks for (`export.quest.refresh_hz`).
    pub refresh_hz: Option<f32>,
    /// Keep the screen on while it plays (`export.keep_awake`).
    pub keep_awake: bool,
}

impl Bundle {
    /// Parses the bundle from the contents of `velay.json` and `world.json` (an empty world
    /// when the project has none yet).
    pub fn from_json(velay_json: &str, world_json: Option<&str>, root: Option<PathBuf>) -> Result<Bundle> {
        let cfg: serde_json::Value = serde_json::from_str(velay_json).context("velay.json is not JSON")?;
        let name = cfg.get("export").and_then(|e| e.get("display_name")).or_else(|| cfg.get("name"));
        let name = name.and_then(|n| n.as_str()).unwrap_or("Velay").to_string();
        let refresh_hz = cfg.pointer("/export/quest/refresh_hz").and_then(|v| v.as_f64()).map(|v| v as f32);
        let keep_awake = cfg.pointer("/export/keep_awake").and_then(|v| v.as_bool()).unwrap_or(false);
        let world = match world_json {
            Some(text) => serde_json::from_str(text).context("world.json is not a valid world")?,
            None => World::new().snapshot(),
        };
        Ok(Bundle { name, world, root, refresh_hz, keep_awake })
    }

    /// Loads a project folder (`velay.json`, `world.json`, `assets/`).
    pub fn load_dir(dir: &Path) -> Result<Bundle> {
        let cfg = std::fs::read_to_string(dir.join("velay.json"))
            .with_context(|| format!("no velay.json in {}", dir.display()))?;
        let world = std::fs::read_to_string(dir.join("world.json")).ok();
        Self::from_json(&cfg, world.as_deref(), Some(dir.to_path_buf()))
    }

    /// Finds the project a packaged build ships with: `$VELAY_BUNDLE`, then
    /// `<exe>/../Resources/project` (macOS `.app`), then `<exe dir>/project` (Windows, Linux,
    /// Steam, iOS).
    pub fn locate() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("VELAY_BUNDLE") {
            return Some(PathBuf::from(p));
        }
        let exe = std::env::current_exe().ok()?;
        let dir = exe.parent()?;
        [dir.join("../Resources/project"), dir.join("project")].into_iter().find(|p| p.join("velay.json").exists())
    }
}

/// A tick this long (milliseconds) or longer is a slow one: a dev build's frame log names its
/// slowest systems. Half a frame at 120 a second.
pub const SLOW_TICK_MS: f32 = 4.0;

/// A running game: the saved world, the live world and its schedule on a fixed tick.
pub struct Session {
    game: Game,
    saved: World,
    /// Where the bundled project's assets live, when there is a file system.
    root: Option<PathBuf>,
    /// The live world the renderer draws.
    pub world: World,
    schedule: Schedule,
    t0: Instant,
    accum: f64,
    /// Ticks a second (`Time::dt` is one over it): 60 unless the host set it for a faster screen.
    tick_hz: f32,
    /// What a host that chooses its frame rate is asking for (`pace::Pacer`): the rate, the
    /// most allowed, and the times the fast rate was given up. For a dev build's frame log.
    pace: Option<(f32, f32, u32)>,
    /// CPU time the last frame's ticks took, in milliseconds, and how hot the host says the
    /// device is (0 nominal to 3 critical). For a dev build's frame log.
    tick_ms: f32,
    thermal: Option<u8>,
    /// The slowest tick of the last frame, when one ran over [`SLOW_TICK_MS`]: its time and its
    /// three slowest systems. For a dev build's frame log, so a stutter says what took the time.
    slow_tick: Option<(f32, Vec<(String, f32)>)>,
    /// A development build's own work in the last frame (copying the world for the tools), in
    /// milliseconds: not the game's, and never in a shipped build.
    dev_ms: f32,
    /// Dev builds (`velay export --dev`): the embedded engine server's link to this game.
    #[cfg(feature = "dev")]
    dev: Option<dev::Dev>,
    /// The platform's store and cloud save, when the host provides one.
    store: Option<(StoreHostKind, store::Services)>,
    /// The game's network (HTTP and WebSockets for a `Net` component): threads natively, the
    /// browser's `fetch` and `WebSocket` on the web.
    net: velay_net::LiveNet,
    /// The game's `LocalSave`, in the platform's per-user data folder.
    save: velay_net::SaveFile,
    /// Sign-in where it isn't the store channel's (Steam).
    auth: Option<Box<dyn auth::AuthHost + Send>>,
}

/// Where a session's store requests go.
pub enum StoreHostKind {
    /// Host code (the Swift app) drives the store through the `velay_embed_store_*` calls.
    Channel(store::ChannelHost),
    /// A store the player calls directly (the Meta Platform SDK on Quest).
    Direct(Box<dyn store::StoreHost>),
}

impl Session {
    /// Starts `game` from `bundle`'s world, exactly as `velay play` does.
    pub fn new(game: Game, bundle: &Bundle) -> Result<Session> {
        let mut saved = World::new();
        if let Some(root) = &bundle.root {
            saved.insert_resource(velay_core::AssetRoot(root.clone()));
        }
        (game.setup)(&mut saved);
        saved.load_snapshot(&bundle.world).context("could not load the bundled world")?;
        let root = bundle.root.clone();
        let world = start_world(game, &saved, root.as_deref());
        #[cfg(feature = "dev")]
        let dev = dev::Dev::start(game, &world, root.as_deref());
        Ok(Session {
            game,
            saved,
            world,
            root,
            schedule: (game.schedule)(),
            t0: Instant::now(),
            accum: 0.0,
            tick_hz: 60.0,
            pace: None,
            tick_ms: 0.0,
            slow_tick: None,
            dev_ms: 0.0,
            thermal: None,
            #[cfg(feature = "dev")]
            dev,
            store: store::take().map(|host| (StoreHostKind::Direct(host), store::Services::default())),
            net: Default::default(),
            save: velay_net::SaveFile::for_game(game.name),
            auth: auth::take(),
        })
    }

    /// One tick of the game's schedule. A tick that runs over [`SLOW_TICK_MS`] keeps its three
    /// slowest systems for the frame log (the slowest such tick of the frame).
    fn step_timed(&mut self) {
        let started = Instant::now();
        self.schedule.step(&mut self.world);
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        if ms >= SLOW_TICK_MS && self.slow_tick.as_ref().is_none_or(|(worst, _)| ms > *worst) {
            // The slowest systems, then the slowest steps timed inside them (`velay_core::span`),
            // named `system/step`.
            let mut systems: Vec<(String, f32)> =
                self.schedule.slowest(3).into_iter().map(|(n, t)| (n.to_string(), t)).collect();
            systems.extend(self.schedule.slowest_spans(4));
            self.slow_tick = Some((ms, systems));
        }
    }

    /// How long the last frame's ticks took, in milliseconds, with a development build's own
    /// work for its tools: the CPU's part of the frame before drawing.
    pub fn work_ms(&self) -> f32 {
        self.tick_ms + self.dev_ms
    }

    /// Runs as many fixed ticks as wall-clock time allows (at most 8, so a stall can't spiral).
    pub fn advance(&mut self, input: Input) {
        self.dev_before();
        self.world.insert_resource(stamped(input));
        let dt = self.dt();
        let now = self.t0.elapsed().as_secs_f64();
        let mut steps = 0;
        let ticking = Instant::now();
        self.slow_tick = None;
        while self.accum + dt <= now && steps < 8 {
            self.dev_record();
            self.step_timed();
            self.accum += dt;
            steps += 1;
        }
        self.tick_ms = ticking.elapsed().as_secs_f32() * 1000.0;
        if steps == 8 {
            self.accum = now;
        }
        self.dev_after();
    }

    /// Like [`Session::advance`], but asks `next` for each tick's input, so pointer edges
    /// (`down`, `up`) land on exactly one tick however many ticks this frame runs.
    pub fn advance_with(&mut self, mut next: impl FnMut() -> Input) {
        self.dev_before();
        let dt = self.dt();
        let now = self.t0.elapsed().as_secs_f64();
        let mut steps = 0;
        let ticking = Instant::now();
        self.slow_tick = None;
        while self.accum + dt <= now && steps < 8 {
            self.world.insert_resource(stamped(next()));
            self.dev_record();
            self.step_timed();
            self.accum += dt;
            steps += 1;
        }
        self.tick_ms = ticking.elapsed().as_secs_f32() * 1000.0;
        if steps == 8 {
            self.accum = now;
        }
        self.dev_after();
    }

    /// Ticks the game `hz` times a second from now on (60 until this is called): what a host
    /// calls when it draws faster than 60 frames a second, so each frame shows a new tick. The
    /// tick stays fixed-step; only its length changes, and a restart keeps it.
    pub fn set_tick_hz(&mut self, hz: f32) {
        if !hz.is_finite() {
            return;
        }
        // Down to 24, a resting rate on a 120 Hz screen, so each frame there shows one tick.
        self.tick_hz = hz.clamp(24.0, 240.0);
        self.apply_tick_hz();
    }

    fn apply_tick_hz(&mut self) {
        if let Some(t) = self.world.resource_mut::<Time>() {
            t.dt = 1.0 / self.tick_hz;
        }
    }

    /// Restarts the fixed-step clock without touching the world (after a splash or a pause).
    pub fn reset_clock(&mut self) {
        self.t0 = Instant::now();
        self.accum = 0.0;
    }

    /// The game leaves the foreground: it gets one last tick that says so, its saves are written
    /// at once (nothing promises it will run again) and it falls silent.
    pub fn leave(&mut self, input: Input) {
        self.step(input);
        self.flush_save();
        self.flush_cloud();
        velay_sim::pause_audio(&mut self.world, true);
    }

    /// The game is back. Its clock starts afresh, so the time away isn't played through in a rush.
    pub fn come_back(&mut self) {
        self.reset_clock();
        velay_sim::pause_audio(&mut self.world, false);
    }

    /// Writes the game's local save now, if it has changed (it is otherwise written at the start
    /// of the next tick, which a game leaving the foreground may never get).
    pub fn flush_save(&mut self) {
        let _ = self.save.pump(&mut self.world);
    }

    /// Hands the game's cloud save to the host now, if it has changed (as [`Session::flush_save`],
    /// otherwise done at the start of the next tick).
    pub fn flush_cloud(&mut self) {
        if let Some((host, st)) = &mut self.store {
            let host: &mut dyn store::StoreHost = match host {
                StoreHostKind::Channel(c) => c,
                StoreHostKind::Direct(d) => d.as_mut(),
            };
            store::push_cloud(&self.world, host, st);
        }
    }

    /// One fixed tick regardless of the clock (smoke tests, XR frame pacing).
    pub fn step(&mut self, input: Input) {
        let leaving = input.host.backgrounded;
        self.dev_before();
        self.world.insert_resource(stamped(input));
        self.dev_record();
        self.schedule.step(&mut self.world);
        self.dev_after();
        // The last tick before the background: what it saved is written now, as the next
        // tick (which would write it) may never come.
        if leaving {
            self.flush_save();
        }
    }

    /// Dev builds: records the input the next tick runs with.
    fn dev_record(&mut self) {
        #[cfg(feature = "dev")]
        if let (Some(d), Some(i)) = (&self.dev, self.world.resource::<Input>()) {
            d.record(i);
        }
    }

    /// Applies a change the platform's host makes to the world (a system setting such as text
    /// size) as ops, so it is part of the session: a recording replays it. Writing to the world
    /// directly would leave the replay a different world from the device's.
    pub fn host_ops(&mut self, ops: &[velay_core::Op]) -> anyhow::Result<()> {
        velay_core::ops::apply_batch(&mut self.world, ops)?;
        #[cfg(feature = "dev")]
        if let Some(d) = &self.dev {
            d.record_ops(ops);
        }
        Ok(())
    }

    /// Dev builds: applies the op batches agents sent since the last frame. Then the store's
    /// results land (recorded in dev builds, like live ops).
    fn dev_before(&mut self) {
        #[cfg(feature = "dev")]
        if let Some(d) = &mut self.dev {
            d.apply(&mut self.world);
        }
        {
            let mut _ops = velay_net::pump(&mut self.world, &mut self.net);
            _ops.extend(self.save.pump(&mut self.world));
            #[cfg(feature = "dev")]
            if let Some(d) = &self.dev
                && !_ops.is_empty()
            {
                d.record_ops(&_ops);
            }
        }
        if let Some((host, st)) = &mut self.store {
            let host: &mut dyn store::StoreHost = match host {
                StoreHostKind::Channel(c) => c,
                StoreHostKind::Direct(d) => d.as_mut(),
            };
            let (_ops, events) = store::pump(&mut self.world, host, st);
            #[cfg(feature = "dev")]
            if let Some(d) = &self.dev
                && !_ops.is_empty()
            {
                d.record_ops(&_ops);
            }
            for (kind, e, data) in events {
                velay_sim::emit_next(&mut self.world, kind, e, data);
            }
        }
        // Sign-in: the Swift app answers through the store channel; Steam through its own host.
        let host: Option<&mut dyn auth::AuthHost> = match (&mut self.store, &mut self.auth) {
            (Some((StoreHostKind::Channel(c), _)), _) => Some(c),
            (_, Some(a)) => Some(a.as_mut()),
            _ => None,
        };
        let (_ops, events) = auth::pump(&mut self.world, host);
        #[cfg(feature = "dev")]
        if let Some(d) = &self.dev
            && !_ops.is_empty()
        {
            d.record_ops(&_ops);
        }
        for (kind, e, data) in events {
            velay_sim::emit_next(&mut self.world, kind, e, data);
        }
        #[cfg(target_os = "android")]
        android::poll_links();
        for url in links::take() {
            velay_sim::emit_next(&mut self.world, "open_link", None, serde_json::json!({"url": url}));
        }
    }

    /// Connects the platform's store and cloud save.
    pub fn set_store(&mut self, host: StoreHostKind) {
        self.store = Some((host, store::Services::default()));
    }

    /// Connects the platform's sign-in, where it isn't the store channel's.
    pub fn set_auth(&mut self, host: Box<dyn auth::AuthHost + Send>) {
        self.auth = Some(host);
    }

    /// The host-driven store channel, when the platform's store lives in host code.
    pub fn store_channel(&mut self) -> Option<&mut store::ChannelHost> {
        match &mut self.store {
            Some((StoreHostKind::Channel(c), _)) => Some(c),
            _ => None,
        }
    }

    /// Dev builds: publishes the world to the engine (at most ten times a second).
    fn dev_after(&mut self) {
        #[cfg(feature = "dev")]
        if let Some(d) = &mut self.dev {
            let started = Instant::now();
            d.publish(&self.world);
            self.dev_ms = started.elapsed().as_secs_f32() * 1000.0;
        }
    }

    /// Call after presenting each game frame: dev builds log it for `perf.stats` (frame rate,
    /// CPU and GPU time by stage on the device). Release builds do nothing.
    pub fn rendered(&mut self, _renderer: &mut Renderer) {
        #[cfg(feature = "dev")]
        if let Some(d) = &mut self.dev {
            let pace = self.pace.map(|(hz, cap, falls)| velay_server::FramePace { hz, cap, falls });
            d.frame(_renderer, pace, self.tick_ms, self.dev_ms, self.slow_tick.take(), self.thermal);
        }
    }

    /// How hot the host says the device is: 0 nominal, 1 fair, 2 serious, 3 critical. For a
    /// dev build's frame log (`perf.stats`).
    pub fn set_thermal(&mut self, state: u8) {
        self.thermal = Some(state.min(3));
    }

    /// Notes what the host's frame-rate choice stands at, for a dev build's frame log.
    pub fn set_pace(&mut self, hz: f32, cap: f32, falls: u32) {
        self.pace = Some((hz, cap, falls));
    }

    /// The embedded dev server's address, in dev builds.
    pub fn dev_addr(&self) -> Option<String> {
        #[cfg(feature = "dev")]
        if let Some(d) = &self.dev {
            return Some(d.addr.clone());
        }
        None
    }

    /// Back to the saved world with a fresh schedule.
    pub fn restart(&mut self) {
        self.schedule = (self.game.schedule)();
        self.world = start_world(self.game, &self.saved, self.root.as_deref());
        self.apply_tick_hz();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.net = Default::default();
        }
        self.save = velay_net::SaveFile::for_game(self.game.name);
        self.t0 = Instant::now();
        self.accum = 0.0;
    }

    /// The fixed tick length in seconds.
    pub fn dt(&self) -> f64 {
        self.world.resource::<Time>().map(|t| t.dt as f64).unwrap_or(1.0 / 60.0)
    }

    /// Where the frame is seen from: the world's active camera, else a framing view.
    pub fn view(&self) -> View {
        View::for_world(&self.world)
    }
}

/// A playable copy of a saved world (setup applied, runtime resources inserted); the same as
/// `velay play`.
pub fn start_world(game: Game, saved: &World, asset_root: Option<&Path>) -> World {
    let mut w = saved.clone();
    if let Some(root) = asset_root {
        w.insert_resource(velay_core::AssetRoot(root.to_path_buf()));
    }
    (game.setup)(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    w
}

/// A GPU device plus a presentable surface and the renderer that draws into it.
pub struct Screen {
    /// The device everything is created on.
    pub gpu: Gpu,
    surface: Option<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    /// The renderer (the same one `velay play` and `view.capture` use).
    pub renderer: Renderer,
}

impl Screen {
    /// Opens a device that can present to `surface` and configures it at `width`×`height`
    /// pixels. Async because the web can't block on the GPU; native callers use `pollster`.
    pub async fn new(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Screen> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .context("no GPU adapter found (on the web this needs a browser with WebGPU)")?;
        // Ray queries where the GPU has them, for worlds that trace their light.
        let (ray_features, experimental) = Gpu::ray_query(&adapter);
        let desc = wgpu::DeviceDescriptor {
            label: Some("velay-player"),
            // Timestamp queries time each pass on the GPU (`perf.stats` frames in dev builds);
            // free to enable, and left off where the adapter lacks them.
            // And 2 samples a pixel for edges where the GPU can (`Environment::edge_samples`).
            required_features: adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                    | ray_features),
            experimental_features: experimental,
            // Whatever the adapter offers: mobile GPUs and the iOS simulator fall short of
            // the desktop defaults (e.g. 15 inter-stage variables, not 16).
            required_limits: adapter.limits(),
            ..Default::default()
        };
        #[cfg(any(target_os = "ios", target_os = "visionos"))]
        let opened = metal_queue::open(&adapter, &desc);
        #[cfg(not(any(target_os = "ios", target_os = "visionos")))]
        let opened = None;
        let (device, queue) = match opened {
            Some(d) => d,
            None => adapter.request_device(&desc).await.context("could not open the GPU device")?,
        };
        #[cfg(target_arch = "wasm32")]
        web::show_gpu_errors(&device);
        let gpu = Gpu { instance, adapter, device, queue };
        let mut config = surface
            .get_default_config(&gpu.adapter, width.max(1), height.max(1))
            .context("the window surface is not supported by this GPU")?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&gpu.device, &config);
        let mut renderer = Renderer::new(&gpu);
        // A shipped native game's files don't change under it; the web's arrive late.
        renderer.set_watch_files(cfg!(feature = "dev") || cfg!(target_arch = "wasm32"));
        log::info!("player on {}", gpu.adapter_name());
        Ok(Screen { gpu, surface: Some(surface), config, renderer })
    }

    /// Swaps in a new surface (Android recreates its window on every resume).
    pub fn set_surface(&mut self, surface: Option<wgpu::Surface<'static>>) {
        if let Some(s) = &surface {
            s.configure(&self.gpu.device, &self.config);
        }
        self.surface = surface;
    }

    /// Resizes the swapchain to `width`×`height` pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        if let Some(s) = &self.surface {
            s.configure(&self.gpu.device, &self.config);
        }
    }

    /// Draws `world` from `view` and presents it.
    pub fn render(&mut self, world: &World, view: &View) {
        let Some(surface) = &self.surface else { return };
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                surface.configure(&self.gpu.device, &self.config);
                return;
            }
            _ => return,
        };
        let target = frame.texture.create_view(&Default::default());
        let c = &self.config;
        self.renderer.render(&self.gpu, world, view, &target, c.format, c.width, c.height);
        self.gpu.queue.present(frame);
    }
}

/// Entry point for an exported game's `main`: find the bundled project and play it.
///
/// Flags (all optional; a packaged game starts with none): `--project DIR` plays another
/// project folder; `--smoke N [--smoke-out F.png]` renders N frames offscreen and exits.
pub fn main(game: Game) {
    #[cfg(target_arch = "wasm32")]
    {
        web::init_panic_hook();
        web::init_logging();
        shell::run_web(game);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        init_logging();
        if let Err(e) = main_native(game) {
            log::error!("{e:#}");
            velay_core::stderr_line(format_args!("error: {e:#}"));
            std::process::exit(1);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main_native(game: Game) -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let dir = match flag("--project") {
        Some(p) => PathBuf::from(p),
        None => Bundle::locate().context(
            "no bundled project next to this executable (expected ../Resources/project or ./project); pass --project DIR",
        )?,
    };
    if let Some(n) = flag("--smoke") {
        let frames: u32 = n.parse().context("--smoke takes a frame count")?;
        let report = smoke(game, &dir, frames, flag("--smoke-out").map(PathBuf::from).as_deref())?;
        println!("{report}");
        return Ok(());
    }
    #[cfg(feature = "steam")]
    let _steam = steam::Steam::init_from_bundle(&dir);
    #[cfg(feature = "steam")]
    if let Some(s) = &_steam {
        auth::provide(Box::new(s.auth()));
        store::provide(Box::new(s.store()));
    }
    if let Some(link) = links::from_args(&args) {
        links::push(link);
    }
    velay_sim::enable_audio_output(Some(dir.clone()));
    #[cfg(not(target_os = "visionos"))]
    return shell::run_native(game, dir);
    #[cfg(target_os = "visionos")]
    anyhow::bail!("visionOS games run from the Swift host (velay_embed_*), not from main")
}

/// Plays `frames` ticks of the bundled game and renders each one offscreen, with no window.
/// Returns a one-line report; writes the last frame to `out` if given. This is how exports
/// are checked in CI and by `velay export --smoke`.
pub fn smoke(game: Game, dir: &Path, frames: u32, out: Option<&Path>) -> Result<String> {
    let t0 = Instant::now();
    let bundle = Bundle::load_dir(dir)?;
    let mut session = Session::new(game, &bundle)?;
    let gpu = Gpu::headless()?;
    let mut renderer = Renderer::new(&gpu);
    if let Some(r) = &bundle.root {
        renderer.set_asset_root(r.clone());
    }
    let (w, h) = (320, 180);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("smoke"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = tex.create_view(&Default::default());
    for _ in 0..frames {
        session.step(Input::default());
        renderer.render(&gpu, &session.world, &session.view(), &target, format, w, h);
    }
    let img = renderer.capture(&gpu, &session.world, &session.view(), w, h)?;
    if let Some(out) = out {
        img.save(out).with_context(|| format!("writing {}", out.display()))?;
    }
    Ok(format!(
        "smoke ok: {} — {frames} frames, {} entities, world {} — {} on {} in {:.2}s",
        bundle.name,
        session.world.entity_count(),
        &session.world.hash()[..12.min(session.world.hash().len())],
        renderer.stats.draw_calls,
        gpu.adapter_name(),
        t0.elapsed().as_secs_f32()
    ))
}

#[cfg(target_os = "android")]
fn init_logging() {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info));
}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn init_logging() {
    struct Stderr(log::LevelFilter);
    impl log::Log for Stderr {
        fn enabled(&self, m: &log::Metadata) -> bool {
            m.level() <= self.0
        }
        fn log(&self, r: &log::Record) {
            if self.enabled(r.metadata()) {
                velay_core::stderr_line(format_args!("[{} {}] {}", r.level(), r.target(), r.args()));
            }
        }
        fn flush(&self) {}
    }
    let level = match std::env::var("RUST_LOG").as_deref() {
        Ok("debug") => log::LevelFilter::Debug,
        Ok("info") => log::LevelFilter::Info,
        _ => log::LevelFilter::Warn,
    };
    let logger: &'static Stderr = Box::leak(Box::new(Stderr(level)));
    if log::set_logger(logger).is_ok() {
        log::set_max_level(level);
    }
}

/// Android entry (called from the runner's `android_main`): extract the APK's project, then
/// play it in a NativeActivity window, or in an OpenXR session with the `xr` feature (Quest).
#[cfg(target_os = "android")]
pub fn android_main(game: Game, app: AndroidApp) {
    init_logging();
    #[cfg(feature = "xr")]
    play_beside(app, move |app, closing| play_android(game, app, closing));
    #[cfg(not(feature = "xr"))]
    play_android(game, app);
}

/// Set once Android is closing the activity; the game's loop reads it (`XrApp::pump`).
#[cfg(all(target_os = "android", feature = "xr"))]
type Closing = std::sync::Arc<std::sync::atomic::AtomicBool>;

/// Runs `play` on a thread of its own while this one, `android_main`'s, answers the activity.
///
/// Android's main thread waits in `onStart`, `onPause` and the rest until `poll_events` has taken
/// each one, and after five seconds the system calls the app not responsive. The game takes
/// longer than that to unpack, start the headset and compile its shaders on a first launch on a
/// slow headset, so it can't be the one answering.
#[cfg(all(target_os = "android", feature = "xr"))]
fn play_beside(app: AndroidApp, play: impl FnOnce(AndroidApp, Closing) + Send + 'static) {
    use std::sync::atomic::Ordering;
    use winit::platform::android::activity::{InputStatus, MainEvent, PollEvent};
    let closing = Closing::default();
    let game = {
        let (app, closing) = (app.clone(), closing.clone());
        // The room a program's main thread has, which the game had when it ran on one.
        std::thread::Builder::new().name("game".into()).stack_size(8 << 20).spawn(move || {
            let vm = app.vm_as_ptr();
            play(app, closing);
            // The stores and the headset attach this thread to Java, and Android aborts the
            // process if an attached thread ends as it is.
            meta::detach_thread(vm);
        })
    };
    let game = match game {
        Ok(g) => g,
        Err(e) => return log::error!("could not start the game's thread: {e}"),
    };
    while !game.is_finished() && !closing.load(Ordering::Acquire) {
        app.poll_events(Some(std::time::Duration::from_millis(50)), |event| match event {
            PollEvent::Main(MainEvent::Destroy) => closing.store(true, Ordering::Release),
            // Key and touch events reach the game through OpenXR's actions; the activity's own
            // queue is emptied so the system doesn't wait on it.
            PollEvent::Main(MainEvent::InputAvailable) => {
                if let Ok(mut events) = app.input_events_iter() {
                    while events.next(|_| InputStatus::Unhandled) {}
                }
            }
            _ => {}
        });
    }
    // The game saves on its way out, so it is waited for.
    if game.join().is_err() {
        log::error!("the game stopped on a panic");
    }
}

#[cfg(target_os = "android")]
fn play_android(game: Game, app: AndroidApp, #[cfg(feature = "xr")] closing: Closing) {
    let dir = match android::extract_project(&app) {
        Ok(d) => d,
        Err(e) => {
            log::error!("could not unpack the game: {e:#}");
            return;
        }
    };
    // The game's save goes in the app's own files (Android sets neither HOME nor XDG_DATA_HOME).
    if let Some(files) = app.internal_data_path() {
        velay_net::set_data_dir(files);
    }
    android::started(&app);
    if let Some(cfg) = std::fs::read_to_string(dir.join("velay.json"))
        .ok()
        .and_then(|c| crate::ExportConfig::from_project_json(&c).ok())
    {
        // The window's own flag: the phone may sleep again as soon as the game is left.
        if cfg.keep_awake {
            use winit::platform::android::activity::WindowManagerFlags as Flags;
            app.set_window_flags(Flags::KEEP_SCREEN_ON, Flags::empty());
        }
        if !cfg.links.is_empty() {
            android::watch_links();
        }
        #[cfg(not(feature = "xr"))]
        if cfg.play_billing {
            match play::PlayStore::start(app.activity_as_ptr()) {
                Ok(s) => store::provide(Box::new(s)),
                Err(e) => log::error!("Google Play: {e}"),
            }
        }
        // Google's sign-in, when the export turned it on (its Java half is in the APK then). A
        // headset has none of Google's services.
        if cfg!(not(feature = "xr")) && cfg.sign_in.iter().any(|p| p == "google") {
            match cfg.google_client_id {
                Some(id) => {
                    auth::provide(Box::new(google::GoogleAuth::new(app.vm_as_ptr(), app.activity_as_ptr(), id)))
                }
                None => log::warn!("export.sign_in has google but export.google_client_id is unset"),
            }
        }
    }
    // A player is heard on every path, the headset's too: without this the XR player's worlds
    // were made silent, as a headless run's are.
    velay_sim::enable_audio_output(Some(dir.clone()));
    #[cfg(feature = "xr")]
    {
        if let Err(e) = xr_main(game, &dir, app, closing) {
            log::error!("{e:#}");
        }
    }
    #[cfg(not(feature = "xr"))]
    {
        if let Err(e) = shell::run_android(game, dir, app) {
            log::error!("{e:#}");
        }
    }
}

/// Runs the game in an OpenXR session: the sim ticks once per XR frame, the world is drawn per
/// eye, and controllers drive the same `move_x`/`move_y`/`jump` input as keyboard and touch.
#[cfg(feature = "xr")]
pub fn xr_main(
    game: Game,
    dir: &Path,
    #[cfg(target_os = "android")] app: AndroidApp,
    #[cfg(target_os = "android")] closing: Closing,
) -> Result<()> {
    struct App {
        session: Session,
        /// Whether Android is closing the activity ([`play_beside`]).
        #[cfg(target_os = "android")]
        closing: Closing,
    }
    impl velay_xr::XrApp for App {
        // One tick per XR frame, at the display's rate: each frame's pointer edges land on
        // exactly one tick (see `XrApp::update`), as a frame-driven game loop would have them.
        fn update(&mut self, input: Input) {
            self.session.step(input);
        }
        fn away(&mut self, away: bool) {
            if away {
                self.session.flush_cloud();
            }
            velay_sim::pause_audio(&mut self.session.world, away);
        }
        fn refresh_rate(&mut self, hz: f32) {
            self.session.set_tick_hz(hz);
        }
        fn host_requests(&mut self) -> Vec<velay_core::HostRequest> {
            let w = &self.session.world;
            let Some(events) = w.resource::<velay_sim::Events>() else { return Vec::new() };
            let tick = w.resource::<velay_core::Time>().map(|t| t.tick).unwrap_or(0);
            let mut out: Vec<_> = events
                .events
                .iter()
                .rev()
                .take_while(|e| e.tick >= tick)
                .filter(|e| e.tick == tick)
                .filter_map(|e| velay_core::HostRequest::from_event(&e.kind, &e.data))
                .collect();
            out.reverse();
            out.into_iter().filter_map(requests::answer).collect()
        }
        fn world(&self) -> &World {
            &self.session.world
        }
        fn rendered(&mut self, renderer: &mut Renderer) {
            self.session.rendered(renderer);
        }
        #[cfg(target_os = "android")]
        fn pump(&mut self) -> bool {
            !self.closing.load(std::sync::atomic::Ordering::Acquire)
        }
    }
    let bundle = Bundle::load_dir(dir)?;
    let mut app_state = App {
        session: Session::new(game, &bundle)?,
        #[cfg(target_os = "android")]
        closing,
    };
    // The Horizon Store: entitlement check and purchases through the Meta Platform SDK.
    #[cfg(target_os = "android")]
    if let Some(id) = std::fs::read_to_string(dir.join("velay.json"))
        .ok()
        .and_then(|c| crate::ExportConfig::from_project_json(&c).ok())
        .and_then(|c| c.meta_app_id)
    {
        // SAFETY: the VM and activity pointers come from the running NativeActivity.
        match unsafe { meta::MetaStore::init(&id, app.vm_as_ptr(), app.activity_as_ptr()) } {
            Ok(m) => {
                app_state.session.set_auth(Box::new(m.auth()));
                app_state.session.set_store(StoreHostKind::Direct(Box::new(m)));
            }
            Err(e) => {
                log::error!("Meta Platform SDK: {e}");
                app_state.session.set_store(StoreHostKind::Direct(Box::new(meta::NoMetaStore::default())));
            }
        }
    }
    let mut opts = velay_xr::XrOptions::desktop(bundle.name.clone());
    opts.asset_root = bundle.root.clone();
    opts.refresh_hz = bundle.refresh_hz;
    opts.watch_files = cfg!(feature = "dev");
    #[cfg(target_os = "android")]
    {
        opts.android_vm = app.vm_as_ptr();
        opts.android_activity = app.activity_as_ptr();
        opts.android_sdk_version = app.config().sdk_version().max(0) as u32;
    }
    velay_xr::run(&mut app_state, opts)
}

/// The tick's input with what every exported game's player knows, whichever host drives it: a
/// `--dev` export is a development build (`HostState::development`), and the time by the
/// device's clock, with its offset from UTC.
fn stamped(mut input: Input) -> Input {
    input.host.development = cfg!(feature = "dev");
    let since = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH);
    input.host.unix_seconds = since.map_or(0, |d| d.as_secs() as i64);
    if input.host.utc_offset_minutes == 0 {
        input.host.utc_offset_minutes = utc_offset_minutes(input.host.unix_seconds);
    }
    if input.host.language == Default::default() {
        input.host.language = velay_platform::device_language();
    }
    input
}

/// Minutes the device's clock is ahead of UTC at `now` (Unix seconds), daylight saving included.
/// 0 where there is no C library to ask (Windows, the web). Asked once a minute.
fn utc_offset_minutes(now: i64) -> i32 {
    #[cfg(unix)]
    {
        use std::sync::atomic::{AtomicI64, Ordering};
        // The minute it was asked in, and the answer (never more than a day), in one word.
        static LAST: AtomicI64 = AtomicI64::new(i64::MIN);
        const SPAN: i64 = 4096;
        let minute = now.div_euclid(60);
        let last = LAST.load(Ordering::Relaxed);
        if last.div_euclid(SPAN) == minute {
            return (last.rem_euclid(SPAN) - SPAN / 2) as i32;
        }
        let time = now as libc::time_t;
        // SAFETY: an all-zero `tm` is valid, and `localtime_r` only writes to the one it is given.
        let offset = unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            if libc::localtime_r(&time, &mut tm).is_null() { 0 } else { tm.tm_gmtoff as i64 / 60 }
        };
        LAST.store(minute * SPAN + offset + SPAN / 2, Ordering::Relaxed);
        offset as i32
    }
    #[cfg(not(unix))]
    {
        let _ = now;
        0
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    #[test]
    fn every_tick_is_told_the_time() {
        let host = stamped(Input::default()).host;
        assert!(host.unix_seconds > 1_700_000_000, "{host:?}");
        assert!(host.utc_offset_minutes.abs() <= 14 * 60, "{host:?}");
        assert_eq!(stamped(Input::default()).host.utc_offset_minutes, host.utc_offset_minutes, "asked again");
    }
}

/// Generates the library entry points a runner crate exports, for game `$game`
/// (an expression of type `velay_core::Game`):
///
/// - Apple (iOS/visionOS): `velay_embed_create/frame/resize/touch/destroy`, called from the
///   generated Swift host view (see `embed`);
/// - Android: `android_main`, called by NativeActivity through `android-activity`.
#[macro_export]
macro_rules! entry_points {
    ($game:expr) => {
        /// Creates the game on a `CAMetalLayer`; returns an opaque handle or null on error.
        ///
        /// # Safety
        /// `bundle_dir` is a NUL-terminated path; `layer` is a live `CAMetalLayer`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_create(
            bundle_dir: *const ::std::ffi::c_char,
            layer: *mut ::std::ffi::c_void,
            width: u32,
            height: u32,
        ) -> *mut ::std::ffi::c_void {
            unsafe { $crate::player::embed::create_raw($game, bundle_dir, layer, width, height) }
        }

        /// Advances the game by wall-clock time and draws a frame.
        ///
        /// # Safety
        /// `handle` came from `velay_embed_create` and was not destroyed.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_frame(handle: *mut ::std::ffi::c_void) {
            unsafe { $crate::player::embed::frame_raw(handle) }
        }

        /// Resizes the drawable to `width`×`height` pixels.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_resize(handle: *mut ::std::ffi::c_void, width: u32, height: u32) {
            unsafe { $crate::player::embed::resize_raw(handle, width, height) }
        }

        /// A touch: `phase` 0 began, 1 moved, 2 ended, 3 cancelled; `x`,`y` in pixels.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_touch(
            handle: *mut ::std::ffi::c_void,
            phase: u32,
            id: u64,
            x: f32,
            y: f32,
        ) {
            unsafe { $crate::player::embed::touch_raw(handle, phase, id, x, y) }
        }

        /// A hovering pointer: `kind` 0 trackpad/mouse, 2 Pencil; `phase` 0 hover, -1 gone.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_hover(
            handle: *mut ::std::ffi::c_void,
            kind: u32,
            phase: i32,
            x: f32,
            y: f32,
        ) {
            unsafe { $crate::player::embed::hover_raw(handle, kind, phase, x, y) }
        }

        /// A mouse or trackpad gesture at a place in pixels: `kind` 0 wheel, 1 two fingers
        /// sliding, 2 pinch (`dx` is the change of scale).
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_scroll(
            handle: *mut ::std::ffi::c_void,
            kind: u32,
            x: f32,
            y: f32,
            dx: f32,
            dy: f32,
        ) {
            unsafe { $crate::player::embed::scroll_raw(handle, kind, [x, y], [dx, dy]) }
        }

        /// A keyboard key, by its USB HID usage number: `down` 1 pressed, 0 let go.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_key(handle: *mut ::std::ffi::c_void, usage: u32, down: u32) {
            unsafe { $crate::player::embed::key_raw(handle, usage, down != 0) }
        }

        /// Whether the player asked for less motion, and whether a screen reader is on.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_accessibility(
            handle: *mut ::std::ffi::c_void,
            reduce_motion: u32,
            screen_reader: u32,
        ) {
            unsafe { $crate::player::embed::set_accessibility_raw(handle, reduce_motion != 0, screen_reader != 0) }
        }

        /// The Pencil was double-tapped or squeezed.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_pen_tap(handle: *mut ::std::ffi::c_void) {
            unsafe { $crate::player::embed::pen_tap_raw(handle) }
        }

        /// Where a half-open folding screen creases, in pixels; zeros for nowhere.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_fold(
            handle: *mut ::std::ffi::c_void,
            x: f32,
            y: f32,
            width: f32,
            height: f32,
        ) {
            unsafe { $crate::player::embed::set_fold_raw(handle, x, y, width, height) }
        }

        /// The view's size in points.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_points(handle: *mut ::std::ffi::c_void, width: f32, height: f32) {
            unsafe { $crate::player::embed::set_points_raw(handle, width, height) }
        }

        /// The margins of the screen the device covers (a camera island, the home indicator), in
        /// pixels from the top, right, bottom and left edges.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_safe_area(
            handle: *mut ::std::ffi::c_void,
            top: f32,
            right: f32,
            bottom: f32,
            left: f32,
        ) {
            unsafe { $crate::player::embed::set_safe_area_raw(handle, top, right, bottom, left) }
        }

        /// The app left the foreground (`active` 0) or came back to it (1).
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_active(handle: *mut ::std::ffi::c_void, active: u32) {
            unsafe { $crate::player::embed::set_active_raw(handle, active != 0) }
        }

        /// How hot the device says it is: 0 nominal, 1 fair, 2 serious, 3 critical. A dev
        /// build logs it with each frame (`perf.stats`).
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_thermal(handle: *mut ::std::ffi::c_void, state: u32) {
            unsafe { $crate::player::embed::set_thermal_raw(handle, state) }
        }

        /// The most frames a second the device can show now: the screen's rate (no more than
        /// the game asks for), or 60 while it is in Low Power Mode or hot. Above 60 the game is
        /// ticked and drawn that often for as long as the device holds it.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_max_fps(handle: *mut ::std::ffi::c_void, hz: f32) {
            unsafe { $crate::player::embed::set_max_fps_raw(handle, hz) }
        }

        /// The frames a second the game wants shown now: what `velay_embed_set_max_fps` allows,
        /// or 60 while the device isn't holding more. The host sets its display link to it.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_frame_rate(handle: *mut ::std::ffi::c_void) -> f32 {
            unsafe { $crate::player::embed::frame_rate_raw(handle) }
        }

        /// The player's text size (Dynamic Type) as a multiple of the designed size.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_set_text_scale(handle: *mut ::std::ffi::c_void, scale: f32) {
            unsafe { $crate::player::embed::set_text_scale_raw(handle, scale) }
        }

        /// The screen UI's VoiceOver tree as JSON (frames in points: pixels / `scale`); valid
        /// until the next call.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_accessibility(
            handle: *mut ::std::ffi::c_void,
            scale: f32,
        ) -> *const ::std::ffi::c_char {
            unsafe { $crate::player::embed::accessibility_raw(handle, scale) }
        }

        /// Turns a scrolling page for a screen reader, toward content further right (`x` 1) or
        /// down (`y` 1); 1 when one moved.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_accessibility_scroll(
            handle: *mut ::std::ffi::c_void,
            x: f32,
            y: f32,
        ) -> u32 {
            unsafe { $crate::player::embed::accessibility_scroll_raw(handle, x, y) }
        }

        /// The player chose `action` from a button's screen reader actions.
        ///
        /// # Safety
        /// As for `velay_embed_frame`; `action` is a NUL-terminated string.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_accessibility_choose(
            handle: *mut ::std::ffi::c_void,
            action: *const ::std::ffi::c_char,
        ) -> u32 {
            unsafe { $crate::player::embed::accessibility_choose_raw(handle, action) }
        }

        /// Advances the game without drawing the window (the immersive space draws the eyes).
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_tick(handle: *mut ::std::ffi::c_void) {
            unsafe { $crate::player::embed::tick_raw(handle) }
        }

        /// Draws one eye of the visionOS immersive space into the compositor's `MTLTexture`;
        /// returns 0 or -1.
        ///
        /// # Safety
        /// As for `velay_embed_frame`; `eye` points at 16 floats; `texture` is the drawable's
        /// live colour texture of `width`×`height`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn velay_embed_render_eye(
            handle: *mut ::std::ffi::c_void,
            texture: *mut ::std::ffi::c_void,
            eye: *const f32,
            left: f32,
            right: f32,
            top: f32,
            bottom: f32,
            width: u32,
            height: u32,
            pixel_format: u32,
        ) -> i32 {
            unsafe {
                $crate::player::embed::render_eye_raw(
                    handle,
                    texture,
                    eye,
                    [left, right, top, bottom],
                    width,
                    height,
                    pixel_format,
                )
            }
        }

        /// The game's store and cloud save requests (a JSON array) since the last call; valid
        /// until the next call.
        ///
        /// # Safety
        /// As for `velay_embed_frame`.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_store_take(handle: *mut ::std::ffi::c_void) -> *const ::std::ffi::c_char {
            unsafe { $crate::player::embed::store_take_raw(handle) }
        }

        /// StoreKit and iCloud results for the game, as JSON (one result or an array).
        ///
        /// # Safety
        /// As for `velay_embed_frame`; `json` is NUL-terminated.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_store_result(
            handle: *mut ::std::ffi::c_void,
            json: *const ::std::ffi::c_char,
        ) {
            unsafe { $crate::player::embed::store_result_raw(handle, json) }
        }

        /// Frees the game.
        ///
        /// # Safety
        /// As for `velay_embed_frame`; the handle is invalid afterwards.
        #[cfg(target_vendor = "apple")]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn velay_embed_destroy(handle: *mut ::std::ffi::c_void) {
            unsafe { $crate::player::embed::destroy_raw(handle) }
        }

        #[cfg(target_os = "android")]
        #[unsafe(no_mangle)]
        fn android_main(app: $crate::player::AndroidApp) {
            $crate::player::android_main($game, app)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A phone run from a cable (`devicectl ... --console`) loses its stderr when the cable is
    /// pulled, and a line logged after that must not end the game: `eprintln!` panics when it
    /// can't write, which aborted a game inside `velay_embed_frame` (iPhone, 2026-12-19). The
    /// test runs itself again as a child whose stderr has nobody reading it.
    #[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
    #[test]
    fn a_line_logged_with_stderr_gone_does_not_panic() {
        if std::env::var_os("VELAY_TEST_STDERR_GONE").is_some() {
            init_logging();
            log::error!("nobody is reading this");
            return;
        }
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let name = "player::tests::a_line_logged_with_stderr_gone_does_not_panic";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env("VELAY_TEST_STDERR_GONE", "1")
            .stderr(writer)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(said.contains("running 1 test"), "the child ran this test: {said}");
        assert!(out.status.success(), "logging ended the game: {said}");
    }

    #[test]
    fn bundle_parses_without_a_world() {
        let b = Bundle::from_json(r#"{"name":"t","export":{"display_name":"Tee"}}"#, None, None).unwrap();
        assert_eq!(b.name, "Tee");
        assert_eq!(b.refresh_hz, None, "unset, the headset session asks for its default");
        let q = Bundle::from_json(r#"{"name":"t","export":{"quest":{"refresh_hz":120}}}"#, None, None).unwrap();
        assert_eq!(q.refresh_hz, Some(120.0));
        let s = Session::new(standard_game(), &b).unwrap();
        assert_eq!(s.world.entity_count(), 0);
    }

    #[test]
    fn session_steps_deterministically() {
        let mut w = World::new();
        (standard_game().setup)(&mut w);
        let b =
            Bundle::from_json(r#"{"name":"t"}"#, Some(&serde_json::to_string(&w.snapshot()).unwrap()), None).unwrap();
        let mut a = Session::new(standard_game(), &b).unwrap();
        let mut c = Session::new(standard_game(), &b).unwrap();
        for _ in 0..10 {
            a.step(Input::default());
            c.step(Input::default());
        }
        assert_eq!(a.world.hash(), c.world.hash());
        a.restart();
        assert_eq!(a.world.resource::<Time>().unwrap().tick, 0);
    }

    #[test]
    fn a_faster_screen_shortens_the_tick_and_a_restart_keeps_it() {
        let mut w = World::new();
        (standard_game().setup)(&mut w);
        let b =
            Bundle::from_json(r#"{"name":"t"}"#, Some(&serde_json::to_string(&w.snapshot()).unwrap()), None).unwrap();
        let mut s = Session::new(standard_game(), &b).unwrap();
        assert!((s.dt() - 1.0 / 60.0).abs() < 1e-7);
        s.set_tick_hz(120.0);
        for _ in 0..120 {
            s.step(Input::default());
        }
        let t = *s.world.resource::<Time>().unwrap();
        assert!((t.dt - 1.0 / 120.0).abs() < 1e-9 && (t.elapsed - 1.0).abs() < 1e-4, "{t:?}");
        s.restart();
        assert!((s.dt() - 1.0 / 120.0).abs() < 1e-9);
    }
}
