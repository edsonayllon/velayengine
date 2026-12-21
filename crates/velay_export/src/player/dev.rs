//! Dev builds (`velay export --dev`): the running game is an engine endpoint. The player embeds
//! the engine server, so agents reach the game on the real device with the same methods they
//! use on the desktop: `world.query`, `view.capture`, `view.inspect`, `logs.tail`, `perf.stats`
//! and live `world.apply_ops`, all with `session: "device"` (the device engine's trunk is the
//! game's world too).
//!
//! The server listens on `VELAY_DEV_ADDR` (default `0.0.0.0:7878`). Reach a Quest with
//! `adb forward tcp:7878 tcp:7878`, an iPad or Mac over the local network, then
//! `velay call --addr <host>:7878 world.query '{"session": "device"}'`.
//!
//! Every tick's input and every live op is recorded; `device.recording` returns them as
//! `playtest.run` params that replay the session exactly on another machine (plan: move 4).
//!
//! The game publishes a snapshot of its world at most ten times a second (and right after
//! applying ops), so reads are at most a tenth of a second old. Writes are queued and applied to
//! the real world before the next tick.

use std::sync::Arc;
use velay_core::{Game, World};
use velay_server::{Engine, LiveLink, ServerHandle};
use web_time::Instant;

/// The live session's name on a device.
pub const SESSION: &str = "device";

/// The embedded server and its link to the game.
pub struct Dev {
    link: LiveLink,
    _server: ServerHandle,
    /// Where the server listens.
    pub addr: String,
    last_publish: Option<Instant>,
    dirty: bool,
    /// When the last frame was recorded, for the frame interval.
    last_frame: Option<Instant>,
}

impl Dev {
    /// Starts the server for `game`, with `world` as the live session. Logs and returns `None`
    /// if the port can't be opened: a dev build still plays without it.
    /// `root` is where the bundle is unpacked: the server's copy of the game finds its fonts
    /// and images there, and captures draw them.
    pub fn start(game: Game, world: &World, root: Option<&std::path::Path>) -> Option<Dev> {
        let addr = std::env::var("VELAY_DEV_ADDR").unwrap_or_else(|_| "0.0.0.0:7878".into());
        let start = || -> anyhow::Result<Dev> {
            let engine = match root {
                Some(r) => Engine::with_assets(game, r.to_path_buf())?,
                None => Engine::new(game, None)?,
            }
            .shared();
            let link = engine.attach_live(SESSION, world)?;
            let server = velay_server::spawn_server(engine, &addr)?;
            let addr = server.addr.clone();
            log::info!("velay dev server on {addr} (session \"{SESSION}\")");
            link.log(format!("dev build serving the running game on {addr}"));
            Ok(Dev { link, _server: server, addr, last_publish: None, dirty: true, last_frame: None })
        };
        match start() {
            Ok(d) => Some(d),
            Err(e) => {
                log::error!("dev server unavailable on {addr}: {e:#}");
                None
            }
        }
    }

    /// Applies agents' queued op batches to the running world.
    pub fn apply(&mut self, world: &mut World) {
        for batch in self.link.take_ops() {
            match velay_core::ops::apply_batch(world, &batch) {
                Ok(_) => {
                    self.link.record_ops(&batch);
                    self.link.log(format!("applied {} live op(s)", batch.len()));
                    self.dirty = true;
                }
                Err(e) => self.link.log(format!("live ops refused by the running game: {e}")),
            }
        }
    }

    /// Records ops the game applied from outside the simulation (store results).
    pub fn record_ops(&self, ops: &[velay_core::Op]) {
        self.link.record_ops(ops);
    }

    /// Records one tick's input, just before the game runs it.
    pub fn record(&self, input: &velay_core::Input) {
        self.link.record_tick(input);
    }

    /// Publishes the world when it's due (every 100 ms while a reader asked lately, or at once
    /// after live ops).
    pub fn publish(&mut self, world: &World) {
        // While its frames are being measured, or nobody has asked for it in a while, the game
        // publishes only what live ops changed: the copy and its hash cost a frame its time,
        // more so the bigger the world (25 to 40 ms on a Quest 3, ten times a second).
        if !self.dirty && (self.link.measuring() || !self.link.wanted()) {
            return;
        }
        let due = self.last_publish.is_none_or(|t| t.elapsed().as_secs_f32() >= 0.1);
        if due || self.dirty {
            self.link.publish(world);
            self.last_publish = Some(Instant::now());
            self.dirty = false;
        }
    }

    /// Records a frame the game just drew, for `perf.stats`: the time since the last one, the
    /// renderer's CPU time and the game's ticks', GPU times by stage when a timed frame has come
    /// back, and how hot the device says it is.
    pub fn frame(
        &mut self,
        renderer: &mut velay_render::Renderer,
        pace: Option<velay_server::FramePace>,
        tick_ms: f32,
        dev_ms: f32,
        slow_tick: Option<velay_server::SlowTick>,
        thermal: Option<u8>,
    ) {
        let now = Instant::now();
        let interval_ms = self.last_frame.map(|t| now.duration_since(t).as_secs_f32() * 1000.0);
        self.last_frame = Some(now);
        let sample = velay_server::FrameSample {
            interval_ms,
            cpu_ms: renderer.stats.cpu_ms,
            tick_ms,
            dev_ms,
            panel_ms: renderer.stats.panel_ms,
            pipelines_built: renderer.stats.pipelines_built,
            slow_tick,
            still: renderer.stats.still,
            calm: renderer.stats.calm,
            gpu: renderer.take_gpu_times(),
            pace,
            thermal,
        };
        self.link.record_frame(sample, renderer.gpu_timing());
    }

    /// The engine behind the server (for tests and host tooling).
    pub fn engine(&self) -> &Arc<Engine> {
        self.link.engine()
    }
}
