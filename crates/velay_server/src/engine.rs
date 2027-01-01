//! The engine an agent talks to: one trunk world with its op log, any number of branches, and
//! play sessions (running copies of a world with the game's systems). Every capability is a
//! method taking and returning JSON, so the TCP server, the MCP adapter and tests share it.
//!
//! # Concurrency
//!
//! Many agents call one engine at once, so there is no engine-wide lock. Each world has its own:
//! the trunk is an `RwLock` (commits write, queries read), every branch and every session has its
//! own lock, and the branch/session tables are only locked long enough to look a name up. Work
//! that is slow and doesn't need a lock happens outside one: captures clone the target world
//! under its lock and render the clone on the GPU thread; `world.json` is written by a background
//! thread; extensions run against a scratch copy of the trunk and merge their ops back.
//!
//! Lock order, to stay deadlock-free: branch table, a branch, session table, a session, trunk.
//! Code never acquires a lock earlier in that list while holding a later one.

use crate::feed::{self, FeedState};
use crate::gpu::GpuWorker;
use crate::hot::{BuildOutcome, GameCode, HotState};
use crate::persist::Persister;
use crate::project::Project;
use crate::stats::{FrameLog, FrameSample, Stats, round3, stages_json};
use anyhow::{Context, Result, anyhow, bail};
use base64::Engine as _;
use glam::Vec3;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};
use velay_core::oplog::LogEntry;
use velay_core::{Branch, EntityRef, ExtContext, Extension, Game, Input, Op, OpLog, Schedule, Time, ToolDef, World};
use velay_render::View;

/// A play session: a running copy of a world with the game's systems.
pub struct Session {
    pub world: World,
    pub(crate) schedule: Schedule,
    /// Where the session was started from: `trunk` or a branch name.
    pub source: String,
    /// The code that built `schedule`; stepping goes through it.
    pub(crate) code: Arc<GameCode>,
    /// Wall time of the last `sim.step`, in ms, and the speed it reached.
    pub(crate) last_step: Option<(f64, f64)>,
    /// For a live session (a running game on a device, see [`Engine::attach_live`]): op batches
    /// waiting for the game, and the recording of what the game did.
    pub(crate) live: Option<Arc<Live>>,
    /// The real network for a world with a `Net` component, opened on its first `sim.step`
    /// (playtests never open one: they stay deterministic and offline).
    pub(crate) net: Option<velay_net::LiveNet>,
    /// The session's `LocalSave` on disk (the project's `.velay/save.json`), opened with `net`.
    pub(crate) save: Option<velay_net::SaveFile>,
    /// A person's device input for this session (`sim.input`, from a live view), delivered a
    /// tick at a time so a click's down and up land once each.
    pub(crate) feed: Option<InputFeed>,
    /// A playtest's scripted server (`playtest.run {net}`), answered between ticks.
    pub(crate) script_net: Option<velay_net::ScriptedNet>,
}

impl Session {
    /// Steps `ticks` with the game's code; a playtest's scripted server answers between ticks.
    pub(crate) fn advance(&mut self, ticks: u64) -> Result<()> {
        if self.script_net.is_none() {
            return self.code.clone().step(&mut self.schedule, &mut self.world, ticks);
        }
        let save = self.save.get_or_insert_with(|| velay_net::SaveFile::ephemeral("playtest-install"));
        for _ in 0..ticks {
            if let Some(net) = self.script_net.as_mut() {
                velay_net::pump(&mut self.world, net);
            }
            save.pump(&mut self.world);
            self.code.clone().step(&mut self.schedule, &mut self.world, 1)?;
        }
        Ok(())
    }
}

/// Device input arriving from outside for a running session.
#[derive(Default)]
pub(crate) struct InputFeed {
    pointers: velay_core::PointerQueue,
    held: std::collections::BTreeSet<String>,
    text: String,
    screen: [f32; 2],
}

impl InputFeed {
    fn next_tick(&mut self) -> Input {
        Input {
            held: self.held.clone(),
            pointers: self.pointers.next_tick(),
            screen: self.screen,
            text: std::mem::take(&mut self.text),
            ..Default::default()
        }
    }
}

/// A live session's shared state between the engine and the running game.
#[derive(Default)]
pub(crate) struct Live {
    /// Op batches agents applied, waiting for the game's next frame.
    pub queue: Mutex<Vec<Vec<Op>>>,
    pub rec: Mutex<Recording>,
    /// The frames the game drew lately, for `perf.stats`.
    pub frames: Mutex<FrameLog>,
    /// A measurement of the game's frames is under way (`perf.frames`): the game leaves off
    /// publishing its world meanwhile, so the copy it takes ten times a second isn't in the
    /// frames being measured.
    pub measuring: std::sync::atomic::AtomicBool,
    /// When a call last read or changed this session (anything but watching): the game copies
    /// its world for readers only while one asked lately ([`LiveLink::wanted`]). A copy (and the
    /// world hash that marks it) took a Quest 3 25 to 40 ms, ten times a second.
    pub wanted_at: Mutex<Option<Instant>>,
    /// A change asked for one fresh copy to check its ops against: the game's next copy is
    /// for it, and clears this.
    pub wanted_once: std::sync::atomic::AtomicBool,
    /// Copies published so far, so a call can wait for a fresh one.
    pub publishes: std::sync::atomic::AtomicU64,
    pub published_at: Mutex<Option<Instant>>,
}

/// How long after a reader's last call the game keeps copying its world for readers.
const WANTED_FOR: std::time::Duration = std::time::Duration::from_secs(5);
/// A call waits at most this long for a fresh copy when the last one is older than
/// [`FRESH_ENOUGH`] (the game copies at most ten times a second, and only while wanted).
const FRESH_WAIT: std::time::Duration = std::time::Duration::from_millis(300);
const FRESH_ENOUGH: std::time::Duration = std::time::Duration::from_millis(150);

/// Every tick the running game took since it attached: the input, and the live ops applied
/// just before it. Replayed as a playtest on another machine, it reaches the same world hash.
#[derive(Default)]
pub(crate) struct Recording {
    /// The tick and world hash when recording started.
    pub start: (u64, String),
    pub ticks: Vec<(Vec<Op>, Input)>,
    pending_ops: Vec<Op>,
    /// How many ticks were recorded, and the game's tick and hash, at the last publish: the
    /// point a replay can be checked against.
    pub mark: Option<(usize, u64, String)>,
    /// Recording stops here (an hour at 60 Hz) rather than dropping its start.
    pub full: bool,
}

/// The longest a component may be, as text, for `world.query` to show it without being asked for it by name.
const LONG: usize = 32 * 1024;
/// The most ticks a live session records.
const MAX_RECORDED_TICKS: usize = 60 * 60 * 60;

/// The link between a running game and its engine session (`velay export --dev`). The game
/// publishes snapshots of its world, so queries, captures and inspects see it as it runs, and
/// takes the op batches agents applied to the session, so live tuning lands in the real game.
pub struct LiveLink {
    engine: Arc<Engine>,
    name: String,
    live: Arc<Live>,
}

impl LiveLink {
    /// The session's name (agents pass it as `session`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The engine behind the link.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Replaces the session's world with a copy of the game's current world.
    pub fn publish(&self, world: &World) {
        let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
        {
            let mut rec = lock(&self.live.rec);
            let n = rec.ticks.len();
            rec.mark = Some((n, tick, world.hash()));
        }
        if let Ok(cell) = self.engine.session_cell(&self.name) {
            let mut s = lock(&cell.session);
            let mut copy = world.clone();
            // Runtime resources aren't cloned with a world; the session keeps reporting the
            // game's clock and input.
            if let Some(t) = world.resource::<Time>() {
                copy.insert_resource(*t);
            }
            if let Some(i) = world.resource::<Input>() {
                copy.insert_resource(i.clone());
            }
            s.world = copy;
        }
        *lock(&self.live.published_at) = Some(Instant::now());
        self.live.wanted_once.store(false, std::sync::atomic::Ordering::Relaxed);
        self.live.publishes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.engine.changes.notify();
    }

    /// Whether a call read or changed this session lately: the game copies its world for
    /// readers only then, so a game nobody is querying runs as it would without the engine.
    pub fn wanted(&self) -> bool {
        self.live.wanted_once.load(std::sync::atomic::Ordering::Relaxed)
            || lock(&self.live.wanted_at).is_some_and(|t| t.elapsed() < WANTED_FOR)
    }

    /// Records one frame the game drew, after presenting it. `gpu_timing` says whether its GPU
    /// can time passes at all, so `perf.stats` can tell "unsupported" from "not back yet".
    pub fn record_frame(&self, frame: FrameSample, gpu_timing: bool) {
        lock(&self.live.frames).push(frame, gpu_timing);
    }

    /// The op batches agents applied since the last call, oldest first. The game applies each
    /// with `velay_core::ops::apply_batch` before its next tick.
    /// Whether the game's frames are being measured just now: it then holds back the world
    /// copies it publishes for readers, which would show in the measurement.
    pub fn measuring(&self) -> bool {
        self.live.measuring.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn take_ops(&self) -> Vec<Vec<Op>> {
        std::mem::take(&mut *lock(&self.live.queue))
    }

    /// Records ops the game applied (they replay before the next recorded tick).
    pub fn record_ops(&self, ops: &[Op]) {
        lock(&self.live.rec).pending_ops.extend_from_slice(ops);
    }

    /// Records the input of one tick, just before the game runs it.
    pub fn record_tick(&self, input: &Input) {
        let mut rec = lock(&self.live.rec);
        if rec.ticks.len() >= MAX_RECORDED_TICKS {
            if !rec.full {
                rec.full = true;
                drop(rec);
                self.engine.log("live recording is full (an hour of ticks); later ticks aren't recorded");
            }
            return;
        }
        let ops = std::mem::take(&mut rec.pending_ops);
        rec.ticks.push((ops, input.clone()));
    }

    /// Logs a line to the engine log (`logs.tail` on the device).
    pub fn log(&self, msg: impl Into<String>) {
        self.engine.log(msg);
    }
}

/// A branch plus a generation number, so feeds notice when a branch is replaced.
pub(crate) struct BranchCell {
    pub generation: u64,
    pub branch: RwLock<Branch>,
}

/// A session plus a generation number, so feeds notice when a session is restarted.
pub(crate) struct SessionCell {
    pub generation: u64,
    pub session: Mutex<Session>,
}

/// Wakes viewer feeds when any world changes.
#[derive(Default)]
pub(crate) struct Notifier {
    seq: Mutex<u64>,
    cv: Condvar,
}

impl Notifier {
    /// Signals that something changed.
    pub fn notify(&self) {
        *lock(&self.seq) += 1;
        self.cv.notify_all();
    }

    /// The current change count.
    pub fn current(&self) -> u64 {
        *lock(&self.seq)
    }

    /// Blocks until the change count moves past `seen` or `timeout` passes.
    pub fn wait(&self, seen: u64, timeout: Duration) -> u64 {
        let g = lock(&self.seq);
        let (g, _) = self.cv.wait_timeout_while(g, timeout, |s| *s == seen).unwrap_or_else(|e| e.into_inner());
        *g
    }
}

/// The engine: worlds, branches, sessions, game code, GPU and stats. Shared by reference
/// (`&Engine` / `Arc<Engine>`); every method is safe to call from many threads at once.
pub struct Engine {
    pub(crate) project: Option<Project>,
    /// Where the worlds' assets are (fonts, images, models): the project's folder, or the
    /// unpacked bundle of a dev build on a device. Captures render with it.
    asset_root: Option<PathBuf>,
    pub(crate) code: RwLock<Arc<GameCode>>,
    pub(crate) trunk: Arc<RwLock<OpLog>>,
    pub(crate) branches: RwLock<BTreeMap<String, Arc<BranchCell>>>,
    pub(crate) sessions: RwLock<BTreeMap<String, Arc<SessionCell>>>,
    extensions: Vec<(String, Mutex<Box<dyn Extension>>)>,
    gpu: Mutex<Option<Arc<GpuWorker>>>,
    gpu_error: Mutex<Option<String>>,
    logs: Mutex<VecDeque<String>>,
    pub(crate) stats: Stats,
    pub(crate) changes: Notifier,
    /// Bumped when every world is replaced at once (a game-code reload).
    pub(crate) epoch: AtomicU64,
    gens: AtomicU64,
    persist: Option<Persister>,
    pub(crate) hot: Mutex<HotState>,
    pub(crate) last_capture_ms: Mutex<Option<f64>>,
    started: Instant,
    /// The person's side: what the agent said and asked, the sphere's state.
    pub(crate) ui: Mutex<crate::ui::UiState>,
    pub(crate) ui_changed: Condvar,
    /// Sessions running in real time on the server (`sim.run`), each with its stop flag.
    runners: Mutex<BTreeMap<String, Arc<std::sync::atomic::AtomicBool>>>,
    /// This engine, once it is shared (`Arc`): `sim.run`'s thread holds it weakly.
    me: std::sync::OnceLock<std::sync::Weak<Engine>>,
    /// Where the agent is working: the session or branch it last stepped, edited, captured or
    /// inspected (`session:play`), else `trunk`. A view of `focus` follows it.
    focus: Mutex<String>,
    /// When an agent last worked through the server (the terminal's Claude, MCP), so the
    /// person's side can show it working even when the studio didn't start it.
    agent_seen: Mutex<Option<Instant>>,
    /// Until when an agent said it's working (`ui.agent {state: "working"}`, from Claude Code's
    /// hooks: a turn's whole length, not only its engine calls).
    agent_until: Mutex<Option<Instant>>,
}

/// How long `ui.agent working` holds without another word: a turn that dies without `idle`
/// doesn't leave the sphere thinking forever.
const AGENT_HOLD: std::time::Duration = std::time::Duration::from_secs(600);

/// Calls from outside that aren't an agent working: watching and playing.
const PASSIVE: [&str; 6] = ["sim.input", "engine.status", "ui.feed", "ui.state", "perf.stats", "engine.methods"];

/// What a request reads or renders: the trunk, a branch, or a play session.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct Target {
    pub branch: Option<String>,
    pub session: Option<String>,
}

impl Target {
    pub fn label(&self) -> String {
        match (&self.session, &self.branch) {
            (Some(s), _) => format!("session:{s}"),
            (None, Some(b)) => format!("branch:{b}"),
            _ => "trunk".into(),
        }
    }

    /// Parses a feed target string: `trunk`, `branch:<name>` or `session:<name>` (a bare name
    /// means a session).
    pub fn parse(s: &str) -> Target {
        if s.is_empty() || s == "trunk" {
            Target::default()
        } else if let Some(b) = s.strip_prefix("branch:") {
            Target { branch: Some(b.into()), session: None }
        } else {
            Target { branch: None, session: Some(s.strip_prefix("session:").unwrap_or(s).into()) }
        }
    }
}

/// A camera for captures: an entity's camera, or an explicit eye/target.
#[derive(Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum CameraSpec {
    Entity {
        entity: EntityRef,
    },
    LookAt {
        eye: [f32; 3],
        target: [f32; 3],
        #[serde(default = "fov")]
        fov: f32,
    },
}

fn fov() -> f32 {
    50.0
}

/// One rendered image, the GPU time it took (ms) and the view it was taken from.
pub(crate) type Frame = (image::RgbaImage, f64, View);

/// Locks a mutex, ignoring poisoning: a panic in one agent's call must not wedge the engine.
pub(crate) fn lock<T: ?Sized>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Read-locks, ignoring poisoning.
pub(crate) fn rd<T: ?Sized>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}

/// Write-locks, ignoring poisoning.
pub(crate) fn wr<T: ?Sized>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

/// The message of a caught panic.
pub fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

/// Encodes an image as PNG, favouring speed: captures are viewed once, not archived.
pub(crate) fn png(img: &image::RgbaImage) -> Result<Vec<u8>> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    let mut out = Vec::new();
    img.write_with_encoder(PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Sub))?;
    Ok(out)
}

/// The `images` entry for a PNG.
pub(crate) fn image_json(png: &[u8], extra: Value) -> Value {
    let mut v = json!({"png_base64": base64::engine::general_purpose::STANDARD.encode(png)});
    if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
        o.extend(e);
    }
    v
}

fn list_names<V>(m: &BTreeMap<String, V>) -> String {
    if m.is_empty() { "none".into() } else { m.keys().map(String::as_str).collect::<Vec<_>>().join(", ") }
}

impl Engine {
    /// An engine for `game`, loading the trunk from `project` if given.
    pub fn new(game: Game, project: Option<Project>) -> Result<Engine> {
        let root = project.as_ref().map(|p| p.root.clone());
        Self::build(game, project, root)
    }

    /// An engine with no project to load or save whose worlds find their assets in `root`: a
    /// dev build's server on a device, where the game's bundle is unpacked. Without it the
    /// game's setup runs with no `AssetRoot` (fonts and images it loads are missing) and
    /// captures draw no textures.
    pub fn with_assets(game: Game, root: PathBuf) -> Result<Engine> {
        Self::build(game, None, Some(root))
    }

    fn build(game: Game, project: Option<Project>, asset_root: Option<PathBuf>) -> Result<Engine> {
        let mut world = World::new();
        if let Some(root) = &asset_root {
            world.insert_resource(velay_core::AssetRoot(root.clone()));
        }
        (game.setup)(&mut world);
        let trunk = match &project {
            Some(p) => p.load(world)?,
            None => OpLog::new(world),
        };
        let trunk = Arc::new(RwLock::new(trunk));
        let persist = match &project {
            Some(p) => Some(Persister::start(p.clone(), trunk.clone())?),
            None => None,
        };
        Ok(Engine {
            project,
            asset_root,
            code: RwLock::new(Arc::new(GameCode::Static(game))),
            trunk,
            branches: RwLock::default(),
            sessions: RwLock::default(),
            extensions: vec![
                ("forge".into(), Mutex::new(Box::new(velay_forge::Forge::default()))),
                ("platform".into(), Mutex::new(Box::new(velay_platform::Platform::default()))),
                ("ai".into(), Mutex::new(Box::new(velay_ai::Ai))),
            ],
            gpu: Mutex::new(None),
            gpu_error: Mutex::new(None),
            logs: Mutex::default(),
            stats: Stats::default(),
            changes: Notifier::default(),
            epoch: AtomicU64::new(0),
            gens: AtomicU64::new(1),
            persist,
            hot: Mutex::default(),
            last_capture_ms: Mutex::new(None),
            started: Instant::now(),
            ui: Mutex::default(),
            ui_changed: Condvar::new(),
            runners: Mutex::default(),
            me: std::sync::OnceLock::new(),
            focus: Mutex::new("trunk".into()),
            agent_seen: Mutex::new(None),
            agent_until: Mutex::new(None),
        })
    }

    /// Adds an extension (a namespace of methods). Its tools appear in `engine.tools` and MCP.
    pub fn add_extension(&mut self, ext: Box<dyn Extension>) {
        let ns = ext.namespace().to_string();
        self.extensions.retain(|(n, _)| *n != ns);
        self.extensions.push((ns, Mutex::new(ext)));
    }

    /// The project this engine serves, if any.
    pub fn project(&self) -> Option<&Project> {
        self.project.as_ref()
    }

    /// Read access to the trunk (its world and op log). Hold it briefly: commits wait for it.
    pub fn trunk(&self) -> RwLockReadGuard<'_, OpLog> {
        rd(&self.trunk)
    }

    /// Counts the times game code was swapped in (`code.reload`). A world stepped by older code
    /// is stale once this moves.
    pub fn code_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// The name of the game whose code is running.
    pub fn game_name(&self) -> &'static str {
        rd(&self.code).name()
    }

    /// Writes `world.json` now instead of waiting for the background writer.
    pub fn flush(&self) -> Result<()> {
        match &self.persist {
            Some(p) => p.flush(),
            None => Ok(()),
        }
    }

    /// Makes `world` (a running game's, already set up) the live session `name`, and returns the
    /// link the game uses to publish its world and take agents' ops. Also makes the world the
    /// trunk, so a device engine's default target is the game it runs.
    pub fn attach_live(self: &Arc<Self>, name: &str, world: &World) -> Result<LiveLink> {
        let code = rd(&self.code).clone();
        let live: Arc<Live> = Arc::default();
        lock(&live.rec).start = (world.resource::<Time>().map(|t| t.tick).unwrap_or(0), world.hash());
        let mut copy = world.clone();
        if let Some(t) = world.resource::<Time>() {
            copy.insert_resource(*t);
        }
        wr(&self.trunk).world = world.clone();
        let session = Session {
            world: copy,
            schedule: code.schedule()?,
            source: "live".into(),
            code,
            last_step: None,
            live: Some(live.clone()),
            net: None,
            save: None,
            feed: None,
            script_net: None,
        };
        wr(&self.sessions)
            .insert(name.into(), Arc::new(SessionCell { generation: self.next_gen(), session: Mutex::new(session) }));
        self.log(format!("live session {name} attached"));
        Ok(LiveLink { engine: self.clone(), name: name.into(), live })
    }

    /// Appends a line to the engine log (`logs.tail`).
    pub fn log(&self, msg: impl Into<String>) {
        let line = format!("[{:>8.2}s] {}", self.started.elapsed().as_secs_f32(), msg.into());
        let mut logs = lock(&self.logs);
        logs.push_back(line);
        while logs.len() > 1000 {
            logs.pop_front();
        }
    }

    /// Every method an agent can call, with its description and params schema. MCP tools are
    /// generated from this list.
    pub fn tools(&self) -> Vec<ToolDef> {
        let mut t = crate::tools::builtin_tools();
        for (_, ext) in &self.extensions {
            t.extend(lock(ext).tools());
        }
        t
    }

    /// Calls a method by name. Safe to call from many threads; a panic inside becomes an error.
    /// [`Engine::call`] for hosts that share the engine (the dev server): it also answers
    /// `sim.run`, which needs a thread of its own that outlives the request.
    pub fn call_shared(self: &Arc<Self>, method: &str, params: Value) -> Result<Value> {
        self.me.get_or_init(|| Arc::downgrade(self));
        self.call(method, params)
    }

    /// Marks this engine as shared, so `sim.run` works through plain [`Engine::call`] too (the
    /// studio and in-process MCP hold the engine in an `Arc` and call it directly).
    pub fn shared(self) -> Arc<Engine> {
        let e = Arc::new(self);
        let _ = e.me.set(Arc::downgrade(&e));
        e
    }

    /// `sim.run {session, running}`: steps a play session in real time on the server (at the
    /// world's tick rate, the network pumped between ticks), so viewers (`velay view --session`)
    /// and agents see the game as it plays while ops change it. `running: false` stops it.
    fn sim_run(self: &Arc<Self>, p: Value) -> Result<Value> {
        use std::sync::atomic::Ordering;
        let name = p.get("session").and_then(Value::as_str).unwrap_or("play").to_string();
        let running = p.get("running").and_then(Value::as_bool).unwrap_or(true);
        let mut runners = lock(&self.runners);
        if let Some(old) = runners.remove(&name) {
            old.store(false, Ordering::Relaxed);
        }
        if !running {
            return Ok(json!({"session": name, "running": false}));
        }
        self.session_or_start(&name)?;
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        runners.insert(name.clone(), flag.clone());
        let weak = Arc::downgrade(self);
        let session = name.clone();
        std::thread::Builder::new().name(format!("velay-run-{name}")).spawn(move || {
            let t0 = Instant::now();
            let mut done = 0u64;
            while flag.load(Ordering::Relaxed) {
                let Some(engine) = weak.upgrade() else { break };
                let hz = engine.project.as_ref().map(|p| p.config.tick_hz as f64).unwrap_or(60.0);
                let due = (t0.elapsed().as_secs_f64() * hz) as u64;
                // Catch up at most a quarter second at once, so a stall can't spiral.
                let ticks = due.saturating_sub(done).min((hz / 4.0) as u64);
                if ticks > 0 {
                    if let Err(e) =
                        engine.call("sim.step", json!({"session": session, "ticks": ticks, "__runner": true}))
                    {
                        log::warn!("sim.run {session} stopped: {e:#}");
                        break;
                    }
                    done = due;
                }
                drop(engine);
                std::thread::sleep(Duration::from_millis(4));
            }
        })?;
        Ok(json!({"session": name, "running": true}))
    }

    /// Sessions running in real time.
    fn running_sessions(&self) -> Vec<String> {
        lock(&self.runners).keys().cloned().collect()
    }

    /// Where the agent is working (see [`Engine::focus`]).
    pub fn focus(&self) -> String {
        lock(&self.focus).clone()
    }

    /// Notes a call that came through the server: unless it's only watching or playing
    /// ([`PASSIVE`]), an agent is at work.
    pub fn note_remote_call(&self, method: &str) {
        if !PASSIVE.contains(&method) {
            *lock(&self.agent_seen) = Some(Instant::now());
        }
    }

    /// Whether an agent is working: it said so (`ui.agent`), or it called through the server
    /// within `within`.
    pub fn agent_active(&self, within: std::time::Duration) -> bool {
        lock(&self.agent_until).is_some_and(|t| Instant::now() < t)
            || lock(&self.agent_seen).is_some_and(|t| t.elapsed() <= within)
    }

    /// `ui.agent {state}`: an agent outside the studio says it's `working` (a turn began, a
    /// tool ran) or `idle` (the turn ended).
    fn agent_state(&self, p: Value) -> Result<Value> {
        let state = p["state"].as_str().unwrap_or("");
        // What it is doing, when it says: kept until it says something else or goes idle.
        let doing = p["doing"].as_str().map(str::trim).filter(|d| !d.is_empty()).map(|d| d.chars().take(120).collect());
        match state {
            "working" => {
                *lock(&self.agent_until) = Some(Instant::now() + AGENT_HOLD);
                if let Some(d) = doing {
                    self.set_doing(Some(d));
                }
            }
            "idle" => {
                *lock(&self.agent_until) = None;
                *lock(&self.agent_seen) = None;
                self.set_doing(None);
            }
            other => bail!("ui.agent state is \"working\" or \"idle\", not {other:?}"),
        }
        Ok(json!({"state": state, "doing": lock(&self.ui).doing}))
    }

    /// Sets what the outside agent is doing, waking the views that show it when it changed.
    fn set_doing(&self, doing: Option<String>) {
        let mut ui = lock(&self.ui);
        if ui.doing != doing {
            ui.doing = doing;
            drop(ui);
            self.ui_changed.notify_all();
        }
    }

    /// Notes where an agent's call worked, for views that follow the agent.
    fn note_focus(&self, method: &str, p: &Value) {
        const WORK: [&str; 8] = [
            "sim.step",
            "sim.reset",
            "sim.run",
            "world.apply_ops",
            "view.capture",
            "view.inspect",
            "view.record",
            "world.query",
        ];
        if !WORK.contains(&method) || p.get("__runner").is_some() {
            return;
        }
        let target = match (p.get("session").and_then(Value::as_str), p.get("branch").and_then(Value::as_str)) {
            (Some(s), _) => format!("session:{s}"),
            (None, Some(b)) => format!("branch:{b}"),
            // Editing the trunk moves the focus there; reading it doesn't.
            _ if method == "world.apply_ops" => "trunk".into(),
            _ => return,
        };
        let mut f = lock(&self.focus);
        if *f != target {
            *f = target;
            drop(f);
            self.changes.notify();
        }
    }

    pub fn call(&self, method: &str, params: Value) -> Result<Value> {
        let p = if params.is_null() { json!({}) } else { params };
        if !PASSIVE.contains(&method) {
            self.want_live(&p, method == "world.apply_ops");
        }
        let t0 = Instant::now();
        let focus_params = p.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.dispatch(method, p)))
            .unwrap_or_else(|panic| Err(anyhow!("{method} panicked: {}", panic_message(&*panic))));
        self.stats.record(method, t0.elapsed(), r.is_ok());
        if let Err(e) = &r {
            self.log(format!("error in {method}: {e:#}"));
        } else {
            self.note_focus(method, &focus_params);
        }
        r
    }

    /// A call about to read or change a live session marks it wanted, and waits (briefly) for a
    /// fresh copy of the game's world when the last one is stale: the game copies only while
    /// wanted, so after a quiet spell the session holds an old one.
    ///
    /// A call that only changes the session (`once`: ops) wants a single fresh copy to check its
    /// ops against, not the [`WANTED_FOR`] of copies a reader gets; the game publishes again by
    /// itself once the ops are in. Otherwise every change a tool made (turning the view for a
    /// soak) cost the game five seconds of copies, 36 ms each on an iPhone 17 Pro, ten a second:
    /// enough late frames to make the pacer give up 120 (2026-12-21).
    fn want_live(&self, p: &Value, once: bool) {
        let Some(name) = p.get("session").and_then(Value::as_str) else { return };
        let Ok(cell) = self.session_cell(name) else { return };
        let Some(live) = lock(&cell.session).live.clone() else { return };
        if once {
            live.wanted_once.store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            *lock(&live.wanted_at) = Some(Instant::now());
        }
        let fresh = lock(&live.published_at).is_some_and(|t| t.elapsed() < FRESH_ENOUGH);
        if fresh {
            return;
        }
        let before = live.publishes.load(std::sync::atomic::Ordering::Relaxed);
        let started = Instant::now();
        while live.publishes.load(std::sync::atomic::Ordering::Relaxed) == before && started.elapsed() < FRESH_WAIT {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn dispatch(&self, method: &str, p: Value) -> Result<Value> {
        match method {
            "world.apply_ops" => self.apply_ops(p),
            "world.query" => self.query(p),
            "assets.info" => self.assets_info(p),
            "light.bake" => self.light_bake(p),
            "level.save" => self.level_save(p),
            "level.partition" => self.level_partition(p),
            "layout.make" => self.layout_make(p),
            "reflection.bake" => self.reflection_bake(p),
            "impostor.bake" => self.impostor_bake(p),
            "picture.cut" => self.picture_cut(p),
            "sim.input" => self.sim_input(p),
            "sim.run" => match self.me.get().and_then(std::sync::Weak::upgrade) {
                Some(me) => me.sim_run(p),
                None => bail!(
                    "sim.run needs a shared engine (the dev server, the studio); this one runs inside a single call"
                ),
            },
            "world.schema" => self.schema(p),
            "world.undo" => self.undo(p),
            "world.log" => self.history(p),
            "world.branch" => self.branch(p),
            "world.merge" => self.merge(p),
            "world.bisect" => self.bisect(p),
            "history.step" => self.history_step(p),
            "history.list" => self.history_list(p),
            "history.goto" => self.history_goto(p),
            "world.branches" => {
                let cells: Vec<(String, Arc<BranchCell>)> =
                    rd(&self.branches).iter().map(|(n, c)| (n.clone(), c.clone())).collect();
                Ok(json!(cells.iter().map(|(n, c)| {
                    let b = rd(&c.branch);
                    json!({"name": n, "base": b.base, "ops": b.log.entries.len(), "entities": b.log.world.entity_count()})
                }).collect::<Vec<_>>()))
            }
            "world.snapshot" => {
                let t: Target = serde_json::from_value(p)?;
                self.with_world(&t, |w| Ok(serde_json::to_value(w.snapshot())?))
            }
            "sim.reset" => self.sim_reset(p),
            "sim.step" => self.sim_step(p),
            "view.capture" => self.capture(p),
            "lang.check" => self.lang_check(p),
            "view.trace" => self.trace(p),
            "view.inspect" => self.inspect(p),
            "device.recording" => self.recording(p),
            "ui.agent" => self.agent_state(p),
            "ui.say" | "ui.ask" | "ui.answer" | "ui.tell" | "ui.status" | "ui.feed" | "ui.demo" => {
                self.ui_call(method, p)
            }
            "history.timelapse" => self.timelapse(p),
            "forge.preview" => self.forge_preview(p),
            "view.record" => self.record(p),
            "view.compare" => self.compare(p),
            "playtest.run" => self.playtest(p),
            "playtest.fuzz" => self.fuzz(p),
            "physics.debug" => self.physics_debug(p),
            "code.build" => self.code_build(p),
            "code.reload" => self.code_reload(p),
            "engine.status" => Ok(self.status()),
            "perf.stats" => Ok(self.perf()),
            "perf.frames" => self.perf_frames(p),
            "engine.tools" => Ok(json!(
                self.tools()
                    .into_iter()
                    .map(|t| json!({
                        "name": t.name, "description": t.description, "inputSchema": t.input_schema
                    }))
                    .collect::<Vec<_>>()
            )),
            "logs.tail" => {
                let n = p.get("n").and_then(Value::as_u64).unwrap_or(50) as usize;
                let filter = p.get("contains").and_then(Value::as_str);
                let logs = lock(&self.logs);
                let lines: Vec<&String> = logs.iter().filter(|l| filter.is_none_or(|f| l.contains(f))).collect();
                Ok(json!(lines[lines.len().saturating_sub(n)..]))
            }
            _ => {
                // Forged meshes come back with their lookdev sheet and measures by default, so
                // every change is seen without asking (`preview: false` opts out).
                let preview = matches!(method, "forge.model" | "forge.humanoid" | "forge.rig" | "forge.strands")
                    && p.get("preview").and_then(Value::as_bool) != Some(false);
                let r = self.call_extension(method, p)?;
                Ok(if preview { self.attach_preview(r) } else { r })
            }
        }
    }

    fn call_extension(&self, method: &str, params: Value) -> Result<Value> {
        let ns = method.split('.').next().unwrap_or("");
        let Some((_, ext)) = self.extensions.iter().find(|(n, _)| n == ns) else {
            bail!("unknown method {method:?}; engine_tools lists every method");
        };
        let mut ext = lock(ext);
        // The extension works on a scratch copy of the trunk, so a slow call (meshing, a
        // provider request) never blocks commits. Its ops merge back like a branch's.
        let (mut scratch, base) = {
            let t = rd(&self.trunk);
            (OpLog::resume(t.world.clone(), t.head()), t.head())
        };
        let ctx = ExtContext { project_root: self.project.as_ref().map(|p| p.root.as_path()), trunk: &mut scratch };
        let mut result = ext.call(ctx, method, params)?;
        drop(ext);
        if !scratch.entries.is_empty() {
            let branch = Branch { name: method.to_string(), base, log: scratch };
            let report = {
                let mut t = wr(&self.trunk);
                let first = t.entries.len();
                let report = t.merge(&branch, ns);
                self.persist(&t.entries[first..])?;
                report
            };
            self.changes.notify();
            if !report.conflicts.is_empty()
                && let Some(o) = result.as_object_mut()
            {
                o.insert("merge_conflicts".into(), serde_json::to_value(&report.conflicts)?);
            }
        }
        Ok(result)
    }

    // ----- world access -----

    pub(crate) fn branch_cell(&self, name: &str) -> Result<Arc<BranchCell>> {
        let map = rd(&self.branches);
        map.get(name).cloned().ok_or_else(|| {
            anyhow!("no branch {name:?} (open branches: {}; world_branch creates one)", list_names(&map))
        })
    }

    pub(crate) fn session_cell(&self, name: &str) -> Result<Arc<SessionCell>> {
        let map = rd(&self.sessions);
        map.get(name)
            .cloned()
            .ok_or_else(|| anyhow!("no session {name:?} (running: {}; sim_reset starts one)", list_names(&map)))
    }

    /// Runs `f` on the target world under its lock.
    pub(crate) fn with_world<R>(&self, t: &Target, f: impl FnOnce(&World) -> Result<R>) -> Result<R> {
        if let Some(s) = &t.session {
            let cell = self.session_cell(s)?;
            let s = lock(&cell.session);
            return f(&s.world);
        }
        if let Some(b) = &t.branch {
            let cell = self.branch_cell(b)?;
            let b = rd(&cell.branch);
            return f(&b.log.world);
        }
        f(&rd(&self.trunk).world)
    }

    /// A copy of a play session's world (the studio shows demonstrations from it).
    pub fn session_world(&self, name: &str) -> Result<World> {
        let cell = self.session_cell(name)?;
        let s = lock(&cell.session);
        Ok(s.world.clone())
    }

    /// The project's folder, when the engine has one.
    pub(crate) fn project_root(&self) -> Option<std::path::PathBuf> {
        self.project.as_ref().map(|p| p.root.clone())
    }

    /// A copy of the target world, taken under its lock (resources are not copied).
    pub(crate) fn clone_world(&self, t: &Target) -> Result<World> {
        self.with_world(t, |w| Ok(w.clone()))
    }

    pub(crate) fn persist(&self, entries: &[LogEntry]) -> Result<()> {
        match &self.persist {
            Some(p) => p.append(entries),
            None => Ok(()),
        }
    }

    // ----- world methods -----

    pub(crate) fn apply_ops(&self, p: Value) -> Result<Value> {
        let mut ops: Vec<Op> = serde_json::from_value(p.get("ops").cloned().context("missing ops")?)
            .context("ops must be a list of {op: spawn|despawn|set|patch|remove|rename, ...}")?;
        let author = p.get("author").and_then(Value::as_str).unwrap_or("agent");
        let want_hash = p.get("hash").and_then(Value::as_bool).unwrap_or(false);
        // Approved values: locks are enforced in the commit; an override needs a reason.
        let overriding = crate::history::override_reason(&p)?;
        crate::history::stamp_approvals(&mut ops, author);
        let commit = |log: &mut OpLog| -> Result<(Value, usize)> {
            let first = log.entries.len();
            let outcomes = log
                .commit_with(author, &ops, overriding.as_deref())
                .map_err(|e| anyhow!("{:#}; nothing was applied (a batch is all-or-none)", anyhow::Error::from(e)))?;
            let spawned: Vec<Value> = outcomes
                .iter()
                .filter_map(|o| o.spawned)
                .map(|e| json!({"id": e, "name": log.world.name(e)}))
                .collect();
            let mut r = json!({"applied": ops.len(), "spawned": spawned, "head": log.head()});
            if want_hash {
                r["hash"] = json!(log.world.hash());
            }
            crate::history::report_override(&mut r, &log.entries[first..], overriding.as_deref());
            Ok((r, first))
        };
        if let Some(name) = p.get("session").and_then(Value::as_str) {
            // A running session is a scratch copy: patch it in place for debugging ("turn off
            // autostep and step again"). Nothing is logged or saved; sim.reset discards it.
            // Approved locks aren't enforced here for the same reason: nothing reaches the trunk.
            let cell = self.session_cell(name)?;
            let r = {
                let mut s = lock(&cell.session);
                let outcomes = velay_core::ops::apply_batch(&mut s.world, &ops).map_err(|e| {
                    anyhow!("{:#}; nothing was applied (a batch is all-or-none)", anyhow::Error::from(e))
                })?;
                if let Some(live) = &s.live {
                    // A live game: the same batch lands in the running world on its next frame.
                    lock(&live.queue).push(ops.clone());
                }
                let spawned: Vec<Value> = outcomes
                    .iter()
                    .filter_map(|o| o.spawned)
                    .map(|e| json!({"id": e, "name": s.world.name(e)}))
                    .collect();
                let mut r = json!({"applied": ops.len(), "spawned": spawned, "session": name, "persisted": false,
                    "note": "applied to the running session only: not in the op log or world.json; sim.reset discards it"});
                if want_hash {
                    r["hash"] = json!(s.world.hash());
                }
                r
            };
            self.changes.notify();
            return Ok(r);
        }
        let result = match p.get("branch").and_then(Value::as_str) {
            Some(b) => {
                let cell = self.branch_cell(b)?;
                let mut br = wr(&cell.branch);
                commit(&mut br.log)?.0
            }
            None => {
                let mut t = wr(&self.trunk);
                let (r, first) = commit(&mut t)?;
                self.persist(&t.entries[first..])?;
                r
            }
        };
        self.changes.notify();
        Ok(result)
    }

    /// `physics.debug`: the physics world around one entity (body, colliders, nearby colliders
    /// with distances and normals, the character controller's ground state).
    fn physics_debug(&self, p: Value) -> Result<Value> {
        let t: Target = serde_json::from_value(p.clone())?;
        let entity: EntityRef =
            serde_json::from_value(p.get("entity").cloned().context("missing entity (a name or id)")?)
                .context("entity must be a name or an id")?;
        let radius = p.get("radius").and_then(Value::as_f64).unwrap_or(3.0).clamp(0.0, 1000.0) as f32;
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
        self.with_world(&t, |w| {
            let e = w.resolve(&entity)?;
            let mut r = velay_sim::debug_report(w, e, radius, limit);
            r["target"] = json!(t.label());
            Ok(r)
        })
    }

    fn query(&self, p: Value) -> Result<Value> {
        let t: Target = serde_json::from_value(p.clone())?;
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
        let only: Option<Vec<String>> = p.get("components").and_then(|v| serde_json::from_value(v.clone()).ok());
        let names_only = p.get("names_only").and_then(Value::as_bool).unwrap_or(false);
        self.with_world(&t, |w| {
            let mut ids: Vec<velay_core::EntityId> = if let Some(names) = p.get("entities").and_then(Value::as_array) {
                names
                    .iter()
                    .map(|v| {
                        serde_json::from_value::<EntityRef>(v.clone())
                            .map_err(anyhow::Error::from)
                            .and_then(|r| Ok(w.resolve(&r)?))
                    })
                    .collect::<Result<_>>()?
            } else if let Some(with) = p.get("with").and_then(Value::as_array) {
                let names: Vec<&str> = with.iter().filter_map(Value::as_str).collect();
                w.with_components(&names)
            } else {
                w.entities().collect()
            };
            if let Some(tag) = p.get("tag").and_then(Value::as_str) {
                let tags = w.view::<velay_core::Tags>();
                ids.retain(|e| tags.get(*e).is_some_and(|t| t.0.iter().any(|x| x == tag)));
            }
            let total = ids.len();
            let entities: Vec<Value> = ids
                .into_iter()
                .take(limit)
                .map(|e| {
                    if names_only {
                        return json!({"id": e, "name": w.name(e)});
                    }
                    let mut comps = w.components_json(e);
                    if let Some(only) = &only {
                        comps.retain(|k, _| only.contains(k));
                    }
                    // (Smoke, water and cloth keep all their cells and points in the world: nothing to read by eye.)
                    if only.is_none() {
                        for v in comps.values_mut() {
                            let long = serde_json::to_string(v).map_or(0, |s| s.len());
                            if long > LONG {
                                *v = json!(format!("{long} bytes, left out; name it in `components` to get it"));
                            }
                        }
                    }
                    json!({"id": e, "name": w.name(e), "components": comps})
                })
                .collect();
            let mut r = json!({"total": total, "entities": entities, "version": w.version()});
            if total > limit {
                r["truncated"] =
                    json!(format!("showing {limit} of {total}; raise limit or filter with entities/with/tag"));
            }
            if p.get("hash").and_then(Value::as_bool).unwrap_or(false) {
                r["hash"] = json!(w.hash());
            }
            Ok(r)
        })
    }

    fn schema(&self, p: Value) -> Result<Value> {
        let want = p.get("component").and_then(Value::as_str);
        let t = rd(&self.trunk);
        let w = &t.world;
        let comps: Vec<Value> = w
            .component_infos()
            .iter()
            .filter(|i| want.is_none_or(|n| n == i.name))
            .map(|i| if want.is_some() { json!({"name": i.name, "schema": i.schema()}) } else { json!(i.name) })
            .collect();
        if let Some(n) = want
            && comps.is_empty()
        {
            bail!(
                "no registered component {n:?}; world_schema with no params lists them (unregistered names are free-form JSON)"
            );
        }
        let mut r = json!({"components": comps, "dynamic_components": w.dynamic_component_names()});
        if p.get("op_schema").and_then(Value::as_bool).unwrap_or(false) {
            r["op_schema"] = serde_json::to_value(velay_core::schemars::schema_for!(Op))?;
        }
        Ok(r)
    }

    fn undo(&self, p: Value) -> Result<Value> {
        let n = p.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
        let overriding = crate::history::override_reason(&p)?;
        let undo = |log: &mut OpLog| -> Result<(usize, usize)> {
            let first = log.entries.len();
            if log.entries.is_empty() {
                bail!("nothing to undo (only ops committed since the server started can be undone)");
            }
            Ok((log.undo_with("undo", n, overriding.as_deref())?, first))
        };
        let undone = match p.get("branch").and_then(Value::as_str) {
            Some(b) => {
                let cell = self.branch_cell(b)?;
                let mut br = wr(&cell.branch);
                undo(&mut br.log)?.0
            }
            None => {
                let mut t = wr(&self.trunk);
                let (u, first) = undo(&mut t)?;
                self.persist(&t.entries[first..])?;
                u
            }
        };
        self.changes.notify();
        Ok(json!({"undone": undone}))
    }

    fn history(&self, p: Value) -> Result<Value> {
        let since = p.get("since").and_then(Value::as_u64).unwrap_or(0);
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
        let render = |log: &OpLog| {
            let entries = log.since(since);
            let start = entries.len().saturating_sub(limit);
            json!({"head": log.head(), "total": entries.len(), "entries": entries[start..].iter().map(|e| {
                let mut row = json!({"seq": e.seq, "author": e.author, "op": e.op});
                if let Some(o) = &e.overrode {
                    row["override"] = json!(o);
                }
                row
            }).collect::<Vec<_>>()})
        };
        match p.get("branch").and_then(Value::as_str) {
            Some(b) => Ok(render(&rd(&self.branch_cell(b)?.branch).log)),
            None => Ok(render(&rd(&self.trunk))),
        }
    }

    pub(crate) fn next_gen(&self) -> u64 {
        self.gens.fetch_add(1, Ordering::Relaxed)
    }

    fn branch(&self, p: Value) -> Result<Value> {
        let name = p.get("name").and_then(Value::as_str).context("missing name")?.to_string();
        if name.is_empty() || name.contains(':') {
            bail!("branch names can't be empty or contain ':'");
        }
        if rd(&self.branches).contains_key(&name) {
            bail!("branch {name:?} already exists (world_merge it, or pick another name)");
        }
        let b = rd(&self.trunk).fork(&name);
        let base = b.base;
        {
            let mut map = wr(&self.branches);
            if map.contains_key(&name) {
                bail!("branch {name:?} already exists");
            }
            map.insert(name.clone(), Arc::new(BranchCell { generation: self.next_gen(), branch: RwLock::new(b) }));
        }
        self.log(format!("forked branch {name} at {base}"));
        Ok(json!({"name": name, "base": base}))
    }

    fn merge(&self, p: Value) -> Result<Value> {
        let name = p.get("name").and_then(Value::as_str).context("missing name")?;
        let keep = p.get("keep").and_then(Value::as_bool).unwrap_or(false);
        let overriding = crate::history::override_reason(&p)?;
        let cell = self.branch_cell(name)?;
        let (report, head, fresh) = {
            let b = rd(&cell.branch);
            let mut t = wr(&self.trunk);
            let first = t.entries.len();
            let report = t.merge_with(&b, &format!("merge:{name}"), overriding.as_deref());
            self.persist(&t.entries[first..])?;
            // A kept branch continues from the merged trunk, so a later merge doesn't replay
            // what already landed.
            let fresh = keep.then(|| t.fork(name));
            (report, t.head(), fresh)
        };
        {
            let mut map = wr(&self.branches);
            match fresh {
                // A new generation: feeds of this branch resend it whole.
                Some(b) => {
                    map.insert(
                        name.to_string(),
                        Arc::new(BranchCell { generation: self.next_gen(), branch: RwLock::new(b) }),
                    );
                }
                None => {
                    map.remove(name);
                }
            }
        }
        self.changes.notify();
        self.log(format!("merged {name}: {} applied, {} conflicts", report.applied, report.conflicts.len()));
        Ok(json!({"applied": report.applied, "conflicts": report.conflicts, "head": head, "kept": keep}))
    }

    // ----- play sessions -----

    pub(crate) fn sim_reset(&self, p: Value) -> Result<Value> {
        let name = p.get("session").and_then(Value::as_str).unwrap_or("play").to_string();
        let from = p.get("branch").and_then(Value::as_str);
        let mut world = match from {
            Some(b) => rd(&self.branch_cell(b)?.branch).log.world.clone(),
            None => rd(&self.trunk).world.clone(),
        };
        let code = rd(&self.code).clone();
        if let Some(p) = &self.project {
            world.insert_resource(velay_core::AssetRoot(p.root.clone()));
        }
        if let Some(s) = p.get("scenario").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            world.insert_resource(velay_core::Scenario(s.to_string()));
        }
        code.setup(&mut world)?;
        // Sound, when this process plays it (the studio's Play): given here and not left to
        // setup, which in hot-reloaded game code can't see that the host allowed it.
        velay_sim::allow_audio(&mut world);
        let hz = self.project.as_ref().map(|p| p.config.tick_hz).unwrap_or(60.0);
        world.insert_resource(Time::with_hz(hz));
        world.insert_resource(Input::default());
        let schedule = code.schedule()?;
        let systems: Vec<String> = schedule.names().into_iter().map(String::from).collect();
        let entities = world.entity_count();
        let session = Session {
            world,
            schedule,
            source: from.unwrap_or("trunk").to_string(),
            code,
            last_step: None,
            live: None,
            net: None,
            save: None,
            feed: None,
            script_net: None,
        };
        wr(&self.sessions)
            .insert(name.clone(), Arc::new(SessionCell { generation: self.next_gen(), session: Mutex::new(session) }));
        self.changes.notify();
        Ok(json!({"session": name, "systems": systems, "entities": entities}))
    }

    /// The named session, started from the trunk if it doesn't exist yet.
    pub(crate) fn session_or_start(&self, name: &str) -> Result<Arc<SessionCell>> {
        if let Ok(c) = self.session_cell(name) {
            return Ok(c);
        }
        self.sim_reset(json!({"session": name}))?;
        self.session_cell(name)
    }

    /// `assets.info`: a mesh's bounds and counts, or an image's size, so an agent sizes a model
    /// before placing it.
    fn assets_info(&self, p: Value) -> Result<Value> {
        let path = p.get("path").and_then(Value::as_str).context("assets.info needs {path: \"assets/x.glb\"}")?;
        let root = self.project.as_ref().map(|p| p.root.clone()).context("assets.info needs a project")?;
        let full = root.join(path);
        anyhow::ensure!(full.exists(), "no asset at {path} (paths are relative to the project folder)");
        let ext = full.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "glb" | "gltf") {
            let mesh = velay_assets::load_mesh(&full).with_context(|| format!("reading {path}"))?;
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for v in &mesh.positions {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            let size: Vec<f64> = (0..3).map(|k| round3((hi[k] - lo[k]).max(0.0) as f64)).collect();
            let mut r = json!({
                "path": path, "kind": "mesh",
                "bounds": {"min": lo.map(|x| round3(x as f64)), "max": hi.map(|x| round3(x as f64)), "size": size},
                "vertices": mesh.positions.len(), "triangles": mesh.indices.len() / 3,
                "note": "sizes are in metres at scale 1; the origin is where the Transform places it (min.y 0 sits on the ground)",
            });
            if let Some(h) = p.get("height").and_then(Value::as_f64)
                && size[1] > 0.0
            {
                r["scale_for_height"] = json!(round3(h / size[1]));
            }
            return Ok(r);
        }
        if ext == velay_render::MOSAIC {
            let [w, h] = velay_render::Mosaic::open(&full)?.size;
            return Ok(json!({"path": path, "kind": "cut picture", "width": w, "height": h}));
        }
        let (w, h) = image::image_dimensions(&full)
            .with_context(|| format!("{path} isn't a mesh (.glb/.gltf) or an image I can read"))?;
        Ok(json!({"path": path, "kind": "image", "width": w, "height": h}))
    }

    /// `light.bake {entity?, rays?, bounces?, branch?|session?}`: works out the bounce light of a
    /// [`velay_core::LightProbes`] volume and of every [`velay_core::LightMap`] (or of `entity`'s alone) from the
    /// world as it stands, writes it under `assets/probes/` and `assets/lightmaps/`, and points them at it (an
    /// op, like any other change).
    fn light_bake(&self, p: Value) -> Result<Value> {
        use velay_core::{LightMap, LightProbes};
        let t: Target = serde_json::from_value(p.clone())?;
        self.project.as_ref().context("light.bake needs a project")?;
        let world = self.whole_scene(&t)?;
        let (volume, maps) = match p.get("entity") {
            Some(v) => {
                let r: velay_core::EntityRef =
                    serde_json::from_value(v.clone()).context("entity is a name or an id")?;
                let e = world.resolve(&r)?;
                let (l, m) = (world.get::<LightProbes>(e), world.get::<LightMap>(e));
                anyhow::ensure!(
                    l.is_some() || m.is_some(),
                    "{v} has no LightProbes or LightMap: add one with {{op: \"set\", component: \"LightProbes\", value: {{}}}}"
                );
                Self::not_from_level(&t, &world, e)?;
                (l.map(|l| (e, l)), m.map(|m| (e, m)).into_iter().collect())
            }
            None => {
                let own = |e: &velay_core::EntityId| Self::not_from_level(&t, &world, *e).is_ok();
                let maps = world.view::<LightMap>();
                let mine: Vec<_> = maps.iter().filter(|(e, _)| own(e)).map(|(e, m)| (e, m.clone())).collect();
                let all = world.view::<LightProbes>();
                let volumes: Vec<_> = all.iter().filter(|(e, _)| own(e)).collect();
                let n = volumes.len();
                anyhow::ensure!(n < 2, "the world has {n} LightProbes: say which with {{entity}}");
                let volume = volumes.into_iter().next().map(|(e, l)| (e, l.clone()));
                if volume.is_none() && mine.is_empty() {
                    if let Some(e) = all.iter().map(|(e, _)| e).chain(maps.iter().map(|(e, _)| e)).next() {
                        Self::not_from_level(&t, &world, e)?;
                    }
                    bail!(
                        "no LightProbes or LightMap in the world: spawn {{components: {{Transform: {{}}, LightProbes: {{}}}}}} \
                         first (size [0,0,0] takes in the whole scene)"
                    );
                }
                (volume, mine)
            }
        };
        // What will move is lit by this light but mustn't leave its own mark where it stands now.
        let movers = movers(&world);
        let moves = |e: velay_core::EntityId| movers.contains(&e);
        let called = |e: velay_core::EntityId| world.name(e).map_or_else(|| e.0.to_string(), String::from);
        if let Some((e, _)) = maps.iter().find(|(e, _)| moves(*e)) {
            bail!("{} moves, and light baked onto it would move with it: take its LightMap away", called(*e));
        }
        let mut out: Vec<velay_core::EntityId> = movers.iter().copied().collect();
        out.sort_unstable();
        let left_out: Vec<String> = out.into_iter().map(called).collect();
        let number = |k: &str, d: u32| p.get(k).and_then(Value::as_u64).map_or(d, |v| v.min(1 << 16) as u32);
        let standard = velay_render::BakeSettings::default();
        let settings = velay_render::BakeSettings {
            rays: number("rays", standard.rays),
            bounces: number("bounces", standard.bounces),
        };
        let root = self.asset_root.as_deref();
        let t0 = Instant::now();
        let mut told = json!({"rays": settings.rays, "bounces": settings.bounces, "left_out": left_out});
        // (All is worked out before any of it is written, so that a mistake in one leaves the rest as it was.)
        let lit = velay_render::bake_maps(&world, root, &maps, settings, &moves)?;
        if let Some((entity, volume)) = volume {
            let center =
                velay_core::global_transforms(&world).get(&entity).map_or(glam::Vec3::ZERO, |m| m.w_axis.truncate());
            let grid = velay_render::bake_probes(&world, root, &volume, center, settings, &moves)?;
            let bytes = grid.to_bytes();
            let asset = self.keep_bake(&p, &t, &world, entity, ("probes", "probes"), "LightProbes", &bytes)?;
            let more = json!({
                "asset": asset, "bytes": bytes.len(), "probes": grid.light.len(), "counts": grid.counts,
                "min": grid.min.to_array(), "size": grid.size.to_array(), "inside_something": grid.buried,
            });
            told.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        }
        let mut done = Vec::new();
        for ((entity, _), file) in maps.iter().zip(&lit) {
            let bytes = file.to_bytes();
            let asset = self.keep_bake(&p, &t, &world, *entity, ("lightmaps", "light"), "LightMap", &bytes)?;
            done.push(json!({
                "entity": called(*entity), "asset": asset, "bytes": bytes.len(), "size": file.size, "texels": round3(file.texels as f64),
            }));
        }
        if !done.is_empty() {
            told["maps"] = done.into();
        }
        told["ms"] = json!(round3(t0.elapsed().as_secs_f64() * 1000.0));
        Ok(told)
    }

    /// Writes what was baked for `entity` to `assets/<folder>/<its name>.<ending>` and points its
    /// `component` at the file. Returns the asset path.
    #[allow(clippy::too_many_arguments)]
    fn keep_bake(
        &self,
        p: &Value,
        t: &Target,
        world: &World,
        entity: velay_core::EntityId,
        kind: (&str, &str),
        component: &str,
        bytes: &[u8],
    ) -> Result<String> {
        let asset = self.keep_file(t, world, entity, kind, "", bytes)?;
        let mut set = json!({
            "ops": [{"op": "patch", "entity": entity, "component": component, "value": {"asset": asset}}]
        });
        for k in ["author", "branch", "session"] {
            if let Some(v) = p.get(k) {
                set[k] = v.clone();
            }
        }
        self.apply_ops(set)?;
        Ok(asset)
    }

    /// Writes what was baked for `entity` to `assets/<folder>/<its name><which>.<ending>`, and returns that path.
    pub(crate) fn keep_file(
        &self,
        t: &Target,
        world: &World,
        entity: velay_core::EntityId,
        (folder, ending): (&str, &str),
        which: &str,
        bytes: &[u8],
    ) -> Result<String> {
        let root = self.project.as_ref().map(|p| p.root.clone()).context("baking needs a project")?;
        // A branch's or a session's bake keeps to a file of its own: the trunk goes on reading its.
        let mut name = world.name(entity).map_or_else(|| format!("{folder}_{}", entity.0), String::from);
        if let Some(b) = t.session.as_ref().or(t.branch.as_ref()) {
            name = format!("{name}-{b}");
        }
        let mut file: String =
            name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_".contains(c) { c } else { '_' }).collect();
        let same = |e| e != entity && world.name(e).is_some_and(|n| n != name && n.eq_ignore_ascii_case(&name));
        if file != name || world.entities().any(same) {
            // Another's name may come out the same once its spaces or its letters are gone, or on a
            // disk that takes "Hall" and "hall" for one file.
            file = format!("{file}-{}", entity.0);
        }
        let name = file;
        let asset = format!("assets/{folder}/{name}{which}.{ending}");
        let file = root.join(&asset);
        std::fs::create_dir_all(file.parent().unwrap())?;
        // Whole or not at all: a view that is open may be reading it.
        let part = file.with_extension("part");
        std::fs::write(&part, bytes)
            .and_then(|_| std::fs::rename(&part, &file))
            .with_context(|| format!("writing {asset}"))?;
        Ok(asset)
    }

    /// `reflection.bake {entity?, branch?|session?}`: looks around from a
    /// [`velay_core::ReflectionProbe`] (or, with no `entity`, from each one in the world), writes
    /// what it sees under `assets/reflections/` and points the probe at it.
    fn reflection_bake(&self, p: Value) -> Result<Value> {
        use velay_core::ReflectionProbe;
        let t: Target = serde_json::from_value(p.clone())?;
        self.project.as_ref().context("reflection.bake needs a project")?;
        let mut world = self.whole_scene(&t)?;
        // Those a level brings, which can only be baked where they were made.
        let mut in_levels: Vec<Value> = Vec::new();
        let probes: Vec<(velay_core::EntityId, ReflectionProbe)> = match p.get("entity") {
            Some(v) => {
                let r: velay_core::EntityRef =
                    serde_json::from_value(v.clone()).context("entity is a name or an id")?;
                let e = world.resolve(&r)?;
                let probe = world.get::<ReflectionProbe>(e).with_context(|| {
                    format!(
                        "{v} has no ReflectionProbe: add one with {{op: \"set\", component: \"ReflectionProbe\", \
                         value: {{size: [width, height, depth]}}}}"
                    )
                })?;
                Self::not_from_level(&t, &world, e)?;
                vec![(e, probe)]
            }
            None => {
                let all = world.view::<ReflectionProbe>();
                let (own, theirs): (Vec<_>, Vec<_>) =
                    all.iter().partition(|(e, _)| Self::not_from_level(&t, &world, *e).is_ok());
                in_levels = theirs.iter().map(|(e, _)| world.name(*e).map_or_else(|| json!(e), |n| json!(n))).collect();
                if let (true, Some((e, _))) = (own.is_empty(), theirs.first()) {
                    Self::not_from_level(&t, &world, *e)?;
                }
                own.into_iter().map(|(e, r)| (e, r.clone())).collect()
            }
        };
        anyhow::ensure!(
            !probes.is_empty(),
            "no ReflectionProbe in the world: spawn {{components: {{Transform: {{translation: the room's middle}}, \
             ReflectionProbe: {{size: [width, height, depth]}}}}}} first"
        );
        let mut left_out: Vec<String> = Vec::new();
        let mut movers: Vec<velay_core::EntityId> = movers(&world).into_iter().collect();
        movers.sort_by_key(|e| e.0);
        for e in movers {
            // (A cloth and a decal are drawn without a renderer too.)
            let bare = world.remove::<velay_core::Cloth>(e).is_some() | world.remove::<velay_core::Decal>(e).is_some();
            if world.remove::<velay_core::MeshRenderer>(e).is_some() || bare {
                left_out.push(world.name(e).map_or_else(|| e.0.to_string(), String::from));
            }
        }
        let gpu = self.gpu()?;
        let mut baked = Vec::new();
        for (e, probe) in probes {
            let t0 = Instant::now();
            let at = velay_core::global_transform(&world, e).w_axis.truncate();
            let (cube, skipped) = gpu.bake_reflection(world.clone(), probe, at)?;
            let bytes = cube.to_bytes();
            for name in skipped.into_iter().map(|e| world.name(e).map_or_else(|| e.0.to_string(), String::from)) {
                if !left_out.contains(&name) {
                    left_out.push(name);
                }
            }
            let asset = self.keep_bake(&p, &t, &world, e, ("reflections", "mirror"), "ReflectionProbe", &bytes)?;
            baked.push(json!({
                "entity": world.name(e).map_or_else(|| json!(e.0), |n| json!(n)), "asset": asset, "bytes": bytes.len(),
                "ms": round3(t0.elapsed().as_secs_f64() * 1000.0),
            }));
        }
        let mut out = json!({"baked": baked, "left_out": left_out});
        if !in_levels.is_empty() {
            out["not_baked_in_levels"] = json!(in_levels);
        }
        Ok(out)
    }

    /// `sim.input {session, events, held?, text?, screen?}`: a person's device input for a
    /// session (a live view's clicks and keys), queued and delivered a tick at a time by the
    /// session's next steps. `session: "focus"` means the session the agent is working in.
    /// Events: `{type: "move"|"down"|"up"|"scroll"|"leave", x, y, dx?, dy?}` in pixels on
    /// `screen`.
    fn sim_input(&self, p: Value) -> Result<Value> {
        let mut name = p.get("session").and_then(Value::as_str).unwrap_or("play").to_string();
        if name == "focus" {
            name = self
                .focus()
                .strip_prefix("session:")
                .map(String::from)
                .context("the agent isn't working in a session")?;
        }
        let cell = self.session_cell(&name)?;
        let mut s = lock(&cell.session);
        let feed = s.feed.get_or_insert_with(Default::default);
        use velay_core::PointerKind::Mouse;
        for ev in p.get("events").and_then(Value::as_array).into_iter().flatten() {
            let at = [ev["x"].as_f64().unwrap_or(0.0) as f32, ev["y"].as_f64().unwrap_or(0.0) as f32];
            match ev["type"].as_str().unwrap_or("") {
                "move" => feed.pointers.moved(0, Mouse, at),
                "down" => feed.pointers.pressed(0, Mouse, at, true),
                "up" => feed.pointers.pressed(0, Mouse, at, false),
                "scroll" => feed.pointers.scrolled(
                    0,
                    Mouse,
                    at,
                    [ev["dx"].as_f64().unwrap_or(0.0) as f32, ev["dy"].as_f64().unwrap_or(0.0) as f32],
                ),
                "leave" => feed.pointers.cancel(0),
                other => bail!("unknown input event {other:?} (move, down, up, scroll, leave)"),
            }
        }
        if let Some(h) = p.get("held").and_then(Value::as_array) {
            feed.held = h.iter().filter_map(Value::as_str).map(String::from).collect();
        }
        if let Some(t) = p.get("text").and_then(Value::as_str) {
            feed.text.push_str(t);
        }
        if let Some([w, h]) = p.get("screen").and_then(|v| serde_json::from_value::<[f32; 2]>(v.clone()).ok()) {
            feed.screen = [w, h];
        }
        Ok(json!({"session": name}))
    }

    fn sim_step(&self, p: Value) -> Result<Value> {
        let name = p.get("session").and_then(Value::as_str).unwrap_or("play").to_string();
        let ticks = p.get("ticks").and_then(Value::as_u64).unwrap_or(1).min(10_000_000);
        let input: Option<Input> = match p.get("input") {
            Some(v) => Some(serde_json::from_value(v.clone()).context("input must be {held: [...], axes: {...}}")?),
            None => None,
        };
        let cell = self.session_or_start(&name)?;
        let r = {
            let mut guard = lock(&cell.session);
            let s = &mut *guard;
            if let Some(input) = input {
                s.world.insert_resource(input);
            }
            let t0 = Instant::now();
            // A networked game (a `Net` component, not a live device that does its own I/O) gets
            // the real network, with replies landing between ticks as they would in the window.
            let networked = s.live.is_none()
                && (s.world.view::<velay_core::Net>().iter().next().is_some()
                    || s.world.view::<velay_core::LocalSave>().iter().next().is_some());
            // A person's input from a live view goes in a tick at a time (unless this call
            // brings its own).
            let fed = s.feed.is_some() && p.get("input").is_none();
            let stepped = if networked || fed {
                let net = s.net.get_or_insert_with(Default::default);
                let root = self.project.as_ref().map(|p| p.root.join(".velay/save.json"));
                let save = s.save.get_or_insert_with(|| velay_net::SaveFile::at(root));
                let mut r = Ok(());
                for _ in 0..ticks {
                    if fed && let Some(f) = s.feed.as_mut() {
                        let input = f.next_tick();
                        s.world.insert_resource(input);
                    }
                    if networked {
                        velay_net::pump(&mut s.world, net);
                        save.pump(&mut s.world);
                    }
                    r = s.code.clone().step(&mut s.schedule, &mut s.world, 1);
                    if r.is_err() {
                        break;
                    }
                }
                r
            } else {
                s.code.clone().step(&mut s.schedule, &mut s.world, ticks)
            };
            let secs = t0.elapsed().as_secs_f64();
            let time = s.world.resource::<Time>().copied().unwrap_or_default();
            let realtime = ticks as f64 * time.dt as f64;
            let speed = if secs > 0.0 { realtime / secs } else { f64::INFINITY };
            s.last_step = Some((secs * 1000.0, speed));
            stepped.with_context(|| format!("session {name:?} stopped at tick {}", time.tick))?;
            let events = velay_sim::drain_events(&mut s.world);
            let (told, left_out) = events_to_tell(&events);
            let mut r = json!({
                "session": name,
                "tick": time.tick,
                "events": told,
                "elapsed_sim_s": round3(time.elapsed),
                "wall_ms": round3(secs * 1000.0),
                "speed_x_realtime": round3(speed.min(1e9)),
            });
            if !left_out.is_empty() {
                r["events_left_out"] = json!(left_out);
            }
            if p.get("hash").and_then(Value::as_bool).unwrap_or(false) {
                r["hash"] = json!(s.world.hash());
            }
            r
        };
        self.changes.notify();
        Ok(r)
    }

    /// `device.recording`: what a live game did since it attached, as `playtest.run` params that
    /// replay it anywhere, with the hash the replay must reach.
    fn recording(&self, p: Value) -> Result<Value> {
        let name = p.get("session").and_then(Value::as_str).unwrap_or("device");
        let cell = self.session_cell(name)?;
        let live = lock(&cell.session).live.clone().with_context(|| {
            format!("session {name:?} is not a live game (device.recording works on a dev build's \"device\" session)")
        })?;
        let rec = lock(&live.rec);
        let Some((n, tick, hash)) = rec.mark.clone() else {
            bail!("the game hasn't published yet; try again in a moment");
        };
        let mut steps: Vec<Value> = Vec::new();
        let mut run: Option<(u64, &Input)> = None;
        let flush = |run: &mut Option<(u64, &Input)>, steps: &mut Vec<Value>| {
            if let Some((ticks, input)) = run.take() {
                steps.push(json!({"ticks": ticks, "input": input}));
            }
        };
        for (ops, input) in &rec.ticks[..n] {
            match &mut run {
                Some((t, i)) if ops.is_empty() && *i == input => *t += 1,
                _ => {
                    flush(&mut run, &mut steps);
                    if !ops.is_empty() {
                        steps.push(json!({"ops": ops, "ticks": 0}));
                    }
                    run = Some((1, input));
                }
            }
        }
        flush(&mut run, &mut steps);
        let screen =
            rec.ticks.iter().rev().map(|(_, i)| i.screen).find(|s| *s != [0.0, 0.0]).unwrap_or([1280.0, 720.0]);
        Ok(json!({
            "session": name,
            "start": {"tick": rec.start.0, "hash": &rec.start.1},
            "end": {"tick": tick, "hash": hash},
            "ticks": n,
            "full": rec.full,
            "replay": {"method": "playtest.run", "params": {"steps": steps, "screen": screen}},
            "note": "replay on the project's trunk (same start hash): playtest.run with these params must end at end.hash",
        }))
    }

    // ----- rendering -----

    /// The GPU thread, started on first use.
    pub(crate) fn gpu(&self) -> Result<Arc<GpuWorker>> {
        let mut g = lock(&self.gpu);
        if let Some(w) = &*g {
            return Ok(w.clone());
        }
        match GpuWorker::start(self.asset_root.clone()) {
            Ok(w) => {
                self.log(format!("GPU ready: {}", w.adapter));
                let w = Arc::new(w);
                *g = Some(w.clone());
                Ok(w)
            }
            Err(e) => {
                *lock(&self.gpu_error) = Some(format!("{e:#}"));
                Err(e.context("no GPU for captures"))
            }
        }
    }

    /// Resolves camera specs against a world: explicit eye/target, an entity's camera, or the
    /// world's own view when `specs` is empty.
    pub(crate) fn views(world: &World, specs: &[CameraSpec]) -> Result<Vec<View>> {
        if specs.is_empty() {
            return Ok(vec![View::for_world(world)]);
        }
        specs
            .iter()
            .map(|spec| {
                Ok(match spec {
                    CameraSpec::LookAt { eye, target, fov } => {
                        let v = View::look_at(Vec3::from(*eye), Vec3::from(*target), *fov);
                        View { exposure: View::exposure_of(world), ..v }
                    }
                    CameraSpec::Entity { entity } => {
                        let e = world.resolve(entity)?;
                        let m = velay_core::global_transforms(world).get(&e).copied().unwrap_or_default();
                        let (_, rot, pos) = m.to_scale_rotation_translation();
                        let cam = world.get::<velay_core::Camera>(e);
                        View {
                            eye: pos,
                            rotation: rot,
                            fov_y_deg: cam.as_ref().map(|c| c.fov_y()).unwrap_or(50.0),
                            ortho_height: cam.as_ref().map(|c| c.ortho_height).unwrap_or(0.0),
                            near: 0.05,
                            far: 1000.0,
                            shift: [0.0; 2],
                            frame: [0.0; 4],
                            depth_of_field: cam.as_ref().map(|c| c.focus()).unwrap_or_default(),
                            exposure: cam.as_ref().map_or_else(|| View::exposure_of(world), |c| c.exposure()),
                        }
                    }
                })
            })
            .collect()
    }

    /// Parses `cameras`, `width` and `height` capture params.
    pub(crate) fn capture_params(p: &Value, dw: u64, dh: u64) -> Result<(Vec<CameraSpec>, u32, u32)> {
        let width = p.get("width").and_then(Value::as_u64).unwrap_or(dw).clamp(16, 4096) as u32;
        let height = p.get("height").and_then(Value::as_u64).unwrap_or(dh).clamp(16, 4096) as u32;
        let specs: Vec<CameraSpec> = match p.get("cameras") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|c| serde_json::from_value(c.clone()))
                .collect::<Result<_, _>>()
                .context("cameras: each is {entity: name} or {eye: [x,y,z], target: [x,y,z], fov?}")?,
            _ => Vec::new(),
        };
        Ok((specs, width, height))
    }

    /// Renders a world (already cloned) from each camera. Returns images and GPU stats.
    pub(crate) fn render_world(
        &self,
        world: World,
        specs: &[CameraSpec],
        width: u32,
        height: u32,
    ) -> Result<(Vec<Frame>, velay_render::FrameStats)> {
        self.render_world_timed(world, specs, width, height).map(|(frames, stats, _)| (frames, stats))
    }

    /// [`Engine::render_world`], plus each image's GPU time by stage.
    #[allow(clippy::type_complexity)]
    fn render_world_timed(
        &self,
        world: World,
        specs: &[CameraSpec],
        width: u32,
        height: u32,
    ) -> Result<(Vec<Frame>, velay_render::FrameStats, Vec<Option<velay_render::GpuTimes>>)> {
        let views = Self::views(&world, specs)?;
        let gpu = self.gpu()?;
        let t0 = Instant::now();
        let r = gpu.render(world, views.clone(), width, height)?;
        *lock(&self.last_capture_ms) = Some(t0.elapsed().as_secs_f64() * 1000.0);
        Ok((r.images.into_iter().zip(views).map(|((img, ms), v)| (img, ms, v)).collect(), r.stats, r.gpu))
    }

    fn capture(&self, p: Value) -> Result<Value> {
        let t: Target = serde_json::from_value(p.clone())?;
        let (specs, width, height) = Self::capture_params(&p, 960, 540)?;
        let t0 = Instant::now();
        let mut world = self.scene(&t, &specs)?;
        // `"ui": false` draws the scene alone: a picture of the game without its words on top.
        if p.get("ui").and_then(Value::as_bool) == Some(false) {
            velay_ui::strip_screen_ui(&mut world);
        }
        let (frames, stats, gpu) = self.render_world_timed(world, &specs, width, height)?;
        let t1 = Instant::now();
        let mut images = Vec::new();
        for ((img, ms, view), g) in frames.into_iter().zip(gpu) {
            let mut meta = json!({"eye": view.eye.to_array(), "render_ms": round3(ms)});
            if let Some(g) = g {
                meta["gpu_ms"] = json!(round3(g.frame_ms as f64));
                meta["gpu_stages"] = stages_json(&g);
            }
            images.push(image_json(&png(&img)?, meta));
        }
        Ok(json!({
            "images": images, "width": width, "height": height, "target": t.label(),
            "encode_ms": round3(t1.elapsed().as_secs_f64() * 1000.0),
            "total_ms": round3(t0.elapsed().as_secs_f64() * 1000.0), "stats": serde_json::to_value(stats)?,
        }))
    }

    /// `view.trace`: the true picture of a scene, worked out path by path, and how the game's own compares.
    fn trace(&self, p: Value) -> Result<Value> {
        #[derive(serde::Deserialize)]
        #[serde(default)]
        struct Asked {
            samples: u32,
            bounces: u32,
            clean: bool,
            seconds: f32,
            beside: bool,
        }
        impl Default for Asked {
            fn default() -> Self {
                let s = velay_render::TraceSettings::default();
                Asked { samples: s.samples, bounces: s.bounces, clean: s.clean, seconds: 45.0, beside: true }
            }
        }
        let asked: Asked = serde_json::from_value(p.clone())?;
        let t: Target = serde_json::from_value(p.clone())?;
        let (specs, width, height) = Self::capture_params(&p, 640, 360)?;
        anyhow::ensure!(specs.len() <= 1, "view.trace takes one camera at a time, not {}", specs.len());
        let mut world = self.scene(&t, &specs)?;
        if p.get("ui").and_then(Value::as_bool) == Some(false) {
            velay_ui::strip_screen_ui(&mut world);
        }
        let view = *Self::views(&world, &specs)?.first().context("no camera to look from")?;
        let gpu = self.gpu()?;
        let settings = velay_render::TraceSettings {
            samples: asked.samples,
            bounces: asked.bounces,
            clean: asked.clean,
            seconds: if asked.seconds.is_finite() { asked.seconds.max(0.0) } else { 0.0 },
        };
        let t0 = Instant::now();
        let traced = velay_render::trace(&world, self.asset_root.as_deref(), &view, (width, height), settings)?;
        let took = t0.elapsed().as_secs_f64();
        let name = |e: &velay_core::EntityId| world.name(*e).map_or_else(|| json!(e.0), |n| json!(n));
        let simplified: Vec<Value> = traced.simplified.iter().map(name).collect();
        let samples = traced.samples;
        let quick = if asked.beside { Some(gpu.render(world.clone(), vec![view], width, height)?) } else { None };
        let img = gpu.over(world, view, traced)?;
        let mean = |i: &image::RgbaImage| {
            let sum: f64 = i.pixels().map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64).sum();
            sum / (255.0 * (i.width() * i.height()) as f64)
        };
        let meta = json!({"what": "traced", "eye": view.eye.to_array(), "brightness": round3(mean(&img))});
        let mut images = vec![image_json(&png(&img)?, meta)];
        let mut out = json!({
            "width": width, "height": height, "target": t.label(), "samples": samples, "trace_s": round3(took),
            "simplified": simplified,
        });
        if samples < asked.samples.min(4096) {
            out["stopped_early"] =
                json!(format!("after {} s; raise seconds for all {} samples", asked.seconds, asked.samples));
        }
        if let Some((own, _)) = quick.and_then(|q| q.images.into_iter().next()) {
            let off: f64 = (own.as_raw().iter().zip(img.as_raw())).map(|(a, b)| a.abs_diff(*b) as f64).sum();
            out["differs_by"] = json!(round3(off / (255.0 * 3.0 * (width * height) as f64)));
            images.push(image_json(
                &png(&own)?,
                json!({"what": "as the game draws it", "brightness": round3(mean(&own))}),
            ));
        }
        out["images"] = json!(images);
        Ok(out)
    }

    /// `perf.frames`: what a frame of the target costs the GPU, measured over a run of frames
    /// drawn back to back (the first fifth set aside while the GPU warms).
    fn perf_frames(&self, p: Value) -> Result<Value> {
        // A running game (a dev build's `device` session) is measured as it draws: the frames it
        // has kept are forgotten, then it is left to draw `frames` more, so the answer holds
        // nothing from before the call (a change just made to the world, say).
        let live = p.get("session").and_then(Value::as_str).and_then(|name| {
            let cell = rd(&self.sessions).get(name).cloned()?;
            lock(&cell.session).live.clone()
        });
        if let Some(live) = live {
            let frames = p.get("frames").and_then(Value::as_u64).unwrap_or(240).clamp(10, 600) as usize;
            use std::sync::atomic::Ordering;
            // The game stops copying its world for readers while it is measured, and is given a
            // moment for a copy already under way to finish before the frames count.
            live.measuring.store(true, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(150));
            lock(&live.frames).clear();
            let started = Instant::now();
            // A game at one frame a second still gets its say, within a minute.
            while lock(&live.frames).len() < frames && started.elapsed().as_secs() < 60 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            live.measuring.store(false, Ordering::Relaxed);
            let mut summary = lock(&live.frames).summary();
            summary["live"] = json!(true);
            summary["asked"] = json!(frames);
            return Ok(summary);
        }
        let t: Target = serde_json::from_value(p.clone())?;
        let (specs, width, height) = Self::capture_params(&p, 960, 540)?;
        let frames = p.get("frames").and_then(Value::as_u64).unwrap_or(120).clamp(10, 2000) as u32;
        let channel = p.get("channel").and_then(Value::as_str).unwrap_or("lit");
        let debug = match channel {
            "lit" => velay_render::DebugView::Lit,
            "base_color" => velay_render::DebugView::BaseColor,
            "normal" => velay_render::DebugView::Normal,
            "roughness" => velay_render::DebugView::Roughness,
            "occlusion" => velay_render::DebugView::Occlusion,
            "silhouette" => velay_render::DebugView::Silhouette,
            "metallic" => velay_render::DebugView::Metallic,
            "emissive" => velay_render::DebugView::Emissive,
            "unlit" => velay_render::DebugView::Unlit,
            other => {
                bail!(
                    "no channel {other:?}: lit, base_color, normal, roughness, occlusion, silhouette, metallic, emissive or unlit"
                )
            }
        };
        let mut world = self.scene(&t, &specs)?;
        if p.get("ui").and_then(Value::as_bool) == Some(false) {
            velay_ui::strip_screen_ui(&mut world);
        }
        let view = Self::views(&world, &specs)?.into_iter().next().context("no camera to draw from")?;
        let r = self.gpu()?.bench(world, view, debug, width, height, frames)?;
        let times: Vec<velay_render::GpuTimes> = r.gpu.into_iter().flatten().collect();
        if times.is_empty() {
            return Ok(
                json!({"frames": frames, "gpu_timing": false, "note": "this GPU can't time passes", "stats": serde_json::to_value(r.stats)?}),
            );
        }
        let steady = &times[times.len() / 5..];
        let spread = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            json!({"min": round3(v[0]), "p50": round3(v[v.len() / 2]), "p95": round3(v[(v.len() * 95 / 100).min(v.len() - 1)])})
        };
        let mut names: Vec<&'static str> = Vec::new();
        for g in steady {
            for s in &g.stages {
                if !names.contains(&s.name) {
                    names.push(s.name);
                }
            }
        }
        let stages: Vec<Value> = names
            .iter()
            .map(|name| {
                let of = |g: &velay_render::GpuTimes| {
                    g.stages.iter().filter(|s| s.name == *name).map(|s| s.ms as f64).sum::<f64>()
                };
                let mut row = spread(steady.iter().map(of).collect());
                row["stage"] = json!(name);
                row
            })
            .collect();
        Ok(json!({
            "frames": times.len(), "measured": steady.len(), "width": width, "height": height, "channel": channel,
            "target": t.label(), "gpu_timing": true,
            "gpu_ms": spread(steady.iter().map(|g| g.frame_ms as f64).collect()),
            "gpu_stages": stages, "stats": serde_json::to_value(r.stats)?,
        }))
    }

    // ----- game code -----

    fn code_build(&self, _p: Value) -> Result<Value> {
        let project = self.project.as_ref().context("code.build needs a project (start the server with --project)")?;
        // The build takes its own turn and locks the bookkeeping only in passing, so status and
        // perf.stats answer while the compiler runs.
        let outcome = crate::hot::build(&project.root, &project.game_crate_dir(), &self.hot)?;
        let report = outcome.report();
        match outcome {
            BuildOutcome::Built { code, reused, .. } => {
                let how = if reused { "kept library reused" } else { "built" };
                self.log(format!("code.build: build {} ok ({how})", code.build().unwrap_or(0)));
                lock(&self.hot).pending = Some(Arc::new(code));
            }
            BuildOutcome::Failed { engine_changed: true, .. } => {
                self.log("code.build refused: the engine was rebuilt after this server started")
            }
            BuildOutcome::Failed { errors, .. } => self.log(format!("code.build failed with {} errors", errors.len())),
        }
        Ok(report)
    }

    fn code_reload(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let mut report = json!({});
        if p.get("build").and_then(Value::as_bool).unwrap_or(true) {
            report = self.code_build(json!({}))?;
            if report["ok"] != true {
                return Ok(report);
            }
        }
        let code = lock(&self.hot)
            .pending
            .take()
            .context("nothing to reload: run code_build first (it failed or never ran)")?;
        // The library that is already running (nothing it was built from has changed): there is
        // nothing to swap, and every world and session carries on untouched.
        let running = rd(&self.code).clone();
        if code.kept_id().is_some() && code.kept_id() == running.kept_id() {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            lock(&self.hot).last_reload_ms = Some(ms);
            return Ok(json!({
                "ok": true, "build": running.build(), "game": running.name(), "reload_ms": round3(ms),
                "build_ms": report.get("ms"), "reused": true, "unchanged": true,
            }));
        }
        let migrated = self.activate(code.clone())?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lock(&self.hot).last_reload_ms = Some(ms);
        self.log(format!("code.reload: build {} active ({ms:.0} ms)", code.build().unwrap_or(0)));
        Ok(json!({
            "ok": true, "build": code.build(), "game": code.name(), "reload_ms": round3(ms),
            "build_ms": report.get("ms"), "reused": report.get("reused"),
            "warning_count": report.get("warning_count"), "migrated": migrated,
        }))
    }

    /// Makes `code` the running game code: every world is migrated to it and every session gets
    /// a new schedule. All-or-nothing: if any world can't be migrated, nothing changes.
    fn activate(&self, code: Arc<GameCode>) -> Result<Value> {
        let branches = wr(&self.branches);
        let mut bguards: Vec<(&String, RwLockWriteGuard<'_, Branch>)> =
            branches.iter().map(|(n, c)| (n, wr(&c.branch))).collect();
        let sessions = wr(&self.sessions);
        let mut sguards: Vec<(&String, MutexGuard<'_, Session>)> =
            sessions.iter().map(|(n, c)| (n, lock(&c.session))).collect();
        let mut trunk = wr(&self.trunk);

        let new_trunk = code.migrate(&trunk.world).context("migrating the trunk")?;
        let new_branches: Vec<World> = bguards
            .iter()
            .map(|(n, b)| code.migrate(&b.log.world).with_context(|| format!("migrating branch {n:?}")))
            .collect::<Result<_>>()?;
        let mut new_sessions: Vec<(World, Schedule)> = Vec::new();
        for (n, s) in &sguards {
            let w = code.migrate(&s.world).with_context(|| format!("migrating session {n:?}"))?;
            new_sessions.push((w, code.schedule()?));
        }

        trunk.world = new_trunk;
        for ((_, b), w) in bguards.iter_mut().zip(new_branches) {
            b.log.world = w;
        }
        let build = match &*code {
            GameCode::Hot(h) => h.build,
            GameCode::Static(_) => 0,
        };
        for ((_, s), (mut w, sched)) in sguards.iter_mut().zip(new_sessions) {
            // The game hears that its code changed (on the next tick), so it can lay out again
            // what it built once at start: running games pick up layout and style edits live.
            velay_sim::emit_next(&mut w, "code_reloaded", None, json!({"build": build}));
            s.world = w;
            s.schedule = sched;
            s.code = code.clone();
        }
        *wr(&self.code) = code;
        self.epoch.fetch_add(1, Ordering::Relaxed);
        let counts = json!({"branches": bguards.len(), "sessions": sguards.len()});
        drop(trunk);
        drop(sguards);
        drop(sessions);
        drop(bguards);
        drop(branches);
        if let Some(p) = &self.persist {
            p.mark_dirty();
        }
        self.changes.notify();
        Ok(counts)
    }

    // ----- feeds -----

    /// The next feed message for a subscriber, or `None` when it is up to date.
    pub(crate) fn poll_feed(&self, target: &str, st: &mut FeedState) -> Option<Value> {
        // `focus` follows the agent: when it moves to another session or branch, the feed
        // starts over there with a snapshot.
        let followed;
        let target = if target == "focus" {
            followed = self.focus();
            if st.followed != followed {
                *st = FeedState { followed: followed.clone(), ..Default::default() };
            }
            followed.as_str()
        } else {
            target
        };
        let t = Target::parse(target);
        let epoch = self.epoch.load(Ordering::Relaxed);
        if let Some(s) = &t.session {
            let cell = self.session_cell(s).ok()?;
            let world = {
                let s = lock(&cell.session);
                if st.source == Some((epoch, cell.generation)) && st.version == s.world.version() {
                    return None;
                }
                s.world.clone()
            };
            return Some(feed::session_update(target, (epoch, cell.generation), &world, st));
        }
        if let Some(b) = &t.branch {
            let cell = self.branch_cell(b).ok()?;
            let b = rd(&cell.branch);
            return feed::log_update(target, (epoch, cell.generation), &b.log, st);
        }
        feed::log_update(target, (epoch, 0), &rd(&self.trunk), st)
    }

    // ----- status -----

    fn gpu_status(&self) -> Value {
        match &*lock(&self.gpu) {
            Some(w) => json!(w.adapter),
            None => match &*lock(&self.gpu_error) {
                Some(e) => json!(format!("unavailable: {e}")),
                None => json!("not started (starts on the first capture)"),
            },
        }
    }

    fn session_rows(&self) -> Vec<Value> {
        let cells: Vec<(String, Arc<SessionCell>)> =
            rd(&self.sessions).iter().map(|(n, c)| (n.clone(), c.clone())).collect();
        cells
            .iter()
            .map(|(n, c)| {
                // try_lock: status must answer even while a long sim.step runs.
                match c.session.try_lock() {
                    Ok(s) => json!({
                        "name": n, "from": s.source, "tick": s.world.resource::<Time>().map(|t| t.tick),
                        "entities": s.world.entity_count(),
                        "last_step_ms": s.last_step.map(|l| round3(l.0)), "speed_x_realtime": s.last_step.map(|l| round3(l.1.min(1e9))),
                    }),
                    Err(_) => json!({"name": n, "busy": true}),
                }
            })
            .collect()
    }

    fn status(&self) -> Value {
        let code = rd(&self.code).clone();
        let hot = lock(&self.hot);
        let (entities, head, hash) = {
            let t = rd(&self.trunk);
            (t.world.entity_count(), t.head(), t.world.hash())
        };
        json!({
            "engine": "velay",
            "version": env!("CARGO_PKG_VERSION"),
            "game": code.name(),
            "code": {"build": code.build(), "last_build_ms": hot.last_build_ms.map(round3), "last_reload_ms": hot.last_reload_ms.map(round3),
                     "pending": hot.pending.as_ref().and_then(|c| c.build())},
            "project": self.project.as_ref().map(|p| p.root.display().to_string()),
            "gpu": self.gpu_status(),
            "last_capture_ms": lock(&self.last_capture_ms).map(round3),
            // Seen by the last capture; agents check this when an asset doesn't show up.
            "asset_errors": lock(&self.gpu).as_ref().and_then(|g| g.asset_errors.lock().ok().map(|e| e.clone())).unwrap_or_default(),
            "trunk": {"entities": entities, "head": head, "hash": hash},
            "branches": rd(&self.branches).keys().collect::<Vec<_>>(),
            "sessions": self.session_rows(),
            "running": self.running_sessions(),
            "uptime_s": self.started.elapsed().as_secs(),
        })
    }

    fn perf(&self) -> Value {
        let hot = lock(&self.hot);
        // Live sessions (a dev build's running game): what its frames cost on the device.
        let frames: serde_json::Map<String, Value> = rd(&self.sessions)
            .iter()
            .filter_map(|(n, c)| {
                let live = c.session.try_lock().ok()?.live.clone()?;
                let summary = lock(&live.frames).summary();
                Some((n.clone(), summary))
            })
            .collect();
        json!({
            "methods": self.stats.report(),
            "frames": frames,
            "gpu": self.gpu_status(),
            "last_capture_ms": lock(&self.last_capture_ms).map(round3),
            "last_build_ms": hot.last_build_ms.map(round3),
            "last_reload_ms": hot.last_reload_ms.map(round3),
            // Whether the last library was "built" by the compiler or "reused" from a kept build,
            // and how long after the engine started the studio's window showed its first frame
            // (`window_ms`) and the game with its code running (`live_ms`).
            "last_code": hot.last_code,
            "open": hot.opening(),
            "sessions": self.session_rows(),
            "trunk_ops_in_memory": rd(&self.trunk).entries.len(),
            "uptime_s": self.started.elapsed().as_secs(),
        })
    }
}

/// Everything that will move, or hangs on something that does, or is tagged `no_bake`: what a bake
/// leaves out.
fn movers(world: &World) -> std::collections::HashSet<velay_core::EntityId> {
    const MOVERS: [&str; 13] = [
        "CharacterController",
        "NavAgent",
        "Waypoints",
        "FollowSpline",
        "Spin",
        "Bob",
        "Tween",
        "Follow",
        "Velocity",
        "Animator",
        "Cloth",
        "SoftBody",
        "Liquid",
    ];
    let parents = world.view::<velay_core::Parent>();
    let moves = |e: velay_core::EntityId| {
        let mut at = Some(e);
        // (Bounded, in case of a ring of parents.)
        for _ in 0..64 {
            let Some(e) = at else { break };
            let body = world.get_json(e, "RigidBody");
            if body.is_some_and(|b| b.get("kind").and_then(Value::as_str) != Some("fixed"))
                || MOVERS.iter().any(|m| world.get_json(e, m).is_some())
                || world.get::<velay_core::Tags>(e).is_some_and(|t| t.0.iter().any(|t| t == "no_bake"))
            {
                return true;
            }
            at = parents.get(e).map(|p| p.entity);
        }
        false
    };
    let (shown, cloths) = (world.view::<velay_core::MeshRenderer>(), world.view::<velay_core::Cloth>());
    let decals = world.view::<velay_core::Decal>();
    let all = shown.entities().iter().chain(cloths.entities()).chain(decals.entities());
    all.copied().filter(|e| moves(*e)).collect()
}

/// The events of a step that fit in its answer, and how many of each kind don't. The last 50 are
/// told, but a walk's footsteps go first: there are several a second, and they would push out the
/// one trigger that matters.
fn events_to_tell(events: &[velay_sim::Event]) -> (Vec<&velay_sim::Event>, BTreeMap<&str, usize>) {
    const TOLD: usize = 50;
    let step = |e: &velay_sim::Event| e.kind == "footstep";
    let over = events.len().saturating_sub(TOLD);
    let steps = events.iter().filter(|e| step(e)).count().min(over);
    let (mut steps, mut others) = (steps, over - steps);
    let mut left_out = BTreeMap::new();
    let told = events
        .iter()
        .filter(|e| {
            let left = if step(e) { &mut steps } else { &mut others };
            if *left == 0 {
                return true;
            }
            *left -= 1;
            *left_out.entry(e.kind.as_str()).or_insert(0) += 1;
            false
        })
        .collect();
    (told, left_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footsteps_do_not_push_out_the_event_that_matters() {
        let at = |tick, kind: &str| velay_sim::Event {
            tick,
            kind: kind.into(),
            entity: None,
            name: None,
            data: Value::Null,
        };
        let mut all = vec![at(0, "trigger_enter")];
        all.extend((1..80).map(|t| at(t, "footstep")));
        let (told, left_out) = events_to_tell(&all);
        assert_eq!((told.len(), told[0].kind.as_str()), (50, "trigger_enter"));
        assert_eq!((told[49].tick, left_out["footstep"]), (79, 30));
        let few: Vec<_> = (0..70).map(|t| at(t, "timer")).collect();
        assert_eq!(events_to_tell(&few).0[0].tick, 20);
        assert!(events_to_tell(&few[..50]).1.is_empty());
    }
}
