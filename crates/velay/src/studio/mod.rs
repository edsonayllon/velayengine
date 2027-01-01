//! `velay studio`: the person's side (plan: "The person's side"). The game fills the window; a
//! sphere shows what the AI is doing; the person talks (macOS Dictation types into it) or
//! types, and points at things in the game while they do. The AI is their own agent (see
//! [`agent`]), working through Velay's tools on this engine, which the studio runs and serves,
//! so Claude Code in a terminal keeps working on the same project.
//!
//! Two switches, each remembered: **Listen** (the microphone, which is hands-free: the bar steps
//! aside, the sphere takes the foot of the screen, and the person speaks and points) and **Speak**
//! (Velay says its replies aloud while the person types; in hands-free it always does). So a
//! person can type and still hear the answers with no microphone open. The microphone never
//! writes into the bar: what it hears is sent as its own request, and typing a character leaves hands-free, so a draft and an open
//! microphone are never up together.
//!
//! Keys: Enter sends, Tab opens the history, Shift+Tab switches voice and chat, Esc clears (or
//! leaves hands-free),
//! ⌘A selects the bar's text, ⌘, opens the Model sheet (arrows change it there).
//! Clicking the game points at what's under the cursor; clicking a step rewinds to it.

pub mod agent;
pub mod credits;
pub mod field;
pub mod overlay;
pub mod picture;

use crate::window::{FramePacer, Gfx};
use agent::{Agent, Effort, Mind, Model, Signal};
use anyhow::{Context, Result};
use base64::Engine as _;
use overlay::{Action, Mode, Row};
use picture::Picture;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::Arc;
use std::time::Instant;
use velay_core::{EntityId, Game, MeshRenderer, World};
use velay_render::View;
use velay_server::ui::Sphere;
use velay_server::{Engine, Project, ServerHandle};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, Ime, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{CursorIcon, WindowId};

/// How long a subtitle stays (seconds) before it fades out over the last second.
const SUBTITLE_S: f32 = 6.0;
/// How long entities the agent changed glow.
const GLOW_S: f32 = 1.6;
/// The session holding the game's first frame: what the window shows while the game isn't running.
/// Agents can capture it (`view.capture {session: "preview"}`) to see what the person sees.
const PREVIEW: &str = "preview";
/// The session the hub's picture of the world is drawn from.
const PICTURE_SESSION: &str = "hub_picture";
/// Beside `.velay/picture.png`: the build that drew it and the game code it ran
/// ([`picture_stamp`]).
const PICTURE_BUILD: &str = ".velay/picture.build";
/// How long the window's size holds still before the preview is laid out for it again.
const PREVIEW_SETTLE: std::time::Duration = std::time::Duration::from_millis(150);

/// This binary, as the path and modified time of its executable. A world's systems are code, so
/// its picture is only as current as the build that drew it: a world first opened on the stock
/// engine (a game whose crate the hub didn't find, say) has none of the game's systems, and its
/// picture shows an empty world until a build with them draws it again. A rebuild redraws too.
fn this_build() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let at = std::fs::metadata(&exe)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    format!("{} {at}", exe.display())
}

/// Whether the world at `root` has a picture, drawn by `build`. One drawn by an older studio has
/// no stamp, so it's redrawn once.
/// When the game crate's source last changed: the newest of its `Cargo.toml` and every file
/// under `src/`. `None` when there is no crate.
fn newest_source(crate_dir: &Path) -> Option<std::time::SystemTime> {
    changed_sources(crate_dir, None).0
}

/// The newest change to the game crate's sources, and the names of the source files changed
/// after `since` (`garden` for `src/garden.rs`), so the studio can say what is being updated.
fn changed_sources(
    crate_dir: &Path,
    since: Option<std::time::SystemTime>,
) -> (Option<std::time::SystemTime>, Vec<String>) {
    fn walk(
        dir: &Path,
        since: Option<std::time::SystemTime>,
        newest: &mut Option<std::time::SystemTime>,
        changed: &mut Vec<String>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let path = e.path();
            if path.is_dir() {
                walk(&path, since, newest, changed);
            } else if let Ok(t) = e.metadata().and_then(|m| m.modified()) {
                *newest = (*newest).max(Some(t));
                if since.is_some_and(|s| t > s)
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                {
                    changed.push(stem.to_string());
                }
            }
        }
    }
    let mut newest = std::fs::metadata(crate_dir.join("Cargo.toml")).and_then(|m| m.modified()).ok();
    let mut changed = Vec::new();
    walk(&crate_dir.join("src"), since, &mut newest, &mut changed);
    changed.sort();
    (newest, changed)
}

/// The studio's line while it rebuilds the game after its code changed: which parts changed,
/// by their file names, so the person watching knows what is being worked on.
fn updating_note(changed: &[String]) -> String {
    // `lib` and `mod` are a crate's own plumbing, not a part of the game anyone would name.
    let parts: Vec<&str> =
        changed.iter().map(String::as_str).filter(|p| !matches!(*p, "lib" | "mod" | "main")).collect();
    match parts.as_slice() {
        [] => "Updating the game".into(),
        [one] => format!("Updating the game: {}", one.replace('_', " ")),
        [first, rest @ ..] if rest.len() <= 2 => {
            format!(
                "Updating the game: {}",
                std::iter::once(first).chain(rest).map(|p| p.replace('_', " ")).collect::<Vec<_>>().join(", ")
            )
        }
        [first, second, rest @ ..] => {
            format!(
                "Updating the game: {}, {} and {} more",
                first.replace('_', " "),
                second.replace('_', " "),
                rest.len()
            )
        }
    }
}

/// What a picture is drawn from: the studio's build ([`this_build`]) and the game's code, as
/// the newest change to its source. Either one changing means the picture shows another game.
fn picture_stamp(build: &str, code: Option<std::time::SystemTime>) -> String {
    let code = code.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
    format!("{build} code {code}")
}

fn picture_is_current(root: &Path, build: &str) -> bool {
    root.join(".velay/picture.png").is_file()
        && std::fs::read_to_string(root.join(PICTURE_BUILD)).is_ok_and(|b| b == build)
}

/// Where the cover stands among what's drawn on the screen: over anything of the game's, under
/// everything of the studio's.
const COVER_Z: i32 = 70;

/// Why the game's code couldn't be loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trouble {
    /// It doesn't compile.
    Broken,
    /// Velay itself was rebuilt while this studio was open: code built now would no longer match
    /// the studio that would load it, so the engine refuses to build any.
    EngineChanged,
}

impl Trouble {
    /// The quiet line that stays while this is so.
    fn note(self) -> &'static str {
        match self {
            Trouble::Broken => "The game's code doesn't build yet",
            Trouble::EngineChanged => "Velay was updated. Close this window and open the game again.",
        }
    }

    /// Why Play can't start the game, after "I couldn't start the game: ".
    fn stops_play(self) -> &'static str {
        match self {
            Trouble::Broken => "its code doesn't build yet. Ask me to fix it.",
            Trouble::EngineChanged => "Velay was updated while this window was open. Close it and open the game again.",
        }
    }
}

/// Where the game's own code stands, shared with the threads that build and load it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CodeLoad {
    /// The game's code is still to come: what the studio could draw is the world without it,
    /// which isn't the game. Until the code is in, the world's last picture stands in its place.
    waiting: bool,
    /// The code is being loaded for the first time since the studio opened.
    loading: bool,
    /// That load is a build (the compiler is running), not a kept library being loaded.
    building: bool,
    /// Why the last try didn't make it.
    trouble: Option<Trouble>,
}

/// Builds the game's code (or finds the library kept from last time) and swaps it in, and notes
/// how that went where the window's thread reads it.
fn reload_code(engine: &Engine, code: &std::sync::Mutex<CodeLoad>) -> Result<(), Trouble> {
    let outcome = match engine.call("code.reload", json!({})) {
        Ok(v) if v["ok"] == true => Ok(()),
        Ok(v) if v["engine_changed"] == true => Err(Trouble::EngineChanged),
        _ => Err(Trouble::Broken),
    };
    let mut c = code.lock().unwrap_or_else(|e| e.into_inner());
    (c.loading, c.building, c.trouble) = (false, false, outcome.err());
    if outcome.is_ok() {
        c.waiting = false;
    }
    outcome
}

/// Whether a world has anything on screen: a mesh, a splat, water, land or text.
fn shows_something(world: &World) -> bool {
    !world.view::<MeshRenderer>().is_empty()
        || !world.view::<velay_core::Splat>().is_empty()
        || !world.view::<velay_core::WaterBody>().is_empty()
        || world.view::<velay_core::Terrain>().iter().any(|(_, t)| t.visible)
        || !world.view::<velay_core::Cloth>().is_empty()
        || world.view::<velay_core::Road>().iter().any(|(_, r)| r.visible)
        || !world.view::<velay_core::UiText>().is_empty()
}

/// What stands where the game will be while its code loads: the studio's ground over the whole
/// window and, on it, the world's last picture, as tall as the window. Once the game is live
/// both fade out together (`opacity`), so the game arrives through the picture, not in a cut.
fn spawn_cover(world: &mut World, picture: Option<&Path>, opacity: f32) {
    use crate::look::{Theme, alpha, hex, spawn_ui};
    let ground = alpha(hex(Theme::DARK.dawn[1], 1.0), opacity);
    spawn_ui(world, None, velay_core::UiPanel { size: [0.0, 0.0], color: ground, z: COVER_Z, ..Default::default() });
    if let Some(picture) = picture {
        spawn_ui(
            world,
            None,
            velay_core::UiImage {
                texture: picture.display().to_string(),
                size: [0.0, 720.0],
                opacity,
                z: COVER_Z + 1,
                ..Default::default()
            },
        );
    }
}

/// The game being played in the studio's window: a session stepped in real time on the
/// person's own clicks and keys.
struct PlayRun {
    started: Instant,
    ticked: u64,
    pointers: velay_core::PointerQueue,
    keys: BTreeSet<winit::keyboard::KeyCode>,
    /// Text typed since the last tick, for the game's text fields.
    typed: String,
    screen: [f32; 2],
    /// What the window says about itself, sent with each tick's input.
    host: velay_core::HostState,
    /// What the game asked of its host (a page to open, full screen, a buzz), until the window
    /// takes them.
    requests: Vec<velay_core::HostRequest>,
}

/// A demonstration being played: a session stepped in real time.
struct DemoRun {
    title: String,
    steps: Vec<Value>,
    step: usize,
    left: u64,
    started: Instant,
    ticked: u64,
}

/// The studio's state, independent of the window (so `--capture` can draw it headless).
pub struct Studio {
    pub engine: Arc<Engine>,
    root: PathBuf,
    _server: ServerHandle,
    pub mode: Mode,
    pub input: field::Field,
    /// The pictures attached to the words in the bar, in the order they came.
    pub pictures: Vec<Picture>,
    /// When the caret last moved: it blinks from then.
    caret_at: Instant,
    /// Where the bar's text is in the frame last built, if the bar is in it.
    text_at: Option<overlay::TextAt>,
    /// The pointer is on the bar's words, where it takes the shape of a text cursor.
    pub on_text: bool,
    /// The pointer is down on the words, selecting: by what, and what it first took.
    selecting: Option<(Pick, std::ops::Range<usize>)>,
    pointing: Option<(EntityId, String, [f32; 3])>,
    agent: Option<Driver>,
    /// Which agent runs requests (the person's own Claude Code by default).
    pub path: AgentPath,
    agent_error: Option<String>,
    last_request: Option<String>,
    /// The microphone, while listening is on (feature `voice`).
    #[cfg(feature = "voice")]
    ears: Option<velay_voice::mic::Listener>,
    /// The person is talking right now.
    hearing: bool,
    /// When the studio was last heard speaking (the microphone stays shut a moment longer).
    #[cfg(feature = "voice")]
    spoke_at: Option<Instant>,
    /// Velay's own voice (Bella), while speaking is on and the person has it or said yes to
    /// downloading it. Until it's loaded, or if it can't be, the system's voice (`say`) speaks.
    #[cfg(feature = "voice")]
    mouth: Option<velay_voice::speak::Speaker>,
    /// A question the studio itself asked about which agent to use, with the request it holds.
    agent_question: Option<Held>,
    play: Option<PlayRun>,
    /// What the preview session was last built from: the trunk's head and version, the code
    /// epoch and the window's size. `None` until the first frame.
    preview_key: Option<(u64, u64, u64, [u32; 2])>,
    /// The window's size the preview is laid out for (zero until the window says): a game that
    /// lays itself out for its screen's shape shows the person the layout their window gets.
    preview_screen: [f32; 2],
    /// The window's latest size and since when it has held it. The preview follows it once it
    /// holds still ([`PREVIEW_SETTLE`]), so dragging the window's edge doesn't rebuild the
    /// preview on every frame.
    screen_seen: ([f32; 2], Instant),
    /// Whether the preview session holds the game's first frame (otherwise the trunk is shown).
    preview_ok: bool,
    /// Whether the preview shows anything. A game whose code builds everything at its first
    /// step has an empty trunk, and is still a game to play.
    preview_shows: bool,
    /// Held while this studio builds and loads game code, so the load at opening and the one
    /// Play does never run together (the second would find nothing to load).
    code_lock: Arc<std::sync::Mutex<()>>,
    /// The game crate's folder (`velay.json` `game_crate`, `game/` by default).
    code_dir: PathBuf,
    /// The newest change to the game's source that has been (or is being) built, and when the
    /// source was last looked at. The studio builds and loads the code again whenever a source
    /// file changes, so the person sees the game follow the code whoever is writing it (an agent
    /// outside the studio, or a person in an editor) without anyone asking for a reload.
    code_seen: Option<std::time::SystemTime>,
    code_checked: Instant,
    /// A background build and load is under way.
    code_loading: Arc<std::sync::atomic::AtomicBool>,
    /// Whether the game's code is in yet, and if not, why.
    code: Arc<std::sync::Mutex<CodeLoad>>,
    /// The cover (the world's picture, standing in for the game) has been on screen, and when
    /// the live game began to replace it.
    covered: bool,
    uncovered_at: Option<Instant>,
    /// Which milestones of opening have been reported to the engine: the first frame on screen,
    /// and the first frame of the live game.
    reached: [bool; 2],
    /// This binary has the game's code compiled in (it was started as the game's own binary,
    /// not the stock engine).
    built_in_game: bool,
    /// The game is being built and started on another thread; its outcome arrives here.
    play_start: Option<std::sync::mpsc::Receiver<Result<(), String>>>,
    /// The microphone is on, which is hands-free. Off by default, and never on unasked.
    pub listen: bool,
    /// Velay says its replies aloud. Off by default, and never on unasked.
    pub speak: bool,
    /// When `listen` last changed: the sphere glides to its new place from then.
    hands_at: Option<Instant>,
    /// The text bar was clicked (typing reaches it either way; this is what shows it).
    pub focused: bool,
    /// The model and effort the agent works with, kept for every world on this computer.
    pub mind: Mind,
    /// The Model sheet is up.
    pub mind_open: bool,
    /// The mind the running agent was started on, and its Claude Code session: when the person
    /// changes the mind, the agent restarts on it between turns, carrying on the same session.
    agent_mind: Option<Mind>,
    agent_session: Option<String>,
    /// The agent is in the middle of a turn.
    busy: bool,
    /// The sphere is showing an agent that works through the server (not the studio's own).
    remote: bool,
    /// The world's picture in the hub should be redrawn: the studio opened without one, or an
    /// agent working from outside finished a turn (its changes never pass through a step here).
    picture_due: bool,
    /// The due picture follows an outside agent's turn (so it's redrawn even if one exists).
    picture_after_turn: bool,
    /// The code epoch the studio last looked at for the picture: when the game's code is loaded
    /// again (its source changed), the picture is due, and redrawn if the code it shows is new.
    picture_epoch: u64,
    /// The followed session and the window size it was last given.
    followed_screen: Option<(String, [f32; 2])>,
    /// The text bar is tucked away (remembered across launches, in `<velay home>/studio.json`).
    tucked: bool,
    /// This studio's record for `velay agent-hook` (removed when the studio closes).
    _registration: crate::agent_hook::Registration,
    /// The request just sent, shown back as a quiet thought until the agent says or notes
    /// something: the sign that the words were taken in, where the last reply would otherwise sit.
    taking_in: Option<String>,
    /// What the setup sheet is asking for, while it's up.
    setup: Option<Vec<Need>>,
    feed_seq: u64,
    subtitle: Option<(String, Instant)>,
    speaking: Option<Child>,
    /// A progress note to say aloud once Velay is quiet: notes never cut off a reply, and one
    /// that has been replaced by the time there's a pause is never said.
    note_to_say: Option<String>,
    /// The outside agent's last `doing` line taken in, so each is offered to the voice once.
    doing_heard: Option<String>,
    /// Notes the studio set itself (the voice's download, the microphone's): shown, never said.
    own_notes: Vec<String>,
    pub history_open: bool,
    rows: Vec<Row>,
    rows_head: (u64, usize),
    /// When the rows were read, so "Today" and "Yesterday" don't go stale in an open panel.
    rows_at: Instant,
    /// How far down the history is scrolled and how far it goes, in points.
    history_scroll: f32,
    history_most: f32,
    /// The window is compact, so an open history covers the game.
    compact: bool,
    seen_head: u64,
    glow: BTreeMap<EntityId, Instant>,
    variant_images: BTreeMap<u64, Vec<Option<PathBuf>>>,
    demo: Option<DemoRun>,
    timelapse: Option<PathBuf>,
    actions: Vec<(EntityId, Action)>,
    /// Pixels per point on the display the window is on. The studio's own controls are laid out
    /// in points, so they stay one size to the eye; the game keeps its own scale.
    pub scale: f32,
    /// The control the pointer is on, and how lit and how pressed each control is (eased).
    hot: Option<Action>,
    touch: crate::look::Touch<Action>,
    /// When the last frame's bookkeeping ran, for easing.
    eased_at: Instant,
    /// How far the sphere's rings are turned in 3D (radians, 0..2π), and how fast they turn now.
    turn: f32,
    spin: f32,
    t0: Instant,
}

impl Studio {
    /// Opens the project, starts its engine and serves it (so `velay mcp` and the person's agent
    /// reach this engine).
    pub fn open(root: &Path, game: Game) -> Result<Studio> {
        let project = Project::open(root).with_context(|| format!("{} is not a Velay project", root.display()))?;
        let engine = Engine::new(game, Some(project.clone()))?.shared();
        let server = velay_server::spawn_server(engine.clone(), "127.0.0.1:0")?;
        project.write_server_info(&velay_server::project::ServerInfo {
            addr: server.addr.clone(),
            pid: std::process::id(),
        })?;
        let seen_head = engine.trunk().head();
        let registration = crate::agent_hook::Registration::new(&project.root, &server.addr);
        // The studio's own icons ship inside the app: put where its renderer looks for them.
        for (path, png) in overlay::ICONS {
            velay_assets::put(project.root.join(path), png.to_vec());
        }
        Ok(Studio {
            _registration: registration,
            engine,
            root: project.root.clone(),
            _server: server,
            mode: Mode::Voice,
            input: field::Field::default(),
            pictures: Vec::new(),
            caret_at: Instant::now(),
            text_at: None,
            on_text: false,
            selecting: None,
            pointing: None,
            agent: None,
            path: AgentPath::from_env(),
            agent_error: None,
            last_request: None,
            #[cfg(feature = "voice")]
            ears: None,
            hearing: false,
            #[cfg(feature = "voice")]
            spoke_at: None,
            #[cfg(feature = "voice")]
            mouth: None,
            agent_question: None,
            feed_seq: 0,
            subtitle: None,
            speaking: None,
            note_to_say: None,
            doing_heard: None,
            own_notes: Vec::new(),
            history_open: false,
            rows: Vec::new(),
            rows_head: (u64::MAX, usize::MAX),
            rows_at: Instant::now(),
            history_scroll: 0.0,
            history_most: 0.0,
            compact: false,
            seen_head,
            glow: BTreeMap::new(),
            variant_images: BTreeMap::new(),
            demo: None,
            timelapse: None,
            scale: 1.0,
            setup: None,
            play: None,
            preview_key: None,
            preview_ok: false,
            preview_shows: false,
            preview_screen: [0.0, 0.0],
            screen_seen: ([0.0, 0.0], Instant::now()),
            code_lock: Arc::default(),
            code_seen: newest_source(&project.game_crate_dir()),
            code_dir: project.game_crate_dir(),
            code_checked: Instant::now(),
            code_loading: Arc::default(),
            code: Arc::default(),
            covered: false,
            uncovered_at: None,
            reached: [false; 2],
            built_in_game: game.name != Game::empty().name,
            play_start: None,
            listen: pref_on("listen"),
            speak: pref_on("speak"),
            hands_at: None,
            focused: false,
            mind: Mind::from_prefs(&prefs()),
            mind_open: false,
            agent_mind: None,
            remote: false,
            picture_due: true,
            picture_after_turn: false,
            picture_epoch: 0,
            followed_screen: None,
            tucked: pref_on("tucked"),
            agent_session: None,
            busy: false,
            taking_in: None,
            actions: Vec::new(),
            hot: None,
            touch: Default::default(),
            eased_at: Instant::now(),
            turn: 0.0,
            spin: 0.0,
            t0: Instant::now(),
        })
    }

    fn scratch(&self) -> PathBuf {
        let d = self.root.join(".velay/studio");
        let _ = std::fs::create_dir_all(&d);
        d
    }

    /// Captures `target` (trunk or a branch) to a PNG in the studio's folder.
    fn capture_to(&self, params: Value, file: &str) -> Option<PathBuf> {
        let r = self.engine.call("view.capture", params).ok()?;
        let b64 = r["images"][0]["png_base64"].as_str()?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
        let path = self.scratch().join(file);
        std::fs::write(&path, bytes).ok()?;
        Some(path)
    }

    fn set_state(&self, s: Sphere) {
        let _ = self.engine.call("ui.status", json!({"state": s}));
    }

    /// Pasted text joins the text bar as one line: the bar is a single line and Enter sends,
    /// so line breaks become spaces and other control characters are dropped.
    pub fn paste(&mut self, text: &str) {
        self.take_the_keyboard();
        let before = &self.input[..self.input.selection().start];
        let mut last_space = before.is_empty() || before.ends_with(' ');
        let mut line = String::new();
        for c in text.chars() {
            if c == '\n' || c == '\r' || c == '\t' {
                if !last_space {
                    line.push(' ');
                    last_space = true;
                }
            } else if !c.is_control() {
                line.push(c);
                last_space = c == ' ';
            }
        }
        self.input.insert(&line);
        self.caret_moved();
    }

    /// Typed or dictated characters go in at the caret, in place of what's selected.
    pub fn type_text(&mut self, text: &str) {
        if text.chars().all(char::is_control) {
            return;
        }
        self.take_the_keyboard();
        self.input.insert(&text.chars().filter(|c| !c.is_control()).collect::<String>());
        self.caret_moved();
    }

    /// Backspace (`back`) or Delete: what's selected or, with nothing selected, as far as `by`
    /// reaches from the caret.
    /// Backspace in a bar with no words takes the last picture.
    pub fn delete(&mut self, by: Pick, back: bool) {
        if back && self.input.is_empty() && !self.listen {
            self.pictures.pop();
        }
        self.input.delete(self.reach(by, back));
        self.caret_moved();
    }

    /// An arrow key: the caret goes one `by` back or on, taking the selection with it if `extend`.
    /// Without, a selection closes to the end it was heading for.
    pub fn step(&mut self, by: Pick, back: bool, extend: bool) {
        let to = if by == Pick::Char && !extend && self.input.has_selection() {
            let picked = self.input.selection();
            if back { picked.start } else { picked.end }
        } else {
            self.reach(by, back)
        };
        self.input.go(to, extend);
        self.caret_moved();
    }

    /// The up and down arrows: the line above or below in a bar that has grown, else the start or
    /// the end of the text.
    pub fn step_line(&mut self, up: bool, extend: bool) {
        let Some(at) = &self.text_at else { return };
        self.input.go(at.line_step(&self.input, self.input.caret(), up), extend);
        self.caret_moved();
    }

    /// Where the caret lands one `by` back or on.
    fn reach(&self, by: Pick, back: bool) -> usize {
        match by {
            Pick::Char => self.input.by_char(back),
            Pick::Word => self.input.by_word(back),
            Pick::Line => match &self.text_at {
                Some(at) => at.line_edge(self.input.caret(), back),
                None if back => 0,
                None => self.input.len(),
            },
        }
    }

    /// ⌘A: selects all of the bar's text.
    pub fn select_all(&mut self) {
        self.input.select_all();
        self.caret_moved();
    }

    /// The bar has the person's attention, and its caret shows where it landed.
    fn caret_moved(&mut self) {
        self.focused = !self.listen;
        self.caret_at = Instant::now();
    }

    /// The pointer went down on the bar's words at pixel (x, y): the caret goes there. A second
    /// click in place (`clicks`) takes the word and a third everything; `extend` (Shift) selects
    /// from where the caret was. Until [`Studio::let_go`], moving selects by the same measure.
    pub fn press_text(&mut self, (x, y): (f32, f32), clicks: u32, extend: bool) {
        let Some(at) = &self.text_at else { return };
        let spot = at.offset(&self.input, [x / self.scale, y / self.scale]);
        let (pick, first) = match clicks {
            0 | 1 if extend => {
                let picked = self.input.selection();
                let anchor = if self.input.caret() == picked.start { picked.end } else { picked.start };
                (Pick::Char, anchor..anchor)
            }
            0 | 1 => (Pick::Char, spot..spot),
            2 => (Pick::Word, self.input.word_at(spot)),
            _ => (Pick::Line, 0..self.input.len()),
        };
        self.selecting = Some((pick, first));
        self.drag_text((x, y));
    }

    /// The pointer moved to pixel (x, y) with the button down: the selection reaches to it.
    pub fn drag_text(&mut self, (x, y): (f32, f32)) {
        let (Some((pick, first)), Some(at)) = (&self.selecting, &self.text_at) else { return };
        let spot = at.offset(&self.input, [x / self.scale, y / self.scale]);
        let under = match pick {
            Pick::Char => spot..spot,
            Pick::Word => self.input.word_at(spot),
            Pick::Line => first.clone(),
        };
        // What was first taken stays taken, whichever way the pointer goes from it.
        let (anchor, caret) =
            if under.start < first.start { (first.end, under.start) } else { (first.start, under.end.max(first.end)) };
        self.input.select(anchor, caret);
        self.caret_moved();
    }

    /// Whether a drag is selecting.
    pub fn selecting(&self) -> bool {
        self.selecting.is_some()
    }

    /// The button came up: the selection stays as it is.
    pub fn let_go(&mut self) {
        self.selecting = None;
    }

    /// Opens or closes the Model sheet.
    pub fn toggle_mind(&mut self) {
        self.mind_open = !self.mind_open;
    }

    /// The person picked a model or an effort. Kept at once; the agent takes it up on the next
    /// request.
    pub fn set_mind(&mut self, mind: Mind) {
        if mind == self.mind {
            return;
        }
        self.mind = mind;
        let mut p = prefs();
        mind.to_prefs(&mut p);
        save_prefs(&p);
        // Velay's own agent names the model in every call, so it switches without a restart.
        if let Some(Driver::Velay(a)) = &mut self.agent {
            a.set_mind(mind);
            self.agent_mind = Some(mind);
        }
    }

    /// The arrows on the Model sheet: left and right step the effort, up and down the model.
    pub fn step_mind(&mut self, effort: i32, model: i32) {
        let step = |i: usize, d: i32, n: usize| (i as i32 + d).clamp(0, n as i32 - 1) as usize;
        let e = Effort::ALL.iter().position(|e| *e == self.mind.effort).unwrap_or(0);
        let m = Model::ALL.iter().position(|m| *m == self.mind.model).unwrap_or(0);
        self.set_mind(Mind {
            model: Model::ALL[step(m, model, Model::ALL.len())],
            effort: Effort::ALL[step(e, effort, Effort::ALL.len())],
        });
    }

    /// The person's hands are on the keys: hands-free ends, so the bar is there to show what
    /// they type and no sound in the room can send anything while they do.
    fn take_the_keyboard(&mut self) {
        if self.listen {
            self.set_listen(false);
        }
    }

    /// The person sent what's in the bar.
    pub fn send(&mut self) {
        // In hands-free the bar isn't shown, and words nobody can see are never sent.
        if self.listen {
            return;
        }
        let text = self.input.trim().to_string();
        if text.is_empty() && self.pictures.is_empty() {
            return;
        }
        self.input.clear();
        let pictures = std::mem::take(&mut self.pictures);
        self.say_to_velay(text, pictures);
    }

    /// Attaches a picture to the words in the bar. One that can't be read, or is one too many, is
    /// said rather than dropped in silence.
    pub fn attach(&mut self, picture: Result<Picture>) {
        self.take_the_keyboard();
        self.focused = true;
        let trouble = match picture {
            _ if self.pictures.len() >= picture::MOST => {
                format!("I can take {} pictures at a time. Send these first.", picture::MOST)
            }
            Ok(p) => return self.pictures.push(p),
            Err(e) => {
                log::warn!("attaching a picture: {e:#}");
                "I couldn't read that picture. A PNG or a JPEG will work.".to_string()
            }
        };
        self.subtitle = Some((trouble, Instant::now()));
    }

    /// ⌘V: the pictures among copied files, else the copied words, else a copied picture. Words
    /// come first because word processors and spreadsheets copy a picture of the words beside
    /// them; a lone link gives way, because browsers copy a picture's address beside it.
    fn paste_clipboard(&mut self) -> Result<()> {
        let mut cb = clipboard()?;
        let files: Vec<PathBuf> =
            cb.get().file_list().unwrap_or_default().into_iter().filter(|f| picture::is_picture(f)).collect();
        if !files.is_empty() {
            for f in files {
                self.attach(Picture::from_file(&self.root, &f));
            }
            return Ok(());
        }
        let text = cb.get_text().ok().filter(|t| !t.trim().is_empty());
        if text.as_ref().is_none_or(|t| picture::is_link(t))
            && let Ok(img) = cb.get_image()
        {
            let (w, h) = (img.width as u32, img.height as u32);
            let img = image::RgbaImage::from_raw(w, h, img.bytes.into_owned()).context("the copied picture is damaged");
            self.attach(img.and_then(|i| Picture::from_image(&self.root, i.into())));
            return Ok(());
        }
        self.paste(&text.context("nothing on the clipboard goes in the bar")?);
        Ok(())
    }

    /// The person's words, typed or spoken: an answer to the open question, or a request.
    fn say_to_velay(&mut self, text: String, pictures: Vec<Picture>) {
        // Talking over the AI stops its speech.
        self.hush();
        // "left", "the tall one", a choice's label: answers the open question.
        if let Some(q) = self.open_question()
            && let Some(i) = match_answer(&text, &q)
        {
            // An answer carries no pictures: they wait in the bar for the request they're for.
            self.pictures = pictures;
            self.answer(q.id, i);
            return;
        }
        self.request(text, pictures);
    }

    /// Answers an open question. If it was the studio's own question about which agent to use,
    /// the choice is remembered for this world and the request that was waiting goes ahead.
    pub fn answer(&mut self, question: u64, choice: usize) {
        let _ = self.engine.call("ui.answer", json!({"question": question, "choice": choice}));
        if self.agent_question.as_ref().is_some_and(|(id, _, _)| *id == question)
            && let Some((_, held, paths)) = self.agent_question.take()
        {
            self.set_state(Sphere::Idle);
            match paths[choice.min(1)].clone() {
                Some(path) => {
                    self.path = path;
                    self.path.remember(&self.root);
                    self.request(held.0, held.1);
                }
                // Declined: nothing runs and nothing is remembered, so the next request asks again.
                None => {
                    self.subtitle =
                        Some(("Okay, I won't. Ask again whenever you'd like to build.".into(), Instant::now()))
                }
            }
        }
    }

    /// Sends a request to the agent, starting it first. Before the first one it settles which
    /// agent that is, asking once if the choice could cost the person money.
    fn request(&mut self, text: String, pictures: Vec<Picture>) {
        // The last reply answered the last request. Left up, it reads as if nothing was sent.
        self.subtitle = None;
        if self.agent.is_none() && self.agent_question.is_none() {
            let saved = AgentPath::remembered(&self.root);
            let own = std::env::var_os("VELAY_AGENT_CMD").is_some() || agent::find_claude().is_some();
            match choose_agent(&self.path, own, credits::transport_from_env().is_ok(), saved) {
                Start::Use(path) => self.path = path,
                Start::Ask { question, choices, paths } => {
                    let asked = self.engine.call("ui.ask", json!({"question": question, "choices": choices}));
                    match asked.ok().and_then(|r| r["question"].as_u64()) {
                        Some(id) => self.agent_question = Some((id, (text, pictures), paths)),
                        None => self.fail("I couldn't ask which agent to use.".into()),
                    }
                    return;
                }
                Start::Blocked(why) => {
                    self.fail(why);
                    return;
                }
            }
        }
        let pointing = self.pointing.take();
        let pointed =
            pointing.as_ref().map(|(e, n, p)| json!([{"entity": e, "name": n, "point": p}])).unwrap_or(Value::Null);
        let mut message = text.clone();
        // What the history and the note call a request that is only pictures.
        let text = match pictures.len() {
            _ if !text.is_empty() => text,
            1 => "A picture".into(),
            n => format!("{n} pictures"),
        };
        let _ = self.engine.call("ui.tell", json!({"text": text, "pointing": pointed}));
        if let Some((e, n, p)) = &pointing {
            message.push_str(&format!(
                "\n[The person is pointing at {n} (entity {e}), at [{:.2}, {:.2}, {:.2}].]",
                p[0], p[1], p[2]
            ));
        }
        // A new model or effort for the person's own Claude Code means a new process, started
        // between turns on the same session, so nothing in flight is cut off and the conversation
        // carries on.
        if matches!(self.agent, Some(Driver::Own(_))) && self.agent_mind != Some(self.mind) && !self.busy {
            self.agent = None;
        }
        if self.agent.is_none() {
            // The velay binary the agent's MCP server runs from (VELAY_BIN when the studio is
            // embedded in another program, such as a test).
            let exe = std::env::var_os("VELAY_BIN")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::current_exe().unwrap_or_else(|_| PathBuf::from("velay")));
            let started = match &self.path {
                AgentPath::Own => {
                    Agent::start(&self.root, &exe, self.mind, self.agent_session.as_deref()).map(Driver::Own)
                }
                AgentPath::Velay => credits::transport_from_env().map(|t| {
                    let mut a = credits::CreditsAgent::start(self.engine.clone(), t);
                    a.set_mind(self.mind);
                    Driver::Velay(a)
                }),
            };
            match started {
                Ok(a) => {
                    self.agent = Some(a);
                    self.agent_mind = Some(self.mind);
                }
                Err(e) => {
                    self.fail(format!("{e:#}"));
                    return;
                }
            }
        }
        if let Some(a) = &mut self.agent
            && let Err(e) = a.send(&message, &pictures)
        {
            self.agent = None;
            self.fail(format!("{e:#}"));
            return;
        }
        self.agent_error = None;
        self.taking_in = Some(one_line(&text));
        self.last_request = Some(text);
        self.busy = true;
        self.set_state(Sphere::Thinking);
    }

    fn fail(&mut self, msg: String) {
        self.taking_in = None;
        self.agent_error = Some(msg.clone());
        self.subtitle = Some((msg, Instant::now()));
        self.set_state(Sphere::NeedsYou);
    }

    fn open_question(&self) -> Option<overlay::Question> {
        let ui = self.engine.ui_state();
        let q = ui.questions.values().find(|q| q.answer.is_none())?;
        Some(overlay::Question {
            id: q.id,
            text: q.question.clone(),
            choices: q.choices.clone(),
            variants: q
                .variants
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    (v.label.clone(), self.variant_images.get(&q.id).and_then(|imgs| imgs.get(i).cloned()).flatten())
                })
                .collect(),
        })
    }

    /// One frame of bookkeeping: the agent's signals, what it said, new steps, glow, demos.
    /// Starts or stops the microphone to match the mode. With the `voice` feature the studio
    /// hears through its own on-device model; without it, the system's dictation types into it.
    pub fn listen(&mut self) {
        #[cfg(feature = "voice")]
        {
            // Not before the person has been told why: the first use brings the system's prompt.
            let waiting = self.setup.as_ref().is_some_and(|n| n.contains(&Need::Microphone));
            if self.listen && self.ears.is_none() && !waiting {
                self.ears = Some(velay_voice::mic::listen());
            } else if !self.listen {
                self.ears = None;
                self.hearing = false;
            }
            // Velay's own voice loads only while speaking is on, and only if it's already here
            // or the person said yes to the download: nobody who keeps it silent fetches it.
            if self.speaks() && self.mouth.is_none() && own_voice() {
                self.mouth = Some(velay_voice::speak::Speaker::start());
            } else if !self.speaks() {
                self.mouth = None;
            }
        }
    }

    /// Works out what to ask leave for before starting, and puts up the sheet if there's anything:
    /// the microphone while the system hasn't allowed it, and the person's own Claude Code until
    /// they've said yes on this computer.
    pub fn begin_setup(&mut self) {
        let mut needs = if self.listen { self.hands_free_needs() } else { Vec::new() };
        let own = std::env::var_os("VELAY_AGENT_CMD").is_none() && agent::find_claude().is_some();
        if own && self.path == AgentPath::Own && AgentPath::remembered(&self.root).is_none() {
            needs.push(Need::OwnAgent);
        }
        self.setup = (!needs.is_empty()).then_some(needs);
    }

    /// What hands-free asks leave for: the microphone while the system hasn't allowed it, and
    /// Velay's own voice (a download) if it isn't here and the person hasn't yet said either way.
    fn hands_free_needs(&self) -> Vec<Need> {
        #[allow(unused_mut)]
        let mut needs = Vec::new();
        #[cfg(feature = "voice")]
        {
            if velay_voice::mic::access() != velay_voice::mic::Access::Allowed {
                needs.push(Need::Microphone);
            }
            if !own_voice() && prefs()["voice_pack"].is_null() {
                needs.push(Need::Voice);
            }
        }
        needs
    }

    /// Whether Velay answers aloud: always in hands-free, and while typing if the speaker is on.
    pub fn speaks(&self) -> bool {
        self.speak || self.listen
    }

    fn setup_row(&self, need: Need) -> overlay::SetupRow {
        use overlay::Grant;
        match need {
            Need::Voice => overlay::SetupRow {
                title: "Velay's voice".into(),
                why: "A natural voice that runs on this computer. It's a 330 MB download, once. Without it, \
                      Velay speaks in your computer's own voice."
                    .into(),
                grant: if own_voice() { Grant::Allowed } else { Grant::Ask },
                ask: "Download".into(),
            },
            Need::Microphone => overlay::SetupRow {
                ask: "Allow".into(),
                title: "Microphone".into(),
                why: "So you can talk to Velay instead of typing. Your speech becomes text on this computer and \
                      is never sent anywhere."
                    .into(),
                grant: {
                    #[cfg(feature = "voice")]
                    match velay_voice::mic::access() {
                        velay_voice::mic::Access::Allowed => Grant::Allowed,
                        velay_voice::mic::Access::Denied => Grant::Denied,
                        velay_voice::mic::Access::NotAsked => Grant::Ask,
                    }
                    #[cfg(not(feature = "voice"))]
                    Grant::Allowed
                },
            },
            Need::OwnAgent => overlay::SetupRow {
                ask: "Allow".into(),
                title: "Your Claude Code".into(),
                why: "Velay builds with the Claude Code installed here, signed in to your account. It works \
                      through your Claude plan and counts toward its limits."
                    .into(),
                grant: if AgentPath::remembered(&self.root) == Some(AgentPath::Own) {
                    Grant::Allowed
                } else {
                    Grant::Ask
                },
            },
        }
    }

    /// The person pressed a row's button on the setup sheet.
    fn allow(&mut self, need: Need) {
        match need {
            Need::Microphone => {
                #[cfg(feature = "voice")]
                if velay_voice::mic::access() == velay_voice::mic::Access::Denied {
                    // Refused earlier: only the system's settings can change that.
                    if cfg!(target_os = "macos") {
                        let _ = std::process::Command::new("open")
                            .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
                            .spawn();
                    }
                } else {
                    velay_voice::mic::request();
                }
            }
            Need::OwnAgent => {
                self.path = AgentPath::Own;
                self.path.remember(&self.root);
            }
            Need::Voice => {
                save_pref("voice_pack", json!("kokoro"));
                // The download starts now; until the voice is ready the system's speaks. With
                // nothing else to settle, the sheet steps aside.
                self.listen();
                if self.setup.as_deref() == Some(&[Need::Voice]) {
                    self.finish_setup();
                }
            }
        }
    }

    /// Whether the game is running in the window (its clicks and keys are then the player's).
    pub fn playing(&self) -> bool {
        self.play.is_some()
    }

    /// Play or Stop. Starting builds the world's game code if it has any (it isn't loaded when
    /// a world opens, and without it the game would sit there ignoring every click), then starts
    /// a fresh session from the world as built. Stopping returns to the world as built.
    pub fn toggle_play(&mut self) {
        if self.play.take().is_some() || self.play_start.take().is_some() {
            let _ = self.engine.call("ui.status", json!({"note": ""}));
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let engine = self.engine.clone();
        let root = self.root.clone();
        let has_code = self.has_code();
        // Nothing to build when the code in this binary is what's on disk and no newer build
        // has been loaded over it.
        let current = self.built_in_code_is_current();
        let code_lock = self.code_lock.clone();
        let code = self.code.clone();
        let _ = self.engine.call("ui.status", json!({"note": "Starting the game"}));
        std::thread::spawn(move || {
            let started = (|| {
                if has_code && !current {
                    // After the load at opening, if that is still under way; with nothing changed
                    // since, this finds the library already running and costs nothing.
                    let _one = code_lock.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(why) = reload_code(&engine, &code) {
                        anyhow::bail!("{}", why.stops_play());
                    }
                }
                // The game being played is heard, as in `velay play`: worlds set up from here on
                // may open the sound device. Until Play, the studio's own worlds stay silent (a
                // preview shouldn't start a game's music).
                velay_sim::enable_audio_output(Some(root));
                engine.call("sim.reset", json!({"session": "play"}))?;
                Ok(())
            })();
            let _ = tx.send(started.map_err(|e: anyhow::Error| format!("{e:#}")));
        });
        self.play_start = Some(rx);
    }

    fn has_code(&self) -> bool {
        self.code_dir.join("Cargo.toml").is_file()
    }

    /// Whether the code compiled into this binary is the game's code as it stands: the binary
    /// is the game's own and was built after the source last changed. Building the same code
    /// again as a library would only make the person wait (it was most of the time a game took
    /// to open); the source changing later is what [`Studio::follow_code`] is for.
    fn built_in_code_is_current(&self) -> bool {
        if !self.built_in_game {
            return false;
        }
        let built = std::env::current_exe().and_then(std::fs::metadata).and_then(|m| m.modified()).ok();
        match (built, self.code_seen) {
            (Some(built), Some(changed)) => built >= changed,
            _ => false,
        }
    }

    /// Builds and loads the game's code again when its source has changed since the last build.
    /// Looked at twice a second; the build runs off the window's thread, and a build that fails
    /// leaves the game as it was (`code.reload` swaps code in only when it compiles).
    fn follow_code(&mut self) {
        if self.code_checked.elapsed() < std::time::Duration::from_millis(500) {
            return;
        }
        self.code_checked = Instant::now();
        if !self.has_code() || self.code_loading.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let (newest, changed) = changed_sources(&self.code_dir, self.code_seen);
        if newest <= self.code_seen {
            return;
        }
        self.code_seen = newest;
        let updating = updating_note(&changed);
        let engine = self.engine.clone();
        let code_lock = self.code_lock.clone();
        let loading = self.code_loading.clone();
        let code = self.code.clone();
        loading.store(true, std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(move || {
            let _one = code_lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = engine.call("ui.status", json!({"note": updating}));
            let note = reload_code(&engine, &code).map_or_else(Trouble::note, |()| "");
            let _ = engine.call("ui.status", json!({"note": note}));
            loading.store(false, std::sync::atomic::Ordering::Relaxed);
        });
    }

    /// Loads the world's game code, if it has any: the library kept from the last time it was
    /// built, or a fresh build when its source (or the engine) has changed since. Off the
    /// window's thread unless `wait`, so the window is up at once. Until the code is in, the
    /// world's last picture stands where the game will be and a quiet line says it's loading
    /// (the world without its code isn't the game, and would show as something else). A build
    /// that fails leaves the picture up and says the code doesn't build yet; when the source
    /// next changes it's tried again ([`Studio::follow_code`]).
    pub fn load_code(&self, wait: bool) {
        if !self.has_code() || self.built_in_code_is_current() {
            return;
        }
        *self.code.lock().unwrap_or_else(|e| e.into_inner()) =
            CodeLoad { waiting: true, loading: true, building: false, trouble: None };
        let engine = self.engine.clone();
        let code_lock = self.code_lock.clone();
        let code = self.code.clone();
        let load = move || {
            let _one = code_lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = reload_code(&engine, &code);
        };
        if wait {
            load();
        } else {
            std::thread::spawn(load);
        }
    }

    /// Where the game's code stands, with whether the load under way has turned out to be a
    /// build (the engine says when the compiler starts).
    fn code_load(&self) -> CodeLoad {
        let mut c = self.code.lock().unwrap_or_else(|e| e.into_inner());
        if c.loading && !c.building {
            c.building = self.engine.code_building();
        }
        *c
    }

    /// Whether the picture stands in for the game on this frame: its code isn't in yet, and
    /// nothing is running that the person should be watching instead.
    fn covering(&self) -> bool {
        self.code_load().waiting && self.play.is_none() && self.demo.is_none()
    }

    /// The window drew a frame (or had it ready, while hidden): tells the engine when the first
    /// one was, and when the first of the live game was (`perf.stats` reports both under `open`).
    pub(crate) fn frame_shown(&mut self) {
        if !self.reached[0] {
            self.reached[0] = true;
            self.engine.mark("window");
        }
        if !self.reached[1] && !self.code_load().waiting {
            self.reached[1] = true;
            self.engine.mark("live");
        }
    }

    /// Keeps the preview session current: the trunk, set up and stepped one tick by the game's
    /// code. That is the frame Play starts on. A game whose code lays out or restyles what's on
    /// screen looks like nothing in the trunk alone, so showing the bare trunk would show the
    /// person a game that doesn't match what they play. Rebuilt only when the trunk or the code
    /// changed.
    fn refresh_preview(&mut self) {
        let screen = self.preview_screen;
        let key = {
            let t = self.engine.trunk();
            (t.head(), t.world.version(), self.engine.code_epoch(), screen.map(|side| side as u32))
        };
        if self.preview_key == Some(key) {
            return;
        }
        self.preview_key = Some(key);
        // Laid out for the window it's drawn in (until the window has said, the engine's own
        // default screen).
        let mut step = json!({"session": PREVIEW, "ticks": 1});
        if screen[0] > 0.0 && screen[1] > 0.0 {
            step["input"] = json!({"screen": screen});
        }
        self.preview_ok = self
            .engine
            .call("sim.reset", json!({"session": PREVIEW}))
            .and_then(|_| self.engine.call("sim.step", step))
            .is_ok();
        self.preview_shows = self.preview_ok && self.engine.session_world(PREVIEW).is_ok_and(|w| shows_something(&w));
    }

    /// The game as the person sees it when it isn't running: the preview session, or the trunk
    /// when the game's code couldn't take its first step.
    fn built_world(&self) -> World {
        self.preview_ok
            .then(|| self.engine.session_world(PREVIEW).ok())
            .flatten()
            .unwrap_or_else(|| self.engine.trunk().world.clone())
    }

    /// How many ticks the running game has taken since Play.
    pub fn play_ticks(&self) -> u64 {
        self.play.as_ref().map_or(0, |p| p.ticked)
    }

    /// The size of the window the player's pointer is measured on, and while nothing is playing,
    /// the window the preview is laid out for.
    pub fn set_play_screen(&mut self, w: f32, h: f32) {
        if let Some(p) = &mut self.play {
            p.screen = [w, h];
            return;
        }
        // The preview is the game as it stands in this window: once the window's size has
        // held still, it's laid out again for it ([`Studio::refresh_preview`]).
        if self.screen_seen.0 != [w, h] {
            self.screen_seen = ([w, h], Instant::now());
        }
        let first = self.preview_screen == [0.0, 0.0];
        if self.preview_screen != [w, h] && (first || self.screen_seen.1.elapsed() >= PREVIEW_SETTLE) {
            self.preview_screen = [w, h];
        }
        // The session the person follows lays itself out for their window (a phone-shaped
        // window gets the game's upright layout), as it would if they were playing it.
        let focus = self.engine.focus();
        let Some(name) = focus.strip_prefix("session:").filter(|n| *n != PREVIEW) else { return };
        let shape = (name.to_string(), [w, h]);
        if self.followed_screen.as_ref() != Some(&shape) {
            let _ = self.engine.call("sim.input", json!({"session": name, "events": [], "screen": [w, h]}));
            self.followed_screen = Some(shape);
        }
    }

    /// The player's pointer: a press or release at a window position.
    pub fn play_pointer(&mut self, pos: (f32, f32), down: Option<bool>) {
        if let Some(p) = &mut self.play {
            match down {
                Some(d) => p.pointers.pressed(0, velay_core::PointerKind::Mouse, [pos.0, pos.1], d),
                None => p.pointers.moved(0, velay_core::PointerKind::Mouse, [pos.0, pos.1]),
            }
        }
    }

    /// The player's wheel (`fingers` false) or two fingers on a trackpad, in pixels, and a
    /// trackpad pinch as a change of scale: see `velay_core::Pointer`'s `scroll`, `pan` and `pinch`.
    pub fn play_scroll(&mut self, pos: (f32, f32), by: [f32; 2], fingers: bool, pinch: f32) {
        if let Some(p) = &mut self.play {
            let (mouse, at) = (velay_core::PointerKind::Mouse, [pos.0, pos.1]);
            if pinch != 0.0 {
                p.pointers.pinched(0, mouse, at, pinch);
            } else if fingers {
                p.pointers.panned(0, mouse, at, by);
            } else {
                p.pointers.scrolled(0, mouse, at, by);
            }
        }
    }

    /// As the game's host: tells the running game what the window knows about itself, and hands
    /// over what the game has asked of it since the last frame.
    pub(crate) fn play_host(&mut self, host: velay_core::HostState) -> Vec<velay_core::HostRequest> {
        match &mut self.play {
            Some(p) => {
                p.host = host;
                std::mem::take(&mut p.requests)
            }
            None => Vec::new(),
        }
    }

    /// The microphone button, and the keyboard beside the sphere: into hands-free or back out.
    pub fn toggle_listen(&mut self) {
        self.set_listen(!self.listen);
    }

    /// Turns the microphone on or off, remembered for next time. Turning it on without the
    /// system's leave puts up the sheet that explains and asks. On, the bar steps aside (a draft
    /// in it is kept, and is back when the bar is) and Velay answers aloud, whatever the speaker
    /// in the bar was set to.
    pub fn set_listen(&mut self, on: bool) {
        if self.listen == on {
            return;
        }
        self.listen = on;
        self.hands_at = Some(Instant::now());
        save_pref("listen", json!(on));
        if on {
            self.focused = false;
            self.input.deselect();
            self.let_go();
            let needs = self.hands_free_needs();
            self.setup = (!needs.is_empty()).then_some(needs);
        } else if !self.speak {
            // Back to typing with the speaker off: it stops mid-sentence.
            self.hush();
        }
        self.listen();
    }

    /// The speaker button: whether Velay says its replies aloud while the person types,
    /// remembered for next time.
    /// Turning it off stops it mid-sentence. Turning it on while Velay's own voice isn't on this
    /// computer offers the download; "Not now" is an answer, and the system's voice speaks.
    pub fn toggle_speak(&mut self) {
        self.speak = !self.speak;
        save_pref("speak", json!(self.speak));
        if !self.speak {
            self.hush();
        } else if cfg!(feature = "voice") && !own_voice() {
            self.setup = Some(vec![Need::Voice]);
        }
        self.listen();
    }

    /// Leaves the setup sheet. Without the microphone, listening goes back off. Velay's voice
    /// left undownloaded is an answer too, kept so hands-free doesn't ask again (the speaker
    /// button still offers it).
    fn finish_setup(&mut self) {
        let needs = self.setup.take().unwrap_or_default();
        if needs.contains(&Need::Voice) && !own_voice() {
            save_pref("voice_pack", json!("system"));
        }
        let no_mic =
            needs.contains(&Need::Microphone) && self.setup_row(Need::Microphone).grant != overlay::Grant::Allowed;
        if no_mic {
            self.set_listen(false);
        }
        self.listen();
    }

    /// Says a line aloud: in Velay's own voice once it's ready, else the system's.
    fn say(&mut self, text: &str) {
        self.hush();
        #[cfg(feature = "voice")]
        if let Some(m) = self.mouth.as_ref().filter(|m| m.ready()) {
            m.say(text);
            return;
        }
        self.speaking = agent::speak(text, None);
    }

    /// A note of the studio's own (a download's progress): shown like any other, never said.
    #[cfg(feature = "voice")]
    fn own_note(&mut self, note: String) {
        let _ = self.engine.call("ui.status", json!({"note": note}));
        self.own_notes.push(note);
    }

    /// Whether Velay is saying something, or about to, in either voice.
    fn voice_busy(&mut self) -> bool {
        #[cfg(feature = "voice")]
        if self.mouth.as_ref().is_some_and(|m| m.busy()) {
            return true;
        }
        self.speaking.as_mut().is_some_and(|p| matches!(p.try_wait(), Ok(None)))
    }

    /// Says the waiting progress note, if Velay is quiet and it's still what Velay is doing.
    fn say_note(&mut self) {
        if self.note_to_say.is_none() || self.voice_busy() {
            return;
        }
        let Some(note) = self.note_to_say.take() else { return };
        // Stale by now (the note moved on, or the outside agent is doing something else).
        let current = {
            let ui = self.engine.ui_state();
            ui.note.as_deref() == Some(note.as_str()) || ui.doing.as_deref() == Some(note.as_str())
        };
        if !current {
            return;
        }
        #[cfg(feature = "voice")]
        if let Some(m) = self.mouth.as_ref().filter(|m| m.ready()) {
            m.then(&note);
            return;
        }
        self.speaking = agent::speak(&note, None);
    }

    /// Stops speaking at once, in whichever voice.
    fn hush(&mut self) {
        self.note_to_say = None;
        if let Some(mut p) = self.speaking.take() {
            let _ = p.kill();
        }
        #[cfg(feature = "voice")]
        if let Some(m) = &self.mouth {
            m.stop();
        }
    }

    /// Takes in what the microphone heard: a finished utterance is sent as the person's words.
    #[cfg(feature = "voice")]
    fn hear(&mut self) {
        let mut heard = Vec::new();
        if let Some(ears) = &self.ears {
            while let Ok(h) = ears.events.try_recv() {
                heard.push(h);
            }
        }
        // The voice's progress shares the quiet note; if it can't be had, the system's voice
        // carries on, and the person is told once.
        let mut said = Vec::new();
        if let Some(m) = &self.mouth {
            while let Ok(s) = m.events.try_recv() {
                said.push(s);
            }
        }
        for s in said {
            match s {
                velay_voice::speak::Said::Note(note) => self.own_note(note),
                velay_voice::speak::Said::Failed(why) => {
                    eprintln!("voice: {why}");
                    let _ = self.engine.call("ui.status", json!({"note": "Speaking with the system voice for now"}));
                }
            }
        }
        for h in heard {
            self.heard(h);
        }
    }

    /// One thing the microphone reported.
    #[cfg(feature = "voice")]
    pub fn heard(&mut self, h: velay_voice::mic::Heard) {
        use velay_voice::mic::Heard;
        match h {
            Heard::Speaking(on) => {
                self.hearing = on;
                // Talking over the AI stops its speech.
                if on {
                    self.hush();
                }
            }
            Heard::Text(text) => {
                self.hearing = false;
                // Straight to Velay, never through the bar: what the person typed is theirs,
                // and no sound in the room may replace it.
                self.hush();
                self.say_to_velay(text, Vec::new());
            }
            Heard::Note(note) => self.own_note(note),
            Heard::Failed(why) => {
                self.ears = None;
                self.hearing = false;
                self.fail(format!("I can't hear you: {why}"));
            }
        }
    }

    /// Turns the sphere's rings in 3D while it thinks: they speed up over a second and a half,
    /// and when it stops they carry on, slowing, to the next point where they lie flat, so a
    /// change of state never makes them jump.
    fn spin_rings(&mut self, thinking: bool, dt: f32) {
        use std::f32::consts::{PI, TAU};
        // The outer ring makes a half-turn about every five seconds, the inner one twice as fast:
        // slower than a calm breath.
        const SPIN: f32 = 0.6;
        let left = PI - self.turn.rem_euclid(PI);
        if thinking {
            self.spin = (self.spin + dt * SPIN / 1.5).min(SPIN);
        } else if left >= PI {
            // Flat already.
            self.spin = 0.0;
            return;
        } else {
            // Slow over the last stretch, but never below a crawl, so they always arrive.
            self.spin = self.spin.min(SPIN * (left / 0.8).min(1.0)).max(0.12);
            if self.spin * dt >= left {
                self.turn = ((self.turn + left) / PI).round() * PI % TAU;
                self.spin = 0.0;
                return;
            }
        }
        self.turn = (self.turn + self.spin * dt).rem_euclid(TAU);
    }

    /// Tucks the text bar away or brings it back, and remembers the choice.
    pub fn toggle_tuck(&mut self) {
        self.tucked = !self.tucked;
        // Folds like hands-free (the sphere to the foot, the bar to a capsule), microphone off.
        self.hands_at = Some(Instant::now());
        if self.tucked {
            self.focused = false;
        }
        save_pref("tucked", json!(self.tucked));
    }

    /// The session the agent is working in, when it isn't the trunk: the person follows along
    /// on the screen being built (a menu, a table mid-hand), not only the game's first frame.
    fn followed_world(&self) -> Option<World> {
        let focus = self.engine.focus();
        let name = focus.strip_prefix("session:")?;
        if name == PREVIEW {
            return None;
        }
        self.engine.session_world(name).ok()
    }

    /// An agent working through the server (the person's own Claude in a terminal, MCP) shows
    /// in the sphere like the studio's own: thinking while its calls come in, at rest after.
    /// Draws the world's picture in the hub (`.velay/picture.png`) from the game as the person
    /// sees it, framed for the hub's portrait tiles: the scene without the game's words over it
    /// (they'd fight the hub's name band), unless the game is all screen UI and there's no scene
    /// without it. The hub can't draw this itself: it doesn't run the game's own code.
    fn write_picture(&mut self) {
        // Not before the game's code is in: without it the picture would be of some other world,
        // and it would replace the one standing in for the game right now.
        // Nor while the code is being built and loaded again: the picture would be of the code
        // on its way out.
        if self.code_load().waiting || self.code_loading.load(std::sync::atomic::Ordering::Relaxed) {
            self.picture_due = true;
            return;
        }
        self.picture_due = false;
        self.refresh_preview();
        let ui = !velay_ui::has_scene(&self.built_world());
        let [w, h] = crate::hub::PICTURE;
        let mut picture = json!({"width": w, "height": h, "ui": ui});
        // Its own session, told the tile's shape, so the game lays itself out for a portrait
        // picture (the preview session keeps whatever shape it had), and given half a second to
        // settle into its first screen.
        let laid_out = self
            .engine
            .call("sim.reset", json!({"session": PICTURE_SESSION}))
            .and_then(|_| {
                self.engine
                    .call("sim.step", json!({"session": PICTURE_SESSION, "ticks": 30, "input": {"screen": [w, h]}}))
            })
            .is_ok();
        if laid_out {
            picture["session"] = json!(PICTURE_SESSION);
        } else if self.preview_ok {
            picture["session"] = json!(PREVIEW);
        }
        if let Some(src) = self.capture_to(picture, "picture.png") {
            let _ = std::fs::create_dir_all(self.root.join(".velay"));
            if std::fs::rename(&src, self.root.join(".velay/picture.png")).is_ok() {
                let _ = std::fs::write(self.root.join(PICTURE_BUILD), picture_stamp(&this_build(), self.code_seen));
            }
        }
    }

    /// Whether a due picture is worth drawing now: always after an outside agent's turn; at
    /// opening only when the world has none yet, or one drawn by another build (drawing costs a
    /// capture).
    fn has_picture_due_reason(&mut self) -> bool {
        if picture_is_current(&self.root, &picture_stamp(&this_build(), self.code_seen)) && !self.picture_after_turn {
            self.picture_due = false;
            return false;
        }
        self.picture_after_turn = false;
        true
    }

    fn follow_remote_agent(&mut self) {
        if self.busy || self.agent_question.is_some() {
            return;
        }
        let active = self.engine.agent_active(std::time::Duration::from_secs(4));
        let state = self.engine.ui_state().sphere;
        if active && matches!(state, Sphere::Idle) {
            self.remote = true;
            self.set_state(Sphere::Thinking);
        } else if !active && self.remote {
            self.remote = false;
            self.picture_due = true;
            self.picture_after_turn = true;
            if matches!(state, Sphere::Thinking | Sphere::Working) {
                self.set_state(Sphere::Idle);
            }
        }
    }

    pub fn update(&mut self) {
        self.follow_remote_agent();
        self.follow_code();
        // The game's code was loaded again: the picture is due, and drawn again when the code
        // it shows has changed since ([`picture_stamp`]; at opening, loading the same code
        // draws nothing).
        let epoch = self.engine.code_epoch();
        if epoch != self.picture_epoch {
            self.picture_epoch = epoch;
            self.picture_due = true;
        }
        // Opened without a picture, the code changed, or an outside agent's turn ended: redraw
        // it once the world is still (no turn of the studio's own agent in progress).
        if self.picture_due && !self.busy && !self.remote && self.has_picture_due_reason() {
            self.write_picture();
        }
        // Hover and presses ease toward where the pointer is: lit in about 0.12 s, sprung back
        // in about 0.2 s.
        let dt = self.eased_at.elapsed().as_secs_f32().min(0.1);
        self.eased_at = Instant::now();
        self.touch.ease(self.hot.as_slice(), dt);
        let thinking = matches!(self.engine.ui_state().sphere, Sphere::Thinking);
        self.spin_rings(thinking, dt);
        #[cfg(feature = "voice")]
        {
            // While the studio speaks, and for a moment after, it doesn't listen: the microphone
            // hears the speakers, and its own voice would count as the person interrupting.
            let talking = self.speaking.as_mut().is_some_and(|p| matches!(p.try_wait(), Ok(None)))
                || self.mouth.as_ref().is_some_and(|m| m.talking());
            if talking {
                self.spoke_at = Some(Instant::now());
            }
            let settling = self.spoke_at.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(600));
            if let Some(ears) = &self.ears {
                ears.mute(talking || settling);
            }
            self.hear();
        }
        // The agent's event stream drives the sphere and the history.
        let mut signals = Vec::new();
        if let Some(a) = &self.agent {
            while let Ok(s) = a.signals().try_recv() {
                signals.push(s);
            }
        }
        for s in signals {
            match s {
                Signal::Started { session, .. } => {
                    if session.is_some() {
                        self.agent_session = session;
                    }
                }
                Signal::Thinking => self.set_state(Sphere::Thinking),
                Signal::Tool(_) => self.set_state(Sphere::Working),
                Signal::Text(t) => self.engine.ui_text(&t),
                Signal::Done { text, error, .. } => {
                    self.busy = false;
                    self.taking_in = None;
                    let open = self.engine.ui_state().open().count() > 0;
                    self.set_state(if open || error { Sphere::NeedsYou } else { Sphere::Idle });
                    if error {
                        self.subtitle = Some((one_line(&text), Instant::now()));
                    }
                    let summary = one_line(text.lines().find(|l| !l.trim().is_empty()).unwrap_or("done"));
                    let p = json!({"request": self.last_request.take().unwrap_or_else(|| "on its own".into()), "summary": summary});
                    if let Ok(step) = self.engine.call("history.step", p)
                        && let Some(id) = step["id"].as_u64()
                    {
                        // The thumbnail is the game as the person sees it, not the bare trunk.
                        self.refresh_preview();
                        let mut shot = json!({"width": 224, "height": 126});
                        if self.preview_ok {
                            shot["session"] = json!(PREVIEW);
                        }
                        self.capture_to(shot, &format!("step-{id}.png")).and_then(|src| {
                            std::fs::rename(&src, self.root.join(format!(".velay/thumbs/{id}.png"))).ok().or_else(
                                || {
                                    let _ = std::fs::create_dir_all(self.root.join(".velay/thumbs"));
                                    std::fs::rename(&src, self.root.join(format!(".velay/thumbs/{id}.png"))).ok()
                                },
                            )
                        });
                        self.write_picture();
                    }
                }
                Signal::Exited(why) => {
                    self.agent = None;
                    self.busy = false;
                    self.fail(format!("Your agent stopped ({why}). Send again to restart it."));
                }
            }
        }
        self.refresh_preview();
        // What the agent said out loud.
        let feed = self.engine.call("ui.feed", json!({"since": self.feed_seq})).unwrap_or(Value::Null);
        if let Some(n) = feed["next"].as_u64() {
            self.feed_seq = n;
        }
        let speech = feed["speech"].as_bool().unwrap_or(true);
        for l in feed["lines"].as_array().into_iter().flatten() {
            let Some(t) = l["text"].as_str() else { continue };
            if l["kind"] == "said" {
                self.subtitle = Some((t.to_string(), Instant::now()));
                self.taking_in = None;
                if speech && self.speaks() {
                    self.say(t);
                }
            } else if l["kind"] == "note" && speech && self.speaks() && !self.own_notes.iter().any(|n| n == t) {
                // What it's doing, said when there's a pause: the person hears progress without
                // looking, and a reply always comes first.
                self.note_to_say = Some(t.to_string());
            }
        }
        self.own_notes.clear();
        // What an agent outside the studio says it is doing ("Changing the game's code: garden")
        // is said the same way as a note: once each, in a pause, and only the newest. A note
        // waiting to be said goes first.
        let doing = self.engine.ui_state().doing.clone();
        if doing != self.doing_heard {
            self.doing_heard = doing.clone();
            if let Some(d) = doing
                && speech
                && self.speaks()
                && self.note_to_say.is_none()
                && crate::agent_hook::worth_saying(&d)
            {
                self.note_to_say = Some(d);
            }
        }
        if self.speaks() {
            self.say_note();
        }
        // Variant previews, captured once per question.
        if let Some(q) = feed["questions"].as_array().and_then(|q| q.first()).cloned() {
            let id = q["id"].as_u64().unwrap_or(0);
            if !self.variant_images.contains_key(&id) {
                let imgs: Vec<Option<PathBuf>> = q["variants"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .map(|(i, v)| {
                        let mut p = json!({"branch": v["branch"], "width": 640, "height": 360});
                        if let Some(c) = v.get("camera") {
                            p["cameras"] = json!([c]);
                        }
                        self.capture_to(p, &format!("q{id}-{i}.png"))
                    })
                    .collect();
                self.variant_images.insert(id, imgs);
            }
        }
        // Entities the agent just changed glow.
        let (head, touched): (u64, Vec<EntityId>) = {
            let log = self.engine.trunk();
            let touched = log.since(self.seen_head).iter().flat_map(|e| e.op.touches()).map(|(e, _)| e).collect();
            (log.head(), touched)
        };
        if head != self.seen_head {
            let now = Instant::now();
            for e in touched {
                self.glow.insert(e, now);
            }
            self.seen_head = head;
        }
        self.glow.retain(|_, t| t.elapsed().as_secs_f32() < GLOW_S);
        // The history rows when they changed.
        if self.history_open {
            let n = self.engine.trunk().steps.len();
            if self.rows_head != (head, n) || self.rows_at.elapsed().as_secs() >= 60 {
                // A new step arrives at the top, so the top is shown.
                if self.rows_head.1 != n {
                    self.history_scroll = 0.0;
                }
                self.rows_head = (head, n);
                self.rows_at = Instant::now();
                self.rows = self.history_rows();
            }
        }
        // Demonstrations: one at a time, in real time.
        if self.demo.is_none()
            && let Some(d) = self.engine.ui_next_demo()
        {
            let mut reset = json!({"session": "demo"});
            if let Some(b) = d.params.get("branch") {
                reset["branch"] = b.clone();
            }
            if self.engine.call("sim.reset", reset).is_ok() {
                let steps = d.params["steps"].as_array().cloned().unwrap_or_default();
                let left = steps.first().and_then(|s| s["ticks"].as_u64()).unwrap_or(0);
                self.demo = Some(DemoRun { title: d.title, steps, step: 0, left, started: Instant::now(), ticked: 0 });
            }
        }
        // The game starting: built (the first time) and reset off the window's thread.
        if let Some(rx) = &self.play_start
            && let Ok(started) = rx.try_recv()
        {
            self.play_start = None;
            let _ = self.engine.call("ui.status", json!({"note": ""}));
            match started {
                Ok(()) => {
                    self.focused = false;
                    self.play = Some(PlayRun {
                        started: Instant::now(),
                        ticked: 0,
                        pointers: Default::default(),
                        keys: BTreeSet::new(),
                        typed: String::new(),
                        screen: [0.0, 0.0],
                        host: Default::default(),
                        requests: Vec::new(),
                    });
                }
                Err(why) => self.fail(format!("I couldn't start the game: {why}")),
            }
        }
        // The game running: fixed ticks in real time, each with its own share of the pointer's
        // edges, so a click's down and up land once each.
        let mut stopped = None;
        if let Some(p) = &mut self.play {
            let due = (p.started.elapsed().as_secs_f64() * 60.0) as u64;
            let mut steps = 0;
            while p.ticked < due && steps < 8 {
                let mut input = crate::window::keyboard_input(&p.keys);
                #[cfg(not(target_os = "android"))]
                crate::pad::apply(&mut input);
                input.pointers = p.pointers.next_tick();
                input.screen = p.screen;
                input.text = std::mem::take(&mut p.typed);
                input.host = p.host;
                match self.engine.call("sim.step", json!({"session": "play", "ticks": 1, "input": input})) {
                    // The tick's events say what the game asked of its host.
                    Ok(stepped) => p.requests.extend(
                        stepped["events"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|e| velay_core::HostRequest::from_event(e["kind"].as_str()?, &e["data"])),
                    ),
                    Err(e) => {
                        stopped = Some(format!("{e:#}"));
                        break;
                    }
                }
                p.ticked += 1;
                steps += 1;
            }
            if steps == 8 {
                p.ticked = due;
            }
        }
        if let Some(why) = stopped {
            self.play = None;
            self.fail(format!("The game stopped: {why}"));
        }
        if let Some(d) = &mut self.demo {
            let due = (d.started.elapsed().as_secs_f64() * 60.0) as u64;
            while d.ticked < due && d.step < d.steps.len() {
                if d.left == 0 {
                    d.step += 1;
                    d.left = d.steps.get(d.step).and_then(|s| s["ticks"].as_u64()).unwrap_or(0);
                    continue;
                }
                let input = d.steps[d.step].get("input").cloned().unwrap_or(json!({}));
                let _ = self.engine.call("sim.step", json!({"session": "demo", "ticks": 1, "input": input}));
                d.left -= 1;
                d.ticked += 1;
            }
            if d.step >= d.steps.len() {
                self.demo = None;
            }
        }
    }

    fn history_rows(&self) -> Vec<Row> {
        let r = self.engine.call("history.list", json!({"limit": HISTORY_STEPS})).unwrap_or(Value::Null);
        let now = chrono::Local::now();
        // A turn that changed nothing (a question answered, a "thanks") isn't a step to go back to.
        // The world is at the one before it.
        let changed: Vec<&Value> =
            r["steps"].as_array().into_iter().flatten().filter(|s| s["changed"] != json!(false)).collect();
        let at = r["at"].as_u64().and_then(|at| changed.iter().filter_map(|s| s["id"].as_u64()).rfind(|id| *id <= at));
        changed
            .into_iter()
            .map(|s| {
                let id = s["id"].as_u64().unwrap_or(0);
                let thumb = self.root.join(format!(".velay/thumbs/{id}.png"));
                let (day, time) = when(s["at"].as_str().unwrap_or(""), now);
                Row {
                    id,
                    title: step_title(s["request"].as_str().unwrap_or(""), s["summary"].as_str().unwrap_or("")),
                    day,
                    time,
                    here: at == Some(id),
                    thumb: thumb.exists().then_some(thumb),
                }
            })
            .collect()
    }

    /// The world to show (the running game, a demonstration, or the preview) with glow applied.
    fn base_world(&self) -> World {
        let mut w = match &self.demo {
            _ if self.play.is_some() => {
                self.engine.session_world("play").unwrap_or_else(|_| self.engine.trunk().world.clone())
            }
            Some(_) => self.engine.session_world("demo").unwrap_or_else(|_| self.engine.trunk().world.clone()),
            None => self.followed_world().unwrap_or_else(|| self.built_world()),
        };
        // What the person is pointing at stays marked until they point elsewhere or send: an
        // outline on something drawn on the screen, a steady light on something in the scene.
        // Gold, the colour of the person's attention everywhere in Velay.
        let gold = crate::look::Theme::DARK.gold;
        if let Some((e, _, _)) = &self.pointing
            && self.play.is_none()
        {
            if let Some(mut p) = w.get::<velay_core::UiPanel>(*e) {
                p.border_width = p.border_width.max(3.0);
                p.border_color = gold;
                w.insert(*e, p);
            } else if let Some(mut r) = w.get::<MeshRenderer>(*e) {
                for (c, g) in r.material.emissive.iter_mut().zip(gold) {
                    *c += 0.3 * g;
                }
                w.insert(*e, r);
            }
        }
        // What the mind is working on glows in the sphere's own working light.
        let working = crate::look::light(Sphere::Working);
        for (e, t) in &self.glow {
            let k = 1.0 - t.elapsed().as_secs_f32() / GLOW_S;
            if let Some(mut r) = w.get::<MeshRenderer>(*e) {
                let g = 0.35 * k.max(0.0);
                for (c, l) in r.material.emissive.iter_mut().zip(working) {
                    *c += g * l;
                }
                w.insert(*e, r);
            }
        }
        w
    }

    /// The overlay state for this frame.
    pub fn overlay_state(&self) -> overlay::State {
        let ui = self.engine.ui_state();
        let t = self.t0.elapsed().as_secs_f32();
        let mut sphere = ui.sphere;
        // Only a voice makes it flare. Typing leaves it calm: the words in the bar already show
        // they're being taken in, and a flaring light beside them pulls the eye off the text.
        if self.hearing && matches!(sphere, Sphere::Idle) {
            sphere = Sphere::Listening;
        }
        // Loading the game is work, and the sphere shows work the way it always does. A line
        // says which work, and stays if it couldn't be done.
        let code = self.code_load();
        if code.waiting && code.loading && matches!(sphere, Sphere::Idle) {
            sphere = Sphere::Working;
        }
        let code_note = match code {
            CodeLoad { waiting: true, loading: true, building, .. } => {
                Some(if building { "Building the game" } else { "Loading the game" })
            }
            CodeLoad { waiting: true, trouble, .. } => trouble.map(Trouble::note),
            // With the game up, a build that fails is said once as it happens (the game carries
            // on as it was). That Velay itself changed stays said: nothing built from here on
            // will load until the window is opened again.
            CodeLoad { trouble: Some(Trouble::EngineChanged), .. } => Some(Trouble::EngineChanged.note()),
            _ => None,
        };
        // Until the agent has a note of its own, the note is the person's words, in quotes.
        // Failing both, what an agent outside the studio says it is doing.
        let note = ui
            .note
            .clone()
            .or_else(|| self.taking_in.as_ref().map(|t| format!("“{t}”")))
            .or_else(|| code_note.map(String::from))
            .or_else(|| ui.doing.clone());
        drop(ui);
        let subtitle = self.subtitle.as_ref().and_then(|(s, at)| {
            let age = at.elapsed().as_secs_f32();
            (age < SUBTITLE_S).then(|| (s.clone(), (SUBTITLE_S - age).min(1.0)))
        });
        let arrive =
            self.subtitle.as_ref().map_or(1.0, |(_, at)| (at.elapsed().as_secs_f32() / crate::look::ARRIVE).min(1.0));
        // A game is what the person sees: the trunk, or what the game's code builds from it
        // (the preview). A world with code counts while that code loads, as its picture
        // stands in for it.
        let has_game = self.preview_shows || self.has_code() || shows_something(&self.engine.trunk().world);
        overlay::State {
            mode: self.mode,
            sphere,
            t,
            turn: self.turn,
            has_game,
            input: self.input.clone(),
            pictures: self.pictures.iter().map(|p| p.thumb.clone()).collect(),
            still: self.caret_at.elapsed().as_secs_f32(),
            focused: self.focused,
            mind: self.mind,
            mind_open: self.mind_open,
            tucked: self.tucked,
            playing: self.play.is_some(),
            waiting: code.waiting,
            listen: self.listen,
            speak: self.speak,
            hands: {
                // Eased out whichever way it goes: fast at the start, soft at the end.
                let k = self.hands_at.map_or(1.0, |at| (at.elapsed().as_secs_f32() / crate::look::PANEL).min(1.0));
                let k = crate::look::ease_out(k);
                if self.listen || self.tucked { k } else { 1.0 - k }
            },
            subtitle,
            note,
            greeting: !has_game && self.last_request.is_none() && self.agent.is_none(),
            history: self.history_open.then(|| self.rows.clone()),
            history_scroll: self.history_scroll,
            question: self.open_question(),
            pointing: self.pointing.as_ref().map(|p| p.1.clone()),
            banner: self.demo.as_ref().map(|d| d.title.clone()),
            timelapse: self.timelapse.clone(),
            setup: self.setup.as_ref().map(|needs| needs.iter().map(|n| self.setup_row(*n)).collect()),
            arrive,
            touch: self.touch.clone(),
        }
    }

    /// The frame: the game (or demo) world with the overlay spawned into it, and its view.
    pub fn frame_world(&mut self, w: u32, h: u32) -> (World, View) {
        // Until the game's code is in, the world's last picture stands where the game will be
        // (on the studio's ground if it has none yet). Once it's in, the game is drawn and the
        // picture fades off it.
        let waiting = self.covering();
        let cover = if waiting {
            (self.covered, self.uncovered_at) = (true, None);
            Some(1.0)
        } else if self.covered {
            let since = self.uncovered_at.get_or_insert_with(Instant::now).elapsed().as_secs_f32();
            self.covered = since < crate::look::PANEL;
            self.covered.then(|| 1.0 - crate::look::ease_out(since / crate::look::PANEL))
        } else {
            None
        };
        let mut world = if waiting { World::new() } else { self.base_world() };
        if let Some(opacity) = cover {
            let picture = self.root.join(".velay/picture.png");
            spawn_cover(&mut world, picture.is_file().then_some(picture.as_path()), opacity);
        }
        let mut view = View::for_world(&world);
        let (pw, ph) = (w as f32 / self.scale, h as f32 / self.scale);
        // With the history open beside the game, the game is centred in the space to its right.
        if self.history_open && !crate::look::compact(pw) {
            view.shift[0] += overlay::PANEL_W / pw.max(1.0);
        }
        let st = self.overlay_state();
        let built = overlay::build_all(&mut world, &st, pw, ph);
        (self.actions, self.text_at) = (built.actions, built.text_at);
        self.history_most = built.scroll_most;
        self.history_scroll = self.history_scroll.clamp(0.0, self.history_most);
        self.compact = crate::look::compact(pw);
        if let Some(at) = &self.text_at {
            self.input.top = at.top;
        }
        (world, view)
    }

    /// Draws one frame headless (docs, checks, `velay studio --capture`).
    pub fn capture_frame(&mut self, gpu: &velay_render::Gpu, width: u32, height: u32) -> Result<image::RgbaImage> {
        let (world, view) = self.frame_world(width, height);
        let mut renderer = velay_render::Renderer::new(gpu);
        renderer.set_asset_root(self.root.clone());
        renderer.capture(gpu, &world, &view, width, height)
    }

    /// The studio's own control under pixel (x, y) of a laid-out frame, if there is one.
    fn control_at(&self, layout: &velay_ui::Layout, x: f32, y: f32) -> Option<Action> {
        let e = layout.hit(x, y)?;
        let on = layout.up(e, |a| self.actions.iter().any(|(ae, _)| *ae == a))?;
        self.actions.iter().find(|(ae, _)| *ae == on).map(|(_, act)| *act)
    }

    fn layout(&self, world: &World, w: u32, h: u32) -> velay_ui::Layout {
        velay_ui::layout_world(
            world,
            &mut velay_ui::Fonts::new(Some(self.root.clone())),
            w as f32,
            h as f32,
            &mut |p| image::image_dimensions(p).ok(),
        )
    }

    /// The pointer is at pixel (x, y) of the frame last built (or has left the window): the
    /// control under it lights. Returns whether it is on one of the studio's controls.
    pub fn hover(&mut self, world: &World, at: Option<(f32, f32)>, w: u32, h: u32) -> bool {
        self.hot = at.and_then(|(x, y)| self.control_at(&self.layout(world, w, h), x, y));
        self.on_text = at.is_some_and(|(x, y)| self.is_text(self.hot, x, y));
        // The bar and the sphere take a click, but they aren't buttons: they don't light.
        self.hot = self.hot.filter(|a| !matches!(a, Action::Input | Action::CloseTimelapse | Action::CloseMind));
        self.hot.is_some()
    }

    /// Whether pixel (x, y), where the control is `hit`, is on the bar's words. The sheets take the
    /// same action over it, and the bar isn't in reach under them.
    fn is_text(&self, hit: Option<Action>, x: f32, y: f32) -> bool {
        hit == Some(Action::Input)
            && !self.mind_open
            && self.text_at.as_ref().is_some_and(|t| t.holds([x / self.scale, y / self.scale]))
    }

    /// A click at pixel (x, y) on the frame last built.
    /// Returns whether the click landed on the studio's own controls.
    pub fn click(&mut self, world: &World, view: &View, x: f32, y: f32, w: u32, h: u32) -> bool {
        let layout = self.layout(world, w, h);
        let hit = self.control_at(&layout, x, y);
        // A click anywhere but the bar lets go of it and of what's selected in it.
        self.focused = false;
        self.on_text = self.is_text(hit, x, y);
        if !self.on_text {
            self.input.deselect();
        }
        match hit {
            Some(a) => {
                // It sinks on this frame and springs back; the action has already happened.
                self.touch.press_down(a);
                self.act(a);
                return true;
            }
            // While the game runs, a click on it is the player's, not a pointing-out.
            None if self.play.is_some() => {}
            None if layout.hit(x, y).is_none() => {
                // Pointing at the game: whatever is under the cursor rides along with the words.
                // Undo the lens shift: the ray goes through the point as the unshifted camera saw it.
                let x0 = x - view.shift[0] * w as f32 * 0.5;
                let y0 = y + view.shift[1] * h as f32 * 0.5;
                let (at, screen) = ([x0, y0], [w as f32, h as f32]);
                let ray = if view.is_ortho() {
                    velay_sim::screen_ray_ortho(view.eye, view.rotation, view.ortho_height, at, screen)
                } else {
                    velay_sim::screen_ray(view.eye, view.rotation, view.fov_y_deg, at, screen)
                };
                self.pointing = velay_sim::raycast(world, ray, f32::MAX).map(|hit| {
                    self.glow.insert(hit.entity, Instant::now());
                    (hit.entity, hit.name.clone().unwrap_or_else(|| format!("entity {}", hit.entity)), hit.point)
                });
            }
            // On something the game drew on the screen (a card, a button): that's what is pointed
            // at, by the nearest thing with a name.
            None => {
                // Named by the world on show, so things the game's code made can be pointed at too.
                let shown = self.built_world();
                let named = |e: EntityId| shown.contains(e) && shown.name(e).is_some();
                let hit = layout.hit(x, y).filter(|e| shown.contains(*e));
                self.pointing = hit.map(|e| {
                    let e = layout.up(e, named).unwrap_or(e);
                    (e, shown.name(e).map_or_else(|| format!("entity {e}"), String::from), [0.0; 3])
                });
            }
        }
        false
    }

    fn act(&mut self, a: Action) {
        match a {
            Action::Answer(i) => {
                if let Some(q) = self.open_question() {
                    self.answer(q.id, i);
                }
            }
            Action::Goto(id) => {
                let said = match self.engine.call("history.goto", json!({"step": id})) {
                    // Only the world goes back. When the code has changed since, say so, or a step
                    // that looks no different is a mystery.
                    Ok(r) if r["code_matches"] == json!(false) => Some(if r["applied"] == json!(0) {
                        "Only the game's code changed since that step, and I can't take code back from here.".into()
                    } else {
                        "The world is as it was at that step. The game's code stays as it is now.".into()
                    }),
                    Ok(_) => None,
                    Err(e) => Some(one_line(&format!("{e:#}"))),
                };
                if let Some(s) = said {
                    self.subtitle = Some((s, Instant::now()));
                }
                // Over a compact window the history hides the game: step aside to show it.
                if self.compact {
                    self.history_open = false;
                }
            }
            Action::ToggleHistory => self.toggle_history(),
            Action::ToggleMode => self.toggle_mode(),
            Action::Timelapse => match self.engine.call("history.timelapse", json!({})) {
                Ok(r) => {
                    let b64 = r["images"][0]["png_base64"].as_str().unwrap_or("");
                    if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) {
                        let path = self.scratch().join("timelapse.png");
                        if std::fs::write(&path, bytes).is_ok() {
                            self.timelapse = Some(path);
                        }
                    }
                }
                Err(e) => self.subtitle = Some((one_line(&format!("{e:#}")), Instant::now())),
            },
            Action::CloseTimelapse => self.timelapse = None,
            Action::Send => self.send(),
            Action::Detach(i) => {
                if i < self.pictures.len() {
                    self.pictures.remove(i);
                }
            }
            // On the Model sheet the card takes a click only so it doesn't close; the bar is behind it.
            // In hands-free there is no bar to put the caret in.
            Action::Input => self.focused = !self.mind_open && !self.listen,
            Action::ToggleTuck => self.toggle_tuck(),
            Action::ToggleListen => self.toggle_listen(),
            Action::ToggleSpeak => self.toggle_speak(),
            Action::TogglePlay => self.toggle_play(),
            Action::Allow(i) => {
                if let Some(need) = self.setup.as_ref().and_then(|n| n.get(i).copied()) {
                    self.allow(need);
                }
            }
            Action::SetupDone => self.finish_setup(),
            Action::ToggleMind => self.toggle_mind(),
            Action::CloseMind => self.mind_open = false,
            Action::Model(model) => self.set_mind(Mind { model, ..self.mind }),
            Action::Effort(effort) => self.set_mind(Mind { effort, ..self.mind }),
        }
    }

    pub fn toggle_history(&mut self) {
        self.history_open = !self.history_open;
        self.rows_head = (u64::MAX, usize::MAX);
        self.history_scroll = 0.0;
    }

    /// The wheel or the trackpad at pixel `at`, moved `by` pixels: scrolls the history when it's
    /// open and under the pointer. Returns whether it did.
    pub fn scroll_history(&mut self, at: (f32, f32), by: f32) -> bool {
        let over = self.history_open
            && self.play.is_none()
            && !self.mind_open
            && self.timelapse.is_none()
            && (self.compact || at.0 / self.scale < overlay::PANEL_W);
        let to = (self.history_scroll + by / self.scale).clamp(0.0, self.history_most);
        let moved = over && to != self.history_scroll;
        if moved {
            self.history_scroll = to;
        }
        moved
    }

    pub fn toggle_mode(&mut self) {
        self.mode = if self.mode == Mode::Voice { Mode::Chat } else { Mode::Voice };
        self.listen();
    }
}

/// The studio's preferences for this computer (`~/.velay/studio.json`): whether voice was left on
/// (off until the person turns it on), and the model and effort ([`Mind`]).
fn prefs() -> Value {
    std::fs::read_to_string(velay_platform::velay_home().join("studio.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}))
}

fn save_prefs(v: &Value) {
    let file = velay_platform::velay_home().join("studio.json");
    let _ = file.parent().map(std::fs::create_dir_all);
    let _ = std::fs::write(file, v.to_string());
}

fn save_pref(key: &str, value: Value) {
    let mut p = prefs();
    p[key] = value;
    save_prefs(&p);
}

/// Whether a switch was left on. Listening and speaking used to be one switch, `voice`: where
/// that is all there is, both follow it.
fn pref_on(key: &str) -> bool {
    let p = prefs();
    p.get(key).unwrap_or(&p["voice"]) == true
}

/// Whether Velay may speak in its own voice: it's on this computer already, or the person said
/// yes to downloading it. Otherwise the system's voice speaks, and nothing is fetched.
fn own_voice() -> bool {
    #[cfg(feature = "voice")]
    if velay_voice::speak::present() {
        return true;
    }
    prefs()["voice_pack"] == "kokoro"
}

/// Something the studio asks leave for before it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Velay's own voice: a download, offered when speaking is first turned on without it.
    Voice,
    Microphone,
    OwnAgent,
}

/// Which agent works for the person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentPath {
    /// Their own Claude Code, on their own plan: free, the default.
    Own,
    /// Velay's own agent on Velay credits (or their own API key).
    Velay,
}

/// How the first request of a session may start.
#[derive(Clone, Debug, PartialEq)]
pub enum Start {
    /// Go ahead on this path.
    Use(AgentPath),
    /// The person decides first; `paths[i]` is what `choices[i]` means (`None`: not now).
    Ask { question: String, choices: [String; 2], paths: [Option<AgentPath>; 2] },
    /// No agent can run; the message says what to do.
    Blocked(String),
}

/// Which agent the first request uses. A choice already made for this world stands. Credits
/// are never spent silently when the person has their own agent, and a missing agent becomes a
/// question, not a dead end (plan: "Never charge someone who already has a plan").
pub fn choose_agent(wanted: &AgentPath, own_found: bool, credits_ready: bool, saved: Option<AgentPath>) -> Start {
    let ask = |question: &str, a: &str, b: &str, paths: [Option<AgentPath>; 2]| Start::Ask {
        question: question.into(),
        choices: [a.into(), b.into()],
        paths,
    };
    match saved {
        Some(AgentPath::Velay) if credits_ready => return Start::Use(AgentPath::Velay),
        Some(AgentPath::Own) if own_found => return Start::Use(AgentPath::Own),
        _ => {}
    }
    match (wanted, own_found, credits_ready) {
        // Their own Claude Code is their account and their plan's limits: found is not the same
        // as offered, so the first use is theirs to allow.
        (_, true, true) => ask(
            "I found Claude Code on this computer. Build with your own plan, which costs nothing extra, or with Velay credits?",
            "My own plan",
            "Velay credits",
            [Some(AgentPath::Own), Some(AgentPath::Velay)],
        ),
        (_, true, false) => ask(
            "I found Claude Code on this computer, signed in to your account. May I build with it? It works through your Claude plan and counts toward its limits.",
            "Use my Claude Code",
            "Not now",
            [Some(AgentPath::Own), None],
        ),
        (AgentPath::Velay, false, true) => Start::Use(AgentPath::Velay),
        (AgentPath::Own, false, true) => ask(
            "Claude Code isn't installed. Use Velay credits, or install Claude Code and use your own plan?",
            "Velay credits",
            "I'll install Claude Code",
            [Some(AgentPath::Velay), Some(AgentPath::Own)],
        ),
        (_, false, false) => Start::Blocked(
            "I need an agent to work with. Install Claude Code and sign in, or sign in to Velay for credits; \
             I'll look again on your next request, so there's no need to restart."
                .into(),
        ),
    }
}

impl AgentPath {
    fn file(root: &Path) -> PathBuf {
        root.join(".velay/agent.json")
    }

    /// Where "yes, use my own Claude Code" is kept for every world on this computer.
    fn allowed_file() -> PathBuf {
        velay_platform::velay_home().join("agent.json")
    }

    /// The choice made for this world, if any; failing that, their own agent if they have
    /// allowed it on this computer before (so a new world doesn't ask again).
    pub fn remembered(root: &Path) -> Option<AgentPath> {
        let read = |file: PathBuf| {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?;
            match v["path"].as_str()? {
                "own" => Some(AgentPath::Own),
                "velay" => Some(AgentPath::Velay),
                _ => None,
            }
        };
        read(Self::file(root)).or_else(|| read(Self::allowed_file()).filter(|p| *p == AgentPath::Own))
    }

    /// Remembers the choice for this world. Allowing their own agent holds for the computer;
    /// spending credits is decided world by world.
    pub fn remember(&self, root: &Path) {
        let path = if *self == AgentPath::Own { "own" } else { "velay" };
        let _ = std::fs::write(Self::file(root), json!({"path": path}).to_string());
        if *self == AgentPath::Own {
            let file = Self::allowed_file();
            let _ = file.parent().map(std::fs::create_dir_all);
            let _ = std::fs::write(file, json!({"path": path}).to_string());
        }
    }

    /// `VELAY_AGENT=velay` picks Velay's agent; anything else, the person's own.
    pub fn from_env() -> AgentPath {
        match std::env::var("VELAY_AGENT").as_deref() {
            Ok("velay") | Ok("credits") => AgentPath::Velay,
            _ => AgentPath::Own,
        }
    }
}

/// A request waiting on the studio's own question about which agent to use: the question, the words
/// and pictures, and the agent each choice stands for.
type Held = (u64, (String, Vec<Picture>), [Option<AgentPath>; 2]);

/// A running agent of either kind.
enum Driver {
    Own(Agent),
    Velay(credits::CreditsAgent),
}

impl Driver {
    fn signals(&self) -> &std::sync::mpsc::Receiver<Signal> {
        match self {
            Driver::Own(a) => &a.signals,
            Driver::Velay(a) => &a.signals,
        }
    }

    fn send(&mut self, text: &str, pictures: &[Picture]) -> Result<()> {
        match self {
            Driver::Own(a) => a.send(text, pictures),
            Driver::Velay(a) => a.send(text, pictures),
        }
    }
}

/// Matches spoken or typed words to an open question's options: an option's label, "left" /
/// "right", "first" / "second" / "third", or its number.
pub fn match_answer(text: &str, q: &overlay::Question) -> Option<usize> {
    let labels: Vec<&str> = if q.variants.is_empty() {
        q.choices.iter().map(String::as_str).collect()
    } else {
        q.variants.iter().map(|v| v.0.as_str()).collect()
    };
    if labels.is_empty() {
        return None;
    }
    let t = text.trim().trim_end_matches(['.', '!']).to_lowercase();
    let t = t.strip_prefix("the ").unwrap_or(&t);
    let t = t.strip_suffix(" one").unwrap_or(t).trim();
    if let Some(i) = labels.iter().position(|l| l.to_lowercase() == t) {
        return Some(i);
    }
    let pos = match t {
        "left" | "first" | "1" | "one" => Some(0),
        "second" | "2" | "two" | "middle" if labels.len() == 3 => Some(1),
        "second" | "2" | "two" => Some(1),
        "right" | "last" => Some(labels.len() - 1),
        "third" | "3" | "three" => Some(2),
        _ => None,
    };
    pos.filter(|i| *i < labels.len())
}

/// How many steps the history shows.
const HISTORY_STEPS: usize = 1000;

/// What the history calls a step: what changed, in one plain sentence, from the agent's `summary`.
/// What was asked for can run to pages, so it's the title only when there is no summary to use.
fn step_title(request: &str, summary: &str) -> String {
    let said = match summary.trim().trim_end_matches('.').to_lowercase().as_str() {
        "" | "done" => request,
        _ => summary,
    };
    // Written as Markdown, read as plain words.
    let plain = said.replace("**", "").replace('`', "");
    let plain = plain.trim_start_matches(['#', '-', '*', ' ']).trim_end();
    // The first sentence with something in it: "Done." alone says nothing.
    let end = plain.match_indices(". ").map(|(i, _)| i).find(|i| *i >= 12).unwrap_or(plain.len());
    plain[..end].trim_end_matches('.').into()
}

/// The day and the time a step was made (`at`, RFC 3339), as a person says them on the day of `now`.
fn when<Z: chrono::TimeZone>(at: &str, now: chrono::DateTime<Z>) -> (String, String) {
    use chrono::Datelike;
    let Ok(at) = chrono::DateTime::parse_from_rfc3339(at) else { return ("Earlier".into(), String::new()) };
    let at = at.with_timezone(&now.timezone()).naive_local();
    let (day, today) = (at.date(), now.naive_local().date());
    let named = match (today - day).num_days() {
        ..=0 => "Today".into(),
        1 => "Yesterday".into(),
        _ if day.year() == today.year() => at.format("%b %-d").to_string(),
        _ => at.format("%b %-d, %Y").to_string(),
    };
    (named, at.format("%-I:%M %p").to_string())
}

fn one_line(s: &str) -> String {
    let s = s.trim().replace('\n', " ");
    if s.chars().count() > 140 { format!("{}…", s.chars().take(139).collect::<String>()) } else { s }
}

/// The platform's edit-shortcut modifier: Command on macOS, Control elsewhere.
fn shortcut(m: ModifiersState) -> bool {
    if cfg!(target_os = "macos") { m.super_key() } else { m.control_key() }
}

/// What a press or a key takes of the bar's text at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Char,
    Word,
    Line,
}

/// How far a caret key goes with these modifiers held: on a Mac ⌥ takes words and ⌘ the line;
/// elsewhere Ctrl takes words.
fn pick(m: ModifiersState) -> Pick {
    let mac = cfg!(target_os = "macos");
    if mac && m.super_key() {
        Pick::Line
    } else if if mac { m.alt_key() } else { m.control_key() } {
        Pick::Word
    } else {
        Pick::Char
    }
}

/// The system clipboard. Opened per use: holding one open on Linux (X11) keeps a thread alive.
#[cfg(not(target_os = "android"))]
fn clipboard() -> Result<arboard::Clipboard> {
    arboard::Clipboard::new().context("opening the system clipboard")
}

/// The studio doesn't run on Android; this keeps the crate building there.
#[cfg(target_os = "android")]
fn clipboard() -> Result<NoClipboard> {
    anyhow::bail!("no clipboard on Android")
}

#[cfg(target_os = "android")]
struct NoClipboard;

/// What a clipboard with pictures would hand over.
#[cfg(target_os = "android")]
struct NoImage {
    width: usize,
    height: usize,
    bytes: std::borrow::Cow<'static, [u8]>,
}

#[cfg(target_os = "android")]
impl NoClipboard {
    fn get_text(&mut self) -> Result<String> {
        anyhow::bail!("no clipboard on Android")
    }
    fn get(&mut self) -> &mut Self {
        self
    }
    fn file_list(&mut self) -> Result<Vec<PathBuf>> {
        anyhow::bail!("no clipboard on Android")
    }
    fn get_image(&mut self) -> Result<NoImage> {
        anyhow::bail!("no clipboard on Android")
    }
    fn set_text(&mut self, _text: String) -> Result<()> {
        anyhow::bail!("no clipboard on Android")
    }
}

struct App {
    studio: Studio,
    gfx: Option<Gfx>,
    /// File ▸ New Window, when the hub opened the studio.
    menu: Option<crate::menu::AppMenu>,
    pacer: FramePacer,
    cursor: (f32, f32),
    /// The pointer is inside the window, and whether it has moved since hover was last worked out.
    inside: bool,
    moved: bool,
    /// How many controls the last frame had: when that changes, what's under a still pointer may too.
    controls: usize,
    mods: ModifiersState,
    /// The last press on the bar's words, where it was and how many came in a row: two take a
    /// word, three everything.
    pressed: Option<(Instant, (f32, f32), u32)>,
    last: Option<(World, View)>,
    error: Option<anyhow::Error>,
    /// The game being played asked for the full screen: the window gives it back when Play ends.
    game_fullscreen: bool,
}

impl App {
    fn frame(&mut self) {
        let Some(g) = self.gfx.as_mut() else { return };
        let (w, h) = g.size();
        self.studio.scale = g.scale();
        // Hover is decided against the frame as last drawn, then eased; this frame is built from
        // the eased values. Only when the pointer moved or the controls changed, so a still
        // pointer costs nothing.
        if (self.moved || self.controls != self.studio.actions.len())
            && let Some((world, _)) = &self.last
        {
            let at = self.inside.then_some(self.cursor);
            let on = self.studio.hover(world, at, w, h);
            g.window.set_cursor(if self.studio.on_text || self.studio.selecting() {
                CursorIcon::Text
            } else if on {
                CursorIcon::Pointer
            } else {
                CursorIcon::Default
            });
            self.moved = false;
            self.controls = self.studio.actions.len();
        }
        self.studio.update();
        self.studio.set_play_screen(w as f32, h as f32);
        // The studio's window is the playing game's host.
        for request in self.studio.play_host(crate::window::host_state(Some(&g.window))) {
            if let velay_core::HostRequest::Fullscreen(on) = request {
                self.game_fullscreen = on;
            }
            crate::window::answer(request, Some(&g.window));
        }
        if self.game_fullscreen && !self.studio.playing() {
            self.game_fullscreen = false;
            crate::window::set_fullscreen(&g.window, false);
        }
        let (world, view) = self.studio.frame_world(w, h);
        let drawn = g.draw(&world, &view);
        // Hidden counts: the frame was ready, and nobody was kept waiting for it.
        if !matches!(drawn, crate::window::Drawn::Retry) {
            self.studio.frame_shown();
        }
        self.pacer.drawn(drawn, Instant::now());
        self.last = Some((world, view));
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            match Gfx::new(el, "Velay Studio", Some(&self.studio.root)) {
                Ok(g) => {
                    // macOS Dictation (and other input methods) type into the studio through IME.
                    g.window.set_ime_allowed(true);
                    g.keep_usable();
                    self.gfx = Some(g);
                    self.menu = crate::menu::AppMenu::for_game();
                }
                Err(e) => {
                    self.error = Some(e);
                    el.exit();
                }
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(g) = self.gfx.as_mut() {
                    g.resize(size);
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            // Back to the hub to open another project alongside this one; works while playing too.
            WindowEvent::KeyboardInput { event, .. }
                if crate::window::is_hub_shortcut(self.mods, event.physical_key) =>
            {
                if event.state == ElementState::Pressed && !event.repeat {
                    crate::window::show_hub();
                }
            }
            // While the game runs the keyboard is the player's; Escape is the way back.
            WindowEvent::KeyboardInput { event, .. } if self.studio.playing() => {
                let down = event.state == ElementState::Pressed;
                if down && event.logical_key == Key::Named(NamedKey::Escape) {
                    self.studio.toggle_play();
                } else if let (winit::keyboard::PhysicalKey::Code(code), Some(p)) =
                    (event.physical_key, &mut self.studio.play)
                {
                    if down {
                        p.keys.insert(code);
                        if let Some(t) = &event.text {
                            p.typed.push_str(t);
                        }
                    } else {
                        p.keys.remove(&code);
                    }
                }
            }
            WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                self.studio.let_go();
                self.studio.play_pointer(self.cursor, Some(false));
            }
            // Pictures dropped on the window go where pasted ones do.
            WindowEvent::DroppedFile(file) if !self.studio.playing() => {
                let picture = Picture::from_file(&self.studio.root, &file);
                self.studio.attach(picture);
            }
            WindowEvent::Ime(Ime::Commit(text)) => self.studio.type_text(&text),
            // On the Model sheet the keys choose: arrows change it, Return or Escape closes it.
            WindowEvent::KeyboardInput { event, .. }
                if self.studio.mind_open && event.state == ElementState::Pressed =>
            {
                match &event.logical_key {
                    Key::Named(NamedKey::Enter | NamedKey::Escape) => self.studio.toggle_mind(),
                    Key::Named(NamedKey::ArrowLeft) => self.studio.step_mind(-1, 0),
                    Key::Named(NamedKey::ArrowRight) => self.studio.step_mind(1, 0),
                    Key::Named(NamedKey::ArrowUp) => self.studio.step_mind(0, -1),
                    Key::Named(NamedKey::ArrowDown) => self.studio.step_mind(0, 1),
                    Key::Character(c) if shortcut(self.mods) && c == "," => self.studio.toggle_mind(),
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match &event.logical_key {
                    Key::Named(NamedKey::Enter) => self.studio.send(),
                    Key::Named(NamedKey::Backspace) => self.studio.delete(pick(self.mods), true),
                    Key::Named(NamedKey::Delete) => self.studio.delete(pick(self.mods), false),
                    // The caret, wherever the bar is up. Shift selects on the way.
                    Key::Named(key @ (NamedKey::ArrowLeft | NamedKey::ArrowRight)) if !self.studio.listen => {
                        self.studio.step(pick(self.mods), *key == NamedKey::ArrowLeft, self.mods.shift_key());
                    }
                    Key::Named(key @ (NamedKey::Home | NamedKey::End)) if !self.studio.listen => {
                        self.studio.step(Pick::Line, *key == NamedKey::Home, self.mods.shift_key());
                    }
                    Key::Named(key @ (NamedKey::ArrowUp | NamedKey::ArrowDown)) if !self.studio.listen => {
                        self.studio.step_line(*key == NamedKey::ArrowUp, self.mods.shift_key());
                    }
                    // Escape steps back: out of hands-free first.
                    Key::Named(NamedKey::Escape) if self.studio.listen && self.studio.timelapse.is_none() => {
                        self.studio.set_listen(false);
                    }
                    Key::Named(NamedKey::Escape) => {
                        if self.studio.timelapse.take().is_none() && self.studio.input.is_empty() {
                            self.studio.pointing = None;
                            self.studio.pictures.clear();
                        }
                        self.studio.input.clear();
                    }
                    Key::Named(NamedKey::Tab) if self.mods.shift_key() => self.studio.toggle_mode(),
                    Key::Named(NamedKey::Tab) => self.studio.toggle_history(),
                    Key::Character(c) if shortcut(self.mods) => match c.to_lowercase().as_str() {
                        "a" => self.studio.select_all(),
                        // Tuck the text bar away, or bring it back.
                        "\\" => self.studio.toggle_tuck(),
                        // Close: back to the hub, when the studio was opened from it.
                        "w" => el.exit(),
                        "," => self.studio.toggle_mind(),
                        "v" => {
                            if let Err(e) = self.studio.paste_clipboard() {
                                log::warn!("paste: {e:#}");
                            }
                        }
                        "c" | "x" if self.studio.input.has_selection() => {
                            let text = self.studio.input.selected_text().to_string();
                            match clipboard().and_then(|mut cb| Ok(cb.set_text(text)?)) {
                                Ok(()) if c.eq_ignore_ascii_case("x") => self.studio.delete(Pick::Char, true),
                                Ok(()) => {}
                                Err(e) => log::warn!("copy: {e:#}"),
                            }
                        }
                        _ => {}
                    },
                    _ => {
                        if !self.mods.super_key()
                            && !self.mods.control_key()
                            && let Some(t) = &event.text
                        {
                            self.studio.type_text(t);
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x as f32, position.y as f32);
                (self.inside, self.moved) = (true, true);
                self.studio.drag_text(self.cursor);
                self.studio.play_pointer(self.cursor, None);
            }
            WindowEvent::CursorLeft { .. } => (self.inside, self.moved) = (false, true),
            // While the game runs, the wheel and the trackpad are the player's.
            WindowEvent::MouseWheel { delta, .. } => {
                let (by, fingers) = crate::window::wheel(delta);
                self.studio.play_scroll(self.cursor, by, fingers, 0.0);
                // The steps move under a still pointer, so what it's on is worked out again.
                self.moved |= self.studio.scroll_history(self.cursor, by[1]);
            }
            WindowEvent::PinchGesture { delta, .. } => {
                self.studio.play_scroll(self.cursor, [0.0; 2], true, delta as f32);
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if let (Some(g), Some((world, view))) = (&self.gfx, &self.last) {
                    let (w, h) = g.size();
                    let (world, view) = (world.clone(), *view);
                    if !self.studio.click(&world, &view, self.cursor.0, self.cursor.1, w, h) {
                        self.studio.play_pointer(self.cursor, Some(true));
                    } else if self.studio.on_text {
                        // Clicks count as one after another while they're quick and in one place.
                        let near = 4.0 * self.studio.scale;
                        let clicks = match self.pressed {
                            Some((at, (x, y), n))
                                if at.elapsed().as_secs_f32() < 0.5
                                    && (x - self.cursor.0).abs() < near
                                    && (y - self.cursor.1).abs() < near =>
                            {
                                n + 1
                            }
                            _ => 1,
                        };
                        self.pressed = Some((Instant::now(), self.cursor, clicks));
                        self.studio.press_text(self.cursor, clicks, self.mods.shift_key());
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(crate::menu::MenuCommand::NewWindow) = self.menu.as_ref().and_then(|m| m.poll()) {
            crate::window::show_hub();
        }
        if let Some(g) = &self.gfx {
            self.pacer.schedule(el, &g.window);
        }
    }
}

/// How `velay studio --capture` draws one frame headless (for docs and checks).
pub struct Capture {
    pub out: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Pixels per point, as on the display being pictured (2 for Retina).
    pub scale: f32,
    pub sphere: Sphere,
    pub mode: Mode,
    pub history: bool,
    /// How far down the history is scrolled, in points.
    pub scroll: f32,
    /// Where the pointer rests, in points: what's under it is lit.
    pub pointer: Option<(f32, f32)>,
    pub say: Option<String>,
    pub typed: Option<String>,
    /// A question to show, as `question|choice|choice`.
    pub ask: Option<String>,
    /// Show the setup sheet with both rows, as on a first open.
    pub setup: bool,
    /// Draw hands-free: the microphone on.
    pub voice: bool,
    /// Draw with spoken replies on.
    pub speak: bool,
    /// Draw the bar this far through folding into hands-free (0..1), or back out of it.
    pub fold: Option<f32>,
    /// Show the Model sheet.
    pub mind: bool,
    /// Draw the typed text selected (⌘A).
    pub selected: bool,
    /// Image files to show attached to the words in the bar.
    pub pictures: Vec<PathBuf>,
    /// Draw the game's code as still to come, with the world's picture standing in for it:
    /// `loading` (a kept library), `building` (the compiler), `failed` (it doesn't build) or
    /// `updated` (Velay was rebuilt while the studio was open).
    pub code: Option<String>,
}

/// `velay studio [DIR]`: opens the studio on a project (or draws one frame with `capture`).
pub fn run(root: &Path, game: Game, capture: Option<Capture>) -> Result<()> {
    let mut studio = Studio::open(root, game)?;
    if let Some(c) = capture {
        studio.scale = c.scale;
        studio.mode = c.mode;
        studio.engine.call("ui.status", json!({"state": c.sphere, "speech": false}))?;
        if let Some(s) = &c.say {
            studio.engine.call("ui.say", json!({"text": s}))?;
        }
        if let Some(t) = &c.typed {
            // Typed, so the caret is in the bar.
            (studio.input, studio.focused) = (t.as_str().into(), true);
        }
        (studio.listen, studio.speak) = (c.voice, c.speak);

        studio.mind_open = c.mind;
        for f in &c.pictures {
            studio.attach(Ok(Picture::from_file(&studio.root, f)?));
        }
        if c.selected {
            studio.input.select_all();
        }
        if c.setup {
            studio.setup = Some(vec![Need::Microphone, Need::OwnAgent]);
        }
        if let Some(a) = &c.ask {
            let mut parts = a.split('|');
            let question = parts.next().unwrap_or_default();
            studio.engine.call("ui.ask", json!({"question": question, "choices": parts.collect::<Vec<_>>()}))?;
        }
        studio.history_open = c.history;
        match c.code.as_deref() {
            None => studio.load_code(true),
            Some(state) => {
                *studio.code.lock().unwrap_or_else(|e| e.into_inner()) = CodeLoad {
                    waiting: true,
                    loading: matches!(state, "loading" | "building"),
                    building: state == "building",
                    trouble: match state {
                        "failed" => Some(Trouble::Broken),
                        "updated" => Some(Trouble::EngineChanged),
                        _ => None,
                    },
                }
            }
        }
        studio.update();
        // A still frame shows what was said once it has arrived, not partway up from the sphere.
        if let Some((_, at)) = &mut studio.subtitle {
            *at = at.checked_sub(std::time::Duration::from_secs(1)).unwrap_or(*at);
        }
        studio.engine.call("ui.status", json!({"state": c.sphere}))?;
        // A still frame shows the state as it settles, not the instant it began.
        studio.turn = if matches!(c.sphere, Sphere::Thinking) { 0.9 } else { 0.0 };
        let gpu = velay_render::Gpu::headless()?;
        if let Some(f) = c.fold {
            // Set last, so the time the capture takes doesn't carry the fold further along.
            let back = std::time::Duration::from_secs_f32(f.clamp(0.0, 0.999) * crate::look::PANEL);
            studio.hands_at = Instant::now().checked_sub(back);
        }
        // The caret is caught as it shows, not between blinks.
        studio.caret_at = Instant::now();
        studio.history_scroll = c.scroll;
        if let Some((x, y)) = c.pointer {
            let (world, _) = studio.frame_world(c.width, c.height);
            studio.hover(&world, Some((x * c.scale, y * c.scale)), c.width, c.height);
            studio.touch.ease(studio.hot.as_slice(), 1.0);
        }
        let img = studio.capture_frame(&gpu, c.width, c.height)?;
        img.save(&c.out).with_context(|| format!("writing {}", c.out.display()))?;
        println!("wrote {}", c.out.display());
        return Ok(());
    }
    studio.load_code(false);
    studio.begin_setup();
    studio.listen();
    let event_loop = EventLoop::new()?;
    let mut app = App {
        studio,
        gfx: None,
        menu: None,
        pacer: FramePacer::new(Instant::now()),
        cursor: (0.0, 0.0),
        inside: false,
        moved: false,
        controls: 0,
        mods: ModifiersState::empty(),
        pressed: None,
        last: None,
        error: None,
        game_fullscreen: false,
    };
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_game_built_by_its_code_alone_can_be_played() {
        // Everything on screen comes from the game's first step; the trunk holds nothing.
        fn schedule() -> velay_core::Schedule {
            let mut s = velay_core::Schedule::new();
            s.add("board", |w: &mut World| {
                if w.view::<MeshRenderer>().is_empty() {
                    let e = w.spawn();
                    w.insert(e, MeshRenderer::default());
                }
            });
            s
        }
        const GAME: Game = Game { name: "code_only", setup: |_| {}, schedule };
        let root = std::env::temp_dir().join(format!("velay_studio_code_only_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        Project::create(&root, "code only").unwrap();
        let mut studio = Studio::open(&root, GAME).unwrap();
        assert!(!shows_something(&studio.engine.trunk().world));
        studio.update();
        let st = studio.overlay_state();
        assert!(st.has_game, "the preview shows the board, so Play is offered");
        assert!(!st.greeting);
        drop(studio);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_picture_drawn_by_another_build_is_redrawn() {
        let root = std::env::temp_dir().join(format!("velay_studio_picture_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".velay")).unwrap();
        let studio = this_build();
        assert!(!studio.starts_with(' ') && !studio.ends_with(" 0"), "the build names its executable and its time");
        let code = Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000));
        let build = picture_stamp(&studio, code);
        assert!(!picture_is_current(&root, &build), "no picture yet");
        // A picture from before builds were stamped: the stock engine's empty world, say.
        std::fs::write(root.join(".velay/picture.png"), b"png").unwrap();
        assert!(!picture_is_current(&root, &build));
        std::fs::write(root.join(PICTURE_BUILD), &build).unwrap();
        assert!(picture_is_current(&root, &build), "drawn by this build: kept, no capture");
        assert!(
            !picture_is_current(&root, &picture_stamp("/elsewhere/velay 1", code)),
            "another binary, or a rebuild, redraws it"
        );
        let edited = Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(2_000));
        assert!(!picture_is_current(&root, &picture_stamp(&studio, edited)), "the game's code changed: redrawn");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn credits_are_never_a_silent_default_and_a_missing_agent_is_a_question() {
        use AgentPath::{Own, Velay};
        // Their own agent is found, not yet offered: the first use is asked for.
        let Start::Ask { paths, choices, .. } = choose_agent(&Own, true, false, None) else { panic!("should ask") };
        assert_eq!((paths, choices[1].as_str()), ([Some(Own), None], "Not now"));
        // Credits are ready too: they pick, and credits are never the silent default.
        for wanted in [&Own, &Velay] {
            let Start::Ask { paths, choices, .. } = choose_agent(wanted, true, true, None) else {
                panic!("should ask")
            };
            assert_eq!((paths, choices[0].as_str()), ([Some(Own), Some(Velay)], "My own plan"));
        }
        let Start::Ask { paths, .. } = choose_agent(&Own, false, true, None) else { panic!("should ask") };
        assert_eq!(paths[0], Some(Velay));
        assert_eq!(choose_agent(&Velay, false, true, None), Start::Use(Velay));
        // A choice already made stands, unless it can no longer work.
        assert_eq!(choose_agent(&Own, true, true, Some(Velay)), Start::Use(Velay));
        assert_eq!(choose_agent(&Velay, true, true, Some(Own)), Start::Use(Own));
        assert!(matches!(choose_agent(&Own, false, true, Some(Own)), Start::Ask { .. }));
        // Nothing at all: say what to do.
        assert!(
            matches!(choose_agent(&Own, false, false, None), Start::Blocked(m) if m.contains("no need to restart"))
        );
        // Allowed before: no second question, here or in a new world.
        assert_eq!(choose_agent(&Velay, true, false, Some(Own)), Start::Use(Own));
        assert!(matches!(choose_agent(&Velay, true, false, None), Start::Ask { .. }));
    }

    #[test]
    fn a_step_is_named_by_what_changed_and_dated_as_a_person_would() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-03-02T01:00:00-05:00").unwrap();
        let when = |at: &str| when(at, now);
        let said = |day: &str, time: &str| (day.to_string(), time.to_string());
        // Days are the person's own, not UTC's.
        assert_eq!(when("2026-03-02T05:30:00Z"), said("Today", "12:30 AM"));
        assert_eq!(when("2026-03-02T04:30:00Z"), said("Yesterday", "11:30 PM"));
        assert_eq!(when("2026-02-11T18:00:00Z").0, "Feb 11");
        assert_eq!(when("2025-02-11T18:00:00Z").0, "Feb 11, 2025");
        let pasted = "Here is the plan. ".repeat(50);
        assert_eq!(step_title(&pasted, "The tower is **twice** as tall. It leans, a…"), "The tower is twice as tall");
        assert_eq!(step_title("a tower", "Done. The tower stands."), "Done. The tower stands");
        assert_eq!(step_title("a tower", "Done."), "a tower");
        assert_eq!(step_title("a tower", "It's up and it has a do…"), "It's up and it has a do…");
    }

    #[test]
    fn spoken_answers_pick_the_option() {
        let q = overlay::Question {
            id: 1,
            text: "Which tower?".into(),
            choices: vec![],
            variants: vec![("Short".into(), None), ("Tall".into(), None)],
        };
        assert_eq!(match_answer("left", &q), Some(0));
        assert_eq!(match_answer("The tall one.", &q), Some(1));
        assert_eq!(match_answer("right", &q), Some(1));
        assert_eq!(match_answer("make it red", &q), None);
        let c = overlay::Question {
            id: 2,
            text: "?".into(),
            choices: vec!["Stone".into(), "Wood".into(), "Glass".into()],
            variants: vec![],
        };
        assert_eq!(match_answer("glass", &c), Some(2));
        assert_eq!(match_answer("second", &c), Some(1));
        assert_eq!(match_answer("third", &c), Some(2));
    }
}
