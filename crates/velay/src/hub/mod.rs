//! `velay hub`: your worlds, as pictures. Pressing one opens it in the studio.
//!
//! The hub is a mosaic: each world is its picture (4:5, edge to edge with the next, square like a photograph), and the first
//! tile makes a new one. There are no buttons on the pictures: the studio holds playing and
//! building, so a world needs only one way in. Pointing at a picture brings up its name and
//! "Open" on a plate. The page's ground takes its colour from the chosen world, and where the
//! mosaic runs off the window it melts into blur instead of ending in a hard cut. Pictures come
//! from [`pictures`], which makes sure every world has one.
//!
//! The hub is itself a Velay world: screen-space `UiPanel` / `UiText` / `UiImage` entities drawn by
//! the normal renderer, rebuilt every frame from the hub's state (it is a few dozen entities).
//! Projects come from folders saved in `$VELAY_HOME/hub.json` (scanned two levels deep) and from
//! the projects most recently opened with `velay play`, `view`, `studio` or `new`. A world opens
//! in the studio as a child process, on this engine's own binary: the window is up at once, and
//! a game with code of its own has it loaded into the studio while its last picture stands in
//! (`velay studio` keeps the built library, so an unchanged game isn't built again). Only a
//! project whose code can't be loaded that way (its own binary, a `Cargo.toml` with
//! `src/main.rs`, and no game crate the engine can build) still runs through `cargo run`, which
//! shows nothing until the binary is built.
//!
//! Each world is one window. It opens in the hub's place, the hub hides once its first frame is
//! on screen (until then the tile says it's opening, which may be a build), and the hub comes
//! back when the last one closes. ⌘⇧N in any game or studio window brings the hub back to open
//! another world alongside, as many as the machine can carry; closing the hub then only hides it
//! again.

pub mod pictures;

pub use pictures::PICTURE;

use crate::look::{
    BODY, BUTTON, Button, CAPTION, CONTROL, DISPLAY, GAP_TILE, GROUND, LARGE, NAME, NIGHT, PAGE, PANEL, PEARL, R_SHEET,
    R_TILE, Rgba, SINK, SMALL, TEXT, Theme, Touch, VOICE, alpha, button, ease_out, hex, mix, rest_shadow, shadow,
    spawn_ui,
};
use crate::window::{FramePacer, Gfx, HUB_FRAME, HUB_READY, HUB_SHOW};
use anyhow::{Context, Result};
use pictures::Picture;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use velay_core::{Game, UiAlign, UiAnchor, UiImage, UiPanel, UiText, World};
use velay_render::View;
use velay_server::Project;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorIcon, WindowId};

/// How many recently opened projects the hub remembers.
const RECENT_MAX: usize = 24;

/// `$VELAY_HOME/hub.json`: where the hub looks for projects.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HubConfig {
    /// Folders scanned for projects (a project folder itself, or a folder of projects).
    pub folders: Vec<PathBuf>,
    /// Recently opened project roots, most recent first.
    pub recent: Vec<PathBuf>,
    /// Worlds taken off the hub. Their files are untouched, and opening one again (from a
    /// terminal, say) brings it back.
    pub hidden: Vec<PathBuf>,
}

impl HubConfig {
    fn path() -> PathBuf {
        velay_platform::velay_home().join("hub.json")
    }

    /// The saved config, or an empty one if there is none (or it can't be read).
    pub fn load() -> HubConfig {
        std::fs::read_to_string(Self::path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    /// Writes the config to `$VELAY_HOME/hub.json`.
    pub fn save(&self) -> Result<()> {
        let path = Self::path();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", path.display()))
    }

    /// Adds `dir` to the scanned folders (once).
    pub fn add_folder(&mut self, dir: &Path) {
        let dir = absolute(dir);
        if !self.folders.contains(&dir) {
            self.folders.push(dir);
        }
    }

    /// Import: adds `dir` to the scanned folders and brings back any world in it that was taken
    /// off the hub. Choosing a folder means "show me its worlds", so a world taken off and then
    /// imported again appears even when its folder was already being scanned.
    pub fn import(&mut self, dir: &Path) {
        let dir = absolute(dir);
        self.hidden.retain(|h| !h.starts_with(&dir));
        self.add_folder(&dir);
    }

    /// Moves `root` to the front of the recent list (and back onto the hub, if it was taken off).
    pub fn touch_recent(&mut self, root: &Path) {
        let root = absolute(root);
        self.hidden.retain(|h| h != &root);
        self.recent.retain(|r| r != &root);
        self.recent.insert(0, root);
        self.recent.truncate(RECENT_MAX);
    }

    /// Takes `root` off the hub, leaving its files alone. Returns where it stood in the recent
    /// list, so [`HubConfig::unhide`] can put it back exactly.
    pub fn hide(&mut self, root: &Path) -> Option<usize> {
        let root = absolute(root);
        let at = self.recent.iter().position(|r| r == &root);
        self.recent.retain(|r| r != &root);
        if !self.hidden.contains(&root) {
            self.hidden.push(root);
        }
        at
    }

    /// Puts a world taken off the hub back, at its old place among the recent ones.
    pub fn unhide(&mut self, root: &Path, recent_at: Option<usize>) {
        let root = absolute(root);
        self.hidden.retain(|h| h != &root);
        if let Some(at) = recent_at
            && !self.recent.contains(&root)
        {
            self.recent.insert(at.min(self.recent.len()), root);
        }
    }
}

/// Moves `path` to the Trash, as Finder does (so Put Back works).
#[cfg(target_os = "macos")]
pub fn move_to_trash(path: &Path) -> Result<()> {
    use objc2_foundation::{NSFileManager, NSString, NSURL};
    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
    NSFileManager::defaultManager()
        .trashItemAtURL_resultingItemURL_error(&url, None)
        .map_err(|e| anyhow::anyhow!("{}", e.localizedDescription()))
}

/// Moves `path` to the Trash. Only macOS has one the hub can use; elsewhere the sheet doesn't
/// offer it.
#[cfg(not(target_os = "macos"))]
pub fn move_to_trash(path: &Path) -> Result<()> {
    anyhow::bail!("no Trash to move {} to on this system", path.display())
}

/// Renames the world at `root`: its `velay.json` `name`, everything else in the file kept.
pub fn rename_world(root: &Path, name: &str) -> Result<()> {
    let path = root.join("velay.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut cfg: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
    cfg["name"] = name.into();
    std::fs::write(&path, serde_json::to_string_pretty(&cfg)? + "\n")
        .with_context(|| format!("writing {}", path.display()))
}

/// Whether `root` is under a temporary folder (`/tmp`, `/private/tmp`, or the system's own).
fn is_scratch(root: &Path) -> bool {
    let root = absolute(root);
    let tmp = std::env::temp_dir();
    let tmp = tmp.canonicalize().unwrap_or(tmp);
    root.starts_with(&tmp) || root.starts_with("/tmp") || root.starts_with("/private/tmp")
}

/// Records `root` as recently opened, so the hub lists it. Best effort: a failure only logs.
pub fn remember(root: &Path) {
    // A project in the system's temporary folder is an agent's or a test's scratch work, not
    // something the person made: it would only clutter their hub (and vanish at the next restart).
    if is_scratch(root) {
        return;
    }
    let mut cfg = HubConfig::load();
    cfg.touch_recent(root);
    if let Err(e) = cfg.save() {
        log::debug!("could not record recent project: {e:#}");
    }
}

fn absolute(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()))
}

/// One project the hub can open.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub root: PathBuf,
    /// `velay.json` `name`.
    pub name: String,
    /// Its picture, once made ([`pictures`]).
    pub picture: Option<Picture>,
    /// The project's own game binary (its `Cargo.toml`), run in place of the stock engine.
    /// `None` when the studio can load the game's code itself ([`hot_loads`]): that opens at
    /// once, where `cargo run` shows nothing until it has built and linked the binary.
    pub manifest: Option<PathBuf>,
}

impl Entry {
    fn read(root: &Path) -> Option<Entry> {
        let project = Project::open(root).ok()?;
        Some(Entry {
            root: root.to_path_buf(),
            picture: pictures::cached(root),
            manifest: if hot_loads(&project) { None } else { own_binary(root).or_else(|| own_binary(root.parent()?)) },
            name: project.config.name,
        })
    }

    /// The command that opens this project in the studio, where it's both built and played.
    pub fn command(&self) -> Result<Command> {
        let mut cmd = match &self.manifest {
            Some(manifest) => {
                let cargo = cargo();
                let mut c = Command::new(&cargo);
                // Cargo finds rustc and its friends beside itself; a hub opened from Finder has
                // only the system PATH, so put cargo's folder first.
                if let Some(dir) = Path::new(&cargo).parent().filter(|d| !d.as_os_str().is_empty()) {
                    let path = std::env::var_os("PATH").unwrap_or_default();
                    let dirs = std::iter::once(dir.to_path_buf()).chain(std::env::split_paths(&path));
                    if let Ok(joined) = std::env::join_paths(dirs) {
                        c.env("PATH", joined);
                    }
                }
                c.args(["run", "--quiet", "--manifest-path"]).arg(manifest);
                // The game's own binary is the studio the person gets, so it's built with what
                // this hub was: without the voice feature it would speak in the system's voice
                // instead of Velay's, and couldn't listen.
                if cfg!(feature = "voice") {
                    c.args(["--features", "velay/voice"]);
                }
                c.arg("--");
                c
            }
            None => Command::new(std::env::current_exe().context("finding the velay binary")?),
        };
        cmd.arg("studio").arg("--project").arg(&self.root).current_dir(&self.root);
        Ok(cmd)
    }
}

/// Whether the studio, on this engine's binary, can build and load the project's game code
/// while it runs: the project has a game crate (`velay.json` `game_crate`, or `game/`) that is a
/// library, and this is a development build of the engine on a system that can load one.
fn hot_loads(project: &Project) -> bool {
    let code = project.game_crate_dir();
    cfg!(unix)
        && code.join("Cargo.toml").is_file()
        && code.join("src/lib.rs").is_file()
        && velay_server::engine_target_dir().is_some()
}

/// The `Cargo.toml` of a crate at `dir` that builds a binary (`src/main.rs` or a `[[bin]]`).
/// [`Entry::read`] checks the project folder and then its parent, because a game's crate often
/// keeps its world in a subfolder (`Cargo.toml` and `src/` at the root, `velay.json` in
/// `project/`); opened on the stock engine, such a world has none of the game's systems.
fn own_binary(dir: &Path) -> Option<PathBuf> {
    let manifest = dir.join("Cargo.toml");
    let builds_binary = manifest.is_file()
        && (dir.join("src/main.rs").is_file()
            || std::fs::read_to_string(&manifest).is_ok_and(|m| m.contains("[[bin]]")));
    builds_binary.then_some(manifest)
}

/// `$CARGO`, else `cargo` on the PATH, else rustup's `~/.cargo/bin/cargo` (a hub started from a
/// launcher or a bare shell often has no cargo on its PATH).
fn cargo() -> std::ffi::OsString {
    if let Some(c) = std::env::var_os("CARGO") {
        return c;
    }
    let on_path = std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join("cargo").is_file() || d.join("cargo.exe").is_file()));
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
    match home.map(|h| h.join(".cargo/bin/cargo")).filter(|c| !on_path && c.is_file()) {
        Some(c) => c.into_os_string(),
        None => "cargo".into(),
    }
}

/// Every project the hub knows: recent ones first (most recent first), then the rest found in
/// the folders, by name. Projects that no longer exist, and ones taken off the hub, are left out.
pub fn discover(cfg: &HubConfig) -> Vec<Entry> {
    let mut roots: Vec<PathBuf> = cfg.recent.iter().filter(|r| r.join("velay.json").is_file()).cloned().collect();
    let mut found = Vec::new();
    for folder in &cfg.folders {
        scan(folder, 2, &mut found);
    }
    found.sort();
    roots.extend(found);
    let mut seen: std::collections::BTreeSet<PathBuf> = cfg.hidden.iter().cloned().collect();
    let mut entries: Vec<Entry> =
        roots.iter().map(|r| absolute(r)).filter(|r| seen.insert(r.clone())).filter_map(|r| Entry::read(&r)).collect();
    // Recent ones keep their order; the folder finds after them sort by name.
    let recent = cfg.recent.iter().filter(|r| r.join("velay.json").is_file() && !cfg.hidden.contains(r)).count();
    let recent = recent.min(entries.len());
    entries[recent..].sort_by_key(|e| e.name.to_lowercase());
    entries
}

fn scan(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    if dir.join("velay.json").is_file() {
        out.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut subdirs: Vec<PathBuf> = read.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    subdirs.sort();
    for sub in subdirs {
        let name = sub.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if name.starts_with('.') || matches!(name.as_str(), "target" | "node_modules") {
            continue;
        }
        scan(&sub, depth - 1, out);
    }
}

/// Something the pointer can press.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    /// Open project `.0` in the studio.
    Open(usize),
    /// Import: ask for a project folder, or a folder of projects (the system folder picker).
    AddFolder,
    /// Make a new, empty world and open it in the studio.
    NewWorld,
    /// Start the newer app on disk and close this one.
    Restart,
    /// On the sheet after a world is taken off the hub: put it back.
    UndoRemove,
    /// On that sheet: move the world's folder to the Trash too.
    Trash,
    /// On that sheet: leave the files where they are, and close the sheet.
    KeepFiles,
}

/// Something that lights up under the pointer. Each eases in and out on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Hot {
    /// A tile of the mosaic: 0 is New world, then the worlds in order ([`world_of`]).
    Tile(usize),
    AddFolder,
    Restart,
    /// A button on the sheet after a removal.
    Sheet(Action),
}

/// The world on mosaic tile `tile`, or `None` for the New world tile.
pub fn world_of(tile: usize) -> Option<usize> {
    tile.checked_sub(1)
}

/// The mosaic tile that shows world `index`.
pub fn tile_of(index: usize) -> usize {
    index + 1
}

/// A spot on screen (UI units, top-left origin), what lights up there and what a click does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub rect: [f32; 4],
    pub hot: Hot,
    pub action: Option<Action>,
}

impl Hit {
    fn contains(&self, (x, y): (f32, f32)) -> bool {
        let r = self.rect;
        x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]
    }
}

/// What a tile says about its world.
#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    /// Started; its window isn't up yet (a project with its own binary builds first).
    Opening,
    /// Open in its own window.
    Open,
    /// The last run failed; the message says how.
    Failed(String),
}

// ----- Look -----
//
// The hub draws from Velay's one look (`crate::look`): one title in Velay's light voice, and
// worlds as pictures, edge to edge as one mosaic. Nothing on a picture until the pointer is on it;
// then the picture comes a little toward you with a gold rim (the person's attention), and a
// night plate under it names the world and says "Open". The ground is the chosen world's own
// colour, blurred, and the mosaic softens where the window cuts it.
//
// Speed rides on that stillness: hover answers in 0.12 s, a press sinks on the frame it lands,
// and the keyboard runs the whole hub (arrows choose, Return opens).

/// The narrowest a picture gets before the mosaic drops a column: four across a 16:9 window.
const TILE_MIN: f32 = 260.0;
/// Where the mosaic starts, under the title.
const GRID_TOP: f32 = 100.0;
/// The Import button's width, in the header.
const IMPORT_W: f32 = 88.0;
/// The Restart to update button's width, in the header.
const RESTART_W: f32 = 172.0;
/// How much a lit picture grows toward the viewer.
const LEAN: f32 = 0.035;
/// The foot of a picture under the pointer, where its name and Open sit: tall enough for the
/// Open capsule with room around it.
const PLATE_H: f32 = 56.0;
/// How much of a picture the shade under its name covers, from the foot up: dark at the foot,
/// fading to nothing as it rises, so the words read and the picture still shows above them.
const SHADE: f32 = 0.45;
/// The Open capsule's height. Smaller than a button's 32: it isn't pressed on its own (the whole
/// picture is), it only says what pressing the picture does, so it stays quiet beside the name.
const OPEN_H: f32 = 28.0;

/// The page's ground: the chosen world's soft picture, cross-fading over [`PANEL`] when the
/// choice moves to another world.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ground {
    /// The picture fading out.
    pub from: Option<PathBuf>,
    /// The picture fading in (or shown, once `t` is 1).
    pub to: Option<PathBuf>,
    /// How far the fade has come, 0..1.
    pub t: f32,
}

impl Ground {
    /// Moves the ground to `soft`, fading from where it is now.
    pub fn choose(&mut self, soft: Option<PathBuf>) {
        if soft.is_some() && soft != self.to {
            self.from = self.to.take();
            self.to = soft;
            self.t = if self.from.is_some() { 0.0 } else { 1.0 };
        }
    }

    /// Advances the fade by `dt` seconds. Returns whether it's still moving.
    pub fn ease(&mut self, dt: f32) -> bool {
        if self.t < 1.0 {
            self.t = (self.t + dt / PANEL).min(1.0);
            if self.t >= 1.0 {
                self.from = None;
            }
        }
        self.t < 1.0
    }
}

/// Everything the hub draws from.
#[derive(Clone)]
pub struct HubState {
    pub entries: Vec<Entry>,
    pub status: Vec<Option<Status>>,
    /// How lit and how pressed each hot spot is, eased.
    pub touch: Touch<Hot>,
    pub scroll: f32,
    pub theme: Theme,
    pub ground: Ground,
    /// Whether the system folder picker is available (the Import button).
    pub can_add_folder: bool,
    /// The app on disk is newer than the one running: offer to restart into it.
    pub update_ready: bool,
    /// The shade laid under a picture's name: a picture of a gradient, since panels are flat.
    pub shade: Option<PathBuf>,
    /// A world being renamed: its index and the name typed so far.
    pub renaming: Option<(usize, String)>,
    /// The world just taken off the hub, while the sheet asks what to do with its files.
    pub removed: Option<Removed>,
    /// Whether this system can move a folder to the Trash (macOS).
    pub can_trash: bool,
}

/// A world taken off the hub, as the sheet after it names it.
#[derive(Clone, Debug, PartialEq)]
pub struct Removed {
    pub name: String,
    pub root: PathBuf,
}

impl HubState {
    fn glow(&self, h: Hot) -> f32 {
        self.touch.glow(h)
    }

    fn press(&self, h: Hot) -> f32 {
        self.touch.press(h)
    }

    /// Presses `h`: it sinks now and springs back as it eases.
    pub fn press_down(&mut self, h: Hot) {
        self.touch.press_down(h);
    }

    /// Eases every hot spot toward lit (if in `hot`) or unlit, and the ground's fade, over `dt`
    /// seconds. Returns whether anything is still moving.
    pub fn ease(&mut self, hot: &[Hot], dt: f32) -> bool {
        let touch = self.touch.ease(hot, dt);
        self.ground.ease(dt) || touch
    }
}

/// A frame of the hub: its world and its hot spots.
pub struct Scene {
    pub world: World,
    /// Later hits sit on top of earlier ones.
    pub hits: Vec<Hit>,
    /// How far the mosaic can scroll.
    pub max_scroll: f32,
    /// The mosaic's shape: tiles per row, and each tile's width and height.
    pub grid: Grid,
}

/// How the mosaic is laid out for a window of a given width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub cols: usize,
    pub tile: [f32; 2],
}

impl Grid {
    /// The mosaic for a window `screen_w` points wide: as many columns as fit [`TILE_MIN`] (at
    /// least two), so a wider window shows more pictures rather than bigger ones. Each picture fills its share of the width, 4:5.
    pub fn for_width(screen_w: f32) -> Grid {
        let cols = (((screen_w - 2.0 * PAGE + GAP_TILE) / (TILE_MIN + GAP_TILE)).floor() as usize).max(2);
        let w = (screen_w - 2.0 * PAGE - GAP_TILE * (cols as f32 - 1.0)) / cols as f32;
        Grid { cols, tile: [w, w * 5.0 / 4.0] }
    }

    /// Where tile `k` sits in the unscrolled mosaic: its left and top edges.
    pub fn at(&self, k: usize) -> [f32; 2] {
        let (col, row) = (k % self.cols, k / self.cols);
        [PAGE + col as f32 * (self.tile[0] + GAP_TILE), GRID_TOP + row as f32 * (self.tile[1] + GAP_TILE)]
    }
}

/// How soft a tile is, 0..1, from where it sits (its top `y`, height `h`, in a window `screen_h`
/// tall): 0 while
/// it's all in view, rising with the share of it the window has cut (past the top or the foot),
/// and 1 only when none of it is left. It rises fast at first, so the mosaic's
/// edge is plainly a dream and never a near-miss. A tile in full view is never softened, so
/// nothing being chosen among is blurred.
pub fn softness(y: f32, h: f32, screen_h: f32) -> f32 {
    let under = -y / h;
    let past = (y + h - screen_h) / h;
    under.max(past).clamp(0.0, 1.0).sqrt()
}

impl Scene {
    /// What's under `p`: everything lit there, and what a click does (the topmost action).
    pub fn at(&self, p: (f32, f32)) -> (Vec<Hot>, Option<Action>) {
        let under: Vec<&Hit> = self.hits.iter().filter(|h| h.contains(p)).collect();
        (under.iter().map(|h| h.hot).collect(), under.iter().rev().find_map(|h| h.action))
    }
}

fn label(text: &str, size: f32, color: Rgba) -> UiText {
    UiText { text: text.into(), font: TEXT.into(), font_size: size, color, ..Default::default() }
}

fn top_left(x: f32, y: f32, text: UiText) -> UiText {
    UiText { align: UiAlign::Left, anchor: UiAnchor::TopLeft, offset: [x, y], ..text }
}

/// `text` cut to fit one line of `width` at `size`, with an ellipsis if it was cut.
fn one_line(text: &str, size: f32, width: f32) -> String {
    crate::look::fit(text, TEXT, size, width)
}

/// Lays out the hub for a window `screen_w`×`screen_h` points in size. The world it returns says
/// so itself (`UiSettings.ui_height`), so a unit is a point at any window size and pixel density.
pub fn build(state: &HubState, screen_w: f32, screen_h: f32) -> Scene {
    let t = &state.theme;
    let mut world = World::new();
    let screen_h = screen_h.max(1.0);
    spawn_ui(&mut world, None, velay_core::UiSettings { ui_height: screen_h, ..Default::default() });
    let mut hits = Vec::new();
    let grid = Grid::for_width(screen_w);
    let [tw, th] = grid.tile;

    // The ground: paper or graphite, coloured by the chosen world's own picture, blurred past
    // recognition. The page has no hue of its own, so the person's game supplies it.
    spawn_ui(&mut world, None, UiPanel { size: [0.0, 0.0], color: hex(t.dawn[1], 1.0), z: -100, ..Default::default() });
    let fade = ease_out(state.ground.t);
    for (picture, opacity, z) in [(&state.ground.from, 1.0 - fade, -99), (&state.ground.to, fade, -98)] {
        if let Some(p) = picture.as_ref().filter(|_| opacity > 0.0) {
            spawn_ui(
                &mut world,
                None,
                UiImage {
                    texture: p.to_string_lossy().into_owned(),
                    anchor: UiAnchor::TopLeft,
                    size: [screen_w, screen_h],
                    opacity: GROUND * opacity,
                    z,
                    ..Default::default()
                },
            );
        }
    }

    // Header: one title in Velay's voice. Everything else on the page is a picture. It scrolls
    // away with the mosaic, so no picture ever slides under words.
    spawn_ui(
        &mut world,
        None,
        top_left(
            PAGE,
            26.0 - state.scroll,
            UiText { font: VOICE.into(), z: 50, ..label("Your worlds", DISPLAY, t.ink) },
        ),
    );
    if state.can_add_folder {
        // The way in for a world made somewhere else: a project folder, or a folder of them. It
        // sits in the header and scrolls away with the title, so no picture slides under it.
        // While Restart is offered it stands to that button's left.
        let right = if state.update_ready { RESTART_W + 12.0 } else { 0.0 };
        let rect = [screen_w - PAGE - right - IMPORT_W, 30.0 - state.scroll, IMPORT_W, BUTTON];
        let lit = state.glow(Hot::AddFolder);
        button(&mut world, None, t, Button { rect, text: "Import", primary: false, lit, alone: true, z: 41 });
        hits.push(Hit { rect, hot: Hot::AddFolder, action: Some(Action::AddFolder) });
    }
    if state.update_ready {
        // A window left open keeps running the old app after an update; closing the window
        // doesn't quit it. Say so, and make switching one click.
        let rect = [screen_w - PAGE - RESTART_W, 30.0, RESTART_W, BUTTON];
        rest_shadow(&mut world, t, rect, BUTTON / 2.0, 40);
        let lit = state.glow(Hot::Restart);
        button(
            &mut world,
            None,
            t,
            Button { rect, text: "Restart to update", primary: false, lit, alone: true, z: 41 },
        );
        hits.push(Hit { rect, hot: Hot::Restart, action: Some(Action::Restart) });
    }

    let n = state.entries.len();
    let tiles = n + 1;
    let rows = tiles.div_ceil(grid.cols);
    let content_bottom = GRID_TOP + rows as f32 * (th + GAP_TILE) - GAP_TILE + PAGE;
    let max_scroll = (content_bottom - screen_h).max(0.0);

    if n == 0 && !state.can_add_folder {
        // No worlds yet, and no folder picker for Import: say how to point the hub at worlds
        // that live elsewhere.
        let hint = "Import a world:  velay hub <folder>";
        spawn_ui(&mut world, None, top_left(PAGE, GRID_TOP + th + 24.0, label(hint, CAPTION, t.text2())));
    }

    for k in 0..tiles {
        let [x, y0] = grid.at(k);
        let y = y0 - state.scroll;
        // A tile the window cuts melts into blur and into the ground, instead of ending in a
        // hard cut.
        let soft = softness(y, th, screen_h);
        if soft >= 1.0 || y > screen_h {
            continue;
        }
        let seen = 1.0 - 0.85 * soft * soft;
        // What's drawn on a tile (a sign, a letter) can't blur, so it leaves as the tile softens.
        let crisp = seen * (1.0 - soft);
        // The name being typed, if this world is being renamed: it stays chosen while it is.
        let renaming = state.renaming.as_ref().filter(|(i, _)| tile_of(*i) == k).map(|(_, draft)| draft.as_str());
        let lit = if renaming.is_some() { 1.0 } else { state.glow(Hot::Tile(k)) };
        // Hits stay where the tile rests; only the drawing sinks when pressed.
        let pressed = state.press(Hot::Tile(k));
        let grow = [tw * LEAN * lit, th * LEAN * lit];
        let drawn = [x - grow[0] / 2.0, y - grow[1] / 2.0 + SINK * pressed, tw + grow[0], th + grow[1]];
        // A lit tile stands over its neighbours.
        let z = if lit > 0.0 { 20 } else { 10 };
        if lit > 0.0 {
            shadow(&mut world, drawn, R_TILE, 0.16 * lit * t.shadow * seen, 18.0, 8.0 * (1.0 - pressed), z - 1);
        }
        let surface = |color: Rgba, border_width: f32, border_color: Rgba, z: i32| UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: [drawn[0], drawn[1]],
            size: [drawn[2], drawn[3]],
            color,
            corner_radius: R_TILE,
            border_width,
            border_color,
            opacity: seen,
            z,
            ..Default::default()
        };
        let picture = |path: &Path, opacity: f32, z: i32| UiImage {
            texture: path.to_string_lossy().into_owned(),
            anchor: UiAnchor::TopLeft,
            offset: [drawn[0], drawn[1]],
            size: [drawn[2], drawn[3]],
            corner_radius: R_TILE,
            opacity,
            z,
            ..Default::default()
        };

        // The person is on this one: a fine frame of gold, as round a picture.
        let frame = |z: i32| {
            let whole = surface([0.0; 4], 0.0, [0.0; 4], z);
            crate::look::gilt(UiPanel { opacity: whole.opacity * lit, ..whole }, 2.0)
        };

        let Some(i) = world_of(k) else {
            // New world: an empty tile, a place a picture will be.
            spawn_ui(&mut world, None, surface(mix(t.card, t.card_hover, lit), 1.0, t.rim, z));
            let (cx, cy) = (drawn[0] + drawn[2] / 2.0, drawn[1] + drawn[3] / 2.0 - 12.0);
            let ink = alpha(mix(t.text2(), t.ink, lit), crisp);
            for [w, h] in [[32.0, 2.0], [2.0, 32.0]] {
                spawn_ui(
                    &mut world,
                    None,
                    UiPanel {
                        anchor: UiAnchor::TopLeft,
                        offset: [cx - w / 2.0, cy - h / 2.0],
                        size: [w, h],
                        color: ink,
                        corner_radius: 1.0,
                        z: z + 1,
                        ..Default::default()
                    },
                );
            }
            let words = UiText { font: CONTROL.into(), z: z + 1, ..label("New world", SMALL, ink) };
            let ww = crate::look::measure(&words)[0];
            spawn_ui(&mut world, None, top_left(cx - ww / 2.0, cy + 32.0, words));
            if lit > 0.0 {
                spawn_ui(&mut world, None, frame(z + 2));
            }
            if soft < 0.5 {
                hits.push(Hit { rect: [x, y, tw, th], hot: Hot::Tile(k), action: Some(Action::NewWorld) });
            }
            continue;
        };
        let entry = &state.entries[i];
        let status = state.status.get(i).and_then(|s| s.as_ref());

        match &entry.picture {
            Some(p) => {
                spawn_ui(&mut world, None, picture(&p.sharp, crisp, z));
                if soft > 0.0 {
                    spawn_ui(&mut world, None, picture(&p.soft, seen * soft, z + 1));
                }
            }
            None => {
                // Not painted yet: a piece of the page with the world's initial. The picture
                // replaces it in place.
                spawn_ui(&mut world, None, surface(t.card, 1.0, t.rim, z));
                let initial: String =
                    entry.name.chars().find(|c| c.is_alphanumeric()).unwrap_or('V').to_uppercase().collect();
                let letter =
                    UiText { font: VOICE.into(), z: z + 1, ..label(&initial, 56.0, alpha(t.ink, 0.5 * crisp)) };
                let size = crate::look::measure(&letter);
                let at = [drawn[0] + (drawn[2] - size[0]) / 2.0, drawn[1] + (drawn[3] - size[1]) / 2.0];
                spawn_ui(&mut world, None, top_left(at[0], at[1], letter));
            }
        }
        if lit > 0.0 {
            // Gold: the person's attention is here. Over the band, so the rim stays whole.
            spawn_ui(&mut world, None, frame(z + 6));
        }

        let pill = match status {
            Some(Status::Opening) => Some(("Opening", t.good)),
            Some(Status::Open) => Some(("Open", t.good)),
            Some(Status::Failed(_)) => Some(("Closed with an error", t.trouble)),
            None => None,
        };
        if let Some((text, fill)) = pill.filter(|_| soft < 0.5) {
            // Status pills: a solid pastel, a fine white stroke, night lettering.
            let lettering = UiText { font: CONTROL.into(), z: z + 3, ..label(text, CAPTION, NIGHT) };
            let w = crate::look::measure(&lettering)[0] + 20.0;
            let pill = spawn_ui(
                &mut world,
                None,
                UiPanel {
                    anchor: UiAnchor::TopLeft,
                    offset: [drawn[0] + 8.0, drawn[1] + 8.0],
                    size: [w, 20.0],
                    color: fill,
                    corner_radius: 10.0,
                    border_width: 0.5,
                    border_color: [1.0, 1.0, 1.0, 0.35],
                    z: z + 3,
                    ..Default::default()
                },
            );
            world.insert(pill, lettering);
        }

        if lit > 0.0 && soft < 0.5 {
            // The shade: night rising from the picture's foot and fading as it goes up, so the
            // words over it read on any picture while the picture still shows. Night in both
            // themes, since it sits on a picture of any colour.
            let shade_h = (drawn[3] * SHADE).max(PLATE_H * 2.0);
            let foot = drawn[1] + drawn[3];
            match &state.shade {
                Some(p) => {
                    spawn_ui(
                        &mut world,
                        None,
                        UiImage {
                            texture: p.to_string_lossy().into_owned(),
                            anchor: UiAnchor::TopLeft,
                            offset: [drawn[0], foot - shade_h],
                            size: [drawn[2], shade_h],
                            opacity: lit,
                            z: z + 4,
                            ..Default::default()
                        },
                    );
                }
                None => {
                    spawn_ui(
                        &mut world,
                        None,
                        UiPanel {
                            anchor: UiAnchor::TopLeft,
                            offset: [drawn[0], foot - PLATE_H],
                            size: [drawn[2], PLATE_H],
                            color: alpha(NIGHT, 0.8 * lit),
                            z: z + 4,
                            ..Default::default()
                        },
                    );
                }
            }
            // The words' line: the middle of the foot.
            let mid = foot - PLATE_H / 2.0;
            let ink = alpha(PEARL, lit);
            if let Some(draft) = renaming {
                // The name as it's typed, its end in view, and the caret after it in gold (the
                // person's attention). Return keeps it, Escape leaves the name as it was.
                let room = drawn[2] - 32.0 - 4.0;
                let mut shown = draft.to_string();
                while crate::look::measure(&label(&shown, NAME, ink))[0] > room && !shown.is_empty() {
                    shown.remove(0);
                }
                let typed = UiText { z: z + 5, ..label(&shown, NAME, ink) };
                let [w, h] = crate::look::measure(&typed);
                spawn_ui(&mut world, None, top_left(drawn[0] + 16.0, mid - h / 2.0, typed));
                spawn_ui(
                    &mut world,
                    None,
                    UiPanel {
                        anchor: UiAnchor::TopLeft,
                        offset: [drawn[0] + 16.0 + w + 1.0, mid - NAME * 0.65],
                        size: [2.0, NAME * 1.3],
                        color: t.gold,
                        z: z + 5,
                        ..Default::default()
                    },
                );
                hits.push(Hit { rect: [x, y, tw, th], hot: Hot::Tile(k), action: Some(Action::Open(i)) });
                continue;
            }
            // Open: the next step, so the one filled capsule on the page, polished gold with dark
            // lettering in both themes (it sits on the night shade). The name is the person's
            // words, set larger and plain, so the two can't be mistaken for each other.
            let verb = if matches!(status, Some(Status::Opening)) { "Opening…" } else { "Open" };
            let lettering =
                UiText { font: CONTROL.into(), z: z + 6, ..label(verb, CAPTION, alpha(t.primary_text, lit)) };
            let cap_w = crate::look::measure(&lettering)[0] + 2.0 * 14.0;
            let cap = [drawn[0] + drawn[2] - 14.0 - cap_w, mid - OPEN_H / 2.0, cap_w, OPEN_H];
            let capsule = spawn_ui(
                &mut world,
                None,
                crate::look::molten(
                    UiPanel {
                        anchor: UiAnchor::TopLeft,
                        offset: [cap[0], cap[1]],
                        size: [cap[2], cap[3]],
                        corner_radius: OPEN_H / 2.0,
                        opacity: lit,
                        z: z + 5,
                        ..Default::default()
                    },
                    t,
                    lit,
                ),
            );
            world.insert(capsule, lettering);
            let room = cap[0] - 12.0 - (drawn[0] + 16.0);
            match status {
                Some(Status::Failed(msg)) => {
                    // After a failure, what happened, under the name.
                    let name = UiText { z: z + 5, ..label(&one_line(&entry.name, BODY, room), BODY, ink) };
                    let why =
                        UiText { z: z + 5, ..label(&one_line(msg, CAPTION, room), CAPTION, alpha(PEARL, 0.8 * lit)) };
                    let [_, nh] = crate::look::measure(&name);
                    let [_, wh] = crate::look::measure(&why);
                    let top = mid - (nh + 2.0 + wh) / 2.0;
                    spawn_ui(&mut world, None, top_left(drawn[0] + 16.0, top, name));
                    spawn_ui(&mut world, None, top_left(drawn[0] + 16.0, top + nh + 2.0, why));
                }
                _ => {
                    let name = UiText { z: z + 5, ..label(&one_line(&entry.name, NAME, room), NAME, ink) };
                    let h = crate::look::measure(&name)[1];
                    spawn_ui(&mut world, None, top_left(drawn[0] + 16.0, mid - h / 2.0, name));
                }
            }
        }

        // The whole picture is the way in.
        if soft < 0.5 {
            hits.push(Hit { rect: [x, y, tw, th], hot: Hot::Tile(k), action: Some(Action::Open(i)) });
        }
    }
    if let Some(r) = &state.removed {
        sheet(&mut world, &mut hits, state, r, [screen_w, screen_h]);
    }
    Scene { world, hits, max_scroll, grid }
}

/// The sheet after a world is taken off the hub. Velay speaks here because what's left (the
/// files) is the person's to decide: taking a world off the hub deletes nothing, and the sheet
/// says where the files are and offers the Trash, with keeping them as the safe default.
fn sheet(world: &mut World, hits: &mut Vec<Hit>, state: &HubState, r: &Removed, [screen_w, screen_h]: [f32; 2]) {
    let t = &state.theme;
    const W: f32 = 560.0;
    const PAD: f32 = 24.0;
    let h = PAD + LARGE * 1.3 + 8.0 + SMALL * 1.4 + 20.0 + BUTTON + PAD;
    let rect = [(screen_w - W) / 2.0, screen_h - PAGE - h, W, h];
    shadow(world, rect, R_SHEET, 0.2 * t.shadow, 24.0, 8.0, 59);
    spawn_ui(
        world,
        None,
        crate::look::glass(
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0], rect[1]],
                size: [W, h],
                color: t.plate,
                corner_radius: R_SHEET,
                z: 60,
                ..Default::default()
            },
            t,
            0.0,
        ),
    );
    let room = W - 2.0 * PAD;
    let said = format!("Removed \u{201c}{}\u{201d} from your worlds.", r.name);
    let said = crate::look::fit(&said, VOICE, LARGE, room);
    spawn_ui(
        world,
        None,
        top_left(rect[0] + PAD, rect[1] + PAD, UiText { font: VOICE.into(), z: 61, ..label(&said, LARGE, t.ink) }),
    );
    let where_ = format!("Its files are still in {}.", tilde(&r.root));
    let where_ = one_line(&where_, SMALL, room);
    let y2 = rect[1] + PAD + LARGE * 1.3 + 8.0;
    spawn_ui(world, None, top_left(rect[0] + PAD, y2, UiText { z: 61, ..label(&where_, SMALL, t.text2()) }));

    // Right to left: keeping the files is the filled, safe default (Return); the Trash and
    // Undo stand beside it, plain on the sheet.
    let mut buttons = vec![("Keep files", Action::KeepFiles, true)];
    if state.can_trash {
        buttons.push(("Move to Trash", Action::Trash, false));
    }
    buttons.push(("Undo", Action::UndoRemove, false));
    let mut right = rect[0] + W - PAD;
    let by = rect[1] + h - PAD - BUTTON;
    for (text, action, primary) in buttons {
        let w = crate::look::measure(&label(text, SMALL, t.ink))[0] + 2.0 * 20.0;
        let b = [right - w, by, w, BUTTON];
        let hot = Hot::Sheet(action);
        let pressed = state.press(hot);
        let drawn = [b[0], b[1] + SINK * 0.5 * pressed, b[2], b[3]];
        button(world, None, t, Button { rect: drawn, text, primary, lit: state.glow(hot), alone: false, z: 62 });
        hits.push(Hit { rect: b, hot, action: Some(action) });
        right -= w + 8.0;
    }
}

/// `path` with the home folder written as `~`.
fn tilde(path: &Path) -> String {
    match std::env::var_os("HOME").and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// This program's file and its modification time.
fn own_file() -> Option<(PathBuf, std::time::SystemTime)> {
    let exe = std::env::current_exe().ok()?;
    let at = std::fs::metadata(&exe).ok()?.modified().ok()?;
    Some((exe, at))
}

/// Whether the file at `exe` has been replaced since `launched` (a rebuild or an update while
/// this copy keeps running).
pub fn replaced_since(exe: &Path, launched: std::time::SystemTime) -> bool {
    std::fs::metadata(exe).and_then(|m| m.modified()).is_ok_and(|now| now > launched)
}

/// The command that starts the replaced app the way this one was started. The arguments must
/// carry over: `velay` with none opens the hub only inside Velay.app, so a hub run as
/// `velay hub` (`cargo hub`) would otherwise relaunch into the help text and exit.
fn relaunch(exe: &Path, args: impl IntoIterator<Item = std::ffi::OsString>) -> Command {
    let mut c = Command::new(exe);
    c.args(args);
    c
}

/// The shade under a picture's name, painted once into `$VELAY_HOME/hub/`: night, clear at the
/// top and deepest at the foot, eased so it has no visible top edge, and dithered so it never
/// bands. It's stretched over each picture.
fn shade() -> Option<PathBuf> {
    // Bump the version when the curve or the colour changes, so an old picture isn't reused.
    let path = velay_platform::velay_home().join("hub/shade-v1.png");
    if !path.is_file() {
        let img = paint_shade(8, 512);
        let saved =
            std::fs::create_dir_all(path.parent()?).map_err(anyhow::Error::from).and_then(|_| Ok(img.save(&path)?));
        if let Err(e) = saved {
            log::warn!("could not save the hub's shade: {e:#}");
            return None;
        }
    }
    Some(path)
}

/// Paints the shade: alpha rising from 0 at the top to 0.85 at the foot along an ease-in curve.
pub fn paint_shade(width: u32, height: u32) -> image::RgbaImage {
    let night = NIGHT.map(|c| (c * 255.0).round() as u8);
    image::RgbaImage::from_fn(width, height, |px, py| {
        let v = (py as f32 + 0.5) / height as f32;
        let a = 0.85 * v * v * (3.0 - 2.0 * v) * v.sqrt();
        let mut x = px.wrapping_mul(0x9E37_79B9) ^ py.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^= x >> 12;
        let d = ((x & 0xFF) as f32 / 255.0 - 0.5) / 255.0;
        image::Rgba([night[0], night[1], night[2], ((a + d).clamp(0.0, 1.0) * 255.0).round() as u8])
    })
}

/// Where New world puts worlds: `~/Velay` (`VELAY_WORLDS` overrides it).
fn worlds_folder() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("VELAY_WORLDS") {
        return Ok(PathBuf::from(d));
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).context("no home folder")?;
    Ok(PathBuf::from(home).join("Velay"))
}

/// Creates the next unused `World`, `World 2`, ... project in `base` and returns its folder.
pub fn create_world(base: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(base).with_context(|| format!("creating {}", base.display()))?;
    let name = (1..)
        .map(|n| if n == 1 { "World".to_string() } else { format!("World {n}") })
        .find(|name| !base.join(name).exists())
        .expect("an unused name exists");
    let root = base.join(&name);
    Project::create(&root, &name)?;
    Ok(root)
}

/// Whether this system has a folder picker the hub can show (macOS, through `osascript`).
fn folder_picker_available() -> bool {
    cfg!(target_os = "macos") && Path::new("/usr/bin/osascript").exists()
}

/// Shows the system folder picker on its own thread; the choice (or nothing, if cancelled)
/// arrives on the returned channel.
fn pick_folder() -> std::sync::mpsc::Receiver<Option<PathBuf>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let script = "POSIX path of (choose folder with prompt \"Choose a Velay project, or a folder of them\")";
        let chosen = Command::new("/usr/bin/osascript")
            .args(["-e", script])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
            .filter(|p| p.is_dir());
        let _ = tx.send(chosen);
    });
    rx
}

struct Running {
    index: usize,
    child: Child,
    /// Where the game's output goes when the hub has no terminal (opened from Finder).
    log: Option<PathBuf>,
    /// The file the game creates when its window is up; `None` once it has.
    ready: Option<PathBuf>,
}

impl Running {
    /// Whether the game's window is on screen (so the hub steps aside for it).
    fn shown(&self) -> bool {
        self.ready.is_none()
    }

    /// What its tile says.
    fn status(&self) -> Status {
        if self.shown() { Status::Open } else { Status::Opening }
    }
}

/// How often the hidden hub checks on the games it handed off to.
const HIDDEN_POLL: std::time::Duration = std::time::Duration::from_millis(200);

/// A fresh path under `$VELAY_HOME/hub/handoff/` for this hub, named `<pid>-<what>`.
fn handoff_file(what: &str) -> Option<PathBuf> {
    let dir = velay_platform::velay_home().join("hub/handoff");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join(format!("{}-{what}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    Some(path)
}

/// A fresh path for a game's [`HUB_READY`] file.
fn ready_file() -> Option<PathBuf> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    handoff_file(&NEXT.fetch_add(1, Ordering::Relaxed).to_string())
}

/// With no terminal to print to, a game's output goes to `$VELAY_HOME/hub/logs/<folder>.log`.
fn log_file(entry: &Entry) -> Option<(PathBuf, std::fs::File)> {
    use std::io::IsTerminal;
    if std::io::stderr().is_terminal() {
        return None;
    }
    let name = entry.root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "game".into());
    let path = velay_platform::velay_home().join("hub/logs").join(format!("{name}.log"));
    std::fs::create_dir_all(path.parent()?).ok()?;
    let file = std::fs::File::create(&path).ok()?;
    Some((path, file))
}

struct HubApp {
    cfg: HubConfig,
    state: HubState,
    scene_hits: Vec<Hit>,
    max_scroll: f32,
    /// The pointer in points, or `None` when it's outside the window.
    cursor: Option<(f32, f32)>,
    /// The chosen tile (0 is New world): the last one pointed at, or moved to with the arrow
    /// keys.
    focus: usize,
    /// Whether the keyboard is driving (the chosen card stays lit without the pointer on it).
    /// Moving the pointer hands control back.
    keyboard: bool,
    cols: usize,
    /// A tile's height, for keeping the chosen one in view.
    tile_h: f32,
    /// Makes the worlds' pictures, off the main thread.
    painter: pictures::Painter,
    /// Worlds taken off the hub this session, last first, with where each stood among the
    /// recent ones: Undo puts them back.
    removed: Vec<(PathBuf, Option<usize>)>,
    /// The modifier keys held now.
    mods: winit::keyboard::ModifiersState,
    running: Vec<Running>,
    picking: Option<std::sync::mpsc::Receiver<Option<PathBuf>>>,
    /// This app's own file and when it was last changed, as of launch.
    launched: Option<(PathBuf, std::time::SystemTime)>,
    update_checked: std::time::Instant,
    last_frame: std::time::Instant,
    gfx: Option<Gfx>,
    pacer: FramePacer,
    error: Option<anyhow::Error>,
    /// Whether the hub's window is hidden behind a game it opened.
    hidden: bool,
    /// The file a game creates to bring the hub back ([`HUB_SHOW`]).
    show_file: Option<PathBuf>,
    /// A game asked for the hub; it stays up until the next game opens or the person closes it.
    summoned: bool,
    /// File ▸ New World and Import… in the menu bar.
    menu: Option<crate::menu::AppMenu>,
}

impl HubApp {
    fn refresh(&mut self) {
        let entries = discover(&self.cfg);
        if entries != self.state.entries {
            // Keep each project's status across a refresh.
            let old: Vec<(PathBuf, Option<Status>)> =
                self.state.entries.iter().map(|e| e.root.clone()).zip(self.state.status.drain(..)).collect();
            self.state.status =
                entries.iter().map(|e| old.iter().find(|(r, _)| r == &e.root).and_then(|(_, s)| s.clone())).collect();
            for r in &mut self.running {
                let root = old.get(r.index).map(|(p, _)| p.clone());
                r.index = entries.iter().position(|e| Some(&e.root) == root.as_ref()).unwrap_or(usize::MAX);
            }
            self.state.entries = entries;
            self.state.touch.glow.clear();
        }
        self.painter.want(&self.state.entries);
        self.choose_ground();
    }

    /// The ground follows the chosen world; on the New world tile, or before any choice, it
    /// keeps the last one (the first world's, to begin with).
    fn choose_ground(&mut self) {
        let chosen = world_of(self.focus).or(self.state.ground.to.is_none().then_some(0));
        let soft =
            chosen.and_then(|i| self.state.entries.get(i)).and_then(|e| e.picture.as_ref()).map(|p| p.soft.clone());
        self.state.ground.choose(soft);
    }

    fn set_theme(&mut self, dark: bool) {
        self.state.theme = if dark { Theme::DARK } else { Theme::LIGHT };
    }

    fn act(&mut self, action: Action) {
        match action {
            Action::AddFolder => {
                if self.picking.is_none() {
                    self.picking = Some(pick_folder());
                }
            }
            Action::Open(index) => self.open(index),
            Action::KeepFiles => self.state.removed = None,
            Action::UndoRemove => {
                self.state.removed = None;
                self.undo();
            }
            Action::Trash => self.trash(),
            Action::NewWorld => self.new_world(),
            Action::Restart => {
                if let Some((exe, _)) = &self.launched {
                    match relaunch(exe, std::env::args_os().skip(1)).spawn() {
                        // Games opened from this hub keep running; only the hub is replaced.
                        Ok(_) => std::process::exit(0),
                        Err(e) => log::error!("couldn't start the updated app: {e}"),
                    }
                }
            }
        }
    }

    /// Makes an empty world in the person's Velay folder and opens it in the studio: no name to
    /// think of and no folder to pick before there's anything to see.
    fn new_world(&mut self) {
        let made = worlds_folder().and_then(|base| create_world(&base).map(|root| (base, root)));
        match made {
            Ok((base, root)) => {
                self.cfg.add_folder(&base);
                if let Err(e) = self.cfg.save() {
                    log::warn!("could not save the hub's folders: {e:#}");
                }
                self.refresh();
                if let Some(i) = self.state.entries.iter().position(|e| e.root == root) {
                    self.open(i);
                }
            }
            Err(e) => log::error!("couldn't make a new world: {e:#}"),
        }
    }

    fn open(&mut self, index: usize) {
        let Some(entry) = self.state.entries.get(index) else { return };
        if self.running.iter().any(|r| r.index == index) {
            // Already open in its own window: step aside to it rather than open it twice.
            self.summoned = false;
            return;
        }
        let log = log_file(entry);
        let ready = ready_file();
        // The game opens where the hub is, so it reads as the same window changing.
        let frame = self.gfx.as_ref().and_then(|g| {
            let at = g.window.outer_position().ok()?;
            let size = g.window.inner_size();
            Some(format!("{},{},{},{}", at.x, at.y, size.width, size.height))
        });
        let spawned = entry.command().and_then(|mut c| {
            if let Some((_, file)) = &log {
                c.stdout(file.try_clone()?).stderr(file.try_clone()?);
            }
            if let Some(path) = &ready {
                c.env(HUB_READY, path);
            }
            if let Some(frame) = &frame {
                c.env(HUB_FRAME, frame);
            }
            if let Some(show) = &self.show_file {
                c.env(HUB_SHOW, show);
            }
            c.spawn().context("starting the game")
        });
        let status = match spawned {
            Ok(child) => {
                self.running.push(Running { index, child, log: log.map(|(p, _)| p), ready });
                remember(&entry.root);
                self.cfg = HubConfig { recent: HubConfig::load().recent, ..self.cfg.clone() };
                Status::Opening
            }
            Err(e) => Status::Failed(format!("Couldn't open: {e:#}")),
        };
        self.state.status[index] = Some(status);
    }

    fn poll(&mut self) {
        if !self.state.update_ready && self.update_checked.elapsed() > std::time::Duration::from_secs(2) {
            self.update_checked = std::time::Instant::now();
            self.state.update_ready = self.launched.as_ref().is_some_and(|(exe, at)| replaced_since(exe, *at));
        }
        if let Some(rx) = &self.picking
            && let Ok(chosen) = rx.try_recv()
        {
            self.picking = None;
            if let Some(dir) = chosen {
                self.cfg.import(&dir);
                if let Err(e) = self.cfg.save() {
                    log::warn!("could not save the hub's folders: {e:#}");
                }
                self.refresh();
            }
        }
        // Pictures the painter finished take their tiles, in place.
        let painted = self.painter.done();
        if !painted.is_empty() {
            for (root, picture) in painted {
                if let Some(e) = self.state.entries.iter_mut().find(|e| e.root == root) {
                    e.picture = Some(picture);
                }
            }
            self.choose_ground();
        }
        for r in &mut self.running {
            if r.ready.as_ref().is_some_and(|p| p.exists()) {
                let _ = std::fs::remove_file(r.ready.take().expect("checked"));
                // A game just came up in the hub's place: the hub steps aside for it.
                self.summoned = false;
                if let Some(slot) = self.state.status.get_mut(r.index) {
                    *slot = Some(r.status());
                }
            }
        }
        // A game asked for the hub (to open another one alongside it).
        if let Some(show) = &self.show_file
            && show.exists()
        {
            let _ = std::fs::remove_file(show);
            self.summoned = true;
            if let Some(g) = self.gfx.as_ref().filter(|_| !self.hidden) {
                g.window.focus_window();
            }
        }
        let mut i = 0;
        while i < self.running.len() {
            match self.running[i].child.try_wait() {
                Ok(None) => i += 1,
                done => {
                    let r = self.running.remove(i);
                    if let Some(p) = &r.ready {
                        let _ = std::fs::remove_file(p);
                    }
                    if let Some(slot) = self.state.status.get_mut(r.index) {
                        *slot = match done {
                            Ok(Some(code)) if !code.success() => Some(Status::Failed(match code.code() {
                                Some(c) => match &r.log {
                                    Some(log) => format!("Exit {c}. Log: {}", tilde(log)),
                                    None => format!("Exit {c}. See the terminal."),
                                },
                                None => "Closed by a signal".into(),
                            })),
                            _ => self.running.iter().find(|o| o.index == r.index).map(Running::status),
                        };
                    }
                }
            }
        }
        // One window per game: the hub steps aside while a game it opened is on screen, and
        // comes back (in front) when the last one closes or a game asks for it.
        let visible = self.summoned || !self.running.iter().any(Running::shown);
        if visible == self.hidden
            && let Some(g) = &self.gfx
        {
            self.hidden = !visible;
            g.window.set_visible(visible);
            if visible {
                g.window.focus_window();
                self.cursor = None;
                self.refresh();
            }
        }
    }

    /// The world on the chosen tile, if the chosen tile is a world.
    fn chosen(&self) -> Option<usize> {
        world_of(self.focus).filter(|&i| i < self.state.entries.len())
    }

    /// Takes world `i` off the hub. Its files stay; Undo, or opening it again, brings it back.
    fn remove(&mut self, i: usize) {
        let Some(root) = self.state.entries.get(i).map(|e| e.root.clone()) else { return };
        let at = self.cfg.hide(&root);
        if let Err(e) = self.cfg.save() {
            log::warn!("could not save the hub's list: {e:#}");
        }
        let name = self.state.entries[i].name.clone();
        self.removed.push((root.clone(), at));
        self.state.renaming = None;
        self.state.removed = Some(Removed { name, root });
        self.refresh();
        self.focus = self.focus.min(self.state.entries.len());
    }

    /// Brings back the last world taken off the hub.
    fn undo(&mut self) {
        self.state.removed = None;
        let Some((root, at)) = self.removed.pop() else { return };
        self.cfg.unhide(&root, at);
        if let Err(e) = self.cfg.save() {
            log::warn!("could not save the hub's list: {e:#}");
        }
        self.refresh();
        if let Some(i) = self.state.entries.iter().position(|e| e.root == root) {
            self.focus = tile_of(i);
        }
    }

    /// Moves the world just taken off the hub to the Trash, where Finder's Put Back can still
    /// restore it.
    fn trash(&mut self) {
        let Some(r) = self.state.removed.take() else { return };
        match move_to_trash(&r.root) {
            Ok(()) => {
                // Off the hidden list: if it's put back into a folder the hub looks in, it shows
                // again. Undo can't bring back what's in the Trash, so it forgets it.
                self.cfg.unhide(&r.root, None);
                if let Err(e) = self.cfg.save() {
                    log::warn!("could not save the hub's list: {e:#}");
                }
                self.removed.retain(|(root, _)| root != &r.root);
            }
            Err(e) => log::error!("couldn't move {} to the Trash: {e:#}", r.root.display()),
        }
    }

    /// Starts renaming world `i`, in place on its picture.
    fn start_rename(&mut self, i: usize) {
        if let Some(e) = self.state.entries.get(i) {
            self.state.renaming = Some((i, e.name.clone()));
            self.focus = tile_of(i);
        }
    }

    /// Keeps the name being typed (an empty or unchanged one changes nothing).
    fn commit_rename(&mut self) {
        let Some((i, draft)) = self.state.renaming.take() else { return };
        let name = draft.trim();
        let Some(entry) = self.state.entries.get(i) else { return };
        if name.is_empty() || name == entry.name {
            return;
        }
        match rename_world(&entry.root, name) {
            Ok(()) => self.state.entries[i].name = name.to_string(),
            Err(e) => self.state.status[i] = Some(Status::Failed(format!("I couldn't rename it: {e:#}"))),
        }
    }

    /// A key while a name is being typed: Return keeps it, Escape drops it, Backspace takes a
    /// character back, and anything printable is typed.
    fn rename_key(&mut self, event: &winit::event::KeyEvent) {
        use winit::keyboard::{Key, NamedKey};
        match &event.logical_key {
            Key::Named(NamedKey::Enter) => self.commit_rename(),
            Key::Named(NamedKey::Escape) => self.state.renaming = None,
            Key::Named(NamedKey::Backspace) => {
                if let Some((_, draft)) = &mut self.state.renaming {
                    if self.mods.super_key() || self.mods.alt_key() {
                        draft.clear();
                    } else {
                        draft.pop();
                    }
                }
            }
            _ if self.mods.super_key() || self.mods.control_key() => {}
            _ => {
                if let (Some(text), Some((_, draft))) = (&event.text, &mut self.state.renaming) {
                    draft.extend(text.chars().filter(|c| !c.is_control()));
                }
            }
        }
    }

    /// A right-click: on a world, its menu (Open, Rename…, Show in Finder, Remove from Hub).
    fn context_menu(&mut self) {
        self.commit_rename();
        self.state.removed = None;
        let Some(p) = self.cursor else { return };
        let Some(Hot::Tile(k)) = self.scene_hits.iter().rev().find(|h| h.contains(p)).map(|h| h.hot) else { return };
        let Some(i) = world_of(k) else { return };
        self.focus = k;
        let (Some(menu), Some(g)) = (self.menu.as_ref(), self.gfx.as_ref()) else { return };
        match menu.world_menu(&g.window) {
            Some(crate::menu::WorldChoice::Open) => self.open(i),
            Some(crate::menu::WorldChoice::Rename) => self.start_rename(i),
            Some(crate::menu::WorldChoice::ShowInFinder) => {
                if let Err(e) = Command::new("open").arg("-R").arg(&self.state.entries[i].root).spawn() {
                    log::warn!("couldn't show it in Finder: {e}");
                }
            }
            Some(crate::menu::WorldChoice::Remove) => self.remove(i),
            None => {}
        }
        // The pointer may have moved while the menu was open.
        self.keyboard = false;
    }

    /// Closing the hub (its close button or Escape): with games open, it only steps aside, so a
    /// game can bring it back; otherwise the hub quits.
    fn close(&mut self, el: &ActiveEventLoop) {
        if self.running.iter().any(Running::shown) {
            self.summoned = false;
            self.poll();
        } else {
            el.exit();
        }
    }

    fn frame(&mut self) {
        self.poll();
        let now = std::time::Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        let Some(g) = self.gfx.as_ref() else { return };
        let [w, h] = g.points();
        // Hover is decided against the layout as it stands (cards never move under the pointer),
        // then eased; the frame is built from the eased values.
        let scene = build(&self.state, w, h);
        let (mut hot, action) =
            if self.keyboard { Default::default() } else { self.cursor.map(|c| scene.at(c)).unwrap_or_default() };
        g.window.set_cursor(if action.is_some() { CursorIcon::Pointer } else { CursorIcon::Default });
        if let Some(k) = hot.iter().find_map(|h| if let Hot::Tile(k) = h { Some(*k) } else { None }) {
            self.focus = k;
        }
        if self.keyboard && self.focus <= self.state.entries.len() {
            hot.push(Hot::Tile(self.focus));
        }
        self.choose_ground();
        self.state.ease(&hot, dt);
        let scene = build(&self.state, w, h);
        if let Some(g) = self.gfx.as_mut() {
            let drawn = g.draw(&scene.world, &View::for_world(&scene.world));
            self.pacer.drawn(drawn, std::time::Instant::now());
        }
        self.scene_hits = scene.hits;
        self.max_scroll = scene.max_scroll;
        self.cols = scene.grid.cols;
        self.tile_h = scene.grid.tile[1];
        self.state.scroll = self.state.scroll.clamp(0.0, self.max_scroll);
    }

    fn click(&mut self) {
        // A click while a name is being typed keeps the name, and does nothing else.
        if self.state.renaming.is_some() {
            return self.commit_rename();
        }
        let Some(p) = self.cursor else { return };
        let hit = self.scene_hits.iter().rev().find(|h| h.contains(p)).copied();
        // While the sheet asks about a removed world's files, a click elsewhere keeps them.
        if self.state.removed.is_some() && !matches!(hit, Some(Hit { hot: Hot::Sheet(_), .. })) {
            self.state.removed = None;
            return;
        }
        let Some(hit) = hit else { return };
        self.state.press_down(hit.hot);
        if let Some(a) = hit.action {
            self.act(a);
        }
    }

    /// The keyboard: arrows choose a tile (scrolling it into view) and Return presses it: a
    /// world opens, the first tile makes a new one.
    fn key(&mut self, code: KeyCode) {
        let last = self.state.entries.len();
        let cols = self.cols.max(1);
        let k = self.focus.min(last);
        // The first key only shows which tile is chosen; after that, keys move or act.
        if !self.keyboard {
            self.keyboard = true;
            if matches!(code, KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown) {
                return;
            }
        }
        let screen_h = self.gfx.as_ref().map_or(720.0, |g| g.points()[1]);
        let next = match code {
            KeyCode::ArrowLeft => k.saturating_sub(1),
            KeyCode::ArrowRight => (k + 1).min(last),
            KeyCode::ArrowUp => k.checked_sub(cols).unwrap_or(k),
            KeyCode::ArrowDown => (k + cols).min(last),
            KeyCode::F2 if !cfg!(target_os = "macos") => {
                if let Some(i) = world_of(k) {
                    self.start_rename(i);
                }
                return;
            }
            KeyCode::Delete if !cfg!(target_os = "macos") => {
                if let Some(i) = world_of(k) {
                    self.remove(i);
                }
                return;
            }
            KeyCode::KeyZ if !cfg!(target_os = "macos") && self.mods.control_key() => return self.undo(),
            KeyCode::Enter | KeyCode::NumpadEnter => {
                self.state.press_down(Hot::Tile(k));
                return match world_of(k) {
                    Some(i) => self.open(i),
                    None => self.new_world(),
                };
            }
            _ => return,
        };
        self.focus = next;
        // Keep the chosen tile in view.
        let top = GRID_TOP + (next / cols) as f32 * (self.tile_h + GAP_TILE);
        let s = &mut self.state.scroll;
        // The first row keeps the title over it; any other sits a margin under the window's top.
        let above = if next < cols { GRID_TOP } else { PAGE };
        *s = s.min(top - above).max(top + self.tile_h + PAGE - screen_h).clamp(0.0, self.max_scroll);
    }
}

impl ApplicationHandler for HubApp {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            match Gfx::new(el, "Velay", None) {
                Ok(g) => {
                    let dark = g.window.theme() == Some(winit::window::Theme::Dark);
                    g.keep_usable();
                    self.gfx = Some(g);
                    self.set_theme(dark);
                    self.menu = crate::menu::AppMenu::for_hub(self.state.can_add_folder);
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
            WindowEvent::CloseRequested => self.close(el),
            WindowEvent::Resized(size) => {
                if let Some(g) = self.gfx.as_mut() {
                    g.resize(size);
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
            WindowEvent::ThemeChanged(theme) => self.set_theme(theme == winit::window::Theme::Dark),
            // New projects (made while the hub was in the background) show up on return.
            WindowEvent::Focused(true) => self.refresh(),
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && self.state.renaming.is_some() =>
            {
                self.rename_key(&event)
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && self.state.removed.is_some() =>
            {
                // The sheet has the keyboard: Return or Escape keeps the files.
                if let PhysicalKey::Code(KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Escape) = event.physical_key {
                    self.state.press_down(Hot::Sheet(Action::KeepFiles));
                    self.state.removed = None;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => self.close(el),
                        _ => self.key(code),
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let scale = self.gfx.as_ref().map_or(1.0, |g| g.scale());
                let p = (position.x as f32 / scale, position.y as f32 / scale);
                // A real move (not the synthetic one some systems send after a key) hands control
                // back to the pointer.
                if self.cursor.is_some_and(|c| (c.0 - p.0).abs() + (c.1 - p.1).abs() > 2.0) {
                    self.keyboard = false;
                }
                self.cursor = Some(p);
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                // ⌃-click is a right-click on a Mac.
                if self.mods.control_key() { self.context_menu() } else { self.click() }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Right, .. } => {
                self.context_menu()
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 48.0,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / self.gfx.as_ref().map_or(1.0, |g| g.scale()),
                };
                self.state.scroll = (self.state.scroll - d).clamp(0.0, self.max_scroll);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        match self.menu.as_ref().and_then(|m| m.poll()) {
            Some(crate::menu::MenuCommand::NewWorld) => self.act(Action::NewWorld),
            Some(crate::menu::MenuCommand::AddFolder) => self.act(Action::AddFolder),
            Some(crate::menu::MenuCommand::Rename) => {
                if let Some(i) = self.chosen() {
                    self.start_rename(i);
                }
            }
            Some(crate::menu::MenuCommand::Remove) => {
                if let Some(i) = self.chosen().filter(|_| self.state.renaming.is_none()) {
                    self.remove(i);
                }
            }
            Some(crate::menu::MenuCommand::Undo) => self.undo(),
            Some(crate::menu::MenuCommand::NewWindow) | None => {}
        }
        // A hidden window gets no redraws, so `frame` (which polls) doesn't run; wake on a timer
        // to notice the game closing.
        if self.hidden {
            self.poll();
        }
        if self.hidden {
            el.set_control_flow(ControlFlow::WaitUntil(std::time::Instant::now() + HIDDEN_POLL));
        } else if let Some(g) = &self.gfx {
            self.pacer.schedule(el, &g.window);
        }
    }
}

/// How `velay hub --capture` renders: the output PNG, its size, the theme, whether the first
/// world is shown under the pointer, and how far the mosaic is scrolled (points).
pub struct Capture<'a> {
    pub out: &'a Path,
    pub width: u32,
    pub height: u32,
    /// Pixels per point, as on the display being pictured (2 for Retina).
    pub scale: f32,
    pub dark: bool,
    pub hover: bool,
    pub scroll: f32,
    /// Show the sheet that follows taking the first world off the hub.
    pub removed: bool,
}

/// `velay hub [DIR...]`: saves any folders given, then opens the hub window (or, with
/// `capture`, renders one frame of it to a PNG and exits).
pub fn run(game: Game, folders: &[PathBuf], capture: Option<Capture>) -> Result<()> {
    let mut cfg = HubConfig::load();
    if !folders.is_empty() {
        for f in folders {
            anyhow::ensure!(f.is_dir(), "{} is not a folder", f.display());
            cfg.import(f);
        }
        cfg.save()?;
    }
    let cwd = std::env::current_dir()?;
    // First run with nothing saved: look where we are (unless that's `/`, where Finder starts
    // apps; then the hub asks for a folder).
    if cfg.folders.is_empty() && cfg.recent.is_empty() && cwd.parent().is_some() {
        cfg.add_folder(&cwd);
    }
    let entries = discover(&cfg);
    let theme = if capture.as_ref().is_some_and(|c| c.dark) { Theme::DARK } else { Theme::LIGHT };
    let mut state = HubState {
        status: vec![None; entries.len()],
        entries,
        touch: Default::default(),
        scroll: 0.0,
        ground: Ground::default(),
        theme,
        can_add_folder: folder_picker_available(),
        update_ready: false,
        shade: shade(),
        renaming: None,
        removed: None,
        can_trash: cfg!(target_os = "macos"),
    };
    if let Some(c) = capture {
        // A capture shows the hub as it settles: every picture made, the ground chosen.
        let mut gpu = None;
        for e in &mut state.entries {
            match pictures::make(&e.root, game, &mut gpu) {
                Ok(p) => e.picture = Some(p),
                Err(err) => log::debug!("no picture for {}: {err:#}", e.root.display()),
            }
        }
        let (w, h) = (c.width as f32 / c.scale, c.height as f32 / c.scale);
        state.ground.choose(state.entries.first().and_then(|e| e.picture.as_ref()).map(|p| p.soft.clone()));
        if c.hover && !state.entries.is_empty() {
            state.touch.glow.insert(Hot::Tile(tile_of(0)), 1.0);
        }
        state.scroll = c.scroll.clamp(0.0, build(&state, w, h).max_scroll);
        if c.removed {
            state.removed = state.entries.first().map(|e| Removed { name: e.name.clone(), root: e.root.clone() });
        }
        let scene = build(&state, w, h);
        let gpu = match gpu {
            Some(g) => g,
            None => velay_render::Gpu::headless()?,
        };
        let mut renderer = velay_render::Renderer::new(&gpu);
        let img = renderer.capture(&gpu, &scene.world, &View::for_world(&scene.world), c.width, c.height)?;
        img.save(c.out).with_context(|| format!("writing {}", c.out.display()))?;
        println!("wrote {} ({} projects)", c.out.display(), state.entries.len());
        return Ok(());
    }
    let mut app = HubApp {
        cfg,
        state,
        scene_hits: Vec::new(),
        max_scroll: 0.0,
        cursor: None,
        focus: 0,
        keyboard: false,
        cols: 1,
        tile_h: 0.0,
        painter: pictures::Painter::new(game),
        removed: Vec::new(),
        mods: Default::default(),
        running: Vec::new(),
        picking: None,
        launched: own_file(),
        update_checked: std::time::Instant::now(),
        last_frame: std::time::Instant::now(),
        gfx: None,
        pacer: FramePacer::new(std::time::Instant::now()),
        error: None,
        hidden: false,
        show_file: handoff_file("show"),
        summoned: false,
        menu: None,
    };
    app.refresh();
    EventLoop::new()?.run_app(&mut app)?;
    // Games opened from the hub keep running after it closes.
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(root: &Path, name: &str) {
        Project::create(root, name).unwrap();
    }

    fn state(n: usize) -> HubState {
        let entries: Vec<Entry> = (0..n)
            .map(|i| Entry {
                root: PathBuf::from(format!("/p/{i}")),
                name: format!("World {i}"),
                picture: None,
                manifest: None,
            })
            .collect();
        HubState {
            status: vec![None; entries.len()],
            entries,
            touch: Default::default(),
            scroll: 0.0,
            theme: Theme::LIGHT,
            ground: Ground::default(),
            can_add_folder: true,
            update_ready: false,
            shade: None,
            renaming: None,
            removed: None,
            can_trash: true,
        }
    }

    #[test]
    fn finds_projects_recent_first_then_by_name() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        project(&tmp.join("games/zeta"), "Zeta");
        project(&tmp.join("games/alpha"), "Alpha");
        project(&tmp.join("deep/a/b/c"), "Too deep");
        project(&tmp.join("elsewhere/omega"), "Omega");
        std::fs::create_dir_all(tmp.join("games/target/x")).unwrap();
        project(&tmp.join("games/target/x/built"), "In target");

        let mut cfg = HubConfig::default();
        cfg.add_folder(&tmp);
        cfg.touch_recent(&tmp.join("elsewhere/omega"));
        cfg.touch_recent(&tmp.join("gone"));
        let names: Vec<String> = discover(&cfg).into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["Omega", "Alpha", "Zeta"]);

        cfg.touch_recent(&tmp.join("games/zeta"));
        let names: Vec<String> = discover(&cfg).into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["Zeta", "Omega", "Alpha"], "a recent project isn't listed twice");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_crate_with_a_main_runs_its_own_binary() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_bin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        project(&tmp, "Own");
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(tmp.join("Cargo.toml"), "[package]\nname = \"own\"\n").unwrap();
        std::fs::write(tmp.join("src/main.rs"), "fn main() {}").unwrap();
        let e = Entry::read(&tmp).unwrap();
        assert_eq!(e.manifest, Some(tmp.join("Cargo.toml")));
        // A world has one way in: the studio, where it's built and played.
        let args: Vec<String> = e.command().unwrap().get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args[..3], ["run", "--quiet", "--manifest-path"]);
        assert!(args.ends_with(&["studio".into(), "--project".into(), tmp.to_string_lossy().into_owned()]));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// A game whose code the studio can load opens on the engine's own binary, so its window is
    /// up at once; `cargo run`, which shows nothing until the game's binary is built, is only
    /// for a game that has no other way to get its code in.
    #[test]
    fn a_world_whose_code_the_studio_loads_opens_on_the_engine_at_once() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_hot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        // The crate holds the world in a subfolder, builds a binary, and is also a library the
        // world names as its game crate.
        let world = tmp.join("project");
        project(&world, "Hot");
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(tmp.join("Cargo.toml"), "[package]\nname = \"hot\"\n").unwrap();
        std::fs::write(tmp.join("src/main.rs"), "fn main() {}").unwrap();
        std::fs::write(tmp.join("src/lib.rs"), "").unwrap();
        assert_eq!(Entry::read(&world).unwrap().manifest, Some(tmp.join("Cargo.toml")), "not named yet: cargo run");
        let mut cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(world.join("velay.json")).unwrap()).unwrap();
        cfg["game_crate"] = "..".into();
        std::fs::write(world.join("velay.json"), cfg.to_string()).unwrap();
        let e = Entry::read(&world).unwrap();
        assert_eq!(e.manifest, None);
        let cmd = e.command().unwrap();
        assert_eq!(cmd.get_program(), std::env::current_exe().unwrap().as_os_str(), "the engine's own binary");
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args, ["studio", "--project", &world.to_string_lossy()]);
        // The usual place for a world's code, `game/`, is found without being named.
        let plain = tmp.join("plain");
        project(&plain, "Plain");
        std::fs::write(plain.join("Cargo.toml"), "[package]\nname = \"plain\"\n").unwrap();
        std::fs::create_dir_all(plain.join("src")).unwrap();
        std::fs::write(plain.join("src/main.rs"), "fn main() {}").unwrap();
        assert!(Entry::read(&plain).unwrap().manifest.is_some());
        std::fs::create_dir_all(plain.join("game/src")).unwrap();
        std::fs::write(plain.join("game/Cargo.toml"), "[package]\nname = \"plain_game\"\n").unwrap();
        std::fs::write(plain.join("game/src/lib.rs"), "").unwrap();
        assert_eq!(Entry::read(&plain).unwrap().manifest, None);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_world_in_a_subfolder_of_its_crate_runs_the_crates_binary() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_sub_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let world = tmp.join("project");
        project(&world, "Nested");
        std::fs::create_dir_all(tmp.join("src")).unwrap();
        std::fs::write(tmp.join("Cargo.toml"), "[package]\nname = \"nested\"\n").unwrap();
        std::fs::write(tmp.join("src/main.rs"), "fn main() {}").unwrap();
        let e = Entry::read(&world).unwrap();
        assert_eq!(e.manifest, Some(tmp.join("Cargo.toml")), "the crate one level up is the game's binary");
        // The studio still opens the world's folder, not the crate's.
        let args: Vec<String> = e.command().unwrap().get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.ends_with(&["studio".into(), "--project".into(), world.to_string_lossy().into_owned()]));
        // A parent crate that builds no binary (a workspace, a library) leaves the stock engine.
        std::fs::remove_file(tmp.join("src/main.rs")).unwrap();
        assert_eq!(Entry::read(&world).unwrap().manifest, None);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_picture_is_the_way_in_and_the_first_tile_makes_a_world() {
        let scene = build(&state(5), 1280.0, 720.0);
        let [tw, th] = scene.grid.tile;
        assert!((th / tw - 1.25).abs() < 1e-4, "pictures are 4:5");
        // Anywhere on a world's picture lights it and opens it: there are no buttons to aim for.
        let [x, y] = scene.grid.at(tile_of(0));
        for p in [(x + 2.0, y + 2.0), (x + tw / 2.0, y + th / 2.0), (x + tw - 2.0, y + th - 2.0)] {
            let (hot, action) = scene.at(p);
            assert_eq!(hot, [Hot::Tile(tile_of(0))]);
            assert_eq!(action, Some(Action::Open(0)));
        }
        let [x, y] = scene.grid.at(0);
        assert_eq!(scene.at((x + tw / 2.0, y + th / 2.0)), (vec![Hot::Tile(0)], Some(Action::NewWorld)));
        assert_eq!((world_of(0), world_of(tile_of(3))), (None, Some(3)));
        // Every action on the page is a picture (or New world): one way in per world.
        assert_eq!(scene.hits.iter().filter(|h| matches!(h.action, Some(Action::Open(_)))).count(), 3);
        // Import is the one button of the hub's own: in the header, right of the title, clear of
        // the mosaic.
        let import = scene.hits.iter().find(|h| h.action == Some(Action::AddFolder)).expect("Import").rect;
        assert!(import[1] + import[3] <= GRID_TOP && (import[0] + import[2] - (1280.0 - PAGE)).abs() < 1e-3);
    }

    #[test]
    fn the_mosaic_fills_the_width_at_any_window_size() {
        // A wider window holds more pictures, not bigger ones.
        for (screen_w, cols) in [(1280.0, 4), (2560.0, 9), (900.0, 3), (800.0, 2), (640.0, 2), (2200.0, 8)] {
            let g = Grid::for_width(screen_w);
            assert_eq!(g.cols, cols, "{screen_w}");
            let right = g.at(g.cols - 1)[0] + g.tile[0];
            assert!((right - (screen_w - PAGE)).abs() < 0.01, "the last picture ends at the margin: {screen_w}");
        }
    }

    #[test]
    fn a_control_is_the_same_size_in_every_window() {
        let sizes = |w: f32, h: f32, scale: f32| {
            let mut s = state(3);
            s.removed = Some(Removed { name: "Lanterns".into(), root: "/p/0".into() });
            s.update_ready = true;
            let scene = build(&s, w, h);
            let layout = velay_ui::layout_world(
                &scene.world,
                &mut velay_ui::Fonts::default(),
                w * scale,
                h * scale,
                &mut |_| None,
            );
            assert!((layout.unit - scale).abs() < 1e-4, "a unit is a point: {w}x{h} at {scale}");
            // The title scrolls and the mosaic runs past the foot by design; the sheet must fit.
            for hit in scene.hits.iter().filter(|h| !matches!(h.hot, Hot::Tile(_))) {
                let [x, y, bw, bh] = hit.rect;
                assert!(x >= 0.0 && y >= 0.0 && x + bw <= w && y + bh <= h, "{w}x{h}: {hit:?}");
            }
            scene.hits.iter().filter(|h| !matches!(h.hot, Hot::Tile(_))).map(|h| [h.rect[2], h.rect[3]]).collect()
        };
        let usual: Vec<[f32; 2]> = sizes(1280.0, 720.0, 1.0);
        let [min_w, min_h] = crate::look::MIN_WINDOW;
        for (w, h, scale) in [(min_w, min_h, 2.0), (1280.0, 1400.0, 1.0), (2560.0, 1440.0, 2.0)] {
            assert_eq!(sizes(w, h, scale), usual, "{w}x{h} at {scale}");
        }
    }

    #[test]
    fn only_tiles_the_window_cuts_are_soft() {
        let g = Grid::for_width(1280.0);
        // In full view: sharp, whatever row it's on.
        assert_eq!(softness(GRID_TOP, g.tile[1], 720.0), 0.0);
        assert_eq!(softness(720.0 - g.tile[1], g.tile[1], 720.0), 0.0);
        // Cut by the foot or sliding under the title: softer the further it goes.
        let (a, b) = (
            softness(720.0 - g.tile[1] + 40.0, g.tile[1], 720.0),
            softness(720.0 - g.tile[1] + 120.0, g.tile[1], 720.0),
        );
        assert!(0.0 < a && a < b && b < 1.0, "{a} {b}");
        assert!(softness(-30.0, g.tile[1], 720.0) > 0.0 && softness(0.0, g.tile[1], 720.0) == 0.0);
        assert_eq!(softness(-g.tile[1], g.tile[1], 720.0), 1.0, "gone only when none of it is left");
        // A tile mostly gone can't be pressed.
        let s = state(9);
        let scene = build(&s, 1280.0, 720.0);
        for h in scene.hits.iter().filter(|h| matches!(h.hot, Hot::Tile(_))) {
            assert!(softness(h.rect[1], h.rect[3], 720.0) < 0.5);
        }
    }

    #[test]
    fn hover_eases_in_and_out_without_moving_the_tile() {
        let mut s = state(1);
        let rest = build(&s, 1280.0, 720.0).hits;
        assert!(s.ease(&[Hot::Tile(1)], 0.016), "still easing after one frame");
        assert!(s.glow(Hot::Tile(1)) > 0.1 && s.glow(Hot::Tile(1)) < 0.5);
        for _ in 0..60 {
            s.ease(&[Hot::Tile(1)], 0.016);
        }
        assert_eq!(s.glow(Hot::Tile(1)), 1.0);
        assert_eq!(build(&s, 1280.0, 720.0).hits, rest, "a lit picture leans, but its hot spot keeps its place");
        for _ in 0..60 {
            s.ease(&[], 0.016);
        }
        assert!(s.touch.glow.is_empty(), "settled hot spots are forgotten");
    }

    #[test]
    fn the_plate_names_the_world_only_under_the_pointer() {
        let texts = |s: &HubState| -> Vec<String> {
            let scene = build(s, 1280.0, 720.0);
            let view = scene.world.view::<UiText>();
            scene.world.entities().filter_map(|e| view.get(e).map(|t| t.text.clone())).collect()
        };
        let mut s = state(3);
        s.entries[0].name = "Lanterns".into();
        let rest = texts(&s);
        assert!(!rest.iter().any(|t| t == "Lanterns" || t == "Open"), "at rest, pictures only: {rest:?}");
        s.touch.glow.insert(Hot::Tile(tile_of(0)), 1.0);
        let lit = texts(&s);
        assert!(lit.iter().any(|t| t == "Lanterns") && lit.iter().any(|t| t == "Open"), "{lit:?}");
        // A failure says what happened where the name was.
        s.status[0] = Some(Status::Failed("Exit 1. See the terminal.".into()));
        let failed = texts(&s);
        assert!(failed.iter().any(|t| t == "Exit 1. See the terminal."), "{failed:?}");
        // A long name is cut to the plate, measured.
        s.status[0] = None;
        s.entries[0].name = "The Lanterns of the Northern Harbour and the Sea Beyond".into();
        let cut = texts(&s).into_iter().find(|t| t.starts_with("The Lanterns")).unwrap();
        assert!(cut.ends_with('…'), "{cut}");
    }

    #[test]
    fn rows_below_the_fold_are_reached_by_scrolling() {
        let s = state(9);
        let scene = build(&s, 1280.0, 720.0);
        assert!(scene.max_scroll > 0.0);
        assert!(!scene.hits.iter().any(|h| h.hot == Hot::Tile(9)));
        let scrolled = build(&HubState { scroll: scene.max_scroll, ..s.clone() }, 1280.0, 720.0);
        assert!(scrolled.hits.iter().any(|h| h.hot == Hot::Tile(9)));
    }

    #[test]
    fn a_press_sinks_and_springs_back_without_moving_hits() {
        let mut s = state(1);
        let rest = build(&s, 1280.0, 720.0).hits;
        s.press_down(Hot::Tile(1));
        assert_eq!(s.press(Hot::Tile(1)), 1.0);
        assert_eq!(build(&s, 1280.0, 720.0).hits, rest);
        let mut frames = 0;
        while s.ease(&[], 0.016) {
            frames += 1;
            assert!(frames < 60, "settles within a second");
        }
        assert!(s.touch.press.is_empty());
    }

    #[test]
    fn the_ground_follows_the_chosen_world_and_fades_between_them() {
        let mut g = Ground::default();
        g.choose(Some("a".into()));
        assert_eq!((g.from.clone(), g.t), (None, 1.0), "the first ground is simply there");
        g.choose(Some("a".into()));
        assert_eq!(g.t, 1.0, "choosing the same world again starts nothing");
        g.choose(None);
        assert_eq!(g.to, Some("a".into()), "with nothing chosen, the last ground stays");
        g.choose(Some("b".into()));
        assert_eq!((g.from.clone(), g.to.clone(), g.t), (Some("a".into()), Some("b".into()), 0.0));
        let mut frames = 0;
        while g.ease(1.0 / 60.0) {
            frames += 1;
        }
        assert!((16..=19).contains(&frames), "a 0.3 s cross-fade: {frames} frames");
        assert_eq!(g.from, None);
    }

    #[test]
    fn the_title_reads_over_any_worlds_ground() {
        // The ground is the page with a picture laid on it at GROUND. Over the worst picture for
        // each theme (black by day, white by night) the title, large text, keeps 3:1.
        fn lum(c: Rgba) -> f32 {
            let f = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
            0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
        }
        for (t, worst) in [(Theme::LIGHT, [0.0, 0.0, 0.0, 1.0]), (Theme::DARK, [1.0; 4])] {
            let ground = mix(hex(t.dawn[1], 1.0), worst, GROUND);
            let (a, b) = (lum(t.ink), lum(ground));
            let ratio = (a.max(b) + 0.05) / (a.min(b) + 0.05);
            assert!(ratio >= 3.0, "dark={}: {ratio}", t.dark);
        }
    }

    #[test]
    fn with_no_worlds_the_hub_offers_a_new_one_and_a_folder() {
        let scene = build(&state(0), 1280.0, 720.0);
        let new = scene.hits.iter().find(|h| h.action == Some(Action::NewWorld)).expect("the New world tile").rect;
        let add = scene.hits.iter().find(|h| h.action == Some(Action::AddFolder)).expect("Import").rect;
        assert!(add[1] + add[3] <= new[1], "Import sits in the header, above the tile");
        // While Restart is offered, the two stand side by side.
        let mut s = state(0);
        s.update_ready = true;
        let scene = build(&s, 1280.0, 720.0);
        let add = scene.hits.iter().find(|h| h.action == Some(Action::AddFolder)).expect("Import").rect;
        let restart = scene.hits.iter().find(|h| h.action == Some(Action::Restart)).expect("Restart").rect;
        assert!(add[0] + add[2] < restart[0]);
        let mut s = state(0);
        s.can_add_folder = false;
        assert!(!build(&s, 1280.0, 720.0).hits.iter().any(|h| h.action == Some(Action::AddFolder)));
    }

    #[test]
    fn a_world_taken_off_the_hub_keeps_its_files_and_comes_back() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_hide_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        project(&tmp.join("games/alpha"), "Alpha");
        project(&tmp.join("games/beta"), "Beta");
        project(&tmp.join("elsewhere/gamma"), "Gamma");
        let mut cfg = HubConfig::default();
        cfg.add_folder(&tmp.join("games"));
        cfg.touch_recent(&tmp.join("elsewhere/gamma"));
        let names = |cfg: &HubConfig| -> Vec<String> { discover(cfg).into_iter().map(|e| e.name).collect() };
        assert_eq!(names(&cfg), ["Gamma", "Alpha", "Beta"]);

        // One found in a folder, and one known only from having been opened.
        let alpha = cfg.hide(&tmp.join("games/alpha"));
        let gamma = cfg.hide(&tmp.join("elsewhere/gamma"));
        assert_eq!(names(&cfg), ["Beta"]);
        assert!(tmp.join("games/alpha/velay.json").is_file(), "taking a world off the hub deletes nothing");

        // Undo puts each back where it stood.
        cfg.unhide(&tmp.join("elsewhere/gamma"), gamma);
        cfg.unhide(&tmp.join("games/alpha"), alpha);
        assert_eq!(names(&cfg), ["Gamma", "Alpha", "Beta"]);

        // Opening a world taken off the hub brings it back too.
        cfg.hide(&tmp.join("games/beta"));
        cfg.touch_recent(&tmp.join("games/beta"));
        assert_eq!(names(&cfg), ["Beta", "Gamma", "Alpha"]);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn importing_a_folder_again_brings_back_the_worlds_taken_off_from_it() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_reimport_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        // A game's repository, with its world one level down, already imported once.
        project(&tmp.join("game/project"), "Alpha");
        project(&tmp.join("other/beta"), "Beta");
        let mut cfg = HubConfig::default();
        cfg.import(&tmp.join("game"));
        cfg.import(&tmp.join("other"));
        let names = |cfg: &HubConfig| -> Vec<String> { discover(cfg).into_iter().map(|e| e.name).collect() };
        assert_eq!(names(&cfg), ["Alpha", "Beta"]);

        cfg.hide(&tmp.join("game/project"));
        cfg.hide(&tmp.join("other/beta"));
        assert!(names(&cfg).is_empty());
        // The folder is still scanned, so importing it again must not be a no-op.
        cfg.import(&tmp.join("game"));
        assert_eq!(names(&cfg), ["Alpha"], "only worlds inside the imported folder come back");
        assert_eq!(cfg.folders.len(), 2, "a folder is listed once");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn after_a_removal_the_sheet_offers_the_trash_and_keeping_is_the_default() {
        let mut s = state(3);
        s.removed = Some(Removed { name: "Lanterns".into(), root: PathBuf::from("/p/0") });
        let scene = build(&s, 1280.0, 720.0);
        let sheet: Vec<Action> = scene
            .hits
            .iter()
            .filter_map(|h| match h.hot {
                Hot::Sheet(a) => Some(a),
                _ => None,
            })
            .collect();
        assert_eq!(sheet, [Action::KeepFiles, Action::Trash, Action::UndoRemove]);
        // The sheet sits over the mosaic: what's under a button is the button.
        let keep = scene.hits.iter().find(|h| h.hot == Hot::Sheet(Action::KeepFiles)).unwrap().rect;
        assert_eq!(scene.at((keep[0] + 4.0, keep[1] + 4.0)).1, Some(Action::KeepFiles));
        // No Trash to offer where there's none to use.
        s.can_trash = false;
        let scene = build(&s, 1280.0, 720.0);
        assert!(!scene.hits.iter().any(|h| h.hot == Hot::Sheet(Action::Trash)));
    }

    #[test]
    fn renaming_a_world_keeps_the_rest_of_its_settings() {
        let tmp = std::env::temp_dir().join(format!("velay_hub_rename_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        project(&tmp, "World 2");
        let path = tmp.join("velay.json");
        let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        cfg["export"] = serde_json::json!({"icon": "assets/icon.png"});
        std::fs::write(&path, cfg.to_string()).unwrap();
        rename_world(&tmp, "Lanterns").unwrap();
        assert_eq!(Entry::read(&tmp).unwrap().name, "Lanterns");
        let after: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["export"]["icon"], "assets/icon.png", "settings the hub doesn't know are kept");
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_name_being_typed_shows_on_its_picture() {
        let texts = |s: &HubState| -> Vec<String> {
            let scene = build(s, 1280.0, 720.0);
            let view = scene.world.view::<UiText>();
            scene.world.entities().filter_map(|e| view.get(e).map(|t| t.text.clone())).collect()
        };
        let mut s = state(3);
        s.renaming = Some((1, "Lant".into()));
        let shown = texts(&s);
        assert!(shown.iter().any(|t| t == "Lant"), "the draft, with no pointer on it: {shown:?}");
        // The shade is clear at the top and deepest at the foot, with no step in between.
        let img = paint_shade(4, 256);
        let a = |y: u32| img.get_pixel(1, y).0[3] as i32;
        assert!(a(0) <= 1 && a(255) > 200, "{} .. {}", a(0), a(255));
        assert!((1..256).all(|y| a(y) + 2 >= a(y - 1)), "it only deepens going down");
        assert!(!shown.iter().any(|t| t == "Open"), "no Open while typing: {shown:?}");
    }

    #[test]
    fn new_world_makes_the_next_unused_project() {
        let base = std::env::temp_dir().join(format!("velay_hub_new_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let first = create_world(&base).unwrap();
        let second = create_world(&base).unwrap();
        assert_eq!(first.file_name().unwrap(), "World");
        assert_eq!(second.file_name().unwrap(), "World 2");
        assert_eq!(Project::open(&second).unwrap().config.name, "World 2");
        let mut cfg = HubConfig::default();
        cfg.add_folder(&base);
        assert_eq!(discover(&cfg).len(), 2);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn a_replaced_app_offers_to_restart() {
        let exe = std::env::temp_dir().join(format!("velay_hub_exe_{}", std::process::id()));
        std::fs::write(&exe, b"old").unwrap();
        let launched = std::fs::metadata(&exe).unwrap().modified().unwrap();
        assert!(!replaced_since(&exe, launched), "unchanged: nothing to offer");
        // The app is rebuilt while this copy runs.
        let later = launched + std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(&exe).unwrap().set_modified(later).unwrap();
        assert!(replaced_since(&exe, launched));
        std::fs::remove_file(&exe).unwrap();
        assert!(!replaced_since(&exe, launched), "a missing file isn't an update");

        // The button appears only then, clear of the others.
        let mut st = state(3);
        assert!(!build(&st, 1280.0, 720.0).hits.iter().any(|h| h.action == Some(Action::Restart)));
        st.update_ready = true;
        let scene = build(&st, 1280.0, 720.0);
        let restart = scene.hits.iter().find(|h| h.action == Some(Action::Restart)).expect("Restart to update").rect;
        for other in scene.hits.iter().filter(|h| matches!(h.hot, Hot::Tile(_))) {
            assert!(restart[1] + restart[3] <= other.rect[1], "Restart sits over the mosaic, clear of {:?}", other.hot);
        }
    }

    #[test]
    fn restart_relaunches_with_the_same_arguments() {
        // Started as `velay hub ~/Games`, the new copy must open the hub too, not print help.
        let c = relaunch(Path::new("/bin/velay"), ["hub".into(), "/games".into()]);
        assert_eq!(c.get_program(), "/bin/velay");
        assert_eq!(c.get_args().collect::<Vec<_>>(), ["hub", "/games"]);
    }
}
