//! `velay hub`: a window listing your projects, each with a thumbnail and Play / View buttons.
//!
//! The hub is itself a Velay world: screen-space `UiPanel` / `UiText` / `UiImage` entities drawn by
//! the normal renderer, rebuilt every frame from the hub's state (it is a few dozen entities).
//! Projects come from folders saved in `$VELAY_HOME/hub.json` (scanned two levels deep) and from
//! the projects most recently opened with `velay play`, `view` or `new`. A game opens as a child
//! process: projects with their own binary (a `Cargo.toml` with `src/main.rs` at the project
//! root) run through `cargo run`, so their Rust systems are in; the rest run on the stock engine.
//!
//! Each game is one window. The game opens in the hub's place, the hub hides once the game's
//! first frame is on screen (until then it shows the game opening, which may be a build), and it
//! comes back when the last game closes. ⌘⇧N in any game or studio window brings the hub back to
//! open another project alongside, as many as the machine can carry; closing the hub then only
//! hides it again.

use crate::look::{
    BODY, BUTTON, BUTTON_S, Button, CAPTION, DISPLAY, HEADING, PAGE, R_CARD, R_PICTURE, R_SHEET, Rgba, SINK, SMALL,
    TEXT, Theme, Touch, VOICE, alpha, button, hex, mix, rest_shadow, shadow, spawn_ui,
};
use crate::window::{FramePacer, Gfx, HUB_FRAME, HUB_READY, HUB_SHOW};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use velay_core::{UiAlign, UiAnchor, UiImage, UiPanel, UiText, World};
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

    /// Moves `root` to the front of the recent list.
    pub fn touch_recent(&mut self, root: &Path) {
        let root = absolute(root);
        self.recent.retain(|r| r != &root);
        self.recent.insert(0, root);
        self.recent.truncate(RECENT_MAX);
    }
}

/// Records `root` as recently opened, so the hub lists it. Best effort: a failure only logs.
pub fn remember(root: &Path) {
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
    /// The picture on its card, if the project has one.
    pub thumbnail: Option<PathBuf>,
    /// The project's own game binary (its `Cargo.toml`), run in place of the stock engine.
    pub manifest: Option<PathBuf>,
}

impl Entry {
    fn read(root: &Path) -> Option<Entry> {
        let project = Project::open(root).ok()?;
        let manifest = root.join("Cargo.toml");
        let own_binary = manifest.exists()
            && (root.join("src/main.rs").exists()
                || std::fs::read_to_string(&manifest).is_ok_and(|m| m.contains("[[bin]]")));
        Some(Entry {
            root: root.to_path_buf(),
            name: project.config.name,
            thumbnail: thumbnail(root),
            manifest: own_binary.then_some(manifest),
        })
    }

    /// The command that opens this project with `verb` (`play` or `view`).
    pub fn command(&self, verb: Verb) -> Result<Command> {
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
                c.args(["run", "--quiet", "--manifest-path"]).arg(manifest).arg("--");
                c
            }
            None => Command::new(std::env::current_exe().context("finding the velay binary")?),
        };
        cmd.arg(verb.arg()).arg("--project").arg(&self.root).current_dir(&self.root);
        Ok(cmd)
    }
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

/// A project's picture: `.velay/thumbnail.png`, `thumbnail.png`, the first PNG in
/// `screenshots/` (by name), or the export icon.
fn thumbnail(root: &Path) -> Option<PathBuf> {
    for p in [".velay/thumbnail.png", "thumbnail.png"] {
        if root.join(p).is_file() {
            return Some(root.join(p));
        }
    }
    if let Ok(dir) = std::fs::read_dir(root.join("screenshots")) {
        let mut shots: Vec<PathBuf> = dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
            .collect();
        shots.sort();
        if let Some(first) = shots.into_iter().next() {
            return Some(first);
        }
    }
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("velay.json")).ok()?).ok()?;
    let icon = root.join(cfg["export"]["icon"].as_str()?);
    icon.is_file().then_some(icon)
}

/// Every project the hub knows: recent ones first (most recent first), then the rest found in
/// the folders, by name. Projects that no longer exist are left out.
pub fn discover(cfg: &HubConfig) -> Vec<Entry> {
    let mut roots: Vec<PathBuf> = cfg.recent.iter().filter(|r| r.join("velay.json").is_file()).cloned().collect();
    let mut found = Vec::new();
    for folder in &cfg.folders {
        scan(folder, 2, &mut found);
    }
    found.sort();
    roots.extend(found);
    let mut seen = std::collections::BTreeSet::new();
    let mut entries: Vec<Entry> =
        roots.iter().map(|r| absolute(r)).filter(|r| seen.insert(r.clone())).filter_map(|r| Entry::read(&r)).collect();
    // Recent ones keep their order; the folder finds after them sort by name.
    let recent = cfg.recent.iter().filter(|r| r.join("velay.json").is_file()).count().min(entries.len());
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

/// What a card's buttons do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verb {
    Play,
    View,
    /// Build with the AI: the studio (the game, the sphere, voice).
    Build,
}

impl Verb {
    fn arg(self) -> &'static str {
        match self {
            Verb::Play => "play",
            Verb::View => "view",
            Verb::Build => "studio",
        }
    }
}

/// Something the pointer can press.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    /// Open project `.0` with `.1`.
    Open(usize, Verb),
    /// Ask for another folder to look in (the system folder picker).
    AddFolder,
    /// Make a new, empty world and open it in the studio.
    NewWorld,
    /// Start the newer app on disk and close this one.
    Restart,
}

/// Something that lights up under the pointer. Each eases in and out on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Hot {
    Card(usize),
    Button(usize, Verb),
    AddFolder,
    NewWorld,
    Restart,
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

/// What a card says about its game.
#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    /// Started with this verb; its window isn't up yet (a project with its own binary builds
    /// first).
    Opening(Verb),
    /// Running with this verb, in its own window.
    Open(Verb),
    /// The last run failed; the message says how.
    Failed(String),
}

// ----- Look -----
//
// The hub draws from Velay's one look (`crate::look`): a quiet page, one title
// in Velay's light voice over regular text, glass cards with a faint rim and a soft shadow, one
// gold that only appears where the pointer is, and a filled capsule for the primary action.
// Nothing glows in colour; the glass never scales.
//
// Speed rides on that stillness: hover answers in 0.12 s, a press sinks on the frame it lands,
// and the keyboard runs the whole hub (arrows choose, Return plays, V views). A chosen world's
// picture comes a little toward you, so the choice is seen before it's read.

const CARD_W: f32 = 264.0;
const PAD: f32 = 12.0;
const THUMB: [f32; 2] = [CARD_W - 2.0 * PAD, 135.0];
const CARD_H: f32 = 252.0;
const GAP: f32 = 20.0;
const GRID_TOP: f32 = 116.0;
/// How much a lit card's picture grows toward the viewer.
const LEAN: f32 = 0.035;

/// Everything the hub draws from.
#[derive(Clone)]
pub struct HubState {
    pub entries: Vec<Entry>,
    pub status: Vec<Option<Status>>,
    /// How lit and how pressed each hot spot is, eased.
    pub touch: Touch<Hot>,
    pub scroll: f32,
    pub theme: Theme,
    /// The dawn picture for the current theme.
    pub backdrop: Option<PathBuf>,
    /// Whether the system folder picker is available (the Add folder button).
    pub can_add_folder: bool,
    /// The app on disk is newer than the one running: offer to restart into it.
    pub update_ready: bool,
}

impl HubState {
    fn glow(&self, h: Hot) -> f32 {
        self.touch.glow(h)
    }

    fn press(&self, h: Hot) -> f32 {
        self.touch.press(h)
    }

    /// Presses `h` (and its card, for a button): it sinks now and springs back as it eases.
    pub fn press_down(&mut self, h: Hot) {
        self.touch.press_down(h);
        if let Hot::Button(i, _) = h {
            self.touch.press_down(Hot::Card(i));
        }
    }

    /// Eases every hot spot toward lit (if in `hot`) or unlit over `dt` seconds. Returns
    /// whether anything is still moving.
    pub fn ease(&mut self, hot: &[Hot], dt: f32) -> bool {
        self.touch.ease(hot, dt)
    }
}

/// A frame of the hub: its world and its hot spots.
pub struct Scene {
    pub world: World,
    /// Later hits sit on top of earlier ones (buttons over their card).
    pub hits: Vec<Hit>,
    /// How far the grid can scroll.
    pub max_scroll: f32,
    /// Cards per row (for moving between them with the arrow keys).
    pub cols: usize,
}

/// Where card `i` sits in the unscrolled grid: its top edge, in UI units.
fn card_top(i: usize, cols: usize) -> f32 {
    GRID_TOP + (i / cols.max(1)) as f32 * (CARD_H + GAP)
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

/// Lays out the hub for a `width`×`height` pixel window.
pub fn build(state: &HubState, width: u32, height: u32) -> Scene {
    let t = &state.theme;
    let mut world = World::new();
    let screen_w = 720.0 * width as f32 / height.max(1) as f32;
    let mut hits = Vec::new();

    match &state.backdrop {
        Some(bg) => {
            spawn_ui(
                &mut world,
                None,
                UiImage {
                    texture: bg.to_string_lossy().into_owned(),
                    anchor: UiAnchor::TopLeft,
                    size: [screen_w, 720.0],
                    z: -100,
                    ..Default::default()
                },
            );
        }
        None => {
            let c = hex(t.dawn[1], 1.0);
            spawn_ui(&mut world, None, UiPanel { size: [0.0, 0.0], color: c, z: -100, ..Default::default() });
        }
    }

    // Header: the title and count on the left, Add folder on the right.
    spawn_ui(
        &mut world,
        None,
        top_left(PAGE, 26.0, UiText { font: VOICE.into(), ..label("Your worlds", DISPLAY, t.ink) }),
    );
    let n = state.entries.len();
    let count = match n {
        0 => String::new(),
        1 => "1 world  ·  Return to play".into(),
        n => format!("{n} worlds  ·  Arrow keys to choose, Return to play"),
    };
    spawn_ui(&mut world, None, top_left(PAGE, 72.0, label(&count, SMALL, t.text2())));
    {
        // Always there, with or without worlds: next to Add folder when that shows, else in its place.
        let shift = if state.can_add_folder && n > 0 { 128.0 } else { 0.0 };
        let rect = [screen_w - PAGE - 116.0 - shift, 30.0, 116.0, BUTTON];
        rest_shadow(&mut world, t, rect, BUTTON / 2.0, 40);
        let lit = state.glow(Hot::NewWorld);
        button(&mut world, None, t, Button { rect, text: "New world", primary: true, lit, z: 41 });
        hits.push(Hit { rect, hot: Hot::NewWorld, action: Some(Action::NewWorld) });
    }
    if state.update_ready {
        // A window left open keeps running the old app after an update; closing the window
        // doesn't quit it. Say so, and make switching one click.
        let taken = if state.can_add_folder && n > 0 { 256.0 } else { 128.0 };
        let rect = [screen_w - PAGE - taken - 172.0, 30.0, 172.0, BUTTON];
        rest_shadow(&mut world, t, rect, BUTTON / 2.0, 40);
        let lit = state.glow(Hot::Restart);
        button(&mut world, None, t, Button { rect, text: "Restart to update", primary: false, lit, z: 41 });
        hits.push(Hit { rect, hot: Hot::Restart, action: Some(Action::Restart) });
    }
    if state.can_add_folder && n > 0 {
        let rect = [screen_w - PAGE - 116.0, 30.0, 116.0, BUTTON];
        rest_shadow(&mut world, t, rect, BUTTON / 2.0, 40);
        let lit = state.glow(Hot::AddFolder);
        button(&mut world, None, t, Button { rect, text: "Add folder…", primary: false, lit, z: 41 });
        hits.push(Hit { rect, hot: Hot::AddFolder, action: Some(Action::AddFolder) });
    }
    if !state.can_add_folder {
        spawn_ui(
            &mut world,
            None,
            UiText {
                anchor: UiAnchor::BottomLeft,
                align: UiAlign::Left,
                offset: [PAGE, -20.0],
                z: 50,
                ..label("Look in another folder:  velay hub <folder>", CAPTION, t.text3())
            },
        );
    }

    if n == 0 {
        // One glass panel in the middle: what this is, and the way forward.
        let size = [520.0, if state.can_add_folder { 212.0 } else { 168.0 }];
        let rect = [(screen_w - size[0]) / 2.0, (720.0 - size[1]) / 2.0, size[0], size[1]];
        rest_shadow(&mut world, t, rect, R_SHEET, 5);
        let p = spawn_ui(
            &mut world,
            None,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0], rect[1]],
                size,
                color: t.card,
                corner_radius: R_SHEET,
                border_width: 1.0,
                border_color: t.rim,
                z: 10,
                ..Default::default()
            },
        );
        spawn_ui(
            &mut world,
            Some(p),
            UiText {
                anchor: UiAnchor::Top,
                offset: [0.0, 40.0],
                font: VOICE.into(),
                ..label("No worlds here yet", HEADING, t.ink)
            },
        );
        let how = if state.can_add_folder {
            "Show the hub where your Velay projects live, or begin one with  velay new <folder>."
        } else {
            "Show the hub where your Velay projects live with  velay hub <folder>,  or begin one with  velay new <folder>."
        };
        spawn_ui(
            &mut world,
            Some(p),
            UiText {
                anchor: UiAnchor::Top,
                offset: [0.0, 88.0],
                max_width: 440.0,
                line_height: 1.45,
                ..label(how, SMALL, t.text2())
            },
        );
        if state.can_add_folder {
            let b = [rect[0] + (size[0] - 136.0) / 2.0, rect[1] + size[1] - 40.0 - BUTTON, 136.0, BUTTON];
            let lit = state.glow(Hot::AddFolder);
            button(&mut world, None, t, Button { rect: b, text: "Add folder…", primary: true, lit, z: 20 });
            hits.push(Hit { rect: b, hot: Hot::AddFolder, action: Some(Action::AddFolder) });
        }
        return Scene { world, hits, max_scroll: 0.0, cols: 1 };
    }

    let cols = (((screen_w - 2.0 * PAGE + GAP) / (CARD_W + GAP)).floor() as usize).max(1);
    let rows = n.div_ceil(cols);
    let content_bottom = GRID_TOP + rows as f32 * (CARD_H + GAP) - GAP + PAGE;
    let max_scroll = (content_bottom - 720.0).max(0.0);

    for (i, entry) in state.entries.iter().enumerate() {
        let x = PAGE + (i % cols) as f32 * (CARD_W + GAP);
        let y = card_top(i, cols) - state.scroll;
        // Cards scrolled up past the header, or cut off by the bottom edge, dissolve instead of
        // sliding under the title or ending in a hard cut.
        let top = ((y - (GRID_TOP - 96.0)) / 96.0).clamp(0.0, 1.0);
        let bottom = (((720.0 - y) / CARD_H - 0.3) / 0.7).clamp(0.0, 1.0);
        let fade = top.min(bottom * bottom);
        if fade <= 0.0 {
            continue;
        }
        let lit = state.glow(Hot::Card(i));
        // Hits stay where the card rests; only the drawing sinks when pressed.
        let rect = [x, y, CARD_W, CARD_H];
        let sink = SINK * state.press(Hot::Card(i));
        let drawn = [x, y + sink, CARD_W, CARD_H];
        // The shadow is soft at rest, deeper under the pointer, and tight when the card is
        // pressed into the page.
        let pressed = sink / SINK;
        shadow(
            &mut world,
            drawn,
            R_CARD,
            (0.08 + 0.06 * lit) * t.shadow * fade,
            (12.0 + 6.0 * lit) * (1.0 - 0.6 * pressed),
            (4.0 + 4.0 * lit) * (1.0 - 0.75 * pressed),
            5,
        );
        let card = spawn_ui(
            &mut world,
            None,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [drawn[0], drawn[1]],
                size: [CARD_W, CARD_H],
                color: mix(t.card, t.card_hover, lit),
                corner_radius: R_CARD,
                border_width: 1.0 + lit,
                border_color: mix(t.rim, alpha(t.gold, 0.6), lit),
                opacity: fade,
                z: 10,
                ..Default::default()
            },
        );

        // The picture sits bare on the card, never tinted, and leans toward you when the card is
        // chosen. A world without one shows a piece of the dawn with its initial.
        let grow = [THUMB[0] * LEAN * lit, THUMB[1] * LEAN * lit];
        let thumb = spawn_ui(
            &mut world,
            Some(card),
            UiImage {
                texture: entry
                    .thumbnail
                    .as_ref()
                    .or(state.backdrop.as_ref())
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                anchor: UiAnchor::TopLeft,
                offset: [PAD - grow[0] / 2.0, PAD - grow[1] / 2.0],
                size: [THUMB[0] + grow[0], THUMB[1] + grow[1]],
                corner_radius: R_PICTURE,
                ..Default::default()
            },
        );
        if entry.thumbnail.is_none() {
            let initial: String =
                entry.name.chars().find(|c| c.is_alphanumeric()).unwrap_or('V').to_uppercase().collect();
            // The initial is a picture, not a line of text: it stands in for the thumbnail.
            world.insert(thumb, UiText { font: VOICE.into(), ..label(&initial, 56.0, alpha(t.ink, 0.5)) });
        }
        let pill = match state.status.get(i).and_then(|s| s.as_ref()) {
            Some(Status::Opening(Verb::Play) | Status::Open(Verb::Play)) => Some(("Playing", t.good)),
            Some(Status::Opening(Verb::View) | Status::Open(Verb::View)) => Some(("Viewing", t.good)),
            Some(Status::Opening(Verb::Build) | Status::Open(Verb::Build)) => Some(("Building", t.good)),
            Some(Status::Failed(_)) => Some(("Closed with an error", t.trouble)),
            None => None,
        };
        if let Some((text, fill)) = pill {
            // Status pills: a solid pastel, a fine white stroke, night lettering.
            let lettering = UiText { font: crate::look::CONTROL.into(), ..label(text, CAPTION, crate::look::NIGHT) };
            let w = crate::look::measure(&lettering)[0] + 20.0;
            let p = spawn_ui(
                &mut world,
                Some(card),
                UiPanel {
                    anchor: UiAnchor::TopLeft,
                    offset: [PAD + 8.0, PAD + 8.0],
                    size: [w, 20.0],
                    color: fill,
                    corner_radius: 10.0,
                    border_width: 0.5,
                    border_color: [1.0, 1.0, 1.0, 0.35],
                    ..Default::default()
                },
            );
            world.insert(p, lettering);
        }

        let name_y = PAD + THUMB[1] + 12.0;
        let width = CARD_W - 2.0 * PAD;
        spawn_ui(
            &mut world,
            Some(card),
            top_left(PAD, name_y, label(&one_line(&entry.name, BODY, width), BODY, t.ink)),
        );
        let meta = match state.status.get(i).and_then(|s| s.as_ref()) {
            Some(Status::Failed(msg)) => msg.clone(),
            Some(Status::Opening(_)) => "Opening…".into(),
            Some(Status::Open(_)) => "In its own window".into(),
            None => short_path(&entry.root),
        };
        let meta_y = name_y + BODY * 1.25 + 4.0;
        spawn_ui(
            &mut world,
            Some(card),
            top_left(PAD, meta_y, label(&one_line(&meta, CAPTION, width), CAPTION, t.text2())),
        );

        // The card is one hot spot (it lights as a whole, wherever the pointer is on it) and
        // clicking it plays; its buttons sit on top.
        if fade > 0.5 {
            hits.push(Hit { rect, hot: Hot::Card(i), action: Some(Action::Open(i, Verb::Play)) });
        }
        let bw = (width - 16.0) / 3.0;
        for (k, verb) in [Verb::Play, Verb::Build, Verb::View].into_iter().enumerate() {
            let bx = PAD + k as f32 * (bw + 8.0);
            let by = CARD_H - PAD - BUTTON_S;
            let text = match verb {
                Verb::Play => "Play",
                Verb::View => "View",
                Verb::Build => "Build",
            };
            let lit = state.glow(Hot::Button(i, verb));
            let primary = verb == Verb::Play;
            // A pressed button sinks a little further than its card.
            let by_drawn = by + SINK * 0.5 * state.press(Hot::Button(i, verb));
            let r = [bx, by_drawn, bw, BUTTON_S];
            button(&mut world, Some(card), t, Button { rect: r, text, primary, lit, z: 0 });
            if fade > 0.5 {
                let rect = [x + bx, y + by, bw, BUTTON_S];
                hits.push(Hit { rect, hot: Hot::Button(i, verb), action: Some(Action::Open(i, verb)) });
            }
        }
    }
    Scene { world, hits, max_scroll, cols }
}

/// `path` with the home folder written as `~`.
fn tilde(path: &Path) -> String {
    match std::env::var_os("HOME").and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// The last two parts of a project's path (`games/my_game`), with `…/` if there's more.
fn short_path(p: &Path) -> String {
    let parts: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    let tail = parts[parts.len().saturating_sub(2)..].join("/");
    if parts.len() > 2 { format!("…/{tail}") } else { tail }
}

/// Paints the theme's dawn: a still vertical gradient through three stops (top, middle,
/// bottom), dithered so it never bands. Only the height matters; it's stretched to the window.
pub fn paint_backdrop(theme: &Theme, width: u32, height: u32) -> image::RgbaImage {
    let stops = theme.dawn.map(|c| hex(c, 1.0));
    image::RgbaImage::from_fn(width, height, |px, py| {
        let v = (py as f32 + 0.5) / height as f32;
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let c = if v < 0.5 { mix(stops[0], stops[1], s(v / 0.5)) } else { mix(stops[1], stops[2], s((v - 0.5) / 0.5)) };
        let mut x = px.wrapping_mul(0x9E37_79B9) ^ py.wrapping_mul(0x85EB_CA6B);
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^= x >> 12;
        let d = ((x & 0xFF) as f32 / 255.0 - 0.5) / 255.0;
        let to8 = |x: f32| ((x + d).clamp(0.0, 1.0) * 255.0).round() as u8;
        image::Rgba([to8(c[0]), to8(c[1]), to8(c[2]), 255])
    })
}

/// The theme's backdrop PNG under `$VELAY_HOME/hub/`, painted on first use.
fn backdrop(theme: &Theme) -> Option<PathBuf> {
    // Bump the version when `paint_backdrop` or the stops change, so an old picture isn't reused.
    let name = if theme.dark { "dawn-dark-v5.png" } else { "dawn-light-v5.png" };
    let path = velay_platform::velay_home().join("hub").join(name);
    if !path.is_file() {
        let img = paint_backdrop(theme, 512, 1440);
        let saved =
            std::fs::create_dir_all(path.parent()?).map_err(anyhow::Error::from).and_then(|_| Ok(img.save(&path)?));
        if let Err(e) = saved {
            log::warn!("could not save the hub backdrop: {e:#}");
            return None;
        }
    }
    Some(path)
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
        let script = "POSIX path of (choose folder with prompt \"Choose a folder with your Velay projects\")";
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
    verb: Verb,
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

    /// What its card says.
    fn status(&self) -> Status {
        if self.shown() { Status::Open(self.verb) } else { Status::Opening(self.verb) }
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
    /// The pointer in UI units, or `None` when it's outside the window.
    cursor: Option<(f32, f32)>,
    /// The chosen card: the last one pointed at, or moved to with the arrow keys.
    focus: usize,
    /// Whether the keyboard is driving (the chosen card stays lit without the pointer on it).
    /// Moving the pointer hands control back.
    keyboard: bool,
    cols: usize,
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
    /// File ▸ New World and Add Folder… in the menu bar.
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
    }

    fn set_theme(&mut self, dark: bool) {
        let theme = if dark { Theme::DARK } else { Theme::LIGHT };
        if theme != self.state.theme {
            self.state.backdrop = backdrop(&theme);
            self.state.theme = theme;
        }
    }

    fn act(&mut self, action: Action) {
        match action {
            Action::AddFolder => {
                if self.picking.is_none() {
                    self.picking = Some(pick_folder());
                }
            }
            Action::Open(index, verb) => self.open(index, verb),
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
                    self.open(i, Verb::Build);
                }
            }
            Err(e) => log::error!("couldn't make a new world: {e:#}"),
        }
    }

    fn open(&mut self, index: usize, verb: Verb) {
        let Some(entry) = self.state.entries.get(index) else { return };
        if self.running.iter().any(|r| r.index == index && r.verb == verb) {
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
        let spawned = entry.command(verb).and_then(|mut c| {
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
                self.running.push(Running { index, verb, child, log: log.map(|(p, _)| p), ready });
                remember(&entry.root);
                self.cfg = HubConfig { recent: HubConfig::load().recent, ..self.cfg.clone() };
                Status::Opening(verb)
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
                self.cfg.add_folder(&dir);
                if let Err(e) = self.cfg.save() {
                    log::warn!("could not save the hub's folders: {e:#}");
                }
                self.refresh();
            }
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
        let (w, h) = g.size();
        // Hover is decided against the layout as it stands (cards never move under the pointer),
        // then eased; the frame is built from the eased values.
        let scene = build(&self.state, w, h);
        let (mut hot, action) =
            if self.keyboard { Default::default() } else { self.cursor.map(|c| scene.at(c)).unwrap_or_default() };
        g.window.set_cursor(if action.is_some() { CursorIcon::Pointer } else { CursorIcon::Default });
        if let Some(i) = hot.iter().find_map(|h| if let Hot::Card(i) = h { Some(*i) } else { None }) {
            self.focus = i;
        }
        if self.keyboard && self.focus < self.state.entries.len() {
            hot.push(Hot::Card(self.focus));
        }
        self.state.ease(&hot, dt);
        let scene = build(&self.state, w, h);
        if let Some(g) = self.gfx.as_mut() {
            let drawn = g.draw(&scene.world, &View::for_world(&scene.world));
            self.pacer.drawn(drawn, std::time::Instant::now());
        }
        self.scene_hits = scene.hits;
        self.max_scroll = scene.max_scroll;
        self.cols = scene.cols;
        self.state.scroll = self.state.scroll.clamp(0.0, self.max_scroll);
    }

    fn click(&mut self) {
        let Some(p) = self.cursor else { return };
        let Some(hit) = self.scene_hits.iter().rev().find(|h| h.contains(p)).copied() else { return };
        self.state.press_down(hit.hot);
        if let Some(a) = hit.action {
            self.act(a);
        }
    }

    /// The keyboard: arrows choose a card (scrolling it into view), Return plays it, V views it.
    fn key(&mut self, code: KeyCode) {
        let n = self.state.entries.len();
        if n == 0 {
            if code == KeyCode::Enter && self.state.can_add_folder {
                self.act(Action::AddFolder);
            }
            return;
        }
        let cols = self.cols.max(1);
        let i = self.focus.min(n - 1);
        // The first key only shows which card is chosen; after that, keys move or act.
        if !self.keyboard {
            self.keyboard = true;
            if matches!(code, KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown) {
                return;
            }
        }
        let next = match code {
            KeyCode::ArrowLeft => i.saturating_sub(1),
            KeyCode::ArrowRight => (i + 1).min(n - 1),
            KeyCode::ArrowUp => i.saturating_sub(cols),
            KeyCode::ArrowDown => (i + cols).min(n - 1),
            KeyCode::Enter | KeyCode::NumpadEnter => {
                self.state.press_down(Hot::Button(i, Verb::Play));
                return self.open(i, Verb::Play);
            }
            KeyCode::KeyV => {
                self.state.press_down(Hot::Button(i, Verb::View));
                return self.open(i, Verb::View);
            }
            KeyCode::KeyB => {
                self.state.press_down(Hot::Button(i, Verb::Build));
                return self.open(i, Verb::Build);
            }
            _ => return,
        };
        self.focus = next;
        // Keep the chosen card in view.
        let top = card_top(next, cols);
        let s = &mut self.state.scroll;
        *s = s.min(top - GRID_TOP).max(top + CARD_H + PAGE - 720.0).clamp(0.0, self.max_scroll);
    }
}

impl ApplicationHandler for HubApp {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            match Gfx::new(el, "Velay", None) {
                Ok(g) => {
                    let dark = g.window.theme() == Some(winit::window::Theme::Dark);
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
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape => self.close(el),
                        _ => self.key(code),
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let h = self.gfx.as_ref().map(|g| g.size().1).unwrap_or(720).max(1) as f32;
                let unit = 720.0 / h;
                let p = (position.x as f32 * unit, position.y as f32 * unit);
                // A real move (not the synthetic one some systems send after a key) hands control
                // back to the pointer.
                if self.cursor.is_some_and(|c| (c.0 - p.0).abs() + (c.1 - p.1).abs() > 2.0) {
                    self.keyboard = false;
                }
                self.cursor = Some(p);
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => self.click(),
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 48.0,
                    MouseScrollDelta::PixelDelta(p) => {
                        let h = self.gfx.as_ref().map(|g| g.size().1).unwrap_or(720).max(1) as f32;
                        p.y as f32 * 720.0 / h
                    }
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

/// How `velay hub --capture` renders: the output PNG, its size, the theme, and whether the
/// first card is shown under the pointer.
pub struct Capture<'a> {
    pub out: &'a Path,
    pub width: u32,
    pub height: u32,
    pub dark: bool,
    pub hover: bool,
}

/// `velay hub [DIR...]`: saves any folders given, then opens the hub window (or, with
/// `capture`, renders one frame of it to a PNG and exits).
pub fn run(folders: &[PathBuf], capture: Option<Capture>) -> Result<()> {
    let mut cfg = HubConfig::load();
    if !folders.is_empty() {
        for f in folders {
            anyhow::ensure!(f.is_dir(), "{} is not a folder", f.display());
            cfg.add_folder(f);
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
        backdrop: backdrop(&theme),
        theme,
        can_add_folder: folder_picker_available(),
        update_ready: false,
    };
    if let Some(c) = capture {
        if c.hover {
            state.touch.glow.insert(Hot::Card(0), 1.0);
            state.touch.glow.insert(Hot::Button(0, Verb::Play), 1.0);
        }
        let scene = build(&state, c.width, c.height);
        let gpu = velay_render::Gpu::headless()?;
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
                thumbnail: None,
                manifest: None,
            })
            .collect();
        HubState {
            status: vec![None; entries.len()],
            entries,
            touch: Default::default(),
            scroll: 0.0,
            theme: Theme::LIGHT,
            backdrop: None,
            can_add_folder: true,
            update_ready: false,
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
        std::fs::create_dir_all(tmp.join("screenshots")).unwrap();
        std::fs::write(tmp.join("screenshots/02_b.png"), b"").unwrap();
        std::fs::write(tmp.join("screenshots/01_a.png"), b"").unwrap();
        let e = Entry::read(&tmp).unwrap();
        assert_eq!(e.manifest, Some(tmp.join("Cargo.toml")));
        assert_eq!(e.thumbnail, Some(tmp.join("screenshots/01_a.png")));
        let cmd = e.command(Verb::Play).unwrap();
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args[..3], ["run", "--quiet", "--manifest-path"]);
        assert!(args.ends_with(&["play".into(), "--project".into(), tmp.to_string_lossy().into_owned()]));
        // Build opens the studio: building by voice without a terminal.
        let args: Vec<String> =
            e.command(Verb::Build).unwrap().get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.ends_with(&["studio".into(), "--project".into(), tmp.to_string_lossy().into_owned()]));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn a_card_lights_as_a_whole_and_its_buttons_act() {
        let scene = build(&state(5), 1280, 720);
        // Anywhere on the first card lights it, including the gap between its buttons, where
        // the old layout had no hot spot (and hover flickered).
        let play = scene.hits.iter().find(|h| h.hot == Hot::Button(0, Verb::Play)).unwrap().rect;
        let view = scene.hits.iter().find(|h| h.hot == Hot::Button(0, Verb::View)).unwrap().rect;
        let between = (play[0] + play[2] + 2.0, play[1] + play[3] / 2.0);
        assert!(between.0 < view[0]);
        let (hot, action) = scene.at(between);
        assert_eq!(hot, [Hot::Card(0)]);
        assert_eq!(action, Some(Action::Open(0, Verb::Play)), "the card body plays");
        let (hot, action) = scene.at((view[0] + 4.0, view[1] + 4.0));
        assert_eq!(hot, [Hot::Card(0), Hot::Button(0, Verb::View)]);
        assert_eq!(action, Some(Action::Open(0, Verb::View)), "a button wins over its card");
    }

    #[test]
    fn hover_eases_in_and_out_without_moving_the_card() {
        let mut s = state(1);
        let rest = build(&s, 1280, 720).hits;
        assert!(s.ease(&[Hot::Card(0)], 0.016), "still easing after one frame");
        assert!(s.glow(Hot::Card(0)) > 0.1 && s.glow(Hot::Card(0)) < 0.5);
        for _ in 0..60 {
            s.ease(&[Hot::Card(0)], 0.016);
        }
        assert_eq!(s.glow(Hot::Card(0)), 1.0);
        assert_eq!(build(&s, 1280, 720).hits, rest, "a lit card keeps its place, so hover can't flicker");
        for _ in 0..60 {
            s.ease(&[], 0.016);
        }
        assert!(s.touch.glow.is_empty(), "settled hot spots are forgotten");
    }

    #[test]
    fn rows_below_the_fold_are_reached_by_scrolling() {
        let s = state(9);
        let scene = build(&s, 1280, 720);
        assert!(scene.max_scroll > 0.0);
        assert!(!scene.hits.iter().any(|h| h.hot == Hot::Card(8)));
        let scrolled = build(&HubState { scroll: scene.max_scroll, ..s.clone() }, 1280, 720);
        assert!(scrolled.hits.iter().any(|h| h.hot == Hot::Card(8)));
    }

    #[test]
    fn a_press_sinks_and_springs_back_without_moving_hits() {
        let mut s = state(1);
        let rest = build(&s, 1280, 720).hits;
        s.press_down(Hot::Button(0, Verb::Play));
        assert_eq!(s.press(Hot::Card(0)), 1.0, "pressing a button presses its card too");
        assert_eq!(build(&s, 1280, 720).hits, rest);
        let mut frames = 0;
        while s.ease(&[], 0.016) {
            frames += 1;
            assert!(frames < 60, "settles within a second");
        }
        assert!(s.touch.press.is_empty());
    }

    #[test]
    fn long_names_end_in_an_ellipsis() {
        assert_eq!(one_line("Lanterns", BODY, 240.0), "Lanterns");
        let cut = one_line("The Lanterns of the Northern Harbour and the Sea Beyond", BODY, 240.0);
        assert!(cut.ends_with('…') && cut.chars().count() <= 34, "{cut}");
    }

    #[test]
    fn with_no_projects_the_hub_offers_a_folder() {
        let scene = build(&state(0), 1280, 720);
        assert!(scene.hits.iter().any(|h| h.action == Some(Action::AddFolder)));
    }

    #[test]
    fn new_world_makes_the_next_unused_project_and_the_hub_offers_it() {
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

        // The button is there with worlds (beside Add folder, not on it) and with none.
        for n in [5, 0] {
            let scene = build(&state(n), 1280, 720);
            let new = scene.hits.iter().find(|h| h.action == Some(Action::NewWorld)).expect("a New world button").rect;
            for add in scene.hits.iter().filter(|h| h.action == Some(Action::AddFolder)) {
                let apart = new[0] + new[2] <= add.rect[0]
                    || add.rect[0] + add.rect[2] <= new[0]
                    || new[1] + new[3] <= add.rect[1]
                    || add.rect[1] + add.rect[3] <= new[1];
                assert!(apart, "New world overlaps Add folder with {n} worlds");
            }
        }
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
        assert!(!build(&st, 1280, 720).hits.iter().any(|h| h.action == Some(Action::Restart)));
        st.update_ready = true;
        let scene = build(&st, 1280, 720);
        let restart = scene.hits.iter().find(|h| h.action == Some(Action::Restart)).expect("Restart to update").rect;
        for other in scene.hits.iter().filter(|h| matches!(h.action, Some(Action::NewWorld | Action::AddFolder))) {
            assert!(restart[0] + restart[2] <= other.rect[0], "Restart overlaps {:?}", other.action);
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
