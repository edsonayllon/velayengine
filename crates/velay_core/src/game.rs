use crate::entity::EntityId;
use crate::schedule::Schedule;
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A game's code: what it registers in a world and the systems it runs each tick.
///
/// Worlds hold the data; a `Game` holds the logic. Projects with no Rust code use
/// [`Game::empty`] and live entirely in world data and dynamic components.
#[derive(Clone, Copy)]
pub struct Game {
    pub name: &'static str,
    /// Registers components and inserts resources. Runs on every new world or play session.
    pub setup: fn(&mut World),
    /// Builds a fresh schedule. Each play session gets its own.
    pub schedule: fn() -> Schedule,
}

impl Game {
    pub const fn empty() -> Game {
        Game { name: "velay", setup: |_| {}, schedule: Schedule::new }
    }
}

/// Player input for the current tick, fed by devices in a running game and by `sim.step` or
/// playtest scripts in headless runs, so tests drive the game exactly as a player would.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Input {
    /// Actions currently held, such as `"jump"` or `"interact"`. Every key is also held as its
    /// own action (`key_a`, `key_space`, `key_escape`...), and the right and middle mouse buttons
    /// as `mouse_right` and `mouse_middle` (the left button is pointer 0 in `pointers`).
    pub held: BTreeSet<String>,
    /// Analog axes in -1..1, such as `"move_x"` and `"move_y"`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub axes: BTreeMap<String, f32>,
    /// Touches, the mouse, the Pencil and XR aim rays active this tick, in `id` order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pointers: Vec<Pointer>,
    /// The size in pixels of the screen that pointer positions are measured on. `[0, 0]` means
    /// unknown: picking then assumes 1920x1080, so scripts that never set it still pick sensibly.
    pub screen: [f32; 2],
    /// The headset's pose this tick in XR (world space), so head-relative game logic replays
    /// exactly from a recorded session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<HeadPose>,
    /// Text typed this tick (from the keyboard, an IME or a soft keyboard), in order. A focused
    /// `UiTextField` takes it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// What the player did this tick in a text field the system edits itself: an on-screen
    /// keyboard corrects words and moves its caret, so each says what the whole text is now.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub text_edits: Vec<TextEdit>,
    /// What the host says about itself this tick (full screen, the local time zone).
    #[serde(skip_serializing_if = "HostState::is_unset")]
    pub host: HostState,
    /// Each XR hand or controller the runtime tracks this tick, left first: its poses and every
    /// button, for games that do more with a hand than point (`pointers` still has each hand's
    /// aim ray and select, and `held`/`axes` the standard actions). Empty outside XR.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub xr_hands: Vec<XrHand>,
}

/// What the player did in a `UiTextField` with the system's own on-screen keyboard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextEdit {
    /// The field.
    pub field: EntityId,
    /// Its whole text now. The field's own filter and length still hold.
    #[serde(default)]
    pub value: String,
    #[serde(default)]
    pub step: TextStep,
}

/// A step of typing in a field ([`TextEdit`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextStep {
    /// The player went to the field.
    Focus,
    /// Its text changed.
    #[default]
    Typed,
    /// Return: the text is sent (`ui_submit`) and the field let go of.
    Submit,
    /// The keyboard was put away.
    Leave,
}

/// A pose in world space: a position and a rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct XrPose {
    pub position: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
}

/// One XR hand this tick: a Touch controller, or a bare hand (hand tracking). Poses are in world
/// space, placed as the head is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct XrHand {
    /// 0 the left hand, 1 the right.
    pub side: u8,
    /// A bare hand (the runtime's hand tracking), not a controller: it pinches to select and has
    /// no buttons or stick, and a game may want a wider slop for its taps.
    pub bare: bool,
    /// Where it points from, -Z along the ray (a controller's tip, a pinch's ray); `None` while
    /// it isn't tracked.
    pub aim: Option<XrPose>,
    /// Where it is held: a controller's handle (+Y out of the face with the buttons, -Z forward),
    /// a hand's grip. `None` while it isn't tracked.
    pub grip: Option<XrPose>,
    /// The trigger, or a pinch, 0..1.
    pub select: f32,
    /// The grip (squeeze) button, 0..1.
    pub squeeze: f32,
    /// A on the right controller, X on the left.
    pub primary: bool,
    /// B on the right, Y on the left.
    pub secondary: bool,
    /// The menu button (the left controller has one; on a bare hand, the runtime's menu pinch).
    pub menu: bool,
    /// The thumbstick, -1..1, +x right and +y forward; and pressed in.
    pub stick: [f32; 2],
    pub stick_click: bool,
    /// The runtime's own model of this controller has loaded: a glTF at
    /// [`XrHand::MODEL_ASSETS`] for this side, to draw at the `grip` pose (Meta's, through
    /// `XR_FB_render_model`). False for a bare hand and where the runtime has none.
    pub model: bool,
    /// A bare hand's 26 joints this tick (OpenXR's order: palm, wrist, then each finger from
    /// its base to its tip), in world space; `None` for a controller or while the hand isn't
    /// tracked. With the runtime's hand mesh ([`XrHand::MESH_ASSETS`]) they pose a model of the
    /// hand ([`crate::hand::HandMesh::skin`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joints: Option<[XrJoint; 26]>,
}

/// One joint of a tracked hand: where it is, how it's turned, and how thick the hand is there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct XrJoint {
    pub position: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Metres.
    pub radius: f32,
}

impl XrHand {
    /// Where the runtime's controller models are, as asset keys (left, right): a
    /// `MeshSource::Asset` of one draws that controller once [`XrHand::model`] says it loaded.
    pub const MODEL_ASSETS: [&'static str; 2] = ["xr/controller_left.glb", "xr/controller_right.glb"];
    /// Where the runtime's hand meshes are (left, right), as asset keys: [`crate::hand::HandMesh`]
    /// bytes, served once the runtime has given them (Meta's, through `XR_FB_hand_tracking_mesh`).
    pub const MESH_ASSETS: [&'static str; 2] = ["xr/hand_left.mesh", "xr/hand_right.mesh"];
}

/// Facts about whatever is hosting the game (the play window, the studio, an exported player)
/// that the game may show or act on. They arrive with the tick's input, like the screen size:
/// the simulation never asks the system anything itself, and a recorded session replays them.
/// A host that doesn't know a fact leaves its default.
///
/// The other direction is events the game emits and the host answers after the tick. A host
/// that can't do one simply doesn't; none of them can fail the game.
/// - `open_url {url}`: opens the page in the player's browser. Only `http://` and `https://`
///   addresses are opened; anything else is ignored and logged.
/// - `copy_text {text}`: puts the text on the player's clipboard.
/// - `share {text, url}`: offers a message to the system's share sheet (a phone's, a browser's);
///   a desktop has none, so the message goes on the clipboard. Either part may be left out.
/// - `invite {text, url, connect, destination}`: asks the player's friends to join them. Where the
///   platform has invites of its own (Steam's overlay, a Quest's invite panel) it opens those, and a
///   friend who accepts gets `connect` (the `url` when left out) as an `open_link` event; anywhere
///   else it is a `share` of `text` and `url`. `destination` is the place in the game the invite
///   leads to, as the Quest store's dashboard names it.
/// - `page_call {function, args}`: on the web, calls a function the page itself defines
///   (`gtag`), if it defines one; nothing anywhere else.
/// - `fullscreen {on}`: fills the screen, or returns to a window. [`HostState::fullscreen`]
///   follows on a later tick.
/// - `rumble {strength, seconds}`: buzzes the gamepad in use (`strength` 0...1). Nothing
///   happens without a pad or a motor.
/// - `quit {}`: the game ends itself (a store refused this copy, a Quit button). An exported
///   game's window closes, a headset ends the session and the app, and an Android phone goes back
///   to what was open before; the play window and an iPhone, where a game doesn't close itself,
///   carry on.
///
/// A host also emits one event of its own: `open_link {url}`, when the player came by a link (an
/// invite, a web address under `export.links`), at the start or while the game runs. `url` is the
/// whole address, or what the inviting game gave as `connect`. Anyone can write a link, so a game
/// takes from it only what it checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct HostState {
    /// The game fills the screen, whether it asked (`fullscreen` event) or the player used the
    /// system's own control.
    pub fullscreen: bool,
    /// Minutes the player's clock is ahead of UTC (negative west of Greenwich), daylight saving
    /// included, so a game can show dates in local time. 0 when the host doesn't say.
    pub utc_offset_minutes: i32,
    /// The time by the player's clock, in whole seconds since 1970 (UTC): what a game dates its
    /// saves with, as the simulation reads no clock of its own. 0 when the host doesn't say
    /// (every headless run). It can jump, either way, when the player sets the clock.
    pub unix_seconds: i64,
    /// How far in from the screen's top, right, bottom and left edges (in pixels of
    /// [`Input::screen`]) something of the device is in the way: a camera island or notch,
    /// rounded corners, the home indicator. The game draws to the edges all the same, and keeps
    /// what must be read or touched inside these margins. All zero when the host doesn't say or
    /// nothing is in the way.
    pub safe_area: [u32; 4],
    /// The size in points of the screen [`Input::screen`] gives in pixels, on a device held in
    /// the hand: a point is the same size to the eye and the finger on every phone and tablet,
    /// so a game sizes its text and buttons with it ([`crate::UiSettings::ui_height`]). Zero
    /// when the host doesn't say, which includes every desktop window and headless run.
    pub screen_points: [u32; 2],
    /// Where a half-open folding screen creases, in pixels: `[x, y, width, height]`. A game keeps
    /// what is read or touched out of it. All zero when the screen lies flat, doesn't fold, or
    /// the host doesn't say.
    pub fold: [u32; 4],
    /// The player asked their device for less motion (iOS's Reduce Motion). False when the host
    /// doesn't say.
    pub reduce_motion: bool,
    /// A screen reader (VoiceOver) is reading the game's UI out, one element at a time: a game
    /// offers what can be read and pressed that way. False when the host doesn't say.
    pub screen_reader: bool,
    /// The text size the player set on their device (Dynamic Type on Apple's), as a percentage of
    /// the designed one: for a game that lays its screens out by it, rather than have the engine
    /// draw its text larger where it stands ([`crate::UiSettings::text_scale`]). 0 when the host
    /// doesn't say.
    pub text_percent: u16,
    /// How long the host's frames are taking, in milliseconds: the median time from one drawn
    /// frame to the next over the last second or two, refreshed about once a second. 16 or 17
    /// at sixty frames a second, 33 at thirty. A game that can draw itself more cheaply lowers
    /// its detail when this stays above what it wants (and should be slow to: a few long frames
    /// while a scene loads are not a slow device). 0 when the host doesn't measure it, which
    /// includes every headless run, so tests never depend on how fast the machine draws.
    pub frame_ms: u16,
    /// How many of the host's frames came late, of every hundred, over the same second or two:
    /// a frame is late when it took nearly twice as long as the median one (it missed its turn
    /// on the screen; a few milliseconds of unevenness between draws don't count). The median hides
    /// them (a game missing every third refresh still has a median of 17 ms), and they are what
    /// a player sees as a stutter, so a game that can draw itself more cheaply watches this as
    /// well as `frame_ms`. 0 when every frame is on time, and when the host doesn't measure.
    pub frames_late: u8,
    /// The game is leaving the foreground: the player switched away, a call came in, the device
    /// is locking. The host runs one last tick with this set, so the game can put what it holds
    /// in its save, and then neither ticks nor draws it until it is back (it may never be: a
    /// system can end a game in the background without a word). False in the foreground.
    pub backgrounded: bool,
    /// Something of the system's is over the game while it stays on show: in a headset, the
    /// system menu, a dialog or another app's panel has taken input (the OpenXR session is
    /// visible but not focused). The game goes on ticking and drawing, but its hands, pointers
    /// and buttons are withheld until focus is back; a game pauses its clock and saves, as for
    /// `backgrounded`. False while the game has input.
    pub unfocused: bool,
    /// The game runs from a development build (`velay export --dev`, the play window): a game
    /// may be lenient where a store build must be strict, e.g. only note that a sideloaded copy
    /// the store doesn't know isn't entitled. False in a store build and in headless runs.
    pub development: bool,
    /// The most frames a second the display can show now, as far as the host asks for them: 120 on
    /// a fast screen, 60 on most, 30 on some monitors. A game that lowers its detail when frames
    /// take long (`frame_ms`) allows for it: 33 ms on a 30 Hz display is on time. 0 when the host
    /// doesn't say.
    pub max_fps: u16,
    /// The language the player's device is set to (`fr-CA`), which [`crate::Language`] shows
    /// when the game has it and the player hasn't chosen another. Empty when the host doesn't
    /// say, which includes every headless run.
    #[schemars(with = "String")]
    pub language: crate::LanguageTag,
}

impl HostState {
    /// Whether nothing is set (the default), so recorded input can leave it out.
    pub fn is_unset(&self) -> bool {
        *self == HostState::default()
    }
}

/// Something a game asked of its host, read from an event of the tick ([`HostState`] lists the
/// events). Hosts answer after the tick; one that can't simply doesn't.
#[derive(Clone, Debug, PartialEq)]
pub enum HostRequest {
    /// `open_url {url}`. Hosts open it only if [`is_web_url`] says it is a web address.
    OpenUrl(String),
    /// `copy_text {text}`.
    CopyText(String),
    /// `share {text, url}`; a part left out is empty. A `url` that isn't a web address
    /// ([`is_web_url`]) asks for nothing.
    Share { text: String, url: String },
    /// `invite {text, url, connect, destination}`; `connect` is the `url` when left out, and a
    /// `url` that isn't a web address ([`is_web_url`]) asks for nothing.
    Invite { text: String, url: String, connect: String, destination: String },
    /// `page_call {function, args}`: `function` is a plain name (letters, digits, `_`, `$`).
    PageCall { function: String, args: Vec<serde_json::Value> },
    /// `fullscreen {on}`.
    Fullscreen(bool),
    /// `rumble {strength, seconds, hand}`: `strength` 0...1 (1 when left out), for `seconds` (a
    /// tenth when left out). `hand` 0 or 1 buzzes that XR controller (left, right); left out, the
    /// pad in use, or in XR both controllers.
    Rumble { strength: f32, seconds: f32, hand: Option<u8> },
    /// `quit {}`.
    Quit,
}

impl HostRequest {
    /// Reads an event as a host request, if it is one. A request missing what it asks for (an
    /// `open_url` with no `url`, a `fullscreen` with no `on`) asks for nothing.
    pub fn from_event(kind: &str, data: &serde_json::Value) -> Option<HostRequest> {
        match kind {
            "open_url" => Some(HostRequest::OpenUrl(data["url"].as_str()?.to_string())),
            "copy_text" => Some(HostRequest::CopyText(data["text"].as_str().filter(|t| !t.is_empty())?.to_string())),
            "share" => {
                let part = |k: &str| data[k].as_str().unwrap_or_default().to_string();
                let (text, url) = (part("text"), part("url"));
                let sound = url.is_empty() || is_web_url(&url);
                (sound && !(text.is_empty() && url.is_empty())).then_some(HostRequest::Share { text, url })
            }
            "invite" => {
                let part = |k: &str| data[k].as_str().unwrap_or_default().to_string();
                let (text, url) = (part("text"), part("url"));
                let connect = Some(part("connect")).filter(|c| !c.is_empty()).unwrap_or_else(|| url.clone());
                let sound = url.is_empty() || is_web_url(&url);
                (sound && !connect.is_empty()).then(|| HostRequest::Invite {
                    text,
                    url,
                    connect,
                    destination: part("destination"),
                })
            }
            "page_call" => {
                let function = data["function"].as_str().unwrap_or_default();
                let plain =
                    !function.is_empty() && function.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
                plain.then(|| HostRequest::PageCall {
                    function: function.to_string(),
                    args: data["args"].as_array().cloned().unwrap_or_default(),
                })
            }
            "fullscreen" => Some(HostRequest::Fullscreen(data["on"].as_bool()?)),
            "rumble" => Some(HostRequest::Rumble {
                strength: data["strength"].as_f64().unwrap_or(1.0) as f32,
                seconds: data["seconds"].as_f64().unwrap_or(0.1) as f32,
                hand: data["hand"].as_u64().filter(|h| *h < 2).map(|h| h as u8),
            }),
            "quit" => Some(HostRequest::Quit),
            _ => None,
        }
    }
}

/// Whether `url` is a web address a host may open for a game: `http://` or `https://` and a
/// host name, in its encoded form (ASCII only), with nothing in it a browser or a command line
/// could read as something else (spaces, quotes, control characters).
pub fn is_web_url(url: &str) -> bool {
    let scheme = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    let rest = if scheme.starts_with("https://") {
        &url[8..]
    } else if scheme.starts_with("http://") {
        &url[7..]
    } else {
        return false;
    };
    url.len() <= 2048
        && rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '[')
        && url.bytes().all(|c| c.is_ascii_graphic() && !matches!(c, b'"' | b'\'' | b'`' | b'\\' | b'<' | b'>'))
}

/// Where the head is and which way it faces, in world space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct HeadPose {
    pub position: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
}

/// Run-length encodes per-tick inputs into `(ticks, input)` runs: a recorded session as
/// playtest steps.
pub fn input_runs(inputs: impl IntoIterator<Item = Input>) -> Vec<(u64, Input)> {
    let mut out: Vec<(u64, Input)> = Vec::new();
    for i in inputs {
        match out.last_mut() {
            Some((n, last)) if *last == i => *n += 1,
            _ => out.push((1, i)),
        }
    }
    out
}

impl Input {
    pub fn held(&self, action: &str) -> bool {
        self.held.contains(action)
    }

    pub fn axis(&self, name: &str) -> f32 {
        self.axes.get(name).copied().unwrap_or(0.0)
    }

    /// The pointer with this id, if it is active this tick.
    pub fn pointer(&self, id: u32) -> Option<&Pointer> {
        self.pointers.iter().find(|p| p.id == id)
    }

    /// The screen size pointer positions are measured on (1920x1080 when unset).
    pub fn screen_size(&self) -> [f32; 2] {
        if self.screen[0] > 0.0 && self.screen[1] > 0.0 { self.screen } else { [1920.0, 1080.0] }
    }
}

/// What kind of device a [`Pointer`] comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointerKind {
    #[default]
    Mouse,
    Touch,
    /// Apple Pencil or another stylus.
    Pen,
    /// An XR controller's or hand's aim ray (`ray` is set; `pos` is unused).
    XrAim,
}

/// Where a pointer is in its press: `hover` (no press, mouse and Pencil hover only), `down` (the
/// tick the press starts), `held`, then `up` (the tick it ends). A tap is a `down` followed by an
/// `up` on the same target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointerPhase {
    #[default]
    Hover,
    Down,
    Held,
    Up,
}

/// A ray in world space, for XR aim poses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PointerRay {
    pub origin: [f32; 3],
    /// Need not be normalized.
    pub dir: [f32; 3],
}

/// One pointer this tick. Screen pointers carry `pos` in pixels from the top-left of
/// [`Input::screen`]; XR aim pointers carry a world-space `ray` instead.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Pointer {
    /// Stable while the pointer exists: 0 for the mouse, the touch id for touches, the hand or
    /// controller index for XR.
    pub id: u32,
    pub kind: PointerKind,
    pub phase: PointerPhase,
    /// Position in pixels, origin top-left, +y down.
    pub pos: [f32; 2],
    /// World-space aim ray for [`PointerKind::XrAim`]; picking uses it instead of `pos`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ray: Option<PointerRay>,
    /// A mouse wheel's scroll this tick, in pixels (+y scrolls content up; one notch is 40).
    /// Where the platform can't tell a trackpad from a wheel, a trackpad's scroll arrives here
    /// too. An XR aim ray's (its thumbstick's) is in UI units instead, whatever the panel's pixels.
    pub scroll: [f32; 2],
    /// Two fingers sliding on a trackpad (or any surface that scrolls by the pixel) this tick,
    /// in pixels, with `scroll`'s sign: +y scrolls content up, which is the fingers moving up.
    /// Kept apart from `scroll` so a game can give the two different jobs (pan turns, the wheel
    /// zooms); UI viewports scroll by both ([`Pointer::scrolled`]). The system's momentum after
    /// the fingers lift is included.
    #[serde(skip_serializing_if = "is_zero2")]
    pub pan: [f32; 2],
    /// A trackpad pinch this tick, as a change of scale: what is pinched grows by `1 + pinch`
    /// (positive as the fingers spread, negative as they close, 0 for no pinch).
    #[serde(skip_serializing_if = "is_zero")]
    pub pinch: f32,
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn is_zero2(v: &[f32; 2]) -> bool {
    *v == [0.0, 0.0]
}

impl Pointer {
    /// A screen pointer at `pos` in `phase`.
    pub fn at(id: u32, kind: PointerKind, phase: PointerPhase, pos: [f32; 2]) -> Pointer {
        Pointer { id, kind, phase, pos, ..Default::default() }
    }

    /// Whether the pointer is pressed this tick (`down` or `held`).
    pub fn pressed(&self) -> bool {
        matches!(self.phase, PointerPhase::Down | PointerPhase::Held)
    }

    /// How far content under the pointer scrolls this tick, whichever device asked: the wheel's
    /// `scroll` plus a trackpad's `pan`.
    pub fn scrolled(&self) -> [f32; 2] {
        [self.scroll[0] + self.pan[0], self.scroll[1] + self.pan[1]]
    }
}

/// A named starting state the game was asked to begin in (`velay play --scenario boss_fight`,
/// `sim.reset {scenario}`, `playtest.run {scenario}`), for tests and demos that need a
/// particular moment: a late level, a full inventory, the result screen. Hosts insert it into a
/// world before running [`Game::setup`]; a game that knows the name skips its menus, sets that
/// state up the same way every time (seed any randomness) and takes input from the first tick.
/// Absent for a normal start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario(pub String);

/// The project folder that asset paths (`assets/forge/hero.glb`) resolve against. Hosts insert
/// it into a world before running [`Game::setup`], so setup code can load rigs, clips and sounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetRoot(pub std::path::PathBuf);

/// Device pointer events → per-tick [`Pointer`]s, delivering every `down` and `up` on exactly
/// one tick. Hosts run zero or several fixed ticks per frame, so edges can't simply be copied
/// into each frame's input: a quick tap whose press and release land in one frame becomes `down`
/// on one tick and `up` on the next, and an edge waits for the next tick that actually runs.
#[derive(Clone, Debug, Default)]
pub struct PointerQueue {
    pointers: BTreeMap<u32, Queued>,
}

#[derive(Clone, Debug)]
struct Queued {
    kind: PointerKind,
    pos: [f32; 2],
    pressed: bool,
    /// Edges not yet delivered, with the position each happened at.
    edges: std::collections::VecDeque<(PointerPhase, [f32; 2])>,
    scroll: [f32; 2],
    pan: [f32; 2],
    pinch: f32,
    ray: Option<PointerRay>,
}

impl PointerQueue {
    fn entry(&mut self, id: u32, kind: PointerKind, pos: [f32; 2]) -> &mut Queued {
        let q = self.pointers.entry(id).or_insert_with(|| Queued {
            kind,
            pos,
            pressed: false,
            edges: Default::default(),
            scroll: [0.0; 2],
            pan: [0.0; 2],
            pinch: 0.0,
            ray: None,
        });
        q.kind = kind;
        q
    }

    /// The pointer moved (a mouse or Pencil hovering, or a pressed finger dragging).
    pub fn moved(&mut self, id: u32, kind: PointerKind, pos: [f32; 2]) {
        self.entry(id, kind, pos).pos = pos;
    }

    /// The pointer was pressed (`down = true`) or released at `pos`.
    pub fn pressed(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], down: bool) {
        let q = self.entry(id, kind, pos);
        q.pos = pos;
        if q.pressed != down {
            q.pressed = down;
            q.edges.push_back((if down { PointerPhase::Down } else { PointerPhase::Up }, pos));
        }
    }

    /// A wheel's scroll, in pixels, accumulated until the next tick ([`Pointer::scroll`]).
    pub fn scrolled(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], delta: [f32; 2]) {
        let q = self.entry(id, kind, pos);
        q.scroll = [q.scroll[0] + delta[0], q.scroll[1] + delta[1]];
    }

    /// A trackpad's two-finger pan, in pixels, accumulated until the next tick
    /// ([`Pointer::pan`]).
    pub fn panned(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], delta: [f32; 2]) {
        let q = self.entry(id, kind, pos);
        q.pan = [q.pan[0] + delta[0], q.pan[1] + delta[1]];
    }

    /// A trackpad pinch: `delta` is the change of scale ([`Pointer::pinch`]). Several in one
    /// tick compound, as the scales they stand for multiply.
    pub fn pinched(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], delta: f32) {
        let q = self.entry(id, kind, pos);
        q.pinch = (1.0 + q.pinch) * (1.0 + delta) - 1.0;
    }

    /// An XR aim pose this frame (world space).
    pub fn aimed(&mut self, id: u32, ray: PointerRay) {
        self.entry(id, PointerKind::XrAim, [0.0; 2]).ray = Some(ray);
    }

    /// The system took the pointer away (a cancelled touch, the mouse leaving the window): it
    /// ends without a tap.
    pub fn cancel(&mut self, id: u32) {
        self.pointers.remove(&id);
    }

    /// The pointers for the next tick, consuming one pending edge per pointer. Touches end after
    /// their `up`; the mouse, Pencil and XR aims stay as hovering pointers.
    pub fn next_tick(&mut self) -> Vec<Pointer> {
        let mut out = Vec::with_capacity(self.pointers.len());
        let mut ended = Vec::new();
        for (&id, q) in &mut self.pointers {
            let (phase, pos) = match q.edges.pop_front() {
                Some(edge) => edge,
                None if q.pressed => (PointerPhase::Held, q.pos),
                None => (PointerPhase::Hover, q.pos),
            };
            if q.kind == PointerKind::Touch && phase == PointerPhase::Up && q.edges.is_empty() && !q.pressed {
                ended.push(id);
            }
            if q.kind == PointerKind::Touch && phase == PointerPhase::Hover {
                // A touch that isn't pressed doesn't exist.
                ended.push(id);
                continue;
            }
            out.push(Pointer {
                id,
                kind: q.kind,
                phase,
                pos,
                ray: q.ray,
                scroll: std::mem::take(&mut q.scroll),
                pan: std::mem::take(&mut q.pan),
                pinch: std::mem::take(&mut q.pinch),
            });
        }
        for id in ended {
            self.pointers.remove(&id);
        }
        out
    }

    /// Whether any edge is waiting for a tick.
    pub fn pending(&self) -> bool {
        self.pointers.values().any(|q| !q.edges.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tap_inside_one_frame_spans_two_ticks() {
        let mut q = PointerQueue::default();
        q.pressed(3, PointerKind::Touch, [10.0, 20.0], true);
        q.moved(3, PointerKind::Touch, [11.0, 20.0]);
        q.pressed(3, PointerKind::Touch, [12.0, 20.0], false);
        let t1 = q.next_tick();
        assert_eq!((t1[0].phase, t1[0].pos), (PointerPhase::Down, [10.0, 20.0]));
        let t2 = q.next_tick();
        assert_eq!((t2[0].phase, t2[0].pos), (PointerPhase::Up, [12.0, 20.0]));
        assert!(q.next_tick().is_empty(), "the touch is gone after its up");
    }

    #[test]
    fn mouse_holds_then_hovers_and_scroll_is_taken_once() {
        let mut q = PointerQueue::default();
        q.moved(0, PointerKind::Mouse, [5.0, 5.0]);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Hover);
        q.pressed(0, PointerKind::Mouse, [5.0, 5.0], true);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Down);
        q.moved(0, PointerKind::Mouse, [9.0, 5.0]);
        let held = q.next_tick();
        assert_eq!((held[0].phase, held[0].pos), (PointerPhase::Held, [9.0, 5.0]));
        q.pressed(0, PointerKind::Mouse, [9.0, 5.0], false);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Up);
        q.scrolled(0, PointerKind::Mouse, [9.0, 5.0], [0.0, 30.0]);
        assert_eq!(q.next_tick()[0].scroll, [0.0, 30.0]);
        assert_eq!(q.next_tick()[0], Pointer::at(0, PointerKind::Mouse, PointerPhase::Hover, [9.0, 5.0]));
    }

    #[test]
    fn a_trackpads_pan_and_pinch_stay_apart_from_the_wheel() {
        let mut q = PointerQueue::default();
        let at = [9.0, 5.0];
        q.scrolled(0, PointerKind::Mouse, at, [0.0, 40.0]);
        q.panned(0, PointerKind::Mouse, at, [3.0, -2.0]);
        q.panned(0, PointerKind::Mouse, at, [1.0, -1.0]);
        q.pinched(0, PointerKind::Mouse, at, 0.1);
        q.pinched(0, PointerKind::Mouse, at, 0.1);
        let p = q.next_tick().remove(0);
        assert_eq!((p.scroll, p.pan), ([0.0, 40.0], [4.0, -3.0]));
        assert!((p.pinch - 0.21).abs() < 1e-6, "two pinches compound: {}", p.pinch);
        assert_eq!(p.scrolled(), [4.0, 37.0], "content scrolls by both");
        // Each is taken once, and a pointer without them serializes as before.
        let rest = q.next_tick().remove(0);
        assert_eq!((rest.pan, rest.pinch), ([0.0, 0.0], 0.0));
        let json = serde_json::to_value(&rest).unwrap();
        assert!(json.get("pan").is_none() && json.get("pinch").is_none(), "{json}");
    }

    #[test]
    fn only_web_addresses_are_opened() {
        for ok in
            ["https://example.com", "http://example.com/a?b=c&d=%20e#f", "HTTPS://Example.com/", "http://[::1]:8080/"]
        {
            assert!(is_web_url(ok), "{ok:?}");
        }
        for bad in [
            "",
            "example.com",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "mailto:someone@example.com",
            "steam://run/1",
            "https://",
            "https:///path",
            "https://-rf",
            "https://example.com/a b",
            "https://example.com/\n--flag",
            "https://example.com/\"quoted\"",
            " https://example.com",
            "https://exämple.com/\u{202e}",
        ] {
            assert!(!is_web_url(bad), "{bad:?}");
        }
        assert!(!is_web_url(&format!("https://example.com/{}", "a".repeat(3000))), "too long to be an address");
    }

    #[test]
    fn host_requests_are_read_from_events() {
        use serde_json::json;
        let read = HostRequest::from_event;
        assert_eq!(
            read("open_url", &json!({"url": "https://example.com"})),
            Some(HostRequest::OpenUrl("https://example.com".into()))
        );
        assert_eq!(read("copy_text", &json!({"text": "K7QM"})), Some(HostRequest::CopyText("K7QM".into())));
        assert_eq!(read("copy_text", &json!({"text": ""})), None, "nothing to copy");
        assert_eq!(
            read("share", &json!({"text": "Join me:", "url": "https://example.com/a"})),
            Some(HostRequest::Share { text: "Join me:".into(), url: "https://example.com/a".into() })
        );
        assert_eq!(read("share", &json!({"url": "file:///etc/passwd"})), None, "only a web address is shared");
        assert_eq!(read("share", &json!({})), None);
        assert_eq!(read("fullscreen", &json!({"on": true})), Some(HostRequest::Fullscreen(true)));
        assert_eq!(
            read("rumble", &json!({"strength": 0.5, "seconds": 0.25})),
            Some(HostRequest::Rumble { strength: 0.5, seconds: 0.25, hand: None })
        );
        assert_eq!(
            read("rumble", &json!({"strength": 0.2, "seconds": 0.01, "hand": 1})),
            Some(HostRequest::Rumble { strength: 0.2, seconds: 0.01, hand: Some(1) })
        );
        assert_eq!(
            read("rumble", &json!({"hand": 7})),
            Some(HostRequest::Rumble { strength: 1.0, seconds: 0.1, hand: None })
        );
        assert_eq!(read("quit", &json!({})), Some(HostRequest::Quit));
        assert_eq!(read("fullscreen", &json!({})), None, "a request missing its value asks for nothing");
        assert_eq!(read("ui_click", &json!({"url": "https://example.com"})), None);
    }

    #[test]
    fn host_facts_ride_with_the_input_and_are_left_out_when_unset() {
        let json = serde_json::to_value(Input::default()).unwrap();
        assert!(json.get("host").is_none(), "{json}");
        let input: Input = serde_json::from_value(serde_json::json!({"host": {"utc_offset_minutes": -300}})).unwrap();
        assert_eq!(
            input.host,
            HostState {
                text_percent: 0,
                fullscreen: false,
                utc_offset_minutes: -300,
                unix_seconds: 0,
                safe_area: [0; 4],
                screen_points: [0; 2],
                fold: [0; 4],
                reduce_motion: false,
                screen_reader: false,
                frame_ms: 0,
                frames_late: 0,
                backgrounded: false,
                unfocused: false,
                development: false,
                max_fps: 0,
                language: crate::LanguageTag::default(),
            }
        );
        assert_eq!(serde_json::to_value(&input).unwrap()["host"]["utc_offset_minutes"], -300);
    }

    #[test]
    fn an_invite_carries_what_a_friend_arrives_with() {
        let read = |d: serde_json::Value| HostRequest::from_event("invite", &d);
        let url = "https://example.com/join/A";
        let Some(HostRequest::Invite { connect, .. }) = read(serde_json::json!({"url": url})) else { panic!() };
        assert_eq!(connect, url, "the address itself when nothing else is given");
        let Some(HostRequest::Invite { connect, destination, .. }) =
            read(serde_json::json!({"url": url, "connect": "+join A", "destination": "table"}))
        else {
            panic!()
        };
        assert_eq!((connect.as_str(), destination.as_str()), ("+join A", "table"));
        assert_eq!(read(serde_json::json!({"url": "file:///etc/passwd"})), None);
        assert_eq!(read(serde_json::json!({"text": "hi"})), None, "nowhere to bring a friend");
    }

    #[test]
    fn a_page_call_names_one_plain_function() {
        let read = |f: &str| HostRequest::from_event("page_call", &serde_json::json!({"function": f, "args": [1]}));
        assert!(read("gtag").is_some());
        for bad in ["", "a.b", "alert(1)", "a b"] {
            assert_eq!(read(bad), None, "{bad:?}");
        }
    }
}
