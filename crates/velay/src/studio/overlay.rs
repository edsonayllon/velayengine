//! The studio's overlay, built as UI entities over the game, from the owner's wireframes:
//!
//! | | Voice mode | Chat mode |
//! |---|---|---|
//! | No game yet | the sphere alone in the centre, pulsing while it thinks | one text box in the centre |
//! | A game exists | the game full screen, the sphere in the bottom-left corner beside the text bar, what it says rising above it as thoughts | the same, a single text bar at the bottom |
//! | History open | steps listed on the left, the input docked under them, the game to the right | |
//!
//! Hands-free (the microphone on) replaces the bar in every one of these: the sphere at the
//! centre of the foot of the screen, the bar folded into a "Type" capsule in the bottom-right
//! corner (both slide right together as it folds, so the order is the typing layout's), what's
//! being pointed at on the sphere's left, and its thoughts rising centred over it. Velay always
//! speaks there.
//!
//! Its look is Velay's one look (`crate::look`), worn as night glass: over
//! someone's game the studio should recede, so the game and the sphere are the brightest things
//! on screen. The sphere is the only light. Velay's words are set light, the person's regular,
//! controls medium. One capsule per view is filled: the person's next step.
//!
//! The bar's row also carries the mind: which model works and how hard it thinks ("Opus · High"),
//! a quiet glass capsule that opens the Model sheet. It says what's chosen, so nothing about how
//! the work is done is hidden from the person.
//!
//! Pure: it reads a [`State`] and spawns entities, so it is tested without a window (including
//! by Velay's own layout checks).

use super::agent::{Effort, Mind, Model};
use super::field::Field;
use crate::look::{
    self, BODY, BUTTON, BUTTON_L, BUTTON_S, CONTROL, DISPLAY, EDGE, HEADING, LARGE, R_CARD, R_PICTURE, R_SHEET, Rgba,
    SMALL, TEXT, Theme, Touch, VOICE, alpha, fit, measure, mix,
};
use std::ops::Range;
use std::path::PathBuf;
use velay_core::{EntityId, UiAlign, UiAnchor, UiImage, UiPanel, UiScroll, UiText, World};
use velay_server::ui::Sphere;

/// Voice (the sphere; speech and dictation) or chat (a text bar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Voice,
    Chat,
}

/// One step in the history panel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub id: u64,
    pub request: String,
    pub summary: String,
    pub thumb: Option<PathBuf>,
    pub cost: Option<String>,
    /// When it was made, as a person says it ("Today 3:56 PM").
    pub when: String,
    /// The world stands at this step.
    pub here: bool,
}

impl Row {
    /// The quiet line: when, and what it cost.
    fn meta(&self) -> String {
        let parts = [Some(self.when.as_str()), self.cost.as_deref()];
        parts.into_iter().flatten().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ")
    }
}

/// An open question, as the overlay shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub id: u64,
    pub text: String,
    pub choices: Vec<String>,
    /// Variant labels and their preview images (side by side).
    pub variants: Vec<(String, Option<PathBuf>)>,
}

/// Everything the overlay shows.
#[derive(Clone, Debug)]
pub struct State {
    pub mode: Mode,
    pub sphere: Sphere,
    /// Seconds, for animation.
    pub t: f32,
    /// How far the sphere's rings are turned in 3D, in radians (0 and multiples of π: flat).
    pub turn: f32,
    /// Whether the world has anything to show yet.
    pub has_game: bool,
    /// The words in the bar, their caret and what's selected of them.
    pub input: Field,
    /// The thumbnails of the pictures attached to those words.
    pub pictures: Vec<String>,
    /// Seconds since the caret last moved. It blinks from then, so it's always seen where it lands.
    pub still: f32,
    /// The game is running in the window: clicks and keys are the player's.
    pub playing: bool,
    /// The game's code isn't in yet (it's loading, or couldn't be): its picture stands in for
    /// it, and Play isn't the next step until there is a game to play.
    pub waiting: bool,
    /// The microphone is on, which is hands-free: the bar steps aside and the sphere takes the
    /// foot of the screen. The microphone and a draft are never on screen together.
    pub listen: bool,
    /// Velay says its replies aloud while the person types (the speaker in the bar). In
    /// hands-free it always speaks, and there is no speaker to show.
    pub speak: bool,
    /// How far sphere and bar have travelled to their hands-free places, 0..1, already eased.
    pub hands: f32,
    /// The text bar was clicked: it shows a caret and a gold edge until a click elsewhere.
    pub focused: bool,
    /// The model and effort the agent works with (the chip in the bar).
    pub mind: Mind,
    /// The Model sheet is up.
    pub mind_open: bool,
    /// The text bar is tucked away over a game (the person talks to their agent somewhere else,
    /// e.g. Claude Code in a terminal): only the small sphere stays, and the game has the window.
    pub tucked: bool,
    /// The subtitle line and its opacity (it fades).
    pub subtitle: Option<(String, f32)>,
    /// How far the subtitle has arrived, 0..1: a new line rises from the sphere as it appears.
    pub arrive: f32,
    pub note: Option<String>,
    /// Nothing has been asked for yet in an empty world: invite the person to speak.
    pub greeting: bool,
    /// The history panel's steps, when it's open.
    pub history: Option<Vec<Row>>,
    /// How far down the steps are scrolled, in points (kept within them when drawn).
    pub history_scroll: f32,
    pub question: Option<Question>,
    /// What the person is pointing at.
    pub pointing: Option<String>,
    /// A banner while a demonstration plays ("Watch.").
    pub banner: Option<String>,
    /// A full-screen timelapse image.
    pub timelapse: Option<PathBuf>,
    /// What the studio asks leave for before it starts, while that sheet is up.
    pub setup: Option<Vec<SetupRow>>,
    /// How lit (under the pointer) and how pressed each control is.
    pub touch: Touch<Action>,
}

/// One thing the studio asks leave for: what it is, why, and where it stands.
#[derive(Clone, Debug, PartialEq)]
pub struct SetupRow {
    pub title: String,
    pub why: String,
    pub grant: Grant,
    /// What the row's button says while it's undecided ("Allow", "Download").
    pub ask: String,
}

/// Where a permission stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grant {
    /// Not decided: the row offers **Allow**.
    Ask,
    Allowed,
    /// Refused to the system: the row offers its settings.
    Denied,
}

/// What the studio shows under the sphere when a new world first opens in voice mode.
pub const GREETING: &str = "Speak to me. Tell me what game you want to build.";
/// The same invitation with voice off.
pub const GREETING_TYPED: &str = "Tell me what game you want to build.";

/// What a click on an overlay element does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    /// Answer the open question with this choice index (variant or choice).
    Answer(usize),
    /// Rewind (or forward) to a step.
    Goto(u64),
    ToggleHistory,
    ToggleMode,
    Timelapse,
    CloseTimelapse,
    Send,
    /// Take this attached picture off the request.
    Detach(usize),
    /// Focus the input (a click on the bar or the sphere).
    Input,
    /// Start playing the game in the window, or stop.
    TogglePlay,
    /// Turn the microphone on or off: into hands-free (the bar's microphone) and back out (the
    /// keyboard beside the sphere).
    ToggleListen,
    /// Turn Velay's spoken replies on or off (the speaker).
    ToggleSpeak,
    /// Allow the setup sheet's row.
    Allow(usize),
    /// Leave the setup sheet.
    SetupDone,
    /// Open or close the Model sheet (the chip in the bar, and the sheet's Done).
    ToggleMind,
    /// Close the Model sheet by clicking off it.
    CloseMind,
    /// Choose a model, or an effort, on the Model sheet.
    Model(Model),
    Effort(Effort),
    /// Tuck the text bar away (the "Hide" beside it), or bring it back (the sphere, while tucked).
    ToggleTuck,
}

/// Width of the history panel beside the game, in points. In a compact window it takes the width.
pub const PANEL_W: f32 = 380.0;

/// The studio's glass is always night: it stands over the person's game.
const T: Theme = Theme::DARK;

struct B<'a> {
    world: &'a mut World,
    actions: Vec<(EntityId, Action)>,
    touch: &'a Touch<Action>,
    /// Where the bar's text went, once it's drawn.
    text_at: Option<TextAt>,
    /// How far the history's steps can scroll, once they're drawn.
    scroll_most: f32,
}

impl B<'_> {
    fn panel(&mut self, parent: Option<EntityId>, p: UiPanel) -> EntityId {
        look::spawn_ui(self.world, parent, p)
    }
    fn text(&mut self, parent: Option<EntityId>, t: UiText) -> EntityId {
        look::spawn_ui(self.world, parent, t)
    }
    fn image(&mut self, parent: Option<EntityId>, i: UiImage) -> EntityId {
        look::spawn_ui(self.world, parent, i)
    }
    /// A circle centred at (cx, cy) in UI units.
    fn circle(&mut self, cx: f32, cy: f32, d: f32, c: Rgba, border: Option<(f32, Rgba)>, z: i32) -> EntityId {
        let (bw, bc) = border.unwrap_or((0.0, [0.0; 4]));
        self.panel(
            None,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [cx - d * 0.5, cy - d * 0.5],
                size: [d, d],
                color: c,
                corner_radius: d * 0.5,
                border_width: bw,
                border_color: bc,
                z,
                ..Default::default()
            },
        )
    }
    fn act(&mut self, e: EntityId, a: Action) {
        self.actions.push((e, a));
    }
    /// How lit the control for `a` is (the pointer is on it), 0..1.
    fn lit(&self, a: Action) -> f32 {
        self.touch.glow(a)
    }
    /// How far the control for `a` has sunk under a press, in UI units.
    fn sink(&self, a: Action) -> f32 {
        look::SINK * self.touch.press(a)
    }
    /// A capsule button that does `a`: filled if it's the view's one primary, else glass. It
    /// lights under the pointer and sinks when pressed. `rect` is in `parent`.
    fn button(&mut self, parent: Option<EntityId>, rect: [f32; 4], text: &str, primary: bool, z: i32, a: Action) {
        let rect = [rect[0], rect[1] + self.sink(a), rect[2], rect[3]];
        let lit = self.lit(a);
        let e =
            look::button(self.world, parent, &T, look::Button { rect, text, primary, lit, alone: parent.is_none(), z });
        self.act(e, a);
    }
    /// One option of a choice (a model, an effort): capsule `rect` in `parent`, `chosen` or not.
    /// It lights and sinks like a button, but it isn't the view's next step, so it's never filled.
    fn choice(&mut self, parent: EntityId, rect: [f32; 4], text: &str, chosen: bool, z: i32, a: Action) {
        let rect = [rect[0], rect[1] + self.sink(a), rect[2], rect[3]];
        let (fill, rim, ink) = look::choice_colors(&T, chosen, self.lit(a));
        let e = self.panel(
            Some(parent),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0], rect[1]],
                size: [rect[2], rect[3]],
                color: fill,
                corner_radius: rect[3] * 0.5,
                border_width: 1.0,
                border_color: rim,
                z,
                ..Default::default()
            },
        );
        self.world.insert(e, UiText { z, ..look::text(text, CONTROL, SMALL, ink) });
        self.act(e, a);
    }
    /// A plate: the surface that holds words over a game. Glass with a hairline round it and
    /// a soft shadow. `gilt` (0..1) turns the hairline to gold, where the person is.
    fn plate(&mut self, rect: [f32; 4], radius: f32, gilt: f32, opacity: f32, z: i32) -> EntityId {
        if opacity >= 1.0 {
            look::rest_shadow(self.world, &T, rect, radius, z - 1);
        }
        self.panel(
            None,
            look::glass(
                UiPanel {
                    anchor: UiAnchor::TopLeft,
                    offset: [rect[0], rect[1]],
                    size: [rect[2], rect[3]],
                    color: T.plate,
                    corner_radius: radius,
                    opacity,
                    z,
                    ..Default::default()
                },
                &T,
                gilt,
            ),
        )
    }
}

/// A line in one of the three roles, aligned and anchored.
fn label(text: &str, font: &str, size: f32, color: Rgba, align: UiAlign, anchor: UiAnchor) -> UiText {
    UiText { align, anchor, ..look::text(text, font, size, color) }
}

/// The width a button needs for its label, at least `min`.
fn button_w(text: &str, h: f32, min: f32) -> f32 {
    let size = if h >= BUTTON_L { BODY } else { SMALL };
    (measure(&look::text(text, CONTROL, size, [1.0; 4]))[0] + h).max(min)
}

/// Draws the sphere centred at (cx, cy) with body diameter `d`: two rings of light in its state's
/// colour. Its motion says the state without words: idle breathes, listening glows brighter,
/// thinking turns its rings in 3D like a wheel within a wheel, working swirls, and needs-you bounces brighter. All of it is slow: a pulse
/// faster than a calm breath makes the light look anxious.
fn sphere(b: &mut B, st: &State, cx: f32, cy: f32, d: f32, z: i32) -> EntityId {
    let (s, t) = (st.sphere, st.t);
    let [r, g, bl] = look::light(s);
    // (liveliness, swirl, size, lift)
    let (energy, swirl, scale, lift) = match s {
        Sphere::Idle => (0.18, 0.0, 1.0 + 0.02 * (t * 1.4).sin(), 0.0),
        Sphere::Listening => (0.85 + 0.1 * (t * 2.2).sin(), 0.0, 1.04, 0.0),
        Sphere::Thinking => (0.45 + 0.15 * (t * 1.2).sin(), 0.0, 1.0 + 0.03 * (t * 1.2).sin(), 0.0),
        Sphere::Working => (0.7, 1.0, 1.0, 0.0),
        Sphere::NeedsYou => (0.6, 0.1, 1.06, -(t * 1.8).sin().abs() * d * 0.08),
    };
    let cy = cy + lift;
    // The body takes 0.44 of the orb's panel; the rest is room for its halo.
    let size = d * scale / 0.44;
    b.panel(
        None,
        UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: [cx - size * 0.5, cy - size * 0.5],
            size: [size, size],
            color: [r, g, bl, 1.0],
            // The rings are the same hue, lifted a little: one light, not two colours.
            border_color: [0.3 + r * 0.7, 0.3 + g * 0.7, 0.3 + bl * 0.7, 1.0],
            orb: energy.max(0.02),
            orb_time: t,
            orb_swirl: swirl,
            orb_turn: st.turn,
            z,
            ..Default::default()
        },
    );
    // What a click lands on: the body itself, not its halo. Tucked, it brings the bar back.
    let body = b.circle(cx, cy, d * scale, [0.0; 4], None, z + 1);
    b.act(body, Action::Input);
    body
}

/// The sphere's body over a game: shorter than the bar beside it, and small enough that its halo
/// ends inside the window ([`EDGE`] below the bar). Then the room its halo takes in the bottom-left corner. The bar
/// keeps clear of that much on both sides, so it stays centred.
const ORB_SMALL: f32 = 44.0;
const ORB_COLUMN: f32 = 144.0;
/// The height of the row the small sphere sits in, along the foot: the bar's own, on one line, so
/// the two are level.
const ORB_LINE: f32 = BAR_LINE;

/// One thing the sphere is thinking: the words, their ink, how opaque the bubble is, and how far
/// it has arrived (0..1; it rises the last few units as it appears).
struct Thought<'a> {
    text: &'a str,
    ink: Rgba,
    opacity: f32,
    arrive: f32,
}

/// What the helper says and is doing, drawn as thoughts rising from the sphere at `orb` (its
/// centre): a trail of two small dots from its top, then one bubble per thought, the first
/// nearest the sphere. They stay above `over`, the top of a bar grown tall. Returns the top of the stack and its right edge, so nothing else is
/// placed on it.
fn thoughts(b: &mut B, said: &[Thought], orb: [f32; 2], max_w: f32, over: f32, centred: bool) -> Option<(f32, f32)> {
    if said.is_empty() {
        return None;
    }
    let strongest = said.iter().map(|s| s.opacity).fold(0.0, f32::max);
    let top = orb[1] - ORB_SMALL * 0.5;
    // Beside a bar the trail leans in from the sphere's right; with the sphere alone at the foot
    // of the screen it rises straight up, and the thoughts sit centred over it.
    for (dx, dy, d) in [(22.0, 12.0, 8.0), (14.0, 26.0, 12.0)] {
        b.circle(
            orb[0] + if centred { 0.0 } else { dx },
            top - dy,
            d,
            alpha(T.plate, strongest),
            Some((1.0, alpha(T.rim, strongest))),
            118,
        );
    }
    let x = orb[0] - ORB_SMALL * 0.5;
    let (mut bottom, mut right) = ((top - 40.0).min(over), x);
    for th in said {
        let mut t = label(th.text, TEXT, BODY, th.ink, UiAlign::Left, UiAnchor::TopLeft);
        t.max_width = max_w - 32.0;
        t.line_height = 1.35;
        let [tw, th_h] = measure(&t);
        let size = [tw + 32.0, th_h + 20.0];
        // Arriving, a thought rises the last few units from the sphere and comes clear.
        let rise = (1.0 - look::ease_out(th.arrive)) * 12.0;
        let x = if centred { orb[0] - size[0] * 0.5 } else { x };
        let rect = [x, bottom - size[1] + rise, size[0], size[1]];
        let opacity = th.opacity * look::ease_out(th.arrive);
        let bubble = b.plate(rect, R_SHEET.min(size[1] * 0.5), 0.0, opacity, 118);
        t.offset = [16.0, 10.0];
        t.z = 119;
        b.text(Some(bubble), t);
        right = right.max(x + size[0]);
        bottom -= size[1] + 8.0;
    }
    Some((bottom + 8.0, right))
}

/// The text bar's font size, and its line spacing as a multiple of it.
const BAR_FONT: f32 = BODY;
const BAR_LINE_HEIGHT: f32 = 1.4;
/// The caret's width and height.
const CARET: [f32; 2] = [1.5, 20.0];
/// The most lines the bar grows to, and in a short window. Past this it shows the part of the
/// text the caret is in.
const BAR_MAX_LINES: usize = 5;
const BAR_MAX_LINES_SHORT: usize = 3;

/// The space around the bar's text, the size of its buttons and their inset, and the gap between
/// two of them. The buttons are bare glyphs, so they need no more room than that to stay apart.
const BAR_PAD: f32 = 18.0;
const BAR_BUTTON: f32 = BUTTON;
const BAR_INSET: f32 = 10.0;
const BAR_GAP: f32 = 4.0;
/// The least room for words beside the controls. With less, they take a row of their own.
const BAR_WORDS: f32 = 200.0;

/// The bar on one line: a control and the space round it.
const BAR_LINE: f32 = BAR_BUTTON + 2.0 * BAR_INSET;

/// An attached picture in the bar, square, the gap between two, and the button that takes one off.
const TILE: f32 = 56.0;
const TILE_GAP: f32 = 8.0;
const TILE_OFF: f32 = 22.0;

/// What the bar shows and how it's arranged.
struct Bar {
    /// How much of the bar's top the attached pictures take (none: 0), and how many go in a row.
    tray: f32,
    across: usize,
    /// The lines in view, as drawn.
    lines: Vec<String>,
    /// Every line of the typed text, as a range of its bytes (none for the placeholder), and the
    /// first of them in view.
    all: Vec<Range<usize>>,
    top: usize,
    ink: Rgba,
    /// The words share the controls' row. They do while they fit on it; longer, or with something
    /// pointed at riding along, they take the width above it and the bar grows upward.
    one_row: bool,
    /// Where the words start.
    text_x: f32,
}

impl Bar {
    fn height(&self) -> f32 {
        self.tray
            + if self.one_row {
                BAR_LINE
            } else {
                BAR_PAD + self.lines.len() as f32 * BAR_FONT * BAR_LINE_HEIGHT + 6.0 + BAR_BUTTON + BAR_INSET
            }
    }
}

/// How wide the bar's controls are at its left end (the small sphere in `lone`, History and the
/// eye unless it's `in_panel`) and at its right (the mind, the speaker, the microphone, Send).
fn bar_ends(st: &State, in_panel: bool, lone: bool) -> [f32; 2] {
    let step = BAR_BUTTON + BAR_GAP;
    let left = lone as u32 + if in_panel { 0 } else { 1 + st.has_game as u32 };
    let mind = button_w(&st.mind.label(), BUTTON_S, 0.0) + BAR_GAP;
    [BAR_INSET + left as f32 * step, BAR_INSET + 3.0 * step + mind]
}

/// What a bar `w` wide shows, wrapped into lines, and how it's arranged. Typed words are never
/// cut off: they wrap, and the bar grows a line at a time to hold them, up to `most`.
fn bar_form(st: &State, w: f32, most: usize, in_panel: bool, lone: bool) -> Bar {
    let across = (((w - BAR_PAD * 2.0 + TILE_GAP) / (TILE + TILE_GAP)) as usize).max(1);
    let rows = st.pictures.len().div_ceil(across) as f32;
    let tray = if rows > 0.0 { BAR_PAD + rows * (TILE + TILE_GAP) - TILE_GAP } else { 0.0 };
    Bar { tray, across, ..words_form(st, w, most, in_panel, lone) }
}

/// The bar's words and controls, without what's attached to them.
fn words_form(st: &State, w: f32, most: usize, in_panel: bool, lone: bool) -> Bar {
    let [left, right] = bar_ends(st, in_panel, lone);
    // Beside a glyph the words need a little air; at the bar's own edge, its padding.
    let text_x = if left > BAR_INSET { left + 8.0 } else { BAR_PAD };
    let beside = w - text_x - right - 8.0;
    if beside >= BAR_WORDS && st.pointing.is_none() {
        let form = Bar { one_row: true, text_x, ..bar_text(st, beside, most) };
        if form.all.len() <= 1 {
            return form;
        }
    }
    Bar { text_x: BAR_PAD, ..bar_text(st, w - BAR_PAD * 2.0 - 4.0, most) }
}

/// The bar's words wrapped into `room`, and their colour.
fn bar_text(st: &State, room: f32, most: usize) -> Bar {
    let form = |lines, ink, all, top| Bar { tray: 0.0, across: 1, lines, ink, all, top, one_row: false, text_x: 0.0 };
    if st.input.is_empty() && !st.focused {
        return form(vec!["Ask for anything".to_string()], T.text2(), Vec::new(), 0);
    }
    let all = wrap(&st.input, BAR_FONT, room);
    // The view stays where it was unless the caret has left it.
    let caret = line_of(&all, st.input.caret());
    let top = st.input.top.clamp((caret + 1).saturating_sub(most), caret).min(all.len().saturating_sub(most));
    let mut lines: Vec<String> = all.iter().skip(top).take(most).map(|r| st.input[r.clone()].to_string()).collect();
    // Marked where it goes on out of sight.
    if top > 0 {
        lines[0].insert_str(0, MORE);
    }
    if top + most < all.len()
        && let Some(last) = lines.last_mut()
    {
        last.push_str(MORE);
    }
    form(lines, T.ink, all, top)
}

/// Marks a line that has more of the text above or below it, out of view.
const MORE: &str = "…";

/// Which of `lines` the offset `at` is on.
fn line_of(lines: &[Range<usize>], at: usize) -> usize {
    lines.iter().rposition(|r| r.start <= at).unwrap_or(0)
}

/// How far along a line of the bar its first characters `s` reach. Measured up to a mark after
/// them, so spaces at the end count.
fn reach(s: &str) -> f32 {
    let wide = |s: &str| measure(&look::text(s, TEXT, BAR_FONT, [1.0; 4]))[0];
    if s.is_empty() { 0.0 } else { wide(&format!("{s}|")) - wide("|") }
}

/// Where the bar's text was drawn, in points: what turns a place on the screen into a place in
/// the words, and a line into the one above it.
#[derive(Clone, Debug, PartialEq)]
pub struct TextAt {
    /// The whole bar, x, y, width, height.
    pub bar: [f32; 4],
    /// The top left of the first line in view, and the height of a line.
    origin: [f32; 2],
    line_h: f32,
    /// Every line's range of the text, the first in view, and how many are.
    lines: Vec<Range<usize>>,
    pub top: usize,
    shown: usize,
}

impl TextAt {
    /// Whether (x, y) is on the bar.
    pub fn holds(&self, [x, y]: [f32; 2]) -> bool {
        let [bx, by, w, h] = self.bar;
        (bx..bx + w).contains(&x) && (by..by + h).contains(&y)
    }

    /// The offset in `text` nearest (x, y). Above or below the lines in view it is on the next
    /// one out of view, so a drag past the edge brings it in.
    pub fn offset(&self, text: &str, [x, y]: [f32; 2]) -> usize {
        let row = ((y - self.origin[1]) / self.line_h).floor().clamp(-1.0, self.shown as f32) as i32;
        let line = (self.top as i32 + row).clamp(0, self.lines.len().max(1) as i32 - 1);
        self.along(text, line as usize, x - self.origin[0])
    }

    /// The offset on `line` nearest `x`, measured from the start of the text.
    fn along(&self, text: &str, line: usize, x: f32) -> usize {
        let Some(r) = self.lines.get(line) else { return 0 };
        let words = &text[r.clone()];
        let lead = if line == self.top && self.top > 0 { reach(MORE) } else { 0.0 };
        let mut best = (f32::MAX, r.start);
        for i in words.char_indices().map(|(i, _)| i).chain([words.len()]) {
            let away = (lead + reach(&words[..i]) - x).abs();
            if away < best.0 {
                best = (away, r.start + i);
            }
        }
        best.1
    }

    /// The start (`back`) or the end of the line `at` is on.
    pub fn line_edge(&self, at: usize, back: bool) -> usize {
        self.lines.get(line_of(&self.lines, at)).map_or(at, |r| if back { r.start } else { r.end })
    }

    /// The place on the line above (`up`) or below, under or over `at`; past the first or the last
    /// line, the text's start or end.
    pub fn line_step(&self, text: &str, at: usize, up: bool) -> usize {
        let line = line_of(&self.lines, at);
        let to = if up { line.checked_sub(1) } else { Some(line + 1).filter(|l| *l < self.lines.len()) };
        match (to, self.lines.get(line)) {
            (Some(to), Some(r)) => self.along(text, to, reach(&text[r.start..at])),
            _ if up => 0,
            _ => text.len(),
        }
    }
}

/// Breaks `text` into lines no wider than `width` at `size`, each a range of its bytes: at spaces
/// (which end the line they're on, out of its range), and inside a word that is wider than a line
/// by itself (a path, a link).
fn wrap(text: &str, size: f32, width: f32) -> Vec<Range<usize>> {
    let wide = |r: Range<usize>| measure(&look::text(&text[r], TEXT, size, [1.0; 4]))[0];
    let mut lines = Vec::new();
    let (mut start, mut end) = (0, 0);
    let mut word = 0;
    for (i, w) in text.split(' ').enumerate() {
        let word_end = word + w.len();
        if i > 0 && end > start && wide(start..word_end) > width {
            lines.push(start..end);
            start = word;
        }
        end = word_end;
        while wide(start..end) > width && text[start..end].chars().count() > 1 {
            // The longest start of the word that fits; always at least one character.
            let mut chars = text[start..end].char_indices().map(|(i, c)| start + i + c.len_utf8());
            let mut cut = chars.next().unwrap_or(end);
            for next in chars {
                if wide(start..next) > width {
                    break;
                }
                cut = next;
            }
            lines.push(start..cut);
            start = cut;
        }
        word = word_end + 1;
    }
    lines.push(start..end);
    lines
}

/// A control in the bar's row, its left edge at `x` in the bar and its top at `y`: a bare glyph,
/// with a disc under it only while the pointer is on it. It sinks when pressed.
fn bar_control(b: &mut B, bar: EntityId, [x, y]: [f32; 2], w: f32, a: Action) -> EntityId {
    let lit = b.lit(a);
    let e = b.panel(
        Some(bar),
        UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: [x, y + b.sink(a)],
            size: [w, BAR_BUTTON],
            color: alpha(T.ink, 0.10 * lit),
            corner_radius: BAR_BUTTON * 0.5,
            z: 97,
            ..Default::default()
        },
    );
    b.act(e, a);
    e
}

/// The text bar, a rounded plate: one calm line, with the person's words (or a placeholder)
/// between History on the left and the mind, the speaker, the microphone and Send on the right.
/// The controls are bare glyphs, so the words are the only thing in it that speaks, and Send is
/// gold once there is something to send. Its lower edge sits at `bottom` and its controls never
/// move; longer words take the width above them, and it grows upward a line at a time. Where there
/// is no sphere on screen (`lone`: chat mode, or the history over a compact window) a small one
/// sits at the head of the row, so the mind's state is always somewhere to be seen.
fn bar(b: &mut B, st: &State, [x, bottom, w]: [f32; 3], most: usize, in_panel: bool, lone: bool) {
    let form = bar_form(st, w, most, in_panel, lone);
    let h = form.height();
    let line_h = BAR_FONT * BAR_LINE_HEIGHT;
    let text_y = form.tray + if form.one_row { (BAR_LINE - line_h) * 0.5 } else { BAR_PAD };
    // Gold where the caret is: the edge says the bar has the person's attention.
    let bar = b.plate([x, bottom - h, w, h], R_SHEET, if st.focused { 1.0 } else { 0.0 }, 1.0, 95);
    b.act(bar, Action::Input);
    for (i, p) in st.pictures.iter().enumerate() {
        let step = TILE + TILE_GAP;
        tile(b, bar, [BAR_PAD + (i % form.across) as f32 * step, BAR_PAD + (i / form.across) as f32 * step], p, i);
    }
    // Where the offset `at` is along `line` of the text, from the start of the words.
    let along = |line: usize, at: usize| {
        let lead = if line == form.top && form.top > 0 { reach(MORE) } else { 0.0 };
        lead + reach(&st.input[form.all[line].start..at])
    };
    let picked = st.input.selection();
    for (row, line) in (form.top..form.all.len()).take(form.lines.len()).enumerate() {
        // Under the words (spawned first, at their depth), a band on each line, as wide as what is
        // selected of it.
        let r = &form.all[line];
        let (from, to) = (picked.start.max(r.start), picked.end.min(r.end));
        if picked.is_empty() || from > to || (from == to && !r.is_empty()) {
            continue;
        }
        let (x0, x1) = (along(line, from), along(line, to));
        b.panel(
            Some(bar),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [form.text_x + x0 - 1.0, text_y + row as f32 * line_h],
                size: [(x1 - x0).max(2.0) + 2.0, line_h],
                color: T.selection(),
                corner_radius: 3.0,
                z: 96,
                ..Default::default()
            },
        );
    }
    b.text_at = Some(TextAt {
        bar: [x, bottom - h, w, h],
        origin: [x + form.text_x, bottom - h + text_y],
        line_h,
        lines: form.all.clone(),
        top: form.top,
        shown: form.lines.len(),
    });
    let mut t = label(&form.lines.join("\n"), TEXT, BAR_FONT, form.ink, UiAlign::Left, UiAnchor::TopLeft);
    t.line_height = BAR_LINE_HEIGHT;
    t.offset = [form.text_x, text_y];
    t.z = 96;
    b.text(Some(bar), t);
    // The caret, a line of its own, so the words never shift as it blinks. With words selected it
    // steps aside, as everywhere on a Mac.
    if st.focused && picked.is_empty() && st.still.fract() < 0.5 {
        let line = line_of(&form.all, st.input.caret());
        b.panel(
            Some(bar),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [
                    form.text_x + along(line, st.input.caret()) - 0.5,
                    text_y + (line - form.top) as f32 * line_h + (line_h - CARET[1]) * 0.5,
                ],
                size: CARET,
                color: T.gold,
                z: 97,
                ..Default::default()
            },
        );
    }

    // The row's left end.
    let row_y = h - BAR_INSET - BAR_BUTTON; // the row's top, in the bar
    let step = BAR_BUTTON + BAR_GAP;
    let mut at = BAR_INSET;
    if lone {
        let d = 18.0;
        sphere(b, st, x + at + BAR_BUTTON * 0.5, bottom - BAR_INSET - BAR_BUTTON * 0.5, d, 99);
        at += step;
    }
    if !in_panel {
        // History: a clock (what was made, step by step). An icon; pressing it says the rest.
        let clock = bar_control(b, bar, [at, row_y], BAR_BUTTON, Action::ToggleHistory);
        icon(b, clock, "clock", T.text2());
        at += step;
        // Beside History, which also changes the view: hide the bar, so the game has the window
        // (for a person talking to their agent elsewhere). It folds away as hands-free does.
        if st.has_game {
            let eye = bar_control(b, bar, [at, row_y], BAR_BUTTON, Action::ToggleTuck);
            icon(b, eye, "eye", T.text2());
            at += step;
        }
    }
    // The right end, from the edge in. Send: gold once there are words to send, and until then as
    // quiet as the rest.
    let ready = !st.input.trim().is_empty() || !st.pictures.is_empty();
    let mut right = w - BAR_INSET - BAR_BUTTON;
    let send = bar_control(b, bar, [right, row_y], BAR_BUTTON, Action::Send);
    if ready {
        let lit = b.lit(Action::Send);
        let flat = b.world.get::<UiPanel>(send).unwrap_or_default();
        b.world.insert(send, look::molten(flat, &T, lit));
    }
    let ink = if ready { T.primary_text } else { T.text3() };
    icon(b, send, "send", ink);
    // The microphone, beside it. Nothing listens until it's pressed, and pressing it is the way
    // into hands-free, where this bar steps aside: so here it is always at rest.
    right -= step;
    let mic = bar_control(b, bar, [right, row_y], BAR_BUTTON, Action::ToggleListen);
    icon(b, mic, "mic", T.text2());
    // The speaker, beside that: whether Velay says its replies aloud.
    right -= step;
    let speaker = bar_control(b, bar, [right, row_y], BAR_BUTTON, Action::ToggleSpeak);
    // The shape says whether it speaks, not the ink alone.
    icon(b, speaker, if st.speak { "speaker" } else { "speaker-off" }, if st.speak { T.ink } else { T.text2() });
    // The mind, left of those: which model works and how hard it thinks. Its right edge is fixed,
    // so it grows leftward when the words change and the glyphs never move.
    let mind = st.mind.label();
    let mind_w = button_w(&mind, BUTTON_S, 0.0);
    right -= mind_w + BAR_GAP;
    let chip = bar_control(b, bar, [right, row_y], mind_w, Action::ToggleMind);
    b.world.insert(chip, UiText { z: 98, ..look::text(&mind, CONTROL, SMALL, T.text2()) });
    if let Some(p) = &st.pointing {
        pointing_chip(b, Some(bar), [at + 4.0, row_y + (BAR_BUTTON - BUTTON_S) * 0.5], p, right - at - 12.0);
    }
}

/// An attached picture, the `i`th, at `at` in the bar: its thumbnail, and the button that takes it
/// off in the corner.
fn tile(b: &mut B, bar: EntityId, at: [f32; 2], thumb: &str, i: usize) {
    let picture = b.image(
        Some(bar),
        UiImage {
            texture: thumb.to_string(),
            anchor: UiAnchor::TopLeft,
            offset: at,
            size: [TILE, TILE],
            corner_radius: R_PICTURE,
            z: 96,
            ..Default::default()
        },
    );
    let a = Action::Detach(i);
    let lit = b.lit(a);
    let [red, green, blue, _] = mix(T.plate, T.ink, 0.25 * lit);
    let off = b.panel(
        Some(picture),
        UiPanel {
            anchor: UiAnchor::TopRight,
            offset: [-3.0, 3.0 + b.sink(a)],
            size: [TILE_OFF, TILE_OFF],
            // Solid, so the glyph on it reads over any picture, a white one too.
            color: [red, green, blue, 1.0],
            corner_radius: TILE_OFF * 0.5,
            z: 97,
            ..Default::default()
        },
    );
    b.act(off, a);
    let mut x = label("×", CONTROL, BODY, T.ink, UiAlign::Center, UiAnchor::Center);
    x.z = 98;
    b.text(Some(off), x);
}

/// The studio's icons: where its renderer finds each (`Studio::open` puts the bytes there), and
/// its picture. They are one family, drawn on a 24-unit square with one 1.5-unit stroke and round
/// ends, white to be tinted, so no control is heavier than its neighbour.
pub const ICONS: [(&str, &[u8]); 7] = [
    ("velay/icons/clock.png", include_bytes!("../../assets/icons/clock.png")),
    ("velay/icons/eye.png", include_bytes!("../../assets/icons/eye.png")),
    ("velay/icons/keyboard.png", include_bytes!("../../assets/icons/keyboard.png")),
    ("velay/icons/mic.png", include_bytes!("../../assets/icons/mic.png")),
    ("velay/icons/send.png", include_bytes!("../../assets/icons/send.png")),
    ("velay/icons/speaker.png", include_bytes!("../../assets/icons/speaker.png")),
    ("velay/icons/speaker-off.png", include_bytes!("../../assets/icons/speaker-off.png")),
];
/// An icon's square.
const ICON: f32 = 22.0;

/// The icon called `name` in [`ICONS`], in the middle of the control `on`.
fn icon(b: &mut B, on: EntityId, name: &str, ink: Rgba) {
    b.image(
        Some(on),
        UiImage {
            texture: format!("velay/icons/{name}.png"),
            anchor: UiAnchor::Center,
            size: [ICON, ICON],
            tint: ink,
            z: 98,
            ..Default::default()
        },
    );
}

/// What's pointed at, marked in gold like the thing itself: it rides along with the person's
/// words, typed or spoken. A capsule at `at` in `parent` (or on the screen), `room` wide at most.
fn pointing_chip(b: &mut B, parent: Option<EntityId>, at: [f32; 2], name: &str, room: f32) {
    let name = fit(name, CONTROL, SMALL, (room - 44.0).min(200.0));
    let mut l = label(&name, CONTROL, SMALL, T.ink, UiAlign::Left, UiAnchor::Left);
    l.offset = [32.0, 0.0];
    l.z = 98;
    let mut arrow = label("→", CONTROL, BODY, T.gold, UiAlign::Left, UiAnchor::Left);
    arrow.offset = [12.0, -1.0];
    arrow.z = 98;
    let chip = b.panel(
        parent,
        UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: at,
            size: [measure(&l)[0] + 44.0, BUTTON_S],
            color: alpha(T.gold, 0.16),
            corner_radius: BUTTON_S * 0.5,
            border_width: 1.0,
            border_color: alpha(T.gold, 0.6),
            z: 97,
            ..Default::default()
        },
    );
    b.text(Some(chip), arrow);
    b.text(Some(chip), l);
}

/// The "Type" capsule's width: the keyboard, the word, and the space around them.
fn type_capsule_w() -> f32 {
    40.0 + measure(&label("Type", CONTROL, SMALL, T.ink, UiAlign::Left, UiAnchor::Left))[0] + 16.0
}

/// The way back to typing in hands-free: the bar, folded into a glass capsule ("Type", with a
/// keyboard) in the bottom-right corner, where the bar slid to as it folded. It is quieter than
/// the sphere and needs no legend. `cx`, `cy` are its centre.
fn type_capsule(b: &mut B, cx: f32, cy: f32, a: Action) {
    let mut l = label("Type", CONTROL, SMALL, T.ink, UiAlign::Left, UiAnchor::Left);
    let w = type_capsule_w();
    let rect = [cx - w * 0.5, cy - BAR_BUTTON * 0.5 + b.sink(a), w, BAR_BUTTON];
    look::rest_shadow(b.world, &T, rect, BAR_BUTTON * 0.5, 96);
    let (fill, _, _) = look::button_colors(&T, false, b.lit(a));
    let e = b.panel(
        None,
        look::glass(
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0], rect[1]],
                size: [rect[2], rect[3]],
                color: fill,
                corner_radius: BAR_BUTTON * 0.5,
                z: 97,
                ..Default::default()
            },
            &T,
            0.0,
        ),
    );
    b.act(e, a);
    let glyph = b.panel(
        Some(e),
        UiPanel {
            anchor: UiAnchor::Left,
            offset: [6.0, 0.0],
            size: [BAR_BUTTON, BAR_BUTTON],
            color: [0.0; 4],
            z: 97,
            ..Default::default()
        },
    );
    icon(b, glyph, "keyboard", T.text2());
    l.offset = [40.0, 0.0];
    l.z = 98;
    b.text(Some(e), l);
}

/// The bar on its way between the foot of the screen and the "Type" capsule in the corner: one
/// plate that shrinks, rounds and slides as the sphere glides, `m` of the way to the capsule
/// (0 is the bar, 1 the capsule). Its words have stepped out; the capsule's arrive at the end. It
/// takes a click for what it is becoming, so the motion never gates input.
fn folding_bar(b: &mut B, from: [f32; 4], to: [f32; 4], m: f32, a: Action) {
    let lerp = |x: f32, y: f32| x + (y - x) * m;
    let rect = [lerp(from[0], to[0]), lerp(from[1], to[1]), lerp(from[2], to[2]), lerp(from[3], to[3])];
    let radius = lerp(R_SHEET, BAR_BUTTON * 0.5).min(rect[3] * 0.5);
    let (glass, _, _) = look::button_colors(&T, false, 0.0);
    look::rest_shadow(b.world, &T, rect, radius, 94);
    let e = b.panel(
        None,
        look::glass(
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0], rect[1]],
                size: [rect[2], rect[3]],
                color: mix(T.plate, glass, m),
                corner_radius: radius,
                z: 95,
                ..Default::default()
            },
            &T,
            0.0,
        ),
    );
    b.act(e, a);
}

/// The sheet shown before the studio starts: each thing it needs, why, and a button that grants
/// it. The system's own prompt appears only after the person presses **Allow**, so it never
/// arrives unexplained.
fn setup_sheet(b: &mut B, rows: &[SetupRow], [uw, uh]: [f32; 2]) {
    let (card_w, pad, btn_w) = (560.0_f32.min(uw - 48.0), 32.0, 136.0);
    let inner = card_w - pad * 2.0;
    let text_w = inner - btn_w - 24.0;
    let why = |r: &SetupRow| {
        let mut t = label(&r.why, TEXT, SMALL, T.text2(), UiAlign::Left, UiAnchor::TopLeft);
        t.max_width = text_w;
        t.line_height = 1.45;
        t
    };
    let heights: Vec<f32> = rows.iter().map(|r| 28.0 + measure(&why(r))[1]).collect();
    let all = rows.iter().all(|r| r.grant == Grant::Allowed);
    let rows_h = heights.iter().sum::<f32>() + 32.0 * rows.len() as f32;
    let head = 84.0; // the title and the line under it
    let card_h = pad + head + rows_h + 16.0 + BUTTON_L + pad;
    b.panel(None, UiPanel { size: [0.0, 0.0], color: look::SCRIM, z: 150, ..Default::default() });
    let rect = [(uw - card_w) * 0.5, ((uh - card_h) * 0.5).max(16.0), card_w, card_h];
    let card = b.plate(rect, R_SHEET, 0.0, 1.0, 151);
    let put = |b: &mut B, mut t: UiText, x: f32, y: f32| {
        t.offset = [x, y];
        t.z = 152;
        b.text(Some(card), t);
    };
    put(b, label("Before we begin", VOICE, HEADING, T.ink, UiAlign::Left, UiAnchor::TopLeft), pad, pad - 4.0);
    put(
        b,
        label("Each of these is yours to allow.", TEXT, BODY, T.text2(), UiAlign::Left, UiAnchor::TopLeft),
        pad,
        pad + 36.0,
    );
    let mut y = pad + head;
    // One filled capsule: the first thing still to decide, and then the way on.
    let next = rows.iter().position(|r| r.grant == Grant::Ask);
    for (i, r) in rows.iter().enumerate() {
        b.panel(
            Some(card),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [pad, y],
                size: [inner, 1.0],
                color: T.rim,
                z: 152,
                ..Default::default()
            },
        );
        y += 16.0;
        put(b, label(&r.title, TEXT, BODY, T.ink, UiAlign::Left, UiAnchor::TopLeft), pad, y);
        put(b, why(r), pad, y + 28.0);
        let rect = [pad + inner - btn_w, y + (heights[i] - BUTTON) * 0.5, btn_w, BUTTON];
        match r.grant {
            Grant::Ask => b.button(Some(card), rect, &r.ask, next == Some(i), 152, Action::Allow(i)),
            Grant::Denied => b.button(Some(card), rect, "Open Settings", false, 152, Action::Allow(i)),
            // Settled: said, not offered. Nothing to press.
            Grant::Allowed => {
                let mut l = label("Allowed", CONTROL, SMALL, T.good, UiAlign::Right, UiAnchor::TopRight);
                l.offset = [-pad - 8.0, y + (heights[i] - SMALL * 1.25) * 0.5];
                l.z = 152;
                b.text(Some(card), l);
            }
        }
        y += heights[i] + 16.0;
    }
    // The way on is filled once everything is allowed; before that it's the quiet way out.
    let rect = [pad, y + 16.0, inner, BUTTON_L];
    b.button(Some(card), rect, if all { "Continue" } else { "Not now" }, all, 152, Action::SetupDone);
}

/// The Model sheet: which Claude works for the person and how hard it thinks. Each choice takes
/// effect on a press and is kept for every world; the next request runs on it. Clicking off the
/// sheet, Return or Escape closes it, and Done is the one filled capsule.
fn mind_sheet(b: &mut B, mind: Mind, [uw, uh]: [f32; 2]) {
    let (card_w, pad) = (560.0_f32.min(uw - 48.0), 32.0);
    let inner = card_w - pad * 2.0;
    let note = |s: &str| {
        let mut t = label(s, TEXT, SMALL, T.text2(), UiAlign::Left, UiAnchor::TopLeft);
        t.max_width = inner;
        t.line_height = 1.45;
        t
    };
    let sections = [
        ("Model", "Fable is the most capable, Haiku the quickest and least costly."),
        ("Effort", "How long I think before acting. Higher is slower and more thorough."),
    ];
    let heights: Vec<f32> = sections.iter().map(|(_, n)| 28.0 + measure(&note(n))[1] + 16.0 + BUTTON).collect();
    let head = 84.0; // the title and the line under it
    let card_h = pad + head + heights.iter().sum::<f32>() + 32.0 * sections.len() as f32 + 16.0 + BUTTON_L + pad;
    let scrim = b.panel(None, UiPanel { size: [0.0, 0.0], color: look::SCRIM, z: 150, ..Default::default() });
    b.act(scrim, Action::CloseMind);
    let rect = [(uw - card_w) * 0.5, ((uh - card_h) * 0.5).max(16.0), card_w, card_h];
    let card = b.plate(rect, R_SHEET, 0.0, 1.0, 151);
    // The card itself takes a click, so a press between its controls doesn't close it.
    b.act(card, Action::Input);
    let put = |b: &mut B, mut t: UiText, x: f32, y: f32| {
        t.offset = [x, y];
        t.z = 152;
        b.text(Some(card), t);
    };
    put(b, label("Model and effort", VOICE, HEADING, T.ink, UiAlign::Left, UiAnchor::TopLeft), pad, pad - 4.0);
    put(
        b,
        label("Your next request uses these, in every world.", TEXT, BODY, T.text2(), UiAlign::Left, UiAnchor::TopLeft),
        pad,
        pad + 36.0,
    );
    let mut y = pad + head;
    for (i, (title, why)) in sections.iter().enumerate() {
        b.panel(
            Some(card),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [pad, y],
                size: [inner, 1.0],
                color: T.rim,
                z: 152,
                ..Default::default()
            },
        );
        y += 16.0;
        put(b, label(title, TEXT, BODY, T.ink, UiAlign::Left, UiAnchor::TopLeft), pad, y);
        put(b, note(why), pad, y + 28.0);
        let row_y = y + heights[i] - BUTTON;
        // One row of equal capsules, so every option is as easy to hit as the next.
        let options: Vec<(String, bool, Action)> = if i == 0 {
            Model::ALL.iter().map(|m| (m.label().to_string(), *m == mind.model, Action::Model(*m))).collect()
        } else {
            Effort::ALL.iter().map(|e| (e.label().to_string(), *e == mind.effort, Action::Effort(*e))).collect()
        };
        let n = options.len() as f32;
        let ow = (inner - 8.0 * (n - 1.0)) / n;
        for (k, (text, chosen, a)) in options.iter().enumerate() {
            b.choice(card, [pad + k as f32 * (ow + 8.0), row_y, ow, BUTTON], text, *chosen, 152, *a);
        }
        y += heights[i] + 16.0;
    }
    b.button(Some(card), [pad, y + 16.0, inner, BUTTON_L], "Done", true, 152, Action::ToggleMind);
}

/// A step's picture in the history, 16:9.
const STEP_PICTURE: [f32; 2] = [112.0, 63.0];
/// A step's height in the history, and the gap to the next.
const STEP_H: f32 = 80.0;
const STEP_GAP: f32 = 4.0;
/// Where the steps start, under the panel's title.
const STEPS_TOP: f32 = 68.0;

/// The history panel: newest at the top, going back in time as it scrolls, with the input docked
/// under the steps at `dock_top`. `width` is [`PANEL_W`], or the whole of a compact window.
/// `scroll` is how far down the steps are scrolled, in points.
fn history_panel(b: &mut B, rows: &[Row], scroll: f32, width: f32, dock_top: f32) {
    let p = b.panel(
        None,
        // Solid: the game is drawn beside the panel, not under it.
        UiPanel { anchor: UiAnchor::TopLeft, size: [width, 0.0], color: look::NIGHT, z: 80, ..Default::default() },
    );
    // Its edge against the game.
    b.panel(
        Some(p),
        UiPanel { anchor: UiAnchor::TopRight, size: [1.0, 0.0], color: T.rim, z: 81, ..Default::default() },
    );
    let mut title = label("History", VOICE, HEADING, T.ink, UiAlign::Left, UiAnchor::TopLeft);
    title.offset = [24.0, 18.0];
    title.z = 81;
    b.text(Some(p), title);
    // The way out is always there; the timelapse only once there is a change to see in it.
    let close_w = button_w("Close", BUTTON_S, 72.0);
    b.button(Some(p), [width - 16.0 - close_w, 20.0, close_w, BUTTON_S], "Close", false, 81, Action::ToggleHistory);
    if rows.len() > 1 {
        let tw = button_w("Timelapse", BUTTON_S, 0.0);
        let rect = [width - 16.0 - close_w - 8.0 - tw, 20.0, tw, BUTTON_S];
        b.button(Some(p), rect, "Timelapse", false, 81, Action::Timelapse);
    }
    if rows.is_empty() {
        let text = "Ask for something, and it becomes the first step here.";
        let mut t = label(text, TEXT, BODY, T.text2(), UiAlign::Left, UiAnchor::TopLeft);
        t.offset = [24.0, STEPS_TOP + 8.0];
        t.max_width = (width - 48.0).min(420.0);
        t.line_height = 1.4;
        t.z = 81;
        b.text(Some(p), t);
        return;
    }

    let row_w = width - 32.0;
    let pictured = rows.iter().any(|r| r.thumb.is_some());
    let text_x = if pictured { 8.0 + STEP_PICTURE[0] + 12.0 } else { 16.0 };
    // The step the world is at is open: its words in full, under its picture.
    let here = rows.iter().position(|r| r.here);
    let open = here.map(|i| OpenStep::of(&rows[i], row_w, text_x));
    let open_h = open.as_ref().map_or(STEP_H, |o| o.height);

    let view_h = (dock_top - 12.0 - STEPS_TOP).max(0.0);
    let content = rows.len() as f32 * (STEP_H + STEP_GAP) - STEP_GAP + open_h - STEP_H;
    let most = (content - view_h).max(0.0);
    b.scroll_most = most;
    let scroll = scroll.clamp(0.0, most);
    // Wide enough to hold the rows' rims whole. It only clips: the rows are placed scrolled.
    let view = b.panel(
        Some(p),
        UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: [0.0, STEPS_TOP],
            size: [width - 1.0, view_h],
            color: [0.0; 4],
            z: 81,
            ..Default::default()
        },
    );
    b.world.insert(view, UiScroll::default());
    for (i, row) in rows.iter().rev().enumerate() {
        let index = rows.len() - 1 - i;
        // The open step, when it's above this one, pushes it down.
        let pushed = if here.is_some_and(|h| h > index) { open_h - STEP_H } else { 0.0 };
        let y = i as f32 * (STEP_H + STEP_GAP) + pushed - scroll;
        let h = if row.here { open_h } else { STEP_H };
        if y + h <= 0.0 || y >= view_h {
            continue;
        }
        let ahead = here.is_some_and(|h| index > h);
        step(b, view, row, [16.0, y, row_w, h], text_x, open.as_ref().filter(|_| row.here), ahead);
    }
    if most > 0.0 {
        if scroll > 0.0 {
            // The steps go under the title from here.
            let rect = UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [0.0, STEPS_TOP - 1.0],
                size: [width - 1.0, 1.0],
                color: T.rim,
                z: 84,
                ..Default::default()
            };
            b.panel(Some(p), rect);
        }
        // Where in the steps this is, in the margin beside them.
        let bar_h = (view_h * view_h / content).max(24.0).min(view_h);
        b.panel(
            Some(p),
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [width - 10.0, STEPS_TOP + (view_h - bar_h) * scroll / most],
                size: [4.0, bar_h],
                color: alpha(T.ink, 0.24),
                corner_radius: 2.0,
                z: 84,
                ..Default::default()
            },
        );
    }
}

/// The open step's words, laid out: the step the world is at.
struct OpenStep {
    title: UiText,
    summary: Option<UiText>,
    /// When it was and what it cost, and how far down it goes.
    foot: UiText,
    height: f32,
}

impl OpenStep {
    fn of(row: &Row, row_w: f32, text_x: f32) -> OpenStep {
        let line = |s: &str, size: f32, ink: Rgba, x: f32, y: f32, lines: u32| UiText {
            offset: [x, y],
            max_width: row_w - x - 12.0,
            max_lines: lines,
            line_height: 1.3,
            z: 83,
            ..label(s, TEXT, size, ink, UiAlign::Left, UiAnchor::TopLeft)
        };
        let title = line(&row.request, BODY, T.ink, text_x, 32.0, 3);
        // Below the picture and the title, whichever is the taller.
        let mut y = (32.0 + measure(&title)[1]).max(8.0 + STEP_PICTURE[1]) + 12.0;
        let summary = (!row.summary.is_empty()).then(|| line(&row.summary, SMALL, T.text2(), 8.0, y, 5));
        if let Some(s) = &summary {
            y += measure(s)[1] + 8.0;
        }
        let foot = line(&row.meta(), SMALL, T.text2(), 8.0, y, 1);
        let height = ((y + measure(&foot)[1] + 12.0) / 4.0).ceil() * 4.0;
        OpenStep { title, summary, foot, height }
    }
}

/// One step at `rect` in the scrolling `view`. The one the world is at (`open`) is a card with a
/// gold edge and nothing to press. The rest lie on the panel's ground until the pointer is on
/// them, and then say what pressing does; `ahead` ones, gone back past, are paler.
fn step(b: &mut B, view: EntityId, row: &Row, rect: [f32; 4], text_x: f32, open: Option<&OpenStep>, ahead: bool) {
    let a = Action::Goto(row.id);
    let lit = b.lit(a);
    let base = UiPanel {
        anchor: UiAnchor::TopLeft,
        offset: [rect[0], rect[1] + if open.is_some() { 0.0 } else { b.sink(a) }],
        size: [rect[2], rect[3]],
        corner_radius: R_CARD,
        z: 81,
        ..Default::default()
    };
    let r = b.panel(
        Some(view),
        match open {
            Some(_) => UiPanel { color: T.card, border_width: 1.0, border_color: T.gold, ..base },
            None => UiPanel { color: alpha(T.card_hover, T.card_hover[3] * lit), ..base },
        },
    );
    if let Some(th) = &row.thumb {
        b.image(
            Some(r),
            UiImage {
                texture: th.display().to_string(),
                anchor: UiAnchor::TopLeft,
                offset: [8.0, 8.0],
                size: STEP_PICTURE,
                corner_radius: R_PICTURE,
                opacity: if ahead { 0.45 + 0.55 * lit } else { 1.0 },
                z: 82,
                ..Default::default()
            },
        );
    }
    if let Some(o) = open {
        let mut here = label("You're here", CONTROL, SMALL, T.gold, UiAlign::Left, UiAnchor::TopLeft);
        here.offset = [text_x, 9.0];
        here.z = 83;
        b.text(Some(r), here);
        for t in [Some(&o.title), o.summary.as_ref(), Some(&o.foot)].into_iter().flatten() {
            b.text(Some(r), t.clone());
        }
        return;
    }
    b.act(r, a);
    let ink = if ahead { mix(T.text2(), T.ink, lit) } else { T.ink };
    let mut title = label(&row.request, TEXT, BODY, ink, UiAlign::Left, UiAnchor::TopLeft);
    (title.offset, title.z) = ([text_x, 8.0], 82);
    (title.max_width, title.max_lines, title.line_height) = (rect[2] - text_x - 12.0, 2, 1.3);
    let under = 8.0 + measure(&title)[1] + 4.0;
    b.text(Some(r), title);
    // Under the pointer the quiet line says what a press does, in the same place.
    let (words, ink) = match lit > 0.5 {
        true if ahead => ("Go forward to this".into(), T.gold),
        true => ("Go back to this".into(), T.gold),
        false => (row.meta(), T.text2()),
    };
    let mut meta = label(&words, TEXT, SMALL, ink, UiAlign::Left, UiAnchor::TopLeft);
    (meta.offset, meta.z) = ([text_x, under], 82);
    (meta.max_width, meta.max_lines) = (rect[2] - text_x - 12.0, 1);
    b.text(Some(r), meta);
}

/// Spawns the overlay into `world` (a copy of the game world) for a window `w`×`h` points in
/// size. Returns which entity triggers which action on a click.
///
/// The overlay is laid out in points, so a control is one size in any window. The game's UI
/// shares the world and keeps its own unit (720 to the window's height, or what the game's
/// `UiSettings` say), so what is spawned here is converted to that unit at the end.
pub fn build(world: &mut World, st: &State, w: f32, h: f32) -> Vec<(EntityId, Action)> {
    build_all(world, st, w, h).actions
}

/// What [`build_all`] drew.
pub struct Built {
    pub actions: Vec<(EntityId, Action)>,
    /// Where the bar's text is, when there is a bar.
    pub text_at: Option<TextAt>,
    /// How far the history's steps can scroll, in points.
    pub scroll_most: f32,
}

/// [`build`], and what the studio needs to know of the result.
pub fn build_all(world: &mut World, st: &State, w: f32, h: f32) -> Built {
    let first = world.next_id();
    let (w, h) = (w.max(1.0), h.max(1.0));
    let mut b = B { world, actions: Vec::new(), touch: &st.touch, text_at: None, scroll_most: 0.0 };
    lay_out(&mut b, st, w, h);
    let built = Built { actions: b.actions, text_at: b.text_at, scroll_most: b.scroll_most };
    in_the_games_units(world, first, h);
    built
}

/// Converts everything spawned since `first` from points to the unit `world`'s screen UI is laid
/// out in, for a window `h` points tall, and undoes the game's own text scale.
fn in_the_games_units(world: &mut World, first: EntityId, h: f32) {
    let (units, text_scale) = match world.view::<velay_core::UiSettings>().values().first() {
        Some(s) => (s.ui_height, s.text_scale.clamp(0.5, 4.0)),
        None => (velay_ui::UI_HEIGHT, 1.0),
    };
    let units = if units.is_finite() && units >= 1.0 { units } else { velay_ui::UI_HEIGHT };
    let k = units / h;
    if k == 1.0 && text_scale == 1.0 {
        return;
    }
    let two = |v: &mut [f32; 2]| *v = v.map(|x| x * k);
    for id in first.0..world.next_id().0 {
        let e = EntityId(id);
        if let Some(p) = world.view_mut::<UiPanel>().get_mut(e) {
            two(&mut p.offset);
            two(&mut p.size);
            p.corner_radius *= k;
            p.border_width *= k;
        }
        if let Some(i) = world.view_mut::<UiImage>().get_mut(e) {
            two(&mut i.offset);
            two(&mut i.size);
            i.corner_radius *= k;
        }
        if let Some(t) = world.view_mut::<UiText>().get_mut(e) {
            two(&mut t.offset);
            t.max_width *= k;
            t.font_size *= k / text_scale;
        }
    }
}

/// The overlay itself, in points.
fn lay_out(b: &mut B, st: &State, uw: f32, uh: f32) {
    let (compact, short) = (look::compact(uw), look::short(uh));
    let most = if short { BAR_MAX_LINES_SHORT } else { BAR_MAX_LINES };
    // In a compact window the history covers the game instead of standing beside it, and steps
    // aside while there's a question only the person can answer.
    let covering = compact && st.history.is_some() && st.question.is_none() && !st.playing;
    let history = st.history.as_ref().filter(|_| !compact);
    let panel_open = history.is_some();
    let left = if panel_open { PANEL_W } else { 0.0 };
    let cx = left + (uw - left) * 0.5;

    // Leave to ask for comes first, on its own: nothing else competes with it.
    if let Some(rows) = &st.setup {
        setup_sheet(b, rows, [uw, uh]);
        return;
    }
    // The Model sheet, likewise on its own.
    if st.mind_open && !st.playing {
        mind_sheet(b, st.mind, [uw, uh]);
        return;
    }

    // Play and Stop, top centre. While the game runs it has the window to itself: the studio's
    // sphere and bar step aside, and only the way back stays. Play is the filled capsule while
    // playing is the person's next step; once they're typing or being asked something, that
    // takes the fill and Play waits in glass.
    if (st.has_game || st.playing) && !covering {
        let primary = !st.playing && !st.waiting && st.input.trim().is_empty() && st.question.is_none();
        let rect = [cx - 44.0, EDGE, 88.0, BUTTON];
        look::rest_shadow(b.world, &T, rect, BUTTON * 0.5, 119);
        b.button(None, rect, if st.playing { "Stop" } else { "Play" }, primary, 120, Action::TogglePlay);
    }
    if st.playing {
        return;
    }

    // The timelapse covers everything until it's clicked away.
    if let Some(img) = &st.timelapse {
        let back =
            b.panel(None, UiPanel { size: [0.0, 0.0], color: alpha(look::NIGHT, 0.96), z: 200, ..Default::default() });
        b.act(back, Action::CloseTimelapse);
        // As large as fits under the title, whichever way the window is the tighter.
        let (room_w, room_h) = (uw - 2.0 * EDGE, uh - 120.0);
        let aspect = image::image_dimensions(img).map_or(16.0 / 9.0, |(w, h)| w as f32 / h.max(1) as f32);
        let tall = room_h.min(room_w / aspect.max(0.01));
        b.image(
            Some(back),
            UiImage { texture: img.display().to_string(), size: [tall * aspect, tall], z: 201, ..Default::default() },
        );
        let mut t = label("How we got here", VOICE, HEADING, T.ink, UiAlign::Center, UiAnchor::Top);
        t.offset = [0.0, 16.0];
        t.z = 202;
        b.text(Some(back), t);
        return;
    }

    // Where the bar is. Along the foot of the screen, growing upward with what's typed, so its
    // buttons never move; in the centre of an empty world in chat mode; under the steps when the
    // history is open. Over a game in voice mode the sphere keeps the bottom-left corner, level
    // with the bar, and the bar keeps clear of that much on both sides so it stays centred.
    // Hands-free (the microphone is on) has no bar at all, whichever mode it was entered from:
    // the sphere takes the bar's place at the foot, with the way back and the speaker beside it.
    // Tucked looks like hands-free (the sphere at the foot, the bar folded into the corner), with
    // the microphone off: the person talks to their agent elsewhere.
    let hands_free = st.listen || st.tucked;
    let mode = if hands_free { Mode::Voice } else { st.mode };
    let companion = mode == Mode::Voice && st.has_game;
    let centred = mode == Mode::Chat && !st.has_game && st.question.is_none() && !panel_open;
    // In a compact window there isn't width to keep clear on both sides: the bar runs from the
    // sphere to the far edge.
    let slot = |companion: bool| {
        let most = if st.has_game { 720.0_f32 } else { 640.0 };
        if companion && compact {
            (left + ORB_COLUMN, most.min(uw - left - ORB_COLUMN - EDGE))
        } else {
            let w = most.min(uw - left - if companion { ORB_COLUMN * 2.0 } else { 80.0 });
            (cx - w * 0.5, w)
        }
    };
    let (bar_x, bar_w) = slot(companion);
    // The bar's lower edge in an empty world: a little under the middle.
    let middle = (uh * 17.0 / 30.0).round();
    let foot = uh - EDGE;
    let (bar_x, bar_bottom, bar_w) = if panel_open {
        (16.0, uh - 16.0, PANEL_W - 32.0)
    } else if centred {
        (bar_x, middle, bar_w)
    } else {
        (bar_x, foot, bar_w)
    };
    let bar_top = bar_bottom - bar_form(st, bar_w, most, panel_open, st.mode == Mode::Chat).height();
    // What everything over the game stays above. With the history open the bar is in the panel,
    // and the line a one-row bar would draw is kept, so nothing jumps when the panel opens.
    let floor = if panel_open || centred || hands_free { foot - ORB_LINE } else { bar_top };
    // The small sphere: in the corner beside the bar, or at the centre of the foot in hands-free.
    // It glides between the two (`hands`); everything else is already where it will be.
    let corner = left + ORB_COLUMN * 0.5;
    let fold = st.hands;
    let orb = [corner + (cx - corner) * fold, foot - ORB_LINE * 0.5];
    // Where the bar folds to: the bottom-right corner, the sphere's corner mirrored. Sphere and
    // bar both shift right together, so the order on screen never swaps: the mind, then the words.
    let capsule = [uw - ORB_COLUMN * 0.5, orb[1]];
    let folding = st.hands > 0.0 && st.hands < 1.0 && !panel_open;

    // History over a compact window: the steps and the bar, or in hands-free the sphere and the
    // way back, and nothing else until it's closed.
    if let Some(rows) = st.history.as_ref().filter(|_| covering) {
        if hands_free {
            history_panel(b, rows, st.history_scroll, uw, foot - ORB_LINE);
            sphere(b, st, cx, orb[1], ORB_SMALL, 92);
            let back = if st.listen { Action::ToggleListen } else { Action::ToggleTuck };
            type_capsule(b, capsule[0], capsule[1], back);
        } else {
            let w = uw - 32.0;
            let dock = uh - 16.0;
            history_panel(b, rows, st.history_scroll, uw, dock - bar_form(st, w, most, true, true).height());
            bar(b, st, [16.0, dock, w], most, true, true);
        }
        return;
    }

    // History: the steps, with the input docked under them.
    if let Some(rows) = history {
        history_panel(b, rows, st.history_scroll, PANEL_W, if hands_free { uh - 16.0 } else { bar_top });
        if !hands_free {
            bar(b, st, [bar_x, bar_bottom, bar_w], most, true, st.mode == Mode::Chat);
        }
    }

    // What it said and what it's doing rise from the small sphere as thoughts. The progress note
    // is nearest the sphere, so it stays put while the line above it fades.
    let mut thought_edge = None;
    if companion {
        let mut said = Vec::new();
        if let Some(n) = &st.note {
            said.push(Thought { text: n, ink: T.text2(), opacity: 1.0, arrive: 1.0 });
        }
        if let Some((s, a)) = &st.subtitle {
            said.push(Thought { text: s, ink: T.ink, opacity: *a, arrive: st.arrive });
        }
        if said.is_empty() && st.greeting && st.question.is_none() {
            let text = if st.listen { GREETING } else { GREETING_TYPED };
            said.push(Thought { text, ink: T.ink, opacity: 1.0, arrive: 1.0 });
        }
        let room = if hands_free { 520.0_f32.min(uw - left - 48.0) } else { 420.0_f32.min(uw - orb[0] - 16.0) };
        thought_edge = thoughts(b, &said, orb, room, floor - 16.0, hands_free);
    }

    // Where there's no small sphere to think them, Velay's words float in the open: under the
    // big sphere, or by the bar in chat. What it said, then the quiet progress note under it
    // (with the sphere, where the person is already looking); or, first open with nothing asked
    // yet, what to do, in the helper's own voice. They stack up from the bar, each as tall as
    // its words, so a long line never lands on the next.
    let mut lines: Vec<(UiText, f32)> = Vec::new();
    if !companion {
        let voice = |s: &str, size: f32| {
            let mut t = label(s, VOICE, size, T.ink, UiAlign::Center, UiAnchor::Top);
            t.max_width = 760.0_f32.min(uw - left - 48.0);
            t.line_height = 1.3;
            t.shadow = 0.9;
            t.z = 120;
            t
        };
        if let Some((s, a)) = &st.subtitle {
            let arrived = look::ease_out(st.arrive);
            let mut t = voice(s, LARGE);
            t.opacity = *a * arrived;
            lines.push((t, (1.0 - arrived) * 12.0));
        }
        if let Some(n) = &st.note {
            lines.push((UiText { font: TEXT.into(), ..voice(n, BODY) }, 0.0));
        }
        if lines.is_empty() && st.greeting && mode == Mode::Voice && st.question.is_none() {
            lines.push((voice(if st.listen { GREETING } else { GREETING_TYPED }, HEADING), 0.0));
        }
    }
    let heights: Vec<f32> = lines.iter().map(|(t, _)| measure(t)[1]).collect();
    let stack_h = heights.iter().sum::<f32>() + 12.0 * lines.len().saturating_sub(1) as f32;
    let stack_top = if centred { bar_bottom + 40.0 } else { floor - 28.0 - stack_h };
    let text_top = (!lines.is_empty() && !centred).then_some(stack_top);

    // A demonstration's title, under Play.
    let banner_y = EDGE + BUTTON + 16.0;
    if let Some(bn) = &st.banner {
        let mut t = label(bn, VOICE, DISPLAY, T.ink, UiAlign::Center, UiAnchor::Top);
        t.offset = [cx - uw * 0.5, banner_y];
        t.max_width = 600.0_f32.min(uw - left - 48.0);
        t.shadow = 0.9;
        t.z = 120;
        b.text(None, t);
    }

    // A question that's the person's to answer: variants side by side, or choices. One calm card:
    // the question in Velay's voice, then the answers under it, sized to what they say so nothing
    // is cut off. The first answer is the filled one. The card keeps clear of everything else:
    // above the bar, above Velay's floating words and the sphere's thoughts, below the big
    // sphere or the Play button; its pictures shrink before it would land on any of them. If
    // there still isn't room for both, the question stays and the floating words give way: they
    // pass, and the question is what the person has to answer.
    let mut words_fit = true;
    // The big sphere's centre and size while it's asking: above the card, the pair of them
    // coming down from the top of a tall window.
    let asking = if short { [56.0, 48.0] } else { [120.0 + ((uh - 720.0) * 0.4).max(0.0), 80.0] };
    if let Some(q) = &st.question {
        let pad = 28.0;
        let n = q.variants.len().max(1) as f32;
        let wide = uw - left - 80.0;
        let tile_w0 = (wide / n - 24.0).min(420.0);
        let card_w0 = if q.variants.is_empty() { 560.0_f32.min(uw - left - 48.0) } else { (tile_w0 + 24.0) * n + 24.0 };
        let mut clear = floor - 24.0;
        if let Some((top, right)) = thought_edge
            && cx - card_w0 * 0.5 < right + 16.0
        {
            clear = clear.min(top - 16.0);
        }
        let under_sphere = mode == Mode::Voice && !st.has_game;
        let ceiling = if under_sphere {
            asking[0] + asking[1] * 0.5 + if short { 20.0 } else { 56.0 }
        } else if st.banner.is_some() {
            banner_y + DISPLAY * 1.25 + 16.0
        } else if st.has_game {
            banner_y
        } else {
            16.0
        };
        let question = |inner: f32| {
            let mut qt = label(&q.text, VOICE, HEADING, T.ink, UiAlign::Center, UiAnchor::Top);
            qt.max_width = inner;
            qt.line_height = 1.3;
            qt
        };
        let gap = 12.0;
        let widths: Vec<f32> = q.choices.iter().map(|c| button_w(c, BUTTON_L, 128.0)).collect();
        let row_w = widths.iter().sum::<f32>() + gap * widths.len().saturating_sub(1) as f32;
        // The card as it would sit with `ground` under it: (tile width, card width, question
        // height, each stacked answer's height or none if they sit side by side, card height, top).
        let fit_above = |ground: f32| {
            // The pictures take the height that's left after the question and their labels. A
            // narrower card can wrap the question onto another line, which leaves less again, so
            // it's worked out a few times until it settles.
            let (mut tile_w, mut card_w) = (tile_w0, card_w0);
            for _ in 0..4 {
                let text_h = measure(&question(card_w - pad * 2.0))[1];
                let tile_h_room = ground - ceiling - (pad + text_h + 20.0 + 40.0 + pad);
                tile_w = tile_w.min(tile_h_room * 16.0 / 9.0).max(120.0);
                if !q.variants.is_empty() {
                    card_w = ((tile_w + 24.0) * n + 24.0).max(320.0_f32.min(card_w0));
                }
            }
            let inner = card_w - pad * 2.0;
            let text_h = measure(&question(inner))[1];
            // Answers side by side when they fit, each as wide as its words; stacked when they
            // don't, each as tall as its words.
            let tall: Option<Vec<f32>> = (row_w > inner).then(|| {
                q.choices
                    .iter()
                    .map(|c| {
                        let mut l = look::text(c, CONTROL, BODY, [1.0; 4]);
                        l.max_width = inner - BUTTON_L;
                        (measure(&l)[1] + 20.0).max(BUTTON_L)
                    })
                    .collect()
            });
            let body_h = if !q.variants.is_empty() {
                tile_w * 9.0 / 16.0 + 40.0
            } else if q.choices.is_empty() {
                0.0
            } else {
                tall.as_ref().map_or(BUTTON_L, |t| t.iter().sum::<f32>() + 8.0 * (t.len() - 1) as f32)
            };
            let card_h = pad + text_h + 20.0 + body_h + pad;
            let card_y = if under_sphere {
                ceiling
            } else if st.has_game {
                (ground - card_h).max(ceiling)
            } else {
                ((ceiling + ground - card_h) * 0.5).max(ceiling)
            };
            (tile_w, card_w, text_h, tall, card_h, card_y)
        };
        let mut placed = fit_above(text_top.map_or(clear, |t| clear.min(t - 16.0)));
        if let Some(t) = text_top
            && placed.5 + placed.4 > clear.min(t - 16.0) + 0.5
        {
            words_fit = false;
            placed = fit_above(clear);
        }
        let (tile_w, card_w, text_h, tall, card_h, card_y) = placed;
        let (tile_h, inner) = (tile_w * 9.0 / 16.0, card_w - pad * 2.0);
        let card = b.plate([cx - card_w * 0.5, card_y, card_w, card_h], R_SHEET, 0.0, 1.0, 110);
        let mut qt = question(inner);
        qt.offset = [0.0, pad - 4.0];
        qt.z = 111;
        b.text(Some(card), qt);
        let body_y = pad + text_h + 20.0;
        if !q.variants.is_empty() {
            let x0 = (card_w - (tile_w + 24.0) * n + 24.0) * 0.5;
            for (i, (lab, img)) in q.variants.iter().enumerate() {
                let a = Action::Answer(i);
                let lit = b.lit(a);
                let x = x0 + i as f32 * (tile_w + 24.0);
                let tile = b.panel(
                    Some(card),
                    UiPanel {
                        anchor: UiAnchor::TopLeft,
                        offset: [x, body_y + b.sink(a)],
                        size: [tile_w, tile_h + 40.0],
                        color: mix(T.card, T.card_hover, lit),
                        corner_radius: R_CARD,
                        border_width: 1.0,
                        border_color: look::rim(&T, lit),
                        z: 111,
                        ..Default::default()
                    },
                );
                b.act(tile, a);
                if let Some(img) = img {
                    b.image(
                        Some(tile),
                        UiImage {
                            texture: img.display().to_string(),
                            anchor: UiAnchor::Top,
                            size: [tile_w, tile_h],
                            corner_radius: R_CARD,
                            z: 112,
                            ..Default::default()
                        },
                    );
                }
                let name = fit(lab, TEXT, BODY, tile_w - 24.0);
                let mut l = label(&name, TEXT, BODY, T.ink, UiAlign::Center, UiAnchor::Bottom);
                l.offset = [0.0, -10.0];
                l.z = 112;
                b.text(Some(tile), l);
            }
        } else {
            let mut x = (card_w - row_w) * 0.5;
            let mut y = body_y;
            for (i, c) in q.choices.iter().enumerate() {
                let rect = match &tall {
                    Some(tall) => {
                        let r = [pad, y, inner, tall[i]];
                        y += tall[i] + 8.0;
                        r
                    }
                    None => {
                        let r = [x, body_y, widths[i], BUTTON_L];
                        x += widths[i] + gap;
                        r
                    }
                };
                // One filled answer, the rest quiet: the eye lands on the likely one first.
                b.button(Some(card), rect, c, i == 0, 111, Action::Answer(i));
            }
        }
    }
    if words_fit {
        let mut y = stack_top;
        for ((mut t, rise), h) in lines.into_iter().zip(heights) {
            t.offset = [cx - uw * 0.5, y + rise];
            b.text(None, t);
            y += h + 12.0;
        }
    }

    // The sphere and the bar. Voice mode has both: the sphere for talking, and a text bar at
    // the bottom for when typing is easier. Chat mode is the bar alone, with a small sphere in it.
    match (mode, st.has_game) {
        // A question is up: the sphere moves above it, smaller, instead of sitting behind it.
        (Mode::Voice, false) if st.question.is_some() => {
            sphere(b, st, cx, asking[0], asking[1], 92);
        }
        (Mode::Voice, false) => {
            sphere(b, st, cx, (uh * 5.0 / 12.0).round(), if short { 140.0 } else { 200.0 }, 92);
        }
        // Small, in the corner to the left of the bar: its halo fades out before the bar.
        (Mode::Voice, true) => {
            sphere(b, st, orb[0], orb[1], ORB_SMALL, 92);
        }
        _ => {}
    }
    if folding {
        // Between the two: the bar as it is when typing, folding into the capsule (or back out).
        let t_centred = st.mode == Mode::Chat && !st.has_game && st.question.is_none();
        let (t_x, t_w) = slot(st.mode == Mode::Voice && st.has_game);
        let t_bottom = if t_centred { middle } else { foot };
        let t_h = bar_form(st, t_w, most, false, st.mode == Mode::Chat).height();
        let from = [t_x, t_bottom - t_h, t_w, t_h];
        let w = type_capsule_w();
        let to = [capsule[0] - w * 0.5, capsule[1] - BAR_BUTTON * 0.5, w, BAR_BUTTON];
        let back = if st.listen {
            Action::ToggleListen
        } else if st.tucked {
            Action::ToggleTuck
        } else {
            Action::Input
        };
        folding_bar(b, from, to, fold, back);
    } else if hands_free {
        // No bar: the person speaks, and points at the game while they do. Velay always answers
        // aloud here, so there is no speaker to turn off. Sphere and bar have both shifted right:
        // the sphere to the centre, the bar folded into "Type" in the bottom-right corner, the
        // sphere's old corner mirrored. What's being pointed at rides on the sphere's left,
        // balancing it; with no game yet (the big sphere is up in the middle) it's at the centre.
        type_capsule(b, capsule[0], capsule[1], if st.listen { Action::ToggleListen } else { Action::ToggleTuck });
        if let Some(p) = &st.pointing {
            let half = if st.has_game { ORB_COLUMN * 0.5 } else { 0.0 };
            let room = if st.has_game { cx - half - left - EDGE } else { uw - left - 2.0 * ORB_COLUMN };
            let name = fit(p, CONTROL, SMALL, (room - 44.0).min(200.0));
            let chip_w = measure(&label(&name, CONTROL, SMALL, T.ink, UiAlign::Left, UiAnchor::Left))[0] + 44.0;
            let x = if st.has_game { cx - half - chip_w } else { cx - chip_w * 0.5 };
            pointing_chip(b, None, [x, orb[1] - BUTTON_S * 0.5], p, room);
        }
    } else if !panel_open {
        bar(b, st, [bar_x, bar_bottom, bar_w], most, false, st.mode == Mode::Chat);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::Parent;

    /// Tucked (the person talks to their agent elsewhere): no text bar over the game, the bar
    /// folded into the corner capsule that brings it back, and the microphone stays off.
    #[test]
    fn tucked_folds_the_bar_away_without_listening() {
        let mut st = state(Mode::Voice, true);
        st.tucked = true;
        st.hands = 1.0;
        let mut w = World::new();
        let acts = build(&mut w, &st, 1280.0, 800.0);
        assert!(acts.iter().any(|a| a.1 == Action::ToggleTuck), "the capsule brings the bar back");
        assert!(!acts.iter().any(|a| a.1 == Action::Send), "no text bar to send from");
        assert!(!acts.iter().any(|a| a.1 == Action::ToggleListen), "nothing turns the microphone on");
        st.tucked = false;
        st.hands = 0.0;
        let mut w = World::new();
        let acts = build(&mut w, &st, 1280.0, 800.0);
        assert!(acts.iter().any(|a| a.1 == Action::ToggleTuck), "the eye sits beside History in the bar");
    }

    fn state(mode: Mode, has_game: bool) -> State {
        State {
            mode,
            sphere: Sphere::Thinking,
            t: 0.3,
            turn: 0.9,
            has_game,
            input: Field::default(),
            pictures: Vec::new(),
            still: 0.0,
            subtitle: None,
            note: None,
            greeting: false,
            history: None,
            history_scroll: 0.0,
            question: None,
            pointing: None,
            banner: None,
            timelapse: None,
            playing: false,
            waiting: false,
            listen: false,
            speak: true,
            hands: 0.0,
            focused: false,
            mind: Mind::default(),
            mind_open: false,
            tucked: false,
            setup: None,
            arrive: 1.0,
            touch: Touch::default(),
        }
    }

    fn issues(world: &World) -> Vec<velay_ui::Issue> {
        let layout =
            velay_ui::layout_world(world, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| Some((16, 9)));
        velay_ui::check(world, &layout, &velay_ui::CheckOptions::default())
    }

    fn rect_of(world: &World, e: EntityId) -> [f32; 4] {
        let layout =
            velay_ui::layout_world(world, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| Some((16, 9)));
        layout.get(e).unwrap().rect
    }

    #[test]
    fn the_setup_sheet_stands_alone_and_each_undecided_row_can_be_allowed() {
        let row = |title: &str, grant| SetupRow {
            title: title.into(),
            why: "Because it helps.".into(),
            grant,
            ask: "Allow".into(),
        };
        let mut st = state(Mode::Voice, false);
        st.setup = Some(vec![row("Microphone", Grant::Allowed), row("Your Claude Code", Grant::Ask)]);
        let mut w = World::new();
        let acts: Vec<Action> = build(&mut w, &st, 1280.0, 720.0).into_iter().map(|a| a.1).collect();
        // Nothing to press on a row that's allowed; no bar or sphere behind the sheet.
        assert_eq!(acts, vec![Action::Allow(1), Action::SetupDone]);
        let texts: Vec<String> = w.view::<UiText>().iter().map(|(_, t)| t.text.clone()).collect();
        assert!(texts.iter().any(|t| t == "Not now") && !texts.iter().any(|t| t == "Continue"), "{texts:?}");
        // Refused to the system: the row leads to its settings. All allowed: the way on.
        st.setup = Some(vec![row("Microphone", Grant::Denied)]);
        let mut w = World::new();
        build(&mut w, &st, 1280.0, 720.0);
        assert!(w.view::<UiText>().iter().any(|(_, t)| t.text == "Open Settings"));
        st.setup = Some(vec![row("Microphone", Grant::Allowed)]);
        let mut w = World::new();
        build(&mut w, &st, 1280.0, 720.0);
        assert!(w.view::<UiText>().iter().any(|(_, t)| t.text == "Continue"));
    }

    #[test]
    fn a_clicked_text_bar_shows_a_caret_and_a_gold_edge() {
        let edge = |st: &State| {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            let bar = acts.iter().find(|a| a.1 == Action::Input && w.get::<UiPanel>(a.0).is_some_and(|p| p.z == 95));
            let border = w.get::<UiPanel>(bar.unwrap().0).unwrap().gild;
            (border, w.view::<UiText>().iter().any(|(_, t)| t.text == "Ask for anything"))
        };
        let mut st = state(Mode::Chat, true);
        let (idle, hint) = edge(&st);
        assert!(hint, "unselected and empty: the hint");
        st.focused = true;
        let (lit, hint) = edge(&st);
        assert!(idle == 0.0 && lit == 1.0 && !hint, "selected: a gold edge, the caret instead of the hint");
    }

    #[test]
    fn attached_pictures_sit_over_the_words_and_each_can_be_taken_off() {
        let look_at = |st: &State| {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            let find = |a: Action| {
                let e = acts.iter().find(|x| x.1 == a && w.get::<UiPanel>(x.0).is_some_and(|p| p.z != 201))?.0;
                Some(rect_of(&w, e))
            };
            let gold = w.get::<UiPanel>(acts.iter().find(|x| x.1 == Action::Send).unwrap().0).unwrap().liquid_metal;
            (find(Action::Input).unwrap(), find(Action::Send).unwrap(), find(Action::Detach(1)), gold, issues(&w))
        };
        let mut st = state(Mode::Chat, true);
        let (bar, send, off, quiet, _) = look_at(&st);
        assert!(off.is_none());
        st.pictures = vec!["a.png".into(), "b.png".into()];
        let (grown, moved, off, gold, issues) = look_at(&st);
        assert!(issues.is_empty(), "{issues:#?}");
        assert_eq!(send, moved, "the controls stay where they were");
        assert_eq!(grown[3], bar[3] + BAR_PAD + TILE, "the bar grows upward by a row of pictures");
        let off = off.expect("a button takes the second one off");
        assert!(off[1] > grown[1] && off[1] + off[3] < send[1], "over the words' row");
        assert!(gold != quiet, "pictures alone are enough to send");
    }

    #[test]
    fn typed_words_wrap_and_the_bar_grows_to_hold_them() {
        let bar_and_text = |st: &State| {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            let bar = acts.iter().find(|a| a.1 == Action::Input && w.get::<UiPanel>(a.0).is_some_and(|p| p.z == 95));
            let rect = rect_of(&w, bar.unwrap().0);
            let text =
                w.view::<UiText>().iter().find(|(_, t)| t.z == 96 && t.align == UiAlign::Left).unwrap().1.text.clone();
            (rect, text, issues(&w))
        };
        let said = "there's no dimensions to these cards, it doesn't look like they have any thickness at all \
                    and a path/that/is/far/too/long/to/fit/on/one/line/of/the/bar/however/wide/the/window/is/made";
        for (mode, has_game, pointing) in [
            (Mode::Chat, true, true),
            (Mode::Chat, false, false),
            (Mode::Voice, true, false),
            (Mode::Voice, false, true),
        ] {
            let mut st = state(mode, has_game);
            st.focused = true;
            let (one, _, _) = bar_and_text(&st);
            st.input = said.into();
            st.pointing = pointing.then(|| "Card 10D Corner".to_string());
            let (grown, text, issues) = bar_and_text(&st);
            // Every word is there, on more than one line, and nothing is cut with an ellipsis.
            assert_eq!(text.replace('\n', " ").replace("  ", " ").replace(' ', ""), said.replace(' ', ""));
            assert!(text.contains('\n') && !text.contains('…'), "{text:?}");
            assert_eq!(one[3], BAR_LINE, "empty, the bar is one line");
            // It grew upward: taller, with its lower edge where it was.
            assert!(grown[3] > one[3] + 20.0, "{grown:?} vs {one:?}");
            assert!((grown[1] + grown[3] - one[1] - one[3]).abs() < 0.01);
            assert!(issues.is_empty(), "{mode:?} {has_game}: {issues:#?}");
            // Far more than fits: the end stays in view, marked as continuing from above.
            st.input = format!("{said} ").repeat(12).into();
            let (_, text, issues) = bar_and_text(&st);
            assert_eq!(text.lines().count(), BAR_MAX_LINES);
            assert!(text.starts_with('…') && text.ends_with("made "), "{text:?}");
            assert!(issues.is_empty(), "{mode:?} {has_game}: {issues:#?}");
        }
    }

    #[test]
    fn a_running_game_has_the_window_to_itself() {
        let acts = |st: &State| -> Vec<Action> {
            build(&mut World::new(), st, 1280.0, 720.0).into_iter().map(|a| a.1).collect()
        };
        let mut st = state(Mode::Voice, true);
        assert!(acts(&st).contains(&Action::TogglePlay) && acts(&st).contains(&Action::Send));
        st.playing = true;
        assert_eq!(acts(&st), vec![Action::TogglePlay], "only the way back");
        // Nothing to play in an empty world.
        assert!(!acts(&state(Mode::Voice, false)).contains(&Action::TogglePlay));
    }

    #[test]
    fn the_wireframe_layouts() {
        // Voice, no game: the sphere in the middle.
        let mut w = World::new();
        let acts = build(&mut w, &state(Mode::Voice, false), 1280.0, 720.0);
        let body = acts.iter().find(|a| a.1 == Action::Input).unwrap().0;
        let r = rect_of(&w, body);
        assert!((r[0] + r[2] * 0.5 - 640.0).abs() < 1.0 && r[1] + r[3] * 0.5 < 360.0, "centred: {r:?}");
        // Voice, with a game: the sphere in the bottom-left corner, to the left of the text bar.
        let mut w = World::new();
        let acts = build(&mut w, &state(Mode::Voice, true), 1280.0, 720.0);
        let inputs: Vec<[f32; 4]> = acts.iter().filter(|a| a.1 == Action::Input).map(|a| rect_of(&w, a.0)).collect();
        let (orb, bar) = (inputs[0], inputs[1]);
        assert!(bar[1] > 600.0 && (bar[0] + bar[2] * 0.5 - 640.0).abs() < 1.0, "a text bar at the bottom: {bar:?}");
        assert!(orb[0] < 120.0 && orb[0] + orb[2] < bar[0], "the sphere sits to its left, in the corner: {orb:?}");
        assert!(orb[1] > bar[1] && orb[1] + orb[3] < bar[1] + bar[3], "level with the bar: {orb:?}");
        // Voice, no game: the same bar under the big sphere, for when typing is easier.
        let mut w = World::new();
        let acts = build(&mut w, &state(Mode::Voice, false), 1280.0, 720.0);
        let bar = rect_of(&w, acts.iter().filter(|a| a.1 == Action::Input).nth(1).expect("a text bar").0);
        assert!(bar[1] > 600.0, "{bar:?}");
        assert!(acts.iter().any(|a| a.1 == Action::Send));
        // Chat: a text bar, centred with no game and at the bottom with one; no sphere.
        for (game, low) in [(false, false), (true, true)] {
            let mut w = World::new();
            let acts = build(&mut w, &state(Mode::Chat, game), 1280.0, 720.0);
            let bar = acts.iter().find(|a| a.1 == Action::Input).unwrap().0;
            let r = rect_of(&w, bar);
            assert!((r[0] + r[2] * 0.5 - 640.0).abs() < 1.0);
            assert_eq!(r[1] > 600.0, low, "{r:?}");
            assert!(acts.iter().any(|a| a.1 == Action::Send));
        }
        // What it says rises above the sphere as thoughts: the note nearest it, the reply over
        // that, both starting at the sphere's left edge and clear of its top.
        let mut st = state(Mode::Voice, true);
        st.subtitle = Some(("The tower is ready to look at.".into(), 1.0));
        st.note = Some("Painting the bricks".into());
        let mut w = World::new();
        build(&mut w, &st, 1280.0, 720.0);
        let layout = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| None);
        let bubble = |text: &str| {
            let e = w.view::<UiText>().iter().find(|(_, t)| t.text == text).unwrap().0;
            layout.get(w.get::<Parent>(e).expect("in a bubble").entity).unwrap().rect
        };
        let (said, note) = (bubble("The tower is ready to look at."), bubble("Painting the bricks"));
        assert!((said[0] - orb[0]).abs() < 4.0 && (note[0] - orb[0]).abs() < 4.0, "{said:?} {note:?} {orb:?}");
        assert!(said[1] + said[3] < note[1] && note[1] + note[3] < orb[1], "stacked above it: {said:?} {note:?}");
        assert!(issues(&w).is_empty(), "{:#?}", issues(&w));
        // A new world in voice mode greets the person under the sphere; the progress note takes
        // that place once there is one, and neither is up at the top of the screen.
        let text_at = |st: &State, text: &str| {
            let mut w = World::new();
            build(&mut w, st, 1280.0, 720.0);
            let layout = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| None);
            let e = w.view::<UiText>().iter().find(|(_, t)| t.text == text).map(|(e, _)| e)?;
            layout.get(e).and_then(|el| el.text_rect)
        };
        let mut st = state(Mode::Voice, false);
        st.greeting = true;
        (st.listen, st.hands) = (true, 1.0);
        let g = text_at(&st, GREETING).expect("the greeting shows");
        assert!(g[1] > 500.0 && g[1] + g[3] < 638.0 && (g[0] + g[2] * 0.5 - 640.0).abs() < 1.0, "{g:?}");
        st.note = Some("Setting up the solitaire table".into());
        assert!(text_at(&st, GREETING).is_none(), "the note replaces the greeting");
        let n = text_at(&st, "Setting up the solitaire table").unwrap();
        assert!(n[1] > 500.0 && n[1] + n[3] < 638.0, "the note sits with the sphere: {n:?}");
        st.listen = false;
        st.mode = Mode::Chat;
        assert!(text_at(&st, GREETING).is_none(), "chat mode has its own placeholder");
        // The microphone off: nobody is asked to speak.
        st.mode = Mode::Voice;
        st.note = None;
        assert!(text_at(&st, GREETING).is_none() && text_at(&st, GREETING_TYPED).is_some());
        // History open: the panel on the left with the input docked at its bottom.
        let mut st = state(Mode::Voice, true);
        st.history = Some(vec![Row {
            id: 1,
            request: "a red tower".into(),
            summary: "added a tower".into(),
            thumb: None,
            cost: None,
            ..Default::default()
        }]);
        let mut w = World::new();
        let acts = build(&mut w, &st, 1280.0, 720.0);
        assert!(acts.contains(&(acts.iter().find(|a| a.1 == Action::Goto(1)).unwrap().0, Action::Goto(1))));
        let bar = acts.iter().find(|a| a.1 == Action::Input).unwrap().0;
        let r = rect_of(&w, bar);
        assert!(r[0] < PANEL_W && r[1] > 600.0, "docked at the panel's bottom: {r:?}");
    }

    #[test]
    fn every_state_passes_velays_own_layout_checks() {
        for mode in [Mode::Voice, Mode::Chat] {
            for game in [false, true] {
                for s in [Sphere::Idle, Sphere::Listening, Sphere::Thinking, Sphere::Working, Sphere::NeedsYou] {
                    let mut st = state(mode, game);
                    st.sphere = s;
                    st.input = "make the tower twice as tall and paint it the colour of old brick".into();
                    st.subtitle = Some(("The tower is ready to look at.".into(), 1.0));
                    st.note = Some("The statue's face, about 10 minutes".into());
                    st.pointing = Some("tower".into());
                    st.question = Some(Question {
                        id: 3,
                        text: "Which tower?".into(),
                        choices: vec![],
                        variants: vec![("Short".into(), Some("a.png".into())), ("Tall".into(), Some("b.png".into()))],
                    });
                    let mut w = World::new();
                    build(&mut w, &st, 1280.0, 720.0);
                    let found = issues(&w);
                    assert!(found.is_empty(), "{mode:?} game={game} {s:?}: {found:#?}");
                }
            }
        }
        let mut st = state(Mode::Chat, true);
        st.history = Some(
            (1..=30)
                .map(|i| Row {
                    id: i,
                    request: format!("request number {i} with quite a lot of words in it"),
                    summary: "what changed".into(),
                    thumb: Some("t.png".into()),
                    cost: Some("$0.02".into()),
                    ..Default::default()
                })
                .collect(),
        );
        st.question = Some(Question {
            id: 1,
            text: "Stone or wood?".into(),
            choices: vec!["Stone".into(), "Wood".into()],
            variants: vec![],
        });
        let mut w = World::new();
        build(&mut w, &st, 1280.0, 720.0);
        assert!(issues(&w).is_empty(), "{:#?}", issues(&w));
    }
    /// Every state the design principles' tests are run on: each mode, with and without a game,
    /// plain, typing, and being asked something.
    fn views() -> Vec<State> {
        let mut out = Vec::new();
        for mode in [Mode::Voice, Mode::Chat] {
            for game in [false, true] {
                let plain = state(mode, game);
                let mut typing = plain.clone();
                typing.input = "a red tower".into();
                let mut asked = plain.clone();
                asked.question = Some(Question {
                    id: 1,
                    text: "Stone or wood?".into(),
                    choices: vec!["Stone".into(), "Wood".into(), "Something else".into()],
                    variants: vec![],
                });
                let mut shown = typing.clone();
                shown.pictures = (0..super::super::picture::MOST).map(|i| format!("{i}.png")).collect();
                out.extend([plain, typing, asked, shown]);
            }
        }
        // Hands-free, where there is no bar: plain, and being asked something.
        for mut st in out.clone().into_iter().filter(|s| s.mode == Mode::Voice && s.input.is_empty()) {
            (st.listen, st.hands) = (true, 1.0);
            out.push(st);
        }
        out
    }

    /// Every state the studio can be in, with the words that make each one largest.
    fn every_state() -> Vec<(String, State)> {
        let mut out: Vec<(String, State)> = views()
            .into_iter()
            .map(|s| {
                (format!("{:?} game={} listen={} asked={}", s.mode, s.has_game, s.listen, s.question.is_some()), s)
            })
            .collect();
        for (what, s) in out.clone() {
            let mut said = s.clone();
            said.subtitle = Some(("Here are two towers. Tell me which you'd like to keep.".into(), 1.0));
            said.note = Some("Painting the bricks".into());
            said.pointing = Some("the old lighthouse on the hill".into());
            if !said.input.is_empty() {
                said.input = "the taller one, and make it lean a little toward the sea ".repeat(4).into();
            }
            let mut history = said.clone();
            history.history = Some(
                (1..=30)
                    .map(|i| Row {
                        id: i,
                        request: format!("request {i}, with a good many words in it to be cut to the row"),
                        summary: "what changed, also at some length so it meets the cost".into(),
                        thumb: Some("a.png".into()),
                        cost: Some("$0.12".into()),
                        ..Default::default()
                    })
                    .collect(),
            );
            out.push((format!("{what} said"), said));
            out.push((format!("{what} history"), history));
        }
        let mut mind = state(Mode::Voice, true);
        mind.mind_open = true;
        out.push(("the Model sheet".into(), mind));
        let mut setup = state(Mode::Voice, false);
        let row = |title: &str| SetupRow {
            title: title.into(),
            why: "I found Claude Code on this computer, signed in to your account. May I build with it? It works \
                  through your Claude plan and counts toward its limits."
                .into(),
            grant: Grant::Ask,
            ask: "Allow".into(),
        };
        setup.setup = Some(vec![row("Microphone"), row("Your Claude Code")]);
        out.push(("setup".into(), setup));
        let mut playing = state(Mode::Voice, true);
        playing.playing = true;
        out.push(("playing".into(), playing));
        out
    }

    #[test]
    fn every_state_fits_every_window_down_to_the_smallest() {
        let [min_w, min_h] = look::MIN_WINDOW;
        let mut wrong = Vec::new();
        for (w_pt, h_pt) in [
            (min_w, min_h),
            (min_w, 1200.0),
            (look::COMPACT - 1.0, look::SHORT - 1.0),
            (look::COMPACT, look::SHORT),
            (1280.0, min_h),
            (1280.0, 720.0),
            (2560.0, 1440.0),
        ] {
            for (what, st) in every_state() {
                let mut w = World::new();
                build(&mut w, &st, w_pt, h_pt);
                let layout =
                    velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), w_pt, h_pt, &mut |_| Some((16, 9)));
                let found = velay_ui::check(&w, &layout, &velay_ui::CheckOptions::default());
                wrong.extend(found.iter().map(|i| format!("{what} at {w_pt}x{h_pt}: {} {}", i.kind, i.detail)));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_control_is_the_same_size_in_every_window_and_the_games_ui_keeps_its_own() {
        // Play's button and its label, in points, and a card of the game's, in pixels.
        let sizes = |w_pt: f32, h_pt: f32, scale: f32, settings: Option<velay_core::UiSettings>| {
            let mut w = World::new();
            if let Some(s) = settings {
                look::spawn_ui(&mut w, None, s);
            }
            let card = look::spawn_ui(&mut w, None, UiPanel { size: [100.0, 50.0], ..Default::default() });
            let acts = build(&mut w, &state(Mode::Voice, true), w_pt, h_pt);
            let play = acts.iter().find(|a| a.1 == Action::TogglePlay).unwrap().0;
            let (pw, ph) = (w_pt * scale, h_pt * scale);
            let l = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), pw, ph, &mut |_| None);
            let el = l.get(play).unwrap();
            let round = |v: f32| (v * 100.0).round() / 100.0;
            let own = [el.rect[2], el.rect[3], el.rect[1], el.text.as_ref().unwrap().px].map(|v| round(v / scale));
            (own, round(l.get(card).unwrap().rect[3]))
        };
        let want = [88.0, BUTTON, EDGE, SMALL];
        assert_eq!(sizes(1280.0, 720.0, 1.0, None), (want, 50.0));
        assert_eq!(sizes(1280.0, 1440.0, 1.0, None), (want, 100.0), "the game still fills its window");
        assert_eq!(sizes(900.0, 540.0, 2.0, None), (want, 75.0));
        // A game that sets its own UI height and text size changes neither for the studio.
        let own = velay_core::UiSettings { ui_height: 900.0, text_scale: 1.5, ..Default::default() };
        assert_eq!(sizes(1280.0, 900.0, 1.0, Some(own)), (want, 50.0));
    }

    #[test]
    fn a_compact_window_shows_the_history_or_a_question_never_both() {
        let mut st = state(Mode::Voice, true);
        st.history = Some(vec![]);
        let kinds = |st: &State, w: f32| -> Vec<Action> {
            build(&mut World::new(), st, w, 720.0).into_iter().map(|a| a.1).collect()
        };
        let (narrow, wide) = (kinds(&st, look::COMPACT - 1.0), kinds(&st, look::COMPACT));
        assert!(wide.contains(&Action::TogglePlay) && !narrow.contains(&Action::TogglePlay), "it covers the game");
        assert!(narrow.contains(&Action::ToggleHistory) && narrow.contains(&Action::Send), "a way out, and the bar");
        st.question =
            Some(Question { id: 1, text: "Stone or wood?".into(), choices: vec!["Stone".into()], variants: vec![] });
        let asked = kinds(&st, look::COMPACT - 1.0);
        assert!(asked.contains(&Action::Answer(0)) && asked.contains(&Action::TogglePlay), "{asked:?}");
    }

    #[test]
    fn one_capsule_per_view_is_filled_and_it_is_the_persons_next_step() {
        // Service: the filled button is the person's next step, and there is only one. Play when
        // the game is ready, Send once there are words, the likely answer when asked.
        let filled = |st: &State| -> Vec<Action> {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            let primary = T.primary_fill;
            acts.iter().filter(|a| w.get::<UiPanel>(a.0).is_some_and(|p| p.color == primary)).map(|a| a.1).collect()
        };
        for st in views() {
            let want = if st.question.is_some() {
                vec![Action::Answer(0)]
            } else if !st.input.is_empty() {
                vec![Action::Send]
            } else if st.has_game {
                vec![Action::TogglePlay]
            } else {
                vec![]
            };
            assert_eq!(filled(&st), want, "{:?} game={} input={:?}", st.mode, st.has_game, st.input);
        }
        // While the game's code is still loading there is no game to play yet: Play is there
        // (pressing it starts the game as soon as it can) but it isn't the next step.
        let mut st = state(Mode::Voice, true);
        st.waiting = true;
        assert_eq!(filled(&st), vec![]);
        // The setup sheet: the first thing still to decide, then the way on.
        let row = |grant| SetupRow {
            title: "Microphone".into(),
            why: "Because it helps.".into(),
            grant,
            ask: "Allow".into(),
        };
        let mut st = state(Mode::Voice, false);
        st.setup = Some(vec![row(Grant::Ask), row(Grant::Ask)]);
        assert_eq!(filled(&st), vec![Action::Allow(0)]);
        st.setup = Some(vec![row(Grant::Allowed), row(Grant::Allowed)]);
        assert_eq!(filled(&st), vec![Action::SetupDone]);
        // The Model sheet: Done, even with words waiting in the bar behind it.
        let mut st = state(Mode::Chat, true);
        st.input = "a red tower".into();
        st.mind_open = true;
        assert_eq!(filled(&st), vec![Action::ToggleMind]);
    }

    #[test]
    fn the_bar_says_which_model_works_and_its_sheet_shows_every_choice() {
        // The chip in the bar says what's chosen, and opens the sheet. It sits left of the
        // microphone, wherever the bar is.
        for st in views().into_iter().filter(|st| !st.listen) {
            let mut w = World::new();
            let acts = build(&mut w, &st, 1280.0, 720.0);
            let chip = acts.iter().find(|a| a.1 == Action::ToggleMind).expect("the mind's chip").0;
            assert_eq!(w.get::<UiText>(chip).unwrap().text, "Opus · High");
            let mic = acts.iter().find(|a| a.1 == Action::ToggleListen).unwrap().0;
            let (c, m) = (rect_of(&w, chip), rect_of(&w, mic));
            assert!(c[0] + c[2] <= m[0] - 4.0 && (c[1] + c[3] * 0.5 - m[1] - m[3] * 0.5).abs() < 1.0, "{c:?} {m:?}");
        }
        // The sheet stands alone: every model, every effort, a way out by clicking off it, and
        // Done. Nothing of the bar behind it takes a click.
        let mut st = state(Mode::Voice, true);
        st.mind = Mind { model: Model::Sonnet, effort: Effort::XHigh };
        st.mind_open = true;
        for (w_px, h_px) in [(1280.0, 720.0), (720.0, 720.0)] {
            let mut w = World::new();
            let acts = build(&mut w, &st, w_px, h_px);
            let kinds: Vec<Action> = acts.iter().map(|a| a.1).collect();
            for m in Model::ALL {
                assert!(kinds.contains(&Action::Model(m)), "{m:?}");
            }
            for e in Effort::ALL {
                assert!(kinds.contains(&Action::Effort(e)), "{e:?}");
            }
            assert!(kinds.contains(&Action::CloseMind) && kinds.contains(&Action::ToggleMind));
            assert!(!kinds.contains(&Action::Send) && !kinds.contains(&Action::TogglePlay), "{kinds:?}");
            // What's chosen stands forward by its rim and its ink, not by a hue.
            let panel = |a: Action| w.get::<UiPanel>(acts.iter().find(|x| x.1 == a).unwrap().0).unwrap();
            let text = |a: Action| w.get::<UiText>(acts.iter().find(|x| x.1 == a).unwrap().0).unwrap();
            let (on, off) = (Action::Model(Model::Sonnet), Action::Model(Model::Opus));
            assert!(panel(on).border_color[3] > panel(off).border_color[3] + 0.5);
            assert!(text(on).color[3] > text(off).color[3] + 0.2);
            assert!(panel(Action::Effort(Effort::XHigh)).border_color[3] > 0.8);
            let layout = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), w_px, h_px, &mut |_| None);
            let found = velay_ui::check(&w, &layout, &velay_ui::CheckOptions::default());
            assert!(found.is_empty(), "{w_px}: {found:#?}");
        }
    }

    #[test]
    fn selected_text_sits_on_a_band_and_the_caret_steps_aside() {
        let mut st = state(Mode::Chat, true);
        (st.focused, st.input) = (true, "a red tower".into());
        st.input.select_all();
        let mut w = World::new();
        build(&mut w, &st, 1280.0, 720.0);
        let text = w.view::<UiText>().iter().find(|(_, t)| t.z == 96 && t.align == UiAlign::Left).unwrap().0;
        assert!(!w.view::<UiPanel>().iter().any(|(_, p)| p.size == CARET), "no caret");
        let band = w.view::<UiPanel>().iter().find(|(_, p)| p.color == T.selection()).expect("a band").0;
        assert!(band < text, "drawn under the words");
        assert!(issues(&w).is_empty(), "{:#?}", issues(&w));
        // Nothing selected: the caret, after the letters it follows, blinking from when it moved.
        let caret = |st: &State| {
            let mut w = World::new();
            build(&mut w, st, 1280.0, 720.0);
            w.view::<UiPanel>().iter().find(|(_, p)| p.size == CARET).map(|(_, p)| p.offset[0])
        };
        st.input.go(0, false);
        let start = caret(&st).expect("a caret at the start");
        st.input.go(5, false);
        assert!((caret(&st).expect("a caret after \"a red\"") - start - reach("a red")).abs() < 0.01);
        st.still = 0.6;
        assert_eq!(caret(&st), None, "blinked off");
    }

    #[test]
    fn hands_free_has_no_bar_and_the_sphere_takes_the_foot_of_the_screen() {
        let acts_of = |st: &State| {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            assert!(issues(&w).is_empty(), "{:#?}", issues(&w));
            (w, acts)
        };
        let find = |acts: &[(EntityId, Action)], a: Action| acts.iter().find(|x| x.1 == a).map(|x| x.0);
        // Typing: the bar, with the speaker beside the microphone, both at rest or lit by shape.
        let st = state(Mode::Voice, true);
        let (w, acts) = acts_of(&st);
        let (mic, speaker) = (find(&acts, Action::ToggleListen).unwrap(), find(&acts, Action::ToggleSpeak).unwrap());
        let (m, s) = (rect_of(&w, mic), rect_of(&w, speaker));
        assert!(s[0] + s[2] <= m[0] - 4.0 && (s[1] - m[1]).abs() < 0.5, "the speaker sits left of it: {s:?} {m:?}");
        // Hands-free over a game: nothing to type into or send; the sphere in the middle of the
        // foot and the way back on its left. Velay always speaks here, so there's no speaker.
        for mode in [Mode::Voice, Mode::Chat] {
            let mut st = state(mode, true);
            (st.listen, st.hands) = (true, 1.0);
            st.input = "a draft waiting its turn".into();
            st.pointing = Some("tower".into());
            let (w, acts) = acts_of(&st);
            for gone in [Action::Send, Action::ToggleMind, Action::ToggleHistory] {
                assert!(find(&acts, gone).is_none(), "{gone:?} has no place in hands-free");
            }
            assert!(!w.view::<UiPanel>().iter().any(|(_, p)| p.z == 95), "no bar");
            assert!(!w.view::<UiText>().iter().any(|(_, t)| t.text.contains("draft")), "the draft isn't shown");
            let orb = w.view::<UiPanel>().iter().find(|(_, p)| p.orb > 0.0).map(|(e, _)| e).unwrap();
            let o = rect_of(&w, orb);
            assert!((o[0] + o[2] * 0.5 - 640.0).abs() < 1.0 && o[1] > 560.0, "bottom centre: {o:?}");
            assert!(find(&acts, Action::ToggleSpeak).is_none(), "it can't be muted in hands-free");
            // The bar folded into "Type", in the bottom-right corner: the sphere's corner mirrored.
            let k = rect_of(&w, find(&acts, Action::ToggleListen).expect("the way back to typing"));
            assert!((k[0] + k[2] * 0.5 - (1280.0 - 72.0)).abs() < 1.0, "the right corner: {k:?}");
            assert!(k[3] >= 32.0 && (k[1] + k[3] * 0.5 - o[1] - o[3] * 0.5).abs() < 1.0, "{k:?} {o:?}");
            assert!(w.view::<UiText>().iter().any(|(_, t)| t.text == "Type"), "it says what it does");
            // What's pointed at is still said, on the sphere's other side.
            let chip = w.view::<UiText>().iter().find(|(_, t)| t.text == "tower").map(|(e, _)| e).unwrap();
            let c = rect_of(&w, chip);
            assert!(c[0] + c[2] < o[0], "the pointing chip is left of the sphere: {c:?} {o:?}");
            // What it says rises centred over it.
            st.subtitle = Some(("The wall is up.".into(), 1.0));
            let (w, _) = acts_of(&st);
            let said = w.view::<UiText>().iter().find(|(_, t)| t.text == "The wall is up.").map(|(e, _)| e).unwrap();
            let r = rect_of(&w, said);
            assert!((r[0] + r[2] * 0.5 - 640.0).abs() < 2.0 && r[1] + r[3] < o[1], "{r:?}");
        }
        // On the way, both shift right: the sphere between its corner and the centre, the bar
        // folding between the foot and the corner. It takes a click for what it's becoming, both
        // ways, so the motion never gates input.
        for listen in [true, false] {
            let mut st = state(Mode::Voice, true);
            (st.listen, st.hands) = (listen, 0.3);
            let (w, acts) = acts_of(&st);
            let orb = w.view::<UiPanel>().iter().find(|(_, p)| p.orb > 0.0).map(|(e, _)| e).unwrap();
            let x = rect_of(&w, orb)[0];
            assert!(x > 100.0 && x < 600.0, "{x}");
            let becoming = if listen { Action::ToggleListen } else { Action::Input };
            let plate = acts.iter().find(|x| x.1 == becoming && w.get::<UiPanel>(x.0).is_some_and(|p| p.z == 95));
            let f = rect_of(&w, plate.expect("the folding bar takes a click").0);
            assert!(f[2] < 720.0 && f[2] > 100.0 && f[0] + f[2] > 1000.0, "shrinking toward the corner: {f:?}");
            assert!(find(&acts, Action::Send).is_none(), "its controls have stepped out");
        }
        // No game yet: the big sphere stays in the middle, "Type" in the same corner.
        let mut st = state(Mode::Voice, false);
        (st.listen, st.hands) = (true, 1.0);
        let (w, acts) = acts_of(&st);
        assert!(!w.view::<UiPanel>().iter().any(|(_, p)| p.z == 95), "no bar");
        let k = rect_of(&w, find(&acts, Action::ToggleListen).unwrap());
        assert!(k[1] > 600.0 && (k[0] + k[2] * 0.5 - (1280.0 - 72.0)).abs() < 1.0, "{k:?}");
    }

    #[test]
    fn the_sphere_is_the_only_light() {
        // Intelligence: nothing but the sphere is a light or a cool colour, so wherever there is
        // either, a mind is present. Gold is the person's, and it is matter: the edge of what
        // they're on, the chosen option's rim, and one gold button at most, their next step.
        let saturated = |c: Rgba| {
            let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
            c[3] > 0.0 && hi - lo > 0.25
        };
        let warm = |c: Rgba| c[0] >= c[1] && c[1] > c[2];
        for mut st in views() {
            st.focused = false;
            let mut w = World::new();
            build(&mut w, &st, 1280.0, 720.0);
            let mut molten = 0;
            for (e, p) in w.view::<UiPanel>().iter() {
                if p.orb > 0.0 {
                    continue;
                }
                molten += (p.liquid_metal > 0.0) as u32;
                assert!(p.liquid_metal > 0.0 || !saturated(p.color), "{e:?} is filled with colour: {p:?}");
                for c in [p.color, p.border_color] {
                    assert!(!saturated(c) || warm(c), "{e:?} has the sphere's colour: {p:?}");
                }
                assert_eq!(p.liquid_flow, 0.0, "{e:?} moves with nothing on it");
            }
            assert!(molten <= 1, "{:?}: {molten} next steps", st.mode);
            for (e, t) in w.view::<UiText>().iter() {
                assert!(!saturated(t.color), "{e:?} is coloured: {t:?}");
            }
            // Every state shows the sphere somewhere, chat mode included.
            assert!(w.view::<UiPanel>().iter().any(|(_, p)| p.orb > 0.0), "{:?}: no sphere", st.mode);
        }
    }

    #[test]
    fn controls_light_under_the_pointer_and_sink_when_pressed_without_moving() {
        // Speed: a press is answered on the frame it happens. It sinks, and returns.
        let panel = |st: &State, a: Action| {
            let mut w = World::new();
            let acts = build(&mut w, st, 1280.0, 720.0);
            let e = acts.iter().find(|x| x.1 == a).unwrap().0;
            (w.get::<UiPanel>(e).unwrap(), rect_of(&w, e))
        };
        let mut st = state(Mode::Voice, true);
        st.question = Some(Question {
            id: 1,
            text: "Stone or wood?".into(),
            choices: vec!["Stone".into(), "Wood".into()],
            variants: vec![],
        });
        for a in [Action::TogglePlay, Action::ToggleHistory, Action::ToggleListen, Action::Send, Action::Answer(1)] {
            let (rest, at) = panel(&st, a);
            let mut lit = st.clone();
            lit.touch.glow.insert(a, 1.0);
            let (hot, hot_at) = panel(&lit, a);
            assert_ne!(
                (hot.color, hot.border_color),
                (rest.color, rest.border_color),
                "{a:?} lights under the pointer"
            );
            assert_eq!(hot_at, at, "{a:?} keeps its place when lit, so hover can't flicker");
            let mut pressed = st.clone();
            pressed.touch.press_down(a);
            let (_, down) = panel(&pressed, a);
            assert!((down[1] - at[1] - look::SINK).abs() < 0.01 && down[0] == at[0], "{a:?} sinks: {down:?} vs {at:?}");
        }
    }

    #[test]
    fn steps_never_run_under_the_docked_bar_however_much_is_typed() {
        let mut st = state(Mode::Chat, true);
        st.history = Some(
            (1..=30)
                .map(|i| Row {
                    id: i,
                    request: format!("request {i}"),
                    summary: "what changed".into(),
                    thumb: None,
                    cost: None,
                    ..Default::default()
                })
                .collect(),
        );
        for typed in ["", "one line", &"a great many words to say about this tower ".repeat(6)] {
            st.input = typed.into();
            st.focused = true;
            let mut w = World::new();
            let acts = build(&mut w, &st, 1280.0, 720.0);
            let bar = rect_of(&w, acts.iter().find(|a| a.1 == Action::Input).unwrap().0);
            let rows: Vec<[f32; 4]> =
                acts.iter().filter(|a| matches!(a.1, Action::Goto(_))).map(|a| rect_of(&w, a.0)).collect();
            assert!(!rows.is_empty());
            // What runs past the steps' own space is clipped to it: neither drawn nor pressed.
            let layout = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| None);
            for (a, r) in acts.iter().filter(|a| matches!(a.1, Action::Goto(_))).zip(rows) {
                let clip = layout.get(a.0).unwrap().clip.expect("the steps are in a viewport");
                let r = velay_ui::intersect(r, clip).expect("only steps in view are drawn");
                assert!(r[1] > 60.0 && r[1] + r[3] <= bar[1], "a step at {r:?} runs into the bar at {bar:?}");
            }
            // The newest step is the first.
            assert_eq!(acts.iter().find(|a| matches!(a.1, Action::Goto(_))).unwrap().1, Action::Goto(30));
        }
    }

    #[test]
    fn every_step_can_be_reached_and_the_one_the_world_is_at_is_marked() {
        let mut st = state(Mode::Chat, true);
        let rows = |here: u64| -> Vec<Row> {
            (1..=30)
                .map(|id| Row {
                    id,
                    request: format!("request {id}, with a good many words in it so that it wraps to the next line"),
                    summary: "what changed, at some length. ".repeat(6),
                    when: "Yesterday 12:56 PM".into(),
                    cost: Some("$10.12".into()),
                    thumb: Some("a.png".into()),
                    here: id == here,
                })
                .collect()
        };
        for here in [1, 12, 30] {
            st.history = Some(rows(here));
            st.history_scroll = 0.0;
            let mut seen = std::collections::BTreeSet::new();
            loop {
                let mut w = World::new();
                let built = build_all(&mut w, &st, 1280.0, 720.0);
                assert!(issues(&w).is_empty(), "at {here}, {}: {:#?}", st.history_scroll, issues(&w));
                let layout = velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| None);
                for (e, a) in &built.actions {
                    let el = layout.get(*e).unwrap();
                    if let Action::Goto(id) = a
                        && el.clip.and_then(|c| velay_ui::intersect(el.rect, c)).is_some_and(|r| {
                            // Whole, but for rounding.
                            r.iter().zip(el.rect).all(|(a, b)| (a - b).abs() < 0.01)
                        })
                    {
                        seen.insert(*id);
                    }
                }
                let marks = w.view::<UiText>().iter().filter(|(_, t)| t.text == "You're here").count();
                assert!(marks <= 1);
                if st.history_scroll >= built.scroll_most {
                    break;
                }
                st.history_scroll = (st.history_scroll + 100.0).min(built.scroll_most);
            }
            // Every step but the one the world is at, which has nowhere to go.
            assert_eq!(seen, (1..=30).filter(|i| *i != here).collect(), "at {here}");
        }
    }

    #[test]
    fn a_question_keeps_clear_of_the_bar_the_sphere_and_what_was_said() {
        let overlap = |a: [f32; 4], b: [f32; 4]| velay_ui::intersect(a, b).is_some();
        for mode in [Mode::Voice, Mode::Chat] {
            for game in [false, true] {
                for variants in [false, true] {
                    let mut st = state(mode, game);
                    st.input = "the taller one, and make it lean a little toward the sea ".repeat(4).into();
                    st.focused = true;
                    st.subtitle = Some(("Here are two towers. Tell me which you'd like to keep.".into(), 1.0));
                    st.note = Some("Painting the bricks".into());
                    st.question = Some(Question {
                        id: 1,
                        text: "Which tower should stand at the gate of the city?".into(),
                        choices: if variants { vec![] } else { vec!["The short one".into(), "The tall one".into()] },
                        variants: if variants {
                            vec![("Short".into(), Some("a.png".into())), ("Tall".into(), Some("b.png".into()))]
                        } else {
                            vec![]
                        },
                    });
                    let mut w = World::new();
                    let acts = build(&mut w, &st, 1280.0, 720.0);
                    let layout =
                        velay_ui::layout_world(&w, &mut velay_ui::Fonts::default(), 1280.0, 720.0, &mut |_| {
                            Some((16, 9))
                        });
                    let answer = acts.iter().find(|a| a.1 == Action::Answer(0)).unwrap().0;
                    let card = layout.get(w.get::<Parent>(answer).unwrap().entity).unwrap().rect;
                    let what = format!("{mode:?} game={game} variants={variants}");
                    let bar =
                        acts.iter().find(|a| a.1 == Action::Input && w.get::<UiPanel>(a.0).is_some_and(|p| p.z == 95));
                    assert!(!overlap(card, rect_of(&w, bar.unwrap().0)), "{what}: the card is on the bar");
                    assert!(card[1] >= 16.0 && card[1] + card[3] <= 720.0, "{what}: {card:?}");
                    for (e, t) in w.view::<UiText>().iter() {
                        if w.get::<Parent>(e).is_none() && t.z == 120 {
                            let r = layout.get(e).unwrap().text_rect.unwrap();
                            assert!(!overlap(card, r), "{what}: the card is on {:?}", t.text);
                        }
                    }
                    assert!(issues(&w).is_empty(), "{what}: {:#?}", issues(&w));
                }
            }
        }
    }
}
