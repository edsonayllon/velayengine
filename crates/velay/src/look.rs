//! Velay's one look: the colours, type, shapes and motion that the hub and the
//! studio both draw from, so the two read as one thing. Neither defines a colour, a size, a radius
//! or a duration of its own; a value that's missing is added here, with its reason in the doc.
//!
//! The principles behind the values, in a line each:
//!
//! - **Quality**: one vocabulary, and every difference a decision.
//! - **Intelligence**: one light (the sphere); the light weight is Velay's voice.
//! - **Service**: quiet dark glass, and gold only where the person is: the edge of what they're on,
//!   and one button of polished gold, their next step.
//! - **Speed**: a face drawn for reading interfaces, wide gaps, and a short list of short
//!   durations; a press is answered on the frame it happens.
//!
//! The people using Velay are professionals building things for others to play. The tool is
//! plain and exact, like a good instrument; the play is in what they make.

use std::collections::BTreeMap;
use velay_core::{EntityId, Parent, UiAnchor, UiPanel, UiText, World};
use velay_server::ui::Sphere;

/// Display RGBA (sRGB, 0..1).
pub type Rgba = [f32; 4];

/// `0xRRGGBB` at alpha `a`.
pub const fn hex(rgb: u32, a: f32) -> Rgba {
    [((rgb >> 16) & 0xFF) as f32 / 255.0, ((rgb >> 8) & 0xFF) as f32 / 255.0, (rgb & 0xFF) as f32 / 255.0, a]
}

/// `c` with its alpha multiplied by `a`.
pub fn alpha(c: Rgba, a: f32) -> Rgba {
    [c[0], c[1], c[2], c[3] * a]
}

/// `a` blended toward `b` by `t` (0..1).
pub fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

// ----- Colour -----
//
// Liquid gold on two neutrals, pearl and night, that trade places between day and night, and the
// sphere's lights. Gold is the person's hand: the edge of what they're on, and the one button
// that is their next step. Blue topaz is the mind, and only the sphere ([`light`]) wears it. Warm
// for the person, cool for Velay, so whose move it is can be told at a glance.
//
// Gold is precious because there is little of it. Everything else is neutral glass with a
// hairline round it, and at rest a screen may show no gold at all. Where it is, it is metal: bronze,
// gold and champagne side by side in one long reflection, never a flat yellow, a bulge or a glow.

/// The colour tokens, by day or by night.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theme {
    pub dark: bool,
    /// Text. Secondary text is [`Theme::text2`], what is idle is [`Theme::text3`].
    pub ink: Rgba,
    /// Gold as a flat line or a faint band, for what is too small or too thin to be metal: the
    /// caret, a chosen option's rim, selected text. Anything larger is [`gilt`] or [`molten`].
    /// Deeper by day, so the line still reads on paper.
    pub gold: Rgba,
    /// Cards, rows and tiles, at rest and under the pointer.
    pub card: Rgba,
    pub card_hover: Rgba,
    /// Anything that holds words over a game: glass, clear enough to see that the game goes on
    /// behind it and solid enough that the words read over any frame.
    pub plate: Rgba,
    /// The edge of every surface.
    pub rim: Rgba,
    /// Secondary buttons: glass at rest and under the pointer.
    pub glass: Rgba,
    pub glass_hover: Rgba,
    /// The one filled capsule: the middle of its gold ([`molten`] draws the rest), and its text.
    pub primary_fill: Rgba,
    pub primary_text: Rgba,
    /// Good standing (running, allowed) and trouble (closed with an error): fills for a status
    /// pill, which is lettered in [`NIGHT`] in both themes.
    pub good: Rgba,
    pub trouble: Rgba,
    /// Shadow strength multiplier (shadows are black; night needs more to read).
    pub shadow: f32,
    /// Backdrop stops: top, middle, bottom.
    pub dawn: [u32; 3],
}

/// The light neutral, a paper white: the page by day, ink by night.
pub const PEARL: Rgba = hex(0xF2F0EB, 1.0);
/// The dark neutral, graphite: ink by day, the ground by night.
pub const NIGHT: Rgba = hex(0x16161A, 1.0);
/// What dims the screen behind a sheet.
pub const SCRIM: Rgba = hex(0x09090B, 0.6);

impl Theme {
    /// Day: paper. The hub wears it when the system is light.
    pub const LIGHT: Theme = Theme {
        dark: false,
        ink: NIGHT,
        gold: hex(0x85601F, 1.0),
        card: hex(0xFFFFFF, 0.82),
        card_hover: hex(0xFFFFFF, 0.98),
        plate: hex(0xFBFAF8, 0.90),
        rim: hex(0x16161A, 0.10),
        glass: hex(0xFFFFFF, 0.60),
        glass_hover: hex(0xFFFFFF, 0.95),
        primary_fill: hex(0xCFA25A, 1.0),
        primary_text: hex(0x17120B, 1.0),
        good: hex(0x9CCFB4, 1.0),
        trouble: hex(0xE9A898, 1.0),
        shadow: 1.0,
        dawn: [0xF5F2EA, 0xF2F0EB, 0xEEEAE1],
    };
    /// Night: graphite. The hub wears it when the system is dark,
    /// and the studio always does: over someone's game the glass should recede, and dark recedes.
    pub const DARK: Theme = Theme {
        dark: true,
        ink: PEARL,
        gold: hex(0xDDB777, 1.0),
        card: hex(0x232327, 0.94),
        card_hover: hex(0x303036, 0.96),
        plate: hex(0x1B1B1E, 0.86),
        rim: hex(0xF2F0EB, 0.13),
        glass: hex(0x2A2A2F, 0.80),
        glass_hover: hex(0x3B3B42, 0.94),
        primary_fill: hex(0xCFA25A, 1.0),
        primary_text: hex(0x17120B, 1.0),
        good: hex(0x7CC7A1, 1.0),
        trouble: hex(0xE0907E, 1.0),
        shadow: 2.2,
        dawn: [0x12110F, 0x151416, 0x1A181A],
    };

    /// Secondary text: ink at 66% by night, 85% by day. The screen blends light, not displayed
    /// values, so dark ink thinned on paper pales much faster than pearl thinned on graphite.
    pub fn text2(&self) -> Rgba {
        alpha(self.ink, if self.dark { 0.66 } else { 0.85 })
    }

    /// The faintest ink: ink at 48% by night, 73% by day. For a glyph with
    /// nothing to do yet; words are never this faint.
    pub fn text3(&self) -> Rgba {
        alpha(self.ink, if self.dark { 0.48 } else { 0.73 })
    }

    /// Selected text's band: gold, the person's attention, faint enough that ink reads on it.
    pub fn selection(&self) -> Rgba {
        alpha(self.gold, 0.22)
    }
}

/// The sphere's light in each state: with gold, the only saturated colours in the app, and the
/// only cool ones. They appear on the sphere, on what the mind is touching in the scene, and on the microphone's edge
/// while it listens. Three of them are topaz, the stone's own range from pale to deep, so the
/// mind at rest, hearing and at work is one colour. Thinking and needing you step out of it
/// to the stones on either side, tanzanite and aquamarine: each about 50° of hue from topaz, at
/// its clarity, so the five read as one set. Each state also moves differently, so none is told
/// by colour alone.
pub fn light(s: Sphere) -> [f32; 3] {
    match s {
        // Sky blue topaz: the mind at rest, cool like a screen, so it reads as software,
        // not a soul.
        Sphere::Idle => [0.42, 0.77, 0.91],
        // Pale topaz, nearly clear: the stone held up to the light.
        Sphere::Listening => [0.72, 0.91, 0.98],
        // Tanzanite: blue-violet, turned inward.
        Sphere::Thinking => [0.60, 0.53, 0.97],
        // Swiss blue topaz, the deepest and most saturated: doing it.
        Sphere::Working => [0.24, 0.64, 0.94],
        // Aquamarine: sea green, something to look at.
        Sphere::NeedsYou => [0.47, 0.90, 0.76],
    }
}

// ----- Type -----
//
// One family, Inter: a neutral sans drawn for reading interfaces on a screen, the plain working
// face of professional tools. Three weights are three roles, so you can tell who is speaking by
// the weight. Six sizes, each clearly apart from the next.

/// Velay's voice where it is set large: titles, questions, greetings. Light, like something drawn in light;
/// its strokes are thin, so it is only set at [`LARGE`] or more.
pub const VOICE: &str = "inter-light";
/// The person's words, the sphere's thoughts, names and every line of running text.
pub const TEXT: &str = "inter";
/// Controls: button labels and status pills.
pub const CONTROL: &str = "inter-medium";

/// Paths, status pills, footnotes. Nothing is set smaller.
pub const CAPTION: f32 = 12.0;
/// Button labels and secondary lines.
pub const SMALL: f32 = 14.0;
/// Running text: the text bar, the sphere's thoughts, names, row titles, large button labels.
pub const BODY: f32 = 16.0;
/// What Velay says in an empty world, and a sheet's one line.
pub const LARGE: f32 = 20.0;
/// A world's name on its picture in the hub: a step above [`LARGE`], so the name holds its own
/// over any picture and stands clearly apart from the small Open beside it.
pub const NAME: f32 = 22.0;
/// Sheet and panel titles, questions, spoken lines.
pub const HEADING: f32 = 26.0;
/// A screen's one title.
pub const DISPLAY: f32 = 34.0;

// ----- Shape and space -----
//
// Everything pressable is a capsule (radius = half its height). Space is on a 4-unit grid.

/// Pictures inside a card.
pub const R_PICTURE: f32 = 8.0;
/// Cards, rows and tiles.
pub const R_CARD: f32 = 14.0;
/// The bar, thoughts, question cards and sheets.
pub const R_SHEET: f32 = 22.0;

/// A button inside a card or a row. Nothing pressable is smaller.
pub const BUTTON_S: f32 = 32.0;
/// A button standing alone.
pub const BUTTON: f32 = 36.0;
/// The answer to a question, or a sheet's way on.
pub const BUTTON_L: f32 = 44.0;

/// The hub's page margin.
pub const PAGE: f32 = 32.0;
/// How far the studio's own things keep from the window's edge.
pub const EDGE: f32 = 24.0;

// ----- Windows -----
//
// Velay's screens are measured in points, as an app's are: a button is the same size to the eye
// in any window on any display. A bigger window shows more, never the same thing larger, and the
// layout changes at the breakpoints here.

/// Narrower than this many points a window is compact: there's no room for two things side by
/// side, so what shared a row takes turns (the history covers the game instead of standing
/// beside it) and what was centred with room to spare uses the width.
pub const COMPACT: f32 = 860.0;
/// Shorter than this many points a window is short: the big sphere and the typed text give up
/// height, so words and answers keep theirs.
pub const SHORT: f32 = 620.0;
/// The smallest window the hub and the studio can be dragged to, in points. Every state fits it.
pub const MIN_WINDOW: [f32; 2] = [640.0, 520.0];

/// Whether a window `w` points wide is compact ([`COMPACT`]).
pub fn compact(w: f32) -> bool {
    w < COMPACT
}

/// Whether a window `h` points tall is short ([`SHORT`]).
pub fn short(h: f32) -> bool {
    h < SHORT
}

// The hub's mosaic. Worlds are pictures set close, so they read as one surface (Unity); where the
// mosaic runs off the window it melts into blur, like the edge of a remembered scene, instead of
// ending in a hard cut. Only pictures cut by the window soften: never one being chosen among.

/// Between pictures in the mosaic: none. They meet edge to edge, like prints laid side by side,
/// so the mosaic reads as one surface.
pub const GAP_TILE: f32 = 0.0;
/// A picture's corners in the mosaic: square, like a photograph, so pictures meet without the
/// notches round corners would leave between them. What's pressable on a picture (its plate)
/// is still a capsule.
pub const R_TILE: f32 = 0.0;
/// How strongly the chosen world's picture colours the hub's ground. Low enough that the title
/// keeps 3:1 over the brightest picture, day or night.
pub const GROUND: f32 = 0.35;

// ----- Liquid gold -----
//
// Two materials (`UiPanel.liquid`). Glass holds words: neutral, softening the game behind it, with
// a hairline round it that turns to gold where the person is. Gold is what they press next:
// polished and flat, with one long reflection. Both are still until the pointer is on them; then
// the reflection runs a little, and stops.

/// How far the reflection runs as the pointer arrives on it, in swells.
pub const RUN: f32 = 0.35;
/// The piece of metal every gold button is cut from: light along the top, calm where the words
/// are, turning to bronze at the foot. One piece, so two buttons are never two golds.
const POUR: u32 = 26;

/// `p` as glass: anything standing on its own over the game or the page. `gilt` (0..1) is how much
/// the person is on it, and turns its hairline to gold. Not for what sits on another glass: glass
/// shows what is under all of it, so one on another would show through both.
pub fn glass(p: UiPanel, t: &Theme, gilt: f32) -> UiPanel {
    UiPanel { liquid: 1.0, border_width: 1.0 + 0.25 * gilt, border_color: t.rim, gild: gilt, seed: POUR, ..p }
}

/// `p` as a fine gold frame round what is already there, `width` thick: the picture the person is on.
pub fn gilt(p: UiPanel, width: f32) -> UiPanel {
    UiPanel { color: [0.0; 4], liquid: 1.0, gild: 1.0, border_width: width, seed: POUR, ..p }
}

/// `p` as polished gold: the view's one next step. `lit` is how lit it is.
pub fn molten(p: UiPanel, t: &Theme, lit: f32) -> UiPanel {
    UiPanel {
        color: t.primary_fill,
        liquid: 1.0,
        liquid_metal: 1.0,
        liquid_calm: 0.6,
        liquid_flow: RUN * lit,
        gild: 1.0,
        border_width: 1.0,
        seed: POUR,
        ..p
    }
}

// ----- Motion -----
//
// A short list. Hover settles in 0.12 s; a press sinks on the frame it happens and springs back
// in 0.2 s; something small arrives in 0.2 s, easing out; a panel takes 0.3 s. Only the sphere
// moves slowly.

/// How long hover takes to settle, as an exponential time constant (≈0.12 s to arrive).
pub const EASE: f32 = 0.04;
/// How long a press takes to spring back, likewise (≈0.2 s).
pub const SPRING: f32 = 0.07;
/// How far a pressed card or button sinks, in UI units.
pub const SINK: f32 = 3.0;
/// How long a thought takes to rise from the sphere, in seconds.
pub const ARRIVE: f32 = 0.2;
/// How long a panel, a sheet or the sphere changing places takes, in seconds.
pub const PANEL: f32 = 0.3;

/// Ease out: full speed at the start, settling exactly on the mark. `t` is 0..1.
pub fn ease_out(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// How lit (under the pointer) and how pressed each control is. Both are eased, so a frame is
/// built from values that are already on their way: hover arrives in ≈0.12 s, a press is full on
/// the frame it lands and springs back in ≈0.2 s.
#[derive(Clone, Debug, PartialEq)]
pub struct Touch<K: Ord + Copy> {
    /// 0..1, eased toward the pointer.
    pub glow: BTreeMap<K, f32>,
    /// 1 on a press, springing back to 0.
    pub press: BTreeMap<K, f32>,
}

impl<K: Ord + Copy> Default for Touch<K> {
    fn default() -> Self {
        Touch { glow: BTreeMap::new(), press: BTreeMap::new() }
    }
}

impl<K: Ord + Copy> Touch<K> {
    /// How lit `k` is, 0..1.
    pub fn glow(&self, k: K) -> f32 {
        self.glow.get(&k).copied().unwrap_or(0.0)
    }

    /// How pressed `k` is, 0..1.
    pub fn press(&self, k: K) -> f32 {
        self.press.get(&k).copied().unwrap_or(0.0)
    }

    /// Presses `k`: it sinks now and springs back as it eases.
    pub fn press_down(&mut self, k: K) {
        self.press.insert(k, 1.0);
    }

    /// Eases every control toward lit (if in `hot`) or unlit over `dt` seconds. Returns whether
    /// anything is still moving.
    pub fn ease(&mut self, hot: &[K], dt: f32) -> bool {
        for h in hot {
            self.glow.entry(*h).or_insert(0.0);
        }
        let k = 1.0 - (-dt / EASE).exp();
        let mut moving = false;
        self.glow.retain(|h, v| {
            let target = if hot.contains(h) { 1.0 } else { 0.0 };
            *v += (target - *v) * k;
            if (target - *v).abs() < 0.002 {
                *v = target;
            } else {
                moving = true;
            }
            *v > 0.0 || target > 0.0
        });
        let spring = (-dt / SPRING).exp();
        self.press.retain(|_, v| {
            *v *= spring;
            *v > 0.01
        });
        moving || !self.press.is_empty()
    }
}

// ----- Parts -----

/// A line of text in one of the three roles ([`VOICE`], [`TEXT`], [`CONTROL`]).
pub fn text(s: &str, font: &str, size: f32, color: Rgba) -> UiText {
    UiText { text: s.into(), font: font.into(), font_size: size, color, ..Default::default() }
}

/// The size a text will take when laid out (width, height), in UI units.
pub fn measure(t: &UiText) -> [f32; 2] {
    thread_local! {
        static FONTS: std::cell::RefCell<velay_ui::Fonts> = std::cell::RefCell::new(velay_ui::Fonts::default());
    }
    FONTS.with(|f| velay_ui::text_block(&mut f.borrow_mut(), t, 1.0).size)
}

/// `s` on one line no wider than `width`, measured: cut at the last character that fits, with an
/// ellipsis if it was cut. For places where the full text is a click away (a name on a card, a
/// step in the history); anywhere else, text wraps.
pub fn fit(s: &str, font: &str, size: f32, width: f32) -> String {
    let s = s.replace('\n', " ");
    let wide = |s: &str| measure(&text(s, font, size, [1.0; 4]))[0];
    if wide(&s) <= width {
        return s;
    }
    let mut cut: String = s.clone();
    while cut.pop().is_some() {
        let tried = format!("{}…", cut.trim_end());
        if wide(&tried) <= width || cut.is_empty() {
            return tried;
        }
    }
    "…".into()
}

/// Spawns one UI component, inside `parent` if there is one.
pub fn spawn_ui<T: velay_core::Component>(world: &mut World, parent: Option<EntityId>, c: T) -> EntityId {
    let e = world.spawn();
    world.insert(e, c);
    if let Some(parent) = parent {
        world.insert(e, Parent { entity: parent });
    }
    e
}

/// A soft black shadow under a rounded rectangle: stacked layers, each a little wider and
/// fainter, approximate a blur of `blur` UI units. `rect` is the casting shape.
pub fn shadow(world: &mut World, rect: [f32; 4], radius: f32, opacity: f32, blur: f32, dy: f32, z: i32) {
    const LAYERS: usize = 6;
    for k in 0..LAYERS {
        let spread = blur * ((k as f32 + 0.5) / LAYERS as f32 - 0.5);
        spawn_ui(
            world,
            None,
            UiPanel {
                anchor: UiAnchor::TopLeft,
                offset: [rect[0] - spread, rect[1] - spread + dy],
                size: [rect[2] + 2.0 * spread, rect[3] + 2.0 * spread],
                color: [0.0, 0.0, 0.0, opacity / LAYERS as f32],
                corner_radius: (radius + spread).max(0.0),
                z,
                ..Default::default()
            },
        );
    }
}

/// The shadow every floating surface casts at rest.
pub fn rest_shadow(world: &mut World, t: &Theme, rect: [f32; 4], radius: f32, z: i32) {
    shadow(world, rect, radius, 0.08 * t.shadow, 12.0, 4.0, z);
}

/// A capsule button: where it is (in its parent), its label, whether it's the view's one filled
/// action, polished gold (otherwise glass), how lit it is (the eased hover amount), whether it stands alone (a liquid surface of its own, rather than a part of the
/// plate it is on) and its draw order.
pub struct Button<'a> {
    pub rect: [f32; 4],
    pub text: &'a str,
    pub primary: bool,
    pub lit: f32,
    pub alone: bool,
    pub z: i32,
}

/// The hairline of anything pressable, a little brighter under the pointer. Brighter, not gold:
/// passing over a control isn't choosing it.
pub fn rim(t: &Theme, lit: f32) -> Rgba {
    alpha(t.rim, 1.0 + 0.8 * lit)
}

/// The fill, rim and ink of a button: filled if it's the primary, else glass.
pub fn button_colors(t: &Theme, primary: bool, lit: f32) -> (Rgba, Rgba, Rgba) {
    if primary {
        (t.primary_fill, [0.0; 4], t.primary_text)
    } else {
        (mix(t.glass, t.glass_hover, lit), rim(t, lit), t.ink)
    }
}

/// The fill, rim and ink of one option in a choice (a model, an effort). The chosen one stands
/// forward, lifted toward ink with a full gold rim (it's the person's choice) and full ink; the
/// rest are glass with secondary ink. It's told by brightness as well as by the gold, never by hue
/// alone, and it's never filled: the filled capsule is the view's next step, not a setting.
pub fn choice_colors(t: &Theme, chosen: bool, lit: f32) -> (Rgba, Rgba, Rgba) {
    if chosen {
        (mix(t.glass_hover, t.ink, 0.12), t.gold, t.ink)
    } else {
        (mix(t.glass, t.glass_hover, lit), rim(t, lit), t.text2())
    }
}

/// Spawns a [`Button`]. Its label is [`SMALL`], or [`BODY`] on a button [`BUTTON_L`] tall; on a
/// button taller than that, the label wraps.
pub fn button(world: &mut World, parent: Option<EntityId>, t: &Theme, b: Button) -> EntityId {
    let Button { rect, text, primary, lit, alone, z } = b;
    let (fill, rim, ink) = button_colors(t, primary, lit);
    let flat = UiPanel {
        anchor: UiAnchor::TopLeft,
        offset: [rect[0], rect[1]],
        size: [rect[2], rect[3]],
        color: fill,
        // A capsule; one made taller to hold wrapped words keeps the capsule's corners.
        corner_radius: (rect[3] / 2.0).min(BUTTON_L / 2.0),
        border_width: 1.0,
        border_color: rim,
        z,
        ..Default::default()
    };
    let drawn = if primary {
        molten(flat, t, lit)
    } else if alone {
        UiPanel { border_color: rim, ..glass(flat, t, 0.0) }
    } else {
        flat
    };
    let e = spawn_ui(world, parent, drawn);
    let size = if rect[3] >= BUTTON_L { BODY } else { SMALL };
    let max_width = if rect[3] > BUTTON_L { rect[2] - BUTTON_L } else { 0.0 };
    world.insert(e, UiText { z, max_width, ..self::text(text, CONTROL, size, ink) });
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hover_arrives_in_about_an_eighth_of_a_second_and_a_press_springs_back() {
        let mut t = Touch::<u8>::default();
        let mut frames = 0;
        while t.ease(&[1], 1.0 / 60.0) {
            frames += 1;
            assert!(frames < 30, "hover settles well inside half a second");
        }
        assert_eq!(t.glow(1), 1.0);
        assert!(t.glow(1) > 0.9 && frames > 3, "eased, not snapped: {frames} frames");
        t.press_down(1);
        assert_eq!(t.press(1), 1.0, "a press is full on the frame it lands");
        let mut frames = 0;
        while t.ease(&[], 1.0 / 60.0) {
            frames += 1;
            assert!(frames < 60, "settles within a second");
        }
        assert!(t.glow.is_empty() && t.press.is_empty(), "settled controls are forgotten");
    }

    fn lum(c: Rgba) -> f32 {
        let f = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
    }

    /// WCAG contrast between two luminances.
    fn ratio(a: f32, b: f32) -> f32 {
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// The luminance of `top` over a ground, as the screen blends it: in light.
    fn over(top: Rgba, ground: f32) -> f32 {
        lum(top) * top[3] + ground * (1.0 - top[3])
    }

    #[test]
    fn ink_reads_on_glass_over_any_game_by_day_and_by_night() {
        // 4.5:1 for ink and secondary text, 3:1 for idle glyphs. A
        // plate is glass, so it is tried over the frames that hurt it most: all white and all
        // black. Glass is blended as displayed (`ui.wgsl`, `liquid`).
        for t in [Theme::LIGHT, Theme::DARK] {
            for behind in [[0.0, 0.0, 0.0, 1.0], [1.0; 4]] {
                let ground = lum(mix(behind, t.plate, t.plate[3]));
                let at = format!("dark={}, over {behind:?}", t.dark);
                assert!(ratio(lum(t.ink), ground) >= 7.0, "ink, {at}");
                assert!(ratio(over(t.text2(), ground), ground) >= 4.5, "secondary, {at}");
                assert!(ratio(lum(t.ink), over(t.selection(), ground)) >= 4.5, "selected words, {at}");
                assert!(ratio(over(t.text3(), ground), ground) >= 3.0, "idle glyphs, {at}");
            }
        }
    }

    #[test]
    fn gold_is_seen_and_read_by_day_and_by_night() {
        for t in [Theme::LIGHT, Theme::DARK] {
            // The line that says where the person is, on the page and on a card.
            for ground in [hex(t.dawn[1], 1.0), t.card] {
                assert!(ratio(lum(t.gold), lum(ground)) >= 3.0, "the gold line, dark={}", t.dark);
            }
            // Words on gold: its middle here, the metal itself in `velay_render` (`tests/ui.rs`).
            assert!(ratio(lum(t.primary_text), lum(t.primary_fill)) >= 7.0, "words on gold, dark={}", t.dark);
        }
    }

    #[test]
    fn only_the_sphere_is_blue_and_it_is_never_gold() {
        // Warm for the person, cool for the mind: the two are never mistaken for each other.
        for s in [Sphere::Idle, Sphere::Listening, Sphere::Thinking, Sphere::Working, Sphere::NeedsYou] {
            let [r, _, b] = light(s);
            assert!(b > r, "{s:?} is cool");
        }
        for t in [Theme::LIGHT, Theme::DARK] {
            for c in [t.gold, t.primary_fill] {
                assert!(c[0] > c[2] + 0.3, "gold is warm");
            }
        }
    }
}
