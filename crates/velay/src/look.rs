//! Velay's one look: the colours, type, shapes and motion that the hub and the
//! studio both draw from, so the two read as one thing. Neither defines a colour, a size, a radius
//! or a duration of its own; a value that's missing is added here, with its reason in the doc.
//!
//! The principles behind the values, in a line each:
//!
//! - **Quality**: one vocabulary, and every difference a decision.
//! - **Intelligence**: one light (the sphere); the light weight is Velay's voice.
//! - **Service**: neutral glass, and one filled button, which is the person's next step.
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
// Paper and graphite. Two neutrals, pearl and night, that trade places between day and night;
// one accent, blue topaz; and the sphere's lights. Topaz is Velay's colour: clear, cool and
// exact, a stone you see through rather than one that shines. It marks the person's attention as
// a line (a rim, a caret) and the mind as light (the sphere), and nothing else; fills stay
// neutral, so the person's game supplies the colour. Nothing here glows: surfaces are still
// (paper, glass, a rim, a soft black shadow), and the only light in the app is the sphere
// ([`light`]).

/// The colour tokens, by day or by night.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theme {
    pub dark: bool,
    /// Text. Secondary text is [`Theme::text2`], hints are [`Theme::text3`].
    pub ink: Rgba,
    /// Blue topaz, the person's attention: what the pointer is on, where the caret is, what's
    /// pointed at. Only ever a line or a faint band, never a fill.
    pub topaz: Rgba,
    /// Cards, rows and tiles, at rest and under the pointer.
    pub card: Rgba,
    pub card_hover: Rgba,
    /// Anything that holds words over a game: near solid, so the words read over any frame.
    pub plate: Rgba,
    /// The edge of every surface.
    pub rim: Rgba,
    /// Secondary buttons: glass at rest and under the pointer.
    pub glass: Rgba,
    pub glass_hover: Rgba,
    /// The one filled capsule, at rest and under the pointer, and its text.
    pub primary_fill: Rgba,
    pub primary_hover: Rgba,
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
    /// Day: paper, a shade cooler at the top than at the foot, as if lit through topaz. The hub wears it when the system
    /// is light.
    pub const LIGHT: Theme = Theme {
        dark: false,
        ink: NIGHT,
        topaz: hex(0x1F7FB0, 1.0),
        card: hex(0xFFFFFF, 0.82),
        card_hover: hex(0xFFFFFF, 0.98),
        plate: hex(0xFCFBF9, 0.96),
        rim: hex(0x16161A, 0.10),
        glass: hex(0xFFFFFF, 0.60),
        glass_hover: hex(0xFFFFFF, 0.95),
        primary_fill: NIGHT,
        primary_hover: hex(0x34343A, 1.0),
        primary_text: PEARL,
        good: hex(0x9CCFB4, 1.0),
        trouble: hex(0xE9A898, 1.0),
        shadow: 1.0,
        dawn: [0xEAF0F4, 0xF2F1EE, 0xEEEBE5],
    };
    /// Night: graphite, a shade lighter at the foot, with the faintest topaz at the top. The hub wears it when the system is dark,
    /// and the studio always does: over someone's game the glass should recede, and dark recedes.
    pub const DARK: Theme = Theme {
        dark: true,
        ink: PEARL,
        topaz: hex(0x6CC4E8, 1.0),
        card: hex(0x232327, 0.94),
        card_hover: hex(0x303036, 0.96),
        plate: hex(0x16161A, 0.94),
        rim: hex(0xF2F0EB, 0.13),
        glass: hex(0x2A2A2F, 0.80),
        glass_hover: hex(0x3B3B42, 0.94),
        primary_fill: PEARL,
        primary_hover: hex(0xFFFFFF, 1.0),
        primary_text: NIGHT,
        good: hex(0x7CC7A1, 1.0),
        trouble: hex(0xE0907E, 1.0),
        shadow: 2.2,
        dawn: [0x0E1216, 0x141417, 0x1A191C],
    };

    /// Secondary text: ink at 66%.
    pub fn text2(&self) -> Rgba {
        alpha(self.ink, 0.66)
    }

    /// Hints and placeholders: ink at 48%. Only ever set large.
    pub fn text3(&self) -> Rgba {
        alpha(self.ink, 0.48)
    }

    /// Selected text's band: topaz, the person's attention, faint enough that ink reads on it.
    pub fn selection(&self) -> Rgba {
        alpha(self.topaz, 0.32)
    }
}

/// The sphere's light in each state: with topaz, the only saturated colours in the app. They
/// appear on the sphere, on what the mind is touching in the scene, and on the microphone's edge
/// while it listens. Three of them are topaz, the stone's own range from pale to deep, so the
/// mind at rest, hearing and at work is Velay's colour. Thinking and needing you step out of it
/// to the stones on either side, tanzanite and aquamarine: each about 50° of hue from topaz, at
/// its clarity, so the five read as one set. Each state also moves differently, so none is told
/// by colour alone.
pub fn light(s: Sphere) -> [f32; 3] {
    match s {
        // Sky blue topaz: Velay's colour at rest, cool like a screen, so it reads as software,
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

/// Velay's voice: titles, thoughts, questions, greetings. Light, like something drawn in light;
/// its strokes are thin, so it is only set at [`LARGE`] or more.
pub const VOICE: &str = "inter-light";
/// The person's words, names and every line of running text.
pub const TEXT: &str = "inter";
/// Controls: button labels and status pills.
pub const CONTROL: &str = "inter-medium";

/// Paths, status pills, footnotes. Nothing is set smaller.
pub const CAPTION: f32 = 12.0;
/// Button labels and secondary lines.
pub const SMALL: f32 = 14.0;
/// Names, row titles, large button labels.
pub const BODY: f32 = 16.0;
/// The text bar and the sphere's thoughts.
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
/// action (otherwise glass with a rim that turns topaz under the pointer), how lit it is (the eased
/// hover amount) and its draw order.
pub struct Button<'a> {
    pub rect: [f32; 4],
    pub text: &'a str,
    pub primary: bool,
    pub lit: f32,
    pub z: i32,
}

/// The fill, rim and ink of a button: filled if it's the primary, else glass.
pub fn button_colors(t: &Theme, primary: bool, lit: f32) -> (Rgba, Rgba, Rgba) {
    if primary {
        (mix(t.primary_fill, t.primary_hover, lit), [0.0; 4], t.primary_text)
    } else {
        (mix(t.glass, t.glass_hover, lit), mix(t.rim, alpha(t.topaz, 0.6), lit), t.ink)
    }
}

/// The fill, rim and ink of one option in a choice (a model, an effort). The chosen one stands
/// forward, lifted toward ink with an ink rim and full ink; the rest are glass with secondary ink. It's
/// told by brightness and by its rim, never by a hue, and it's never filled: the filled capsule is
/// the view's next step, not a setting.
pub fn choice_colors(t: &Theme, chosen: bool, lit: f32) -> (Rgba, Rgba, Rgba) {
    if chosen {
        (mix(t.glass_hover, t.ink, 0.12), mix(alpha(t.ink, 0.9), t.topaz, lit), t.ink)
    } else {
        (mix(t.glass, t.glass_hover, lit), mix(t.rim, alpha(t.topaz, 0.6), lit), t.text2())
    }
}

/// Spawns a [`Button`]. Its label is [`SMALL`], or [`BODY`] on a button [`BUTTON_L`] tall; on a
/// button taller than that, the label wraps.
pub fn button(world: &mut World, parent: Option<EntityId>, t: &Theme, b: Button) -> EntityId {
    let Button { rect, text, primary, lit, z } = b;
    let (fill, rim, ink) = button_colors(t, primary, lit);
    let e = spawn_ui(
        world,
        parent,
        UiPanel {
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
        },
    );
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

    #[test]
    fn ink_reads_on_its_plate_by_day_and_by_night() {
        // WCAG contrast of text over a plate (the plate taken as solid): 4.5:1 for ink and
        // secondary text, 3:1 for hints, which are only ever set large.
        fn lum(c: Rgba) -> f32 {
            let f = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
            0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
        }
        fn over(top: Rgba, under: Rgba) -> Rgba {
            let m = mix(under, top, top[3]);
            [m[0], m[1], m[2], 1.0]
        }
        fn ratio(a: Rgba, b: Rgba) -> f32 {
            let (hi, lo) = if lum(a) > lum(b) { (lum(a), lum(b)) } else { (lum(b), lum(a)) };
            (hi + 0.05) / (lo + 0.05)
        }
        for t in [Theme::LIGHT, Theme::DARK] {
            for ground in [t.plate, t.card] {
                let ground = [ground[0], ground[1], ground[2], 1.0];
                assert!(ratio(t.ink, ground) >= 7.0, "ink, dark={}", t.dark);
                assert!(ratio(over(t.text2(), ground), ground) >= 4.5, "secondary, dark={}", t.dark);
                assert!(ratio(over(t.text3(), ground), ground) >= 3.0, "hints, dark={}", t.dark);
            }
            assert!(ratio(t.primary_text, t.primary_fill) >= 7.0, "the filled capsule, dark={}", t.dark);
        }
    }
}
