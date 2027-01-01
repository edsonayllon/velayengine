//! Gamepads, read with `gilrs` and folded into a tick's [`Input`] beside the keyboard.
//!
//! A pad arrives two ways at once. Its raw state, for games that bind their own controls:
//! held buttons `pad_a`, `pad_b`, `pad_x`, `pad_y` (by position: A is the bottom face button on
//! every family), `pad_lb`, `pad_rb`, `pad_back`, `pad_start`, `pad_guide`, `pad_ls`, `pad_rs`
//! (stick clicks), `pad_dpad_up/down/left/right`; and axes `pad_left_x`, `pad_left_y`,
//! `pad_right_x`, `pad_right_y` (-1...1, +x right and +y **down**, as controllers report them)
//! and `pad_lt`, `pad_rt` (0...1). And the engine's own actions, so a game written for the
//! keyboard plays on a pad unchanged: the left stick and D-pad drive `move_x`/`move_y` and
//! `ui_up/down/left/right`, A is `jump`, `confirm` and `ui_confirm`, X is `interact`, and the
//! left stick's click is `run`.
//!
//! While a pad is connected, `pad_connected` is held, with its family when the name tells it:
//! `pad_family_xbox`, `pad_family_playstation`, `pad_family_nintendo` or `pad_family_steamdeck`
//! (button prompts). On a Steam Deck every pad is the Deck's family, whatever its name: Steam
//! Input presents the Deck's own controls as a generic pad, and its prompts are the ones the
//! player is looking at ([`is_steam_deck`]).
//! The first pad that has anything pressed or pushed is the one read.
//!
//! A game's `rumble {strength, seconds}` event buzzes that pad ([`rumble`]) through `gilrs`'s
//! force feedback. `gilrs` has none on macOS, so there the request does nothing; nor does it
//! without a pad, or on a pad without motors.

use gilrs::ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks};
use gilrs::{Axis, Button, EventType, GamepadId, Gilrs};
use std::collections::BTreeMap;
use velay_core::Input;

/// A stick inside this much of its centre is at rest.
const DEADZONE: f32 = 0.2;
/// How far a stick is pushed before it counts as a direction for UI navigation.
const NAV_THRESHOLD: f32 = 0.5;
/// A trigger has to come this far before the player is doing something with it: a worn one never
/// goes back to exactly 0.
const TRIGGER_REST: f32 = 0.1;

/// The pads plugged in. Opened once per window; `None` inside when the platform has no pad
/// support (the game then simply never sees a pad).
pub struct Pads {
    gilrs: Option<Gilrs>,
    /// The pad last read: the one a rumble buzzes.
    in_use: Option<GamepadId>,
    /// The buttons that went down since the last [`Pads::apply`]. A press let go again before the
    /// next tick reads the pad is still played, for one tick, as a key's is.
    tapped: Vec<(GamepadId, Button)>,
    /// The buzz under way. Dropping it stops the motors, so it is kept until the next one.
    buzz: Option<Effect>,
    /// Running on a Steam Deck (worked out once).
    steam_deck: bool,
}

/// The longest one `rumble` request may buzz, so a bad value can't leave the motors running.
const MAX_RUMBLE_SECONDS: f32 = 5.0;

impl Default for Pads {
    fn default() -> Self {
        Pads::new()
    }
}

/// Whether this is a Steam Deck (or anything else on SteamOS), from what Steam sets there (the
/// `SteamDeck` and `SteamOS` environment variables) and the system's `/etc/os-release`.
pub fn is_steam_deck(deck_env: &str, steamos_env: &str, os_release: &str) -> bool {
    deck_env == "1"
        || steamos_env == "1"
        || os_release.lines().map(str::trim).any(|l| l == "ID=steamos" || l == "ID=\"steamos\"")
}

fn on_steam_deck() -> bool {
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let release = if cfg!(target_os = "linux") {
        std::fs::read_to_string("/etc/os-release").unwrap_or_default()
    } else {
        String::new()
    };
    is_steam_deck(&env("SteamDeck"), &env("SteamOS"), &release)
}

fn family(name: &str, steam_deck: bool) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    if steam_deck || n.contains("steam deck") || n.contains("steamdeck") {
        Some("pad_family_steamdeck")
    } else if n.contains("xbox") || n.contains("xinput") || n.contains("x-box") {
        Some("pad_family_xbox")
    } else if n.contains("playstation")
        || n.contains("dualsense")
        || n.contains("dualshock")
        || n.contains("ps4")
        || n.contains("ps5")
    {
        Some("pad_family_playstation")
    } else if n.contains("nintendo") || n.contains("switch") || n.contains("joy-con") || n.contains("pro controller") {
        Some("pad_family_nintendo")
    } else {
        None
    }
}

impl Pads {
    pub fn new() -> Pads {
        let gilrs = match Gilrs::new() {
            Ok(g) => Some(g),
            Err(e) => {
                log::debug!("gamepads unavailable: {e}");
                None
            }
        };
        Pads { gilrs, in_use: None, tapped: Vec::new(), buzz: None, steam_deck: on_steam_deck() }
    }

    /// Buzzes the pad in use at `strength` (0...1) for `seconds`, replacing any buzz under way;
    /// a strength or time of 0 just stops that one. Nothing happens without a pad, on a pad
    /// with no motors, or where the platform has no force feedback.
    pub fn rumble(&mut self, strength: f32, seconds: f32) {
        self.buzz = None;
        let (Some(g), Some(id)) = (self.gilrs.as_mut(), self.in_use) else { return };
        let Some((magnitude, ms)) = rumble_effect(strength, seconds) else { return };
        if !g.connected_gamepad(id).is_some_and(|p| p.is_ff_supported()) {
            return;
        }
        let length = Ticks::from_ms(ms);
        let motor = |kind| BaseEffect {
            kind,
            scheduling: Replay { play_for: length, ..Default::default() },
            envelope: Default::default(),
        };
        let effect = EffectBuilder::new()
            .add_effect(motor(BaseEffectType::Strong { magnitude }))
            .add_effect(motor(BaseEffectType::Weak { magnitude }))
            .repeat(Repeat::For(length))
            .gamepads(&[id])
            .finish(g);
        match effect.and_then(|e| e.play().map(|()| e)) {
            Ok(e) => self.buzz = Some(e),
            Err(e) => log::debug!("rumble unavailable: {e}"),
        }
    }

    /// Reads the pad in use: the first with anything pressed or pushed, else the first connected.
    fn read(&mut self) -> Option<Reading> {
        let g = self.gilrs.as_mut()?;
        // Drain events so the cached state is this frame's.
        while let Some(e) = g.next_event() {
            match e.event {
                EventType::ButtonPressed(b, _) if !self.tapped.contains(&(e.id, b)) => self.tapped.push((e.id, b)),
                // A browser shows a pad from its first press on, and `gilrs` takes what is down
                // by then for its resting state: that press would be lost.
                #[cfg(target_arch = "wasm32")]
                EventType::Connected => {
                    let name = g.connected_gamepad(e.id).map(|p| p.os_name().to_string()).unwrap_or_default();
                    self.tapped.extend(web::down(&name).into_iter().map(|b| (e.id, b)));
                }
                _ => {}
            }
        }
        let mut chosen = None;
        for (id, pad) in g.gamepads() {
            let busy = self.tapped.iter().any(|(on, _)| *on == id)
                || pad.state().buttons().any(|(_, b)| b.is_pressed())
                || [Axis::LeftStickX, Axis::LeftStickY, Axis::RightStickX, Axis::RightStickY]
                    .iter()
                    .any(|a| dead(pad.value(*a)) != 0.0);
            if busy {
                chosen = Some(id);
                break;
            }
            chosen.get_or_insert(id);
        }
        self.in_use = chosen;
        let id = chosen?;
        let pad = g.gamepad(id);
        let tapped = |b: Button| self.tapped.contains(&(id, b));
        let trigger = |b: Button| {
            let now = pad.button_data(b).map_or(0.0, |d| d.value()).clamp(0.0, 1.0);
            if tapped(b) { 1.0 } else { now }
        };
        let axes = [
            ("pad_left_x", dead(pad.value(Axis::LeftStickX))),
            // Sticks: +y down in the raw axes, as controllers (and most engines) report them.
            ("pad_left_y", -dead(pad.value(Axis::LeftStickY))),
            ("pad_right_x", dead(pad.value(Axis::RightStickX))),
            ("pad_right_y", -dead(pad.value(Axis::RightStickY))),
            ("pad_lt", trigger(Button::LeftTrigger2)),
            ("pad_rt", trigger(Button::RightTrigger2)),
        ];
        Some(Reading {
            family: family(pad.name(), self.steam_deck),
            buttons: BUTTONS.iter().filter(|(b, _)| pad.is_pressed(*b) || tapped(*b)).map(|(_, n)| *n).collect(),
            axes: axes.into_iter().filter(|(_, v)| *v != 0.0).collect(),
        })
    }

    /// Adds the pads' state to `input`.
    pub fn apply(&mut self, input: &mut Input) {
        if let Some(r) = self.read() {
            r.add_to(input);
        }
        self.tapped.clear();
    }

    /// Forgets what was pressed since the last [`Pads::apply`]: a host whose game isn't the one
    /// being played calls this, or the presses would all reach the game when it is again.
    pub fn ignore(&mut self) {
        self.read();
        self.tapped.clear();
    }

    /// Whether a pad is connected, and whether the player is doing anything with it: a host that
    /// waits between frames looks here, as no window event says a pad's button went down.
    pub fn state(&mut self) -> PadState {
        match self.read() {
            None => PadState::None,
            Some(r) if r.busy() => PadState::Busy,
            Some(_) => PadState::Idle,
        }
    }
}

/// What [`Pads::state`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadState {
    /// No pad is connected.
    None,
    /// One is, untouched.
    Idle,
    /// Something on it is pressed or pushed.
    Busy,
}

fn dead(v: f32) -> f32 {
    if v.abs() < DEADZONE { 0.0 } else { v }
}

const BUTTONS: [(Button, &str); 15] = [
    (Button::South, "pad_a"),
    (Button::East, "pad_b"),
    (Button::West, "pad_x"),
    (Button::North, "pad_y"),
    (Button::LeftTrigger, "pad_lb"),
    (Button::RightTrigger, "pad_rb"),
    (Button::Select, "pad_back"),
    (Button::Start, "pad_start"),
    (Button::Mode, "pad_guide"),
    (Button::LeftThumb, "pad_ls"),
    (Button::RightThumb, "pad_rs"),
    (Button::DPadUp, "pad_dpad_up"),
    (Button::DPadDown, "pad_dpad_down"),
    (Button::DPadLeft, "pad_dpad_left"),
    (Button::DPadRight, "pad_dpad_right"),
];

/// One pad this tick, by the names games know.
#[derive(Clone, Debug, Default)]
struct Reading {
    family: Option<&'static str>,
    buttons: Vec<&'static str>,
    /// Only those away from rest.
    axes: BTreeMap<&'static str, f32>,
}

impl Reading {
    /// Whether the player is doing anything with the pad.
    fn busy(&self) -> bool {
        let trigger = |n: &str| matches!(n, "pad_lt" | "pad_rt");
        !self.buttons.is_empty() || self.axes.iter().any(|(n, v)| !trigger(n) || *v > TRIGGER_REST)
    }

    /// The raw state, then the engine's own actions read from it. `velay_sim`'s `Controls` holds
    /// the same bindings in its table; the two must agree.
    fn add_to(&self, input: &mut Input) {
        input.held.insert("pad_connected".into());
        input.held.extend(self.family.iter().chain(&self.buttons).map(|n| n.to_string()));
        input.axes.extend(self.axes.iter().map(|(n, v)| (n.to_string(), *v)));

        let down = |name: &str| self.buttons.contains(&name);
        let axis = |name: &str| self.axes.get(name).copied().unwrap_or(0.0);
        let (lx, ly) = (axis("pad_left_x"), axis("pad_left_y"));
        let dx = down("pad_dpad_right") as i32 - down("pad_dpad_left") as i32;
        let dy = down("pad_dpad_up") as i32 - down("pad_dpad_down") as i32;
        // Movement adds to the keyboard's, and never past full tilt.
        let mut add = |name: &str, v: f32| {
            if v != 0.0 {
                let cur = input.axes.get(name).copied().unwrap_or(0.0);
                input.axes.insert(name.into(), (cur + v).clamp(-1.0, 1.0));
            }
        };
        add("move_x", lx + dx as f32);
        add("move_y", -ly + dy as f32);
        for (on, action) in [
            (dy > 0 || ly < -NAV_THRESHOLD, "ui_up"),
            (dy < 0 || ly > NAV_THRESHOLD, "ui_down"),
            (dx < 0 || lx < -NAV_THRESHOLD, "ui_left"),
            (dx > 0 || lx > NAV_THRESHOLD, "ui_right"),
            (down("pad_a"), "jump"),
            (down("pad_a"), "confirm"),
            (down("pad_a"), "ui_confirm"),
            (down("pad_x"), "interact"),
            (down("pad_ls"), "run"),
        ] {
            if on {
                input.held.insert(action.into());
            }
        }
    }
}

/// What the browser itself says of its pads, where `gilrs` doesn't pass it on.
#[cfg(target_arch = "wasm32")]
mod web {
    use gilrs::Button;
    use wasm_bindgen::JsCast;

    /// The W3C standard gamepad's buttons, by index.
    const STANDARD: [Button; 17] = [
        Button::South,
        Button::East,
        Button::West,
        Button::North,
        Button::LeftTrigger,
        Button::RightTrigger,
        Button::LeftTrigger2,
        Button::RightTrigger2,
        Button::Select,
        Button::Start,
        Button::LeftThumb,
        Button::RightThumb,
        Button::DPadUp,
        Button::DPadDown,
        Button::DPadLeft,
        Button::DPadRight,
        Button::Mode,
    ];

    /// The buttons held on the pads of this name.
    pub fn down(name: &str) -> Vec<Button> {
        let Some(Ok(pads)) = web_sys::window().map(|w| w.navigator().get_gamepads()) else { return Vec::new() };
        let mut out = Vec::new();
        for pad in pads.iter().filter_map(|p| p.dyn_into::<web_sys::Gamepad>().ok()) {
            if pad.id() != name || pad.mapping() != web_sys::GamepadMappingType::Standard {
                continue;
            }
            let buttons = pad.buttons();
            for (i, b) in STANDARD.iter().enumerate() {
                let pressed = buttons.get(i as u32).dyn_into::<web_sys::GamepadButton>().is_ok_and(|b| b.pressed());
                if pressed {
                    out.push(*b);
                }
            }
        }
        out
    }
}

thread_local! {
    /// The window thread's pads, opened on first use.
    static PADS: std::cell::RefCell<Option<Pads>> = const { std::cell::RefCell::new(None) };
}

/// Adds the pads' state to a tick's input (call it on the window's thread, beside the keys).
pub fn apply(input: &mut Input) {
    PADS.with(|p| p.borrow_mut().get_or_insert_with(Pads::new).apply(input));
}

/// What the pads are doing (see [`Pads::state`]); call it on the window's thread.
pub fn state() -> PadState {
    PADS.with(|p| p.borrow_mut().get_or_insert_with(Pads::new).state())
}

/// Forgets what was pressed so far (see [`Pads::ignore`]); call it on the window's thread.
pub fn ignore() {
    PADS.with(|p| p.borrow_mut().get_or_insert_with(Pads::new).ignore());
}

/// Buzzes the pad in use (see [`Pads::rumble`]); call it on the window's thread.
pub fn rumble(strength: f32, seconds: f32) {
    PADS.with(|p| p.borrow_mut().get_or_insert_with(Pads::new).rumble(strength, seconds));
}

/// A rumble request as the motors take it: the magnitude out of `u16::MAX` and the length in
/// milliseconds, or `None` when it asks for no buzz at all.
fn rumble_effect(strength: f32, seconds: f32) -> Option<(u16, u32)> {
    // NaN is not positive either.
    let positive = |v: f32| v > 0.0;
    if !positive(strength) || !positive(seconds) {
        return None;
    }
    let magnitude = (strength.min(1.0) * u16::MAX as f32).round() as u16;
    let ms = (seconds.min(MAX_RUMBLE_SECONDS) * 1000.0).round() as u32;
    (magnitude > 0 && ms > 0).then_some((magnitude, ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_are_read_from_the_pad_name() {
        assert_eq!(family("Xbox Wireless Controller", false), Some("pad_family_xbox"));
        assert_eq!(family("DualSense Wireless Controller", false), Some("pad_family_playstation"));
        assert_eq!(family("Nintendo Switch Pro Controller", false), Some("pad_family_nintendo"));
        assert_eq!(family("Valve Steam Deck Controller", false), Some("pad_family_steamdeck"));
        assert_eq!(family("Generic USB Joystick", false), None);
    }

    #[test]
    fn on_a_steam_deck_every_pad_is_the_decks() {
        // Steam Input shows the Deck's own controls as a generic Xbox pad.
        assert_eq!(family("Microsoft X-Box 360 pad", true), Some("pad_family_steamdeck"));
        assert_eq!(family("DualSense Wireless Controller", true), Some("pad_family_steamdeck"));

        assert!(is_steam_deck("1", "", ""));
        assert!(is_steam_deck("", "1", ""));
        assert!(is_steam_deck("", "", "NAME=\"SteamOS\"\nID=steamos\nID_LIKE=arch\n"));
        assert!(is_steam_deck("", "", "  ID=\"steamos\"  \n"));
        assert!(!is_steam_deck("", "", "NAME=\"Arch Linux\"\nID=arch\n"));
        assert!(!is_steam_deck("0", "", "ID_LIKE=steamos\n"), "only the system's own id counts");
    }

    #[test]
    fn a_pad_plays_a_game_written_for_the_keyboard() {
        let mut input = Input::default();
        input.axes.insert("move_x".into(), 1.0);
        let r = Reading {
            family: Some("pad_family_xbox"),
            buttons: vec!["pad_a", "pad_dpad_left"],
            axes: [("pad_left_y", -0.75), ("pad_rt", 0.5)].into(),
        };
        r.add_to(&mut input);
        for held in ["pad_connected", "pad_family_xbox", "pad_a", "jump", "confirm", "ui_confirm", "ui_up", "ui_left"] {
            assert!(input.held(held), "{held}");
        }
        assert!(!input.held("interact") && !input.held("ui_right"));
        assert_eq!((input.axis("move_x"), input.axis("move_y")), (0.0, 0.75), "against the keyboard's own");
        assert_eq!((input.axis("pad_left_y"), input.axis("pad_rt")), (-0.75, 0.5));
    }

    /// `velay_sim`'s `Controls` tells which actions a pad accounts for by its own table: with
    /// nothing changed, whatever a pad does must come out of it as it went in.
    #[test]
    fn unchanged_controls_change_nothing() {
        let named = |name: &str| velay_sim::ControlAction { name: name.into(), ..Default::default() };
        let mut all = velay_sim::Controls::default();
        all.actions = all.actions();
        all.actions.extend(["confirm", "ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm"].map(named));
        for (_, button) in BUTTONS {
            for (axis, v) in [("pad_left_x", -0.6), ("pad_left_y", 0.7), ("pad_left_x", 0.3), ("pad_rt", 1.0)] {
                let mut input = Input::default();
                Reading { family: None, buttons: vec![button], axes: [(axis, v)].into() }.add_to(&mut input);
                let mut mapped = input.clone();
                all.map(&mut mapped);
                assert_eq!(mapped.held, input.held, "{button} and {axis} {v}");
                for name in ["move_x", "move_y"] {
                    let (was, is) = (input.axis(name), mapped.axis(name));
                    assert!((was - is).abs() < 1e-6, "{name} with {button} and {axis} {v}: {was} became {is}");
                }
            }
        }
    }

    #[test]
    fn a_trigger_that_never_quite_lets_go_is_at_rest() {
        let busy = |buttons: &[&'static str], axes: &[(&'static str, f32)]| {
            Reading { family: None, buttons: buttons.to_vec(), axes: axes.iter().copied().collect() }.busy()
        };
        assert!(!busy(&[], &[]));
        assert!(!busy(&[], &[("pad_lt", 0.01), ("pad_rt", 0.02)]));
        assert!(busy(&[], &[("pad_rt", 0.3)]));
        assert!(busy(&[], &[("pad_left_x", -0.25)]));
        assert!(busy(&["pad_a"], &[]));
    }

    #[test]
    fn a_rumble_is_capped_and_an_empty_one_is_no_buzz() {
        assert_eq!(rumble_effect(1.0, 0.25), Some((u16::MAX, 250)));
        assert_eq!(rumble_effect(0.5, 0.1), Some((32768, 100)));
        assert_eq!(rumble_effect(7.0, 600.0), Some((u16::MAX, 5000)), "too strong and too long are capped");
        for (strength, seconds) in [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (1.0, -1.0), (f32::NAN, 1.0), (1.0, f32::NAN)]
        {
            assert_eq!(rumble_effect(strength, seconds), None, "{strength} for {seconds}s");
        }
    }

    #[test]
    fn a_rumble_with_no_pad_in_use_does_nothing() {
        // No pad was ever read, so there is nothing to buzz: it must return quietly.
        let mut pads = Pads { gilrs: None, in_use: None, tapped: Vec::new(), buzz: None, steam_deck: false };
        pads.rumble(1.0, 0.2);
        assert!(pads.buzz.is_none());
    }
}
