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
use gilrs::{Axis, Button, GamepadId, Gilrs};
use velay_core::Input;

/// A stick inside this much of its centre is at rest.
const DEADZONE: f32 = 0.2;
/// How far a stick is pushed before it counts as a direction for UI navigation.
const NAV_THRESHOLD: f32 = 0.5;

/// The pads plugged in. Opened once per window; `None` inside when the platform has no pad
/// support (the game then simply never sees a pad).
pub struct Pads {
    gilrs: Option<Gilrs>,
    /// The pad last read: the one a rumble buzzes.
    in_use: Option<GamepadId>,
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
        Pads { gilrs, in_use: None, buzz: None, steam_deck: on_steam_deck() }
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

    /// Adds the pads' state to `input`.
    pub fn apply(&mut self, input: &mut Input) {
        let Some(g) = self.gilrs.as_mut() else { return };
        // Drain events so the cached state is this frame's.
        while g.next_event().is_some() {}
        let dead = |v: f32| if v.abs() < DEADZONE { 0.0 } else { v };
        // The pad in use: the first with anything pressed or pushed, else the first connected.
        let mut chosen = None;
        for (id, pad) in g.gamepads() {
            let busy = pad.state().buttons().any(|(_, b)| b.is_pressed())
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
        let Some(id) = chosen else { return };
        let pad = g.gamepad(id);
        input.held.insert("pad_connected".into());
        if let Some(f) = family(pad.name(), self.steam_deck) {
            input.held.insert(f.into());
        }
        for (button, name) in [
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
        ] {
            if pad.is_pressed(button) {
                input.held.insert(name.into());
            }
        }
        // Sticks: +y down in the raw axes, as controllers (and most engines) report them.
        let (lx, ly) = (dead(pad.value(Axis::LeftStickX)), -dead(pad.value(Axis::LeftStickY)));
        let (rx, ry) = (dead(pad.value(Axis::RightStickX)), -dead(pad.value(Axis::RightStickY)));
        let trigger = |b: Button| pad.button_data(b).map(|d| d.value()).unwrap_or(0.0).clamp(0.0, 1.0);
        for (name, v) in [
            ("pad_left_x", lx),
            ("pad_left_y", ly),
            ("pad_right_x", rx),
            ("pad_right_y", ry),
            ("pad_lt", trigger(Button::LeftTrigger2)),
            ("pad_rt", trigger(Button::RightTrigger2)),
        ] {
            if v != 0.0 {
                input.axes.insert(name.into(), v);
            }
        }
        // The engine's own actions: movement adds to the keyboard's, and never past full tilt.
        let dx = pad.is_pressed(Button::DPadRight) as i32 - pad.is_pressed(Button::DPadLeft) as i32;
        let dy = pad.is_pressed(Button::DPadUp) as i32 - pad.is_pressed(Button::DPadDown) as i32;
        let mut add = |name: &str, v: f32| {
            if v != 0.0 {
                let cur = input.axes.get(name).copied().unwrap_or(0.0);
                input.axes.insert(name.into(), (cur + v).clamp(-1.0, 1.0));
            }
        };
        add("move_x", lx + dx as f32);
        add("move_y", -ly + dy as f32);
        let mut hold = |on: bool, action: &str| {
            if on {
                input.held.insert(action.into());
            }
        };
        hold(dy > 0 || ly < -NAV_THRESHOLD, "ui_up");
        hold(dy < 0 || ly > NAV_THRESHOLD, "ui_down");
        hold(dx < 0 || lx < -NAV_THRESHOLD, "ui_left");
        hold(dx > 0 || lx > NAV_THRESHOLD, "ui_right");
        let a = pad.is_pressed(Button::South);
        hold(a, "jump");
        hold(a, "confirm");
        hold(a, "ui_confirm");
        hold(pad.is_pressed(Button::West), "interact");
        hold(pad.is_pressed(Button::LeftThumb), "run");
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
        let mut pads = Pads { gilrs: None, in_use: None, buzz: None, steam_deck: false };
        pads.rumble(1.0, 0.2);
        assert!(pads.buzz.is_none());
    }
}
