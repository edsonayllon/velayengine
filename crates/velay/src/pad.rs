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
//! `pad_family_xbox`, `pad_family_playstation` or `pad_family_nintendo` (button prompts).
//! The first pad that has anything pressed or pushed is the one read.

use gilrs::{Axis, Button, Gilrs};
use velay_core::Input;

/// A stick inside this much of its centre is at rest.
const DEADZONE: f32 = 0.2;
/// How far a stick is pushed before it counts as a direction for UI navigation.
const NAV_THRESHOLD: f32 = 0.5;

/// The pads plugged in. Opened once per window; `None` inside when the platform has no pad
/// support (the game then simply never sees a pad).
pub struct Pads {
    gilrs: Option<Gilrs>,
}

impl Default for Pads {
    fn default() -> Self {
        Pads::new()
    }
}

fn family(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    if n.contains("xbox") || n.contains("xinput") || n.contains("x-box") {
        Some("pad_family_xbox")
    } else if n.contains("playstation") || n.contains("dualsense") || n.contains("dualshock") || n.contains("ps4") || n.contains("ps5") {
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
        Pads { gilrs }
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
        let Some(id) = chosen else { return };
        let pad = g.gamepad(id);
        input.held.insert("pad_connected".into());
        if let Some(f) = family(pad.name()) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_are_read_from_the_pad_name() {
        assert_eq!(family("Xbox Wireless Controller"), Some("pad_family_xbox"));
        assert_eq!(family("DualSense Wireless Controller"), Some("pad_family_playstation"));
        assert_eq!(family("Nintendo Switch Pro Controller"), Some("pad_family_nintendo"));
        assert_eq!(family("Generic USB Joystick"), None);
    }
}
