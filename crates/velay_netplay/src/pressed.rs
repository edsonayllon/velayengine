//! What one player presses in one tick, as it travels between machines.

use crate::wire::{Reader, Writer};
use std::collections::{BTreeMap, BTreeSet};
use velay_core::{Input, World};
use velay_sim::{CharacterController, MOVE_WORLD_X, MOVE_WORLD_Z, PlayerSlot};

/// The most one tick's input takes on the wire, in bytes. What doesn't fit isn't sent, nor used by
/// the player who pressed it: everyone must run the tick with the same input.
pub const MAX_BYTES: usize = 200;
const MAX_NAME: usize = 24;
const MAX_TEXT: usize = 48;

/// Names worth one byte each. Any other name works and is sent in full. Both ends must have the
/// same list: a change to it needs a new `wire::VERSION`.
#[rustfmt::skip]
const NAMES: [&str; 121] = [
    "move_x", "move_y", MOVE_WORLD_X, MOVE_WORLD_Z, "look_x", "look_y", "aim_x", "aim_y", "aim_z",
    "jump", "run", "interact", "confirm", "cancel", "pause", "attack", "fire", "block", "dash", "crouch",
    "ui_confirm", "ui_cancel", "ui_up", "ui_down", "ui_left", "ui_right", "mouse_left", "mouse_right", "mouse_middle",
    "key_a", "key_b", "key_c", "key_d", "key_e", "key_f", "key_g", "key_h", "key_i", "key_j", "key_k", "key_l",
    "key_m", "key_n", "key_o", "key_p", "key_q", "key_r", "key_s", "key_t", "key_u", "key_v", "key_w", "key_x",
    "key_y", "key_z", "key_0", "key_1", "key_2", "key_3", "key_4", "key_5", "key_6", "key_7", "key_8", "key_9",
    "key_space", "key_enter", "key_escape", "key_backspace", "key_tab", "key_up", "key_down", "key_left",
    "key_right", "key_minus", "key_plus", "key_delete", "key_shift", "key_ctrl", "key_alt", "key_cmd",
    "key_kp_0", "key_kp_1", "key_kp_2", "key_kp_3", "key_kp_4", "key_kp_5", "key_kp_6", "key_kp_7", "key_kp_8",
    "key_kp_9", "pad_a", "pad_b", "pad_x", "pad_y", "pad_lb", "pad_rb", "pad_lt", "pad_rt", "pad_ls",
    "pad_rs", "pad_back", "pad_start", "pad_guide", "pad_dpad_up", "pad_dpad_down", "pad_dpad_left",
    "pad_dpad_right", "pad_left_x", "pad_left_y", "pad_right_x", "pad_right_y", "pad_connected",
    "pad_family_xbox", "pad_family_playstation", "pad_family_nintendo", "pad_family_steamdeck", "reload", "use", "drop", "swap",
];

/// One player's input for one tick: the actions held, the analog axes and any text typed. Pointers,
/// XR poses and what the host says of itself are a machine's own and don't travel; the mouse does
/// as the action `mouse_left` and the direction it aims in the world (`aim_x`, `aim_y`, `aim_z`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pressed {
    held: BTreeSet<String>,
    /// In 32767ths, so that every machine computes with the very same number.
    axes: BTreeMap<String, i16>,
    text: String,
}

impl Pressed {
    /// Player `seat`'s input as this machine reads it. Walking is relative to the camera the player
    /// looks through, which only their own machine knows, so it is turned into world directions here.
    pub fn read(input: &Input, world: &World, seat: u8) -> Pressed {
        let mut input = input.clone();
        let steers = input.axis(MOVE_WORLD_X) != 0.0 || input.axis(MOVE_WORLD_Z) != 0.0;
        let (x, y) = (input.axis("move_x"), input.axis("move_y"));
        if !steers && (x != 0.0 || y != 0.0) {
            let wish = glam::Vec3::new(x, 0.0, -y).clamp_length_max(1.0);
            let relative = {
                let slots = world.view::<PlayerSlot>();
                let walkers = world.view::<CharacterController>();
                slots.iter().any(|(e, s)| s.index == seat && walkers.get(e).is_some_and(|c| c.camera_relative))
            };
            let wish = if relative { velay_sim::camera_yaw(world) * wish } else { wish };
            input.axes.insert(MOVE_WORLD_X.into(), wish.x);
            input.axes.insert(MOVE_WORLD_Z.into(), wish.z);
        }
        if let Some(p) = input.pointers.iter().find(|p| p.id == 0) {
            if p.pressed() {
                input.held.insert("mouse_left".into());
            }
            let aim = p.ray.map(|r| glam::Vec3::from_array(r.dir).normalize_or_zero());
            if let Some(d) = aim.or_else(|| velay_sim::camera_ray(world, p.pos, input.screen_size()).map(|ray| ray.dir))
            {
                for (name, v) in ["aim_x", "aim_y", "aim_z"].into_iter().zip(d.to_array()) {
                    input.axes.insert(name.into(), v);
                }
            }
        }
        Pressed::from_input(&input)
    }

    /// An input as given, with what doesn't travel left out.
    pub fn from_input(input: &Input) -> Pressed {
        let fits = |n: &String| !n.is_empty() && n.len() <= MAX_NAME;
        let mut text = input.text.clone();
        while text.len() > MAX_TEXT {
            text.pop();
        }
        let whole = |v: f32| if v.is_finite() { (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 } else { 0 };
        let axes = input.axes.iter().filter(|(n, _)| fits(n)).map(|(n, v)| (n.clone(), whole(*v)));
        let mut p = Pressed {
            held: input.held.iter().filter(|n| fits(n)).cloned().collect(),
            axes: axes.filter(|(_, v)| *v != 0).collect(),
            text,
        };
        p.trim();
        p
    }

    /// Lets go of what is too much to send.
    fn trim(&mut self) {
        while self.bytes() > MAX_BYTES {
            // More keys than anyone holds: names the engine doesn't know go first.
            let long = self.held.iter().rev().max_by_key(|n| NAMES.iter().all(|k| k != n)).cloned();
            match long {
                Some(n) => drop(self.held.remove(&n)),
                None => drop(self.axes.pop_last()),
            }
        }
    }

    /// This input with what was pressed and typed in `before`, which no tick has run with yet: a
    /// quick tap must reach one.
    pub(crate) fn after(mut self, before: Pressed) -> Pressed {
        self.held.extend(before.held);
        let mut text = before.text;
        text.extend(self.text.chars());
        while text.len() > MAX_TEXT {
            text.pop();
        }
        self.text = text;
        self.trim();
        self
    }

    fn bytes(&self) -> usize {
        let mut w = Writer::default();
        self.write(&mut w);
        w.0.len()
    }

    /// As the simulation reads it.
    pub fn to_input(&self) -> Input {
        Input {
            held: self.held.clone(),
            axes: self.axes.iter().map(|(n, v)| (n.clone(), *v as f32 / 32767.0)).collect(),
            text: self.text.clone(),
            ..Default::default()
        }
    }

    /// The best guess at the input that follows this one: the same keys, still held. Text was typed
    /// once.
    pub fn carried_on(&self) -> Pressed {
        Pressed { text: String::new(), ..self.clone() }
    }

    pub(crate) fn write(&self, w: &mut Writer) {
        let name = |w: &mut Writer, n: &str| match NAMES.iter().position(|k| *k == n) {
            Some(i) => w.u8(i as u8),
            None => {
                w.u8(u8::MAX);
                w.text(n);
            }
        };
        w.u8(self.held.len().min(255) as u8);
        for n in self.held.iter().take(255) {
            name(w, n);
        }
        w.u8(self.axes.len().min(255) as u8);
        for (n, v) in self.axes.iter().take(255) {
            name(w, n);
            w.u16(*v as u16);
        }
        w.text(&self.text);
    }

    pub(crate) fn read_from(r: &mut Reader) -> Option<Pressed> {
        let name = |r: &mut Reader| match r.u8()? {
            u8::MAX => r.text(MAX_NAME),
            i => NAMES.get(i as usize).map(|n| n.to_string()),
        };
        let mut p = Pressed::default();
        for _ in 0..r.u8()? {
            p.held.insert(name(r)?);
        }
        for _ in 0..r.u8()? {
            let n = name(r)?;
            p.axes.insert(n, r.u16()? as i16);
        }
        p.text = r.text(MAX_TEXT)?;
        // The host passes it on, and one too big to send would hold everybody up.
        (p.bytes() <= MAX_BYTES).then_some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_input_survives_the_wire() {
        let mut i = Input { text: "é!".into(), ..Default::default() };
        i.held.extend(["jump".to_string(), "cast_spell".into()]);
        i.axes.extend([("move_x".to_string(), -1.0), ("lean".into(), 0.25), ("idle".into(), 0.0)]);
        let p = Pressed::from_input(&i);
        let mut w = Writer::default();
        p.write(&mut w);
        let back = Pressed::read_from(&mut Reader::new(&w.0)).unwrap();
        assert_eq!(back, p);
        let o = back.to_input();
        assert_eq!((o.axis("move_x"), o.axis("idle"), o.text.as_str()), (-1.0, 0.0, "é!"));
        assert!((o.axis("lean") - 0.25).abs() < 1e-4 && o.held("cast_spell"));
        assert_eq!(back.carried_on().to_input().text, "", "text is typed once");
    }

    #[test]
    fn no_input_is_too_big_to_send() {
        let mut i = Input { text: "ü".repeat(500), ..Default::default() };
        i.held.extend((0..200).map(|n| format!("some_long_action_{n}")));
        i.held.insert("jump".into());
        i.axes.extend((0..200).map(|n| (format!("some_axis_{n}"), 1.0)));
        i.axes.insert("bad".into(), f32::NAN);
        assert!(Pressed::from_input(&i).bytes() <= MAX_BYTES);
        let mut few = Input::default();
        few.held.extend((0..12).map(|n| format!("some_long_action_{n}")));
        few.held.insert("jump".into());
        assert!(Pressed::from_input(&few).held.contains("jump"), "a name the engine knows stays");
    }

    #[test]
    fn an_input_too_big_to_pass_on_is_refused() {
        let mut p = Pressed::default();
        p.held.extend((0..40).map(|n| format!("some_long_action_{n}")));
        let mut w = Writer::default();
        p.write(&mut w);
        assert_eq!(Pressed::read_from(&mut Reader::new(&w.0)), None);
    }

    #[test]
    fn what_waited_for_a_tick_goes_with_the_next_input() {
        let of = |held: &str, text: &str| {
            let mut i = Input { text: text.into(), ..Default::default() };
            i.held.insert(held.into());
            Pressed::from_input(&i)
        };
        let both = of("run", "b").after(of("jump", "a")).to_input();
        assert!(both.held("jump") && both.held("run"));
        assert_eq!(both.text, "ab");
    }
}
