//! Devices → [`Input`]: the same `move_x`/`move_y` axes and `jump`/`interact`/`run`/`confirm`
//! actions on every platform, so game logic never asks which device it's on.
//!
//! - Keyboard: WASD/arrows move, Space jumps, E interacts, Shift runs, Enter confirms
//!   (identical to `velay play`).
//! - Touch: a virtual stick on the left half of the screen (drag from where the finger lands),
//!   tap or hold on the right half to jump. Every touch is also a pointer, so games pick and
//!   press UI with it.
//! - Mouse: a pointer (left button presses, the wheel scrolls).
//! - Trackpad: two fingers pan and a pinch is its own gesture, both apart from the wheel
//!   (`Pointer::pan`, `Pointer::pinch`), where the platform tells them apart.
//! - The host's own facts (full screen, the time zone) ride along in [`InputState::host`].
//! - Arrows/WASD and Enter also drive UI focus: `ui_up/down/left/right` and `ui_confirm`.

use std::collections::{BTreeMap, BTreeSet};
use velay_core::{Input, PointerKind, PointerQueue};

/// Phase of a touch event (the numbering of the C API: 0 began … 3 cancelled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchPhase {
    /// A finger landed.
    Began,
    /// It moved.
    Moved,
    /// It lifted.
    Ended,
    /// The system took it away.
    Cancelled,
}

impl TouchPhase {
    /// From the C API's number; unknown values count as cancelled.
    pub fn from_u32(v: u32) -> TouchPhase {
        match v {
            0 => TouchPhase::Began,
            1 => TouchPhase::Moved,
            2 => TouchPhase::Ended,
            _ => TouchPhase::Cancelled,
        }
    }
}

/// Logical keys the player understands (platform key codes map onto these).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    /// W / ↑
    Up,
    /// S / ↓
    Down,
    /// A / ←
    Left,
    /// D / →
    Right,
    /// Space
    Jump,
    /// E
    Interact,
    /// Shift
    Run,
    /// Enter
    Confirm,
    /// Any key by name, held as that action: `key_a`..`key_z`, `key_0`..`key_9`, `key_space`,
    /// `key_enter`, `key_escape`, `key_backspace`, `key_tab`, `key_up` (see [`key_name`]).
    Named(&'static str),
}

#[derive(Clone, Copy, Debug)]
struct Touch {
    start: (f32, f32),
    now: (f32, f32),
    stick: bool,
}

/// Accumulates device state between frames and produces the frame's [`Input`].
#[derive(Debug, Default)]
pub struct InputState {
    /// Typing in the system's own field since the last tick.
    edits: Vec<velay_core::TextEdit>,
    keys: BTreeSet<Key>,
    /// Keys pressed since the last tick. A press and its release can both arrive between two
    /// ticks (a quick tap, a synthetic key press); this holds the press until one tick has seen
    /// it, as [`PointerQueue`] does for pointer edges.
    tapped: BTreeSet<Key>,
    touches: BTreeMap<u64, Touch>,
    /// Touches and the mouse as pointers, edges queued per tick.
    pub pointers: PointerQueue,
    /// Screen size in pixels (touch zones and stick radius scale with it).
    pub screen: (f32, f32),
    /// Text typed since the last tick.
    typed: String,
    /// What the host says about itself (full screen, the local time zone), sent with every
    /// tick. The platform's shell keeps it current; what it doesn't know stays at its default.
    pub host: velay_core::HostState,
    /// When the last frame was drawn, and the times between recent frames in milliseconds,
    /// for [`velay_core::HostState::frame_ms`].
    drawn: Option<web_time::Instant>,
    paces: Vec<f32>,
}

impl InputState {
    /// No keys or touches, on a `width`×`height` pixel screen.
    pub fn new(width: f32, height: f32) -> InputState {
        InputState { screen: (width, height), ..Default::default() }
    }

    /// A frame was drawn: keeps `host.frame_ms` (the median time between frames) and
    /// `host.frames_late` (the share that missed their turn) current. The
    /// figure is refreshed once about a second of frames has gone by, so it changes rarely and
    /// a recorded session stays small.
    pub fn frame_drawn(&mut self) {
        let now = web_time::Instant::now();
        if let Some(last) = self.drawn.replace(now) {
            let ms = now.duration_since(last).as_secs_f32() * 1000.0;
            // A gap of seconds is the app coming back from the background, not a slow frame.
            if ms < 2000.0 {
                self.paces.push(ms);
            }
        }
        if self.paces.len() >= 20 && self.paces.iter().sum::<f32>() >= 1000.0 {
            self.paces.sort_unstable_by(f32::total_cmp);
            let median = self.paces[self.paces.len() / 2];
            self.host.frame_ms = median.round().clamp(1.0, u16::MAX as f32) as u16;
            // A frame that missed its turn took about two of the usual; draws that merely came
            // a few milliseconds apart from even (which a steady picture is full of) don't count.
            let late = self.paces.iter().filter(|ms| **ms > median * 1.75).count();
            self.host.frames_late = (late * 100 / self.paces.len()).min(100) as u8;
            self.paces.clear();
        }
    }

    /// The most frames a second the display can show now ([`velay_core::HostState::max_fps`]). How
    /// long frames took on the display before says nothing about this one, so that is forgotten.
    pub fn set_max_fps(&mut self, hz: f32) {
        let fps = if hz.is_finite() { hz.round().clamp(0.0, 1000.0) as u16 } else { 0 };
        if fps != self.host.max_fps {
            self.host.max_fps = fps;
            (self.host.frame_ms, self.host.frames_late) = (0, 0);
            self.drawn = None;
            self.paces.clear();
        }
    }

    /// A frame was drawn at rest (the host showing fewer frames on purpose, see
    /// [`super::pace::Pacer::set_rest`]): it says nothing about whether the device keeps up, so it
    /// isn't counted, and `host.frame_ms` keeps the figure from before (a game would otherwise read
    /// 33 ms as a slow device and lower its detail while the player looks).
    pub fn frame_drawn_at_rest(&mut self) {
        self.drawn = None;
        self.paces.clear();
    }

    /// A key went down (`true`) or up.
    pub fn key(&mut self, key: Key, down: bool) {
        if down {
            self.keys.insert(key);
            self.tapped.insert(key);
        } else {
            self.keys.remove(&key);
        }
    }

    /// Text was typed (a key's text, an IME commit, a soft keyboard).
    pub fn type_text(&mut self, text: &str) {
        self.typed.push_str(text);
    }

    /// The player did something in the system's own text field (`super::typing`).
    pub fn text_edit(&mut self, edit: velay_core::TextEdit) {
        self.edits.push(edit);
    }

    /// Whether the next tick has typing to hear.
    pub fn typing(&self) -> bool {
        !self.edits.is_empty()
    }

    /// Lets go of every key (the window lost focus, so their releases will never arrive).
    pub fn release_keys(&mut self) {
        self.keys.clear();
    }

    /// A touch event at `x`,`y` pixels.
    pub fn touch(&mut self, phase: TouchPhase, id: u64, x: f32, y: f32) {
        // Pointer ids: the mouse is 0, touches count up from 1.
        let pid = (id as u32).wrapping_add(1).max(1);
        match phase {
            TouchPhase::Began => self.pointers.pressed(pid, PointerKind::Touch, [x, y], true),
            TouchPhase::Moved => self.pointers.moved(pid, PointerKind::Touch, [x, y]),
            TouchPhase::Ended => self.pointers.pressed(pid, PointerKind::Touch, [x, y], false),
            TouchPhase::Cancelled => self.pointers.cancel(pid),
        }
        match phase {
            TouchPhase::Began => {
                let stick = x < self.screen.0 * 0.5;
                self.touches.insert(id, Touch { start: (x, y), now: (x, y), stick });
            }
            TouchPhase::Moved => {
                if let Some(t) = self.touches.get_mut(&id) {
                    t.now = (x, y);
                }
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.touches.remove(&id);
            }
        }
    }

    /// The mouse moved to `x`,`y` pixels.
    pub fn mouse_moved(&mut self, x: f32, y: f32) {
        self.pointers.moved(0, PointerKind::Mouse, [x, y]);
    }

    /// The left mouse button went down or up at `x`,`y`.
    pub fn mouse_button(&mut self, x: f32, y: f32, down: bool) {
        self.pointers.pressed(0, PointerKind::Mouse, [x, y], down);
    }

    /// The wheel or trackpad scrolled by `dx`,`dy` pixels at `x`,`y`.
    pub fn wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32) {
        self.pointers.scrolled(0, PointerKind::Mouse, [x, y], [dx, dy]);
    }

    /// Two fingers slid on a trackpad by `dx`,`dy` pixels at `x`,`y` (same sign as
    /// [`InputState::wheel`]).
    pub fn pan(&mut self, x: f32, y: f32, dx: f32, dy: f32) {
        self.pointers.panned(0, PointerKind::Mouse, [x, y], [dx, dy]);
    }

    /// A trackpad pinch at `x`,`y`: `delta` is the change of scale (positive spreading).
    pub fn pinch(&mut self, x: f32, y: f32, delta: f32) {
        self.pointers.pinched(0, PointerKind::Mouse, [x, y], delta);
    }

    /// The input for the next fixed tick: [`InputState::current`] plus the pointers, each
    /// pointer edge delivered on exactly one tick. A key pressed and released since the last
    /// tick is held for this one.
    pub fn next_tick(&mut self) -> Input {
        let tapped = std::mem::take(&mut self.tapped);
        let mut input = if tapped.is_subset(&self.keys) {
            self.current()
        } else {
            let down = self.keys.clone();
            self.keys.extend(tapped);
            let input = self.current();
            self.keys = down;
            input
        };
        input.pointers = self.pointers.next_tick();
        input.screen = [self.screen.0, self.screen.1];
        input.text = std::mem::take(&mut self.typed);
        input.text_edits = std::mem::take(&mut self.edits);
        input.host = self.host;
        input
    }

    /// The held keys, axes and touch zones for this frame (no pointers; see
    /// [`InputState::next_tick`]).
    pub fn current(&self) -> Input {
        let mut input = Input::default();
        let k = |key| self.keys.contains(&key);
        let mut x = (k(Key::Right) as i32 - k(Key::Left) as i32) as f32;
        let mut y = (k(Key::Up) as i32 - k(Key::Down) as i32) as f32;
        let radius = (self.screen.0.min(self.screen.1) * 0.12).max(24.0);
        for t in self.touches.values() {
            if t.stick {
                x += ((t.now.0 - t.start.0) / radius).clamp(-1.0, 1.0);
                // Screen y grows downward; dragging up moves forward.
                y += ((t.start.1 - t.now.1) / radius).clamp(-1.0, 1.0);
            } else {
                input.held.insert("jump".into());
            }
        }
        input.axes.insert("move_x".into(), x.clamp(-1.0, 1.0));
        input.axes.insert("move_y".into(), y.clamp(-1.0, 1.0));
        for (key, action) in
            [(Key::Jump, "jump"), (Key::Interact, "interact"), (Key::Run, "run"), (Key::Confirm, "confirm")]
        {
            if k(key) {
                input.held.insert(action.into());
            }
        }
        for key in &self.keys {
            if let Key::Named(n) = key {
                input.held.insert((*n).into());
            }
        }
        for (key, action) in [
            (Key::Up, "ui_up"),
            (Key::Down, "ui_down"),
            (Key::Left, "ui_left"),
            (Key::Right, "ui_right"),
            (Key::Confirm, "ui_confirm"),
        ] {
            if k(key) {
                input.held.insert(action.into());
            }
        }
        input
    }
}

/// A mouse button other than the left one (which is pointer 0) as its held action:
/// `mouse_right`, `mouse_middle`, `mouse_back` or `mouse_forward`. The same names `velay play` uses.
#[cfg(not(target_os = "visionos"))]
pub fn mouse_action(button: winit::event::MouseButton) -> Option<&'static str> {
    match button {
        winit::event::MouseButton::Right => Some("mouse_right"),
        winit::event::MouseButton::Middle => Some("mouse_middle"),
        winit::event::MouseButton::Back => Some("mouse_back"),
        winit::event::MouseButton::Forward => Some("mouse_forward"),
        _ => None,
    }
}

/// Every key's own held action, so games can bind any key (`F` folds): `key_` and the key's
/// name in lower case.
#[cfg(not(target_os = "visionos"))]
pub fn key_name(code: winit::keyboard::KeyCode) -> Option<&'static str> {
    use winit::keyboard::KeyCode as K;
    const LETTERS: [&str; 26] = [
        "key_a", "key_b", "key_c", "key_d", "key_e", "key_f", "key_g", "key_h", "key_i", "key_j", "key_k", "key_l",
        "key_m", "key_n", "key_o", "key_p", "key_q", "key_r", "key_s", "key_t", "key_u", "key_v", "key_w", "key_x",
        "key_y", "key_z",
    ];
    const DIGITS: [&str; 10] =
        ["key_0", "key_1", "key_2", "key_3", "key_4", "key_5", "key_6", "key_7", "key_8", "key_9"];
    let letters = [
        K::KeyA,
        K::KeyB,
        K::KeyC,
        K::KeyD,
        K::KeyE,
        K::KeyF,
        K::KeyG,
        K::KeyH,
        K::KeyI,
        K::KeyJ,
        K::KeyK,
        K::KeyL,
        K::KeyM,
        K::KeyN,
        K::KeyO,
        K::KeyP,
        K::KeyQ,
        K::KeyR,
        K::KeyS,
        K::KeyT,
        K::KeyU,
        K::KeyV,
        K::KeyW,
        K::KeyX,
        K::KeyY,
        K::KeyZ,
    ];
    let digits =
        [K::Digit0, K::Digit1, K::Digit2, K::Digit3, K::Digit4, K::Digit5, K::Digit6, K::Digit7, K::Digit8, K::Digit9];
    if let Some(i) = letters.iter().position(|k| *k == code) {
        return Some(LETTERS[i]);
    }
    if let Some(i) = digits.iter().position(|k| *k == code) {
        return Some(DIGITS[i]);
    }
    Some(match code {
        K::Space => "key_space",
        K::Enter | K::NumpadEnter => "key_enter",
        K::Escape => "key_escape",
        K::Backspace => "key_backspace",
        K::Tab => "key_tab",
        K::ArrowUp => "key_up",
        K::ArrowDown => "key_down",
        K::ArrowLeft => "key_left",
        K::ArrowRight => "key_right",
        K::Minus | K::NumpadSubtract => "key_minus",
        K::Equal | K::NumpadAdd => "key_plus",
        K::Delete => "key_delete",
        // Modifiers are keys too (either side holds the plain name), as in the dev window.
        K::ShiftLeft | K::ShiftRight => "key_shift",
        K::ControlLeft | K::ControlRight => "key_ctrl",
        K::AltLeft | K::AltRight => "key_alt",
        K::SuperLeft | K::SuperRight => "key_cmd",
        K::Numpad0 => "key_kp_0",
        K::Numpad1 => "key_kp_1",
        K::Numpad2 => "key_kp_2",
        K::Numpad3 => "key_kp_3",
        K::Numpad4 => "key_kp_4",
        K::Numpad5 => "key_kp_5",
        K::Numpad6 => "key_kp_6",
        K::Numpad7 => "key_kp_7",
        K::Numpad8 => "key_kp_8",
        K::Numpad9 => "key_kp_9",
        K::Comma => "key_comma",
        K::Period => "key_period",
        K::Slash => "key_slash",
        K::Semicolon => "key_semicolon",
        K::Quote => "key_quote",
        K::Backquote => "key_backquote",
        K::Backslash => "key_backslash",
        K::BracketLeft => "key_bracket_left",
        K::BracketRight => "key_bracket_right",
        K::CapsLock => "key_caps_lock",
        K::Insert => "key_insert",
        K::Home => "key_home",
        K::End => "key_end",
        K::PageUp => "key_page_up",
        K::PageDown => "key_page_down",
        K::F1 => "key_f1",
        K::F2 => "key_f2",
        K::F3 => "key_f3",
        K::F4 => "key_f4",
        K::F5 => "key_f5",
        K::F6 => "key_f6",
        K::F7 => "key_f7",
        K::F8 => "key_f8",
        K::F9 => "key_f9",
        K::F10 => "key_f10",
        K::F11 => "key_f11",
        K::F12 => "key_f12",
        _ => return None,
    })
}

/// A key by its USB HID usage number (UIKit's `UIKey.keyCode`), as the player key and the name it
/// has in [`key_from_winit`] and [`key_name`], so a host view's keyboard is the desktop window's.
#[cfg(not(target_os = "visionos"))]
pub fn key_from_hid(usage: u32) -> Option<(Option<Key>, Option<&'static str>)> {
    use winit::keyboard::KeyCode as K;
    const LETTERS: [K; 26] = [
        K::KeyA,
        K::KeyB,
        K::KeyC,
        K::KeyD,
        K::KeyE,
        K::KeyF,
        K::KeyG,
        K::KeyH,
        K::KeyI,
        K::KeyJ,
        K::KeyK,
        K::KeyL,
        K::KeyM,
        K::KeyN,
        K::KeyO,
        K::KeyP,
        K::KeyQ,
        K::KeyR,
        K::KeyS,
        K::KeyT,
        K::KeyU,
        K::KeyV,
        K::KeyW,
        K::KeyX,
        K::KeyY,
        K::KeyZ,
    ];
    const DIGITS: [K; 10] =
        [K::Digit1, K::Digit2, K::Digit3, K::Digit4, K::Digit5, K::Digit6, K::Digit7, K::Digit8, K::Digit9, K::Digit0];
    const PAD: [K; 10] = [
        K::Numpad1,
        K::Numpad2,
        K::Numpad3,
        K::Numpad4,
        K::Numpad5,
        K::Numpad6,
        K::Numpad7,
        K::Numpad8,
        K::Numpad9,
        K::Numpad0,
    ];
    let code = match usage {
        4..=29 => LETTERS[usage as usize - 4],
        30..=39 => DIGITS[usage as usize - 30],
        40 => K::Enter,
        41 => K::Escape,
        42 => K::Backspace,
        43 => K::Tab,
        44 => K::Space,
        45 => K::Minus,
        46 => K::Equal,
        76 => K::Delete,
        47 => K::BracketLeft,
        48 => K::BracketRight,
        49 => K::Backslash,
        51 => K::Semicolon,
        52 => K::Quote,
        53 => K::Backquote,
        54 => K::Comma,
        55 => K::Period,
        56 => K::Slash,
        57 => K::CapsLock,
        58 => K::F1,
        59 => K::F2,
        60 => K::F3,
        61 => K::F4,
        62 => K::F5,
        63 => K::F6,
        64 => K::F7,
        65 => K::F8,
        66 => K::F9,
        67 => K::F10,
        68 => K::F11,
        69 => K::F12,
        73 => K::Insert,
        74 => K::Home,
        75 => K::PageUp,
        77 => K::End,
        78 => K::PageDown,
        79 => K::ArrowRight,
        80 => K::ArrowLeft,
        81 => K::ArrowDown,
        82 => K::ArrowUp,
        86 => K::NumpadSubtract,
        87 => K::NumpadAdd,
        88 => K::NumpadEnter,
        89..=98 => PAD[usage as usize - 89],
        224 | 228 => K::ControlLeft,
        225 | 229 => K::ShiftLeft,
        226 | 230 => K::AltLeft,
        227 | 231 => K::SuperLeft,
        _ => return None,
    };
    Some((key_from_winit(code), key_name(code)))
}

/// Maps a winit key code to a player key.
#[cfg(not(target_os = "visionos"))]
pub fn key_from_winit(code: winit::keyboard::KeyCode) -> Option<Key> {
    use winit::keyboard::KeyCode as K;
    Some(match code {
        K::KeyW | K::ArrowUp => Key::Up,
        K::KeyS | K::ArrowDown => Key::Down,
        K::KeyA | K::ArrowLeft => Key::Left,
        K::KeyD | K::ArrowRight => Key::Right,
        K::Space => Key::Jump,
        K::KeyE => Key::Interact,
        K::ShiftLeft | K::ShiftRight => Key::Run,
        K::Enter => Key::Confirm,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_matches_velay_play() {
        let mut s = InputState::default();
        s.key(Key::Up, true);
        s.key(Key::Left, true);
        s.key(Key::Jump, true);
        let i = s.current();
        assert_eq!((i.axis("move_x"), i.axis("move_y")), (-1.0, 1.0));
        assert!(i.held("jump"));
        s.key(Key::Jump, false);
        assert!(!s.current().held("jump"));
    }

    /// `velay_sim`'s `Controls` tells which actions the keys account for by its own table of these
    /// bindings: with nothing changed, every key and touch must come out of it as it went in.
    #[cfg(not(target_os = "visionos"))]
    #[test]
    fn unchanged_controls_change_nothing() {
        use winit::keyboard::KeyCode as K;
        const KEYS: [K; 13] = [
            K::KeyW,
            K::KeyA,
            K::KeyS,
            K::KeyD,
            K::ArrowUp,
            K::ArrowDown,
            K::ArrowLeft,
            K::ArrowRight,
            K::Space,
            K::KeyE,
            K::ShiftRight,
            K::Enter,
            K::KeyF,
        ];
        let named = |name: &str| velay_sim::ControlAction { name: name.into(), ..Default::default() };
        let mut all = velay_sim::Controls::default();
        all.actions = all.actions();
        all.actions.extend(["confirm", "ui_up", "ui_down", "ui_left", "ui_right", "ui_confirm"].map(named));
        for touching in [false, true] {
            for (i, a) in KEYS.iter().enumerate() {
                for b in &KEYS[i..] {
                    let mut s = InputState::new(1000.0, 500.0);
                    if touching {
                        s.touch(TouchPhase::Began, 1, 100.0, 300.0);
                        s.touch(TouchPhase::Moved, 1, 124.0, 300.0);
                    }
                    for code in [*a, *b] {
                        if let Some(k) = key_from_winit(code) {
                            s.key(k, true);
                        }
                        s.key(Key::Named(key_name(code).unwrap()), true);
                    }
                    let input = s.next_tick();
                    let mut mapped = input.clone();
                    all.map(&mut mapped);
                    assert_eq!(mapped.held, input.held, "{a:?} and {b:?}");
                    for (axis, v) in &input.axes {
                        assert!((mapped.axis(axis) - v).abs() < 1e-6, "{axis} with {a:?} and {b:?}");
                    }
                }
            }
        }
    }

    /// The right and middle buttons are held actions; the left one is the pointer, not an action.
    #[cfg(not(target_os = "visionos"))]
    #[test]
    fn other_mouse_buttons_are_held_actions() {
        use winit::event::MouseButton;
        assert_eq!(mouse_action(MouseButton::Left), None);
        let mut s = InputState::default();
        let right = mouse_action(MouseButton::Right).unwrap();
        s.key(Key::Named(right), true);
        assert!(s.current().held("mouse_right"));
        assert!(!s.current().held("mouse_middle"));
        s.key(Key::Named(right), false);
        assert!(!s.current().held("mouse_right"));
        // A click that starts and ends between two ticks still reaches one tick, and only one.
        s.next_tick();
        s.key(Key::Named(right), true);
        s.key(Key::Named(right), false);
        assert!(s.next_tick().held("mouse_right"));
        assert!(!s.next_tick().held("mouse_right"));
        assert_eq!(mouse_action(MouseButton::Middle), Some("mouse_middle"));
        assert_eq!(mouse_action(MouseButton::Back), Some("mouse_back"));
    }

    #[cfg(not(target_os = "visionos"))]
    #[test]
    fn a_host_views_keyboard_is_the_desktops() {
        assert_eq!(key_from_hid(4), Some((Some(Key::Left), Some("key_a"))));
        assert_eq!(key_from_hid(29), Some((None, Some("key_z"))));
        assert_eq!(key_from_hid(39), Some((None, Some("key_0"))));
        assert_eq!(key_from_hid(40), Some((Some(Key::Confirm), Some("key_enter"))));
        assert_eq!(key_from_hid(79), Some((Some(Key::Right), Some("key_right"))));
        assert_eq!(key_from_hid(82), Some((Some(Key::Up), Some("key_up"))));
        assert_eq!(key_from_hid(98), Some((None, Some("key_kp_0"))));
        assert_eq!(key_from_hid(54), Some((None, Some("key_comma"))));
        assert_eq!(key_from_hid(58), Some((None, Some("key_f1"))));
        assert_eq!(key_from_hid(69), Some((None, Some("key_f12"))));
        assert_eq!(key_from_hid(0), None);
    }

    #[test]
    fn a_trackpad_and_the_hosts_facts_reach_the_tick() {
        let mut s = InputState::new(1000.0, 500.0);
        s.host = velay_core::HostState {
            fullscreen: true,
            utc_offset_minutes: 120,
            unix_seconds: 1_800_000_000,
            safe_area: [141, 0, 102, 0],
            screen_points: [0; 2],
            text_percent: 130,
            fold: [0; 4],
            reduce_motion: false,
            screen_reader: false,
            frame_ms: 17,
            frames_late: 0,
            backgrounded: false,
            unfocused: false,
            development: false,
            max_fps: 30,
            language: velay_core::LanguageTag::new("fr-CA"),
        };
        s.mouse_moved(10.0, 20.0);
        s.wheel(10.0, 20.0, 0.0, 40.0);
        s.pan(10.0, 20.0, 3.0, -5.0);
        s.pinch(10.0, 20.0, 0.25);
        let i = s.next_tick();
        let p = i.pointer(0).unwrap();
        assert_eq!((p.scroll, p.pan, p.pinch), ([0.0, 40.0], [3.0, -5.0], 0.25));
        assert_eq!(
            i.host,
            velay_core::HostState {
                fullscreen: true,
                utc_offset_minutes: 120,
                unix_seconds: 1_800_000_000,
                safe_area: [141, 0, 102, 0],
                screen_points: [0; 2],
                text_percent: 130,
                fold: [0; 4],
                reduce_motion: false,
                screen_reader: false,
                frame_ms: 17,
                frames_late: 0,
                backgrounded: false,
                unfocused: false,
                development: false,
                max_fps: 30,
                language: velay_core::LanguageTag::new("fr-CA"),
            }
        );
        // The gestures are taken once; the host's facts stay.
        let i = s.next_tick();
        assert_eq!((i.pointer(0).unwrap().pan, i.pointer(0).unwrap().pinch), ([0.0, 0.0], 0.0));
        assert!(i.host.fullscreen);
    }

    #[test]
    fn another_display_starts_the_measuring_again() {
        let mut s = InputState::new(1000.0, 500.0);
        s.set_max_fps(30.0);
        s.host.frame_ms = 33;
        s.set_max_fps(30.0);
        assert_eq!((s.host.max_fps, s.host.frame_ms), (30, 33), "the same display");
        s.set_max_fps(120.0);
        assert_eq!((s.host.max_fps, s.host.frame_ms), (120, 0), "33 ms was the old one's pace");
    }

    #[test]
    fn touch_stick_and_jump_zone() {
        let mut s = InputState::new(1000.0, 500.0);
        s.touch(TouchPhase::Began, 1, 100.0, 300.0);
        s.touch(TouchPhase::Moved, 1, 160.0, 240.0);
        s.touch(TouchPhase::Began, 2, 900.0, 300.0);
        let i = s.current();
        assert_eq!(i.axis("move_x"), 1.0);
        assert_eq!(i.axis("move_y"), 1.0);
        assert!(i.held("jump"));
        s.touch(TouchPhase::Ended, 1, 0.0, 0.0);
        s.touch(TouchPhase::Ended, 2, 0.0, 0.0);
        assert_eq!(s.current().axis("move_x"), 0.0);
    }
}
