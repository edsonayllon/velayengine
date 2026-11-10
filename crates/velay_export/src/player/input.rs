//! Devices → [`Input`]: the same `move_x`/`move_y` axes and `jump`/`interact`/`run`/`confirm`
//! actions on every platform, so game logic never asks which device it's on.
//!
//! - Keyboard: WASD/arrows move, Space jumps, E interacts, Shift runs, Enter confirms
//!   (identical to `velay play`).
//! - Touch: a virtual stick on the left half of the screen (drag from where the finger lands),
//!   tap or hold on the right half to jump. Every touch is also a pointer, so games pick and
//!   press UI with it.
//! - Mouse: a pointer (left button presses, the wheel scrolls).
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
    keys: BTreeSet<Key>,
    touches: BTreeMap<u64, Touch>,
    /// Touches and the mouse as pointers, edges queued per tick.
    pub pointers: PointerQueue,
    /// Screen size in pixels (touch zones and stick radius scale with it).
    pub screen: (f32, f32),
}

impl InputState {
    /// No keys or touches, on a `width`×`height` pixel screen.
    pub fn new(width: f32, height: f32) -> InputState {
        InputState { screen: (width, height), ..Default::default() }
    }

    /// A key went down (`true`) or up.
    pub fn key(&mut self, key: Key, down: bool) {
        if down {
            self.keys.insert(key);
        } else {
            self.keys.remove(&key);
        }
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

    /// The input for the next fixed tick: [`InputState::current`] plus the pointers, each
    /// pointer edge delivered on exactly one tick.
    pub fn next_tick(&mut self) -> Input {
        let mut input = self.current();
        input.pointers = self.pointers.next_tick();
        input.screen = [self.screen.0, self.screen.1];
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
