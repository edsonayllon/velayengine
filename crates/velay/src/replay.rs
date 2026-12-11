//! `velay replay`: plays a recorded trace of raw mouse and keyboard events through a fresh play
//! session, a fixed tick at a time, and saves frames along the way.
//!
//! It is the play window without the window: each event goes through the same key and pointer
//! handling `velay play` gives a person's (`held_input`, `PointerQueue`), so the game sees what
//! it would have seen, but every event lands on an exact tick and nothing depends on how fast
//! the machine draws. Use it to show a game being played where there is no GPU or screen to
//! play it on (a CI box, a benchmark's sandbox), and to turn a demo script into pictures.
//!
//! A trace is JSON:
//!
//! ```json
//! {"scenario": "boss_fight", "duration_frames": 360, "events": [
//!   {"frame": 30, "type": "mouse_click", "button": "left", "x": 300, "y": 360},
//!   {"frame": 90, "type": "key_press", "keycode": "SPACE"},
//!   {"frame": 120, "type": "key_down", "keycode": "RIGHT"},
//!   {"frame": 180, "type": "key_up", "keycode": "RIGHT"}]}
//! ```
//!
//! Frames count at the trace's rate (`--fps`, 30 by default); positions are pixels on the
//! `--width` x `--height` screen (1280x720). Event types: `mouse_move {x, y}`, `mouse_down` /
//! `mouse_up` / `mouse_click {button: left|right|middle, x, y}`, `key_down` / `key_up` /
//! `key_press {keycode}` and `wait`. Keycodes: `A`-`Z`, `0`-`9`, `ESCAPE`, `ENTER`, `SPACE`,
//! `TAB`, `BACKSPACE`, `DELETE`, `SHIFT`, `CTRL`, `ALT`, `UP`, `DOWN`, `LEFT`, `RIGHT`. A click
//! or key press is down and up at once: the game holds it for one tick, as it does a quick tap
//! in the window.

use std::collections::BTreeSet;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use velay_core::{Input, PointerKind, PointerQueue};
use winit::keyboard::KeyCode;

/// A recorded play: where to start, how long it runs, and what the player did.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Trace {
    /// The starting state to ask the game for (`velay_core::Scenario`); a normal start without.
    #[serde(default)]
    pub scenario: Option<String>,
    /// How long the replay runs, in frames at the trace's rate.
    #[serde(default)]
    pub duration_frames: u64,
    #[serde(default)]
    pub events: Vec<Event>,
}

/// One thing the player did, on a frame.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Event {
    #[serde(default)]
    pub frame: u64,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub button: Option<String>,
    #[serde(default)]
    pub x: Option<f32>,
    #[serde(default)]
    pub y: Option<f32>,
    #[serde(default)]
    pub keycode: Option<String>,
}

/// The key a trace's keycode names.
fn key(code: &str) -> Result<KeyCode> {
    const LETTERS: [KeyCode; 26] = [
        KeyCode::KeyA,
        KeyCode::KeyB,
        KeyCode::KeyC,
        KeyCode::KeyD,
        KeyCode::KeyE,
        KeyCode::KeyF,
        KeyCode::KeyG,
        KeyCode::KeyH,
        KeyCode::KeyI,
        KeyCode::KeyJ,
        KeyCode::KeyK,
        KeyCode::KeyL,
        KeyCode::KeyM,
        KeyCode::KeyN,
        KeyCode::KeyO,
        KeyCode::KeyP,
        KeyCode::KeyQ,
        KeyCode::KeyR,
        KeyCode::KeyS,
        KeyCode::KeyT,
        KeyCode::KeyU,
        KeyCode::KeyV,
        KeyCode::KeyW,
        KeyCode::KeyX,
        KeyCode::KeyY,
        KeyCode::KeyZ,
    ];
    const DIGITS: [KeyCode; 10] = [
        KeyCode::Digit0,
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    let upper = code.to_ascii_uppercase();
    if let [c] = upper.as_bytes() {
        if c.is_ascii_uppercase() {
            return Ok(LETTERS[(c - b'A') as usize]);
        }
        if c.is_ascii_digit() {
            return Ok(DIGITS[(c - b'0') as usize]);
        }
    }
    Ok(match upper.as_str() {
        "ESCAPE" => KeyCode::Escape,
        "ENTER" => KeyCode::Enter,
        "SPACE" => KeyCode::Space,
        "TAB" => KeyCode::Tab,
        "BACKSPACE" => KeyCode::Backspace,
        "DELETE" => KeyCode::Delete,
        "SHIFT" => KeyCode::ShiftLeft,
        "CTRL" => KeyCode::ControlLeft,
        "ALT" => KeyCode::AltLeft,
        "UP" => KeyCode::ArrowUp,
        "DOWN" => KeyCode::ArrowDown,
        "LEFT" => KeyCode::ArrowLeft,
        "RIGHT" => KeyCode::ArrowRight,
        _ => bail!(
            "unknown keycode {code:?} (use A-Z, 0-9, ESCAPE, ENTER, SPACE, TAB, BACKSPACE, DELETE, SHIFT, CTRL, ALT, UP, DOWN, LEFT or RIGHT)"
        ),
    })
}

/// The text a key types, as a keyboard would send it to a text field.
fn typed(code: KeyCode, shift: bool) -> Option<char> {
    let name = format!("{code:?}");
    if let Some(c) = name.strip_prefix("Key").and_then(|s| s.chars().next()) {
        return Some(if shift { c } else { c.to_ascii_lowercase() });
    }
    if let Some(c) = name.strip_prefix("Digit").and_then(|s| s.chars().next()) {
        return Some(c);
    }
    (code == KeyCode::Space).then_some(' ')
}

/// The input of every tick of a replay of `trace`: `fps` is the rate its frames count at, `hz`
/// the game's tick rate, `screen` the size its positions are measured on. An event on frame `f`
/// lands on tick `f * hz / fps`.
pub fn inputs(trace: &Trace, fps: f32, hz: f32, screen: [f32; 2]) -> Result<Vec<Input>> {
    let per_frame = (hz / fps.max(1.0)) as f64;
    let tick_of = |frame: u64| (frame as f64 * per_frame).round() as u64;
    let ticks = tick_of(trace.duration_frames).max(1);
    let mut events: Vec<&Event> = trace.events.iter().collect();
    events.sort_by_key(|e| e.frame); // stable: events of one frame keep their order
    let mut next = 0;
    let mut keys: BTreeSet<KeyCode> = BTreeSet::new();
    let mut buttons: BTreeSet<&'static str> = BTreeSet::new();
    let mut tapped = (BTreeSet::new(), BTreeSet::new());
    let mut pointers = PointerQueue::default();
    let mut cursor = [0.0f32; 2];
    let mut out = Vec::with_capacity(ticks as usize);
    for tick in 0..ticks {
        let mut text = String::new();
        while let Some(e) = events.get(next).filter(|e| tick_of(e.frame) <= tick) {
            next += 1;
            if let (Some(x), Some(y)) = (e.x, e.y) {
                cursor = [x, y];
                pointers.moved(0, PointerKind::Mouse, cursor);
            }
            let other = |e: &Event| -> Result<Option<&'static str>> {
                Ok(match e.button.as_deref().unwrap_or("left") {
                    "left" => None,
                    "right" => Some("mouse_right"),
                    "middle" => Some("mouse_middle"),
                    b => bail!("unknown mouse button {b:?} on frame {} (use left, right or middle)", e.frame),
                })
            };
            let code = |e: &Event| -> Result<KeyCode> {
                key(e.keycode.as_deref().with_context(|| format!("{} on frame {} needs a keycode", e.kind, e.frame))?)
            };
            match e.kind.as_str() {
                "wait" | "mouse_move" => {}
                "mouse_down" | "mouse_up" | "mouse_click" => {
                    let (down, up) = (e.kind != "mouse_up", e.kind != "mouse_down");
                    match other(e)? {
                        // The left button is the pointer: its edges queue, one to a tick.
                        None => {
                            if down {
                                pointers.pressed(0, PointerKind::Mouse, cursor, true);
                            }
                            if up {
                                pointers.pressed(0, PointerKind::Mouse, cursor, false);
                            }
                        }
                        Some(name) => {
                            if down {
                                buttons.insert(name);
                                tapped.1.insert(name);
                            }
                            if up {
                                buttons.remove(name);
                            }
                        }
                    }
                }
                "key_down" | "key_up" | "key_press" => {
                    let k = code(e)?;
                    if e.kind != "key_up" {
                        keys.insert(k);
                        tapped.0.insert(k);
                        let shift = keys.contains(&KeyCode::ShiftLeft);
                        text.extend(typed(k, shift));
                    }
                    if e.kind != "key_down" {
                        keys.remove(&k);
                    }
                }
                kind => bail!(
                    "unknown event type {kind:?} on frame {} (use mouse_move, mouse_down, mouse_up, mouse_click, key_down, key_up, key_press or wait)",
                    e.frame
                ),
            }
        }
        let mut input = crate::window::held_input(&keys, &buttons, &mut tapped);
        input.pointers = pointers.next_tick();
        input.screen = screen;
        input.text = text;
        out.push(input);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::PointerPhase;

    fn trace(json: serde_json::Value) -> Trace {
        serde_json::from_value(json).unwrap()
    }

    /// At 30 frames and 60 ticks a second an event on frame f lands on tick 2f. A click is the
    /// pointer down on that tick and up on the next, where it was clicked; a key press is held
    /// for exactly one tick; a held key stays until it is let go.
    #[test]
    fn events_land_on_their_ticks() {
        let t = trace(serde_json::json!({"duration_frames": 10, "events": [
            {"frame": 1, "type": "mouse_click", "button": "left", "x": 300, "y": 200},
            {"frame": 2, "type": "key_press", "keycode": "SPACE"},
            {"frame": 3, "type": "key_down", "keycode": "RIGHT"},
            {"frame": 5, "type": "key_up", "keycode": "RIGHT"},
            {"frame": 6, "type": "mouse_click", "button": "right", "x": 10, "y": 20},
            {"frame": 7, "type": "wait"}
        ]}));
        let ins = inputs(&t, 30.0, 60.0, [1280.0, 720.0]).unwrap();
        assert_eq!(ins.len(), 20);
        assert!(ins[0].pointers.is_empty() && ins[0].screen == [1280.0, 720.0]);
        let phase = |i: usize| ins[i].pointers.first().map(|p| (p.phase, p.pos));
        assert_eq!(phase(2), Some((PointerPhase::Down, [300.0, 200.0])));
        assert_eq!(phase(3), Some((PointerPhase::Up, [300.0, 200.0])));
        let held = |i: usize, a: &str| ins[i].held(a);
        assert!(!held(3, "key_space") && held(4, "key_space") && held(4, "jump") && !held(5, "key_space"));
        assert_eq!(ins[4].text, " ");
        assert!(!held(5, "key_right") && (6..10).all(|i| held(i, "key_right")) && !held(10, "key_right"));
        assert_eq!((ins[6].axis("move_x"), ins[10].axis("move_x")), (1.0, 0.0));
        assert!(!held(11, "mouse_right") && held(12, "mouse_right") && !held(13, "mouse_right"));
        assert_eq!(ins[12].pointers[0].pos, [10.0, 20.0], "the pointer went to the right click");
    }

    /// A drag is down, moves and up; typing follows Shift; mistakes name the frame.
    #[test]
    fn drags_text_and_mistakes() {
        let t = trace(serde_json::json!({"duration_frames": 6, "events": [
            {"frame": 0, "type": "mouse_down", "button": "left", "x": 100, "y": 100},
            {"frame": 1, "type": "mouse_move", "x": 150, "y": 100},
            {"frame": 2, "type": "mouse_up", "button": "left", "x": 200, "y": 100},
            {"frame": 3, "type": "key_down", "keycode": "SHIFT"},
            {"frame": 3, "type": "key_press", "keycode": "a"},
            {"frame": 4, "type": "key_up", "keycode": "SHIFT"},
            {"frame": 4, "type": "key_press", "keycode": "7"}
        ]}));
        let ins = inputs(&t, 30.0, 60.0, [1280.0, 720.0]).unwrap();
        let p = |i: usize| (ins[i].pointers[0].phase, ins[i].pointers[0].pos[0]);
        assert_eq!(
            [p(0), p(1), p(2), p(4)],
            [
                (PointerPhase::Down, 100.0),
                (PointerPhase::Held, 100.0),
                (PointerPhase::Held, 150.0),
                (PointerPhase::Up, 200.0)
            ]
        );
        assert_eq!((ins[6].text.as_str(), ins[8].text.as_str()), ("A", "7"));
        assert!(ins[6].held("key_a") && ins[6].held("key_shift") && !ins[7].held("key_a"));

        let bad = |e: serde_json::Value| {
            let t = trace(serde_json::json!({"duration_frames": 9, "events": [e]}));
            format!("{:#}", inputs(&t, 30.0, 60.0, [1280.0, 720.0]).unwrap_err())
        };
        assert!(
            bad(serde_json::json!({"frame": 4, "type": "key_press", "keycode": "F13"}))
                .contains("unknown keycode \"F13\"")
        );
        assert!(bad(serde_json::json!({"frame": 4, "type": "key_press"})).contains("frame 4 needs a keycode"));
        assert!(
            bad(serde_json::json!({"frame": 4, "type": "swipe"})).contains("unknown event type \"swipe\" on frame 4")
        );
    }
}
