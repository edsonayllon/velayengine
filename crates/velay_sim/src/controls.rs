//! Control remapping: which key, button or stick does each of a game's actions, and letting the
//! player change it.
//!
//! A host (the play window, an exported player, a headset) gives a tick's [`Input`] twice over:
//! what is physically held (`key_e`, `pad_a`, the axis `pad_left_x`, `xr_hands`), and the
//! engine's own actions already read from it (`interact`, `jump`, `move_x`). A [`Controls`]
//! component takes over the second half: at the start of each tick `controls.map` works the
//! actions it lists out again from the player's bindings, so every system that asks for `jump`
//! hears the key the player chose. What no device explains (the touch stick, a playtest that
//! holds `jump` itself) passes through as it came. A world without a `Controls` is untouched.
//!
//! The device's own input is put back at the end of the tick (`controls.restore`), so stepping
//! several ticks on one input maps each of them afresh, and recordings hold what the device said.
//!
//! **Bindings** are names of what can be pressed ([`is_source`]): every `key_*`; `mouse_left`,
//! `mouse_right`, `mouse_middle`, `mouse_back`, `mouse_forward`, `mouse_wheel_up`,
//! `mouse_wheel_down`; the pad's `pad_a`, `pad_lb`... with the triggers `pad_lt`, `pad_rt` and
//! each stick's directions `pad_left_x+` (right), `pad_left_y-` (up); and a Touch controller's
//! `xr_right_primary`, `xr_right_secondary`, `xr_left_trigger`, `xr_left_grip`, `xr_left_menu`,
//! `xr_left_stick`, `xr_left_stick_x+`, `xr_left_stick_y+` (forward).
//!
//! **Actions** are names in `Input::held`, or half of an axis in `Input::axes`: `move_x-` is
//! moving left, so each direction is bound on its own.
//!
//! A screen for the player is one component ([`ControlsMenu`]), or the game's own buttons with
//! the `UiButton` actions `rebind:jump`, `rebind:jump:pad`, `rebind_clear:jump:pad`,
//! `rebind_reset:jump` and `rebind_reset`, and [`ControlLabel`]s that show what is bound. The
//! player's changes are kept in the world's `LocalSave`.

mod menu;

pub use menu::{ControlLabel, ControlsMenu, ControlsRow, control_labels, controls_menus};

use crate::events::{Events, emit};
use crate::pointer::{PointerTarget, Pointers};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use velay_core::{Component, EntityId, Input, LocalSave, PointerKind, PointerPhase, Time, World};

/// A button bound to an action holds it from here (triggers and sticks report 0..1).
const PRESSED: f32 = 0.5;
/// A device moved at least this much may be why the host reported an action.
const TOUCHED: f32 = 0.1;

/// The player's controls: the game's actions, what each is bound to, and the player's changes.
/// Put it on one entity, with a `LocalSave` in the world to keep the changes between runs.
/// `Controls {}` covers the engine's own actions (moving, `jump`, `interact`, `run`); list
/// `actions` to add the game's. Actions that aren't listed keep the engine's fixed keys.
///
/// Events: `rebind_listening {action}` as it starts waiting for a press; `rebound {action,
/// binding, label, swapped_with, saved}` when the player has chosen; `rebind_cancelled {action}`;
/// `rebind_failed {reason}`; `controls_reset {action}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Controls {
    /// What the player can do, in the order a settings screen lists it. Empty (the default) is
    /// the engine's own actions.
    pub actions: Vec<ControlAction>,
    /// The player's changes, by action: everything it is bound to instead of its `bind`. An
    /// empty list is an action bound to nothing.
    pub custom: BTreeMap<String, Vec<String>>,
    /// What the player can't bind (`["key_escape"]`): pressing one of these is ignored while
    /// waiting for a press.
    pub reserved: Vec<String>,
    /// How long it waits for a press before it gives up, in seconds.
    pub wait_seconds: f32,
    /// The key in `LocalSave.values` the changes are kept under. Empty keeps them for this run
    /// only.
    pub save_key: String,
    /// The changes kept in the save have been read (written by the sim).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub loaded: bool,
    /// What the player used last: `keys` (keyboard and mouse), `pad` or `xr` (written by the
    /// sim). A [`ControlLabel`] with no device of its own shows this one's binding.
    pub device: ControlDevice,
    /// The pad in use, for its buttons' names: `xbox`, `playstation`, `nintendo`, `steamdeck`,
    /// or empty when it doesn't say (written by the sim).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub pad_family: String,
    /// The action waiting for the player to press something ([`Controls::listen`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listening: Option<Listening>,
    /// What was held as the wait ended: the game hears nothing until it is let go, so the key
    /// just chosen doesn't also press a button (written by the sim).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub settling: Vec<String>,
}
impl Component for Controls {
    const NAME: &'static str = "Controls";
}

impl Default for Controls {
    fn default() -> Self {
        Controls {
            actions: Vec::new(),
            custom: BTreeMap::new(),
            reserved: Vec::new(),
            wait_seconds: 10.0,
            save_key: "controls".into(),
            loaded: false,
            device: ControlDevice::Keys,
            pad_family: String::new(),
            listening: None,
            settling: Vec::new(),
        }
    }
}

/// One thing the player can do, and what does it until they change it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ControlAction {
    /// The name the game reads: `dash` is held in `Input.held`; `move_x-` is the negative half
    /// of the axis `move_x` in `Input.axes`.
    pub name: String,
    /// What the player reads. Empty uses the engine's label, or the name.
    pub label: String,
    /// What it is bound to, on every device: `["key_f", "pad_b"]`. Empty uses the engine's own
    /// binding for its own actions.
    pub bind: Vec<String>,
    /// Actions in one group can't share a binding: giving one what another has swaps them.
    /// Different groups can (driving and walking, a menu and the game).
    pub group: String,
}

/// A kind of device the player holds. Touch has no bindings: its controls are on the screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ControlDevice {
    /// Keyboard and mouse.
    #[default]
    Keys,
    /// A gamepad.
    Pad,
    /// A headset's controllers.
    Xr,
}

impl ControlDevice {
    fn parse(s: &str) -> Option<ControlDevice> {
        match s {
            "keys" => Some(ControlDevice::Keys),
            "pad" => Some(ControlDevice::Pad),
            "xr" => Some(ControlDevice::Xr),
            _ => None,
        }
    }
}

/// An action waiting for the player to press what should do it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Listening {
    pub action: String,
    /// Only this device's presses count; none takes any.
    pub device: Option<ControlDevice>,
    /// Which of the action's bindings on that device to replace, from 0 (past the last adds one).
    pub slot: usize,
    /// Seconds waited so far (written by the sim).
    pub waited: f32,
    /// What was held on the last tick, so only a new press counts; none until the first tick
    /// (written by the sim).
    pub held: Option<Vec<String>>,
}

/// What [`Controls::bind`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bound {
    /// The action that had the binding, and has the old one in exchange (or lost it, when there
    /// was no old one to give).
    pub swapped_with: Option<String>,
}

/// An engine action: name, label, the hosts' own bindings for it, and whether `Controls {}`
/// lists it. The hosts are `velay_export`'s `player/input.rs`, `velay`'s `window.rs` and `pad.rs`,
/// and `velay_xr`'s `controls.rs`: [`Controls::map`] tells a device's action from any other by
/// this table, so the two must agree.
struct Standard {
    name: &'static str,
    label: &'static str,
    bind: &'static [&'static str],
    listed: bool,
}

const fn standard(name: &'static str, label: &'static str, bind: &'static [&'static str], listed: bool) -> Standard {
    Standard { name, label, bind, listed }
}

const STANDARD: &[Standard] = &[
    standard("move_y+", "Move forward", &["key_w", "key_up", "pad_left_y-", "pad_dpad_up", "xr_left_stick_y+"], true),
    standard("move_y-", "Move back", &["key_s", "key_down", "pad_left_y+", "pad_dpad_down", "xr_left_stick_y-"], true),
    standard("move_x-", "Move left", &["key_a", "key_left", "pad_left_x-", "pad_dpad_left", "xr_left_stick_x-"], true),
    standard(
        "move_x+",
        "Move right",
        &["key_d", "key_right", "pad_left_x+", "pad_dpad_right", "xr_left_stick_x+"],
        true,
    ),
    standard("jump", "Jump", &["key_space", "pad_a", "xr_right_primary"], true),
    standard("interact", "Interact", &["key_e", "pad_x", "xr_right_trigger"], true),
    standard("run", "Run", &["key_shift", "pad_ls", "xr_left_grip"], true),
    standard("confirm", "Confirm", &["key_enter", "pad_a", "xr_right_secondary"], false),
    standard("ui_up", "Menu up", &["key_w", "key_up", "pad_dpad_up", "pad_left_y-"], false),
    standard("ui_down", "Menu down", &["key_s", "key_down", "pad_dpad_down", "pad_left_y+"], false),
    standard("ui_left", "Menu left", &["key_a", "key_left", "pad_dpad_left", "pad_left_x-"], false),
    standard("ui_right", "Menu right", &["key_d", "key_right", "pad_dpad_right", "pad_left_x+"], false),
    standard("ui_confirm", "Select", &["key_enter", "pad_a"], false),
];

fn standard_of(name: &str) -> Option<&'static Standard> {
    STANDARD.iter().find(|s| s.name == name)
}

/// The axis an action is half of, and which half: `move_x-` is `("move_x", -1.0)`.
fn half(name: &str) -> Option<(&str, f32)> {
    name.strip_suffix('+').map(|n| (n, 1.0)).or_else(|| name.strip_suffix('-').map(|n| (n, -1.0)))
}

/// Which device a binding is on; none when it isn't the name of anything that can be pressed.
pub fn device_of(source: &str) -> Option<ControlDevice> {
    let (prefix, rest) = source.split_once('_')?;
    if rest.is_empty() {
        return None;
    }
    match prefix {
        "key" => Some(ControlDevice::Keys),
        "mouse" => matches!(rest, "left" | "right" | "middle" | "back" | "forward" | "wheel_up" | "wheel_down")
            .then_some(ControlDevice::Keys),
        "pad" => {
            let known = PAD_NAMES.iter().any(|(n, _)| *n == source) || STICKS.iter().any(|(n, _)| *n == source);
            known.then_some(ControlDevice::Pad)
        }
        "xr" => {
            let part = rest.strip_prefix("left_").or_else(|| rest.strip_prefix("right_"))?;
            XR_PARTS.iter().any(|(n, _)| *n == part).then_some(ControlDevice::Xr)
        }
        _ => None,
    }
}

/// Whether `source` names something that can be bound (see the module's list).
pub fn is_source(source: &str) -> bool {
    device_of(source).is_some()
}

/// The pad's buttons, as an Xbox pad names them.
const PAD_NAMES: &[(&str, &str)] = &[
    ("pad_a", "A"),
    ("pad_b", "B"),
    ("pad_x", "X"),
    ("pad_y", "Y"),
    ("pad_lb", "LB"),
    ("pad_rb", "RB"),
    ("pad_lt", "LT"),
    ("pad_rt", "RT"),
    ("pad_back", "View"),
    ("pad_start", "Menu"),
    ("pad_guide", "Guide"),
    ("pad_ls", "Left stick click"),
    ("pad_rs", "Right stick click"),
    ("pad_dpad_up", "D-pad up"),
    ("pad_dpad_down", "D-pad down"),
    ("pad_dpad_left", "D-pad left"),
    ("pad_dpad_right", "D-pad right"),
];

const STICKS: &[(&str, &str)] = &[
    ("pad_left_x-", "Left stick left"),
    ("pad_left_x+", "Left stick right"),
    ("pad_left_y-", "Left stick up"),
    ("pad_left_y+", "Left stick down"),
    ("pad_right_x-", "Right stick left"),
    ("pad_right_x+", "Right stick right"),
    ("pad_right_y-", "Right stick up"),
    ("pad_right_y+", "Right stick down"),
];

/// Each Touch controller's parts, after `xr_left_` or `xr_right_`.
const XR_PARTS: &[(&str, &str)] = &[
    ("trigger", "trigger"),
    ("grip", "grip"),
    ("primary", ""),
    ("secondary", ""),
    ("menu", "menu"),
    ("stick", "stick click"),
    ("stick_x-", "stick left"),
    ("stick_x+", "stick right"),
    ("stick_y+", "stick up"),
    ("stick_y-", "stick down"),
];

/// The name on what is pressed, as the player knows it: `key_space` is "Space", `pad_a` is "A",
/// or "Cross" on a PlayStation pad (`family` as in [`Controls::pad_family`]). Keys are named as
/// on a US keyboard, by where they are.
pub fn source_label(source: &str, family: &str) -> String {
    if let Some(key) = source.strip_prefix("key_") {
        let named = match key {
            "ctrl" => "Ctrl",
            "alt" => "Alt",
            "cmd" => "Cmd",
            "up" => "Up arrow",
            "down" => "Down arrow",
            "left" => "Left arrow",
            "right" => "Right arrow",
            "minus" => "-",
            "plus" => "=",
            "comma" => ",",
            "period" => ".",
            "slash" => "/",
            "semicolon" => ";",
            "quote" => "'",
            "backquote" => "`",
            "backslash" => "\\",
            "bracket_left" => "[",
            "bracket_right" => "]",
            "caps_lock" => "Caps Lock",
            "page_up" => "Page Up",
            "page_down" => "Page Down",
            _ => "",
        };
        if !named.is_empty() {
            return named.into();
        }
        if let Some(n) = key.strip_prefix("kp_") {
            return format!("Numpad {n}");
        }
        let mut c = key.chars();
        return c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default();
    }
    if let Some(m) = source.strip_prefix("mouse_") {
        return match m {
            "left" => "Left click",
            "right" => "Right click",
            "middle" => "Middle click",
            "back" => "Mouse back",
            "forward" => "Mouse forward",
            "wheel_up" => "Wheel up",
            "wheel_down" => "Wheel down",
            _ => m,
        }
        .into();
    }
    if let Some(rest) = source.strip_prefix("xr_") {
        let (side, part) = rest.split_once('_').unwrap_or((rest, ""));
        return match (side, part) {
            ("right", "primary") => "A".into(),
            ("right", "secondary") => "B".into(),
            ("left", "primary") => "X".into(),
            ("left", "secondary") => "Y".into(),
            _ => {
                let side = if side == "left" { "Left" } else { "Right" };
                let part = XR_PARTS.iter().find(|(n, _)| *n == part).map_or(part, |(_, l)| l);
                format!("{side} {part}")
            }
        };
    }
    // The other families' names, where they differ. `pad_a` is the bottom button on all of them.
    let own = match (family, source) {
        ("playstation", "pad_a") => "Cross",
        ("playstation", "pad_b") => "Circle",
        ("playstation", "pad_x") => "Square",
        ("playstation", "pad_y") => "Triangle",
        ("playstation", "pad_back") => "Create",
        ("playstation", "pad_start") => "Options",
        ("playstation", "pad_guide") => "PS",
        ("playstation", "pad_ls") => "L3",
        ("playstation", "pad_rs") => "R3",
        ("playstation" | "steamdeck", "pad_lb") => "L1",
        ("playstation" | "steamdeck", "pad_rb") => "R1",
        ("playstation" | "steamdeck", "pad_lt") => "L2",
        ("playstation" | "steamdeck", "pad_rt") => "R2",
        ("nintendo", "pad_a") => "B",
        ("nintendo", "pad_b") => "A",
        ("nintendo", "pad_x") => "Y",
        ("nintendo", "pad_y") => "X",
        ("nintendo", "pad_lb") => "L",
        ("nintendo", "pad_rb") => "R",
        ("nintendo", "pad_lt") => "ZL",
        ("nintendo", "pad_rt") => "ZR",
        ("nintendo", "pad_back") => "Minus",
        ("nintendo", "pad_start") => "Plus",
        ("nintendo", "pad_guide") => "Home",
        _ => "",
    };
    if !own.is_empty() {
        return own.into();
    }
    PAD_NAMES.iter().chain(STICKS).find(|(n, _)| *n == source).map_or(source, |(_, l)| l).into()
}

/// Everything pressed or pushed this tick that can be bound, and how far, 0..1.
pub fn sources(input: &Input) -> BTreeMap<String, f32> {
    let mut out = BTreeMap::new();
    let mut put = |name: String, v: f32| {
        if v > 0.0 {
            out.insert(name, v.min(1.0));
        }
    };
    for name in input.held.iter().filter(|n| is_source(n)) {
        put(name.clone(), 1.0);
    }
    for (axis, v) in input.axes.iter().filter(|(a, _)| a.starts_with("pad_")) {
        if is_source(axis) {
            put(axis.clone(), *v);
        } else {
            put(format!("{axis}+"), *v);
            put(format!("{axis}-"), -*v);
        }
    }
    for p in input.pointers.iter().filter(|p| p.kind == PointerKind::Mouse) {
        if p.pressed() {
            put("mouse_left".into(), 1.0);
        }
        // +y shows what is further down, which is the wheel turned down.
        if p.scroll[1] != 0.0 {
            put(if p.scroll[1] > 0.0 { "mouse_wheel_down" } else { "mouse_wheel_up" }.into(), 1.0);
        }
    }
    // A bare hand has no buttons: its pinch points and picks.
    for h in input.xr_hands.iter().filter(|h| !h.bare) {
        let side = if h.side == 0 { "left" } else { "right" };
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        for (part, v) in [
            ("trigger", h.select),
            ("grip", h.squeeze),
            ("primary", on(h.primary)),
            ("secondary", on(h.secondary)),
            ("menu", on(h.menu)),
            ("stick", on(h.stick_click)),
            ("stick_x+", h.stick[0]),
            ("stick_x-", -h.stick[0]),
            ("stick_y+", h.stick[1]),
            ("stick_y-", -h.stick[1]),
        ] {
            put(format!("xr_{side}_{part}"), v);
        }
    }
    out
}

impl Controls {
    /// The actions it covers: its own, or the engine's when it lists none.
    pub fn actions(&self) -> Vec<ControlAction> {
        if !self.actions.is_empty() {
            return self.actions.clone();
        }
        let own = |s: &Standard| ControlAction { name: s.name.into(), ..Default::default() };
        STANDARD.iter().filter(|s| s.listed).map(own).collect()
    }

    /// The action as the game listed it.
    fn own(&self, name: &str) -> Option<&ControlAction> {
        self.actions.iter().find(|a| a.name == name)
    }

    fn has(&self, name: &str) -> bool {
        if self.actions.is_empty() { standard_of(name).is_some_and(|s| s.listed) } else { self.own(name).is_some() }
    }

    /// What an action is called for the player.
    pub fn label(&self, action: &str) -> String {
        match self.own(action) {
            Some(a) if !a.label.is_empty() => a.label.clone(),
            _ => standard_of(action).map_or(action, |s| s.label).into(),
        }
    }

    /// What does `action` before the player changes anything.
    pub fn defaults(&self, action: &str) -> Vec<String> {
        match self.own(action) {
            Some(a) if !a.bind.is_empty() => a.bind.clone(),
            _ => standard_of(action).map_or(Vec::new(), |s| s.bind.iter().map(|b| b.to_string()).collect()),
        }
    }

    /// What does `action` now, on every device.
    pub fn bindings(&self, action: &str) -> Vec<String> {
        self.custom.get(action).cloned().unwrap_or_else(|| self.defaults(action))
    }

    /// What does `action` on one device.
    pub fn bindings_on(&self, action: &str, device: ControlDevice) -> Vec<String> {
        self.bindings(action).into_iter().filter(|b| device_of(b) == Some(device)).collect()
    }

    fn set(&mut self, action: &str, bindings: Vec<String>) {
        if bindings == self.defaults(action) {
            self.custom.remove(action);
        } else {
            self.custom.insert(action.into(), bindings);
        }
    }

    /// The other actions of `action`'s group.
    fn rivals(&self, action: &str) -> Vec<String> {
        let all = self.actions();
        let Some(group) = all.iter().find(|a| a.name == action).map(|a| a.group.clone()) else { return Vec::new() };
        all.into_iter().filter(|a| a.name != action && a.group == group).map(|a| a.name).collect()
    }

    /// Binds `source` to `action`, in place of its `slot`th binding on that device (past the
    /// last, beside them). Any other action of the same group that had `source` gets the old
    /// binding in exchange, so nothing the player needs is left without one unnoticed.
    pub fn bind(&mut self, action: &str, slot: usize, source: &str) -> Result<Bound, String> {
        if !self.has(action) {
            return Err(format!("no action {action:?} in Controls.actions"));
        }
        let Some(device) = device_of(source) else {
            return Err(format!("{source:?} isn't a key, button or stick that can be bound"));
        };
        if self.reserved.iter().any(|r| r == source) {
            return Err(format!("{source:?} is reserved"));
        }
        let mut mine = self.bindings(action);
        let at = mine.iter().enumerate().filter(|(_, b)| device_of(b) == Some(device)).map(|(i, _)| i).nth(slot);
        let old = at.map(|i| mine[i].clone());
        if old.as_deref() == Some(source) {
            return Ok(Bound::default());
        }
        let has = mine.iter().position(|b| b == source);
        match (at, has) {
            (Some(i), Some(j)) => mine.swap(i, j),
            (Some(i), None) => mine[i] = source.into(),
            (None, Some(_)) => {}
            (None, None) => mine.push(source.into()),
        }
        self.set(action, mine);
        let mut bound = Bound::default();
        // Bound to it already in another slot: nobody else is involved.
        if has.is_some() {
            return Ok(bound);
        }
        for rival in self.rivals(action) {
            let mut theirs = self.bindings(&rival);
            let Some(i) = theirs.iter().position(|b| b == source) else { continue };
            match &old {
                Some(old) if !theirs.contains(old) => theirs[i] = old.clone(),
                _ => {
                    theirs.remove(i);
                }
            }
            self.set(&rival, theirs);
            bound.swapped_with.get_or_insert(rival);
        }
        Ok(bound)
    }

    /// Leaves `action` with nothing bound to it on `device` (on any, when none is given).
    pub fn clear(&mut self, action: &str, device: Option<ControlDevice>) {
        let mut left = self.bindings(action);
        left.retain(|b| device.is_some() && device_of(b) != device);
        self.set(action, left);
    }

    /// Puts back the default bindings of `action`, or of everything. One action's defaults may
    /// be in another's hands by now: that one goes back to its own too, and so on, so a reset
    /// never leaves two actions on one key.
    pub fn reset(&mut self, action: Option<&str>) {
        let Some(action) = action else {
            self.custom.clear();
            return;
        };
        let mut due = vec![action.to_string()];
        while let Some(a) = due.pop() {
            self.custom.remove(&a);
            let own = self.defaults(&a);
            for rival in self.rivals(&a) {
                // What the two share by default was never taken.
                let theirs = self.defaults(&rival);
                let took = |b: &String| own.contains(b) && !theirs.contains(b);
                if self.custom.get(&rival).is_some_and(|c| c.iter().any(took)) {
                    due.push(rival);
                }
            }
        }
    }

    /// Starts waiting for the player to press what should do `action`: the next new press of
    /// `device` (of any, when none is given) replaces the `slot`th binding there. Until it comes
    /// the game hears no input. Escape, or Start on a pad, cancels (unless the action is on that
    /// key by default and `device` takes it); so do a touch and `wait_seconds` going by.
    pub fn listen(&mut self, action: &str, device: Option<ControlDevice>, slot: usize) -> Result<(), String> {
        if !self.has(action) {
            return Err(format!("no action {action:?} in Controls.actions"));
        }
        self.listening = Some(Listening { action: action.into(), device, slot, ..Default::default() });
        Ok(())
    }

    /// Works the listed actions of `input` out again from the player's bindings. What the hosts'
    /// own keys don't explain (touch, a script holding `jump`) stays as it came, so this is also
    /// what a networked game runs on a player's input before sending it: the others then need
    /// none of this player's bindings.
    pub fn map(&self, input: &mut Input) {
        let pressed = sources(input);
        self.map_from(input, &pressed);
    }

    fn map_from(&self, input: &mut Input, pressed: &BTreeMap<String, f32>) {
        let value = |source: &str| pressed.get(source).copied().unwrap_or(0.0);
        let strongest = |bindings: &[String]| bindings.iter().map(|b| value(b)).fold(0.0, f32::max);
        let mut axes: BTreeSet<String> = BTreeSet::new();
        for a in self.actions() {
            if let Some((axis, _)) = half(&a.name) {
                axes.insert(axis.into());
                continue;
            }
            let explained = standard_of(&a.name).is_some_and(|s| s.bind.iter().any(|b| value(b) > TOUCHED));
            let came = input.held(&a.name) && !explained;
            if came || strongest(&self.bindings(&a.name)) >= PRESSED {
                input.held.insert(a.name);
            } else {
                input.held.remove(&a.name);
            }
        }
        for axis in axes {
            let (plus, minus) = (format!("{axis}+"), format!("{axis}-"));
            let had = input.axis(&axis);
            let from_host = host_axis(&plus, &value) - host_axis(&minus, &value);
            let from_host = from_host.clamp(-1.0, 1.0);
            // What the devices don't account for: a finger on the touch stick, a script. The
            // slack is for a stick the host rounded off at its rim.
            let mut rest = if had == 0.0 { 0.0 } else { had - from_host };
            if from_host != 0.0 && rest.abs() < 0.05 {
                rest = 0.0;
            }
            let v = strongest(&self.bindings(&plus)) - strongest(&self.bindings(&minus)) + rest;
            input.axes.insert(axis, v.clamp(-1.0, 1.0));
        }
    }
}

/// How far the hosts push one half of an axis for what is pressed: any key is all the way, and
/// the sticks add to it.
fn host_axis(half: &str, value: &impl Fn(&str) -> f32) -> f32 {
    let Some(s) = standard_of(half) else { return 0.0 };
    let (keys, others): (Vec<&str>, Vec<&str>) = s.bind.iter().partition(|b| b.starts_with("key_"));
    keys.into_iter().map(value).fold(0.0, f32::max) + others.into_iter().map(value).sum::<f32>()
}

/// The device's own input while the tick runs on the mapped one.
struct DeviceInput(Input);

/// The entity whose `Controls` count: the first.
pub fn controls_entity(world: &World) -> Option<EntityId> {
    world.view::<Controls>().entities().iter().min().copied()
}

/// Whether a player is choosing a key just now. A host whose own keys do something (Escape
/// leaves the game) leaves them to the game meanwhile.
pub fn listening(world: &World) -> bool {
    world.view::<Controls>().values().iter().any(|c| c.listening.is_some() || !c.settling.is_empty())
}

/// Whether Escape (and a phone's Back button, which hosts give the game as Escape) is the game's
/// just now: an action is bound to `key_escape`, or the player is choosing a key. Otherwise a
/// host leaves the game on it.
pub fn hears_escape(world: &World) -> bool {
    listening(world)
        || world
            .view::<Controls>()
            .values()
            .iter()
            .any(|c| c.actions().iter().any(|a| c.bindings(&a.name).iter().any(|b| b == "key_escape")))
}

/// System: `controls.map`, first in the tick. Reads the save, hears the press an action waits
/// for, and maps the tick's input.
pub fn map_controls(world: &mut World) {
    let Some(e) = controls_entity(world) else { return };
    let Some(before) = world.get::<Controls>(e) else { return };
    let mut c = before.clone();
    load(world, &mut c);
    let device = world.resource::<Input>().cloned().unwrap_or_default();
    let mut pressed = sources(&device);
    if let Some((_, d)) = pressed.iter().filter(|(_, v)| **v >= PRESSED).find_map(|(s, _)| device_of(s).map(|d| (s, d)))
    {
        c.device = d;
    }
    if let Some(f) = device.held.iter().find_map(|h| h.strip_prefix("pad_family_")) {
        if c.pad_family != f {
            c.pad_family = f.into();
        }
    } else if device.held("pad_connected") {
        c.pad_family.clear();
    }
    let mut mapped = device.clone();
    let held: Vec<String> = pressed.iter().filter(|(_, v)| **v >= PRESSED).map(|(s, _)| s.clone()).collect();
    let mut events: Vec<(&str, Value)> = Vec::new();
    if let Some(mut l) = c.listening.take() {
        l.waited += world.resource::<Time>().map_or(0.0, |t| t.dt);
        let own = c.defaults(&l.action);
        let new: Vec<&String> = match &l.held {
            Some(was) => held.iter().filter(|s| !was.contains(s)).collect(),
            None => Vec::new(),
        };
        // The action's own Escape can be chosen again, but not while another device is asked for.
        let wanted = |s: &String| own.contains(s) && (l.device.is_none() || device_of(s) == l.device);
        let cancel = new.iter().any(|s| matches!(s.as_str(), "key_escape" | "pad_start") && !wanted(s))
            || device.pointers.iter().any(|p| p.kind == PointerKind::Touch && p.phase == PointerPhase::Down)
            || l.waited >= c.wait_seconds
            || !c.has(&l.action);
        let chosen = new
            .into_iter()
            .filter(|s| !c.reserved.contains(s) && (l.device.is_none() || device_of(s) == l.device))
            .max_by(|a, b| pressed[*a].total_cmp(&pressed[*b]).then(b.cmp(a)))
            .cloned();
        if cancel {
            events.push(("rebind_cancelled", json!({"action": l.action})));
            c.settling = held;
        } else if let Some(source) = chosen {
            match c.bind(&l.action, l.slot, &source) {
                Ok(b) => events.push((
                    "rebound",
                    json!({"action": l.action, "binding": source, "label": source_label(&source, &c.pad_family),
                        "swapped_with": b.swapped_with,
                        "saved": c.loaded}),
                )),
                Err(reason) => events.push(("rebind_failed", json!({"action": l.action, "reason": reason}))),
            }
            c.settling = held;
        } else {
            l.held = Some(held);
            c.listening = Some(l);
        }
        hush(&mut mapped);
    } else if !c.settling.is_empty() {
        c.settling.retain(|s| held.contains(s));
        hush(&mut mapped);
    } else {
        // A click on a button is the button's, not the action the left button is bound to.
        let on_button = world.resource::<Pointers>().is_some_and(|p| {
            p.over.iter().any(|(id, t)| *id == 0 && matches!(t, PointerTarget::Ui { button: Some(_), .. }))
        });
        if on_button {
            pressed.remove("mouse_left");
        }
        c.map_from(&mut mapped, &pressed);
    }
    save(world, &c);
    if c != before {
        world.insert(e, c);
    }
    world.insert_resource(DeviceInput(device));
    world.insert_resource(mapped);
    for (kind, data) in events {
        emit(world, kind, Some(e), data);
    }
}

/// System: `controls.restore`, after everything else in the tick: puts the device's own input
/// back.
pub fn restore_input(world: &mut World) {
    if let Some(DeviceInput(input)) = world.take_resource::<DeviceInput>() {
        world.insert_resource(input);
    }
}

/// Takes every action, press and typed letter out of `input`, leaving the mouse where it is and
/// a headset's hands where they are. A pressed mouse goes too: a pointer that vanishes ends its
/// press, where one left hovering would be held for good.
fn hush(input: &mut Input) {
    input.held.retain(|h| h == "pad_connected" || h.starts_with("pad_family_"));
    input.axes.clear();
    input.text.clear();
    input.pointers.retain(|p| p.kind == PointerKind::Mouse && p.phase == PointerPhase::Hover);
    for h in &mut input.xr_hands {
        (h.select, h.squeeze, h.stick) = (0.0, 0.0, [0.0; 2]);
        (h.primary, h.secondary, h.menu, h.stick_click) = (false, false, false, false);
    }
    for p in &mut input.pointers {
        (p.scroll, p.pan, p.pinch) = ([0.0; 2], [0.0; 2], 0.0);
    }
}

/// Reads the player's changes from the save, once the host has loaded it. A save another version
/// wrote, or a hand, may hold anything: what isn't a list of bindings is left out.
fn load(world: &World, c: &mut Controls) {
    let saves = world.view::<LocalSave>();
    // The first in storage order, as the host's own `SaveFile` picks it.
    let Some((_, s)) = saves.iter().next().filter(|(_, s)| s.loaded && !c.save_key.is_empty()) else {
        // Whatever a saved world says: writing before reading would wipe the player's choices.
        c.loaded = false;
        return;
    };
    if std::mem::replace(&mut c.loaded, true) {
        return;
    }
    let Some(Value::Object(kept)) = s.values.get(&c.save_key) else { return };
    for (action, list) in kept {
        let Some(list) = list.as_array() else { continue };
        let known: Vec<String> =
            list.iter().filter_map(Value::as_str).filter(|b| is_source(b)).map(String::from).collect();
        // Nothing left of what was a binding means it can't be read, not that it was cleared.
        if known.len() == list.len() || !known.is_empty() {
            c.custom.insert(action.clone(), known);
        }
    }
}

/// Puts the player's changes in the save when they differ from what it holds.
fn save(world: &World, c: &Controls) {
    if !c.loaded || c.save_key.is_empty() {
        return;
    }
    let first = world.view::<LocalSave>().entities().first().copied();
    let Some(e) = first else { return };
    let kept = (!c.custom.is_empty()).then(|| json!(c.custom));
    if world.view::<LocalSave>().get(e).is_some_and(|s| s.values.get(&c.save_key) == kept.as_ref()) {
        return;
    }
    if let Some(s) = world.view_mut::<LocalSave>().get_mut(e) {
        match kept {
            Some(v) => s.values.insert(c.save_key.clone(), v),
            None => s.values.remove(&c.save_key),
        };
    }
}

/// System: `controls.rebind`, after the UI: does what this tick's clicks on `rebind...` buttons
/// ask.
pub fn rebind_clicks(world: &mut World) {
    let Some(e) = controls_entity(world) else { return };
    let tick = world.resource::<Time>().map(|t| t.tick).unwrap_or(0);
    let mut asked: Vec<String> = world.resource::<Events>().map_or(Vec::new(), |ev| {
        ev.on_tick(tick, "ui_click")
            .filter_map(|e| e.data["action"].as_str())
            .filter(|a| a.starts_with("rebind"))
            .map(String::from)
            .collect()
    });
    // `on_tick` gives the latest first.
    asked.reverse();
    for ask in asked {
        let Some(mut c) = world.get::<Controls>(e) else { return };
        let mut parts = ask.split(':');
        let verb = parts.next().unwrap_or_default();
        let action = parts.next();
        let device = parts.next();
        let slot = parts.next();
        let on = device.and_then(ControlDevice::parse);
        let done = match (verb, action) {
            _ if device.is_some() && on.is_none() => {
                Err(format!("no device {:?} (keys, pad or xr)", device.unwrap_or_default()))
            }
            (_, Some(a)) if !c.has(a) => Err(format!("no action {a:?} in Controls.actions")),
            ("rebind", Some(a)) => match slot.map_or(Ok(0), str::parse) {
                Ok(slot) => c.listen(a, on, slot).map(|()| Some(("rebind_listening", json!({"action": a})))),
                Err(_) => Err(format!("{:?} isn't a slot's number", slot.unwrap_or_default())),
            },
            ("rebind_clear", Some(a)) => {
                c.clear(a, on);
                Ok(Some(("rebound", json!({"action": a, "binding": null}))))
            }
            ("rebind_reset", a) => {
                c.reset(a);
                Ok(Some(("controls_reset", json!({"action": a}))))
            }
            // A game's own action that happens to start the same way.
            _ => Ok(None),
        };
        match done {
            Ok(None) => {}
            Ok(Some((kind, data))) => {
                save(world, &c);
                world.insert(e, c);
                emit(world, kind, Some(e), data);
            }
            Err(reason) => emit(world, "rebind_failed", Some(e), json!({"reason": reason})),
        }
    }
}
