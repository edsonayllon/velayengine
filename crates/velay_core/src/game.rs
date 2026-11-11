use crate::schedule::Schedule;
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A game's code: what it registers in a world and the systems it runs each tick.
///
/// Worlds hold the data; a `Game` holds the logic. Projects with no Rust code use
/// [`Game::empty`] and live entirely in world data and dynamic components.
#[derive(Clone, Copy)]
pub struct Game {
    pub name: &'static str,
    /// Registers components and inserts resources. Runs on every new world or play session.
    pub setup: fn(&mut World),
    /// Builds a fresh schedule. Each play session gets its own.
    pub schedule: fn() -> Schedule,
}

impl Game {
    pub const fn empty() -> Game {
        Game { name: "velay", setup: |_| {}, schedule: Schedule::new }
    }
}

/// Player input for the current tick, fed by devices in a running game and by `sim.step` or
/// playtest scripts in headless runs, so tests drive the game exactly as a player would.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Input {
    /// Actions currently held, such as `"jump"` or `"interact"`.
    pub held: BTreeSet<String>,
    /// Analog axes in -1..1, such as `"move_x"` and `"move_y"`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub axes: BTreeMap<String, f32>,
    /// Touches, the mouse, the Pencil and XR aim rays active this tick, in `id` order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pointers: Vec<Pointer>,
    /// The size in pixels of the screen that pointer positions are measured on. `[0, 0]` means
    /// unknown: picking then assumes 1920x1080, so scripts that never set it still pick sensibly.
    pub screen: [f32; 2],
    /// The headset's pose this tick in XR (world space), so head-relative game logic replays
    /// exactly from a recorded session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<HeadPose>,
    /// Text typed this tick (from the keyboard, an IME or a soft keyboard), in order. A focused
    /// `UiTextField` takes it.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub text: String,
}

/// Where the head is and which way it faces, in world space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct HeadPose {
    pub position: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
}

/// Run-length encodes per-tick inputs into `(ticks, input)` runs: a recorded session as
/// playtest steps.
pub fn input_runs(inputs: impl IntoIterator<Item = Input>) -> Vec<(u64, Input)> {
    let mut out: Vec<(u64, Input)> = Vec::new();
    for i in inputs {
        match out.last_mut() {
            Some((n, last)) if *last == i => *n += 1,
            _ => out.push((1, i)),
        }
    }
    out
}

impl Input {
    pub fn held(&self, action: &str) -> bool {
        self.held.contains(action)
    }

    pub fn axis(&self, name: &str) -> f32 {
        self.axes.get(name).copied().unwrap_or(0.0)
    }

    /// The pointer with this id, if it is active this tick.
    pub fn pointer(&self, id: u32) -> Option<&Pointer> {
        self.pointers.iter().find(|p| p.id == id)
    }

    /// The screen size pointer positions are measured on (1920x1080 when unset).
    pub fn screen_size(&self) -> [f32; 2] {
        if self.screen[0] > 0.0 && self.screen[1] > 0.0 { self.screen } else { [1920.0, 1080.0] }
    }
}

/// What kind of device a [`Pointer`] comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointerKind {
    #[default]
    Mouse,
    Touch,
    /// Apple Pencil or another stylus.
    Pen,
    /// An XR controller's or hand's aim ray (`ray` is set; `pos` is unused).
    XrAim,
}

/// Where a pointer is in its press: `hover` (no press, mouse and Pencil hover only), `down` (the
/// tick the press starts), `held`, then `up` (the tick it ends). A tap is a `down` followed by an
/// `up` on the same target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointerPhase {
    #[default]
    Hover,
    Down,
    Held,
    Up,
}

/// A ray in world space, for XR aim poses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct PointerRay {
    pub origin: [f32; 3],
    /// Need not be normalized.
    pub dir: [f32; 3],
}

/// One pointer this tick. Screen pointers carry `pos` in pixels from the top-left of
/// [`Input::screen`]; XR aim pointers carry a world-space `ray` instead.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct Pointer {
    /// Stable while the pointer exists: 0 for the mouse, the touch id for touches, the hand or
    /// controller index for XR.
    pub id: u32,
    pub kind: PointerKind,
    pub phase: PointerPhase,
    /// Position in pixels, origin top-left, +y down.
    pub pos: [f32; 2],
    /// World-space aim ray for [`PointerKind::XrAim`]; picking uses it instead of `pos`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ray: Option<PointerRay>,
    /// Wheel or two-finger scroll this tick, in pixels (+y scrolls content up, as on a trackpad).
    pub scroll: [f32; 2],
}

impl Pointer {
    /// A screen pointer at `pos` in `phase`.
    pub fn at(id: u32, kind: PointerKind, phase: PointerPhase, pos: [f32; 2]) -> Pointer {
        Pointer { id, kind, phase, pos, ..Default::default() }
    }

    /// Whether the pointer is pressed this tick (`down` or `held`).
    pub fn pressed(&self) -> bool {
        matches!(self.phase, PointerPhase::Down | PointerPhase::Held)
    }
}

/// The project folder that asset paths (`assets/forge/hero.glb`) resolve against. Hosts insert
/// it into a world before running [`Game::setup`], so setup code can load rigs, clips and sounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetRoot(pub std::path::PathBuf);

/// Device pointer events → per-tick [`Pointer`]s, delivering every `down` and `up` on exactly
/// one tick. Hosts run zero or several fixed ticks per frame, so edges can't simply be copied
/// into each frame's input: a quick tap whose press and release land in one frame becomes `down`
/// on one tick and `up` on the next, and an edge waits for the next tick that actually runs.
#[derive(Clone, Debug, Default)]
pub struct PointerQueue {
    pointers: BTreeMap<u32, Queued>,
}

#[derive(Clone, Debug)]
struct Queued {
    kind: PointerKind,
    pos: [f32; 2],
    pressed: bool,
    /// Edges not yet delivered, with the position each happened at.
    edges: std::collections::VecDeque<(PointerPhase, [f32; 2])>,
    scroll: [f32; 2],
    ray: Option<PointerRay>,
}

impl PointerQueue {
    fn entry(&mut self, id: u32, kind: PointerKind, pos: [f32; 2]) -> &mut Queued {
        let q = self.pointers.entry(id).or_insert_with(|| Queued {
            kind,
            pos,
            pressed: false,
            edges: Default::default(),
            scroll: [0.0; 2],
            ray: None,
        });
        q.kind = kind;
        q
    }

    /// The pointer moved (a mouse or Pencil hovering, or a pressed finger dragging).
    pub fn moved(&mut self, id: u32, kind: PointerKind, pos: [f32; 2]) {
        self.entry(id, kind, pos).pos = pos;
    }

    /// The pointer was pressed (`down = true`) or released at `pos`.
    pub fn pressed(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], down: bool) {
        let q = self.entry(id, kind, pos);
        q.pos = pos;
        if q.pressed != down {
            q.pressed = down;
            q.edges.push_back((if down { PointerPhase::Down } else { PointerPhase::Up }, pos));
        }
    }

    /// Wheel or trackpad scroll, in pixels, accumulated until the next tick.
    pub fn scrolled(&mut self, id: u32, kind: PointerKind, pos: [f32; 2], delta: [f32; 2]) {
        let q = self.entry(id, kind, pos);
        q.scroll = [q.scroll[0] + delta[0], q.scroll[1] + delta[1]];
    }

    /// An XR aim pose this frame (world space).
    pub fn aimed(&mut self, id: u32, ray: PointerRay) {
        self.entry(id, PointerKind::XrAim, [0.0; 2]).ray = Some(ray);
    }

    /// The system took the pointer away (a cancelled touch, the mouse leaving the window): it
    /// ends without a tap.
    pub fn cancel(&mut self, id: u32) {
        self.pointers.remove(&id);
    }

    /// The pointers for the next tick, consuming one pending edge per pointer. Touches end after
    /// their `up`; the mouse, Pencil and XR aims stay as hovering pointers.
    pub fn next_tick(&mut self) -> Vec<Pointer> {
        let mut out = Vec::with_capacity(self.pointers.len());
        let mut ended = Vec::new();
        for (&id, q) in &mut self.pointers {
            let (phase, pos) = match q.edges.pop_front() {
                Some(edge) => edge,
                None if q.pressed => (PointerPhase::Held, q.pos),
                None => (PointerPhase::Hover, q.pos),
            };
            if q.kind == PointerKind::Touch && phase == PointerPhase::Up && q.edges.is_empty() && !q.pressed {
                ended.push(id);
            }
            if q.kind == PointerKind::Touch && phase == PointerPhase::Hover {
                // A touch that isn't pressed doesn't exist.
                ended.push(id);
                continue;
            }
            out.push(Pointer { id, kind: q.kind, phase, pos, ray: q.ray, scroll: std::mem::take(&mut q.scroll) });
        }
        for id in ended {
            self.pointers.remove(&id);
        }
        out
    }

    /// Whether any edge is waiting for a tick.
    pub fn pending(&self) -> bool {
        self.pointers.values().any(|q| !q.edges.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tap_inside_one_frame_spans_two_ticks() {
        let mut q = PointerQueue::default();
        q.pressed(3, PointerKind::Touch, [10.0, 20.0], true);
        q.moved(3, PointerKind::Touch, [11.0, 20.0]);
        q.pressed(3, PointerKind::Touch, [12.0, 20.0], false);
        let t1 = q.next_tick();
        assert_eq!((t1[0].phase, t1[0].pos), (PointerPhase::Down, [10.0, 20.0]));
        let t2 = q.next_tick();
        assert_eq!((t2[0].phase, t2[0].pos), (PointerPhase::Up, [12.0, 20.0]));
        assert!(q.next_tick().is_empty(), "the touch is gone after its up");
    }

    #[test]
    fn mouse_holds_then_hovers_and_scroll_is_taken_once() {
        let mut q = PointerQueue::default();
        q.moved(0, PointerKind::Mouse, [5.0, 5.0]);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Hover);
        q.pressed(0, PointerKind::Mouse, [5.0, 5.0], true);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Down);
        q.moved(0, PointerKind::Mouse, [9.0, 5.0]);
        let held = q.next_tick();
        assert_eq!((held[0].phase, held[0].pos), (PointerPhase::Held, [9.0, 5.0]));
        q.pressed(0, PointerKind::Mouse, [9.0, 5.0], false);
        assert_eq!(q.next_tick()[0].phase, PointerPhase::Up);
        q.scrolled(0, PointerKind::Mouse, [9.0, 5.0], [0.0, 30.0]);
        assert_eq!(q.next_tick()[0].scroll, [0.0, 30.0]);
        assert_eq!(q.next_tick()[0], Pointer::at(0, PointerKind::Mouse, PointerPhase::Hover, [9.0, 5.0]));
    }
}
