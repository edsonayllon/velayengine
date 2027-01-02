//! Pointers and UI interaction: taps on the world and on UI, buttons, focus with pad or keyboard
//! navigation, and scrolling viewports.
//!
//! The `ui.pointers` system reads [`Input::pointers`] each tick. A pointer first hits the screen
//! UI (the topmost element that shows something or is a button or scroll viewport); if it misses
//! the UI it picks the world through the active camera ([`crate::pick`]). XR aim rays pick the
//! world directly.
//!
//! Events (see [`crate::events`]):
//! - `pointer_down` / `pointer_up`: `{pointer, kind, pos, ui, ...hit}`;
//! - `tap`: a press and release on the same target without dragging, with the full hit: for the
//!   world `{point, normal, uv, triangle, face}`, so a tap on a cube face names the cell;
//! - `ui_click` on the button: `{action, via: "pointer" | "pad" | "reader"}`;
//! - `ui_focus` on the newly focused button;
//! - `ui_slide` on a slider whose value changed: `{action, value}`.
//!
//! Navigation actions, edge-triggered: `ui_up`, `ui_down`, `ui_left`, `ui_right` move focus to
//! the nearest focusable button in that direction; `ui_confirm` clicks the focused one. Moving
//! focus scrolls its viewport so the button is in view.
//!
//! A focused button that is a `UiSlider`, or has one inside it (a settings row with its track),
//! takes `ui_left` and `ui_right` for itself: each press moves the slider a tenth of its track
//! ([`SLIDER_STEP`]) and emits `ui_slide`, as a drag does. `ui_up` and `ui_down` still move on.
//!
//! The game steers focus two ways. [`request_focus`] puts it on a button on the next tick.
//! A `UiFocusScope` on a dialog keeps it inside: while one is on show, navigation moves only
//! among the buttons under the topmost of them, and focus found elsewhere moves to the
//! dialog's first button (or to none, if it has no button to take it). A `ui_confirm` on the
//! tick focus was moved for the player clicks nothing: they pressed for what they saw.

use crate::events::emit;
use crate::pick::{Hit, Ray, camera_ray, raycast, raycast_panels};
use glam::Vec3;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use velay_core::{
    EntityId, Input, PointerKind, PointerPhase, UiButton, UiFocusScope, UiImage, UiPanel, UiScroll, UiText, World,
};
use velay_ui::{Fonts, Layout};

/// A drag must move this many pixels before it scrolls instead of tapping.
const DRAG_SLOP: f32 = 8.0;
/// The same for a finger or a pen where the host gives the screen's size in points
/// (`HostState::screen_points`), in points, as iOS has it. A pixel there is a half or a third of one,
/// and a pencil's tip slides 4 or 5 points in an ordinary tap.
const TOUCH_SLOP: f32 = 10.0;
/// An XR aim ray's press stays pinned where it began until the ray has turned this far (degrees):
/// pulling a trigger rocks the controller, and at a metre a pixel slop is a few millimetres. A
/// controller's tap slop as tuned on a Quest 3.
pub const XR_PRESS_SLOP_DEG: f32 = 1.5;
// How a list moves under a finger and after it, as lists on iOS do. Speeds are UI units a second.
/// How fast a flicked list slows: iOS's normal rate keeps 0.998 of its speed each millisecond.
const GLIDE_SLOWS: f32 = 2.002;
/// Let go slower than this, a list stays where it is; it stops gliding at a third of it.
const GLIDE_FROM: f32 = 36.0;
const GLIDE_MOST: f32 = 9000.0;
/// The same for an XR ray: pulling off a trigger or a surface moves a hand a little, and that isn't
/// a flick.
const XR_GLIDE_FROM: f32 = 150.0;
/// The speed let go at is the finger's over this last while (seconds): one that rests before it
/// lifts leaves the list still.
const FLICK_S: f64 = 0.08;
/// Past its end a list gives this share of the finger's way at first, and less the further.
const STRETCH: f32 = 0.55;
/// The spring that brings it back (radians a second, no overshoot).
const RETURN: f32 = 11.0;
const NAV: [(&str, [f32; 2]); 4] =
    [("ui_up", [0.0, -1.0]), ("ui_down", [0.0, 1.0]), ("ui_left", [-1.0, 0.0]), ("ui_right", [1.0, 0.0])];
/// How far one `ui_left` or `ui_right` moves a focused slider, as a share of its track.
pub const SLIDER_STEP: f32 = 0.1;

/// What a pointer is over.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "on", rename_all = "snake_case")]
pub enum PointerTarget {
    /// A UI element (and the enabled button it belongs to, if any).
    Ui {
        entity: EntityId,
        #[serde(skip_serializing_if = "Option::is_none")]
        button: Option<EntityId>,
        /// The world-space panel (`UiWorld`) it's on, or none for the screen.
        #[serde(skip_serializing_if = "Option::is_none")]
        panel: Option<EntityId>,
    },
    /// A mesh or a sprite in the world.
    World(Hit),
}

impl PointerTarget {
    /// The entity that a tap would be "on": the button for UI, the mesh for the world.
    fn key(&self) -> EntityId {
        match self {
            PointerTarget::Ui { entity, button, .. } => button.unwrap_or(*entity),
            PointerTarget::World(h) => h.entity,
        }
    }

    fn json(&self) -> Value {
        match self {
            PointerTarget::Ui { entity, button, panel } => {
                let mut v = json!({"ui": true, "element": entity, "button": button});
                if let Some(p) = panel {
                    v["panel"] = json!(p);
                }
                v
            }
            PointerTarget::World(h) => {
                let mut v = serde_json::to_value(h).unwrap_or(Value::Null);
                v["ui"] = json!(false);
                v
            }
        }
    }
}

struct Press {
    target: Option<PointerTarget>,
    /// The layout space the press is measured in: the screen (`None`) or a world-space panel.
    space: Option<EntityId>,
    start: [f32; 2],
    last: [f32; 2],
    /// The scroll viewport the press started in, if any.
    scroll: Option<EntityId>,
    dragged: bool,
    /// Where a finger that may flick a list has been this last while, and when.
    trail: Vec<(f64, [f32; 2])>,
    /// The slider this press moves, if it began on one.
    slider: Option<EntityId>,
    /// An XR aim ray's direction when it pressed; `None` for other pointers. While the ray stays
    /// within [`XR_PRESS_SLOP_DEG`] of it the press is pinned to where it began.
    ray: Option<Vec3>,
    /// The ray has turned past the slop: it moves the press from now on.
    past_slop: bool,
}

impl Press {
    /// How fast it moves the content, in pixels a second.
    fn speed(&self) -> [f32; 2] {
        let (Some(a), Some(b)) = (self.trail.first(), self.trail.last()) else { return [0.0; 2] };
        let s = (b.0 - a.0) as f32;
        if s <= 0.0 { [0.0; 2] } else { [(a.1[0] - b.1[0]) / s, (a.1[1] - b.1[1]) / s] }
    }
}

/// A list still moving after the finger let it go.
struct Glide {
    space: Option<EntityId>,
    /// UI units a second.
    speed: [f32; 2],
    /// The offset it left the list at. Found elsewhere, the game has scrolled it, and it is over.
    at: [f32; 2],
}

/// Pointer state carried between ticks, and what each pointer is over this tick. A resource: it
/// doesn't affect `World::hash()` and isn't saved. Game code reads [`Pointers::over`].
#[derive(Default)]
pub struct Pointers {
    presses: BTreeMap<u32, Press>,
    prev_held: BTreeSet<String>,
    glides: BTreeMap<EntityId, Glide>,
    /// What each active pointer is over this tick, by pointer id.
    pub over: BTreeMap<u32, PointerTarget>,
    fonts: Option<Fonts>,
    image_sizes: BTreeMap<String, Option<(u32, u32)>>,
    /// What focus being inside the topmost `UiFocusScope` was last checked against (see
    /// [`scope_key`]): until it moves, the answer stands and a tick with no input lays nothing out.
    scope_checked: Option<[u64; 6]>,
    /// Each world-space panel's layout for hit testing, with the [`panel_key`] it was made
    /// under. A hand or beam rests on a panel tick after tick: laying a full one out (a face of
    /// 81 cells) every tick took a headset several milliseconds of each 8.3 ms frame.
    panel_layouts: BTreeMap<EntityId, ([u64; 9], Layout)>,
}

/// Everything a world-space panel's layout is made from: the stamps of the UI components it
/// reads (any change to any of them, anywhere, lays it out again) and the panel's pixel size.
fn panel_key(world: &World, panel: EntityId) -> [u64; 9] {
    let pixels = world.get::<velay_core::UiWorld>(panel).map_or((0, 0), |p| p.pixels());
    [
        world.view::<UiText>().stamp(),
        world.view::<UiPanel>().stamp(),
        world.view::<UiImage>().stamp(),
        world.view::<UiScroll>().stamp(),
        world.view::<velay_core::UiStack>().stamp(),
        world.view::<velay_core::Parent>().stamp(),
        world.view::<velay_core::UiSettings>().stamp() ^ (world.view::<velay_core::UiWorld>().stamp() << 32),
        ((pixels.0 as u64) << 32) | pixels.1 as u64,
        // Its fonts and the rules it breaks lines by.
        world.view::<velay_core::Language>().stamp(),
    ]
}

/// Everything that decides whether focus sits inside the topmost focus scope: the scopes, what
/// is on show and under what (panels, text, pictures, parents) and the focused button. `None`
/// when there is nothing to check (no scope, or no focus to move).
fn scope_key(world: &World) -> Option<[u64; 6]> {
    let scopes = world.view::<UiFocusScope>();
    if scopes.is_empty() {
        return None;
    }
    let focused = world.view::<UiButton>().iter().find(|(_, b)| b.focused).map(|(e, _)| e)?;
    Some([
        scopes.stamp(),
        world.view::<UiPanel>().stamp(),
        world.view::<UiText>().stamp(),
        world.view::<UiImage>().stamp(),
        world.view::<velay_core::Parent>().stamp(),
        focused.0,
    ])
}

/// A button the game wants focused, taken by `ui.pointers` on its next run.
#[derive(Default)]
pub struct FocusRequest(pub Option<EntityId>);

/// Asks for pad and keyboard focus to move to `button` (a screen rebuilt under the player puts
/// focus back where it was; a dialog opens on its first button). Taken on the next tick; a
/// button that is gone, hidden or disabled by then is ignored.
pub fn request_focus(world: &mut World, button: EntityId) {
    world.insert_resource(FocusRequest(Some(button)));
}

/// Lays out the world's UI for hit testing on a `screen`-sized view.
pub fn ui_layout(world: &mut World, screen: [f32; 2]) -> Layout {
    let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
    let st = world.resource_or_default::<Pointers>();
    let mut fonts = st.fonts.take().unwrap_or_else(|| Fonts::new(root.clone()));
    let mut sizes = std::mem::take(&mut st.image_sizes);
    let layout = velay_ui::layout_world(world, &mut fonts, screen[0], screen[1], &mut |path| {
        if let Some(s) = sizes.get(path) {
            return *s;
        }
        let p = velay_assets::resolve(root.as_deref(), path);
        let size = velay_assets::image_size(&p);
        // Only a known size is kept: on the web a file still on its way is asked again.
        if size.is_some() || velay_assets::file_stamp(&p).is_some() {
            sizes.insert(path.to_string(), size);
        }
        size
    });
    let st = world.resource_or_default::<Pointers>();
    st.fonts = Some(fonts);
    st.image_sizes = sizes;
    layout
}

/// Lays out one world-space panel's UI for hit testing: the layout from an earlier tick when
/// nothing it is made from has changed since (see [`panel_key`]).
fn panel_layout(world: &mut World, panel: EntityId) -> Layout {
    let key = panel_key(world, panel);
    if let Some((k, layout)) = world.resource_or_default::<Pointers>().panel_layouts.get(&panel)
        && *k == key
    {
        return layout.clone();
    }
    let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
    let st = world.resource_or_default::<Pointers>();
    let mut fonts = st.fonts.take().unwrap_or_else(|| Fonts::new(root.clone()));
    let mut sizes = std::mem::take(&mut st.image_sizes);
    let layout = velay_ui::layout_panel(world, panel, &mut fonts, &mut |path| {
        if let Some(s) = sizes.get(path) {
            return *s;
        }
        let p = velay_assets::resolve(root.as_deref(), path);
        let size = velay_assets::image_size(&p);
        // Only a known size is kept: on the web a file still on its way is asked again.
        if size.is_some() || velay_assets::file_stamp(&p).is_some() {
            sizes.insert(path.to_string(), size);
        }
        size
    });
    let panels = world.view::<velay_core::UiWorld>().entities().to_vec();
    let st = world.resource_or_default::<Pointers>();
    st.fonts = Some(fonts);
    st.image_sizes = sizes;
    // Panels that are gone leave their layouts behind; don't keep them.
    st.panel_layouts.retain(|e, _| panels.contains(e));
    st.panel_layouts.insert(panel, (key, layout.clone()));
    layout
}

/// The topmost sprite under a screen position, with picture sizes remembered between ticks.
fn sprite_hit(world: &mut World, pos: [f32; 2], screen: [f32; 2]) -> Option<Hit> {
    if world.view::<velay_core::Sprite>().is_empty() {
        return None;
    }
    let root = world.resource::<velay_core::AssetRoot>().map(|r| r.0.clone());
    let mut sizes = std::mem::take(&mut world.resource_or_default::<Pointers>().image_sizes);
    let hit = crate::pick::sprite_at(world, pos, screen, &mut |path| {
        if let Some(s) = sizes.get(path) {
            return *s;
        }
        let p = velay_assets::resolve(root.as_deref(), path);
        let size = velay_assets::image_size(&p);
        // Only a known size is kept: on the web a file still on its way is asked again.
        if size.is_some() || velay_assets::file_stamp(&p).is_some() {
            sizes.insert(path.to_string(), size);
        }
        size
    });
    world.resource_or_default::<Pointers>().image_sizes = sizes;
    hit
}

/// What a pointer is over and where, in its layout space: the screen UI first, then a sprite
/// (sprites are drawn over the 3D scene), then the nearer of a world-space panel and a mesh
/// along its ray (XR aim rays skip the screen and sprites).
fn locate(
    world: &mut World,
    layouts: &mut BTreeMap<Option<EntityId>, Layout>,
    p: &velay_core::Pointer,
    screen: [f32; 2],
) -> (Option<PointerTarget>, Option<EntityId>, [f32; 2]) {
    let ray = match (p.kind, p.ray) {
        (PointerKind::XrAim, Some(r)) => Ray::new(Vec3::from(r.origin), Vec3::from(r.dir)),
        _ => {
            if let Some(t) = ui_hit(world, &layouts[&None], p.pos[0], p.pos[1], None) {
                return (Some(t), None, p.pos);
            }
            if let Some(h) = sprite_hit(world, p.pos, screen) {
                return (Some(PointerTarget::World(h)), None, p.pos);
            }
            match camera_ray(world, p.pos, screen) {
                Some(r) => r,
                None => return (None, None, p.pos),
            }
        }
    };
    let mesh = raycast(world, ray, f32::MAX);
    match raycast_panels(world, ray, f32::MAX) {
        Some(ph) if mesh.as_ref().is_none_or(|m| ph.distance <= m.distance + 1e-4) => {
            let key = Some(ph.panel);
            let l: &Layout = layouts.entry(key).or_insert_with(|| panel_layout(world, ph.panel));
            let pos = [ph.uv[0] * l.width, ph.uv[1] * l.height];
            let t = ui_hit(world, l, pos[0], pos[1], key).unwrap_or(PointerTarget::Ui {
                entity: ph.panel,
                button: None,
                panel: key,
            });
            (Some(t), key, pos)
        }
        _ => (mesh.map(PointerTarget::World), None, p.pos),
    }
}

/// Whether a UI element catches pointers: buttons and scroll viewports always, other elements
/// only where they show something (a transparent full-screen panel doesn't block the world).
fn catches(world: &World, e: EntityId) -> bool {
    if world.has::<UiButton>(e) || world.has::<UiScroll>(e) || world.has::<UiText>(e) || world.has::<UiImage>(e) {
        return true;
    }
    world.get::<UiPanel>(e).is_some_and(|p| p.color[3] > 0.01 || (p.border_width > 0.0 && p.border_color[3] > 0.01))
}

fn ui_hit(world: &World, layout: &Layout, x: f32, y: f32, panel: Option<EntityId>) -> Option<PointerTarget> {
    let el = layout.elements.iter().rev().find(|el| {
        el.drawn()
            && velay_ui::contains(el.rect, x, y)
            && el.clip.is_none_or(|c| velay_ui::contains(c, x, y))
            && catches(world, el.entity)
    })?;
    let buttons = world.view::<UiButton>();
    let button = layout.up(el.entity, |a| buttons.get(a).is_some_and(|b| b.enabled));
    Some(PointerTarget::Ui { entity: el.entity, button, panel })
}

fn scroll_of(world: &World, layout: &Layout, e: EntityId) -> Option<EntityId> {
    let scrolls = world.view::<UiScroll>();
    layout.up(e, |a| scrolls.contains(a))
}

/// Scrolls a viewport by `delta` UI units, kept within its content.
fn scroll_by(world: &mut World, layout: &Layout, e: EntityId, delta: [f32; 2]) {
    let Some(el) = layout.get(e) else { return };
    let max = velay_ui::scroll_limit(el, layout.unit);
    let mut scrolls = world.view_mut::<UiScroll>();
    let Some(s) = scrolls.get_mut(e) else { return };
    let mut o = s.offset;
    if s.horizontal {
        o[0] = (o[0] + delta[0]).clamp(0.0, max[0]);
    }
    if s.vertical {
        o[1] = (o[1] + delta[1]).clamp(0.0, max[1]);
    }
    if o != s.offset {
        s.offset = o;
    }
}

/// Moves a viewport under a finger by `delta` UI units. Past its end it stretches: the further,
/// the less it gives. One whose content fits doesn't.
fn drag_by(world: &mut World, layout: &Layout, e: EntityId, delta: [f32; 2]) {
    let Some(el) = layout.get(e) else { return };
    let max = velay_ui::scroll_limit(el, layout.unit);
    let room = [el.rect[2] / layout.unit, el.rect[3] / layout.unit];
    let mut scrolls = world.view_mut::<UiScroll>();
    let Some(s) = scrolls.get_mut(e) else { return };
    let mut o = s.offset;
    for (k, on) in [(0, s.horizontal), (1, s.vertical)] {
        if on {
            o[k] = stretched(o[k], delta[k], max[k], room[k].max(1.0));
        }
    }
    if o != s.offset {
        s.offset = o;
    }
}

/// Where a list at `at` goes when the finger moves it by `by`: its offset runs from 0 to `max`,
/// and it is `room` long on the screen.
fn stretched(at: f32, by: f32, max: f32, room: f32) -> f32 {
    if max <= 0.0 {
        return 0.0;
    }
    let mut at = at;
    let mut by = by;
    let over = at - at.clamp(0.0, max);
    if over != 0.0 {
        let give = STRETCH * (1.0 - (over.abs() / room).min(0.95)).powi(2);
        // Still past the end after this, or back at it with some of the way left.
        if (over + by * give) * over > 0.0 {
            return at + by * give;
        }
        at = at.clamp(0.0, max);
        by += over / give;
    }
    let to = at + by;
    let end = to.clamp(0.0, max);
    end + (to - end) * STRETCH
}

/// One tick of a list gliding along an axis: where it is and how fast it goes `dt` seconds on.
fn glided(at: f32, speed: f32, max: f32, dt: f32) -> (f32, f32) {
    let end = at.clamp(0.0, max);
    let over = at - end;
    if over == 0.0 {
        if speed.abs() < GLIDE_FROM / 3.0 {
            return (at, 0.0);
        }
        let kept = (-GLIDE_SLOWS * dt).exp();
        let to = at + speed * (1.0 - kept) / GLIDE_SLOWS;
        return if max <= 0.0 { (0.0, 0.0) } else { (to, speed * kept) };
    }
    // Past the end: a critically damped spring back to it.
    let push = speed + RETURN * over;
    let fade = (-RETURN * dt).exp();
    let to = (over + push * dt) * fade;
    // Back at the end, or as near as shows: it stops there.
    if to * over <= 0.0 || (to.abs() < 0.3 && speed.abs() < GLIDE_FROM) {
        return (end, 0.0);
    }
    (end + to, (speed - RETURN * push * dt) * fade)
}

/// Moves a gliding viewport on by a tick. False once it is still.
fn glide_on(world: &mut World, layout: &Layout, e: EntityId, g: &mut Glide, dt: f32) -> bool {
    let Some(el) = layout.get(e) else { return false };
    let max = velay_ui::scroll_limit(el, layout.unit);
    let mut scrolls = world.view_mut::<UiScroll>();
    let Some(s) = scrolls.get_mut(e).filter(|s| s.offset == g.at) else { return false };
    let mut o = s.offset;
    for (k, on) in [(0, s.horizontal), (1, s.vertical)] {
        if on {
            (o[k], g.speed[k]) = glided(o[k], g.speed[k], max[k], dt);
        } else {
            g.speed[k] = 0.0;
        }
    }
    let moved = o != s.offset;
    if moved {
        s.offset = o;
        g.at = o;
    }
    moved || g.speed != [0.0; 2]
}

/// Sets slider `s` from a pointer at `at` (layout pixels) along its track, and emits
/// `ui_slide` when the value changes.
fn slide(
    world: &mut World,
    layout: &Layout,
    s: EntityId,
    at: [f32; 2],
    events: &mut Vec<(&'static str, Option<EntityId>, Value)>,
) {
    let Some(el) = layout.get(s) else { return };
    let r = el.rect;
    slide_to(world, s, (at[0] - r[0]) / r[2].max(1.0), events);
}

/// Sets slider `s` to `value` (kept within 0...1), and emits `ui_slide` when that changes it.
fn slide_to(world: &mut World, s: EntityId, value: f32, events: &mut Vec<(&'static str, Option<EntityId>, Value)>) {
    let Some(mut sl) = world.get::<velay_core::UiSlider>(s) else { return };
    let v = value.clamp(0.0, 1.0);
    if (v - sl.value).abs() > 1e-4 {
        sl.value = v;
        events.push(("ui_slide", Some(s), json!({"action": sl.action, "value": v})));
        world.insert(s, sl);
    }
}

/// The choices players made in their screen reader's own menu (`UiButton::choices`), as clicks.
fn take_choices(world: &mut World) {
    let chosen: Vec<_> =
        world.view::<UiButton>().iter().filter(|(_, b)| !b.chosen.is_empty()).map(|(e, b)| (e, b.clone())).collect();
    for (e, mut b) in chosen {
        let action = std::mem::take(&mut b.chosen);
        let offered = b.enabled && b.choices.iter().any(|c| c.action == action);
        world.insert(e, b);
        if offered {
            crate::emit(world, "ui_click", Some(e), json!({"action": action, "via": "reader"}));
        }
    }
}

/// System: pointers, buttons, focus and scrolling for this tick.
pub fn ui_pointers(world: &mut World) {
    take_choices(world);
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    let prev_held = std::mem::take(&mut world.resource_or_default::<Pointers>().prev_held);
    let pressed_now = |a: &str| input.held(a) && !prev_held.contains(a);
    let nav: Option<[f32; 2]> = NAV.iter().find(|(a, _)| pressed_now(a)).map(|(_, d)| *d);
    let confirm = pressed_now("ui_confirm");
    let has_ui = !world.view::<UiButton>().is_empty()
        || !world.view::<UiScroll>().is_empty()
        || !world.view::<velay_core::UiSlider>().is_empty();
    let has_presses = {
        let st = world.resource_or_default::<Pointers>();
        !st.presses.is_empty() || !st.glides.is_empty()
    };
    let (now, dt) = world.resource::<velay_core::Time>().map_or((0.0, 0.0), |t| (t.elapsed, t.dt));
    let stale = world.view::<UiButton>().values().iter().any(|b| b.hovered || b.pressed);
    let request = world.resource_mut::<FocusRequest>().and_then(|r| r.0.take());
    // A dialog that came up over the focused button takes focus without waiting for input.
    let scope_due =
        scope_key(world).is_some_and(|k| world.resource::<Pointers>().and_then(|p| p.scope_checked) != Some(k));
    if input.pointers.is_empty()
        && nav.is_none()
        && !confirm
        && !has_presses
        && !stale
        && request.is_none()
        && !scope_due
    {
        let st = world.resource_or_default::<Pointers>();
        st.over.clear();
        st.prev_held = input.held.clone();
        return;
    }
    let screen = input.screen_size();
    let layout = if has_ui || !world.view::<UiPanel>().is_empty() || !world.view::<UiText>().is_empty() {
        ui_layout(world, screen)
    } else {
        Layout::default()
    };

    let mut over: BTreeMap<u32, PointerTarget> = BTreeMap::new();
    let mut hovered: BTreeSet<EntityId> = BTreeSet::new();
    let mut presses = std::mem::take(&mut world.resource_or_default::<Pointers>().presses);
    let mut events: Vec<(&'static str, Option<EntityId>, Value)> = Vec::new();
    let mut glides = std::mem::take(&mut world.resource_or_default::<Pointers>().glides);
    // By the wheel, a stick or a finger (`true`: a list stretches past its ends under one).
    let mut scrolls: Vec<(Option<EntityId>, EntityId, [f32; 2], bool)> = Vec::new();
    let mut let_go: Vec<(EntityId, Glide)> = Vec::new();
    let mut layouts: BTreeMap<Option<EntityId>, Layout> = BTreeMap::new();
    layouts.insert(None, layout);
    let mut active = BTreeSet::new();
    let mut pointers = input.pointers.clone();
    pointers.sort_by_key(|p| p.id);
    for p in &pointers {
        active.insert(p.id);
        // An XR ray (a beam's trigger, a poking hand) throws a list as a finger does; a mouse doesn't.
        let finger = p.kind != PointerKind::Mouse;
        let slop = match (p.kind, input.host.screen_points) {
            (PointerKind::Touch | PointerKind::Pen, [w, h]) if w > 0 && h > 0 => {
                DRAG_SLOP.max(TOUCH_SLOP * screen[1] / h as f32)
            }
            _ => DRAG_SLOP,
        };
        let (mut target, mut space, mut at) = locate(world, &mut layouts, p, screen);
        // An XR ray within its slop of the press is where it pressed: a flinch can't slide the
        // press off a small button, and its release clicks what was pressed. Past the slop it
        // moves for real (a slider, a list's drag-scroll).
        if matches!(p.phase, PointerPhase::Held | PointerPhase::Up)
            && let Some(press) = presses.get_mut(&p.id)
            && let (Some(from), Some(ray)) = (press.ray, p.ray)
            && !press.past_slop
        {
            let dir = Vec3::from(ray.dir).normalize_or_zero();
            if dir.dot(from).clamp(-1.0, 1.0).acos() <= XR_PRESS_SLOP_DEG.to_radians() {
                (target, space, at) = (press.target.clone(), press.space, press.start);
            } else {
                press.past_slop = true;
            }
        }
        let base = |t: &Option<PointerTarget>| {
            let mut v = t.as_ref().map(PointerTarget::json).unwrap_or_else(|| json!({"ui": false}));
            v["pointer"] = json!(p.id);
            v["kind"] = json!(p.kind);
            v["pos"] = json!(p.pos);
            v
        };
        // The wheel, or two fingers on a trackpad, scrolls whatever viewport is under the pointer.
        let scrolled = p.scrolled();
        if scrolled != [0.0, 0.0]
            && let Some(PointerTarget::Ui { entity, .. }) = &target
            && let Some(s) = scroll_of(world, &layouts[&space], *entity)
        {
            // A wheel's pixels are the screen's; an aim ray's stick scrolls in UI units, so a list
            // moves as fast on a panel drawn at 2 pixels a unit as on one drawn at 1.
            let unit = if p.kind == PointerKind::XrAim { 1.0 } else { layouts[&space].unit };
            glides.remove(&s);
            scrolls.push((space, s, [scrolled[0] / unit, scrolled[1] / unit], false));
        }
        match p.phase {
            PointerPhase::Hover => {}
            PointerPhase::Down => {
                events.push(("pointer_down", target.as_ref().map(PointerTarget::key), base(&target)));
                let scroll = match &target {
                    Some(PointerTarget::Ui { entity, .. }) => scroll_of(world, &layouts[&space], *entity),
                    _ => None,
                };
                // A press on a slider (or anything on it) moves the slider, not the page.
                let slider = match &target {
                    Some(PointerTarget::Ui { entity, .. }) => {
                        let sliders = world.view::<velay_core::UiSlider>();
                        layouts[&space].up(*entity, |a| sliders.contains(a))
                    }
                    _ => None,
                };
                let scroll = if slider.is_some() { None } else { scroll };
                if let Some(s) = slider {
                    slide(world, &layouts[&space], s, at, &mut events);
                }
                // A touch on a list that is moving catches it, and presses nothing in it.
                let caught = scroll.is_some_and(|s| glides.remove(&s).is_some());
                let ray = p.ray.filter(|_| p.kind == PointerKind::XrAim).map(|r| Vec3::from(r.dir).normalize_or_zero());
                presses.insert(
                    p.id,
                    Press {
                        target: target.clone(),
                        space,
                        start: at,
                        last: at,
                        scroll,
                        dragged: caught,
                        trail: vec![(now, at)],
                        slider,
                        ray,
                        past_slop: false,
                    },
                );
            }
            PointerPhase::Held => {
                if let Some(press) = presses.get_mut(&p.id)
                    && press.space == space
                {
                    let moved = ((at[0] - press.start[0]).powi(2) + (at[1] - press.start[1]).powi(2)).sqrt();
                    if let Some(s) = press.slider {
                        // A slider follows the pointer from the first pixel.
                        slide(world, &layouts[&space], s, at, &mut events);
                    } else if moved > slop {
                        press.dragged = true;
                    }
                    if press.dragged
                        && let Some(s) = press.scroll
                    {
                        // Content follows the finger: dragging up scrolls further down.
                        let unit = layouts[&space].unit;
                        let d = [(press.last[0] - at[0]) / unit, (press.last[1] - at[1]) / unit];
                        scrolls.push((space, s, d, finger));
                    }
                    press.last = at;
                    press.trail.push((now, at));
                    press.trail.retain(|(t, _)| now - t <= FLICK_S + 1e-6);
                }
            }
            PointerPhase::Up => {
                events.push(("pointer_up", target.as_ref().map(PointerTarget::key), base(&target)));
                // An XR ray that moved past its slop still clicks the button it pressed if it's
                // let go over it, as a mouse does, unless the press scrolled a list.
                let mut press = presses.remove(&p.id);
                if let Some(press) = &mut press
                    && let Some(s) = press.scroll.filter(|_| finger && press.slider.is_none())
                {
                    if let Some(panel) = press.space
                        && !layouts.contains_key(&press.space)
                    {
                        layouts.insert(press.space, panel_layout(world, panel));
                    }
                    let unit = layouts[&press.space].unit;
                    // Let go off the panel (an XR ray that swung away), `at` is in another space.
                    let here = press.space == space;
                    // A flick can be over before a tick has seen the finger move.
                    let moved = ((at[0] - press.start[0]).powi(2) + (at[1] - press.start[1]).powi(2)).sqrt();
                    press.dragged |= here && moved > slop;
                    if press.dragged {
                        if here {
                            let d = [(press.last[0] - at[0]) / unit, (press.last[1] - at[1]) / unit];
                            scrolls.push((space, s, d, true));
                            press.trail.push((now, at));
                        }
                        press.trail.retain(|(t, _)| now - t <= FLICK_S + 1e-6);
                        let least = if p.kind == PointerKind::XrAim { XR_GLIDE_FROM } else { GLIDE_FROM };
                        let speed = press.speed().map(|v| (v / unit).clamp(-GLIDE_MOST, GLIDE_MOST));
                        let speed = speed.map(|v| if v.abs() < least { 0.0 } else { v });
                        let_go.push((s, Glide { space: press.space, speed, at: [0.0; 2] }));
                    }
                }
                if let Some(press) = press
                    && (!press.dragged || press.ray.is_some() && press.scroll.is_none())
                    && let (Some(a), Some(b)) = (&press.target, &target)
                    && a.key() == b.key()
                {
                    events.push(("tap", Some(b.key()), base(&target)));
                    if let PointerTarget::Ui { button: Some(btn), .. } = b {
                        let action = world.get::<UiButton>(*btn).map(|x| x.action).unwrap_or_default();
                        events.push((
                            "ui_click",
                            Some(*btn),
                            json!({"action": action, "via": "pointer", "pointer": p.id}),
                        ));
                    }
                }
            }
        }
        if p.phase != PointerPhase::Up
            && let Some(PointerTarget::Ui { button: Some(b), .. }) = &target
        {
            hovered.insert(*b);
        }
        if let Some(t) = target {
            over.insert(p.id, t);
        }
    }
    // A pointer that vanished without an `up` (a cancelled touch) ends its press silently. A list
    // it had pulled past its end goes back.
    for (_, press) in presses.iter().filter(|(id, p)| !active.contains(id) && p.dragged) {
        if let Some(s) = press.scroll {
            let_go.push((s, Glide { space: press.space, speed: [0.0; 2], at: [0.0; 2] }));
        }
    }
    presses.retain(|id, _| active.contains(id));
    let pressed: BTreeSet<EntityId> = presses
        .values()
        .filter_map(|pr| match &pr.target {
            Some(PointerTarget::Ui { button: Some(b), .. }) if !pr.dragged => Some(*b),
            _ => None,
        })
        .collect();

    glides.retain(|&s, g| {
        if let Some(panel) = g.space
            && !layouts.contains_key(&g.space)
        {
            if !world.has::<velay_core::UiWorld>(panel) {
                return false;
            }
            layouts.insert(g.space, panel_layout(world, panel));
        }
        glide_on(world, &layouts[&g.space], s, g, dt)
    });
    for (space, s, d, finger) in scrolls {
        if finger {
            drag_by(world, &layouts[&space], s, d);
        } else {
            scroll_by(world, &layouts[&space], s, d);
        }
    }
    // Not while another finger still holds it.
    for (s, mut g) in let_go {
        if !presses.values().any(|p| p.scroll == Some(s))
            && let Some(scroll) = world.get::<UiScroll>(s)
        {
            g.at = scroll.offset;
            glides.insert(s, g);
        }
    }
    let layout = layouts.remove(&None).unwrap_or_default();

    // Pad and keyboard focus. First where the game wants it: a button it asked for, and inside
    // the topmost dialog that keeps it.
    let mut focused = world.view::<UiButton>().iter().find(|(_, b)| b.focused).map(|(e, _)| e);
    let scope = focus_scope(world, &layout);
    let before = focused;
    if let Some(r) = request
        && layout.get(r).is_some_and(|el| el.visible && el.opacity > 0.0)
        && world.get::<UiButton>(r).is_some_and(|b| b.enabled)
    {
        focused = Some(r);
    }
    if let (Some(s), Some(f)) = (scope, focused)
        && layout.up(f, |a| a == s).is_none()
    {
        focused = next_focus(world, &layout, None, [0.0, 1.0], scope);
    }
    let steered = focused != before;
    if steered || nav.is_some() {
        // Focus brings what it lands on into view: the list goes where that takes it.
        glides.clear();
    }
    if steered {
        set_focus(world, &layout, focused, &mut events);
    }
    if confirm
        && !steered
        && let Some(f) = focused
    {
        let action = world.get::<UiButton>(f).map(|b| b.action).unwrap_or_default();
        events.push(("ui_click", Some(f), json!({"action": action, "via": "pad"})));
    }
    if let Some(dir) = nav {
        let slider = if dir[0] != 0.0 { focused.and_then(|f| slider_under(world, &layout, f)) } else { None };
        if let Some(s) = slider {
            // Left and right are the slider's while it has focus.
            let value = world.get::<velay_core::UiSlider>(s).map(|sl| sl.value).unwrap_or(0.0);
            // Kept to four places, so ten steps down from the top land on 0 and not just above it.
            let stepped = ((value + dir[0] * SLIDER_STEP) * 1e4).round() / 1e4;
            slide_to(world, s, stepped, &mut events);
        } else if let Some(n) = next_focus(world, &layout, focused, dir, scope)
            && Some(n) != focused
        {
            set_focus(world, &layout, Some(n), &mut events);
        }
    }

    {
        let mut buttons = world.view_mut::<UiButton>();
        for (e, b) in buttons.iter_mut() {
            let (h, pr) = (hovered.contains(&e), pressed.contains(&e));
            if b.hovered != h {
                b.hovered = h;
            }
            if b.pressed != pr {
                b.pressed = pr;
            }
        }
    }
    for (kind, e, data) in events {
        emit(world, kind, e, data);
    }
    // Read after this tick's own writes, so only a change from outside asks for another look.
    let checked = scope_key(world);
    let st = world.resource_or_default::<Pointers>();
    st.presses = presses;
    st.glides = glides;
    st.over = over;
    st.prev_held = input.held.clone();
    st.scope_checked = checked;
}

/// The topmost element on show that keeps focus inside it (`UiFocusScope`), if any.
fn focus_scope(world: &World, layout: &Layout) -> Option<EntityId> {
    let scopes = world.view::<UiFocusScope>();
    if scopes.is_empty() {
        return None;
    }
    layout
        .elements
        .iter()
        .rev()
        .find(|el| el.visible && el.opacity > 0.0 && scopes.contains(el.entity))
        .map(|el| el.entity)
}

/// The slider a focused button stands for: itself, or the first one on show inside it.
fn slider_under(world: &World, layout: &Layout, button: EntityId) -> Option<EntityId> {
    let sliders = world.view::<velay_core::UiSlider>();
    if sliders.is_empty() {
        return None;
    }
    if sliders.contains(button) {
        return Some(button);
    }
    layout
        .elements
        .iter()
        .find(|el| sliders.contains(el.entity) && el.visible && layout.up(el.entity, |a| a == button).is_some())
        .map(|el| el.entity)
}

/// Puts pad and keyboard focus on `to` alone (or on nothing), announces it and brings it into
/// view.
fn set_focus(
    world: &mut World,
    layout: &Layout,
    to: Option<EntityId>,
    events: &mut Vec<(&'static str, Option<EntityId>, Value)>,
) {
    {
        let mut buttons = world.view_mut::<UiButton>();
        for (e, b) in buttons.iter_mut() {
            b.focused = Some(e) == to;
        }
    }
    if let Some(n) = to {
        events.push(("ui_focus", Some(n), json!({})));
        scroll_into_view(world, layout, n);
    }
}

/// The focusable button nearest `from` in direction `dir` (or the top-left-most one when nothing
/// has focus), among those under `scope` when there is one. Nearness weighs sideways offset
/// double, so focus moves along rows and columns.
fn next_focus(
    world: &World,
    layout: &Layout,
    from: Option<EntityId>,
    dir: [f32; 2],
    scope: Option<EntityId>,
) -> Option<EntityId> {
    let buttons = world.view::<UiButton>();
    let center = |e: EntityId| layout.get(e).map(|el| [el.rect[0] + el.rect[2] * 0.5, el.rect[1] + el.rect[3] * 0.5]);
    // Inside a scroll viewport, buttons scrolled out of view still take focus (that is how a pad
    // reaches them); anything hidden or faded out does not.
    let candidates: Vec<(EntityId, [f32; 2])> = layout
        .elements
        .iter()
        .filter(|el| el.visible && el.opacity > 0.0)
        .filter(|el| buttons.get(el.entity).is_some_and(|b| b.enabled && b.focusable))
        .filter(|el| scope.is_none_or(|s| layout.up(el.entity, |a| a == s).is_some()))
        .filter_map(|el| center(el.entity).map(|c| (el.entity, c)))
        .collect();
    let Some(from) = from.and_then(|f| center(f).map(|c| (f, c))) else {
        return candidates
            .iter()
            .min_by(|a, b| {
                (a.1[1], a.1[0], a.0).partial_cmp(&(b.1[1], b.1[0], b.0)).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|c| c.0);
    };
    let mut best: Option<(f32, EntityId)> = None;
    for &(e, c) in &candidates {
        if e == from.0 {
            continue;
        }
        let d = [c[0] - from.1[0], c[1] - from.1[1]];
        let along = d[0] * dir[0] + d[1] * dir[1];
        if along <= 0.5 {
            continue;
        }
        let side = (d[0] * dir[1] - d[1] * dir[0]).abs();
        let score = along + 2.0 * side;
        if best.is_none_or(|(s, be)| score < s - 1e-3 || (score <= s + 1e-3 && e < be)) {
            best = Some((score, e));
        }
    }
    best.map(|b| b.1).or(Some(from.0))
}

/// Scrolls every viewport above `e` just enough to show it whole.
fn scroll_into_view(world: &mut World, layout: &Layout, e: EntityId) {
    let Some(el) = layout.get(e) else { return };
    let rect = el.rect;
    let mut cur = el.parent;
    let mut shift = [0.0f32, 0.0f32];
    while let Some(p) = cur {
        let Some(pel) = layout.get(p) else { break };
        if world.has::<UiScroll>(p) {
            let v = pel.rect;
            let (x0, y0) = (rect[0] - shift[0], rect[1] - shift[1]);
            let dx = if x0 < v[0] { x0 - v[0] } else { (x0 + rect[2] - (v[0] + v[2])).max(0.0) };
            let dy = if y0 < v[1] { y0 - v[1] } else { (y0 + rect[3] - (v[1] + v[3])).max(0.0) };
            if dx != 0.0 || dy != 0.0 {
                scroll_by(world, layout, p, [dx / layout.unit, dy / layout.unit]);
                shift = [shift[0] + dx, shift[1] + dy];
            }
        }
        cur = pel.parent;
    }
}

/// Edge memory for [`ui_text_fields`]: which editing keys were held last tick.
#[derive(Default)]
struct FieldKeys {
    backspace: bool,
    enter: bool,
}

/// System: text fields. Runs after `ui_pointers`: a `tap` on a field focuses it (and only it), a
/// tap on anything else lets go; the focused field takes `Input.text`, Backspace and Enter, and
/// shows its value (or placeholder) in its `UiText` with a caret.
pub fn ui_text_fields(world: &mut World) {
    use velay_core::UiTextField;
    if world.view::<UiTextField>().is_empty() {
        return;
    }
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    let tick = world.resource::<velay_core::Time>().map(|t| t.tick).unwrap_or(0);
    let taps: Vec<Option<EntityId>> = world
        .resource::<crate::Events>()
        .map(|ev| ev.on_tick(tick, "tap").map(|e| e.entity).collect())
        .unwrap_or_default();
    let keys = world.resource_or_default::<FieldKeys>();
    let (bs_was, enter_was) = (keys.backspace, keys.enter);
    keys.backspace = input.held("key_backspace");
    keys.enter = input.held("key_enter") || input.held("confirm");
    let backspace = input.held("key_backspace") && !bs_was;
    let enter = (input.held("key_enter") || input.held("confirm")) && !enter_was;

    let mut events: Vec<(&'static str, EntityId, Value)> = Vec::new();
    let fields: Vec<EntityId> = world.view::<UiTextField>().entities().to_vec();
    if let Some(tapped) = taps.last() {
        for &e in &fields {
            let Some(mut f) = world.get::<UiTextField>(e) else { continue };
            let focus = *tapped == Some(e);
            if f.focused != focus {
                f.focused = focus;
                world.insert(e, f);
            }
        }
    }
    // The system's own keyboard: each edit is the field's whole text.
    for edit in &input.text_edits {
        let Some(mut f) = world.get::<UiTextField>(edit.field) else { continue };
        let before = f.value.clone();
        f.value = f.filtered(&edit.value);
        if f.max_len > 0 {
            f.value = f.value.chars().take(f.max_len as usize).collect();
        }
        if f.value != before {
            events.push(("ui_text", edit.field, json!({"value": f.value})));
        }
        if edit.step == velay_core::TextStep::Submit {
            events.push(("ui_submit", edit.field, json!({"action": f.submit_action, "value": f.value})));
        }
        f.focused = matches!(edit.step, velay_core::TextStep::Focus | velay_core::TextStep::Typed);
        if f.focused {
            for &other in fields.iter().filter(|o| **o != edit.field) {
                if let Some(mut o) = world.get::<UiTextField>(other).filter(|o| o.focused) {
                    o.focused = false;
                    world.insert(other, o);
                }
            }
        }
        world.insert(edit.field, f);
    }
    for &e in &fields {
        let Some(mut f) = world.get::<UiTextField>(e) else { continue };
        if f.focused {
            let before = f.value.clone();
            let typed = f.filtered(&input.text);
            f.value.push_str(&typed);
            if backspace {
                f.value.pop();
            }
            if f.max_len > 0 {
                f.value = f.value.chars().take(f.max_len as usize).collect();
            }
            if f.value != before {
                events.push(("ui_text", e, json!({"value": f.value})));
            }
            if enter {
                events.push(("ui_submit", e, json!({"action": f.submit_action, "value": f.value})));
                f.focused = false;
            }
        }
        // What the box shows: the value with a blinking caret while focused, else the placeholder.
        let caret = if f.focused && (tick / 30).is_multiple_of(2) { "|" } else { "" };
        let shown =
            if f.value.is_empty() && !f.focused { f.placeholder.clone() } else { format!("{}{caret}", f.value) };
        if let Some(mut t) = world.get::<UiText>(e)
            && t.text != shown
        {
            t.text = shown;
            world.insert(e, t);
        }
        world.insert(e, f);
    }
    for (kind, e, data) in events {
        emit(world, kind, Some(e), data);
    }
}

#[cfg(test)]
mod text_field_tests {
    use super::*;
    use velay_core::UiTextField;

    #[test]
    fn a_focused_field_types_filters_deletes_and_submits() {
        let mut w = World::new();
        crate::setup(&mut w);
        let e = w.spawn();
        w.insert(e, UiPanel { size: [200.0, 40.0], color: [1.0; 4], ..Default::default() });
        w.insert(e, UiText::default());
        w.insert(
            e,
            UiTextField {
                placeholder: "CODE".into(),
                max_len: 6,
                filter: "upper_alnum".into(),
                submit_action: "join".into(),
                focused: true,
                ..Default::default()
            },
        );
        let mut s = crate::schedule();
        let step = |w: &mut World, s: &mut velay_core::Schedule, text: &str, held: &[&str]| {
            w.insert_resource(Input {
                text: text.into(),
                held: held.iter().map(|h| h.to_string()).collect(),
                ..Default::default()
            });
            s.step(w);
        };
        step(&mut w, &mut s, "ab-c 12", &[]);
        assert_eq!(w.get::<UiTextField>(e).unwrap().value, "ABC12", "filtered and uppercased");
        step(&mut w, &mut s, "34", &[]);
        assert_eq!(w.get::<UiTextField>(e).unwrap().value, "ABC123", "capped at six");
        step(&mut w, &mut s, "", &["key_backspace"]);
        step(&mut w, &mut s, "", &["key_backspace"]);
        assert_eq!(w.get::<UiTextField>(e).unwrap().value, "ABC12", "one delete per press, not per tick held");
        step(&mut w, &mut s, "", &[]);
        step(&mut w, &mut s, "", &["key_enter"]);
        let f = w.get::<UiTextField>(e).unwrap();
        assert!(!f.focused, "Enter lets go");
        assert_eq!(w.get::<UiText>(e).unwrap().text, "ABC12", "the box shows the value");
        let ev = w.resource::<crate::Events>().unwrap();
        let submit = ev.since(0).find(|x| x.kind == "ui_submit").expect("a submit");
        assert_eq!(submit.data, json!({"action": "join", "value": "ABC12"}));
    }
}
