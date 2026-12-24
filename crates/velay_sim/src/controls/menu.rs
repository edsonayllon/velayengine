//! What the player sees of their controls: text that names a binding, and a whole settings
//! screen in one component.

use super::{ControlDevice, Controls, controls_entity, source_label};
use crate::util::sorted;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use velay_core::{Component, EntityId, Parent, UiAlign, UiAnchor, UiButton, UiPanel, UiScroll, UiStack, UiText, World};

/// Writes what an action is bound to into this entity's `UiText`: a prompt ("Press E to open"),
/// or a button of a settings screen. It follows the player's changes, and the device they use.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ControlLabel {
    /// The action, as in `Controls.actions`.
    pub action: String,
    /// The device whose bindings to show; none shows the one the player used last.
    pub device: Option<ControlDevice>,
    /// Which binding there, from 0; none shows them all, with " / " between them.
    pub slot: Option<usize>,
    /// The text, with `{}` where the binding goes.
    pub text: String,
    /// Shown instead of `text` while the action waits for the player's press. Empty keeps `text`.
    pub waiting: String,
    /// Stands for the binding when there is none.
    pub unbound: String,
}
impl Component for ControlLabel {
    const NAME: &'static str = "ControlLabel";
}

impl Default for ControlLabel {
    fn default() -> Self {
        ControlLabel {
            action: String::new(),
            device: None,
            slot: None,
            text: "{}".into(),
            waiting: String::new(),
            unbound: "Not set".into(),
        }
    }
}

/// Fills this entity's `UiPanel` with a controls screen: a row for each action with a button for
/// each device, and one that puts everything back. The player clicks a binding (or picks it with
/// a pad) and presses what they want instead. The panel's own size, place and colour are the
/// game's; one shorter than its rows scrolls. Show and hide it with `UiPanel.visible`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct ControlsMenu {
    /// A column for each: `keys`, `pad`, `xr`.
    pub devices: Vec<ControlDevice>,
    /// What each column is headed, by device. One that is missing has the engine's own heading.
    pub headings: BTreeMap<ControlDevice, String>,
    /// Shown on a binding while it waits for the player's press.
    pub waiting: String,
    /// Shown where an action has no binding.
    pub unbound: String,
    /// The last button's text. Empty leaves the button out.
    pub reset: String,
    /// As `UiText.font`.
    pub font: String,
    pub font_size: f32,
    /// Display RGBA (sRGB, 0..1).
    pub text_color: [f32; 4],
    pub button_color: [f32; 4],
    /// The colour of a binding that waits for the player's press.
    pub waiting_color: [f32; 4],
    pub corner_radius: f32,
    /// In UI units.
    pub row_height: f32,
    pub button_width: f32,
    pub gap: f32,
    /// What the rows were last made from (written by the sim).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub made: String,
    /// The rows (written by the sim).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<EntityId>,
}
impl Component for ControlsMenu {
    const NAME: &'static str = "ControlsMenu";
}

impl Default for ControlsMenu {
    fn default() -> Self {
        ControlsMenu {
            devices: vec![ControlDevice::Keys, ControlDevice::Pad],
            headings: BTreeMap::new(),
            waiting: "Press something".into(),
            unbound: "Not set".into(),
            reset: "Reset to defaults".into(),
            font: "inter".into(),
            font_size: 18.0,
            text_color: [0.95, 0.95, 0.96, 1.0],
            button_color: [0.2, 0.21, 0.25, 1.0],
            waiting_color: [0.16, 0.36, 0.72, 1.0],
            corner_radius: 8.0,
            row_height: 44.0,
            button_width: 260.0,
            gap: 8.0,
            made: String::new(),
            rows: Vec::new(),
        }
    }
}

/// Marks a row the sim made for a [`ControlsMenu`], so it goes when the menu does.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ControlsRow {
    /// The menu's entity.
    pub menu: EntityId,
}
impl Component for ControlsRow {
    const NAME: &'static str = "ControlsRow";
}

impl ControlsMenu {
    fn heading(&self, device: ControlDevice) -> String {
        self.headings.get(&device).cloned().unwrap_or_else(|| {
            match device {
                ControlDevice::Keys => "Keyboard and mouse",
                ControlDevice::Pad => "Gamepad",
                ControlDevice::Xr => "Controllers",
            }
            .into()
        })
    }
}

fn device_name(device: ControlDevice) -> &'static str {
    match device {
        ControlDevice::Keys => "keys",
        ControlDevice::Pad => "pad",
        ControlDevice::Xr => "xr",
    }
}

/// What `action` is bound to on `device`, as the player reads it (every binding, or the
/// `slot`th); none when there is nothing.
fn shown(c: &Controls, action: &str, device: ControlDevice, slot: Option<usize>) -> Option<String> {
    let mut names: Vec<String> = c.bindings_on(action, device).iter().map(|b| source_label(b, &c.pad_family)).collect();
    if let Some(slot) = slot {
        names = names.into_iter().skip(slot).take(1).collect();
    }
    (!names.is_empty()).then(|| names.join(" / "))
}

/// Whether `action` waits for a press that would land on `device`.
fn waits(c: &Controls, action: &str, device: ControlDevice) -> bool {
    c.listening.as_ref().is_some_and(|l| l.action == action && l.device.is_none_or(|d| d == device))
}

/// System: `controls.labels`, after the UI has heard the tick's clicks: writes every
/// [`ControlLabel`].
pub fn control_labels(world: &mut World) {
    if world.view::<ControlLabel>().is_empty() {
        return;
    }
    // A prompt in a game whose controls can't be changed still names the engine's own keys.
    let c = controls_entity(world).and_then(|e| world.get::<Controls>(e)).unwrap_or_default();
    let ids = sorted(&world.view::<ControlLabel>());
    for e in ids {
        let Some(l) = world.get::<ControlLabel>(e) else { continue };
        let device = l.device.unwrap_or(c.device);
        let text = if !l.waiting.is_empty() && waits(&c, &l.action, device) {
            l.waiting
        } else {
            l.text.replace("{}", &shown(&c, &l.action, device, l.slot).unwrap_or(l.unbound))
        };
        if let Some(mut t) = world.get::<UiText>(e)
            && t.text != text
        {
            t.text = text;
            world.insert(e, t);
        }
    }
}

/// System: `controls.menus`, before the labels: makes each [`ControlsMenu`]'s rows, again when
/// the actions or the menu's looks change, and marks the binding that waits.
pub fn controls_menus(world: &mut World) {
    // UI whose parent is gone is drawn on its own, so a menu's rows can't outlive it.
    let left: Vec<EntityId> = {
        let (rows, menus) = (world.view::<ControlsRow>(), world.view::<ControlsMenu>());
        sorted(&rows).into_iter().filter(|r| rows.get(*r).is_some_and(|r| !menus.contains(r.menu))).collect()
    };
    for row in left {
        remove(world, row);
    }
    if world.view::<ControlsMenu>().is_empty() {
        return;
    }
    let Some(c) = controls_entity(world).and_then(|e| world.get::<Controls>(e)) else { return };
    let ids = sorted(&world.view::<ControlsMenu>());
    for e in ids {
        let Some(mut m) = world.get::<ControlsMenu>(e) else { continue };
        // Out of sight it can wait: it is brought up to date on the tick it is shown.
        if !world.get::<UiPanel>(e).is_some_and(|p| p.visible) {
            continue;
        }
        let (made, mut rows) = (std::mem::take(&mut m.made), std::mem::take(&mut m.rows));
        let from = serde_json::to_string(&(&m, &c.actions)).unwrap_or_default();
        // A copy of a menu lists the first one's rows: those aren't its to show or remove.
        let listed = rows.len();
        rows.retain(|r| world.get::<ControlsRow>(*r).is_some_and(|r| r.menu == e));
        if made == from && rows.len() == listed {
            mark(world, &c, &m, &rows);
            continue;
        }
        for row in rows {
            remove(world, row);
        }
        m.rows = build(world, e, &c, &m);
        mark(world, &c, &m, &m.rows);
        m.made = from;
        world.insert(e, m);
    }
}

/// Despawns a row and everything in it.
fn remove(world: &mut World, row: EntityId) {
    for e in inside(world, row) {
        world.despawn(e);
    }
}

/// `e` and everything under it, innermost first.
fn inside(world: &World, e: EntityId) -> Vec<EntityId> {
    let mut all = vec![e];
    let mut i = 0;
    while i < all.len() {
        let parents = world.view::<Parent>();
        let mut kids: Vec<EntityId> = parents.iter().filter(|(_, p)| p.entity == all[i]).map(|(k, _)| k).collect();
        // Parents that go round in a circle would never end.
        kids.retain(|k| !all.contains(k));
        kids.sort_unstable();
        all.extend(kids);
        i += 1;
    }
    all.reverse();
    all
}

/// Colours each binding's button by whether it waits, and tells a screen reader what it is for.
fn mark(world: &mut World, c: &Controls, m: &ControlsMenu, rows: &[EntityId]) {
    let buttons: Vec<EntityId> = {
        let (parents, buttons) = (world.view::<Parent>(), world.view::<UiButton>());
        let mut all: Vec<EntityId> = buttons
            .entities()
            .iter()
            .copied()
            .filter(|b| parents.get(*b).is_some_and(|p| rows.contains(&p.entity)))
            .collect();
        all.sort_unstable();
        all
    };
    for e in buttons {
        let (Some(mut b), Some(mut p)) = (world.get::<UiButton>(e), world.get::<UiPanel>(e)) else { continue };
        let mut parts = b.action.split(':').skip(1);
        let (Some(action), Some(device)) = (parts.next(), parts.next().and_then(ControlDevice::parse)) else {
            continue;
        };
        let waiting = waits(c, action, device);
        let color = if waiting { m.waiting_color } else { m.button_color };
        let now = if waiting {
            m.waiting.clone()
        } else {
            shown(c, action, device, None).unwrap_or_else(|| m.unbound.clone())
        };
        let label = format!("{}, {}: {now}", c.label(action), m.heading(device));
        if p.color != color {
            p.color = color;
            world.insert(e, p);
        }
        if b.label != label {
            b.label = label;
            world.insert(e, b);
        }
    }
}

fn build(world: &mut World, menu: EntityId, c: &Controls, m: &ControlsMenu) -> Vec<EntityId> {
    if !world.has::<UiStack>(menu) {
        world.insert(menu, UiStack { gap: m.gap, fit: false });
    }
    if !world.has::<UiScroll>(menu) {
        world.insert(menu, UiScroll::default());
    }
    let named = world.name(menu).map(String::from);
    let child = |world: &mut World, parent: EntityId, name: &str| {
        let e = world.spawn();
        world.insert(e, Parent { entity: parent });
        if let Some(n) = &named {
            // A name the game has taken already leaves this one unnamed.
            let _ = world.set_name(e, Some(format!("{n}/{name}")));
        }
        e
    };
    let text = |anchor, offset, size: f32, width: f32| UiText {
        font: m.font.clone(),
        font_size: size,
        color: m.text_color,
        align: if anchor == UiAnchor::Left { UiAlign::Left } else { UiAlign::Center },
        anchor,
        offset,
        max_width: width,
        shrink: true,
        shadow: 0.0,
        ..Default::default()
    };
    let row = |height| UiPanel { anchor: UiAnchor::Top, size: [0.0, height], color: [0.0; 4], ..Default::default() };
    let step = m.button_width + m.gap;
    // The columns stand at the right, the last against the edge.
    let across = |i: usize| -(2.0 * m.gap + (m.devices.len() - 1 - i) as f32 * step);
    let mut rows = Vec::new();

    let heads = child(world, menu, "headings");
    world.insert(heads, row(m.row_height));
    for (i, d) in m.devices.iter().enumerate() {
        let column = child(world, heads, &format!("headings/{}", device_name(*d)));
        let size = [m.button_width, m.row_height];
        let offset = [across(i), 0.0];
        world.insert(column, UiPanel { anchor: UiAnchor::Right, offset, size, color: [0.0; 4], ..Default::default() });
        let mut t = text(UiAnchor::Center, [0.0; 2], m.font_size * 0.85, m.button_width - 2.0 * m.gap);
        t.text = m.heading(*d);
        t.opacity = 0.7;
        world.insert(column, t);
    }
    rows.push(heads);

    let button = |anchor, offset, width| UiPanel {
        anchor,
        offset,
        size: [width, m.row_height],
        color: m.button_color,
        corner_radius: m.corner_radius,
        ..Default::default()
    };
    for a in c.actions() {
        let r = child(world, menu, &a.name);
        world.insert(r, row(m.row_height));
        let mut t = text(UiAnchor::Left, [2.0 * m.gap, 0.0], m.font_size, 0.0);
        t.text = c.label(&a.name);
        world.insert(r, t);
        for (i, d) in m.devices.iter().enumerate() {
            let name = device_name(*d);
            let b = child(world, r, &format!("{}/{name}", a.name));
            world.insert(b, button(UiAnchor::Right, [across(i), 0.0], m.button_width));
            world.insert(b, UiButton { action: format!("rebind:{}:{name}", a.name), ..Default::default() });
            world.insert(b, text(UiAnchor::Center, [0.0; 2], m.font_size, m.button_width - 2.0 * m.gap));
            world.insert(
                b,
                ControlLabel {
                    action: a.name.clone(),
                    device: Some(*d),
                    waiting: m.waiting.clone(),
                    unbound: m.unbound.clone(),
                    ..Default::default()
                },
            );
        }
        rows.push(r);
    }
    if !m.reset.is_empty() {
        let r = child(world, menu, "reset_row");
        world.insert(r, row(m.row_height));
        let b = child(world, r, "reset");
        world.insert(b, button(UiAnchor::Right, [-2.0 * m.gap, 0.0], m.button_width));
        world.insert(b, UiButton { action: "rebind_reset".into(), ..Default::default() });
        let mut t = text(UiAnchor::Center, [0.0; 2], m.font_size, m.button_width - 2.0 * m.gap);
        t.text = m.reset.clone();
        world.insert(b, t);
        rows.push(r);
    }
    for &r in &rows {
        world.insert(r, ControlsRow { menu });
    }
    rows
}
