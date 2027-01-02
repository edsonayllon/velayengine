//! Typing on a device with no keys of its own. The game draws its text fields itself, and a
//! system opens its on-screen keyboard only for one of its own, so each host lays a real field
//! over the game's (the web) or beside the keyboard (Android, iOS) and the two are kept the same:
//! what the player types comes in as [`velay_core::TextEdit`]s, and [`Mirror`] says what the
//! system's field must show in turn.

use serde::Serialize;
use std::sync::Mutex;
use velay_core::{EntityId, TextEdit, TextStep, UiTextField, World};

/// What a system's own field needs to know of the game's.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Field {
    /// The field's entity.
    pub id: u64,
    /// What it holds.
    pub value: String,
    /// Shown while it is empty.
    pub hint: String,
    /// The most characters it takes (0: no limit).
    pub max: u32,
    /// What the keyboard writes in capitals: `characters`, `words`, `sentences` or `none`.
    pub caps: &'static str,
    /// The keyboard's Return: `go` where it does something, else `done`.
    pub enter: &'static str,
}

impl Field {
    fn of(e: EntityId, f: &UiTextField) -> Field {
        Field {
            id: e.0,
            value: f.value.clone(),
            hint: f.placeholder.clone(),
            max: f.max_len,
            caps: match f.filter.as_str() {
                "upper" | "upper_alnum" => "characters",
                "name" => "words",
                "alnum" => "none",
                _ => "sentences",
            },
            enter: if f.submit_action.is_empty() { "done" } else { "go" },
        }
    }
}

/// The field being typed in.
pub fn focused(world: &World) -> Option<Field> {
    world.view::<UiTextField>().iter().find(|(_, f)| f.focused).map(|(e, f)| Field::of(e, f))
}

/// The fields on show, each with the part of the screen it can be tapped on, in pixels. One with
/// something else lying over its middle is left out: a tap there is for what covers it.
pub fn shown(world: &mut World, screen: [f32; 2]) -> Vec<(Field, [f32; 4])> {
    if world.view::<UiTextField>().is_empty() {
        return Vec::new();
    }
    let layout = velay_sim::ui_layout(world, screen);
    let mut out = Vec::new();
    for (e, f) in world.view::<UiTextField>().iter() {
        let Some(el) = layout.get(e).filter(|el| el.drawn()) else { continue };
        let Some(r) = el.clip.map_or(Some(el.rect), |c| velay_ui::intersect(c, el.rect)) else { continue };
        let over = layout.hit(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0);
        if over.is_some_and(|o| within(&layout, o, e)) {
            out.push((Field::of(e, f), r));
        }
    }
    out
}

/// Whether `e` is `root` or something drawn in it.
fn within(layout: &velay_ui::Layout, e: EntityId, root: EntityId) -> bool {
    let mut at = Some(e);
    while let Some(x) = at {
        if x == root {
            return true;
        }
        at = layout.get(x).and_then(|el| el.parent);
    }
    false
}

/// What the player typed since the game last asked, from whichever thread the host hears it on.
static EDITS: Mutex<Vec<TextEdit>> = Mutex::new(Vec::new());

/// Takes an edit from the host, for the next tick.
pub fn push(edit: TextEdit) {
    EDITS.lock().unwrap_or_else(|e| e.into_inner()).push(edit);
}

/// Everything typed since the last call.
pub fn take() -> Vec<TextEdit> {
    std::mem::take(&mut *EDITS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether something was typed that the game has yet to hear of.
pub fn waiting() -> bool {
    !EDITS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// An edit as a host tells of it: `step` is `focus`, `typed`, `submit` or `leave`.
pub fn edit(id: u64, step: &str, value: &str) -> Option<TextEdit> {
    let step = match step {
        "focus" => TextStep::Focus,
        "typed" => TextStep::Typed,
        "submit" => TextStep::Submit,
        "leave" => TextStep::Leave,
        _ => return None,
    };
    Some(TextEdit { field: EntityId(id), value: value.into(), step })
}

/// What the system's one field must do to follow the game's.
#[derive(Debug, PartialEq)]
pub enum Follow {
    /// Open the keyboard for this field (or go on to it from another).
    Open(Field),
    /// Show this text: the game keeps something else than was typed.
    Show(String),
    /// Put the keyboard away.
    Close,
}

impl Follow {
    /// The same as JSON for a host in another language: `{type: "text_field", field}` opens it,
    /// with `field` null closes it, and `{type: "text_show", value}`.
    pub fn json(&self) -> serde_json::Value {
        match self {
            Follow::Open(f) => serde_json::json!({"type": "text_field", "field": f}),
            Follow::Show(v) => serde_json::json!({"type": "text_show", "value": v}),
            Follow::Close => serde_json::json!({"type": "text_field", "field": null}),
        }
    }
}

/// Follows the field being typed in, for a host with one system field at a time.
#[derive(Default)]
pub struct Mirror {
    /// The field the keyboard is open for, and the text the system's field shows.
    open: Option<(u64, String)>,
}

impl Mirror {
    /// What the player did in the system's field, before the game hears of it.
    pub fn heard(&mut self, edit: &TextEdit) {
        match edit.step {
            TextStep::Focus | TextStep::Typed => {
                if let Some((_, shown)) = self.open.as_mut().filter(|(id, _)| *id == edit.field.0) {
                    *shown = edit.value.clone();
                }
            }
            // The system has put its field away itself.
            TextStep::Submit | TextStep::Leave => {
                self.open.take_if(|(id, _)| *id == edit.field.0);
            }
        }
    }

    /// What to do after a tick that left `field` being typed in.
    pub fn follow(&mut self, field: Option<Field>) -> Option<Follow> {
        match (field, &mut self.open) {
            (None, None) => None,
            (None, open) => {
                *open = None;
                Some(Follow::Close)
            }
            (Some(f), Some((id, shown))) if *id == f.id => {
                if *shown == f.value {
                    return None;
                }
                *shown = f.value.clone();
                Some(Follow::Show(f.value))
            }
            (Some(f), open) => {
                *open = Some((f.id, f.value.clone()));
                Some(Follow::Open(f))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::{Input, UiPanel};

    #[test]
    fn a_system_field_follows_the_games() {
        let mut w = World::new();
        velay_sim::setup(&mut w);
        let mut s = velay_sim::schedule();
        let e = w.spawn();
        w.insert(e, UiPanel { size: [200.0, 40.0], color: [1.0; 4], ..Default::default() });
        let code = UiTextField {
            max_len: 4,
            filter: "upper_alnum".into(),
            submit_action: "join".into(),
            ..Default::default()
        };
        w.insert(e, code);
        let mut m = Mirror::default();
        let mut tell = |w: &mut World, m: &mut Mirror, step: &str, value: &str| {
            let edits: Vec<_> = (!step.is_empty()).then(|| edit(e.0, step, value).unwrap()).into_iter().collect();
            edits.iter().for_each(|x| m.heard(x));
            w.insert_resource(Input { screen: [800.0, 600.0], text_edits: edits, ..Default::default() });
            s.step(w);
            m.follow(focused(w))
        };
        assert_eq!(tell(&mut w, &mut m, "", ""), None);
        let Some(Follow::Open(f)) = tell(&mut w, &mut m, "focus", "") else { panic!("the keyboard opens") };
        assert_eq!((f.id, f.caps, f.enter, f.max), (e.0, "characters", "go", 4));
        assert_eq!(tell(&mut w, &mut m, "typed", "AB"), None, "both show it already");
        assert_eq!(tell(&mut w, &mut m, "typed", "AB-cde"), Some(Follow::Show("ABCD".into())), "the game's rules hold");
        assert_eq!(tell(&mut w, &mut m, "submit", "ABCD"), None, "the system's field is away already");
        assert!(focused(&w).is_none());
        assert!(velay_sim::drain_events(&mut w).iter().any(|x| x.kind == "ui_submit" && x.data["value"] == "ABCD"));
        tell(&mut w, &mut m, "focus", "ABCD");
        assert_eq!(tell(&mut w, &mut m, "leave", "ABCD"), None);
        assert!(focused(&w).is_none(), "the next tap opens the keyboard again");
        tell(&mut w, &mut m, "focus", "ABCD");
        let mut f = w.get::<UiTextField>(e).unwrap();
        f.focused = false;
        w.insert(e, f);
        assert_eq!(tell(&mut w, &mut m, "", ""), Some(Follow::Close), "the game let go of it");
    }

    #[test]
    fn a_covered_field_is_no_place_to_type() {
        let mut w = World::new();
        velay_sim::setup(&mut w);
        let e = w.spawn();
        w.insert(e, UiPanel { size: [200.0, 40.0], color: [1.0; 4], ..Default::default() });
        w.insert(e, UiTextField::default());
        let seen = shown(&mut w, [800.0, 600.0]);
        assert!(seen.len() == 1 && seen[0].1[2] > 0.0);
        let over = w.spawn();
        w.insert(over, UiPanel { size: [800.0, 600.0], color: [1.0; 4], z: 10, ..Default::default() });
        assert!(shown(&mut w, [800.0, 600.0]).is_empty());
    }
}
