//! A game in several languages.
//!
//! The words are in `assets/lang/<tag>.json`, one file for each language ([`words`]), written in
//! the common part of ICU MessageFormat ([`message`]). An element shows a message by its key:
//!
//! ```json
//! {"UiText": {"text": "Play"}, "UiTranslate": {"key": "menu.play"}}
//! ```
//!
//! and one entity says which language is showing: `Language {current}`, or the player's device
//! when that is empty. A button whose action is `language:fr` changes it, and so does
//! [`set_language`]. Code asks for words with [`tr`].
//!
//! Words are for the player. A game's own logic, and anything players' machines must agree on,
//! goes by ids and keys: the words an element shows are written into the world, so two players
//! reading different languages have different `World::hash()`es.

pub mod check;
pub mod message;
pub mod words;

use serde_json::Value;
use velay_core::{
    AssetRoot, EntityId, Input, Language, Schedule, Time, UiButton, UiText, UiTextField, UiTranslate, World,
};

pub use check::{Report, check};
pub use words::{Catalog, TEST_LANGUAGE, Words};

/// What a button's action begins with to change the language: `language:fr`, or `language:` for
/// the device's own.
pub const ACTION: &str = "language:";

/// How often (in ticks) the files are looked at for changes, so edited words show at once.
const LOOK_EVERY: u64 = 30;

/// Adds `lang.translate`, which writes the words on screen after everything else in the tick has
/// had its say. A game with neither `Language` nor `UiTranslate` in it isn't touched.
pub fn add_systems(schedule: &mut Schedule) {
    schedule.add_last("lang.translate", translate);
}

/// The world's `Language` entity, and what it says (the defaults when there is none).
fn setting(world: &World) -> (Option<EntityId>, Language) {
    match world.view::<Language>().iter().next() {
        Some((e, l)) => (Some(e), l.clone()),
        None => (None, Language::default()),
    }
}

/// Runs `f` with the world's words, reading the files first if they haven't been.
fn with_words<R>(world: &mut World, language: &Language, f: impl FnOnce(&mut World, &mut Words) -> R) -> R {
    let root = world.resource::<AssetRoot>().map(|r| r.0.clone());
    let mut words = match world.take_resource::<Words>() {
        Some(w) if w.is(root.as_ref(), &language.folder, &language.source) => w,
        _ => Words::load(root, &language.folder, &language.source),
    };
    let r = f(world, &mut words);
    world.insert_resource(words);
    r
}

/// The language to show: the one chosen, else the device's, else the source; each the nearest
/// the game has.
fn choose(words: &Words, language: &Language, device: &str) -> String {
    let wanted = [language.current.as_str(), if language.current.is_empty() { device } else { "" }];
    wanted.into_iter().find_map(|t| words.nearest(t)).unwrap_or(&language.source).to_string()
}

fn device(world: &World) -> String {
    world.resource::<Input>().map(|i| i.host.language.as_str().to_string()).unwrap_or_default()
}

/// What the last run saw: when it is the same, every word is already right.
#[derive(PartialEq)]
struct Seen {
    version: u64,
    showing: String,
    stamps: [u64; 3],
    buttons: usize,
}

fn seen(world: &World, version: u64, showing: &str) -> Seen {
    Seen {
        version,
        showing: showing.into(),
        stamps: [
            world.view::<UiTranslate>().stamp(),
            world.view::<UiText>().stamp(),
            world.view::<UiTextField>().stamp(),
        ],
        buttons: world.view::<UiButton>().len(),
    }
}

/// The system: takes a press of a `language:` button, picks the language, and writes the words
/// of every [`UiTranslate`].
pub fn translate(world: &mut World) {
    if world.view::<Language>().is_empty() && world.view::<UiTranslate>().is_empty() {
        return;
    }
    let tick = world.resource::<Time>().map_or(0, |t| t.tick);
    let pressed = world.resource::<velay_sim::Events>().and_then(|ev| {
        let action = ev.on_tick(tick, "ui_click").find_map(|e| e.data["action"].as_str()?.strip_prefix(ACTION));
        action.map(String::from)
    });
    if let Some(tag) = pressed {
        set_language(world, &tag);
    }
    let (entity, language) = setting(world);
    let device = device(world);
    with_words(world, &language, |world, words| {
        // A shipped game's files don't change: nothing is read from its disk as it runs.
        let look = velay_assets::watching_files() && tick.is_multiple_of(LOOK_EVERY);
        if look || !words.complete() {
            words.refresh();
        }
        let showing = choose(words, &language, &device);
        // A `Language` set anew has lost what was showing, which the layout goes by.
        let said = entity.is_none() || language.showing == showing;
        if said && world.resource::<Seen>() == Some(&seen(world, words.version, &showing)) {
            return;
        }
        if let Some(e) = entity
            && language.showing != showing
        {
            world.insert(e, Language { showing: showing.clone(), ..language.clone() });
        }
        write(world, words, &showing);
        let now = seen(world, words.version, &showing);
        world.insert_resource(now);
    });
}

/// Writes every [`UiTranslate`]'s words in `tag` into the components that show them. Only what
/// changes is touched, so what is on screen isn't laid out again for nothing.
pub fn write(world: &mut World, words: &Words, tag: &str) {
    let elements: Vec<(EntityId, UiTranslate)> =
        world.view::<UiTranslate>().iter().map(|(e, t)| (e, t.clone())).collect();
    for (e, t) in elements {
        let find = |key: &str, now: &str| {
            if key.is_empty() {
                return None;
            }
            // With no words anywhere, what the game wrote there stands; with nothing written, the
            // key shows, which is easier to notice than a gap.
            let said = words.find(tag, key, &|k| t.values.get(k));
            said.or_else(|| now.is_empty().then(|| key.to_string())).filter(|s| s != now)
        };
        let text = world.get::<UiText>(e);
        if let Some(s) = text.as_ref().and_then(|x| find(&t.key, &x.text)) {
            world.insert(e, UiText { text: s, ..text.unwrap() });
        }
        let button = world.get::<UiButton>(e);
        if let Some(s) = button.as_ref().and_then(|x| find(&t.label, &x.label)) {
            world.insert(e, UiButton { label: s, ..button.unwrap() });
        }
        let field = world.get::<UiTextField>(e);
        if let Some(s) = field.as_ref().and_then(|x| find(&t.placeholder, &x.placeholder)) {
            world.insert(e, UiTextField { placeholder: s, ..field.unwrap() });
        }
    }
}

/// Shows the game in `tag` (`""` = the device's own language) from the next tick.
pub fn set_language(world: &mut World, tag: &str) {
    let (entity, language) = setting(world);
    let e = entity.unwrap_or_else(|| world.spawn());
    if entity.is_none() || language.current != tag {
        world.insert(e, Language { current: tag.into(), ..language });
    }
}

/// The words of `key` in the language showing, with its values filled in:
/// `tr(world, "keys", &[("count", 3.into())])`. A key no file has comes back as it is.
pub fn tr(world: &mut World, key: &str, values: &[(&str, Value)]) -> String {
    let (_, language) = setting(world);
    let device = device(world);
    with_words(world, &language, |_, words| {
        let showing = choose(words, &language, &device);
        let value = |name: &str| values.iter().find(|(n, _)| *n == name).map(|(_, v)| v);
        words.find(&showing, key, &value).unwrap_or_else(|| key.to_string())
    })
}

/// The languages the game has: each one's tag and what it calls itself (`("fr", "Français")`),
/// for a menu of them.
pub fn languages(world: &mut World) -> Vec<(String, String)> {
    let (_, language) = setting(world);
    with_words(world, &language, |_, words| words.languages().map(|c| (c.tag.clone(), c.name.clone())).collect())
}
