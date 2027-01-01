//! A game run in several languages, from files on disk.

use serde_json::json;
use std::path::{Path, PathBuf};
use velay_core::{
    AssetRoot, Input, Language, LanguageTag, Op, Schedule, UiButton, UiText, UiTextField, World, ops::apply_batch,
};

/// A project folder of its own, with these language files.
fn project(name: &str, files: &[(&str, serde_json::Value)]) -> PathBuf {
    let root = std::env::temp_dir().join(format!("velay_lang_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("assets/lang")).unwrap();
    files.iter().for_each(|(tag, v)| put(&root, tag, v));
    root
}

fn put(root: &Path, tag: &str, v: &serde_json::Value) {
    std::fs::write(root.join(format!("assets/lang/{tag}.json")), v.to_string()).unwrap();
}

fn files() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        (
            "en",
            json!({"@name": "English", "play": "Play", "name": "Your name", "keys": "{count, plural, one {# key} other {# keys}}", "late": "Late"}),
        ),
        (
            "fr",
            json!({"@name": "Français", "play": "Jouer", "name": "Votre nom", "keys": "{count, plural, one {# clé} many {# de clés} other {# clés}}"}),
        ),
    ]
}

fn game(root: &Path) -> (World, Schedule) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(AssetRoot(root.to_path_buf()));
    let ops: Vec<Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "lang", "components": {"Language": {}}},
        {"op": "spawn", "name": "play", "components": {"UiText": {"text": "Play"}, "UiButton": {"action": "play"}, "UiTranslate": {"key": "play", "label": "play"}}},
        {"op": "spawn", "name": "keys", "components": {"UiText": {}, "UiTranslate": {"key": "keys", "values": {"count": 1}}}},
        {"op": "spawn", "name": "late", "components": {"UiText": {"text": "Late"}, "UiTranslate": {"key": "late"}}},
        {"op": "spawn", "name": "typed", "components": {"UiText": {"text": "As typed"}, "UiTranslate": {"key": "no.such"}}},
        {"op": "spawn", "name": "gap", "components": {"UiText": {}, "UiTranslate": {"key": "no.such"}}},
        {"op": "spawn", "name": "field", "components": {"UiTextField": {}, "UiTranslate": {"placeholder": "name"}}}
    ]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let mut s = velay_sim::schedule();
    velay_lang::add_systems(&mut s);
    (w, s)
}

fn text(w: &World, name: &str) -> String {
    w.get::<UiText>(w.find(name).unwrap()).unwrap().text
}

fn showing(w: &World) -> String {
    w.view::<Language>().values()[0].showing.clone()
}

fn device(w: &mut World, tag: &str) {
    let mut i = Input::default();
    i.host.language = LanguageTag::new(tag);
    w.insert_resource(i);
}

#[test]
fn a_game_shows_the_devices_language_then_the_players_choice() {
    let root = project("choice", &files());
    let (mut w, mut s) = game(&root);
    s.step(&mut w);
    assert_eq!((showing(&w).as_str(), text(&w, "play").as_str()), ("en", "Play"), "a headless run is in the source");
    device(&mut w, "fr_CA.UTF-8");
    s.step(&mut w);
    assert_eq!((showing(&w).as_str(), text(&w, "play").as_str(), text(&w, "keys").as_str()), ("fr", "Jouer", "1 clé"));
    assert_eq!(w.get::<UiButton>(w.find("play").unwrap()).unwrap().label, "Jouer", "what a screen reader says");
    assert_eq!(w.get::<UiTextField>(w.find("field").unwrap()).unwrap().placeholder, "Votre nom");
    assert_eq!(text(&w, "late"), "Late", "the source stands in for what isn't translated");
    assert_eq!((text(&w, "typed").as_str(), text(&w, "gap").as_str()), ("As typed", "no.such"));
    // A press of a button whose action is language:en.
    velay_sim::events::emit_next(&mut w, "ui_click", None, json!({"action": "language:en"}));
    s.step(&mut w);
    assert_eq!((showing(&w).as_str(), text(&w, "play").as_str()), ("en", "Play"));
    // And back to the device's.
    velay_lang::set_language(&mut w, "");
    s.step(&mut w);
    assert_eq!(text(&w, "play"), "Jouer");
    assert_eq!(velay_lang::tr(&mut w, "keys", &[("count", json!(4))]), "4 clés");
    assert_eq!(velay_lang::languages(&mut w), [("en".into(), "English".into()), ("fr".into(), "Français".to_string())]);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_value_that_changes_changes_the_words_and_nothing_else_is_touched() {
    let root = project("values", &files());
    let (mut w, mut s) = game(&root);
    s.step(&mut w);
    assert_eq!(text(&w, "keys"), "1 key");
    let stamp = |w: &World| w.view::<UiText>().stamp();
    let before = stamp(&w);
    s.step(&mut w);
    assert_eq!(stamp(&w), before, "a still screen isn't written again");
    let ops: Vec<Op> = serde_json::from_value(
        json!([{"op": "patch", "entity": "keys", "component": "UiTranslate", "value": {"values": {"count": 1200}}}]),
    )
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    s.step(&mut w);
    assert_eq!(text(&w, "keys"), "1,200 keys");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_language_set_anew_says_again_what_is_showing() {
    let root = project("anew", &files());
    let (mut w, mut s) = game(&root);
    // The sim may touch a field in any tick, which has the words looked at again anyway.
    w.despawn(w.find("field").unwrap());
    device(&mut w, "fr");
    s.step(&mut w);
    s.step(&mut w);
    assert_eq!(showing(&w), "fr");
    let ops: Vec<Op> = serde_json::from_value(
        json!([{"op": "set", "entity": "lang", "component": "Language", "value": {"fonts": {"ja": ["x.ttf"]}}}]),
    )
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    s.step(&mut w);
    assert_eq!(showing(&w), "fr", "the words are still French, so the layout's rules must be");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn edited_words_show_while_the_game_runs() {
    let root = project("edited", &files());
    let (mut w, mut s) = game(&root);
    s.step(&mut w);
    put(&root, "de", &json!({"play": "Spielen"}));
    velay_lang::set_language(&mut w, "de");
    (0..31).for_each(|_| s.step(&mut w));
    assert_eq!(text(&w, "play"), "Spielen");
    std::fs::remove_file(root.join("assets/lang/de.json")).unwrap();
    (0..31).for_each(|_| s.step(&mut w));
    assert_eq!((showing(&w).as_str(), text(&w, "play").as_str()), ("en", "Play"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_world_with_nothing_to_translate_is_left_alone() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.spawn();
    let mut s = velay_sim::schedule();
    velay_lang::add_systems(&mut s);
    s.step(&mut w);
    assert!(w.resource::<velay_lang::Words>().is_none() && w.view::<Language>().is_empty());
}

#[test]
fn the_check_finds_what_a_translation_lacks() {
    let root = project(
        "check",
        &[
            ("en", json!({"a": "A", "b": "Hi {name}", "keys": "{n, plural, one {# key} other {# keys}}"})),
            ("pl", json!({"b": "Cześć {imie}", "keys": "{n, plural, one {# klucz} other {# kluczy}}", "old": "Stary"})),
        ],
    );
    let words = velay_lang::Words::load(Some(root.clone()), "assets/lang", "en");
    let all = velay_lang::check(&words);
    assert!(all[0].tag == "en" && all[0].wrong.is_empty() && all[0].missing.is_empty(), "{all:#?}");
    let pl = &all[1];
    assert_eq!((pl.missing.join(","), pl.extra.join(",")), ("a".into(), "old".into()));
    let wrong = |key: &str, why: &str| pl.wrong.iter().any(|(k, w)| k == key && w.contains(why));
    assert!(wrong("b", "{imie} isn't in") && wrong("b", "leaves out {name}"), "{pl:#?}");
    assert!(wrong("keys", "few") && wrong("keys", "many"), "{pl:#?}");
    std::fs::remove_dir_all(root).unwrap();
}
