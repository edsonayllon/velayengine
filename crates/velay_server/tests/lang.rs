//! `lang.check` over a project with a good translation, a careless one and one with no font.

use serde_json::{Value, json};
use velay_core::{Game, Schedule};
use velay_server::{Engine, Project};

const GAME: Game = Game { name: "words", setup: velay_sim::setup, schedule };

fn schedule() -> Schedule {
    let mut s = velay_sim::schedule();
    velay_lang::add_systems(&mut s);
    s
}

fn project(name: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("velay_lang_check_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("assets/lang")).unwrap();
    root
}

#[test]
fn a_check_finds_gaps_missing_fonts_and_words_that_do_not_fit() {
    let root = project("gaps");
    let put =
        |tag: &str, v: Value| std::fs::write(root.join(format!("assets/lang/{tag}.json")), v.to_string()).unwrap();
    let engine = Engine::new(GAME, Some(Project::create(&root, "words").unwrap())).unwrap();
    let e = engine.call("lang.check", json!({})).unwrap_err().to_string();
    assert!(e.contains("assets/lang/en.json"), "{e}");

    put("en", json!({"play": "Play", "score": "Score {n}"}));
    put("fr", json!({"play": "Jouer", "score": "Score {n}"}));
    put("de", json!({"play": "Spiel jetzt sofort beginnen", "score": "Punkte"}));
    put("ja", json!({"play": "遊ぶ"}));
    engine
        .call(
            "world.apply_ops",
            json!({"ops": [
                {"op": "spawn", "name": "button", "components": {"UiPanel": {"size": [120, 50]}, "UiButton": {"action": "play"}}},
                {"op": "spawn", "name": "label", "components": {"UiText": {"text": "Play", "font_size": 28}, "UiTranslate": {"key": "play"}, "Parent": {"entity": "button"}}},
                {"op": "spawn", "name": "typed", "components": {"UiText": {"text": "Typed in", "anchor": "top"}}},
                {"op": "spawn", "name": "typo", "components": {"UiText": {"text": "7", "anchor": "bottom"}, "UiTranslate": {"key": "scoer"}}}
            ]}),
        )
        .unwrap();
    let r = engine.call("lang.check", json!({})).unwrap();
    let of = |tag: &str| r["languages"].as_array().unwrap().iter().find(|l| l["tag"] == tag).unwrap().clone();
    assert_eq!(r["ok"], false);
    assert_eq!(of("fr"), json!({"tag": "fr", "name": "fr", "messages": 2}), "nothing to say");
    let de = of("de");
    assert_eq!(
        (&de["screen"][0]["kind"], &de["screen"][0]["name"]),
        (&json!("overflows_parent"), &json!("label")),
        "{de}"
    );
    assert!(de["wrong"][0]["why"].as_str().unwrap().contains("{n}"), "{de}");
    let ja = of("ja");
    assert_eq!(ja["missing"], json!(["score"]));
    assert!(ja["no_font_for"]["fix"].as_str().unwrap().contains("Noto Sans JP"), "{ja}");
    assert_eq!(r["unknown_keys"], json!([{"entity": "typo", "key": "scoer"}]));
    assert_eq!(r["without_a_key"], json!([{"entity": "typed", "text": "Typed in"}]));
    // The world itself is as it was.
    let q = engine.call("world.query", json!({"entity": "label", "components": ["UiText"]})).unwrap().to_string();
    assert!(q.contains("\"Play\"") && !q.contains("beginnen"), "{q}");

    let one = engine.call("lang.check", json!({"languages": ["fr"]})).unwrap();
    assert_eq!(one["languages"].as_array().unwrap().len(), 1);
    assert!(
        engine.call("lang.check", json!({"languages": ["xx"]})).unwrap_err().to_string().contains("de, en, fr, ja")
    );

    // A session plays in the language it is told to.
    engine
        .call(
            "world.apply_ops",
            json!({"ops": [{"op": "spawn", "name": "language", "components": {"Language": {"current": "fr"}}}]}),
        )
        .unwrap();
    engine.call("sim.step", json!({"ticks": 1})).unwrap();
    let q =
        engine.call("world.query", json!({"session": "play", "entity": "label", "components": ["UiText"]})).unwrap();
    assert!(q.to_string().contains("Jouer"), "{q}");
    std::fs::remove_dir_all(root).unwrap();
}
