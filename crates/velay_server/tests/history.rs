//! Approved values, history steps and `world.bisect`, through the engine's JSON methods.

use serde_json::{Value, json};
use velay_core::Game;
use velay_server::{Engine, Project};

fn project(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("velay_history_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    Project::create(&dir, "t").unwrap();
    dir
}

fn open(dir: &std::path::Path) -> Engine {
    Engine::new(Game::empty(), Some(Project::open(dir).unwrap())).unwrap()
}

fn apply(e: &Engine, ops: Value) -> Value {
    e.call("world.apply_ops", json!({"ops": ops})).unwrap()
}

#[test]
fn approved_value_is_refused_in_a_new_session() {
    let dir = project("approved");
    {
        let e = open(&dir);
        apply(
            &e,
            json!([{"op": "spawn", "name": "beam", "components": {
                "Beam": {"gain": 1.76, "width": 0.2},
                "Approved": {"locks": [{"component": "Beam", "path": "/gain", "evidence": "owner confirmed on Quest 3",
                    "reason": "1.76 is as loud as it gets without clipping on the headset"}]}
            }}]),
        );
        // `at` and `by` come from the server clock and the op's author when left out.
        let q = e.call("world.query", json!({"entities": ["beam"], "components": ["Approved"]})).unwrap();
        let lock = &q["entities"][0]["components"]["Approved"]["locks"][0];
        assert_eq!(lock["by"], "agent");
        assert!(lock["at"].as_str().unwrap().ends_with('Z'), "stamped: {lock}");
    }

    // A new session (a fresh engine on the same project) doesn't remember the approval; the
    // world does.
    let e = open(&dir);
    let change = json!({"ops": [{"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 2.4}}],
        "author": "agent-2"});
    let err = format!("{:#}", e.call("world.apply_ops", change.clone()).unwrap_err());
    for want in ["\"beam\"", "/gain", "approved by agent", "without clipping on the headset", "Quest 3", "override"] {
        assert!(err.contains(want), "{want:?} missing from: {err}");
    }
    assert!(err.contains("nothing was applied"));

    // Unlocked fields still change freely.
    apply(&e, json!([{"op": "patch", "entity": "beam", "component": "Beam", "value": {"width": 0.3}}]));
    // A session patch is a scratch copy that never reaches the trunk: not enforced.
    e.call("sim.reset", json!({"session": "s"})).unwrap();
    let mut s = change.clone();
    s["session"] = json!("s");
    e.call("world.apply_ops", s).unwrap();

    // An override needs a reason ...
    let mut bad = change.clone();
    bad["override"] = json!({"reason": "  "});
    assert!(format!("{:#}", e.call("world.apply_ops", bad).unwrap_err()).contains("non-empty reason"));
    // ... and with one the change lands and the log says why.
    let mut ok = change.clone();
    ok["override"] = json!({"reason": "owner asked for louder after the new speakers"});
    let r = e.call("world.apply_ops", ok).unwrap();
    assert_eq!(r["override"]["reason"], "owner asked for louder after the new speakers");
    let q = e.call("world.query", json!({"entities": ["beam"], "components": ["Beam"]})).unwrap();
    assert_eq!(q["entities"][0]["components"]["Beam"]["gain"], json!(2.4));
    let log = e.call("world.log", json!({})).unwrap();
    let last = log["entries"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["author"], "agent-2");
    assert_eq!(last["override"]["reason"], "owner asked for louder after the new speakers");
    assert!(last["override"]["broke"][0].as_str().unwrap().contains("/gain"));
    // Undoing it changes the locked value again, so it needs an override too.
    assert!(format!("{:#}", e.call("world.undo", json!({})).unwrap_err()).contains("/gain"));

    // The record survives a restart (it is in ops.jsonl).
    drop(e);
    let e = open(&dir);
    let text = std::fs::read_to_string(dir.join(".velay/ops.jsonl")).unwrap();
    assert!(text.contains("owner asked for louder after the new speakers"));

    // Removing the approval itself is refused like any other change to it.
    let rm = json!({"ops": [{"op": "remove", "entity": "beam", "component": "Approved"}]});
    assert!(e.call("world.apply_ops", rm).is_err());
}

#[test]
fn merges_respect_approved_values() {
    let dir = project("merge");
    let e = open(&dir);
    apply(
        &e,
        json!([{"op": "spawn", "name": "beam", "components": {"Beam": {"gain": 1.76},
            "Approved": {"locks": [{"component": "Beam", "path": "/gain", "reason": "tuned on device"}]}}}]),
    );
    e.call("world.branch", json!({"name": "loud"})).unwrap();
    e.call(
        "world.apply_ops",
        json!({"branch": "loud", "override": {"reason": "trying louder"}, "ops": [
            {"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 3.0}},
            {"op": "spawn", "name": "lamp"}]}),
    )
    .unwrap();
    let r = e.call("world.merge", json!({"name": "loud", "keep": true})).unwrap();
    assert_eq!(r["applied"], 1);
    assert!(r["conflicts"][0]["reason"].as_str().unwrap().contains("tuned on device"), "{r}");
    let r =
        e.call("world.merge", json!({"name": "loud", "override": {"reason": "owner picked the loud branch"}})).unwrap();
    assert_eq!(r["conflicts"].as_array().unwrap().len(), 0, "{r}");
}

fn hash(e: &Engine) -> String {
    e.trunk().world.hash()
}

#[test]
fn steps_rewind_and_replay_exactly() {
    let dir = project("steps");
    let e = open(&dir);
    apply(&e, json!([{"op": "spawn", "name": "tower", "components": {"Transform": {"scale": 1}}}]));
    apply(&e, json!([{"op": "spawn", "name": "tree"}]));
    let s1 = e
        .call("history.step", json!({"request": "a tower and a tree", "summary": "added a tower and a tree"}))
        .unwrap();
    assert_eq!((s1["id"].as_u64(), s1["first"].as_u64(), s1["last"].as_u64()), (Some(1), Some(1), Some(2)));
    assert_eq!(s1["hash"], hash(&e));
    let h1 = hash(&e);

    apply(&e, json!([{"op": "patch", "entity": "tower", "component": "Transform", "value": {"scale": 2}}]));
    apply(&e, json!([{"op": "despawn", "entity": "tree"}, {"op": "rename", "entity": "tower", "name": "keep"}]));
    let s2 = e.call("history.step", json!({"request": "taller, no tree", "summary": "doubled the tower, removed the tree", "cost": "3 credits"})).unwrap();
    assert_eq!((s2["first"].as_u64(), s2["last"].as_u64(), s2["ops"].as_u64()), (Some(3), Some(5), Some(3)));
    let h2 = hash(&e);
    apply(&e, json!([{"op": "spawn", "name": "tree", "components": {"Tags": ["new"]}}]));
    let s3 = e.call("history.step", json!({"summary": "planted a new tree"})).unwrap();
    assert_eq!(s3["request"], "on its own");
    let h3 = hash(&e);

    let list = e.call("history.list", json!({"since": 2})).unwrap();
    assert_eq!(list["steps"].as_array().unwrap().len(), 2);
    assert_eq!(list["next"], 4);
    let at = |e: &Engine| e.call("history.list", json!({})).unwrap()["at"].as_u64();
    assert_eq!(at(&e), Some(3), "the newest");
    assert_eq!(list["steps"][0]["cost"], "3 credits");

    // Back to step 1 for real: the same hash as when it was recorded.
    let r = e.call("history.goto", json!({"step": 1})).unwrap();
    assert_eq!(r["hash_matches"], true, "{r}");
    assert_eq!(hash(&e), h1);
    assert_eq!((at(&e), &r["code_matches"]), (Some(1), &json!(true)));
    // Forward again to step 3 (the goto itself is in the log, so this rewinds through it).
    let r = e.call("history.goto", json!({"step": 3})).unwrap();
    assert_eq!(r["hash_matches"], true, "{r}");
    assert_eq!(hash(&e), h3);

    // Steps persist, and a fresh engine rewinds through ops it only has on disk.
    drop(e);
    let e = open(&dir);
    let list = e.call("history.list", json!({})).unwrap();
    assert_eq!(list["total"], 3);
    let r = e.call("history.goto", json!({"step": 2})).unwrap();
    assert_eq!(r["hash_matches"], true, "{r}");
    assert_eq!(hash(&e), h2);
    drop(e);
    let e = open(&dir);
    assert_eq!(at(&e), Some(2), "where it stands outlasts a restart");
    let r = e.call("history.goto", json!({"step": 2})).unwrap();
    assert_eq!(r["applied"], 0);

    assert!(format!("{:#}", e.call("history.goto", json!({"step": 9})).unwrap_err()).contains("no step 9"));
    assert!(e.call("history.step", json!({})).is_err(), "a step needs a summary");

    // Work after going back doesn't move it; closing it as a step does.
    apply(&e, json!([{"op": "spawn", "name": "well"}]));
    assert_eq!(at(&e), Some(2));
    e.call("history.step", json!({"summary": "dug a well"})).unwrap();
    assert_eq!(at(&e), Some(4));

    // A turn that only talked is recorded, and says it changed nothing.
    e.call("history.step", json!({"request": "thanks", "summary": "You're welcome."})).unwrap();
    let list = e.call("history.list", json!({"since": 4})).unwrap();
    assert_eq!((&list["steps"][0]["changed"], &list["steps"][1]["changed"]), (&json!(true), &json!(false)), "{list}");
}

#[test]
fn goto_respects_approved_values() {
    let dir = project("goto_lock");
    let e = open(&dir);
    apply(&e, json!([{"op": "spawn", "name": "beam", "components": {"Beam": {"gain": 1.0}}}]));
    e.call("history.step", json!({"summary": "a beam"})).unwrap();
    apply(
        &e,
        json!([{"op": "set", "entity": "beam", "component": "Beam", "value": {"gain": 1.76}},
               {"op": "set", "entity": "beam", "component": "Approved", "value": {"locks": [
                   {"component": "Beam", "path": "/gain", "reason": "owner picked it"}]}}]),
    );
    e.call("history.step", json!({"summary": "tuned and approved"})).unwrap();
    let err = format!("{:#}", e.call("history.goto", json!({"step": 1})).unwrap_err());
    assert!(err.contains("owner picked it"), "{err}");
    let r =
        e.call("history.goto", json!({"step": 1, "override": {"reason": "owner wants the old beam back"}})).unwrap();
    assert_eq!(r["hash_matches"], true);
}

/// Twenty ops; op 10 sets the player's score negative, which the playtest forbids.
fn seeded(name: &str) -> Engine {
    let e = open(&project(name));
    apply(&e, json!([{"op": "spawn", "name": "player", "components": {"Score": {"value": 0}}}]));
    for i in 2..=20 {
        let op = match i {
            10 => json!({"op": "patch", "entity": "player", "component": "Score", "value": {"value": -1}}),
            2 => json!({"op": "spawn", "name": "prop", "components": {"Prop": {"n": 2}}}),
            i if i % 3 == 0 => json!({"op": "patch", "entity": "player", "component": "Speed", "value": {"v": i}}),
            i => json!({"op": "patch", "entity": "prop", "component": "Prop", "value": {"n": i}}),
        };
        apply(&e, json!([op]));
        if i % 5 == 0 {
            e.call("history.step", json!({"request": format!("change {i}"), "summary": format!("ops up to {i}")}))
                .unwrap();
        }
    }
    e
}

fn score_test() -> Value {
    json!([{"ticks": 1, "expect": [{"entity": "player", "component": "Score", "path": "/value", "op": ">=", "value": 0}]}])
}

#[test]
fn bisect_names_the_seeded_regression() {
    let e = seeded("bisect");
    assert_eq!(e.trunk().head(), 21);
    let before = hash(&e);
    let r = e.call("world.bisect", json!({"steps": score_test()})).unwrap();
    assert_eq!(r["first_bad"]["seq"], 10, "{r:#}");
    assert_eq!(r["last_good"], 9);
    assert_eq!(r["first_bad"]["op"]["value"]["value"], -1);
    assert_eq!(r["first_bad"]["author"], "agent");
    assert_eq!(r["first_bad"]["step"]["id"], 2, "op 10 is in the step covering ops 6..=10");
    assert!(r["tested"].as_u64().unwrap() <= 10, "a binary search, not a scan: {}", r["tested"]);
    // The trunk is untouched and the scratch branches and sessions are gone.
    assert_eq!(hash(&e), before);
    assert_eq!(e.trunk().head(), 21);
    assert_eq!(e.call("world.branches", json!({})).unwrap(), json!([]));
    let status = e.call("engine.status", json!({})).unwrap();
    assert!(status["sessions"].as_array().unwrap().iter().all(|s| !s["name"].as_str().unwrap().starts_with("bisect")));

    // An explicit good seq gives the same answer.
    let r = e.call("world.bisect", json!({"steps": score_test(), "good": 3})).unwrap();
    assert_eq!(r["first_bad"]["seq"], 10, "{r:#}");
    // A good that isn't good is reported.
    let r = e.call("world.bisect", json!({"steps": score_test(), "good": 12})).unwrap();
    assert_eq!(r["good_fails"], true);
}

#[test]
fn bisect_reports_nothing_to_do_and_hopeless_cases() {
    let e = seeded("bisect_edges");
    let pass =
        json!([{"ticks": 1, "expect": [{"entity": "prop", "component": "Prop", "path": "/n", "op": ">", "value": 0}]}]);
    let r = e.call("world.bisect", json!({"steps": pass})).unwrap();
    assert_eq!(r["nothing_to_bisect"], true, "{r}");
    assert_eq!(r["tested"], 1);

    let never = json!([{"ticks": 1, "expect": [{"entity": "ghost", "component": "Transform", "op": "exists"}]}]);
    let r = e.call("world.bisect", json!({"steps": never})).unwrap();
    assert_eq!(r["fails_at_earliest"], true, "{r}");
    assert_eq!(r["earliest_seq"], 0);
    assert!(r["first_bad"].is_null());

    assert!(e.call("world.bisect", json!({})).is_err());
}
