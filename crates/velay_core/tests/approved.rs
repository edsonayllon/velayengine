use serde_json::json;
use velay_core::history::{diff_ops, seek};
use velay_core::*;

fn ops(v: serde_json::Value) -> Vec<Op> {
    serde_json::from_value(v).unwrap()
}

/// A trunk with a beam whose gain the owner approved.
fn approved_beam() -> OpLog {
    let mut log = OpLog::new(World::new());
    log.commit(
        "t",
        &ops(json!([{"op": "spawn", "name": "beam", "components": {
            "Beam": {"gain": 1.76, "color": "gold"},
            "Approved": {"locks": [{"component": "Beam", "path": "/gain", "by": "owner", "at": "2026-11-08T14:02:00Z",
                "evidence": "owner confirmed on Quest 3", "reason": "loudest without clipping on the headset"}]}
        }}])),
    )
    .unwrap();
    log
}

fn err_text(e: OpError) -> String {
    format!("{:#}", anyhow::Error::from(e))
}

#[test]
fn locked_value_is_refused_with_the_reason() {
    let mut log = approved_beam();
    let before = log.world.hash();
    let err =
        log.commit("t", &ops(json!([{"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 2.0}}])));
    let msg = err_text(err.unwrap_err());
    for want in
        ["\"beam\"", "/gain", "owner", "2026-11-08T14:02:00Z", "loudest without clipping", "Quest 3", "override"]
    {
        assert!(msg.contains(want), "{want:?} missing from: {msg}");
    }
    assert!(msg.contains("from 1.76 to 2.0"), "{msg}");
    assert_eq!(log.world.hash(), before, "a refused batch changes nothing");
    assert_eq!(log.head(), 2);
}

#[test]
fn unlocked_changes_still_land() {
    let mut log = approved_beam();
    // Another field of the locked component, and the locked value set to what it already is.
    log.commit("t", &ops(json!([{"op": "patch", "entity": "beam", "component": "Beam", "value": {"color": "red"}}])))
        .unwrap();
    log.commit("t", &ops(json!([{"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 1.76}}])))
        .unwrap();
    // Adding a lock needs no override.
    log.commit(
        "t",
        &ops(json!([{"op": "set", "entity": "beam", "component": "Approved", "value": {"locks": [
            {"component": "Beam", "path": "/gain", "by": "owner", "at": "2026-11-08T14:02:00Z",
                "evidence": "owner confirmed on Quest 3", "reason": "loudest without clipping on the headset"},
            {"component": "@name", "reason": "scripts refer to it"}
        ]}}])),
    )
    .unwrap();
    // ... and then the name is locked too.
    let err = log.commit("t", &ops(json!([{"op": "rename", "entity": "beam", "name": "laser"}]))).unwrap_err();
    assert!(err_text(err).contains("scripts refer to it"));
}

#[test]
fn every_way_around_a_lock_is_refused() {
    let attempts = [
        json!({"op": "set", "entity": "beam", "component": "Beam", "value": {"color": "gold"}}),
        json!({"op": "remove", "entity": "beam", "component": "Beam"}),
        json!({"op": "despawn", "entity": "beam"}),
        json!({"op": "remove", "entity": "beam", "component": "Approved"}),
        json!({"op": "set", "entity": "beam", "component": "Approved", "value": {"locks": []}}),
        json!({"op": "patch", "entity": "beam", "component": "Approved", "value": {"locks": [
            {"component": "Beam", "path": "/gain", "by": "owner", "at": "2026-11-08T14:02:00Z",
                "evidence": "owner confirmed on Quest 3", "reason": "edited"}]}}),
    ];
    for a in attempts {
        let mut log = approved_beam();
        let err = log.commit("t", &ops(json!([a.clone()]))).unwrap_err();
        assert!(matches!(err.root(), OpError::Locked(_)), "{a} should be refused, got {}", err_text(err));
    }
    // A later op in the batch can't sneak past: the whole batch rolls back.
    let mut log = approved_beam();
    let before = log.world.hash();
    let batch = ops(json!([
        {"op": "spawn", "name": "other"},
        {"op": "remove", "entity": "beam", "component": "Approved"},
    ]));
    assert!(log.commit("t", &batch).is_err());
    assert_eq!(log.world.hash(), before);
    assert!(log.world.find("other").is_none());
}

#[test]
fn override_lands_and_is_recorded() {
    let mut log = approved_beam();
    let batch = ops(json!([
        {"op": "spawn", "name": "unrelated"},
        {"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 2.0}},
    ]));
    log.commit_with("agent-7", &batch, Some("owner asked for louder on 2026-11-09")).unwrap();
    let beam = log.world.find("beam").unwrap();
    assert_eq!(log.world.get_json(beam, "Beam").unwrap()["gain"], json!(2.0));
    let last = log.entries.last().unwrap();
    assert_eq!(last.author, "agent-7");
    let o = last.overrode.as_ref().expect("the override is on the entry that broke the lock");
    assert_eq!(o.reason, "owner asked for louder on 2026-11-09");
    assert!(o.broke[0].contains("/gain"));
    assert!(log.entries[log.entries.len() - 2].overrode.is_none(), "ops that broke nothing record nothing");
    // It survives the log's JSON form (ops.jsonl), under the key `override`.
    let line = serde_json::to_value(last).unwrap();
    assert_eq!(line["override"]["reason"], "owner asked for louder on 2026-11-09");
}

#[test]
fn approvals_must_hold_up() {
    let mut log = OpLog::new(World::new());
    for (bad, why) in [
        (json!({"locks": [{"component": "Beam", "path": "/gain"}]}), "no reason"),
        (json!({"locks": [{"component": "Beam", "path": "gain", "reason": "r"}]}), "JSON pointer"),
        (json!({"locks": [{"path": "/gain", "reason": "r"}]}), "no component"),
        (json!({"locks": [{"component": "Beam", "reason": "r", "colour": 1}]}), "unknown field"),
    ] {
        let err =
            log.commit("t", &ops(json!([{"op": "spawn", "name": "x", "components": {"Approved": bad}}]))).unwrap_err();
        assert!(err_text(err).contains(why), "expected {why:?}");
    }
}

#[test]
fn merge_turns_lock_breaks_into_conflicts() {
    let mut trunk = approved_beam();
    let mut branch = trunk.fork("feature");
    branch
        .log
        .commit_with(
            "b",
            &ops(json!([
                {"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 3.0}},
                {"op": "spawn", "name": "lamp"},
            ])),
            Some("trying it out on a branch"),
        )
        .unwrap();
    let report = trunk.merge(&branch, "merge");
    assert_eq!(report.applied, 1, "the lamp lands");
    assert_eq!(report.conflicts.len(), 1);
    assert!(report.conflicts[0].reason.contains("loudest without clipping"), "{}", report.conflicts[0].reason);
    let beam = trunk.world.find("beam").unwrap();
    assert_eq!(trunk.world.get_json(beam, "Beam").unwrap()["gain"], json!(1.76));

    let mut trunk2 = approved_beam();
    let report = trunk2.merge_with(&branch, "merge", Some("owner approved 3.0"));
    assert_eq!((report.applied, report.conflicts.len()), (2, 0));
}

#[test]
fn seek_and_diff_rebuild_past_worlds_exactly() {
    let mut log = OpLog::new(World::new());
    let mut hashes = vec![(log.head(), log.world.hash())];
    for batch in [
        json!([{"op": "spawn", "name": "a", "components": {"Transform": {"translation": [1, 0, 0]}}}]),
        json!([{"op": "spawn", "name": "b", "components": {"Score": {"v": 1}}}, {"op": "rename", "entity": "a", "name": "c"}]),
        json!([{"op": "patch", "entity": "b", "component": "Score", "value": {"v": 2}}, {"op": "despawn", "entity": "c"}]),
        json!([{"op": "spawn", "name": "c"}, {"op": "remove", "entity": "b", "component": "Score"}]),
    ] {
        log.commit("t", &ops(batch)).unwrap();
        hashes.push((log.head(), log.world.hash()));
    }
    let head = log.head();
    for (h, want) in &hashes {
        let mut w = log.world.clone();
        seek(&mut w, &log.entries, head, *h).unwrap();
        assert_eq!(&w.hash(), want, "rewound to head {h}");
        // diff_ops turns the present into that past through ordinary ops.
        let mut present = log.world.clone();
        velay_core::ops::apply_batch(&mut present, &diff_ops(&log.world, &w)).unwrap();
        assert_eq!(&present.hash(), want, "diff to head {h}");
        // And forward again.
        seek(&mut w, &log.entries, *h, head).unwrap();
        assert_eq!(w.hash(), log.world.hash());
    }
    let err = seek(&mut log.world.clone(), &log.entries[2..], head, 1).unwrap_err();
    assert!(err.to_string().contains("not all in the log"));
}
