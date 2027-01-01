//! The track a `Trail` keeps.

use serde_json::json;
use velay_core::{Input, Op, Time, Trail, World, ops::apply_batch};

#[test]
fn a_trail_follows_and_fades() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    let mut s = velay_sim::schedule();
    let ops: Vec<Op> = serde_json::from_value(json!([{"op": "spawn", "name": "tip", "components": {
        "Transform": {"translation": [0, 1, 0]}, "Trail": {"seconds": 0.5, "edge": [0, 1, 0]},
        "Spin": {"axis": [0, 0, 1], "degrees_per_second": 360}}}]))
    .unwrap();
    apply_batch(&mut w, &ops).unwrap();
    let e = w.find("tip").unwrap();
    for _ in 0..120 {
        s.step(&mut w);
    }
    let t = w.get::<Trail>(e).unwrap();
    // Half a second of it, the last at the entity now, though only its edge moves.
    assert!((25..=32).contains(&t.points.len()), "{}", t.points.len());
    assert_eq!(t.points.last().unwrap()[..3], [0.0, 1.0, 0.0]);
    assert!(t.points.windows(2).all(|p| p[0][6] > p[1][6]) && t.points[0][6] < 0.5);
    // Off, what is there fades and nothing follows.
    w.insert(e, Trail { on: false, ..t });
    for _ in 0..10 {
        s.step(&mut w);
    }
    let left = w.get::<Trail>(e).unwrap().points.len();
    assert!((10..25).contains(&left), "{left}");
    for _ in 0..30 {
        s.step(&mut w);
    }
    assert!(w.get::<Trail>(e).unwrap().points.is_empty());
    // Long and quick, it still keeps no more than it may.
    w.insert(e, Trail { seconds: 20.0, edge: [0.0, 1.0, 0.0], ..Default::default() });
    for _ in 0..900 {
        s.step(&mut w);
    }
    let t = w.get::<Trail>(e).unwrap();
    assert!(t.points.len() <= Trail::MOST && t.points[0][6] > 14.0, "{} {}", t.points.len(), t.points[0][6]);
}
