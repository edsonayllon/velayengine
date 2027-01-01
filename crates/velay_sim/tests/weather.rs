//! The weather turning, soaking and striking (`Weather`).

use serde_json::{Value, json};
use velay_core::{EntityId, Schedule, Time, Weather, World};
use velay_sim::Events;

fn world(weather: Value) -> (World, Schedule, EntityId) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    let e = w.spawn();
    w.set_json(e, "Weather", weather).unwrap();
    (w, velay_sim::schedule(), e)
}

fn of(w: &World, e: EntityId) -> Weather {
    w.get::<Weather>(e).unwrap()
}

fn told(w: &World, kind: &str) -> Vec<(u64, Value)> {
    let events = w.resource::<Events>().unwrap();
    events.events.iter().filter(|e| e.kind == kind).map(|e| (e.tick, e.data.clone())).collect()
}

#[test]
fn it_turns_evenly_and_says_when_it_has() {
    let (mut w, mut s, e) = world(json!({"now": {"clouds": 0.2}, "next": {"clouds": 1, "fog": 0.4}, "seconds": 4}));
    s.run_ticks(&mut w, 120);
    let half = of(&w, e);
    assert!((half.now.clouds - 0.6).abs() < 0.01 && (half.now.fog - 0.2).abs() < 0.01, "{half:?}");
    assert!(told(&w, "weather_turned").is_empty());
    s.run_ticks(&mut w, 121);
    let there = of(&w, e);
    assert_eq!((there.now.clouds, there.now.fog, there.next), (1.0, 0.4, None));
    assert_eq!(told(&w, "weather_turned").len(), 1);
    // With no time to take, it is there on the next tick.
    let (mut w, mut s, e) = world(json!({"next": {"rain": 1}}));
    s.run_ticks(&mut w, 1);
    assert_eq!(of(&w, e).now.rain, 1.0);
}

#[test]
fn rain_soaks_the_ground_snow_lies_on_it_and_both_go_again() {
    let (mut w, mut s, e) = world(json!({"now": {"rain": 1}, "settle": 1}));
    s.run_ticks(&mut w, 61);
    assert!(of(&w, e).wet > 0.99);
    w.set_json(e, "Weather", json!({"settle": 1, "wet": 1})).unwrap();
    s.run_ticks(&mut w, 120);
    assert!((of(&w, e).wet - 0.5).abs() < 0.02, "dries four times as slowly");
    w.set_json(e, "Weather", json!({"settle": 1, "now": {"snow": 1}})).unwrap();
    s.run_ticks(&mut w, 61);
    assert!(of(&w, e).lying > 0.99);
    w.set_json(e, "Weather", json!({"settle": 1, "lying": 1})).unwrap();
    s.run_ticks(&mut w, 300);
    assert_eq!(of(&w, e).lying, 1.0, "it stays while nothing washes it away");
    w.set_json(e, "Weather", json!({"settle": 1, "lying": 1, "now": {"rain": 1}})).unwrap();
    s.run_ticks(&mut w, 120);
    assert!((of(&w, e).lying - 0.5).abs() < 0.02);
}

#[test]
fn lightning_is_heard_as_long_after_as_it_is_far_and_strikes_the_same_again() {
    let run = || {
        let (mut w, mut s, e) = world(json!({"now": {"lightning": 60}}));
        s.run_ticks(&mut w, 590);
        (told(&w, "lightning"), told(&w, "thunder"), of(&w, e))
    };
    let (seen, heard, end) = run();
    assert!((4..=18).contains(&seen.len()), "about one a second: {}", seen.len());
    assert!(!heard.is_empty() && end.drift[0] > 0.0);
    for (tick, data) in &seen {
        let at = tick + (data["distance"].as_f64().unwrap() / 340.0 * 60.0).round() as u64;
        assert!(at > 588 || heard.iter().any(|(t, _)| t.abs_diff(at) <= 1), "the thunder of tick {tick}");
    }
    assert_eq!((seen, heard, end), run());
}

#[test]
fn lightning_strikes_round_where_the_weather_is_in_the_world() {
    let (mut w, mut s, e) = world(json!({"now": {"lightning": 600}}));
    let far = w.spawn();
    w.set_json(far, "Transform", json!({"translation": [100000, 0, 0]})).unwrap();
    w.set_json(e, "Transform", json!({})).unwrap();
    w.insert(e, velay_core::Parent { entity: far });
    s.run_ticks(&mut w, 120);
    let at = of(&w, e).strike;
    assert!((at[0] - 100000.0).hypot(at[1]) < 4100.0 && at != [0.0; 2], "{at:?}");
}
