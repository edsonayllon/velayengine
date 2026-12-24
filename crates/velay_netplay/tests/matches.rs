//! Whole matches over a pretend network: characters, crates and cameras of the standard game.

use serde_json::{Value, json};
use std::net::SocketAddr;
use std::time::Duration;
use velay_core::{EntityId, Game, Input, Op, Schedule, Time, Transform, World};
use velay_netplay::trial::{Report, Trial, run, wander};
use velay_netplay::{Netplay, PretendNet, Rules, Weather};
use velay_sim::{CharacterState, Events, FollowCamera, PlayerInputs, PlayerSlot, emit, player_input};

const GAME: Game = velay_std::standard_game();

/// An arena with walls, a stack of crates, a ball, a moving platform, a trigger, and a character for
/// each of `players`. One camera, on the first.
fn arena(game: Game, players: u8) -> World {
    let mut w = World::new();
    (game.setup)(&mut w);
    let mut ops = vec![
        json!({"op": "spawn", "name": "ground", "components": {
            "Transform": {"translation": [0, -0.5, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [40, 1, 40]}},
            "RigidBody": {"kind": "fixed"}}}),
        json!({"op": "spawn", "name": "ball", "components": {
            "Transform": {"translation": [3, 4, 0]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.5}},
            "RigidBody": {"mass": 2.0}, "Collider": {"shape": {"type": "sphere", "radius": 0.5}, "restitution": 0.7}}}),
        json!({"op": "spawn", "name": "lift", "components": {
            "Transform": {"translation": [-6, 0.5, 0]}, "RigidBody": {"kind": "kinematic"},
            "Collider": {"shape": {"type": "box", "half_extents": [1.5, 0.2, 1.5]}}, "Bob": {}}}),
        json!({"op": "spawn", "name": "gate", "components": {
            "Transform": {"translation": [0, 1, 4]}, "Collider": {"shape": {"type": "box", "half_extents": [2, 1, 0.5]}},
            "Trigger": {}}}),
        json!({"op": "spawn", "name": "cam", "components": {
            "Transform": {"translation": [0, 3, 8]}, "Camera": {}, "FollowCamera": {"target": "p0"}}}),
    ];
    for (x, z) in [(20, 0), (-20, 0), (0, 20), (0, -20)] {
        let half = if x == 0 { [20.0, 2.0, 0.5] } else { [0.5, 2.0, 20.0] };
        ops.push(json!({"op": "spawn", "components": {"Transform": {"translation": [x, 2, z]},
            "Collider": {"shape": {"type": "box", "half_extents": half}}}}));
    }
    for i in 0..12 {
        ops.push(json!({"op": "spawn", "name": format!("crate{i}"), "components": {
            "Transform": {"translation": [(i % 3) as f32 * 1.01 - 1.0, 0.5 + (i / 3) as f32, -3.0]},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [1, 1, 1]}}, "RigidBody": {"mass": 5.0}}}));
    }
    for p in 0..players {
        ops.push(json!({"op": "spawn", "name": format!("p{p}"), "components": {
            "Transform": {"translation": [p as f32 * 2.0 - 1.0, 0.1, 1.0]}, "CharacterController": {},
            "PlayerSlot": {"index": p}}}));
    }
    let ops: Vec<Op> = ops.into_iter().map(|o| serde_json::from_value(o).unwrap()).collect();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    w
}

fn try_it(game: Game, players: u8, ticks: u32, network: Weather) -> Report {
    let trial = Trial { players, ticks, network, ..Default::default() };
    run(game, &arena(game, players), &trial, wander(trial.seed)).unwrap()
}

#[test]
fn two_players_stay_in_step_over_a_bad_connection() {
    let bad = Weather { latency_ms: 60.0, jitter_ms: 40.0, loss: 10.0, twice: 3.0 };
    let r = try_it(GAME, 2, 900, bad);
    assert!(r.in_sync && r.stopped.is_none(), "{r:#?}");
    assert!(r.checks > 60, "{r:#?}");
    assert!(r.players.iter().all(|p| p.rollback.rollbacks > 50 && p.repairs == 0), "it did have to correct: {r:#?}");
    assert!(r.players.iter().all(|p| (90.0..260.0).contains(&p.ping_ms)), "{r:#?}");
}

#[test]
fn four_players_stay_in_step() {
    let r = try_it(GAME, 4, 500, Weather::default());
    assert!(r.in_sync && r.stopped.is_none(), "{r:#?}");
    assert!(r.checks > 30, "{r:#?}");
}

#[test]
fn a_perfect_network_needs_no_correcting() {
    let r = try_it(GAME, 2, 300, Weather { latency_ms: 1.0, jitter_ms: 0.0, loss: 0.0, twice: 0.0 });
    assert!(r.in_sync && r.stopped.is_none(), "{r:#?}");
    let moving: u64 = r.players.iter().map(|p| p.rollback.rerun_ticks).sum();
    assert!(moving < 40, "only while the two find the same pace: {r:#?}");
}

/// A system that keeps its count where no rollback finds it.
#[derive(Default)]
struct Hidden(u32);

fn forgetful() -> Schedule {
    let mut s = velay_std::schedule();
    s.add("game.count", |w: &mut World| {
        let jumps = (0..2).filter(|p| player_input(w, *p).held("jump")).count() as u32;
        let n = w.resource_or_default::<Hidden>();
        n.0 += jumps;
        let n = n.0;
        let ball = w.find("ball").unwrap();
        w.set_json(ball, "Score", json!({"n": n})).unwrap();
    });
    s
}

#[test]
fn a_game_that_cannot_be_rolled_back_is_named() {
    let game = Game { schedule: forgetful, ..GAME };
    let r = try_it(game, 2, 600, Weather::default());
    let d = r.first_difference.expect("found");
    assert_eq!(d.components, ["ball.Score"], "exactly the component to look at");
}

// ----- matches by hand -----

struct Machine {
    net: Netplay,
    world: World,
    schedule: Schedule,
    heard: Vec<(String, Value)>,
}

struct Room {
    air: PretendNet,
    machines: Vec<Machine>,
    frame: u32,
}

fn address(i: usize) -> SocketAddr {
    ([10, 0, 0, i as u8 + 1], 7777).into()
}

impl Room {
    fn new(game: Game, machines: usize, seats: u8) -> Room {
        let air = PretendNet::new(Weather::default(), 3);
        let rules = Rules { seats, ..Default::default() };
        let machines = (0..machines)
            .map(|i| {
                let world = arena(game, seats);
                let mut net = Netplay::new("arena", &world);
                let link = Box::new(air.link(address(i)));
                match i {
                    0 => net.host_on(link, rules.clone()).unwrap(),
                    _ => net.join_on(link, address(0), rules.clone()).unwrap(),
                }
                Machine { net, world, schedule: (game.schedule)(), heard: Vec::new() }
            })
            .collect();
        Room { air, machines, frame: 0 }
    }

    fn frames(&mut self, n: u32, press: impl Fn(usize) -> Input) {
        for _ in 0..n {
            self.frame += 1;
            let now = Duration::from_secs_f64(self.frame as f64 / 60.0);
            self.air.set_time(now);
            for (i, m) in self.machines.iter_mut().enumerate() {
                m.net.tick_at(now, &mut m.world, &mut m.schedule, press(i));
                let tick = m.world.resource::<Time>().unwrap().tick;
                let events = m.world.resource::<Events>().unwrap();
                for e in events.events.iter().filter(|e| e.kind.starts_with("netplay_") && e.tick == tick) {
                    m.heard.push((e.kind.clone(), e.data.clone()));
                }
            }
        }
    }

    fn stages(&self) -> Vec<&'static str> {
        self.machines.iter().map(|m| m.net.status().stage).collect()
    }
}

fn at(w: &World, name: &str) -> glam::Vec3 {
    w.get::<Transform>(w.find(name).unwrap()).unwrap().translation
}

fn idle(_: usize) -> Input {
    Input::default()
}

#[test]
fn each_moves_their_own_character_and_sees_through_their_own_camera() {
    let mut room = Room::new(GAME, 2, 2);
    room.frames(60, idle);
    assert_eq!(room.stages(), ["playing", "playing"]);
    let before: Vec<_> = ["p0", "p1"].iter().map(|p| at(&room.machines[0].world, p)).collect();
    // The guest walks away from their camera; the host stands still.
    room.frames(60, |i| {
        let mut input = Input::default();
        if i == 1 {
            input.axes.insert("move_y".into(), 1.0);
        }
        input
    });
    for (i, m) in room.machines.iter().enumerate() {
        assert!((at(&m.world, "p0") - before[0]).length() < 0.05, "machine {i}");
        assert!((at(&m.world, "p1") - before[1]).length() > 2.0, "machine {i}");
        let cams: Vec<EntityId> =
            m.world.view::<velay_core::Camera>().iter().filter(|(_, c)| c.active).map(|(e, _)| e).collect();
        assert_eq!(cams.len(), 1, "machine {i} looks through one camera");
        assert_eq!(m.world.get::<FollowCamera>(cams[0]).unwrap().target, format!("p{i}"));
        assert_eq!(m.net.status().repairs, 0);
    }
}

#[test]
fn a_player_who_is_cut_off_leaves_on_the_same_tick_for_everyone() {
    let mut room = Room::new(GAME, 3, 3);
    room.frames(90, idle);
    assert_eq!(room.stages(), ["playing"; 3]);
    // The last one is running when their cable comes out.
    let run = |i: usize| {
        let mut input = Input::default();
        input.axes.insert("move_world_x".into(), if i == 2 { 1.0 } else { -0.3 });
        input
    };
    room.frames(30, run);
    room.air.cut(address(2));
    room.frames(60 * 8, run);
    assert_eq!(room.stages(), ["playing", "playing", "off"]);
    let left = |m: &Machine| {
        let e = m.world.resource::<Events>().unwrap();
        let all: Vec<_> =
            e.events.iter().filter(|e| e.kind == "player_left").map(|e| (e.tick, e.data.clone())).collect();
        all
    };
    let (a, b) = (left(&room.machines[0]), left(&room.machines[1]));
    assert_eq!(a.len(), 1, "{a:?}");
    assert_eq!((a[0].1["player"].as_u64(), &a), (Some(2), &b));
    assert_eq!(room.machines[0].world.resource::<PlayerInputs>().unwrap().present, [true, true, false]);
    assert!(room.machines.iter().take(2).all(|m| m.net.status().repairs == 0));
    let (kind, data) = room.machines[2].heard.last().unwrap();
    assert_eq!((kind.as_str(), &data["reason"]), ("netplay_ended", &json!("host_left")));
}

#[test]
fn worlds_that_come_apart_are_put_back_together() {
    let mut room = Room::new(GAME, 2, 2);
    room.frames(90, idle);
    // Something changes on the guest's machine alone.
    let guest = &mut room.machines[1].world;
    let ball = guest.find("ball").unwrap();
    guest.insert(ball, Transform::from_xyz(9.0, 6.0, 9.0));
    room.frames(400, idle);
    assert_eq!(room.stages(), ["playing", "playing"]);
    assert_eq!(room.machines.iter().map(|m| m.net.status().repairs).collect::<Vec<_>>(), [1, 1]);
    let (a, b) = (at(&room.machines[0].world, "ball"), at(&room.machines[1].world, "ball"));
    assert!((a - b).length() < 1e-3 && a.x < 5.0, "the host's stands: {a} {b}");
}

fn first_jump_wins() -> Schedule {
    let mut s = velay_std::schedule();
    s.add("game.win", |w: &mut World| {
        let up: Vec<u8> = {
            let (slots, states) = (w.view::<PlayerSlot>(), w.view::<CharacterState>());
            slots
                .iter()
                .filter(|(e, _)| states.get(*e).is_some_and(|s| s.vertical_speed > 1.0))
                .map(|(_, s)| s.index)
                .collect()
        };
        if let Some(p) = up.first() {
            emit(w, "netplay_finish", None, json!({"winner": p}));
        }
    });
    s
}

#[test]
fn a_finished_match_gives_everyone_the_result_and_their_own_world_back() {
    let game = Game { schedule: first_jump_wins, ..GAME };
    let mut room = Room::new(game, 2, 2);
    // Each has a save of their own, and a key the other must never see.
    for (i, m) in room.machines.iter_mut().enumerate() {
        let e = m.world.spawn();
        m.world.set_json(e, "LocalSave", json!({"values": {"who": format!("secret of {i}")}})).unwrap();
    }
    let saves: Vec<_> =
        room.machines.iter().map(|m| m.world.view::<velay_core::LocalSave>().values().to_vec()).collect();
    room.frames(60, idle);
    assert_eq!(room.stages(), ["playing", "playing"]);
    for m in &room.machines {
        assert!(m.world.view::<velay_core::LocalSave>().is_empty(), "nobody's save goes into the match");
    }
    room.frames(120, |i| {
        let mut input = Input::default();
        if i == 1 {
            input.held.insert("jump".into());
        }
        input
    });
    assert_eq!(room.stages(), ["off", "off"]);
    for (m, save) in room.machines.iter().zip(&saves) {
        let (kind, data) = m.heard.iter().rfind(|(kind, _)| kind == "netplay_ended").unwrap();
        assert_eq!(
            (kind.as_str(), &data["reason"], &data["result"]["winner"]),
            ("netplay_ended", &json!("finished"), &json!(1))
        );
        assert_eq!(m.world.view::<velay_core::LocalSave>().values(), &save[..]);
        assert!(m.world.resource::<PlayerInputs>().is_none(), "one person plays again");
    }
}

#[test]
fn who_cannot_play_is_told_why() {
    let mut room = Room::new(GAME, 3, 2);
    room.machines[2].net = Netplay::new("another game", &room.machines[2].world);
    let link = Box::new(room.air.link(address(2)));
    room.machines[2].net.join_on(link, address(0), Rules::default()).unwrap();
    // The match for two starts with whoever fits.
    room.frames(120, idle);
    assert_eq!(room.stages(), ["playing", "playing", "off"]);
    let (_, data) = room.machines[2].heard.last().unwrap();
    assert_eq!(data["reason"], "refused", "{data}");
    // And one who calls where nobody is.
    let mut lonely = Room::new(GAME, 2, 2);
    lonely.air.cut(address(0));
    lonely.frames(60 * 11, idle);
    assert_eq!(lonely.machines[1].heard.last().unwrap().1["reason"], "no_answer");
}

#[test]
fn a_game_hosts_and_joins_with_events_over_real_sockets() {
    let mut machines: Vec<Machine> = (0..2)
        .map(|_| {
            let world = arena(GAME, 3);
            Machine { net: Netplay::new("arena", &world), world, schedule: velay_std::schedule(), heard: vec![] }
        })
        .collect();
    // A port that was free a moment ago.
    let port = std::net::UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let ask = |m: &mut Machine, kind: &str, data: Value| {
        velay_sim::emit_next(&mut m.world, kind, None, data);
        m.net.tick(&mut m.world, &mut m.schedule, Input::default());
    };
    ask(&mut machines[0], "netplay_host", json!({"players": 3, "port": port}));
    ask(&mut machines[1], "netplay_join", json!({"address": format!("127.0.0.1:{port}")}));
    let go = |machines: &mut Vec<Machine>, until: &dyn Fn(&[Machine]) -> bool| {
        for _ in 0..1500 {
            for m in machines.iter_mut() {
                m.net.tick(&mut m.world, &mut m.schedule, Input::default());
            }
            if until(machines) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("{:?}", machines.iter().map(|m| m.net.status()).collect::<Vec<_>>());
    };
    go(&mut machines, &|m| m.iter().all(|m| m.net.status().stage == "gathering"));
    // Two of three are there, and the host has waited long enough.
    ask(&mut machines[0], "netplay_start", json!({}));
    go(&mut machines, &|m| m.iter().all(|m| m.net.status().rollback.ticks > 60));
    for m in &machines {
        assert!(m.world.find("p1").is_some() && m.world.find("p2").is_none(), "the empty seat's character is gone");
    }
    let [host, guest] = &mut machines[..] else { unreachable!() };
    host.net.leave(&mut host.world);
    assert!(host.world.find("p2").is_some(), "the lobby is back as it was");
    for _ in 0..100 {
        guest.net.tick(&mut guest.world, &mut guest.schedule, Input::default());
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(guest.net.status().stage, "off");
}

#[test]
fn a_match_keeps_its_pace_however_often_each_machine_draws() {
    let mut room = Room::new(GAME, 2, 2);
    room.frames(60, idle);
    assert_eq!(room.stages(), ["playing", "playing"]);
    let ticks = |m: &Machine| m.world.resource::<Time>().unwrap().tick;
    let from = ticks(&room.machines[0]);
    // The host draws 120 times a second, the guest 30. Both play for five seconds.
    let start = room.frame as f64 / 60.0;
    for i in 1..=600 {
        let now = Duration::from_secs_f64(start + i as f64 / 120.0);
        room.air.set_time(now);
        for (n, m) in room.machines.iter_mut().enumerate() {
            if n == 0 || i % 4 == 0 {
                m.net.tick_at(now, &mut m.world, &mut m.schedule, Input::default());
            }
        }
    }
    for m in &room.machines {
        assert!((285..=305).contains(&(ticks(m) - from)), "{} ticks in five seconds", ticks(m) - from);
        assert_eq!(m.net.status().repairs, 0);
    }
}

#[test]
fn a_quick_tap_between_two_ticks_is_not_lost() {
    let mut room = Room::new(GAME, 2, 2);
    room.frames(60, idle);
    let start = room.frame as f64 / 60.0;
    let mut highest = 0.0f32;
    for i in 1..=120 {
        let now = Duration::from_secs_f64(start + i as f64 / 240.0);
        room.air.set_time(now);
        for m in &mut room.machines {
            let mut input = Input::default();
            // For one call of the four that make a tick.
            if i == 10 {
                input.held.insert("jump".into());
            }
            m.net.tick_at(now, &mut m.world, &mut m.schedule, input);
        }
        highest = highest.max(at(&room.machines[0].world, "p0").y);
    }
    assert!(highest > 0.4, "it jumped: {highest}");
}

#[test]
fn a_start_with_nobody_there_keeps_the_lobby_open() {
    let mut room = Room::new(GAME, 1, 2);
    room.frames(5, idle);
    let m = &mut room.machines[0];
    velay_sim::emit_next(&mut m.world, "netplay_start", None, json!({}));
    room.frames(5, idle);
    let m = &room.machines[0];
    assert_eq!(m.net.status().stage, "gathering");
    let (kind, data) = m.heard.last().unwrap();
    assert_eq!((kind.as_str(), &data["joined"]), ("netplay_waiting", &json!(1)));
}

#[test]
fn a_player_who_leaves_around_a_repair_is_missed_once() {
    let mut mended = 0;
    // The last player falls silent, and the worlds come apart at about the time they count as gone.
    for later in (296..328).step_by(2) {
        let mut room = Room::new(GAME, 3, 3);
        room.frames(90, idle);
        assert_eq!(room.stages(), ["playing"; 3]);
        room.air.cut(address(2));
        room.frames(later, idle);
        let guest = &mut room.machines[1].world;
        let ball = guest.find("ball").unwrap();
        guest.insert(ball, Transform::from_xyz(9.0, 6.0, 9.0));
        room.frames(200, idle);
        for m in &room.machines[..2] {
            assert_eq!(m.net.status().stage, "playing");
            assert_eq!(m.world.resource::<PlayerInputs>().unwrap().present, [true, true, false], "{later}");
            let told = m.world.resource::<Events>().unwrap().events.iter().filter(|e| e.kind == "player_left").count();
            // A repair starts a new record of events, so one told before it isn't in this one.
            assert!(told == 1 || (told == 0 && m.net.status().repairs > 0), "{later}: told {told} times");
            mended += m.net.status().repairs;
        }
    }
    assert!(mended > 10, "some of these were repaired: {mended}");
}

#[test]
fn a_player_keeps_their_own_buttons_in_a_match() {
    let mut room = Room::new(GAME, 2, 2);
    let m = &mut room.machines[1];
    let mut controls = velay_sim::Controls::default();
    controls.bind("jump", 0, "key_j").unwrap();
    let e = m.world.spawn();
    m.world.insert(e, controls);
    room.frames(60, idle);
    assert_eq!(room.stages(), ["playing", "playing"]);
    // Both press J. It jumps for the one who chose it.
    let mut highest = [0.0f32; 2];
    for _ in 0..30 {
        room.frames(1, |_| {
            let mut input = Input::default();
            input.held.insert("key_j".into());
            input
        });
        for (p, y) in highest.iter_mut().enumerate() {
            *y = y.max(at(&room.machines[0].world, &format!("p{p}")).y);
        }
    }
    assert!(highest[0] < 0.2 && highest[1] > 0.4, "{highest:?}");
    assert!(room.machines.iter().all(|m| m.net.status().repairs == 0));
}

#[test]
fn guards_who_think_for_themselves_stay_in_step() {
    let mut w = arena(GAME, 2);
    let guard = |name: &str, x: f32| {
        json!({"op": "spawn", "name": name, "components": {
            "Transform": {"translation": [x, 0.1, -12]}, "CharacterController": {}, "NavAgent": {},
            "Senses": {"notices": ["p0", "p1"], "sight": 25.0},
            "Brain": {"tree": {"selector": [
                {"sequence": ["sees", {"move_to": {"within": 1.2, "speed": 4.5}}]},
                {"sequence": ["knows", {"move_to": {"to": "$last_seen"}}]},
                {"patrol": {"points": [[-8, 0, -12], [8, 0, 6]], "wait": 0.3}}]}}}})
    };
    let ops: Vec<Op> =
        [guard("guard", -4.0), guard("other", 6.0)].into_iter().map(|o| serde_json::from_value(o).unwrap()).collect();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    let mut alone = w.save_state();
    velay_std::schedule().run_ticks(&mut alone, 120);
    assert!((at(&alone, "guard") - at(&w, "guard")).length() > 2.0, "it walks");
    assert!(!alone.view::<velay_ai::Awareness>().values().iter().all(|a| *a == Default::default()), "it notices");
    let network = Weather { latency_ms: 70.0, jitter_ms: 30.0, loss: 5.0, twice: 1.0 };
    let r = velay_netplay::trial::run(
        GAME,
        &w,
        &velay_netplay::trial::Trial { players: 2, ticks: 900, network, ..Default::default() },
        velay_netplay::trial::wander(4),
    )
    .unwrap();
    assert!(r.in_sync && r.stopped.is_none(), "{r:#?}");
    assert!(r.checks > 60 && r.players.iter().all(|p| p.rollback.rollbacks > 50), "{r:#?}");
}

/// Counts jumps into the words on screen.
fn counts_in_words() -> Schedule {
    let mut s = velay_std::schedule();
    s.add("game.count", |w: &mut World| {
        let up = w.view::<CharacterState>().values().iter().filter(|s| s.vertical_speed > 1.0).count();
        let e = w.find("words").unwrap();
        w.set_json(e, "UiTranslate", json!({"key": "up", "values": {"count": up}})).unwrap();
    });
    s
}

#[test]
fn translated_words_stay_in_step() {
    let root = std::env::temp_dir().join(format!("velay-netplay-words-{}", std::process::id()));
    std::fs::create_dir_all(root.join("assets/lang")).unwrap();
    std::fs::write(root.join("assets/lang/en.json"), r#"{"@name": "English", "up": "{count} in the air"}"#).unwrap();
    let game = Game { schedule: counts_in_words, ..GAME };
    let mut w = arena(game, 2);
    w.insert_resource(velay_core::AssetRoot(root.clone()));
    let ops = json!([{"op": "spawn", "name": "lang", "components": {"Language": {}}},
        {"op": "spawn", "name": "words", "components": {"UiText": {}, "UiTranslate": {"key": "up"}}}]);
    velay_core::ops::apply_batch(&mut w, &serde_json::from_value::<Vec<Op>>(ops).unwrap()).unwrap();
    let mut alone = w.save_state();
    alone.insert_resource(velay_core::AssetRoot(root.clone()));
    counts_in_words().run_ticks(&mut alone, 3);
    assert_eq!(alone.get::<velay_core::UiText>(alone.find("words").unwrap()).unwrap().text, "0 in the air");
    let trial = Trial { players: 2, ticks: 900, network: Weather::default(), ..Default::default() };
    let r = run(game, &w, &trial, wander(5)).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(r.in_sync && r.stopped.is_none(), "{r:#?}");
}
