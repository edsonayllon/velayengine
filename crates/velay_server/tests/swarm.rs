//! Many agents on one server at once, over TCP: branches built in parallel and merged, a reader
//! that must stay responsive, sustained commit throughput, and live viewer feeds.

use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};
use velay_core::{Game, World};
use velay_server::{Client, Engine, Project, ServerHandle, Update, spawn_server};

fn server(name: &str) -> (Arc<Engine>, ServerHandle) {
    let dir = std::env::temp_dir().join(format!("velay_swarm_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = Project::create(&dir, name).unwrap();
    let engine = Arc::new(Engine::new(Game::empty(), Some(p)).unwrap());
    let handle = spawn_server(engine.clone(), "127.0.0.1:0").unwrap();
    (engine, handle)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).floor() as usize]
}

#[test]
fn five_agents_build_and_merge_while_a_sixth_reads() {
    let (engine, srv) = server("five");
    let mut admin = Client::connect(&srv.addr).unwrap();
    admin
        .call("world.apply_ops", json!({"ops": [
            {"op": "spawn", "name": "ground", "components": {"Transform": {}, "MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}}}},
            {"op": "spawn", "name": "shared", "components": {"Transform": {"translation": [0, 1, 0]}, "MeshRenderer": {}}},
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
        ]}))
        .unwrap();

    const AGENTS: usize = 5;
    const PER_AGENT: usize = 40;
    let start = Arc::new(Barrier::new(AGENTS + 1));
    let done = Arc::new(AtomicBool::new(false));

    // The sixth client: reads the trunk in a loop the whole time and records latency.
    let reader = {
        let (addr, start, done) = (srv.addr.clone(), start.clone(), done.clone());
        std::thread::spawn(move || {
            let mut c = Client::connect(&addr).unwrap();
            start.wait();
            let mut lat = Vec::new();
            while !done.load(Ordering::Relaxed) {
                let t0 = Instant::now();
                c.call("world.query", json!({"with": ["Transform"], "names_only": true, "limit": 20})).unwrap();
                lat.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            lat
        })
    };

    let agents: Vec<_> = (0..AGENTS)
        .map(|i| {
            let (addr, start) = (srv.addr.clone(), start.clone());
            std::thread::spawn(move || {
                let mut c = Client::connect(&addr).unwrap();
                let branch = format!("agent{i}");
                c.call("world.branch", json!({"name": branch})).unwrap();
                start.wait();
                // Each agent builds its own row of props, a few ops per commit.
                for j in 0..PER_AGENT {
                    let x = j as f32 * 0.8 - 16.0;
                    let z = i as f32 * 3.0 - 6.0;
                    c.call("world.apply_ops", json!({"branch": branch, "author": branch, "ops": [
                        {"op": "spawn", "name": format!("a{i}_{j}"), "components": {
                            "Transform": {"translation": [x, 0.3, z], "scale": [0.5, 0.5, 0.5]},
                            "MeshRenderer": {"material": {"base_color": [0.2 * i as f32, 0.5, 0.8, 1.0]}}}},
                        {"op": "patch", "entity": format!("a{i}_{j}"), "component": "Transform", "value": {"rotation": [0, j * 9, 0]}},
                    ]}))
                    .unwrap();
                }
                // Everyone also moves the shared object: only the first merge can land it.
                c.call("world.apply_ops", json!({"branch": branch, "ops": [
                    {"op": "patch", "entity": "shared", "component": "Transform", "value": {"translation": [i, 2, 0]}}
                ]}))
                .unwrap();
                // A look at the branch, as an agent would before merging (skipped without a GPU).
                let captured = c.call("view.capture", json!({"branch": branch, "width": 320, "height": 180})).is_ok();
                let r = c.call("world.merge", json!({"name": branch})).unwrap();
                (r, captured)
            })
        })
        .collect();

    let results: Vec<(Value, bool)> = agents.into_iter().map(|a| a.join().unwrap()).collect();
    done.store(true, Ordering::Relaxed);
    let mut lat = reader.join().unwrap();

    let applied: u64 = results.iter().map(|(r, _)| r["applied"].as_u64().unwrap()).sum();
    let conflicts: Vec<&Value> = results.iter().flat_map(|(r, _)| r["conflicts"].as_array().unwrap()).collect();
    assert_eq!(applied as usize, AGENTS * (PER_AGENT * 2 + 1) - conflicts.len());
    assert_eq!(conflicts.len(), AGENTS - 1, "every shared patch after the first is a conflict: {conflicts:?}");
    for c in &conflicts {
        assert!(c["reason"].as_str().unwrap().contains("trunk changed"), "{c}");
    }

    let t = engine.trunk();
    assert_eq!(t.world.entity_count(), 3 + AGENTS * PER_AGENT, "all non-conflicting work is present");
    for i in 0..AGENTS {
        for j in 0..PER_AGENT {
            let e = t.world.find(&format!("a{i}_{j}")).unwrap_or_else(|| panic!("a{i}_{j} missing"));
            let tr = t.world.get_json(e, "Transform").unwrap();
            assert!(tr["rotation"].is_array());
        }
    }
    drop(t);
    assert!(engine.call("world.branches", json!({})).unwrap().as_array().unwrap().is_empty());

    let reads = lat.len();
    let (p50, p99, max) = (pct(&mut lat, 0.5), pct(&mut lat, 0.99), pct(&mut lat, 1.0));
    eprintln!(
        "swarm: {AGENTS} agents x {PER_AGENT} commits, captures: {}; 6th client {reads} reads p50 {p50:.3} ms p99 {p99:.3} ms max {max:.3} ms",
        results.iter().filter(|r| r.1).count()
    );
    assert!(reads > 20, "the reader made progress");
    assert!(p99 < 50.0, "reads stay responsive (p99 {p99:.2} ms)");
}

#[test]
fn sustains_a_thousand_commits_per_second() {
    let (engine, srv) = server("stress");
    let mut admin = Client::connect(&srv.addr).unwrap();
    let ops: Vec<Value> = (0..64)
        .map(|k| json!({"op": "spawn", "name": format!("e{k}"), "components": {"Transform": {}, "MeshRenderer": {}}}))
        .collect();
    admin.call("world.apply_ops", json!({"ops": ops})).unwrap();

    const CLIENTS: usize = 4;
    let secs = 3.0;
    let start = Arc::new(Barrier::new(CLIENTS));
    let threads: Vec<_> = (0..CLIENTS)
        .map(|c| {
            let (addr, start) = (srv.addr.clone(), start.clone());
            std::thread::spawn(move || {
                let mut cl = Client::connect(&addr).unwrap();
                start.wait();
                let t0 = Instant::now();
                let mut n = 0u64;
                let mut per_sec = vec![0u64; secs as usize];
                while t0.elapsed().as_secs_f64() < secs {
                    let k = (n as usize * CLIENTS + c) % 64;
                    cl.call("world.apply_ops", json!({"author": format!("c{c}"), "ops": [
                        {"op": "patch", "entity": format!("e{k}"), "component": "Transform", "value": {"translation": [n % 100, c, 0]}}
                    ]}))
                    .unwrap();
                    let s = (t0.elapsed().as_secs_f64() as usize).min(per_sec.len() - 1);
                    per_sec[s] += 1;
                    n += 1;
                }
                per_sec
            })
        })
        .collect();
    let mut per_sec = vec![0u64; secs as usize];
    for t in threads {
        for (i, n) in t.join().unwrap().into_iter().enumerate() {
            per_sec[i] += n;
        }
    }
    let total: u64 = per_sec.iter().sum();
    let rate = total as f64 / secs;
    let p = engine.call("perf.stats", json!({})).unwrap();
    eprintln!(
        "stress: {total} commits in {secs} s = {rate:.0}/s over TCP ({CLIENTS} clients), per second {per_sec:?}; apply_ops p50 {} ms p99 {} ms",
        p["methods"]["world.apply_ops"]["p50_ms"], p["methods"]["world.apply_ops"]["p99_ms"]
    );
    assert!(per_sec.iter().all(|&n| n >= 1000), "at least 1000 commits every second: {per_sec:?}");
    // Every commit reached the op log on disk.
    engine.flush().unwrap();
    let dir = engine.project().unwrap().ops_path();
    let lines = std::fs::read_to_string(dir).unwrap().lines().count() as u64;
    assert_eq!(lines, total + 64);
}

/// Applies feed updates on a thread and reports when an entity name first appears.
fn mirror(addr: &str, target: &str) -> (std::sync::mpsc::Receiver<(String, Instant)>, Arc<std::sync::Mutex<World>>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let world = Arc::new(std::sync::Mutex::new(World::new()));
    let w = world.clone();
    let stream = Client::connect(addr).unwrap().subscribe(target).unwrap();
    std::thread::spawn(move || {
        for u in stream {
            let now = Instant::now();
            let names: Vec<String> = match &u {
                Update::Delta { changed, .. } => changed.values().filter_map(|e| e.name.clone()).collect(),
                Update::Snapshot { world, .. } => world.entities.values().filter_map(|e| e.name.clone()).collect(),
            };
            u.apply(&mut w.lock().unwrap()).unwrap();
            for n in names {
                if tx.send((n, now)).is_err() {
                    return;
                }
            }
        }
    });
    (rx, world)
}

#[test]
fn viewer_gets_deltas_fast_and_stays_identical() {
    let (engine, srv) = server("viewer");
    let mut c = Client::connect(&srv.addr).unwrap();
    // A world with some bulk, so a full snapshot per change would be visibly costly.
    let ops: Vec<Value> = (0..500)
        .map(|k| json!({"op": "spawn", "name": format!("rock{k}"), "components": {"Transform": {"translation": [k % 25, 0, k / 25]}, "MeshRenderer": {}}}))
        .collect();
    c.call("world.apply_ops", json!({"ops": ops})).unwrap();
    let (rx, mirror_world) = mirror(&srv.addr, "trunk");
    // Wait for the initial snapshot.
    while let Ok((n, _)) = rx.recv_timeout(Duration::from_secs(5)) {
        if n == "rock499" {
            break;
        }
    }
    let mut lat = Vec::new();
    for k in 0..200 {
        let name = format!("probe{k}");
        let t0 = Instant::now();
        c.call(
            "world.apply_ops",
            json!({"ops": [{"op": "spawn", "name": name, "components": {"Transform": {"translation": [k, 1, 0]}}}]}),
        )
        .unwrap();
        loop {
            let (n, at) = rx.recv_timeout(Duration::from_secs(5)).expect("viewer got the op");
            if n == name {
                lat.push(at.duration_since(t0).as_secs_f64() * 1000.0);
                break;
            }
        }
    }
    // Edits, renames and deletes travel as deltas too; the mirror must match exactly.
    c.call(
        "world.apply_ops",
        json!({"ops": [
            {"op": "despawn", "entity": "rock3"},
            {"op": "rename", "entity": "rock4", "name": "boulder"},
            {"op": "remove", "entity": "rock5", "component": "MeshRenderer"},
            {"op": "spawn", "name": "last"},
        ]}),
    )
    .unwrap();
    while let Ok((n, _)) = rx.recv_timeout(Duration::from_secs(5)) {
        if n == "last" {
            break;
        }
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(mirror_world.lock().unwrap().hash(), engine.trunk().world.hash(), "mirror == trunk");

    let (p50, p99) = (pct(&mut lat, 0.5), pct(&mut lat, 0.99));
    eprintln!("viewer: op -> subscriber latency p50 {p50:.3} ms p99 {p99:.3} ms (500-entity world, TCP, deltas)");
    assert!(p50 < 20.0, "op -> viewer under 20 ms (p50 {p50:.2})");

    // Session feeds: deltas from fingerprints.
    c.call("sim.reset", json!({"session": "play"})).unwrap();
    let (rx, session_mirror) = mirror(&srv.addr, "session:play");
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    c.call("sim.step", json!({"session": "play", "ticks": 3})).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let cell_hash =
        engine.call("world.query", json!({"session": "play", "hash": true, "limit": 0})).unwrap()["hash"].clone();
    assert_eq!(json!(session_mirror.lock().unwrap().hash()), cell_hash);
}
