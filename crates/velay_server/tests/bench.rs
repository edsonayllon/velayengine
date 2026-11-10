//! AI-interface benchmarks. Ignored by default; run with
//! `cargo test -p velay_server --release --test bench -- --ignored --nocapture`.

use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use velay_core::Game;
use velay_server::Engine;

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).floor() as usize]
}

fn scene() -> Engine {
    let e = Engine::new(Game::empty(), None).unwrap();
    let mut ops = vec![
        json!({"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3.5}, "Transform": {"rotation": [-40, 35, 0]}}}),
        json!({"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}}}}),
        json!({"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 6, 16], "rotation": [-20, 0, 0]}, "Camera": {}}}),
    ];
    for k in 0..200 {
        let shape = ["cube", "sphere", "cylinder", "torus"][k % 4];
        ops.push(json!({"op": "spawn", "name": format!("prop{k}"), "components": {
            "Transform": {"translation": [(k % 20) as f32 - 10.0, 0.5, (k / 20) as f32 * -1.5]},
            "MeshRenderer": {"mesh": {"shape": shape}, "material": {"base_color": [0.3 + (k % 7) as f32 * 0.1, 0.5, 0.6, 1]}}}}));
    }
    e.call("world.apply_ops", json!({"ops": ops})).unwrap();
    e
}

#[test]
#[ignore]
fn ai_interface_bench() {
    let e = Arc::new(scene());

    // apply_ops throughput, in process, one small patch per commit.
    let n = 20_000;
    let t0 = Instant::now();
    for i in 0..n {
        e.call("world.apply_ops", json!({"ops": [{"op": "patch", "entity": format!("prop{}", i % 200), "component": "Transform", "value": {"scale": [1, 1 + (i % 3), 1]}}]}))
            .unwrap();
    }
    let rate = n as f64 / t0.elapsed().as_secs_f64();
    println!("apply_ops in-process: {rate:.0} commits/s (1 patch each, 203-entity world)");

    // Capture latency at 960x540: whole call (clone, GPU, readback, PNG, base64) and GPU part.
    let cap = json!({"width": 960, "height": 540, "cameras": [{"entity": "cam"}]});
    if e.call("view.capture", cap.clone()).is_err() {
        println!("no GPU: capture benchmarks skipped");
        return;
    }
    let (mut total, mut gpu, mut enc, mut inner) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..30 {
        let t0 = Instant::now();
        let r = e.call("view.capture", cap.clone()).unwrap();
        total.push(t0.elapsed().as_secs_f64() * 1000.0);
        gpu.push(r["images"][0]["render_ms"].as_f64().unwrap());
        enc.push(r["encode_ms"].as_f64().unwrap());
        inner.push(r["total_ms"].as_f64().unwrap());
    }
    println!(
        "view.capture 960x540: call p50 {:.1} ms p90 {:.1} ms (in-method {:.1} ms); GPU render+readback p50 {:.1} ms; PNG+base64 p50 {:.1} ms",
        pct(&mut total, 0.5),
        pct(&mut total, 0.9),
        pct(&mut inner, 0.5),
        pct(&mut gpu, 0.5),
        pct(&mut enc, 0.5)
    );

    // Commits while another agent captures continuously: captures must not block commits.
    let stop = Arc::new(AtomicBool::new(false));
    let capturer = {
        let (e, stop, cap) = (e.clone(), stop.clone(), cap.clone());
        std::thread::spawn(move || {
            let mut n = 0;
            while !stop.load(Ordering::Relaxed) {
                e.call("view.capture", cap.clone()).unwrap();
                n += 1;
            }
            n
        })
    };
    let mut lat = Vec::new();
    let t1 = Instant::now();
    let mut i = 0;
    while t1.elapsed().as_secs_f64() < 1.5 {
        i += 1;
        let t0 = Instant::now();
        e.call("world.apply_ops", json!({"ops": [{"op": "patch", "entity": format!("prop{}", i % 200), "component": "Transform", "value": {"scale": [1, 2, 1]}}]}))
            .unwrap();
        lat.push(t0.elapsed().as_secs_f64() * 1000.0);
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
    stop.store(true, Ordering::Relaxed);
    let caps = capturer.join().unwrap();
    println!(
        "apply_ops during continuous captures ({caps} captures): p50 {:.3} ms p99 {:.3} ms max {:.3} ms",
        pct(&mut lat, 0.5),
        pct(&mut lat, 0.99),
        pct(&mut lat, 1.0)
    );

    // Playtest overhead: 120 one-tick steps with 3 assertions each, versus raw sim.step.
    let steps: Vec<Value> = (0..120)
        .map(|i| json!({"ticks": 1, "input": {"axes": {"move_x": 1}}, "expect": [
            {"entity": format!("prop{}", i % 200), "component": "Transform", "path": "/translation/1", "op": "==", "value": 0.5},
            {"entity": "cam", "component": "Camera", "op": "exists"},
            {"entity": "nobody", "component": "Transform", "op": "absent"},
        ]}))
        .collect();
    let mut runs = Vec::new();
    let mut overhead = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let r = e.call("playtest.run", json!({"steps": steps})).unwrap();
        runs.push(t0.elapsed().as_secs_f64() * 1000.0);
        overhead.push(r["timing"]["overhead_ms"].as_f64().unwrap());
        assert_eq!(r["passed"], true);
    }
    let t0 = Instant::now();
    e.call("sim.reset", json!({"session": "raw"})).unwrap();
    for _ in 0..120 {
        e.call("sim.step", json!({"session": "raw", "ticks": 1})).unwrap();
    }
    let raw = t0.elapsed().as_secs_f64() * 1000.0;
    let o = pct(&mut overhead, 0.5);
    println!(
        "playtest.run 120 steps x 3 assertions: {:.1} ms total (engine-reported overhead {o:.1} ms = {:.3} ms/step); \
         reset + 120 raw sim.step calls: {raw:.1} ms",
        pct(&mut runs, 0.5),
        o / 120.0
    );
}
