//! `velay export --dev` (plan: AI-first verification, move 3): the running game is an engine
//! endpoint. An agent connects over TCP, reads the live game, inspects it and tunes a value that
//! lands in the running world, with no rebuild.

#![cfg(feature = "dev")]

use serde_json::json;
use velay_core::{Input, World};
use velay_export::player::{Bundle, Session, standard_game};
use velay_server::Client;

fn snapshot_ops() -> serde_json::Value {
    json!([
        {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [0, 0, 5]}, "Camera": {}}},
        {"op": "spawn", "name": "beam", "components": {"Beam": {"gain": 1.0}}},
        {"op": "spawn", "name": "cube", "components": {"Transform": {}, "MeshRenderer": {}, "Spin": {"speed_deg": [0, 90, 0]}}}
    ])
}

#[test]
fn an_agent_reads_and_tunes_the_running_game() {
    // An ephemeral port, so parallel test runs never collide.
    // SAFETY: the only test in this binary; nothing else reads the environment concurrently.
    unsafe { std::env::set_var("VELAY_DEV_ADDR", "127.0.0.1:0") };
    let mut w = World::new();
    (standard_game().setup)(&mut w);
    let snapshot = {
        let ops: Vec<velay_core::Op> = serde_json::from_value(snapshot_ops()).unwrap();
        velay_core::ops::apply_batch(&mut w, &ops).unwrap();
        serde_json::to_string(&w.snapshot()).unwrap()
    };
    let start_ops = snapshot_ops();
    let bundle = Bundle::from_json(r#"{"name":"dev"}"#, Some(&snapshot), None).unwrap();
    let mut game = Session::new(standard_game(), &bundle).unwrap();
    let addr = game.dev_addr().expect("a dev build serves the game");
    for _ in 0..30 {
        game.step(Input::default());
    }
    let mut agent = Client::connect(&addr).unwrap();
    // With nobody reading, the game doesn't copy its world, however long it runs: watching
    // (engine.status) doesn't count as reading.
    std::thread::sleep(std::time::Duration::from_millis(120));
    game.step(Input::default());
    let st = agent.call("engine.status", json!({})).unwrap();
    assert_eq!(st["sessions"][0]["tick"], 1, "no copy for nobody: {st:#}");
    // The game copies its world for readers only while one has asked lately: nobody had, so
    // the session still holds the world it attached with. A read asks (it waits a moment for a
    // fresh copy, which this test's game, stepped by hand, doesn't make) and the next tick
    // publishes.
    agent.call("world.query", json!({"session": "device", "entities": ["beam"]})).unwrap();
    // Snapshots go out at most every 100 ms; wait one interval so the next tick publishes.
    std::thread::sleep(std::time::Duration::from_millis(120));
    game.step(Input::default());

    // Reads see the running game (its clock has advanced; the cube has turned).
    let st = agent.call("engine.status", json!({})).unwrap();
    assert_eq!(st["sessions"][0]["name"], "device", "{st:#}");
    assert_eq!(st["sessions"][0]["tick"], 32);
    let q = agent.call("world.query", json!({"session": "device", "entities": ["beam"]})).unwrap();
    assert_eq!(q["entities"][0]["components"]["Beam"]["gain"], 1.0);

    // Live tuning: the op lands in the real world before the game's next tick.
    agent
        .call(
            "world.apply_ops",
            json!({"session": "device", "ops": [
                {"op": "patch", "entity": "beam", "component": "Beam", "value": {"gain": 1.76}}
            ]}),
        )
        .unwrap();
    game.step(Input::default());
    let e = game.world.resolve(&velay_core::EntityRef::Name("beam".into())).unwrap();
    assert_eq!(game.world.get_json(e, "Beam").unwrap()["gain"], 1.76, "the running game has the tuned value");
    let logs = agent.call("logs.tail", json!({"contains": "live op"})).unwrap();
    assert_eq!(logs.as_array().unwrap().len(), 1, "{logs:#}");

    // Picking and inspecting on the device need its GPU; skip quietly where there is none.
    match agent.call("view.inspect", json!({"session": "device", "entities": ["cube"], "width": 320, "height": 180})) {
        Ok(r) => assert_eq!(r["entities"][0]["state"], "on_screen", "{r:#}"),
        Err(e) => eprintln!("skipping the GPU part: {e:#}"),
    }

    // Entities an agent adds and removes while the game runs (a mesh, a UI label) are part of
    // the session too, and must replay.
    agent
        .call(
            "world.apply_ops",
            json!({"session": "device", "ops": [
                {"op": "spawn", "name": "probe", "components": {"Transform": {"translation": [0, 0, -2]}, "MeshRenderer": {}}},
                {"op": "spawn", "name": "probe_label", "components": {
                    "UiPanel": {"anchor": "top_left", "offset": [40, 40], "size": [260, 60]},
                    "UiText": {"text": "On target", "font_size": 22}}}
            ]}),
        )
        .unwrap();
    for _ in 0..3 {
        game.step(Input { screen: [1280.0, 720.0], ..Default::default() });
    }
    agent
        .call(
            "world.apply_ops",
            json!({"session": "device", "ops": [{"op": "despawn", "entity": "probe"}, {"op": "despawn", "entity": "probe_label"}]}),
        )
        .unwrap();
    game.step(Input::default());

    // A setting the platform's host changes mid-session (text size) is part of the session too.
    let setting: Vec<velay_core::Op> = serde_json::from_value(json!([
        {"op": "spawn", "name": "ui_settings", "components": {"UiSettings": {"text_scale": 1.5}}}
    ]))
    .unwrap();
    game.host_ops(&setting).unwrap();

    // Record and replay (move 4): the person keeps playing, with a tap, a held action and a
    // head pose, and the session replays exactly on another machine.
    let mut tap = Input { screen: [1280.0, 720.0], ..Default::default() };
    tap.head = Some(velay_core::HeadPose { position: [0.0, 1.6, 0.0], rotation: [0.0, 0.0, 0.0, 1.0] });
    for phase in [velay_core::PointerPhase::Down, velay_core::PointerPhase::Up] {
        let mut i = tap.clone();
        i.pointers.push(velay_core::Pointer::at(1, velay_core::PointerKind::Touch, phase, [640.0, 360.0]));
        game.step(i);
    }
    let mut held = Input::default();
    held.held.insert("jump".into());
    for _ in 0..20 {
        game.step(held.clone());
    }
    std::thread::sleep(std::time::Duration::from_millis(120));
    game.step(Input::default());
    let rec = agent.call("device.recording", json!({})).unwrap();
    assert_eq!(rec["end"]["tick"], 60, "{rec:#}");
    assert_eq!(rec["end"]["hash"], game.world.hash(), "the mark is the game's state at its last publish");

    // The Mac: a fresh engine with the same project world replays it to the same hash.
    let mac = velay_server::Engine::new(standard_game(), None).unwrap();
    mac.call("world.apply_ops", json!({"ops": start_ops})).unwrap();
    let replay = mac.call("playtest.run", rec["replay"]["params"].clone()).unwrap();
    assert_eq!(replay["start_hash"], rec["start"]["hash"], "same starting world");
    assert_eq!(replay["final"]["tick"], 60);
    assert_eq!(replay["final"]["hash"], rec["end"]["hash"], "the replay reaches the device's exact state: {replay:#}");
    assert_eq!(replay["events"]["tap"], 1, "the recorded tap replays: {:#}", replay["events"]);

    // Frame budget on the device: every frame the game draws is logged, and perf.stats reports
    // the device's frame rate and GPU time by stage. Needs a GPU; skip quietly where there is none.
    let p = agent.call("perf.stats", json!({})).unwrap();
    assert_eq!(p["frames"]["device"]["frames"], 0, "nothing drawn yet: {:#}", p["frames"]);
    let Ok(gpu) = velay_render::Gpu::headless() else { return };
    let mut renderer = velay_render::Renderer::new(&gpu);
    let format = velay_render::wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = gpu
        .device
        .create_texture(&velay_render::wgpu::TextureDescriptor {
            label: None,
            size: velay_render::wgpu::Extent3d { width: 320, height: 180, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: velay_render::wgpu::TextureDimension::D2,
            format,
            usage: velay_render::wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    for _ in 0..10 {
        game.step(Input::default());
        renderer.render(&gpu, &game.world, &game.view(), &target, format, 320, 180);
        // A presented frame waits for the GPU; offscreen, wait here so timestamps come back.
        let _ = gpu.device.poll(velay_render::wgpu::PollType::Wait { submission_index: None, timeout: None });
        game.rendered(&mut renderer);
    }
    let f = &agent.call("perf.stats", json!({})).unwrap()["frames"]["device"];
    assert_eq!(f["frames"], 10, "{f:#}");
    assert!(f["fps"].as_f64().unwrap() > 0.0 && f["cpu_ms"]["p50"].as_f64().unwrap() > 0.0, "{f:#}");
    assert_eq!(f["gpu_timing"], renderer.gpu_timing(), "{f:#}");
    if renderer.gpu_timing() {
        assert!(f["gpu_ms"]["p95"].as_f64().unwrap() > 0.0, "{f:#}");
        let stages: Vec<&str> =
            f["gpu_stages"].as_array().unwrap().iter().map(|s| s["stage"].as_str().unwrap()).collect();
        assert!(stages.contains(&"main") && stages.contains(&"tonemap"), "{f:#}");
    }
}
