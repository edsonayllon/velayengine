//! The studio's wireframe layouts rendered for real (GPU; skips without one). Writes the frames
//! to `target/studio-shots/` so a person can look at them.

use serde_json::json;
use velay::studio::{Pick, Studio, overlay::Mode};
use velay_server::ui::Sphere;

/// Points the Velay home at a folder of this run's own, before any studio opens. A studio reads
/// the person's preferences from there, and one left with the speaker on would make every test
/// that presses Play say "Starting the game" aloud on their computer. Set once per process, so
/// tests running in parallel never see the real home in between.
fn isolate_home() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let home = std::env::temp_dir().join(format!("velay_studio_test_{}_home", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        // SAFETY: the first thing any test here does, before it starts a studio or its threads.
        unsafe { std::env::set_var("VELAY_HOME", home) };
    });
}

fn project(name: &str, scene: bool) -> std::path::PathBuf {
    isolate_home();
    let dir = std::env::temp_dir().join(format!("velay_studio_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    velay_server::Project::create(&dir, name).unwrap();
    if scene {
        let e = velay_server::Engine::new(velay_core::Game::empty(), Some(velay_server::Project::open(&dir).unwrap()))
            .unwrap();
        e.call("world.apply_ops", json!({"ops": [
            {"op": "spawn", "name": "sun", "components": {"Light": {"intensity": 3}, "Transform": {"rotation": [-40, 30, 0]}}},
            {"op": "spawn", "name": "ground", "components": {"MeshRenderer": {"mesh": {"shape": "plane", "size": [30, 30]}, "material": {"base_color": [0.45, 0.55, 0.35, 1]}}}},
            {"op": "spawn", "name": "tower", "components": {"Transform": {"translation": [0, 1.5, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [1.2, 3, 1.2]}, "material": {"base_color": [0.75, 0.4, 0.3, 1]}}}},
            {"op": "spawn", "name": "tree", "components": {"Transform": {"translation": [-3, 1.2, 1]}, "MeshRenderer": {"mesh": {"shape": "cone", "radius": 0.9, "height": 2.4}, "material": {"base_color": [0.2, 0.5, 0.25, 1]}}}},
            {"op": "spawn", "name": "cam", "components": {"Transform": {"translation": [2, 3, 9], "rotation": [-14, 10, 0]}, "Camera": {}}}
        ]}))
        .unwrap();
        e.call("history.step", json!({"request": "a tower in a meadow", "summary": "added a brick tower and a tree"}))
            .unwrap();
        e.flush().unwrap();
    }
    dir
}

#[test]
fn pasted_lines_join_the_text_bar_as_one_line() {
    let mut s = Studio::open(&project("paste", false), velay_core::Game::empty()).unwrap();
    s.input = "make".into();
    s.paste(" a red\r\nbarn\t\u{7}now\n");
    assert_eq!(s.input, "make a red barn now ");
    assert!(s.focused, "a paste shows the bar as selected");
}

#[test]
fn select_all_then_a_key_clears_or_replaces_the_bar() {
    let mut s = Studio::open(&project("select", false), velay_core::Game::empty()).unwrap();
    s.type_text("a red barn");
    s.select_all();
    assert_eq!(s.overlay_state().input.selected_text(), "a red barn");
    s.delete(Pick::Char, true);
    assert_eq!(s.input, "", "Backspace clears it all");
    s.type_text("a red barn");
    s.select_all();
    s.type_text("b");
    assert_eq!(s.input, "b", "typing replaces it");
    s.select_all();
    s.paste("a blue barn");
    assert_eq!(s.input, "a blue barn", "so does a paste");
    s.delete(Pick::Char, true);
    assert_eq!(s.input, "a blue bar", "with nothing selected, one character");
    // An empty bar has nothing to select.
    s.input.clear();
    s.select_all();
    assert!(!s.overlay_state().input.has_selection());
}

/// The bar's words select as in any text field: drag, double click, Shift, and across lines.
#[test]
fn dragging_across_the_bars_words_selects_them() {
    let mut s = Studio::open(&project("drag", false), velay_core::Game::empty()).unwrap();
    (s.scale, s.mode) = (2.0, velay::studio::overlay::Mode::Chat);
    let (w, h) = (2560, 1440);
    s.type_text("a red barn by the sea");
    let (world, view) = s.frame_world(w, h);
    // The words as drawn: where they start, and how far each part of them reaches, in pixels.
    let words = world.view::<velay_core::UiText>().iter().find(|(_, t)| t.text.starts_with("a red")).unwrap().0;
    let layout =
        velay_ui::layout_world(&world, &mut velay_ui::Fonts::default(), w as f32, h as f32, &mut |_| Some((1, 1)));
    let rect = layout.elements.iter().find(|e| e.entity == words).unwrap().rect;
    let text = |t: &str| velay::look::measure(&velay::look::text(t, velay::look::TEXT, velay::look::BODY, [1.0; 4]))[0];
    let x = |before: &str| rect[0] + (text(&format!("{before}|")) - text("|")) * 2.0;
    let y = rect[1] + rect[3] * 0.5;
    let press = |s: &mut Studio, x: f32, clicks: u32, shift: bool| {
        assert!(s.click(&world, &view, x, y, w, h) && s.on_text, "the click is on the words");
        s.press_text((x, y), clicks, shift);
    };
    // Drag from before "red" to after "barn", let go, and the pointer no longer matters.
    press(&mut s, x("a "), 1, false);
    assert!(s.focused && !s.input.has_selection(), "a click only puts the caret there");
    s.drag_text((x("a red barn"), y));
    s.let_go();
    s.drag_text((x("a"), y));
    assert_eq!(s.input.selected_text(), "red barn");
    // One key replaces it all.
    s.delete(Pick::Char, true);
    assert_eq!(s.input, "a  by the sea");
    s.type_text("tower");
    assert_eq!(s.input, "a tower by the sea", "typed where the caret is");
    s.input = "a red barn by the sea".into();
    // Backwards, and well past the bar's end.
    press(&mut s, x("a red"), 1, false);
    s.drag_text((0.0, y));
    assert_eq!(s.input.selected_text(), "a red");
    s.let_go();
    // Two clicks take the word, and dragging on takes whole words; three take everything.
    press(&mut s, x("a re"), 2, false);
    assert_eq!(s.input.selected_text(), "red");
    s.drag_text((x("a red ba"), y));
    assert_eq!(s.input.selected_text(), "red barn");
    s.let_go();
    press(&mut s, x("a re"), 3, false);
    assert_eq!(s.input.selected_text(), "a red barn by the sea");
    s.let_go();
    // Shift carries on from the caret, by mouse and by key.
    press(&mut s, x("a "), 1, false);
    s.let_go();
    press(&mut s, x("a red"), 1, true);
    s.let_go();
    s.step(Pick::Word, false, true);
    assert_eq!(s.input.selected_text(), "red barn");
    s.step(Pick::Char, true, false);
    assert_eq!((s.input.has_selection(), s.input.caret()), (false, 2), "an arrow closes it");
    // A click on the game lets go of the words.
    s.select_all();
    s.click(&world, &view, 40.0, 40.0, w, h);
    assert!(!s.input.has_selection() && !s.focused);

    // Longer than the bar shows: the caret stays in view, and a drag past the edge goes on.
    let long = "make the tower taller and paint it the colour of old brick ".repeat(20);
    s.input = long.as_str().into();
    s.focused = true;
    s.frame_world(w, h);
    assert!(s.input.top > 0, "the end is in view");
    for _ in 0..80 {
        s.step_line(true, true);
        s.frame_world(w, h);
    }
    assert_eq!((s.input.top, s.input.selected_text()), (0, long.as_str()), "up to the start, selecting");
}

#[test]
fn the_studio_draws_every_wireframe_layout() {
    let Ok(gpu) = velay_render::Gpu::headless() else {
        eprintln!("no GPU: skipping");
        return;
    };
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/studio-shots");
    std::fs::create_dir_all(&out).unwrap();
    let shot = |studio: &mut Studio, name: &str| {
        studio.update();
        let img = studio.capture_frame(&gpu, 1280, 720).unwrap();
        img.save(out.join(format!("{name}.png"))).unwrap();
        img
    };

    // Voice, no game yet: the sphere alone in the centre.
    let mut s = Studio::open(&project("empty", false), velay_core::Game::empty()).unwrap();
    s.engine.call("ui.status", json!({"state": Sphere::Thinking})).unwrap();
    let img = shot(&mut s, "voice_empty_thinking");
    let p = img.get_pixel(640, 330).0;
    assert!(p[2] > p[1] && p[0] > 80, "the thinking sphere's violet core is at the centre: {p:?}");
    s.toggle_mode();
    s.input = "a walled garden at dusk".into();
    shot(&mut s, "chat_empty");

    // With a game: the sphere in the bottom-left corner; chat bar; history panel; a question with variants.
    let root = project("scene", true);
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.engine
        .call(
            "ui.status",
            json!({"state": Sphere::Working, "note": "The statue's face, about 10 minutes", "speech": false}),
        )
        .unwrap();
    s.engine.call("ui.say", json!({"text": "The tower is ready to look at."})).unwrap();
    shot(&mut s, "voice_game_working");
    s.toggle_mode();
    // More than one line's worth: the bar wraps it and grows instead of cutting it off.
    s.input = "make that one taller, and give the cards some thickness: right now they look like flat \
               pieces of paper lying on the table, with nothing to catch the light along their edges"
        .into();
    shot(&mut s, "chat_game");
    s.toggle_mode();
    s.input.clear();
    s.toggle_history();
    shot(&mut s, "history_open");
    // The game is centred in the space beside the panel: the camera's centre ray lands there.
    let (_, view) = s.frame_world(1280, 720);
    let ahead = view.eye + view.rotation * velay_core::glam::Vec3::NEG_Z * 10.0;
    let p = view.project(1280, 720, ahead).unwrap();
    let free_centre = 380.0 + (1280.0 - 380.0) / 2.0;
    assert!((p.x - free_centre).abs() < 1.0, "{p:?} vs {free_centre}");
    s.toggle_history();
    for (b, h) in [("short", 2.0), ("tall", 5.0)] {
        s.engine.call("world.branch", json!({"name": b})).unwrap();
        s.engine
            .call("world.apply_ops", json!({"branch": b, "ops": [
                {"op": "patch", "entity": "tower", "component": "Transform", "value": {"translation": [0, h / 2.0, 0]}},
                {"op": "patch", "entity": "tower", "component": "MeshRenderer", "value": {"mesh": {"shape": "cube", "size": [1.2, h, 1.2]}}}
            ]}))
            .unwrap();
    }
    s.engine
        .call("ui.ask", json!({"question": "Which tower?", "variants": [{"label": "Short", "branch": "short"}, {"label": "Tall", "branch": "tall"}]}))
        .unwrap();
    shot(&mut s, "question_variants");
    // Saying "the tall one" answers it.
    s.input = "the tall one".into();
    s.send();
    let t = s.engine.call("world.query", json!({"entities": ["tower"]})).unwrap();
    assert_eq!(t["entities"][0]["components"]["MeshRenderer"]["mesh"]["size"][1], 5.0);
    assert!(s.mode == Mode::Voice);
}

/// What can't be attached is said, never dropped in silence.
#[test]
fn a_picture_that_cannot_be_attached_says_why() {
    use velay::studio::picture::{MOST, Picture};
    let root = project("pictures", false);
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    let said = |s: &Studio| s.overlay_state().subtitle.map(|(t, _)| t).unwrap_or_default();
    s.attach(Picture::from_bytes(&root, b"not a picture"));
    assert!(s.pictures.is_empty() && said(&s).contains("couldn't read"), "{}", said(&s));
    for _ in 0..=MOST {
        s.attach(Picture::from_image(&root, image::DynamicImage::new_rgb8(4, 4)));
    }
    assert!(s.pictures.len() == MOST && said(&s).contains("at a time"), "{}", said(&s));
}

/// The studio's loop with an agent: a stand-in for `claude` that speaks the same stream-json and
/// works through the real `velay` CLI against the studio's own server.
#[test]
fn a_request_flows_through_the_agent_to_a_history_step() {
    let root = project("agent", true);
    let script = root.join("fake-agent.sh");
    std::fs::write(
        &script,
        r#"#!/bin/sh
echo "$@" > "$(dirname "$0")/agent-args.txt"
read -r line
printf '%s' "$line" > "$(dirname "$0")/agent-read.json"
echo '{"type":"system","subtype":"init","model":"stand-in"}'
echo '{"type":"assistant","message":{"content":[{"type":"text","text":"Adding a wall."},{"type":"tool_use","name":"mcp__velay__world_apply_ops","input":{}}]}}'
"$VELAY_BIN" call world.apply_ops '{"ops":[{"op":"spawn","name":"wall","components":{"Transform":{"translation":[3,0.5,0]},"MeshRenderer":{}}}]}' >/dev/null || exit 1
"$VELAY_BIN" call ui.say '{"text":"The wall is up."}' >/dev/null || exit 1
echo '{"type":"result","subtype":"success","is_error":false,"result":"Added a wall east of the tower.","total_cost_usd":0}'
cat >/dev/null
"#,
    )
    .unwrap();
    std::process::Command::new("chmod").arg("+x").arg(&script).status().unwrap();
    // SAFETY: set before the studio starts its agent; no other test in this binary reads them.
    unsafe {
        std::env::set_var("VELAY_AGENT_CMD", &script);
        std::env::set_var("VELAY_BIN", env!("CARGO_BIN_EXE_velay"));
    }
    // SAFETY: as above. A stand-in key makes credits look available; it's never used, because
    // the person picks their own plan below.
    unsafe { std::env::set_var("ANTHROPIC_API_KEY", "not-a-real-key") };
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.engine.call("ui.status", json!({"speech": false})).unwrap();
    assert!(!s.listen && !s.speak, "nothing listens or speaks until the person turns each on");
    // Hands-free has no bar, so nothing unseen is sent from it; a typed character is the hands
    // taking over, and the bar is back with it.
    s.listen = true;
    s.input = "unseen".into();
    s.send();
    assert_eq!((s.input.as_str(), s.overlay_state().question), ("unseen", None), "nothing was sent");
    s.input.clear();
    s.type_text("a");
    assert!(!s.listen && s.input == "a", "typing leaves hands-free");
    s.input.clear();
    // Started on credits while the person has their own agent: nothing is spent before asking.
    s.path = velay::studio::AgentPath::Velay;
    // With voice built in, the request arrives the way the microphone delivers it.
    #[cfg(feature = "voice")]
    {
        use velay_voice::mic::Heard;
        // What the microphone hears goes straight to Velay: a draft in the bar is the person's,
        // and no sound replaces it.
        s.input = "a half-typed thought".into();
        s.heard(Heard::Speaking(true));
        assert_eq!(s.overlay_state().sphere, velay_server::ui::Sphere::Listening, "the sphere shows it's listening");
        s.heard(Heard::Text("add a wall".into()));
        assert_eq!(s.input, "a half-typed thought", "the draft is untouched");
        s.input.clear();
        assert_ne!(s.overlay_state().sphere, velay_server::ui::Sphere::Listening);
    }
    #[cfg(not(feature = "voice"))]
    {
        s.input = "add a wall".into();
        let dot = image::DynamicImage::new_rgb8(4, 4);
        s.attach(velay::studio::picture::Picture::from_image(&root, dot));
        s.send();
        assert!(s.input.is_empty() && s.pictures.is_empty(), "both went with the request");
    }
    let asked = s.overlay_state().question.expect("the studio asks before spending credits");
    assert!(asked.text.contains("own plan"), "{}", asked.text);
    assert_eq!(s.overlay_state().sphere, Sphere::NeedsYou);
    let steps = s.engine.call("history.list", json!({})).unwrap();
    assert!(
        !steps["steps"].as_array().unwrap().iter().any(|st| st["request"] == "add a wall"),
        "nothing ran before the answer"
    );
    // A picture in the bar while the question is answered isn't part of the answer: it stays.
    let next = image::DynamicImage::new_rgb8(4, 4);
    s.attach(velay::studio::picture::Picture::from_image(&root, next));
    s.input = "my own plan".into();
    s.send();
    assert_eq!(s.pictures.len(), 1);
    // Backspace takes it off once there are no words left to take.
    s.type_text("a");
    s.delete(Pick::Char, true);
    assert_eq!((s.input.as_str(), s.pictures.len()), ("", 1));
    s.delete(Pick::Char, true);
    assert!(s.pictures.is_empty());
    assert_eq!(s.path, velay::studio::AgentPath::Own);
    assert_eq!(
        velay::studio::AgentPath::remembered(&root),
        Some(velay::studio::AgentPath::Own),
        "remembered for this world"
    );
    // Sent: the person's words show back at once, before the agent has said anything.
    let sent = s.overlay_state();
    assert_eq!(sent.note.as_deref(), Some("“add a wall”"));
    assert_eq!((sent.subtitle, sent.sphere), (None, Sphere::Thinking));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let step = loop {
        s.update();
        let h = s.engine.call("history.list", json!({})).unwrap();
        if let Some(step) = h["steps"].as_array().and_then(|a| a.iter().find(|st| st["request"] == "add a wall")) {
            break step.clone();
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the agent never finished: {:#}",
            s.engine.call("ui.feed", json!({})).unwrap()
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert_eq!(step["summary"], "Added a wall east of the tower.");
    // It ran on the person's model and effort (nothing chosen yet: Opus, high).
    // The picture waited with the request while the studio asked, and reached the agent with it.
    #[cfg(not(feature = "voice"))]
    {
        let read: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("agent-read.json")).unwrap()).unwrap();
        let content = &read["message"]["content"];
        assert_eq!((&content[0]["type"], &content[1]["text"]), (&json!("image"), &json!("add a wall")));
    }
    let args = std::fs::read_to_string(root.join("agent-args.txt")).unwrap();
    assert!(args.contains("--model claude-opus-5-5 --effort high"), "{args}");
    let w = s.engine.call("world.query", json!({"entities": ["wall"]})).unwrap();
    assert_eq!(w["total"], 1, "the agent's change landed in the studio's engine");
    let feed = s.engine.call("ui.feed", json!({})).unwrap();
    let kinds: Vec<&str> = feed["lines"].as_array().unwrap().iter().map(|l| l["kind"].as_str().unwrap()).collect();
    assert!(kinds.contains(&"person") && kinds.contains(&"text") && kinds.contains(&"said"), "{kinds:?}");
    assert_eq!(feed["state"], "idle", "the sphere settles when the turn ends");
    let st = s.overlay_state();
    assert_eq!(st.note, None, "the echo gives way to the reply");
    assert_eq!(st.subtitle.map(|x| x.0).as_deref(), Some("The wall is up."));
    if velay_render::Gpu::headless().is_ok() {
        let id = step["id"].as_u64().unwrap();
        assert!(root.join(format!(".velay/thumbs/{id}.png")).exists(), "a thumbnail for the step");
    }
}

/// One real turn with the person's own Claude Code (uses their plan; run by hand with
/// `cargo test -p velay --test studio real_agent -- --ignored --nocapture`).
#[test]
#[ignore]
fn real_agent_turn() {
    let root = project("real", true);
    // SAFETY: only this test runs when it's asked for by name.
    unsafe {
        std::env::remove_var("VELAY_AGENT_CMD");
        std::env::set_var("VELAY_BIN", env!("CARGO_BIN_EXE_velay"));
    }
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.engine.call("ui.status", json!({"speech": false})).unwrap();
    s.input = "Put a small red sphere on the ground just to the right of the tower, then tell me it's ready.".into();
    s.send();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    loop {
        s.update();
        let feed = s.engine.call("ui.feed", json!({})).unwrap();
        let steps = s.engine.call("history.list", json!({})).unwrap()["steps"].as_array().unwrap().len();
        if steps >= 2 {
            println!("feed: {:#}", feed["lines"]);
            break;
        }
        assert!(std::time::Instant::now() < deadline, "no finished turn: {feed:#}");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let q = s
        .engine
        .call("world.query", json!({"with": ["MeshRenderer"], "components": ["MeshRenderer", "Transform"]}))
        .unwrap();
    println!("world: {:#}", q["entities"]);
    let spheres = q["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["components"]["MeshRenderer"]["mesh"]["shape"] == "sphere")
        .count();
    assert_eq!(spheres, 1, "the agent added the sphere");
    let feed = s.engine.call("ui.feed", json!({})).unwrap();
    assert!(feed["lines"].as_array().unwrap().iter().any(|l| l["kind"] == "said"), "it spoke through ui.say");
    if let Ok(gpu) = velay_render::Gpu::headless() {
        let img = s.capture_frame(&gpu, 1280, 720).unwrap();
        img.save(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/studio-shots/real_agent.png"))
            .unwrap();
    }
}

/// Steps the studio until `done`, or panics after `secs`.
fn wait(s: &mut Studio, secs: u64, what: &str, mut done: impl FnMut(&mut Studio) -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    while !done(s) {
        assert!(std::time::Instant::now() < until, "timed out waiting for {what}");
        s.update();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

fn play_tick(s: &Studio) -> u64 {
    s.play_ticks()
}

#[test]
fn play_runs_the_game_in_the_studio_and_stop_returns_to_the_world_as_built() {
    let root = project("play", true);
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    let built = s.engine.trunk().world.hash();
    assert!(!s.playing());
    s.toggle_play();
    wait(&mut s, 20, "the game to start", |s| s.playing());
    assert!(s.overlay_state().playing);
    wait(&mut s, 5, "the game to tick in real time", |s| play_tick(s) >= 10);
    s.toggle_play();
    assert!(!s.playing() && !s.overlay_state().playing);
    assert_eq!(s.engine.trunk().world.hash(), built, "playing never changes the world as built");
}

/// A game that lays itself out for its screen: each tick a panel named "page" is sized to it.
fn laid_out() -> velay_core::Game {
    fn lay_out(w: &mut velay_core::World) {
        let size = w.resource::<velay_core::Input>().map(|i| i.screen).unwrap_or_default();
        let page = w.find("page").unwrap_or_else(|| {
            let e = w.spawn();
            w.set_name(e, Some("page".into())).unwrap();
            e
        });
        w.insert(page, velay_core::UiPanel { size, ..Default::default() });
    }
    velay_core::Game {
        name: "laid_out",
        setup: |_| {},
        schedule: || {
            let mut s = velay_core::Schedule::new();
            s.add("lay_out", lay_out);
            s
        },
    }
}

/// The size the preview's page was laid out at.
fn preview_page(s: &Studio) -> [f32; 2] {
    let w = s.engine.session_world("preview").unwrap();
    w.find("page").and_then(|e| w.get::<velay_core::UiPanel>(e)).map(|p| p.size).unwrap_or_default()
}

#[test]
fn the_preview_is_laid_out_for_the_window_it_is_drawn_in() {
    let mut s = Studio::open(&project("preview_screen", false), laid_out()).unwrap();
    // The window's first size is taken at once: a game that lays itself out for its screen
    // shows the layout this window gets, not the one for some other shape.
    s.set_play_screen(800.0, 1200.0);
    s.update();
    assert_eq!(preview_page(&s), [800.0, 1200.0]);
    // While the window's edge is dragged the preview waits; once the size holds still it
    // follows.
    s.set_play_screen(1600.0, 900.0);
    s.update();
    assert_eq!(preview_page(&s), [800.0, 1200.0], "not on every frame of a drag");
    std::thread::sleep(std::time::Duration::from_millis(200));
    s.set_play_screen(1600.0, 900.0);
    s.update();
    assert_eq!(preview_page(&s), [1600.0, 900.0]);
}

/// The real thing: a world whose game is its own code (`VELAY_PLAY_WORLD`, a copy of one), built
/// and played through the studio with a click at `VELAY_PLAY_CLICK` ("x,y" in a 1280x720 window).
/// The click must change the game.
#[test]
#[ignore = "needs VELAY_PLAY_WORLD: a copy of a world with game code"]
fn a_click_reaches_a_worlds_own_game_code() {
    let root = std::path::PathBuf::from(std::env::var("VELAY_PLAY_WORLD").expect("VELAY_PLAY_WORLD"));
    let click = std::env::var("VELAY_PLAY_CLICK").unwrap_or("340,110".into());
    let (x, y) = click.split_once(',').map(|(x, y)| (x.parse::<f32>().unwrap(), y.parse::<f32>().unwrap())).unwrap();
    isolate_home();
    let mut s = Studio::open(&root, velay::standard_game()).unwrap();
    s.toggle_play();
    wait(&mut s, 300, "the game to build and start", |s| s.playing() || s.overlay_state().subtitle.is_some());
    assert!(s.playing(), "it didn't start: {:?}", s.overlay_state().subtitle);
    s.set_play_screen(1280.0, 720.0);
    let settle = |s: &mut Studio, ticks: u64| {
        let at = play_tick(s);
        wait(s, 20, "the game to run on", |s| play_tick(s) >= at + ticks);
        s.engine.session_world("play").unwrap().hash()
    };
    settle(&mut s, 90);
    let (idle_a, idle_b) = (settle(&mut s, 30), settle(&mut s, 30));
    assert_eq!(idle_a, idle_b, "left alone, the game should sit still (else this test can't tell)");
    s.play_pointer((x, y), Some(true));
    settle(&mut s, 4);
    s.play_pointer((x, y), Some(false));
    assert_ne!(settle(&mut s, 60), idle_b, "the click changed nothing");
}

#[test]
fn pointing_at_something_on_the_screen_marks_it() {
    let root = project("point", false);
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.engine
        .call(
            "world.apply_ops",
            json!({"ops": [{"op": "spawn", "name": "card", "components": {"UiPanel": {
                "anchor": "top_left", "offset": [100, 100], "size": [80, 112], "color": [1, 1, 1, 1]}}}]}),
        )
        .unwrap();
    let (world, view) = s.frame_world(1280, 720);
    assert!(!s.click(&world, &view, 140.0, 150.0, 1280, 720), "not one of the studio's own controls");
    assert_eq!(s.overlay_state().pointing.as_deref(), Some("card"), "the bar names what's pointed at");
    let (world, _) = s.frame_world(1280, 720);
    let id = world.view::<velay_core::UiPanel>().iter().find(|(e, _)| world.name(*e) == Some("card")).unwrap().0;
    let card = world.get::<velay_core::UiPanel>(id).unwrap();
    // Gold: the colour of the person's attention everywhere in Velay.
    let gold = velay::look::Theme::DARK.gold;
    assert!(card.border_width >= 3.0 && card.border_color == gold, "and it's outlined in gold: {card:?}");
    // The outline is only drawn, never written into the world.
    let trunk = s.engine.trunk();
    let saved = trunk.world.get::<velay_core::UiPanel>(id).unwrap();
    assert!(saved.border_width < 3.0);
}

/// A game whose code draws it: each tick it paints the card red and deals a second one.
fn painted() -> velay_core::Game {
    fn paint(w: &mut velay_core::World) {
        if let Some(card) = w.find("card") {
            let mut p = w.get::<velay_core::UiPanel>(card).unwrap();
            p.color = [1.0, 0.0, 0.0, 1.0];
            w.insert(card, p);
        }
        if w.find("dealt").is_none() {
            let e = w.spawn();
            w.set_name(e, Some("dealt".into())).unwrap();
            w.insert(
                e,
                velay_core::UiPanel {
                    anchor: velay_core::UiAnchor::TopLeft,
                    offset: [300.0, 100.0],
                    size: [80.0, 112.0],
                    ..Default::default()
                },
            );
        }
    }
    velay_core::Game {
        name: "painted",
        setup: |_| {},
        schedule: || {
            let mut s = velay_core::Schedule::new();
            s.add("paint", paint);
            s
        },
    }
}

/// The preview is the game as Play starts it, not the world as saved: what the game's code
/// draws shows without pressing Play, follows the world as it changes, and can be pointed at.
#[test]
fn the_preview_shows_what_the_games_code_draws() {
    let root = project("preview", false);
    let mut s = Studio::open(&root, painted()).unwrap();
    let spawn = |s: &Studio, name: &str, x: f32| {
        s.engine
            .call(
                "world.apply_ops",
                json!({"ops": [{"op": "spawn", "name": name, "components": {"UiPanel": {
                    "anchor": "top_left", "offset": [x, 100], "size": [80, 112], "color": [1, 1, 1, 1]}}}]}),
            )
            .unwrap();
    };
    spawn(&s, "card", 100.0);
    s.update();
    let (world, view) = s.frame_world(1280, 720);
    let card = world.find("card").unwrap();
    assert_eq!(world.get::<velay_core::UiPanel>(card).unwrap().color, [1.0, 0.0, 0.0, 1.0], "the code's paint");
    assert!(world.find("dealt").is_some(), "what the code dealt is on show");
    // The world as built is untouched: the code ran on a copy.
    let trunk = s.engine.trunk().world.clone();
    assert_eq!(trunk.get::<velay_core::UiPanel>(trunk.find("card").unwrap()).unwrap().color, [1.0; 4]);
    assert!(trunk.find("dealt").is_none());
    // Something only the code made can be pointed at.
    s.click(&world, &view, 340.0, 150.0, 1280, 720);
    assert_eq!(s.overlay_state().pointing.as_deref(), Some("dealt"));
    // A change to the world shows on the next frame.
    spawn(&s, "late", 500.0);
    s.update();
    assert!(s.frame_world(1280, 720).0.find("late").is_some());
}

/// The person follows along: an agent working through the server (their own Claude in a
/// terminal) shows in the sphere, and the studio draws the session it works in, not only the
/// game's first frame.
#[test]
fn an_agent_in_the_terminal_shows_in_the_sphere_and_the_view_follows_it() {
    let root = project("follow", true);
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.update();
    assert!(matches!(s.engine.ui_state().sphere, Sphere::Idle));
    // An agent's call through the project's server.
    let mut agent = velay_server::Client::for_project(&root, false).unwrap();
    agent.call("sim.reset", json!({"session": "menus"})).unwrap();
    agent
        .call(
            "world.apply_ops",
            json!({"session": "menus", "ops": [{"op": "spawn", "name": "menu_marker", "components": {}}]}),
        )
        .unwrap();
    s.update();
    assert!(matches!(s.engine.ui_state().sphere, Sphere::Thinking), "the sphere shows the agent at work");
    let (world, _) = s.frame_world(640, 400);
    assert!(world.find("menu_marker").is_some(), "the studio draws the session the agent works in");
    // The agent's turn ends: the hub's picture of the world is redrawn from the game as it runs
    // (the hub can't draw it itself, it doesn't run the game's code).
    let picture = root.join(".velay/picture.png");
    let _ = std::fs::remove_file(&picture);
    agent.call("ui.agent", json!({"state": "idle"})).unwrap();
    s.update();
    assert!(matches!(s.engine.ui_state().sphere, Sphere::Idle), "the sphere rests when the turn ends");
    if velay_render::Gpu::headless().is_ok() {
        assert!(picture.is_file(), "the hub's picture is redrawn after an outside agent's turn");
    }
}

/// A world with a game crate of its own in `game/` (its code deals a card each tick), and the
/// picture a studio drew of it last time.
fn world_with_code(name: &str, source: &str) -> std::path::PathBuf {
    let root = project(name, true);
    std::fs::create_dir_all(root.join("game/src")).unwrap();
    std::fs::write(
        root.join("game/Cargo.toml"),
        "[package]\nname = \"dealer\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nvelay_core = \"*\"\n",
    )
    .unwrap();
    std::fs::write(root.join("game/src/lib.rs"), source).unwrap();
    image::RgbaImage::from_pixel(64, 80, image::Rgba([200, 60, 60, 255]))
        .save(root.join(".velay/picture.png"))
        .unwrap();
    root
}

const DEALER: &str = r#"use velay_core::{Game, Schedule, UiPanel, World};

fn deal(w: &mut World) {
    if w.find("dealt").is_none() {
        let e = w.spawn();
        w.set_name(e, Some("dealt".into())).unwrap();
        w.insert(e, UiPanel { size: [80.0, 112.0], ..Default::default() });
    }
}

fn schedule() -> Schedule {
    let mut s = Schedule::new();
    s.add("deal", deal);
    s
}

pub const GAME: Game = Game { name: "dealer", setup: |_| {}, schedule };
"#;

/// The picture standing in for the game in a frame, and how solid it is.
fn cover(world: &velay_core::World) -> Option<f32> {
    world
        .view::<velay_core::UiImage>()
        .iter()
        .find(|(_, i)| i.texture.ends_with(".velay/picture.png"))
        .map(|(_, i)| i.opacity)
}

/// One test builds game code at a time (each is a compiler run, and they time out together).
static ONE_BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A game with code of its own opens at once: its last picture stands where the game will be,
/// with a line saying it's loading, while the code is built off the window's thread. The live
/// game then takes the picture's place, and the next time the world opens nothing is built.
#[test]
fn the_worlds_picture_stands_in_while_its_code_loads() {
    let _one = ONE_BUILD.lock().unwrap_or_else(|e| e.into_inner());
    let root = world_with_code("loading", DEALER);
    let picture = std::fs::read(root.join(".velay/picture.png")).unwrap();
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.load_code(false);
    // At once, before any code is in: the picture, not the world without its code.
    s.update();
    let (world, _) = s.frame_world(1280, 720);
    assert_eq!(cover(&world), Some(1.0), "the picture stands in for the game");
    assert!(world.find("tower").is_none(), "the world without its code isn't shown as the game");
    let st = s.overlay_state();
    assert!(st.waiting && matches!(st.sphere, Sphere::Working));
    assert!(matches!(st.note.as_deref(), Some("Loading the game" | "Building the game")), "{:?}", st.note);
    assert_eq!(
        std::fs::read(root.join(".velay/picture.png")).unwrap(),
        picture,
        "and it isn't redrawn without the code"
    );

    wait(&mut s, 240, "the game's code to load", |s| !s.overlay_state().waiting);
    // The live game, with the picture fading off it, then the game alone.
    s.update();
    let (world, _) = s.frame_world(1280, 720);
    assert!(world.find("dealt").is_some() && world.find("tower").is_some(), "the game as its code draws it");
    assert!(cover(&world).is_some_and(|o| o > 0.0), "the picture gives way, it isn't cut");
    std::thread::sleep(std::time::Duration::from_millis(400));
    assert_eq!(cover(&s.frame_world(1280, 720).0), None);
    let st = s.overlay_state();
    assert!(st.note.is_none() && matches!(st.sphere, Sphere::Idle), "{:?} {:?}", st.note, st.sphere);
    let perf = s.engine.call("perf.stats", json!({})).unwrap();
    assert_eq!(perf["last_code"], "built", "{perf:#}");
    drop(s);

    // Opened again with nothing changed: the kept library is loaded, and nothing is compiled.
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    let t0 = std::time::Instant::now();
    s.load_code(true);
    let loaded = t0.elapsed();
    s.update();
    let (world, _) = s.frame_world(1280, 720);
    assert!(world.find("dealt").is_some() && cover(&world).is_none());
    assert_eq!(s.engine.call("perf.stats", json!({})).unwrap()["last_code"], "reused");
    assert!(loaded.as_secs_f64() < 1.0, "loading the kept library took {loaded:?}");
}

/// A game whose code doesn't build still opens: its picture stays, the loading line gives way
/// to a plain one, and when the source is fixed the game comes in without anyone asking.
#[test]
fn a_game_whose_code_doesnt_build_keeps_its_picture_and_says_so() {
    let _one = ONE_BUILD.lock().unwrap_or_else(|e| e.into_inner());
    let root = world_with_code("broken", &DEALER.replace("is_none()", "is_none("));
    let picture = std::fs::read(root.join(".velay/picture.png")).unwrap();
    let mut s = Studio::open(&root, velay_core::Game::empty()).unwrap();
    s.load_code(true);
    s.update();
    let st = s.overlay_state();
    assert!(st.waiting, "there is still no game to show");
    assert_eq!(st.note.as_deref(), Some("The game's code doesn't build yet"));
    assert!(matches!(st.sphere, Sphere::Idle), "nothing is being worked on any more: {:?}", st.sphere);
    assert_eq!(cover(&s.frame_world(1280, 720).0), Some(1.0), "the picture stays");
    assert_eq!(std::fs::read(root.join(".velay/picture.png")).unwrap(), picture);
    // Play says the same, and what to do.
    s.toggle_play();
    wait(&mut s, 240, "Play to give up", |s| s.overlay_state().subtitle.is_some());
    let said = s.overlay_state().subtitle.unwrap().0;
    assert_eq!(said, "I couldn't start the game: its code doesn't build yet. Ask me to fix it.");
    assert!(!s.playing());

    // Fixed (by an agent, or in an editor): the studio builds it and the game takes its place.
    std::fs::write(root.join("game/src/lib.rs"), DEALER).unwrap();
    wait(&mut s, 240, "the fixed code to load", |s| !s.overlay_state().waiting);
    s.update();
    assert!(s.frame_world(1280, 720).0.find("dealt").is_some());
}

/// Words on gold are read off the metal itself, not a token: every button size the hub and the
/// studio use, at rest and as its reflection runs under the pointer. The darkest thing under the
/// words still gives their ink 4.5:1.
#[test]
fn words_read_on_gold_wherever_its_reflection_runs() {
    use velay::look::{self, Theme};
    use velay_core::{UiAnchor, UiPanel, World};
    let Ok(gpu) = velay_render::Gpu::headless() else { return };
    let mut r = velay_render::Renderer::new(&gpu);
    let light = |c: [f32; 3]| {
        let f = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
    };
    let t = Theme::DARK;
    let ink = light([t.primary_text[0], t.primary_text[1], t.primary_text[2]]);
    // Each button's size, and how much of it its words can cover.
    let sizes = [
        ([58.0, 28.0], [34.0, 14.0]),
        ([36.0, 36.0], [16.0, 18.0]),
        ([92.0, 36.0], [56.0, 18.0]),
        ([496.0, 44.0], [300.0, 20.0]),
    ];
    for (size, words) in sizes {
        for step in 0..=5 {
            let mut w = World::new();
            let e = w.spawn();
            let flat = UiPanel { anchor: UiAnchor::Center, size, corner_radius: size[1] / 2.0, ..Default::default() };
            w.insert(e, look::molten(flat, &t, step as f32 / 5.0));
            let img = r.capture(&gpu, &w, &velay_render::View::for_world(&w), 1280, 720).unwrap();
            let mut dark = f32::MAX;
            for x in (640 - words[0] as u32 / 2)..(640 + words[0] as u32 / 2) {
                for y in (360 - words[1] as u32 / 2)..(360 + words[1] as u32 / 2) {
                    let [r, g, b, _] = img.get_pixel(x, y).0.map(|v| v as f32 / 255.0);
                    dark = dark.min(light([r, g, b]));
                }
            }
            let ratio = (dark + 0.05) / (ink + 0.05);
            assert!(ratio >= 4.5, "{size:?} at step {step}: {ratio:.2}:1");
        }
    }
}
