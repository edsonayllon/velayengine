//! Pointers and picking: taps name the entity, face and UV
//! they land on; UI buttons click by pointer and by pad; a 500-tile grid scrolls by drag, wheel
//! and focus.

use serde_json::{Value, json};
use velay_core::{
    EntityId, EntityRef, Input, Pointer, PointerKind, PointerPhase, PointerRay, Schedule, Time, UiButton, UiScroll,
    World,
};
use velay_sim::{Event, drain_events};

fn new_world() -> (World, Schedule) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    (w, velay_sim::schedule())
}

fn spawn(w: &mut World, name: &str, components: Value) -> EntityId {
    let e = w.spawn();
    w.set_name(e, Some(name.into())).unwrap();
    for (c, v) in components.as_object().unwrap() {
        w.set_json(e, c, v.clone()).unwrap();
    }
    e
}

fn id(w: &World, name: &str) -> EntityId {
    w.resolve(&EntityRef::Name(name.into())).unwrap()
}

const SCREEN: [f32; 2] = [1280.0, 720.0];

/// One tick with these pointers (and held actions); returns the events it produced.
fn tick(w: &mut World, s: &mut Schedule, pointers: Vec<Pointer>, held: &[&str]) -> Vec<Event> {
    let input =
        Input { pointers, screen: SCREEN, held: held.iter().map(|h| h.to_string()).collect(), ..Default::default() };
    w.insert_resource(input);
    s.run_ticks(w, 1);
    drain_events(w)
}

fn tap_at(w: &mut World, s: &mut Schedule, pos: [f32; 2]) -> Vec<Event> {
    let mut ev = tick(w, s, vec![Pointer::at(0, PointerKind::Touch, PointerPhase::Down, pos)], &[]);
    ev.extend(tick(w, s, vec![Pointer::at(0, PointerKind::Touch, PointerPhase::Up, pos)], &[]));
    ev
}

fn kinds(ev: &[Event]) -> Vec<&str> {
    ev.iter().map(|e| e.kind.as_str()).collect()
}

/// A camera at z = 5 looking down -Z at a 2 m cube at the origin.
fn cube_scene(w: &mut World) {
    spawn(w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}));
    spawn(w, "cube", json!({"Transform": {}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [2, 2, 2]}}}));
}

#[test]
fn a_tap_on_a_cube_names_the_face_and_cell() {
    let (mut w, mut s) = new_world();
    cube_scene(&mut w);
    // The screen centre hits the middle of the +z face.
    let ev = tap_at(&mut w, &mut s, [640.0, 360.0]);
    assert_eq!(kinds(&ev), ["pointer_down", "pointer_up", "tap"]);
    let tap = &ev[2];
    assert_eq!(tap.name.as_deref(), Some("cube"));
    assert_eq!(tap.data["face"], "+z");
    assert_eq!(tap.data["ui"], false);
    let uv = &tap.data["uv"];
    assert!((uv[0].as_f64().unwrap() - 0.5).abs() < 0.01 && (uv[1].as_f64().unwrap() - 0.5).abs() < 0.01, "{uv}");
    let p = &tap.data["point"];
    assert!((p[2].as_f64().unwrap() - 1.0).abs() < 1e-3, "on the front face: {p}");

    // A 3x3 grid on the face: the cell is uv * 3. Upper-left of centre lands in cell (0, 0).
    let half = 360.0 / (25f32.to_radians().tan() * 4.0); // pixels per metre at the face (4 m away)
    let ev = tap_at(&mut w, &mut s, [640.0 - 0.8 * half, 360.0 - 0.8 * half]);
    let uv = &ev.iter().find(|e| e.kind == "tap").unwrap().data["uv"];
    let cell = |v: &Value| (v.as_f64().unwrap() * 3.0).floor() as i32;
    assert_eq!((cell(&uv[0]), cell(&uv[1])), (0, 0), "{uv}");

    // Off the cube: down and up but no tap target.
    let ev = tap_at(&mut w, &mut s, [10.0, 10.0]);
    assert_eq!(kinds(&ev), ["pointer_down", "pointer_up"]);
}

/// An orthographic camera 720 units tall on a 720-pixel screen: a world unit is a pixel, the
/// camera's position is the middle of the screen, and a tap picks what is drawn under it at any
/// depth. Where a point projects and where a tap there lands agree.
#[test]
fn an_orthographic_camera_picks_a_unit_per_pixel() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "camera", json!({"Transform": {"translation": [100, 50, 10]}, "Camera": {"ortho_height": 720}}));
    let cube = json!({"shape": "cube", "size": [20, 20, 20]});
    spawn(&mut w, "crate", json!({"Transform": {"translation": [300, 200, 0]}, "MeshRenderer": {"mesh": cube}}));
    // 200 right of and 150 above the camera, so right of and above the screen's middle.
    let at = velay_ui::project_point(&w, glam::Vec3::new(300.0, 200.0, 0.0), SCREEN[0], SCREEN[1]).unwrap();
    assert!((at[0] - 840.0).abs() < 0.01 && (at[1] - 210.0).abs() < 0.01, "{at:?}");
    let ray = velay_sim::camera_ray(&w, at, SCREEN).unwrap();
    assert!((ray.origin - glam::Vec3::new(300.0, 200.0, 10.0)).length() < 0.01, "{:?}", ray.origin);
    assert!((ray.dir - glam::Vec3::NEG_Z).length() < 1e-5, "{:?}", ray.dir);

    let ev = tap_at(&mut w, &mut s, at);
    let tap = ev.iter().find(|e| e.kind == "tap").expect("the tap lands on the crate");
    assert_eq!(tap.name.as_deref(), Some("crate"));
    assert_eq!(tap.data["face"], "+z");
    // 9 pixels from its middle is still the crate (it is 10 units to an edge); 11 is past it.
    let ev = tap_at(&mut w, &mut s, [at[0] + 9.0, at[1] - 9.0]);
    assert!(ev.iter().any(|e| e.kind == "tap"));
    let ev = tap_at(&mut w, &mut s, [at[0] + 11.0, at[1]]);
    assert!(!ev.iter().any(|e| e.kind == "tap"));
}

/// Sprites take taps where they are drawn: the topmost one under the pointer (by layer), ahead
/// of a mesh behind them, with where on the picture the tap landed.
#[test]
fn a_tap_lands_on_the_topmost_sprite() {
    let (mut w, mut s) = new_world();
    spawn(
        &mut w,
        "camera",
        json!({"Transform": {"translation": [0, 0, 100]}, "Camera": {"ortho_height": 720, "far": 500}}),
    );
    let wall = json!({"shape": "cube", "size": [400, 400, 10]});
    spawn(&mut w, "wall", json!({"Transform": {"translation": [0, 0, -50]}, "MeshRenderer": {"mesh": wall}}));
    spawn(&mut w, "card", json!({"Transform": {}, "Sprite": {"size": [100, 60], "layer": 1}}));
    // Above it and turned a quarter: 40 wide and 100 tall on screen.
    let coin = json!({"Transform": {"translation": [40, 0, 0], "rotation": [0, 0, 90]}, "Sprite": {"size": [100, 40], "layer": 2}});
    spawn(&mut w, "coin", coin);

    let tap = |w: &mut World, s: &mut Schedule, pos| tap_at(w, s, pos).into_iter().find(|e| e.kind == "tap");
    // The card alone, a quarter of the way in from its left and top edges.
    let ev = tap(&mut w, &mut s, [640.0 - 25.0, 360.0 - 15.0]).expect("a tap on the card");
    assert_eq!(ev.name.as_deref(), Some("card"));
    assert_eq!(ev.data["sprite"], true);
    let uv = &ev.data["uv"];
    assert!((uv[0].as_f64().unwrap() - 0.25).abs() < 1e-3 && (uv[1].as_f64().unwrap() - 0.25).abs() < 1e-3, "{uv}");
    assert!(ev.data["point"][2].as_f64().unwrap().abs() < 1e-3, "on the sprite's plane: {}", ev.data["point"]);
    // Where both are drawn, the higher layer; the coin's turned box reaches 50 above its middle.
    assert_eq!(tap(&mut w, &mut s, [640.0 + 40.0, 360.0]).unwrap().name.as_deref(), Some("coin"));
    assert_eq!(tap(&mut w, &mut s, [640.0 + 40.0, 360.0 - 45.0]).unwrap().name.as_deref(), Some("coin"));
    // Beside the sprites, the mesh behind them; hidden sprites take nothing.
    assert_eq!(tap(&mut w, &mut s, [640.0 - 150.0, 360.0]).unwrap().name.as_deref(), Some("wall"));
    let card = id(&w, "card");
    w.set_json(card, "Sprite", json!({"size": [100, 60], "visible": false})).unwrap();
    assert_eq!(tap(&mut w, &mut s, [640.0 - 25.0, 360.0]).unwrap().name.as_deref(), Some("wall"));
}

/// A `SpriteAnimation` shows each frame for its share of a second, loops, or stops on the last
/// frame and says so.
#[test]
fn sprite_animations_step_through_their_frames() {
    let (mut w, mut s) = new_world();
    let frames = json!([[0, 0, 16, 16], [16, 0, 16, 16], [32, 0, 16, 16]]);
    let e = spawn(
        &mut w,
        "coin",
        json!({"Sprite": {"texture": "coin.png"}, "SpriteAnimation": {"frames": frames, "fps": 20}}),
    );
    let x = |w: &World| w.get::<velay_core::Sprite>(e).unwrap().rect[0];
    // 60 ticks a second at 20 frames a second: three ticks a frame.
    let mut seen = Vec::new();
    for _ in 0..12 {
        tick(&mut w, &mut s, vec![], &[]);
        seen.push(x(&w));
    }
    assert_eq!(seen, [0.0, 0.0, 0.0, 16.0, 16.0, 16.0, 32.0, 32.0, 32.0, 0.0, 0.0, 0.0]);

    w.set_json(e, "SpriteAnimation", json!({"frames": frames, "fps": 20, "looping": false})).unwrap();
    // Each of the three frames gets its three ticks; the end comes on the tick after.
    let mut ended = Vec::new();
    for t in 1..=30 {
        if tick(&mut w, &mut s, vec![], &[]).iter().any(|e| e.kind == "sprite_animation_end") {
            ended.push(t);
        }
        if t == 9 {
            assert_eq!(x(&w), 32.0, "the last frame is still showing on its third tick");
        }
    }
    assert_eq!((x(&w), ended), (32.0, vec![10]), "it holds the last frame and ends once");
    assert!(!w.get::<velay_sim::SpriteAnimation>(e).unwrap().playing);
}

#[test]
fn a_rotated_cube_reports_the_face_in_its_own_axes_and_xr_rays_pick() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {}}));
    // Yaw +90 degrees turns local +x to world -z, so the cube's -x face now faces the camera.
    spawn(&mut w, "cube", json!({"Transform": {"rotation": [0, 90, 0]}, "MeshRenderer": {"mesh": {"shape": "cube"}}}));
    let ev = tap_at(&mut w, &mut s, [640.0, 360.0]);
    assert_eq!(ev.last().unwrap().data["face"], "-x");

    // An XR aim ray from the side, straight at the cube's world -x side (its own -z after yaw).
    let ray = PointerRay { origin: [-3.0, 0.0, 0.0], dir: [1.0, 0.0, 0.0] };
    let aim = |phase| Pointer { id: 1, kind: PointerKind::XrAim, phase, ray: Some(ray), ..Default::default() };
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up)], &[]));
    let tap = ev.iter().find(|e| e.kind == "tap").expect("the aim ray taps");
    assert_eq!(tap.data["face"], "-z");
}

#[test]
fn nearer_entities_win_and_transparent_overlays_dont_block() {
    let (mut w, mut s) = new_world();
    cube_scene(&mut w);
    spawn(
        &mut w,
        "front",
        json!({"Transform": {"translation": [0, 0, 2]}, "MeshRenderer": {"mesh": {"shape": "sphere", "radius": 0.3}}}),
    );
    // A full-screen fade panel at alpha 0 (common in cutscenes) must not swallow taps.
    spawn(&mut w, "fade", json!({"UiPanel": {"size": [0, 0], "color": [0, 0, 0, 0]}}));
    let ev = tap_at(&mut w, &mut s, [640.0, 360.0]);
    assert_eq!(ev.last().unwrap().name.as_deref(), Some("front"));
    let ev = tap_at(&mut w, &mut s, [640.0, 200.0]);
    assert_eq!(ev.last().unwrap().name.as_deref(), Some("cube"));
}

fn menu(w: &mut World) {
    for (i, name) in ["play", "levels", "settings"].iter().enumerate() {
        spawn(
            w,
            name,
            json!({
                "UiPanel": {"anchor": "top", "offset": [0, 100 + 80 * i], "size": [300, 60], "color": [0.2, 0.2, 0.2, 1]},
                "UiButton": {"action": name},
                "UiText": {"text": name, "font_size": 24}
            }),
        );
    }
}

#[test]
fn buttons_click_by_pointer_and_by_pad() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    // The "levels" button spans y 180..240 at the top centre (unit = 1 at 720 px).
    let ev = tap_at(&mut w, &mut s, [640.0, 210.0]);
    let click = ev.iter().find(|e| e.kind == "ui_click").expect("a click");
    assert_eq!(click.name.as_deref(), Some("levels"));
    assert_eq!(click.data["action"], "levels");
    assert_eq!(click.data["via"], "pointer");

    // Pressing shows as pressed; dragging off before release cancels the click.
    tick(&mut w, &mut s, vec![Pointer::at(0, PointerKind::Mouse, PointerPhase::Down, [640.0, 130.0])], &[]);
    assert!(w.get::<UiButton>(id(&w, "play")).unwrap().pressed);
    let ev = tick(&mut w, &mut s, vec![Pointer::at(0, PointerKind::Mouse, PointerPhase::Up, [640.0, 600.0])], &[]);
    assert!(!kinds(&ev).contains(&"ui_click"));
    assert!(!w.get::<UiButton>(id(&w, "play")).unwrap().pressed);

    // Pad: the first ui_down focuses the top button, the next moves down, confirm clicks it.
    let ev = tick(&mut w, &mut s, vec![], &["ui_down"]);
    assert_eq!(ev.iter().find(|e| e.kind == "ui_focus").unwrap().name.as_deref(), Some("play"));
    tick(&mut w, &mut s, vec![], &["ui_down"]); // still held: no repeat
    tick(&mut w, &mut s, vec![], &[]);
    tick(&mut w, &mut s, vec![], &["ui_down"]);
    assert!(w.get::<UiButton>(id(&w, "levels")).unwrap().focused);
    assert!(!w.get::<UiButton>(id(&w, "play")).unwrap().focused);
    let ev = tick(&mut w, &mut s, vec![], &["ui_confirm"]);
    let click = ev.iter().find(|e| e.kind == "ui_click").unwrap();
    assert_eq!((click.name.as_deref(), click.data["via"].as_str()), (Some("levels"), Some("pad")));
}

#[test]
fn a_screen_readers_choice_clicks_the_button_once() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    let play = id(&w, "play");
    let mut b = w.get::<UiButton>(play).unwrap();
    b.choices = vec![velay_core::UiChoice { label: "Play the last level".into(), action: "play:last".into() }];
    b.chosen = "play:last".into();
    w.insert(play, b.clone());
    let ev = tick(&mut w, &mut s, vec![], &[]);
    let clicks: Vec<_> = ev.iter().filter(|e| e.kind == "ui_click").collect();
    assert_eq!(clicks.len(), 1);
    assert_eq!(
        (clicks[0].data["action"].as_str(), clicks[0].data["via"].as_str()),
        (Some("play:last"), Some("reader"))
    );
    assert!(!kinds(&tick(&mut w, &mut s, vec![], &[])).contains(&"ui_click"), "taken once");
    // One it doesn't offer (the screen changed while the reader's menu was open) does nothing.
    b.chosen = "gone".into();
    w.insert(play, b);
    assert!(!kinds(&tick(&mut w, &mut s, vec![], &[])).contains(&"ui_click"));
}

/// The level select: 500 tiles, 10 per row, in a scrolling viewport.
fn level_grid(w: &mut World) {
    let grid = spawn(
        w,
        "grid",
        json!({"UiPanel": {"anchor": "top_left", "offset": [40, 40], "size": [700, 600], "color": [0, 0, 0, 0.5]}, "UiScroll": {}}),
    );
    for i in 0..500 {
        let (row, col) = (i / 10, i % 10);
        spawn(
            w,
            &format!("level{i}"),
            json!({
                "UiPanel": {"anchor": "top_left", "offset": [10 + col * 68, 10 + row * 68], "size": [60, 60], "color": [0.3, 0.3, 0.4, 1]},
                "UiButton": {"action": format!("level:{i}")},
                "UiText": {"text": (i + 1).to_string(), "font_size": 20},
                "Parent": {"entity": grid}
            }),
        );
    }
}

fn offset(w: &World) -> [f32; 2] {
    w.get::<UiScroll>(id(w, "grid")).unwrap().offset
}

#[test]
fn the_level_grid_scrolls_by_drag_wheel_and_focus() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    // Drag up 200 px: once past the slop the content follows the finger the whole way, 200 units
    // (unit = 1 at 720 px).
    let at = |phase, y| vec![Pointer::at(0, PointerKind::Touch, phase, [300.0, y])];
    tick(&mut w, &mut s, at(PointerPhase::Down, 500.0), &[]);
    tick(&mut w, &mut s, at(PointerPhase::Held, 400.0), &[]);
    tick(&mut w, &mut s, at(PointerPhase::Held, 300.0), &[]);
    let ev = tick(&mut w, &mut s, at(PointerPhase::Up, 300.0), &[]);
    assert!((offset(&w)[1] - 200.0).abs() < 1e-3, "follows the finger: {:?}", offset(&w));
    assert!(!kinds(&ev).contains(&"ui_click"), "a drag is not a click");

    // The wheel scrolls; scrolling never passes the end of the content.
    let mut wheel = Pointer::at(0, PointerKind::Mouse, PointerPhase::Hover, [300.0, 300.0]);
    wheel.scroll = [0.0, 100_000.0];
    tick(&mut w, &mut s, vec![wheel], &[]);
    let max = 50.0 * 68.0 + 10.0 - 600.0 - 8.0; // 50 rows, last tile ends 8 short of the pitch
    assert!((offset(&w)[1] - max).abs() < 1e-3, "{:?} vs {max}", offset(&w));

    // A tap on a visible tile clicks it; the tile under the viewport's edge does not.
    let o = offset(&w)[1];
    // y = 320 lands 12 units into a tile (y = 300 would fall in the gap between rows).
    let row = ((320.0 - 40.0 + o - 10.0) / 68.0).floor() as usize;
    let ev = tap_at(&mut w, &mut s, [40.0 + 10.0 + 30.0, 320.0]);
    let click = ev.iter().find(|e| e.kind == "ui_click").expect("tile click");
    assert_eq!(click.data["action"], format!("level:{}", row * 10));

    // Back to the top, then walk focus down with the pad: the viewport follows.
    let mut wheel = Pointer::at(0, PointerKind::Mouse, PointerPhase::Hover, [300.0, 300.0]);
    wheel.scroll = [0.0, -100_000.0];
    tick(&mut w, &mut s, vec![wheel], &[]);
    assert_eq!(offset(&w)[1], 0.0);
    for _ in 0..20 {
        tick(&mut w, &mut s, vec![], &["ui_down"]);
        tick(&mut w, &mut s, vec![], &[]);
    }
    let focused = w.view::<UiButton>().iter().find(|(_, b)| b.focused).map(|(e, _)| e).unwrap();
    assert_eq!(w.name(focused), Some("level190"), "20 presses: the first focuses tile 0, then 19 rows down");
    // Row 19 ends at 10 + 19 * 68 + 60 = 1362 units; the viewport (600 tall) must show it.
    assert!((offset(&w)[1] - (1362.0 - 600.0)).abs() < 1e-3, "{:?}", offset(&w));
    tick(&mut w, &mut s, vec![], &["ui_right"]);
    assert!(w.get::<UiButton>(id(&w, "level191")).unwrap().focused);
}

#[test]
fn pointers_are_deterministic() {
    let run = || {
        let (mut w, mut s) = new_world();
        cube_scene(&mut w);
        menu(&mut w);
        let mut log = Vec::new();
        for i in 0..30 {
            let pos = [100.0 + i as f32 * 37.0, 80.0 + i as f32 * 21.0];
            log.extend(tap_at(&mut w, &mut s, pos));
            log.extend(tick(&mut w, &mut s, vec![], &[["ui_down", "ui_confirm"][i % 2]]));
        }
        (w.hash(), serde_json::to_string(&log).unwrap())
    };
    assert_eq!(run(), run());
}

/// A menu standing in the world (an XR panel): 1 x 0.5 m at z = 0, facing the camera at z = 5,
/// with one button filling its left half.
fn world_panel(w: &mut World) -> EntityId {
    let panel = spawn(
        w,
        "menu",
        json!({"Transform": {"translation": [0, 0, 0]}, "UiWorld": {"size": [1.0, 0.5], "pixels_per_metre": 1000}}),
    );
    spawn(
        w,
        "start",
        json!({"UiPanel": {"anchor": "left", "size": [640, 720], "color": [0.2, 0.4, 0.8, 1]},
               "UiButton": {"action": "start"}, "Parent": {"entity": panel}}),
    );
    panel
}

/// A thumbstick scrolls a world panel's list by UI units, so a panel drawn at more pixels a unit
/// doesn't scroll slower.
#[test]
fn an_aim_rays_scroll_moves_a_world_panels_list_by_ui_units() {
    for pixels_per_metre in [1000.0, 3000.0] {
        let (mut w, mut s) = new_world();
        spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}));
        let panel = spawn(
            &mut w,
            "menu",
            json!({"Transform": {"translation": [0, 0, 0]},
                   "UiWorld": {"size": [1.0, 0.5], "pixels_per_metre": pixels_per_metre}}),
        );
        let list = spawn(
            &mut w,
            "list",
            json!({"UiPanel": {"anchor": "center", "size": [4000, 4000], "color": [0, 0, 0, 0.5]}, "UiScroll": {},
                   "Parent": {"entity": panel}}),
        );
        for i in 0..100 {
            spawn(
                &mut w,
                &format!("row{i}"),
                json!({"UiPanel": {"anchor": "top_left", "offset": [0, i * 100], "size": [400, 90], "color": [1, 1, 1, 1]},
                       "Parent": {"entity": list}}),
            );
        }
        let ray = PointerRay { origin: [0.0, 0.0, 3.0], dir: [0.0, 0.0, -1.0] };
        let aim = Pointer {
            id: 11,
            kind: PointerKind::XrAim,
            phase: PointerPhase::Hover,
            ray: Some(ray),
            scroll: [0.0, 30.0],
            ..Default::default()
        };
        tick(&mut w, &mut s, vec![aim], &[]);
        let moved = w.get::<UiScroll>(id(&w, "list")).unwrap().offset[1];
        assert!((moved - 30.0).abs() < 1e-3, "{pixels_per_metre} px/m: scrolled {moved}, not 30 units");
    }
}

#[test]
fn world_space_panels_take_aim_rays_and_taps() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}));
    world_panel(&mut w);
    // An aim ray at the panel's left half presses the button.
    let ray = |x: f32| PointerRay { origin: [x, 0.0, 3.0], dir: [0.0, 0.0, -1.0] };
    let aim = |phase, x| Pointer { id: 11, kind: PointerKind::XrAim, phase, ray: Some(ray(x)), ..Default::default() };
    tick(&mut w, &mut s, vec![aim(PointerPhase::Down, -0.25)], &[]);
    assert!(w.get::<UiButton>(id(&w, "start")).unwrap().pressed);
    let ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Up, -0.25)], &[]);
    let click = ev.iter().find(|e| e.kind == "ui_click").expect("the aim ray clicks the panel's button");
    assert_eq!(click.data["action"], "start");
    let tap = ev.iter().find(|e| e.kind == "tap").unwrap();
    assert_eq!(tap.data["panel"], json!(id(&w, "menu")));
    // The right half has no button: a tap lands on the panel itself, with no click.
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down, 0.25)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up, 0.25)], &[]));
    assert!(!kinds(&ev).contains(&"ui_click"));
    // A screen tap through the camera works too (40 px left of centre is about 0.26 m: on the button).
    let ev = tap_at(&mut w, &mut s, [600.0, 360.0]);
    assert!(kinds(&ev).contains(&"ui_click"), "{:?}", kinds(&ev));
    // From behind, the panel can't be pressed.
    let back = PointerRay { origin: [-0.25, 0.0, -3.0], dir: [0.0, 0.0, 1.0] };
    let behind = |phase| Pointer { id: 12, kind: PointerKind::XrAim, phase, ray: Some(back), ..Default::default() };
    let mut ev = tick(&mut w, &mut s, vec![behind(PointerPhase::Down)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![behind(PointerPhase::Up)], &[]));
    assert!(!kinds(&ev).contains(&"ui_click"));
    // A cube in front of the panel takes the ray instead.
    spawn(
        &mut w,
        "blocker",
        json!({"Transform": {"translation": [-0.25, 0, 1]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [0.3, 0.3, 0.3]}}}),
    );
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down, -0.25)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up, -0.25)], &[]));
    assert_eq!(ev.iter().find(|e| e.kind == "tap").unwrap().name.as_deref(), Some("blocker"));
    // Marked `NoPick` (a hand's beam, a cursor), it's drawn but the ray passes through it.
    let blocker = id(&w, "blocker");
    w.insert(blocker, velay_core::NoPick {});
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down, -0.25)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up, -0.25)], &[]));
    assert_eq!(ev.iter().find(|e| e.kind == "ui_click").map(|e| e.data["action"].clone()), Some(json!("start")));
    assert!(
        velay_sim::raycast(&w, velay_sim::Ray::new(glam::Vec3::new(-0.25, 0.0, 3.0), glam::Vec3::NEG_Z), 10.0)
            .is_none()
    );
    // A world panel in front, marked `NoPick` (a label by a controller): the press goes through it too.
    let label = spawn(
        &mut w,
        "label",
        json!({"Transform": {"translation": [-0.25, 0, 2]}, "UiWorld": {"size": [0.2, 0.1], "pixels_per_metre": 1000}}),
    );
    spawn(
        &mut w,
        "label_fill",
        json!({"UiPanel": {"size": [0, 0], "color": [0, 0, 0, 1]}, "Parent": {"entity": label}}),
    );
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down, -0.25)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up, -0.25)], &[]));
    assert!(!ev.iter().any(|e| e.kind == "ui_click"), "an ordinary panel in front takes the press");
    w.insert(label, velay_core::NoPick {});
    let mut ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Down, -0.25)], &[]);
    ev.extend(tick(&mut w, &mut s, vec![aim(PointerPhase::Up, -0.25)], &[]));
    assert_eq!(ev.iter().find(|e| e.kind == "ui_click").map(|e| e.data["action"].clone()), Some(json!("start")));
    // Screen UI doesn't include the panel's elements.
    let layout = velay_sim::ui_layout(&mut w, SCREEN);
    assert!(layout.get(id(&w, "start")).is_none());
}

#[test]
fn a_world_panel_laid_out_again_is_hit_where_it_now_is() {
    let (mut w, mut s) = new_world();
    world_panel(&mut w);
    let ray = |x: f32| PointerRay { origin: [x, 0.0, 3.0], dir: [0.0, 0.0, -1.0] };
    let hover = |x| Pointer {
        id: 11,
        kind: PointerKind::XrAim,
        phase: PointerPhase::Hover,
        ray: Some(ray(x)),
        ..Default::default()
    };
    let over_start = |w: &mut World, s: &mut Schedule, x| {
        tick(w, s, vec![hover(x)], &[]);
        w.get::<UiButton>(id(w, "start")).unwrap().hovered
    };
    // A ray resting on the button, tick after tick: the panel's layout is kept between them.
    for _ in 0..3 {
        assert!(over_start(&mut w, &mut s, -0.25));
    }
    assert!(!over_start(&mut w, &mut s, 0.25));
    // The button moves to the right half: the next tick finds it there, not where it was.
    let start = id(&w, "start");
    w.set_json(start, "UiPanel", json!({"anchor": "right", "size": [640, 720], "color": [0.2, 0.4, 0.8, 1]})).unwrap();
    assert!(!over_start(&mut w, &mut s, -0.25), "the left half is empty now");
    assert!(over_start(&mut w, &mut s, 0.25), "the button is on the right");
}

#[test]
fn a_panel_layer_lets_the_press_through_to_its_panel() {
    let (mut w, mut s) = new_world();
    let panel = world_panel(&mut w);
    // A highlight layer over the whole menu, as a game puts one over a board (a millimetre in
    // front, so it would be what a ray meets first if it took rays).
    let layer = spawn(
        &mut w,
        "highlight",
        json!({"Transform": {"translation": [0, 0, 0.001]}, "UiWorld": {"size": [1.0, 0.5], "pixels_per_metre": 500, "blend": "multiply"},
               "Parent": {"entity": panel}}),
    );
    spawn(
        &mut w,
        "wash",
        json!({"UiPanel": {"size": [0, 0], "color": [0.8, 0.9, 1.0, 1]}, "Parent": {"entity": layer}}),
    );
    let ray = PointerRay { origin: [-0.25, 0.0, 3.0], dir: [0.0, 0.0, -1.0] };
    let aim = |phase| Pointer { id: 11, kind: PointerKind::XrAim, phase, ray: Some(ray), ..Default::default() };
    tick(&mut w, &mut s, vec![aim(PointerPhase::Down)], &[]);
    let ev = tick(&mut w, &mut s, vec![aim(PointerPhase::Up)], &[]);
    assert_eq!(ev.iter().find(|e| e.kind == "ui_click").map(|e| e.data["action"].clone()), Some(json!("start")));
}

#[test]
fn an_xr_press_that_rocks_while_the_trigger_is_pulled_still_clicks() {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}));
    world_panel(&mut w);
    // From 3 m in front, aimed at the button's middle and turned `deg` about the vertical.
    let aim = |phase, deg: f32| {
        let dir = glam::Quat::from_rotation_y(deg.to_radians())
            * (glam::Vec3::new(-0.25, 0.0, 0.0) - glam::Vec3::new(0.0, 0.0, 3.0)).normalize();
        let ray = PointerRay { origin: [0.0, 0.0, 3.0], dir: dir.to_array() };
        Pointer { id: 11, kind: PointerKind::XrAim, phase, ray: Some(ray), ..Default::default() }
    };
    let press = |w: &mut World, s: &mut Schedule, moves: &[f32]| {
        let mut ev = tick(w, s, vec![aim(PointerPhase::Down, 0.0)], &[]);
        for &d in moves {
            ev.extend(tick(w, s, vec![aim(PointerPhase::Held, d)], &[]));
        }
        ev.extend(tick(w, s, vec![aim(PointerPhase::Up, *moves.last().unwrap_or(&0.0))], &[]));
        ev.iter().filter(|e| e.kind == "ui_click").count()
    };
    // Within the slop the press stays pinned where it began: 1° is 5 cm here, far past 8 pixels.
    assert_eq!(press(&mut w, &mut s, &[0.5, 1.0]), 1);
    // Past it, let go still over the button: a click, as a mouse gives.
    assert_eq!(press(&mut w, &mut s, &[1.0, 3.0]), 1);
    // Let go off the button (its right edge is 0.25 m away, about 4.8°): none.
    assert_eq!(press(&mut w, &mut s, &[3.0, -8.0]), 0);
}

/// A slider: a press on its track sets the value where it lands, and dragging moves it.
#[test]
fn a_slider_follows_the_pointer_along_its_track() {
    use velay_core::{Pointer, PointerKind, PointerPhase, UiAnchor, UiPanel, UiSlider};
    let mut w = velay_core::World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(velay_core::Time::default());
    let mut sched = velay_sim::schedule();
    let track = w.spawn();
    w.insert(
        track,
        UiPanel {
            anchor: UiAnchor::TopLeft,
            offset: [100.0, 100.0],
            size: [200.0, 20.0],
            color: [1.0; 4],
            ..Default::default()
        },
    );
    w.insert(track, UiSlider { value: 0.0, action: "volume".into() });
    let at = |x: f32, phase| velay_core::Input {
        screen: [1280.0, 720.0],
        pointers: vec![Pointer { id: 0, kind: PointerKind::Mouse, phase, pos: [x, 110.0], ..Default::default() }],
        ..Default::default()
    };
    w.insert_resource(at(150.0, PointerPhase::Down));
    sched.step(&mut w);
    assert!((w.get::<UiSlider>(track).unwrap().value - 0.25).abs() < 0.01, "pressed a quarter of the way along");
    let slid = velay_sim::drain_events(&mut w).into_iter().find(|e| e.kind == "ui_slide").expect("ui_slide");
    assert_eq!(slid.data["action"], "volume");
    w.insert_resource(at(260.0, PointerPhase::Held));
    sched.step(&mut w);
    assert!((w.get::<UiSlider>(track).unwrap().value - 0.8).abs() < 0.01, "dragged along");
    w.insert_resource(at(400.0, PointerPhase::Held));
    sched.step(&mut w);
    assert_eq!(w.get::<UiSlider>(track).unwrap().value, 1.0, "past the end stays at the end");
}

fn focused(w: &World) -> Option<String> {
    w.view::<UiButton>().iter().find(|(_, b)| b.focused).and_then(|(e, _)| w.name(e).map(String::from))
}

/// A dialog over the menu: a panel with two buttons, `yes` above `no`.
fn dialog(w: &mut World, scoped: bool) -> EntityId {
    let mut panel = json!({"UiPanel": {"anchor": "center", "size": [400, 300], "color": [0.1, 0.1, 0.1, 1], "z": 10}});
    if scoped {
        panel["UiFocusScope"] = json!({});
    }
    let d = spawn(w, "dialog", panel);
    for (i, name) in ["yes", "no"].iter().enumerate() {
        spawn(
            w,
            name,
            json!({
                "UiPanel": {"anchor": "top", "offset": [0, 40 + 80 * i], "size": [200, 60], "color": [0.3, 0.3, 0.3, 1]},
                "UiButton": {"action": name},
                "Parent": {"entity": d}
            }),
        );
    }
    d
}

#[test]
fn a_requested_button_takes_focus_on_the_next_tick() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    let wanted = id(&w, "levels");
    velay_sim::request_focus(&mut w, wanted);
    assert_eq!(focused(&w), None, "not before a tick");
    // No input at all: the request alone is enough.
    let ev = tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("levels"));
    assert_eq!(ev.iter().find(|e| e.kind == "ui_focus").unwrap().name.as_deref(), Some("levels"));
    // It is taken once: navigation moves on from there and nothing pulls focus back.
    tick(&mut w, &mut s, vec![], &["ui_down"]);
    assert_eq!(focused(&w).as_deref(), Some("settings"));
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("settings"));
}

#[test]
fn a_request_for_a_button_that_is_gone_hidden_or_disabled_is_ignored() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    let wanted = id(&w, "play");
    velay_sim::request_focus(&mut w, wanted);
    tick(&mut w, &mut s, vec![], &[]);

    let levels = id(&w, "levels");
    w.set_json(levels, "UiButton", json!({"action": "levels", "enabled": false})).unwrap();
    velay_sim::request_focus(&mut w, levels);
    let ev = tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("play"), "disabled");
    assert!(!kinds(&ev).contains(&"ui_focus"));

    let settings = id(&w, "settings");
    w.set_json(
        settings,
        "UiPanel",
        json!({"anchor": "top", "offset": [0, 260], "size": [300, 60], "color": [0.2, 0.2, 0.2, 1], "visible": false}),
    )
    .unwrap();
    velay_sim::request_focus(&mut w, settings);
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("play"), "hidden");

    w.despawn(settings);
    velay_sim::request_focus(&mut w, settings);
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("play"), "gone");

    // A confirm on the tick a request lands clicks nothing: the player pressed for what they saw.
    w.set_json(levels, "UiButton", json!({"action": "levels"})).unwrap();
    velay_sim::request_focus(&mut w, levels);
    let ev = tick(&mut w, &mut s, vec![], &["ui_confirm"]);
    assert_eq!(focused(&w).as_deref(), Some("levels"));
    assert!(!kinds(&ev).contains(&"ui_click"));
}

#[test]
fn a_focus_scope_keeps_navigation_inside_the_dialog() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    let wanted = id(&w, "levels");
    velay_sim::request_focus(&mut w, wanted);
    tick(&mut w, &mut s, vec![], &[]);

    // The dialog comes up over the focused menu: focus moves in with no input from the player.
    let d = dialog(&mut w, true);
    let ev = tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("yes"), "focus elsewhere moves in, to the first button");
    assert_eq!(ev.iter().find(|e| e.kind == "ui_focus").unwrap().name.as_deref(), Some("yes"));

    // Navigation stays among the dialog's buttons, whichever way it is pushed.
    for dir in ["ui_down", "ui_down", "ui_left", "ui_right", "ui_down"] {
        tick(&mut w, &mut s, vec![], &[dir]);
        tick(&mut w, &mut s, vec![], &[]);
        assert_eq!(focused(&w).as_deref(), Some("no"), "after {dir}");
    }
    tick(&mut w, &mut s, vec![], &["ui_up"]);
    tick(&mut w, &mut s, vec![], &[]);
    tick(&mut w, &mut s, vec![], &["ui_up"]);
    assert_eq!(focused(&w).as_deref(), Some("yes"), "up from the top stays at the top, not out to the menu");

    // A request for a button outside is pulled back in.
    let wanted = id(&w, "play");
    velay_sim::request_focus(&mut w, wanted);
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("yes"));

    // Pointers are unaffected: the menu behind still clicks where the dialog doesn't cover it.
    let ev = tap_at(&mut w, &mut s, [640.0, 130.0]);
    assert_eq!(ev.iter().find(|e| e.kind == "ui_click").unwrap().name.as_deref(), Some("play"));

    // Hidden, the scope lets go: navigation reaches the menu again.
    w.set_json(d, "UiPanel", json!({"anchor": "center", "size": [400, 300], "visible": false})).unwrap();
    tick(&mut w, &mut s, vec![], &[]);
    tick(&mut w, &mut s, vec![], &["ui_down"]);
    assert!(["play", "levels", "settings"].contains(&focused(&w).unwrap().as_str()), "{:?}", focused(&w));
}

#[test]
fn the_topmost_scope_wins_and_one_without_buttons_holds_no_focus() {
    let (mut w, mut s) = new_world();
    menu(&mut w);
    dialog(&mut w, true);
    let wanted = id(&w, "no");
    velay_sim::request_focus(&mut w, wanted);
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("no"), "a request inside the scope is honoured");

    // A second dialog on top, with one button.
    let top = spawn(
        &mut w,
        "alert",
        json!({"UiPanel": {"anchor": "center", "size": [300, 200], "color": [0, 0, 0, 1], "z": 20}, "UiFocusScope": {}}),
    );
    spawn(
        &mut w,
        "ok",
        json!({"UiPanel": {"anchor": "center", "size": [100, 50], "color": [1, 1, 1, 1]}, "UiButton": {"action": "ok"}, "Parent": {"entity": top}}),
    );
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w).as_deref(), Some("ok"));
    tick(&mut w, &mut s, vec![], &["ui_up"]);
    assert_eq!(focused(&w).as_deref(), Some("ok"), "nowhere else to go");

    // A scope with nothing to focus (a toast) leaves nothing focused, so confirm clicks nothing.
    let ok = id(&w, "ok");
    w.despawn(ok);
    let wanted = id(&w, "yes");
    velay_sim::request_focus(&mut w, wanted);
    let ev = tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(focused(&w), None);
    assert!(!kinds(&ev).contains(&"ui_focus"));
    tick(&mut w, &mut s, vec![], &[]);
    let ev = tick(&mut w, &mut s, vec![], &["ui_confirm"]);
    assert!(!kinds(&ev).contains(&"ui_click"));
}

#[test]
fn a_focused_slider_steps_with_left_and_right() {
    use velay_core::UiSlider;
    let (mut w, mut s) = new_world();
    menu(&mut w);
    // A settings row (a focusable button) with the slider's track inside it, below the menu.
    let row = spawn(
        &mut w,
        "volume_row",
        json!({"UiPanel": {"anchor": "top", "offset": [0, 340], "size": [300, 60], "color": [0.2, 0.2, 0.2, 1]}, "UiButton": {"action": ""}}),
    );
    let track = spawn(
        &mut w,
        "track",
        json!({
            "UiPanel": {"anchor": "right", "size": [150, 20], "color": [1, 1, 1, 1]},
            "UiSlider": {"value": 0.5, "action": "volume"},
            "Parent": {"entity": row}
        }),
    );
    let value = |w: &World| w.get::<UiSlider>(track).unwrap().value;
    velay_sim::request_focus(&mut w, row);
    tick(&mut w, &mut s, vec![], &[]);

    let ev = tick(&mut w, &mut s, vec![], &["ui_right"]);
    assert!((value(&w) - 0.6).abs() < 1e-5, "{}", value(&w));
    let slid = ev.iter().find(|e| e.kind == "ui_slide").expect("ui_slide, as a drag sends");
    assert_eq!((slid.name.as_deref(), &slid.data["action"]), (Some("track"), &json!("volume")));
    assert!((slid.data["value"].as_f64().unwrap() - 0.6).abs() < 1e-5);
    assert_eq!(focused(&w).as_deref(), Some("volume_row"), "focus stays on the row");

    // Held: no repeat. Pressed again, left: back down, and on to the end, where it stops quietly.
    tick(&mut w, &mut s, vec![], &["ui_right"]);
    assert!((value(&w) - 0.6).abs() < 1e-5);
    for _ in 0..8 {
        tick(&mut w, &mut s, vec![], &[]);
        tick(&mut w, &mut s, vec![], &["ui_left"]);
    }
    assert_eq!(value(&w), 0.0);
    tick(&mut w, &mut s, vec![], &[]);
    let ev = tick(&mut w, &mut s, vec![], &["ui_left"]);
    assert!(!kinds(&ev).contains(&"ui_slide"), "nothing changed at the end");

    // Up and down still move focus off the row; there left and right navigate as ever.
    tick(&mut w, &mut s, vec![], &[]);
    tick(&mut w, &mut s, vec![], &["ui_up"]);
    assert_eq!(focused(&w).as_deref(), Some("settings"));

    // A button that is itself the slider steps too.
    w.set_json(track, "UiButton", json!({"action": "volume:slide"})).unwrap();
    velay_sim::request_focus(&mut w, track);
    tick(&mut w, &mut s, vec![], &[]);
    tick(&mut w, &mut s, vec![], &["ui_right"]);
    assert!((value(&w) - 0.1).abs() < 1e-5);
}

#[test]
fn a_trackpads_pan_scrolls_a_viewport_as_the_wheel_does() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    let mut pan = Pointer::at(0, PointerKind::Mouse, PointerPhase::Hover, [300.0, 300.0]);
    pan.pan = [0.0, 120.0];
    tick(&mut w, &mut s, vec![pan], &[]);
    assert_eq!(offset(&w), [0.0, 120.0]);
}

/// A finger on the level grid at these heights, a tick each; the last lets go.
fn swipe(w: &mut World, s: &mut Schedule, ys: &[f32]) -> Vec<Event> {
    let mut ev = Vec::new();
    for (i, y) in ys.iter().enumerate() {
        let phase = match i {
            0 => PointerPhase::Down,
            _ if i + 1 == ys.len() => PointerPhase::Up,
            _ => PointerPhase::Held,
        };
        ev.extend(tick(w, s, vec![Pointer::at(0, PointerKind::Touch, phase, [80.0, *y])], &[]));
    }
    ev
}

/// A flicked list glides on after the finger, slowing evenly to a stop; one let go at rest stays.
#[test]
fn a_flick_leaves_a_list_gliding_to_a_stop() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    swipe(&mut w, &mut s, &[500.0, 480.0, 460.0, 440.0, 420.0, 420.0]);
    let mut last = offset(&w)[1];
    assert!((last - 80.0).abs() < 1e-3, "the finger's own way: {last}");
    let (mut step, mut ticks) = (f32::MAX, 0);
    loop {
        tick(&mut w, &mut s, vec![], &[]);
        let o = offset(&w)[1];
        if o == last {
            break;
        }
        assert!(o > last && o - last < step, "each step onward and shorter: {} after {step}", o - last);
        (step, last, ticks) = (o - last, o, ticks + 1);
    }
    assert!(last > 300.0 && (60..300).contains(&ticks), "glided to {last} in {ticks} ticks");

    // The finger rests before it lifts: nothing glides.
    swipe(&mut w, &mut s, &[500.0, 460.0, 420.0, 420.0, 420.0, 420.0, 420.0, 420.0, 420.0, 420.0]);
    let o = offset(&w)[1];
    tick(&mut w, &mut s, vec![], &[]);
    assert_eq!(offset(&w)[1], o);
}

/// A touch on a gliding list stops it and presses nothing; the next touch presses.
#[test]
fn a_touch_catches_a_gliding_list() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    swipe(&mut w, &mut s, &[500.0, 470.0, 440.0, 410.0, 380.0]);
    for _ in 0..10 {
        tick(&mut w, &mut s, vec![], &[]);
    }
    let ev = tap_at(&mut w, &mut s, [80.0, 320.0]);
    let o = offset(&w)[1];
    assert!(!kinds(&ev).contains(&"ui_click") && !kinds(&ev).contains(&"tap"), "caught, not pressed");
    for _ in 0..5 {
        tick(&mut w, &mut s, vec![], &[]);
    }
    assert_eq!(offset(&w)[1], o, "and it stays");
    // On the middle of a tile, wherever the list stopped.
    let y = 40.0 + 10.0 + 30.0 + ((o + 200.0) / 68.0).ceil() * 68.0 - o;
    assert!(kinds(&tap_at(&mut w, &mut s, [80.0, y])).contains(&"ui_click"));
}

/// Pulled or flicked past an end, a list stretches less than the finger moves and comes back to
/// the end exactly.
#[test]
fn a_list_stretches_past_its_ends_and_springs_back() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    let pull = |phase, y| vec![Pointer::at(0, PointerKind::Touch, phase, [80.0, y])];
    tick(&mut w, &mut s, pull(PointerPhase::Down, 200.0), &[]);
    for i in 1..=20 {
        tick(&mut w, &mut s, pull(PointerPhase::Held, 200.0 + i as f32 * 10.0), &[]);
    }
    let o = offset(&w)[1];
    assert!((-110.0..-60.0).contains(&o), "200 px pulled it {o}");
    // A cancelled touch lets go of it too.
    for _ in 0..90 {
        tick(&mut w, &mut s, vec![], &[]);
        assert!(offset(&w)[1] <= 0.0, "no overshoot");
    }
    assert_eq!(offset(&w)[1], 0.0);
    swipe(&mut w, &mut s, &[200.0, 260.0, 320.0, 380.0, 440.0]);
    let mut least = 0.0f32;
    for _ in 0..120 {
        tick(&mut w, &mut s, vec![], &[]);
        least = least.min(offset(&w)[1]);
    }
    assert!(least < -60.0 && offset(&w)[1] == 0.0, "flung to {least}, back to {}", offset(&w)[1]);
}

#[test]
fn scrolling_a_gliding_list_some_other_way_ends_the_glide() {
    let (mut w, mut s) = new_world();
    level_grid(&mut w);
    swipe(&mut w, &mut s, &[500.0, 480.0, 460.0, 440.0, 420.0, 400.0]);
    let grid = id(&w, "grid");
    w.insert(grid, UiScroll { offset: [0.0, 50.0], ..Default::default() });
    for _ in 0..10 {
        tick(&mut w, &mut s, vec![], &[]);
    }
    assert_eq!(offset(&w)[1], 50.0);
}

/// A panel in the world with a long list, scrolled by an XR ray turning `step` radians a tick for
/// eight ticks and then let go (`leave`: by swinging off the panel first). The offset at release and
/// two seconds on.
fn throw_with_a_ray(step: f32, leave: bool) -> (f32, f32) {
    let (mut w, mut s) = new_world();
    spawn(&mut w, "camera", json!({"Transform": {"translation": [0, 0, 5]}, "Camera": {"fov_y_deg": 50}}));
    let panel =
        spawn(&mut w, "menu", json!({"Transform": {}, "UiWorld": {"size": [1.0, 1.0], "pixels_per_metre": 1000}}));
    let list = spawn(
        &mut w,
        "list",
        json!({"UiPanel": {"anchor": "center", "size": [4000, 700], "color": [0, 0, 0, 0.5]}, "UiScroll": {}, "Parent": {"entity": panel}}),
    );
    spawn(
        &mut w,
        "long",
        json!({"UiPanel": {"anchor": "top_left", "size": [400, 9000], "color": [1, 1, 1, 1]}, "Parent": {"entity": list}}),
    );
    let mut aim = |phase, angle: f32| {
        let ray = PointerRay { origin: [0.0, 0.0, 2.0], dir: [0.0, angle.sin(), -angle.cos()] };
        let p = Pointer { id: 11, kind: PointerKind::XrAim, phase, ray: Some(ray), ..Default::default() };
        tick(&mut w, &mut s, vec![p], &[]);
        w.get::<UiScroll>(list).unwrap().offset[1]
    };
    aim(PointerPhase::Down, -0.1);
    for i in 1..=8 {
        aim(PointerPhase::Held, -0.1 + step * i as f32);
    }
    let end = if leave { 1.0 } else { -0.1 + step * 8.0 };
    let released = aim(PointerPhase::Up, end);
    for _ in 0..120 {
        tick(&mut w, &mut s, vec![], &[]);
    }
    (released, w.get::<UiScroll>(list).unwrap().offset[1])
}

#[test]
fn an_xr_ray_throws_a_list_but_a_slow_release_leaves_it() {
    let (released, later) = throw_with_a_ray(0.02, false);
    assert!(later > released + 200.0, "glides on from {released}: {later}");
    // Past the ray's slop, but at a drift.
    let (released, later) = throw_with_a_ray(0.0008, false);
    assert_eq!(later, released, "a hand easing off isn't a flick");
    // Pulled past the top and let go off the panel: it comes back all the same.
    let (released, later) = throw_with_a_ray(-0.02, true);
    assert!(released < 0.0, "stretched: {released}");
    assert_eq!(later, 0.0);
}

/// A pencil's tip slides a few points in a tap: on a screen of two pixels to the point that is a tap
/// still, and past ten points it scrolls.
#[test]
fn a_tap_may_slide_a_few_points_on_a_dense_screen() {
    for (points, slide, taps) in [
        ([0, 0], 12.0, false),
        ([SCREEN[0] as u32 / 2, SCREEN[1] as u32 / 2], 12.0, true),
        ([SCREEN[0] as u32 / 2, SCREEN[1] as u32 / 2], 24.0, false),
    ] {
        let (mut w, mut s) = new_world();
        level_grid(&mut w);
        let mut ev = Vec::new();
        for (phase, y) in
            [(PointerPhase::Down, 80.0), (PointerPhase::Held, 80.0 + slide), (PointerPhase::Up, 80.0 + slide)]
        {
            let mut input = Input {
                screen: SCREEN,
                pointers: vec![Pointer::at(0, PointerKind::Touch, phase, [80.0, y])],
                ..Default::default()
            };
            input.host.screen_points = points;
            w.insert_resource(input);
            s.step(&mut w);
            let events = w.resource::<velay_sim::Events>().unwrap();
            let tick = w.resource::<Time>().unwrap().tick;
            ev.extend(events.events.iter().filter(|e| e.tick == tick).map(|e| e.kind.clone()));
        }
        assert_eq!(ev.iter().any(|k| k == "ui_click"), taps, "{points:?} {slide}: {ev:?}");
    }
}

/// What `DrawDistance` leaves out from where the player looks isn't in the way of a click, and a card that
/// turns to them is clicked on as they see it.
#[test]
fn a_click_lands_on_what_is_drawn() {
    let (mut w, _) = new_world();
    let block = |at: [f32; 3], size: f32, more: Value| {
        let mut c = json!({"Transform": {"translation": at},
            "MeshRenderer": {"mesh": {"shape": "cube", "size": [size, size, size]}}});
        c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        c
    };
    let hit = |w: &World, from: [f32; 3], dir: [f32; 3]| {
        velay_sim::raycast(w, velay_sim::Ray::new(from.into(), dir.into()), f32::MAX).and_then(|h| h.name)
    };
    spawn(&mut w, "house", block([0.0; 3], 2.0, json!({"DrawDistance": {"to": 40, "fade": 4}})));
    let afar = spawn(&mut w, "afar", json!({"Transform": {}, "DrawDistance": {"from": 40, "fade": 4}}));
    spawn(&mut w, "stand_in", block([0.0; 3], 2.2, json!({"Parent": {"entity": afar}})));
    let back = [0.0, 0.0, -1.0];
    assert_eq!(hit(&w, [0.0, 0.0, 10.0], back).as_deref(), Some("house"));
    assert_eq!(hit(&w, [0.0, 0.0, 37.0], back).as_deref(), Some("house"), "a quarter gone");
    assert_eq!(hit(&w, [0.0, 0.0, 39.0], back).as_deref(), Some("stand_in"));

    let card = json!({"Transform": {"translation": [20, 0, 0], "rotation": [90, 0, 0]}, "Billboard": {},
        "MeshRenderer": {"mesh": {"shape": "plane", "size": [2, 2]}}});
    spawn(&mut w, "card", card);
    assert_eq!(hit(&w, [30.0, 0.5, 0.8], [-1.0, 0.0, 0.0]).as_deref(), Some("card"), "from its side");
}
