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
    // Screen UI doesn't include the panel's elements.
    let layout = velay_sim::ui_layout(&mut w, SCREEN);
    assert!(layout.get(id(&w, "start")).is_none());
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
    w.insert(track, UiPanel { anchor: UiAnchor::TopLeft, offset: [100.0, 100.0], size: [200.0, 20.0], color: [1.0; 4], ..Default::default() });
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
