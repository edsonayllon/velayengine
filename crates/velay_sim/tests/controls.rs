//! Control remapping: actions follow the player's bindings, a press rebinds one and doesn't
//! leak into the game, changes are kept in the save, and the settings screen is made and works.

use serde_json::{Value, json};
use velay_core::{
    EntityId, Input, LocalSave, Pointer, PointerKind, PointerPhase, Schedule, Time, UiButton, UiPanel, UiText, World,
    XrHand,
};
use velay_sim::controls::{is_source, source_label, sources};
use velay_sim::{ControlAction, ControlDevice, ControlLabel, Controls, ControlsMenu, Event, drain_events};

const SCREEN: [f32; 2] = [1280.0, 720.0];

/// The game's view of each tick's input, taken by a system of its own.
#[derive(Default, Clone)]
struct Heard(Input);

fn game() -> (World, Schedule, EntityId) {
    game_with(json!({}))
}

fn game_with(controls: Value) -> (World, Schedule, EntityId) {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    let mut s = velay_sim::schedule();
    s.add("game", |w: &mut World| {
        let heard = w.resource::<Input>().cloned().unwrap();
        w.insert_resource(Heard(heard));
    });
    let e = w.spawn();
    w.set_json(e, "Controls", controls).unwrap();
    (w, s, e)
}

/// What a host sends for these keys and buttons: their own names, and the engine's actions.
fn device(down: &[&str]) -> Input {
    let mut i = Input { screen: SCREEN, ..Default::default() };
    let (mut x, mut y) = (0.0, 0.0);
    for d in down {
        i.held.insert(d.to_string());
        match *d {
            "key_space" | "pad_a" => _ = i.held.insert("jump".into()),
            "key_e" | "pad_x" => _ = i.held.insert("interact".into()),
            "key_enter" => _ = i.held.insert("ui_confirm".into()),
            "key_a" => x -= 1.0,
            "key_d" => x += 1.0,
            "key_w" => y += 1.0,
            _ => {}
        }
    }
    i.axes.insert("move_x".into(), x);
    i.axes.insert("move_y".into(), y);
    i
}

fn tick(w: &mut World, s: &mut Schedule, input: Input) -> (Input, Vec<Event>) {
    w.insert_resource(input);
    s.step(w);
    (w.resource::<Heard>().unwrap().0.clone(), drain_events(w))
}

fn press(w: &mut World, s: &mut Schedule, down: &[&str]) -> Input {
    tick(w, s, device(down)).0
}

fn edit(w: &mut World, e: EntityId, f: impl FnOnce(&mut Controls)) {
    let mut c = w.get::<Controls>(e).unwrap();
    f(&mut c);
    w.insert(e, c);
}

fn click(w: &mut World, s: &mut Schedule, at: [f32; 2]) -> Vec<Event> {
    let mut out = Vec::new();
    for phase in [PointerPhase::Down, PointerPhase::Up, PointerPhase::Hover] {
        let mut i = device(&[]);
        i.pointers.push(Pointer::at(0, PointerKind::Mouse, phase, at));
        out.extend(tick(w, s, i).1);
    }
    out
}

fn find<'a>(ev: &'a [Event], kind: &str) -> &'a Value {
    &ev.iter().find(|e| e.kind == kind).unwrap_or_else(|| panic!("no {kind} in {ev:?}")).data
}

#[test]
fn an_action_follows_its_new_key_and_leaves_the_old_one() {
    let (mut w, mut s, e) = game();
    assert!(press(&mut w, &mut s, &["key_space"]).held("jump"));
    edit(&mut w, e, |c| _ = c.bind("jump", 0, "key_f").unwrap());
    assert!(press(&mut w, &mut s, &["key_f"]).held("jump"));
    let old = press(&mut w, &mut s, &["key_space"]);
    assert!(!old.held("jump") && old.held("key_space"), "the key itself is still there");
    assert!(press(&mut w, &mut s, &["pad_a"]).held("jump"), "the pad's binding is its own");
}

#[test]
fn each_direction_is_bound_on_its_own_and_sticks_stay_analog() {
    let (mut w, mut s, e) = game();
    edit(&mut w, e, |c| {
        c.bind("move_x-", 0, "key_j").unwrap();
        c.bind("move_y+", 0, "pad_rt").unwrap();
    });
    assert_eq!(press(&mut w, &mut s, &["key_j"]).axis("move_x"), -1.0);
    assert_eq!(press(&mut w, &mut s, &["key_a"]).axis("move_x"), 0.0);
    assert_eq!(press(&mut w, &mut s, &["key_j", "key_d"]).axis("move_x"), 0.0);
    let mut i = device(&[]);
    i.axes.insert("pad_left_x".into(), 0.4);
    i.axes.insert("move_x".into(), 0.4);
    i.axes.insert("pad_rt".into(), 0.75);
    let (heard, _) = tick(&mut w, &mut s, i);
    assert_eq!((heard.axis("move_x"), heard.axis("move_y")), (0.4, 0.75));
}

/// The touch stick and jump zone, and a playtest that holds an action, name no key.
#[test]
fn what_no_key_explains_passes_through() {
    let (mut w, mut s, e) = game();
    edit(&mut w, e, |c| _ = c.bind("jump", 0, "key_f").unwrap());
    let mut i = Input::default();
    i.held.insert("jump".into());
    i.axes.insert("move_x".into(), 0.3);
    let (heard, _) = tick(&mut w, &mut s, i.clone());
    assert!(heard.held("jump"));
    assert_eq!(heard.axis("move_x"), 0.3);
}

/// `sim.step {ticks: 3}` sets the input once; a recording takes it from the world between ticks.
#[test]
fn several_ticks_on_one_input_map_it_the_same_and_leave_it_whole() {
    let (mut w, mut s, e) = game();
    edit(&mut w, e, |c| _ = c.bind("jump", 0, "key_e").unwrap());
    let input = device(&["key_e", "key_d"]);
    w.insert_resource(input.clone());
    for _ in 0..3 {
        s.step(&mut w);
        let heard = &w.resource::<Heard>().unwrap().0;
        assert!(heard.held("jump") && !heard.held("interact"));
        assert_eq!(heard.axis("move_x"), 1.0);
        assert_eq!(w.resource::<Input>().unwrap(), &input);
    }
}

#[test]
fn a_headsets_buttons_can_be_swapped() {
    let c = {
        let mut c = Controls::default();
        assert_eq!(c.bind("jump", 0, "xr_right_trigger").unwrap().swapped_with.as_deref(), Some("interact"));
        c
    };
    let mut i = Input { xr_hands: vec![XrHand { side: 1, primary: true, ..Default::default() }], ..Default::default() };
    i.held.insert("jump".into());
    c.map(&mut i);
    assert!(!i.held("jump") && i.held("interact"));
    // A bare hand's pinch is no trigger.
    let hand = XrHand { side: 1, bare: true, select: 1.0, ..Default::default() };
    assert!(sources(&Input { xr_hands: vec![hand], ..Default::default() }).is_empty());
}

#[test]
fn taking_anothers_key_swaps_within_a_group_only() {
    let mut c = Controls::default();
    let b = c.bind("jump", 0, "key_e").unwrap();
    assert_eq!(b.swapped_with.as_deref(), Some("interact"));
    assert_eq!(c.bindings_on("jump", ControlDevice::Keys), ["key_e"]);
    assert_eq!(c.bindings_on("interact", ControlDevice::Keys), ["key_space"]);
    // Resetting one puts back the other it had swapped with.
    c.reset(Some("jump"));
    assert!(c.custom.is_empty(), "{:?}", c.custom);
    // Swapped back by hand is the default again too.
    c.bind("jump", 0, "key_e").unwrap();
    c.bind("jump", 0, "key_space").unwrap();
    assert!(c.custom.is_empty(), "{:?}", c.custom);

    let own = |name: &str, group: &str| ControlAction {
        name: name.into(),
        bind: vec![format!("key_{}", &name[..1])],
        group: group.into(),
        ..Default::default()
    };
    let mut c = Controls { actions: vec![own("fire", "foot"), own("horn", "car")], ..Default::default() };
    assert_eq!(c.bind("fire", 0, "key_h").unwrap().swapped_with, None);
    assert_eq!(c.bindings("horn"), ["key_h"]);
}

#[test]
fn slots_add_replace_and_trade_places() {
    let mut c = Controls::default();
    c.bind("move_x-", 1, "key_j").unwrap();
    assert_eq!(c.bindings_on("move_x-", ControlDevice::Keys), ["key_a", "key_j"]);
    c.bind("move_x-", 0, "key_j").unwrap();
    assert_eq!(c.bindings_on("move_x-", ControlDevice::Keys), ["key_j", "key_a"]);
    c.bind("jump", 9, "mouse_right").unwrap();
    assert_eq!(c.bindings_on("jump", ControlDevice::Keys), ["key_space", "mouse_right"]);
    // Added beside what it had, there is nothing to give in exchange.
    assert_eq!(c.bind("jump", 9, "key_e").unwrap().swapped_with.as_deref(), Some("interact"));
    assert!(c.bindings_on("interact", ControlDevice::Keys).is_empty());
    c.clear("jump", Some(ControlDevice::Keys));
    assert_eq!(c.bindings("jump"), ["pad_a", "xr_right_primary"]);
    assert!(c.bind("jump", 0, "banana").is_err());
    assert!(c.bind("fly", 0, "key_f").is_err());
    c.reserved = vec!["key_m".into()];
    assert!(c.bind("jump", 0, "key_m").is_err());
}

#[test]
fn a_press_rebinds_and_the_game_hears_none_of_it() {
    let (mut w, mut s, e) = game();
    press(&mut w, &mut s, &["key_d"]);
    edit(&mut w, e, |c| c.listen("jump", None, 0).unwrap());
    // D was already down: it isn't the answer.
    for _ in 0..3 {
        let heard = press(&mut w, &mut s, &["key_d"]);
        assert_eq!(heard.axis("move_x"), 0.0);
        assert!(!heard.held("key_d"));
    }
    let (heard, ev) = tick(&mut w, &mut s, device(&["key_d", "key_enter"]));
    assert!(!heard.held("ui_confirm") && !heard.held("jump"));
    let r = find(&ev, "rebound");
    assert_eq!((&r["action"], &r["binding"], &r["label"]), (&json!("jump"), &json!("key_enter"), &json!("Enter")));
    assert_eq!(r["saved"], json!(false), "there is no LocalSave");
    // Quiet until everything is let go, then it plays.
    assert!(!press(&mut w, &mut s, &["key_enter"]).held("jump"));
    press(&mut w, &mut s, &[]);
    assert!(press(&mut w, &mut s, &["key_enter"]).held("jump"));
}

#[test]
fn escape_a_touch_and_time_cancel() {
    let (mut w, mut s, e) = game();
    let listen = |w: &mut World, s: &mut Schedule, action: &str| {
        press(w, s, &[]);
        press(w, s, &[]);
        edit(w, e, |c| c.listen(action, Some(ControlDevice::Pad), 0).unwrap());
        press(w, s, &[]);
    };
    listen(&mut w, &mut s, "jump");
    let (_, ev) = tick(&mut w, &mut s, device(&["key_f"]));
    assert!(ev.is_empty(), "a key isn't a pad's button: {ev:?}");
    let (_, ev) = tick(&mut w, &mut s, device(&["key_escape"]));
    find(&ev, "rebind_cancelled");

    listen(&mut w, &mut s, "jump");
    let mut i = device(&[]);
    i.pointers.push(Pointer::at(3, PointerKind::Touch, PointerPhase::Down, [10.0, 10.0]));
    find(&tick(&mut w, &mut s, i).1, "rebind_cancelled");

    listen(&mut w, &mut s, "jump");
    let waited = (0..700).position(|_| !tick(&mut w, &mut s, device(&[])).1.is_empty()).expect("gave up");
    assert!((595..=605).contains(&waited), "{waited} ticks");
    assert!(w.get::<Controls>(e).unwrap().custom.is_empty());

    // An action that is on Escape can be put back on it.
    edit(&mut w, e, |c| {
        c.actions = vec![ControlAction { name: "pause".into(), bind: vec!["key_escape".into()], ..Default::default() }];
        c.bind("pause", 0, "key_p").unwrap();
        c.listen("pause", None, 0).unwrap();
    });
    press(&mut w, &mut s, &[]);
    press(&mut w, &mut s, &["key_escape"]);
    assert!(w.get::<Controls>(e).unwrap().custom.is_empty());
}

#[test]
fn changes_are_kept_in_the_save_and_read_back() {
    let (mut w, mut s, e) = game();
    w.insert(e, LocalSave { loaded: true, ..Default::default() });
    press(&mut w, &mut s, &[]);
    assert!(w.get::<LocalSave>(e).unwrap().values.is_empty(), "nothing changed, nothing kept");
    edit(&mut w, e, |c| _ = c.bind("jump", 0, "key_f").unwrap());
    press(&mut w, &mut s, &[]);
    let saved = w.get::<LocalSave>(e).unwrap();
    assert_eq!(saved.values["controls"]["jump"], json!(["key_f", "pad_a", "xr_right_primary"]));

    // The next run: the host loads the save after the first tick.
    let (mut w, mut s, e) = game();
    w.insert(e, LocalSave::default());
    press(&mut w, &mut s, &[]);
    let mut values = saved.values.clone();
    let kept = values.get_mut("controls").unwrap();
    kept["run"] = json!("not a list");
    kept["interact"] = json!(["banana"]);
    w.insert(e, LocalSave { values, loaded: true, ..Default::default() });
    assert!(press(&mut w, &mut s, &["key_f"]).held("jump"));
    assert!(press(&mut w, &mut s, &["key_e"]).held("interact"), "what can't be read is left at its default");
    edit(&mut w, e, |c| c.reset(None));
    press(&mut w, &mut s, &[]);
    assert!(w.get::<LocalSave>(e).unwrap().values.is_empty());
}

#[test]
fn names_are_the_ones_on_the_device() {
    for (source, family, label) in [
        ("key_space", "", "Space"),
        ("key_f", "", "F"),
        ("key_f11", "", "F11"),
        ("key_kp_4", "", "Numpad 4"),
        ("key_left", "", "Left arrow"),
        ("mouse_wheel_up", "", "Wheel up"),
        ("pad_a", "", "A"),
        ("pad_a", "xbox", "A"),
        ("pad_a", "playstation", "Cross"),
        ("pad_a", "nintendo", "B"),
        ("pad_left_y-", "", "Left stick up"),
        ("xr_right_primary", "", "A"),
        ("xr_left_grip", "", "Left grip"),
        ("xr_left_stick_x-", "", "Left stick left"),
    ] {
        assert!(is_source(source), "{source}");
        assert_eq!(source_label(source, family), label, "{source} on {family:?}");
    }
    for not in ["pad_connected", "pad_family_xbox", "pad_left_x", "jump", "key_", "mouse_", "xr_left"] {
        assert!(!is_source(not), "{not}");
    }
}

#[test]
fn a_prompt_follows_the_device_and_the_binding() {
    let (mut w, mut s, e) = game();
    let p = w.spawn();
    w.insert(p, UiText::default());
    w.insert(p, ControlLabel { action: "interact".into(), text: "Press {} to open".into(), ..Default::default() });
    let text = |w: &World| w.get::<UiText>(p).unwrap().text;
    press(&mut w, &mut s, &[]);
    assert_eq!(text(&w), "Press E to open");
    press(&mut w, &mut s, &["pad_b", "pad_connected", "pad_family_playstation"]);
    assert_eq!(text(&w), "Press Square to open");
    edit(&mut w, e, |c| _ = c.bind("interact", 0, "key_q").unwrap());
    press(&mut w, &mut s, &["key_w"]);
    assert_eq!(text(&w), "Press Q to open");
}

#[test]
fn the_settings_screen_rebinds_by_click() {
    let (mut w, mut s, e) = game();
    let menu = w.spawn();
    w.set_name(menu, Some("controls".into())).unwrap();
    w.insert(menu, UiPanel { size: [860.0, 600.0], color: [0.1, 0.1, 0.12, 1.0], ..Default::default() });
    w.set_json(menu, "ControlsMenu", json!({})).unwrap();
    press(&mut w, &mut s, &[]);
    let count = w.entity_count();
    press(&mut w, &mut s, &[]);
    assert_eq!(w.entity_count(), count, "the rows are made once");

    let button = w.find("controls/jump/keys").expect("a button for jump's key");
    assert_eq!(w.get::<UiText>(button).unwrap().text, "Space");
    assert_eq!(w.get::<UiButton>(button).unwrap().label, "Jump, Keyboard and mouse: Space");
    let layout = velay_sim::ui_layout(&mut w, SCREEN);
    let centre = |layout: &velay_ui::Layout, e: EntityId| {
        let r = layout.get(e).unwrap().rect;
        [r[0] + r[2] / 2.0, r[1] + r[3] / 2.0]
    };
    let at = centre(&layout, button);
    let ev = click(&mut w, &mut s, at);
    assert_eq!(find(&ev, "rebind_listening")["action"], "jump");
    assert_eq!(w.get::<UiText>(button).unwrap().text, "Press something");
    // The left button is a binding like any other, and the click that binds it presses nothing.
    let ev = click(&mut w, &mut s, at);
    assert_eq!(find(&ev, "rebound")["binding"], "mouse_left");
    assert!(ev.iter().all(|e| e.kind != "ui_click" && e.kind != "rebind_listening"), "{ev:?}");
    assert_eq!(w.get::<UiText>(button).unwrap().text, "Left click");

    // Bound to the left button, a click on a button of the screen isn't a jump; elsewhere it is.
    let mouse = |phase, at| {
        let mut i = device(&[]);
        i.pointers.push(Pointer::at(0, PointerKind::Mouse, phase, at));
        i
    };
    tick(&mut w, &mut s, mouse(PointerPhase::Hover, at));
    assert!(!tick(&mut w, &mut s, mouse(PointerPhase::Down, at)).0.held("jump"));
    tick(&mut w, &mut s, mouse(PointerPhase::Up, [5.0, 5.0]));
    tick(&mut w, &mut s, mouse(PointerPhase::Hover, [5.0, 5.0]));
    assert!(tick(&mut w, &mut s, mouse(PointerPhase::Down, [5.0, 5.0])).0.held("jump"));
    tick(&mut w, &mut s, mouse(PointerPhase::Up, [5.0, 5.0]));

    // Reset, further down the screen.
    let reset = w.find("controls/reset").unwrap();
    let layout = velay_sim::ui_layout(&mut w, SCREEN);
    let ev = click(&mut w, &mut s, centre(&layout, reset));
    find(&ev, "controls_reset");
    assert_eq!(w.get::<UiText>(button).unwrap().text, "Space");

    // Another action listed: the rows are made again, and the old ones are gone.
    edit(&mut w, e, |c| {
        c.actions = c.actions();
        c.actions.push(ControlAction { name: "dash".into(), bind: vec!["key_f".into()], ..Default::default() });
    });
    press(&mut w, &mut s, &[]);
    assert_eq!(w.entity_count(), count + 3);
    assert!(w.find("controls/dash/pad").is_some() && w.find("controls/jump/keys").is_some());
}

/// Keyboard and pad reach it too: Enter on a focused binding starts the wait, and choosing
/// Enter doesn't press the button again.
#[test]
fn the_settings_screen_works_without_a_mouse() {
    let (mut w, mut s, _) = game();
    let menu = w.spawn();
    w.set_name(menu, Some("controls".into())).unwrap();
    w.insert(menu, UiPanel { size: [860.0, 600.0], ..Default::default() });
    w.set_json(menu, "ControlsMenu", json!({})).unwrap();
    press(&mut w, &mut s, &[]);
    let button = w.find("controls/jump/keys").unwrap();
    velay_sim::request_focus(&mut w, button);
    press(&mut w, &mut s, &[]);
    let (_, ev) = tick(&mut w, &mut s, device(&["key_enter"]));
    find(&ev, "rebind_listening");
    press(&mut w, &mut s, &["key_enter"]);
    press(&mut w, &mut s, &[]);
    let mut ev = Vec::new();
    for down in [&["key_enter"][..], &["key_enter"], &[], &[]] {
        ev.extend(tick(&mut w, &mut s, device(down)).1);
    }
    assert_eq!(find(&ev, "rebound")["binding"], "key_enter");
    assert!(ev.iter().all(|e| e.kind != "rebind_listening"), "{ev:?}");
}

#[test]
fn a_world_without_controls_is_untouched() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    let mut s = velay_sim::schedule();
    let input = device(&["key_space", "key_j"]);
    w.insert_resource(input.clone());
    s.step(&mut w);
    assert_eq!(w.resource::<Input>().unwrap(), &input);
}

#[test]
fn a_misspelt_button_says_so() {
    let (mut w, mut s, _) = game();
    for (action, says) in [("rebind:jmp", "jmp"), ("rebind:jump:keyboard", "keyboard")] {
        let b = w.spawn();
        w.insert(b, UiPanel { size: [100.0, 40.0], color: [1.0; 4], z: 1, ..Default::default() });
        w.insert(b, UiButton { action: action.into(), ..Default::default() });
        let ev = click(&mut w, &mut s, [640.0, 360.0]);
        let reason = find(&ev, "rebind_failed")["reason"].as_str().unwrap().to_string();
        assert!(reason.contains(says), "{reason}");
        w.despawn(b);
    }
}

#[test]
fn a_menu_takes_its_rows_with_it() {
    let (mut w, mut s, _) = game();
    let before = w.entity_count();
    let menu = w.spawn();
    w.insert(menu, UiPanel { size: [860.0, 480.0], visible: false, ..Default::default() });
    w.set_json(menu, "ControlsMenu", json!({})).unwrap();
    press(&mut w, &mut s, &[]);
    assert_eq!(w.entity_count(), before + 1, "nothing is made for a hidden menu");
    w.insert(menu, UiPanel { size: [860.0, 480.0], ..Default::default() });
    press(&mut w, &mut s, &[]);
    assert!(w.entity_count() > before + 20);
    w.despawn(menu);
    press(&mut w, &mut s, &[]);
    assert_eq!(w.entity_count(), before);
}

/// A world saved with `loaded` set must not write its empty changes over the player's.
#[test]
fn a_stale_loaded_flag_never_wipes_the_save() {
    let (mut w, mut s, e) = game_with(json!({"loaded": true}));
    w.insert(e, LocalSave::default());
    press(&mut w, &mut s, &[]);
    let values = [("controls".to_string(), json!({"jump": ["key_f"]}))].into();
    w.insert(e, LocalSave { values, loaded: true, ..Default::default() });
    assert!(press(&mut w, &mut s, &["key_f"]).held("jump"));
    assert!(w.get::<LocalSave>(e).unwrap().values.contains_key("controls"));
}

/// A game can start the wait while the mouse is down: the button under it is let go.
#[test]
fn waiting_ends_a_press_under_way() {
    let (mut w, mut s, e) = game();
    let b = w.spawn();
    w.insert(b, UiPanel { size: [100.0, 40.0], color: [1.0; 4], ..Default::default() });
    w.insert(b, UiButton::default());
    let mouse = |phase| {
        let mut i = device(&[]);
        i.pointers.push(Pointer::at(0, PointerKind::Mouse, phase, [640.0, 360.0]));
        i
    };
    tick(&mut w, &mut s, mouse(PointerPhase::Down));
    assert!(w.get::<UiButton>(b).unwrap().pressed);
    edit(&mut w, e, |c| c.listen("jump", None, 0).unwrap());
    tick(&mut w, &mut s, mouse(PointerPhase::Held));
    tick(&mut w, &mut s, mouse(PointerPhase::Up));
    tick(&mut w, &mut s, mouse(PointerPhase::Hover));
    assert!(!w.get::<UiButton>(b).unwrap().pressed);
    assert!(w.get::<Controls>(e).unwrap().listening.is_some(), "the held button wasn't the answer");
}

/// Two actions share the pad's A by default: a third that takes it leaves neither without one,
/// and resetting one leaves the other's own change alone.
#[test]
fn shared_defaults_move_and_reset_together() {
    let named = |name: &str| ControlAction { name: name.into(), ..Default::default() };
    let mut c = Controls { actions: ["jump", "confirm", "interact"].map(named).into(), ..Default::default() };
    c.bind("interact", 0, "pad_a").unwrap();
    for a in ["jump", "confirm"] {
        assert_eq!(c.bindings_on(a, ControlDevice::Pad), ["pad_x"], "{a}");
    }
    c.reset(None);
    c.bind("confirm", 0, "key_c").unwrap();
    c.bind("jump", 0, "key_j").unwrap();
    c.reset(Some("jump"));
    assert_eq!(c.bindings_on("confirm", ControlDevice::Keys), ["key_c"]);
}

#[test]
fn a_prompt_needs_no_controls() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    let p = w.spawn();
    w.insert(p, UiText::default());
    w.insert(p, ControlLabel { action: "jump".into(), text: "{}!".into(), ..Default::default() });
    velay_sim::schedule().step(&mut w);
    assert_eq!(w.get::<UiText>(p).unwrap().text, "Space!");
}

/// A menu copied with its fields (a prefab, a duplicate) lists the first one's rows.
#[test]
fn a_copied_menu_has_rows_of_its_own() {
    let (mut w, mut s, _) = game();
    let screen = |w: &mut World, menu: Value| {
        let e = w.spawn();
        w.insert(e, UiPanel { size: [860.0, 480.0], ..Default::default() });
        w.set_json(e, "ControlsMenu", menu).unwrap();
        e
    };
    let rows = |w: &World, e| w.get::<ControlsMenu>(e).unwrap().rows;
    let first = screen(&mut w, json!({}));
    press(&mut w, &mut s, &[]);
    let copied = w.get_json(first, "ControlsMenu").unwrap();
    let second = screen(&mut w, copied);
    press(&mut w, &mut s, &[]);
    let (a, b) = (rows(&w, first), rows(&w, second));
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|r| !b.contains(r)) && a.iter().all(|r| w.has::<UiPanel>(*r)));
    // Nor does changing the copy, or one of its rows going missing, touch the first.
    w.despawn(b[1]);
    press(&mut w, &mut s, &[]);
    assert_eq!(rows(&w, second).len(), a.len());
    assert_eq!(rows(&w, first), a);
}

/// `pause` is Escape by default, which can't be what a pad's button is changed to.
#[test]
fn escape_cancels_the_wait_for_another_device() {
    let (mut w, mut s, e) = game_with(json!({"actions": [{"name": "pause", "bind": ["key_escape", "pad_start"]}]}));
    for (on, down, kind) in [
        (ControlDevice::Pad, "key_escape", "rebind_cancelled"),
        (ControlDevice::Keys, "pad_start", "rebind_cancelled"),
        (ControlDevice::Pad, "pad_start", "rebound"),
    ] {
        edit(&mut w, e, |c| c.listen("pause", Some(on), 0).unwrap());
        press(&mut w, &mut s, &[]);
        find(&tick(&mut w, &mut s, device(&[down])).1, kind);
        press(&mut w, &mut s, &[]);
    }
}

/// A host leaves the game on Escape only while no action has it.
#[test]
fn escape_is_the_games_once_an_action_has_it() {
    use velay_sim::controls::hears_escape;
    let (w, _, _) = game_with(json!({}));
    assert!(!hears_escape(&w), "the engine's own actions leave it alone");
    let (mut w, mut s, e) = game_with(json!({"actions": [{"name": "back", "bind": ["key_escape", "pad_b"]}]}));
    assert!(hears_escape(&w));
    assert!(press(&mut w, &mut s, &["key_escape"]).held("back"));
    edit(&mut w, e, |c| drop(c.bind("back", 0, "key_q").unwrap()));
    assert!(!hears_escape(&w), "the player moved it to another key");
}
