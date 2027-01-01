//! Smoke, fire and water as they look.

use base64::Engine as _;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_server::{Engine, Project};

fn engine(name: &str) -> (Engine, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("velay_flow_test_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = Project::create(&dir, "t").unwrap();
    let game = velay_core::Game { name: "t", setup: |w| velay_sim::setup(w), schedule: velay_sim::schedule };
    (Engine::new(game, Some(p)).unwrap(), dir)
}

fn apply(e: &Engine, ops: Value) {
    e.call("world.apply_ops", json!({"ops": ops})).unwrap();
}

/// What the running game shows, or, not `run`, the world it began as.
fn picture(e: &Engine, name: &str, run: bool, eye: [f32; 3], at: [f32; 3]) -> RgbaImage {
    let cameras = json!([{"eye": eye, "target": at, "fov": 45}]);
    let mut p = json!({"cameras": cameras, "width": 240, "height": 200});
    if run {
        p["session"] = json!("play");
    }
    let r = e.call("view.capture", p).unwrap();
    let png = base64::engine::general_purpose::STANDARD.decode(r["images"][0]["png_base64"].as_str().unwrap()).unwrap();
    let dir = std::env::temp_dir().join("velay_render_tests");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("flow_{name}.png")), &png).unwrap();
    image::load_from_memory(&png).unwrap().to_rgba8()
}

fn has_gpu(e: &Engine) -> bool {
    e.call("view.capture", json!({"width": 32, "height": 32}))
        .inspect_err(|e| eprintln!("skipping GPU parts: {e:#}"))
        .is_ok()
}

/// Open ground under a sun, and what else is asked for.
fn scene(e: &Engine, env: Value, more: Value) {
    apply(
        e,
        json!([
            {"op": "spawn", "name": "env", "components": {"Environment": env}},
            {"op": "spawn", "name": "sun", "components": {"Transform": {"rotation": [-40, 50, 0]}, "Light": {"intensity": 3}}},
            {"op": "spawn", "name": "ground", "components": {"Transform": {}, "Collider": {},
                "MeshRenderer": {"mesh": {"shape": "plane", "size": [40, 40]}, "material": {"base_color": [0.3, 0.32, 0.25, 1]}}}},
        ]),
    );
    apply(e, more);
}

/// How much two pictures differ within a box of them: more red than blue, and more of all three, on average.
fn change(a: &RgbaImage, b: &RgbaImage, [x0, y0, x1, y1]: [u32; 4]) -> (f32, f32) {
    let (mut warm, mut light) = (0.0, 0.0);
    for y in y0..y1 {
        for x in x0..x1 {
            let d = [0, 1, 2].map(|c| a.get_pixel(x, y)[c] as f32 - b.get_pixel(x, y)[c] as f32);
            warm += d[0] - d[2];
            light += (d[0] + d[1] + d[2]) / 3.0;
        }
    }
    let n = ((x1 - x0) * (y1 - y0)) as f32;
    (warm / n, light / n)
}

#[test]
fn a_fire_burns_and_smokes() {
    let (eye, to) = ([2.5, 1.5, 4.0], [0.0, 1.3, 0.0]);
    let night = json!({"sky_zenith": [0.01, 0.015, 0.03], "sky_horizon": [0.02, 0.03, 0.05], "wind": {"strength": 0}});
    for (name, env) in [("day", json!({"wind": {"strength": 0}})), ("night", night)] {
        let (e, dir) = engine(name);
        if !has_gpu(&e) {
            return;
        }
        let fire = json!({"op": "spawn", "name": "fire", "components": {"Transform": {"translation": [0, 0.1, 0]}, "Smoke": {"fire": 1}}});
        scene(&e, env, json!([fire]));
        e.call("sim.step", json!({"ticks": 240})).unwrap();
        // What it is worked out from isn't shown to whoever only looks round.
        let q = |more: Value| {
            let mut p = json!({"session": "play", "entities": ["fire"]});
            p.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            e.call("world.query", p).unwrap()["entities"][0]["components"]["SmokeState"].clone()
        };
        assert!(q(json!({})).as_str().is_some_and(|s| s.contains("left out")));
        assert!(q(json!({"components": ["SmokeState"]}))["air"].is_string());
        // Nothing of it is there before the game runs.
        let (there, none) = (picture(&e, name, true, eye, to), picture(&e, "none", false, eye, to));
        let (warm, light) = change(&there, &none, [112, 140, 126, 162]);
        assert!(warm > 20.0 && light > 10.0, "{name}: {warm} {light}");
        // Its smoke hides the bright sky above it.
        if name == "day" {
            let (warm, light) = change(&there, &none, [110, 40, 130, 80]);
            assert!(warm > 0.0 && light < -4.0, "{warm} {light}");
        }
        let (warm, light) = change(&there, &none, [10, 10, 60, 190]);
        assert!(warm.abs() < 1.0 && light.abs() < 1.0, "{warm} {light}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Smoke stays behind what stands before it, and in the shade of a roof it is darker than in the sun.
#[test]
fn smoke_is_hidden_and_shaded_as_a_thing_is() {
    if !has_gpu(&engine("shade").0) {
        return;
    }
    let take = |more: Value| {
        let (e, dir) = engine("steam");
        let steam = json!({"op": "spawn", "components": {"Transform": {}, "Smoke": {"color": [1, 1, 1], "wind": 0,
            "sources": [{"radius": 0.4, "at": [0, 0.3, 0], "flicker": 0}]}}});
        scene(&e, json!({}), json!([steam]));
        apply(&e, more);
        e.call("sim.step", json!({"ticks": 200})).unwrap();
        let p = picture(&e, "steam", true, [0.0, 1.2, 5.0], [0.0, 1.2, 0.0]);
        std::fs::remove_dir_all(&dir).ok();
        p
    };
    let open = take(json!([]));
    let wall = json!({"base_color": [0.6, 0.1, 0.1, 1]});
    let before = take(json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 1, 2]},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 3, 0.1]}, "material": wall}}}]));
    let p = before.get_pixel(120, 100);
    assert!(p[0] > p[2] + 40, "the wall is seen, not the steam behind it: {p:?}");
    let roof = take(json!([{"op": "spawn", "components": {"Transform": {"translation": [0, 6, 0]},
        "MeshRenderer": {"mesh": {"shape": "cube", "size": [30, 0.1, 30]}}}}]));
    let (_, light) = change(&roof, &open, [112, 90, 128, 120]);
    assert!(light < -15.0, "{light}");
}

#[test]
fn water_is_poured_into_a_tank() {
    let (e, dir) = engine("tank");
    if !has_gpu(&e) {
        return;
    }
    let water = json!({"base_color": [0.75, 0.92, 1.0, 1], "roughness": 0.02, "surface": {"glass": {"clear": 1, "bend": 1.33}}});
    let tank = |name: &str, x: f32, pours: Value| {
        json!({"op": "spawn", "name": name, "components": {"Transform": {"translation": [x, 0, 0]}, "MeshRenderer": {"material": water},
            "Liquid": {"size": [1, 1.2, 0.8], "fill": 0.2, "detail": 0.07, "pours": pours}}})
    };
    let pours = json!([{"at": [-0.4, 1.1, 0], "push": [0.5, -1, 0]}]);
    scene(&e, json!({}), json!([tank("poured", -0.6, pours), tank("still", 0.6, json!([]))]));
    e.call("sim.step", json!({"ticks": 100})).unwrap();
    let (there, none) = (
        picture(&e, "tank", true, [0.0, 1.2, 3.4], [0.0, 0.5, 0.0]),
        picture(&e, "no_tank", false, [0.0, 1.2, 3.4], [0.0, 0.5, 0.0]),
    );
    // Before it runs, each is as full as it was filled: a fifth, and not the cube a renderer draws by itself.
    let bare = |y: u32| none.get_pixel(150, y).0;
    assert_eq!(bare(100), none.get_pixel(120, 100).0, "over the water");
    assert!(bare(130) != none.get_pixel(120, 130).0);
    // The stream comes down over the one, and nothing over the other.
    let over = |x0: u32, x1: u32| {
        let spots = (x0..x1).flat_map(|x| (55..92).map(move |y| (x, y)));
        spots
            .filter(|(x, y)| {
                there.get_pixel(*x, *y).0.iter().zip(none.get_pixel(*x, *y).0).any(|(a, b)| a.abs_diff(b) > 6)
            })
            .count()
    };
    let (poured, still) = (over(30, 118), over(122, 210));
    assert!(poured > 60 && still < 5, "{poured} {still}");
    std::fs::remove_dir_all(&dir).ok();
}
