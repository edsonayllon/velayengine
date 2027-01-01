//! `picture.cut`: a large picture becomes squares on the disk, and what it can't do it says.

use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use velay_server::{Engine, Project};

#[test]
fn a_large_picture_is_cut_for_a_material() {
    let dir = std::env::temp_dir().join(format!("velay_picture_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let project = Project::create(&dir, "t").unwrap();
    let game = velay_core::Game { name: "t", setup: |w| velay_sim::setup(w), schedule: velay_sim::schedule };
    let e = Engine::new(game, Some(project)).unwrap();
    std::fs::create_dir_all(dir.join("art")).unwrap();
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let sheet = RgbImage::from_pixel(700, 600, Rgb([x * 200, y * 200, 90]));
        sheet.save(dir.join(format!("art/island_{x}_{y}.png"))).unwrap();
    }

    let r = e.call("picture.cut", json!({"from": "art/island_{x}_{y}.png"})).unwrap();
    assert_eq!(r["texture"], "assets/pictures/island.mosaic", "{r}");
    assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(1400), Some(1200)));
    assert!(r.get("warning").is_none(), "{r}");
    assert!(dir.join("assets/pictures/island.mosaic.parts/overview.png").exists());
    let info = e.call("assets.info", json!({"path": r["texture"]})).unwrap();
    assert_eq!((info["kind"].as_str(), info["width"].as_u64()), (Some("cut picture"), Some(1400)));

    let why = |p: &Value| format!("{:#}", e.call("picture.cut", p.clone()).unwrap_err());
    for (p, says) in [
        (json!({}), "needs {from"),
        (json!({"from": 3}), "project path"),
        (json!({"from": "../x.png"}), "inside the project"),
        (json!({"from": "art/none.png"}), "none.png"),
        (json!({"from": "art/island_0_0.png"}), "use it as it is"),
        (json!({"from": "art/island_{x}_{y}.png", "to": "assets/a.png"}), ".mosaic"),
        (json!({"from": "art/island_{x}_{y}.png", "to": "../a.mosaic"}), "inside the project"),
    ] {
        let said = why(&p);
        assert!(said.contains(says), "{p}: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
