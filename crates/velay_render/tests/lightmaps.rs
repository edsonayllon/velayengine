//! Light baked onto a thing (`LightMap`), as it is drawn.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::{LightMap, Op, World, ops::apply_batch};
use velay_render::{BakeSettings, Renderer, TraceSettings, View, bake_maps, bake_probes, trace};

fn world(ops: Value) -> World {
    let ops: Vec<Op> = serde_json::from_value(ops).unwrap();
    let mut w = World::new();
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn block(name: &str, at: [f32; 3], size: [f32; 3], color: [f32; 3], more: Value) -> Value {
    let mut c = json!({"Transform": {"translation": at}, "MeshRenderer": {"mesh": {"shape": "cube", "size": size},
        "material": {"base_color": [color[0], color[1], color[2], 1], "roughness": 0.9}}});
    c.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    json!({"op": "spawn", "name": name, "components": c})
}

/// A corner of a room under an even sky, with a low shelf near its floor and a red wall.
fn corner(map: Value) -> World {
    let white = [0.8, 0.8, 0.8];
    world(json!([
        {"op": "spawn", "components": {"Environment": {"sky_zenith": [0.8, 0.8, 0.8], "sky_horizon": [0.8, 0.8, 0.8],
            "ground": [0.8, 0.8, 0.8], "ambient_intensity": 1.0, "bloom": 0, "ao_intensity": 0, "contact_shadows": 0}}},
        {"op": "spawn", "name": "probes", "components": {"Transform": {"translation": [0, 1, 0]},
            "LightProbes": {"size": [5, 3, 5], "spacing": 1.0}}},
        block("floor", [0.0, -0.1, 0.0], [5.0, 0.2, 5.0], white, map.clone()),
        block("back", [0.0, 1.5, -2.6], [5.0, 3.0, 0.2], white, map.clone()),
        block("side", [-2.6, 1.5, 0.0], [0.2, 3.0, 5.0], [0.8, 0.06, 0.05], map.clone()),
        block("shelf", [0.5, 0.25, -0.6], [2.4, 0.08, 1.4], white, map),
    ]))
}

/// Bakes every map of `w` (and its probes) into files beside the test's pictures, and points the world at them.
fn lit(w: &mut World, name: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join("velay_render_tests").join(format!("lightmaps_{name}"));
    std::fs::create_dir_all(&root).unwrap();
    let s = BakeSettings { rays: 256, bounces: 3 };
    let maps: Vec<_> = w.view::<LightMap>().iter().map(|(e, m)| (e, m.clone())).collect();
    let files = bake_maps(w, None, &maps, s, &|_| false).unwrap();
    for ((e, map), file) in maps.into_iter().zip(files) {
        let asset = format!("{}.light", e.0);
        std::fs::write(root.join(&asset), file.to_bytes()).unwrap();
        w.insert(e, LightMap { asset, ..map });
    }
    let (e, mut p) = w.view::<velay_core::LightProbes>().iter().next().map(|(e, p)| (e, p.clone())).unwrap();
    let g = bake_probes(w, None, &p, Vec3::Y, s, &|_| false).unwrap();
    std::fs::write(root.join("room.probes"), g.to_bytes()).unwrap();
    p.asset = "room.probes".into();
    w.insert(e, p);
    root
}

fn view() -> View {
    View::look_at(Vec3::new(2.2, 1.6, 3.2), Vec3::new(-0.3, 0.3, -0.9), 45.0)
}

const W: u32 = 480;
const H: u32 = 320;

/// How far two pictures are apart, of 255, on the whole.
fn apart(a: &image::RgbaImage, b: &image::RgbaImage) -> f32 {
    let mut sum = 0.0;
    for (p, q) in a.pixels().zip(b.pixels()) {
        sum += (0..3).map(|c| (p[c] as f32 - q[c] as f32).abs()).sum::<f32>() / 3.0;
    }
    sum / (W * H) as f32
}

/// A light map is nearer to the true picture than probes are, and the light under the shelf is the difference.
#[test]
fn light_lies_finely_on_what_it_was_baked_onto() {
    let Some(gpu) = gpu() else { return };
    let truth = {
        let w = corner(json!({}));
        let s = TraceSettings { samples: 64, bounces: 4, ..Default::default() };
        let t = trace(&w, None, &view(), (W, H), s).unwrap();
        Renderer::new(&gpu).capture_over(&gpu, &w, &view(), W, H, &t).unwrap()
    };
    save(&truth, "traced");
    let draw = |map: Value, name: &str| {
        let mut w = corner(map);
        let root = lit(&mut w, name);
        let mut r = Renderer::new(&gpu);
        r.set_asset_root(root);
        let img = r.capture(&gpu, &w, &view(), W, H).unwrap();
        assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
        save(&img, name);
        img
    };
    let (probes, mapped) = (draw(json!({}), "probes"), draw(json!({"LightMap": {"texels": 12}}), "maps"));
    let (far, near) = (apart(&probes, &truth), apart(&mapped, &truth));
    println!("from the traced picture: probes {far:.2}, light maps {near:.2}");
    assert!(near < far * 0.7, "probes {far}, light maps {near}");
}

fn save(img: &image::RgbaImage, name: &str) {
    img.save(out_dir().join(format!("lightmap_{name}.png"))).unwrap();
}

/// A map of another mesh is told of, and the thing is drawn without it.
#[test]
fn a_map_that_no_longer_fits_is_told_of() {
    let Some(gpu) = gpu() else { return };
    let mut w = corner(json!({"LightMap": {"texels": 2}}));
    let root = lit(&mut w, "misfit");
    let floor = w.find("floor").unwrap();
    let mut r = w.get::<velay_core::MeshRenderer>(floor).unwrap();
    r.mesh = serde_json::from_value(json!({"shape": "sphere"})).unwrap();
    w.insert(floor, r);
    let mut r = Renderer::new(&gpu);
    r.set_asset_root(root);
    r.capture(&gpu, &w, &view(), 64, 64).unwrap();
    let told = r.asset_errors();
    assert!(told.iter().any(|e| e.contains("light.bake")), "{told:?}");
}
