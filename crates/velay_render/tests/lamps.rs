//! More lamps than a frame's uniforms hold, and fog that light shines in.

mod common;

use common::*;
use glam::Vec3;
use serde_json::{Value, json};
use velay_core::World;
use velay_render::{Renderer, View};

fn world(ops: &[Value]) -> World {
    let mut w = World::new();
    let ops: Vec<velay_core::Op> = serde_json::from_value(Value::Array(ops.to_vec())).unwrap();
    velay_core::ops::apply_batch(&mut w, &ops).unwrap();
    w
}

fn spawn(name: &str, components: Value) -> Value {
    json!({"op": "spawn", "name": name, "components": components})
}

fn dark(extra: Value) -> Value {
    let mut env = json!({"ambient_intensity": 0.0, "sky_zenith": [0, 0, 0], "sky_horizon": [0, 0, 0], "bloom": 0.0});
    env.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    spawn("env", json!({"Environment": env}))
}

fn floor() -> Value {
    spawn(
        "floor",
        json!({"MeshRenderer": {"mesh": {"shape": "plane", "size": [200, 200]}, "material": {"base_color": [0.8, 0.8, 0.8, 1.0]}}}),
    )
}

fn lamp(name: &str, at: [f32; 3], more: Value) -> Value {
    let mut light = json!({"kind": "point", "intensity": 6.0, "range": 4.0, "cast_shadows": false});
    light.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    spawn(name, json!({"Transform": {"translation": at}, "Light": light}))
}

fn above() -> View {
    View::look_at(Vec3::new(0.0, 14.0, 0.01), Vec3::ZERO, 60.0)
}

fn worst(a: &image::RgbaImage, b: &image::RgbaImage) -> i32 {
    a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap()
}

/// A lamp lights what is near it the same whether it is among the few the frame holds itself or one of a
/// crowd: a round one, a spot, and a glowing rectangle.
#[test]
fn a_lamp_in_a_crowd_lights_as_one_alone() {
    let Some(gpu) = gpu() else { return };
    let few = [
        lamp("round", [-4.0, 1.0, 0.0], json!({})),
        lamp("spot", [0.0, 3.0, 0.0], json!({"kind": "spot", "spot_angle_deg": 30.0})),
        lamp("pane", [4.0, 1.0, 0.0], json!({"kind": "rect", "size": [1.0, 0.5]})),
    ]
    .map(|mut l| {
        l["components"]["Transform"]["rotation"] = json!([-0.70710677, 0.0, 0.0, 0.70710677]);
        l
    });
    let look = |crowd: usize, extra: Value| {
        let mut ops = vec![dark(extra), floor()];
        // Stronger, and out of the picture's reach.
        for i in 0..crowd {
            let (x, z) = ((i % 20) as f32 * 3.0 - 30.0, (i / 20) as f32 * 3.0 + 14.0);
            ops.push(lamp(&format!("far{i}"), [x, 1.0, z], json!({"intensity": 1e7, "range": 5.0})));
        }
        ops.extend(few.clone());
        let mut r = Renderer::new(&gpu);
        let img = r.capture(&gpu, &world(&ops), &above(), 240, 160).unwrap();
        assert_eq!(r.stats.lights_skipped, (crowd + 3).saturating_sub(1024) as u32);
        img
    };
    let (alone, crowd) = (look(0, json!({})), look(300, json!({})));
    assert!(alone.pixels().any(|p| p[0] > 100), "the lamps light the floor");
    assert!(worst(&alone, &crowd) <= 1, "differs by {}", worst(&alone, &crowd));
    let near = json!({"near_light": {}});
    let (alone, crowd) = (look(0, near.clone()), look(300, near));
    assert!(worst(&alone, &crowd) <= 1, "by near light it differs by {}", worst(&alone, &crowd));
}

/// Three hundred lamps over a floor all shine, and one that is moved is followed.
#[test]
fn hundreds_of_lamps_all_shine() {
    let Some(gpu) = gpu() else { return };
    let mut ops = vec![dark(json!({})), floor()];
    for i in 0..300 {
        let (x, z) = ((i % 20) as f32 - 9.5, (i / 20) as f32 - 7.0);
        ops.push(lamp(&format!("lamp{i}"), [x, 0.3, z], json!({"intensity": 1.0, "range": 0.6})));
    }
    let mut w = world(&ops);
    let mut r = Renderer::new(&gpu);
    let img = r.capture(&gpu, &w, &above(), 600, 400).unwrap();
    if let Ok(dir) = std::env::var("VELAY_LAMPS_OUT") {
        img.save(format!("{dir}/lamps.png")).unwrap();
    }
    let at = |img: &image::RgbaImage, x: f32, z: f32| {
        let q = above().project(600, 400, Vec3::new(x, 0.0, z)).unwrap();
        img.get_pixel(q.x as u32, q.y as u32)[0]
    };
    let lit = (0..300).filter(|i| at(&img, (i % 20) as f32 - 9.5, (i / 20) as f32 - 7.0) > 60).count();
    assert_eq!(lit, 300, "every lamp lights the floor under it");
    assert!(at(&img, 0.0, 0.5) < 20, "and no more than its range");
    // The first lamp steps aside.
    let e = w.resolve(&velay_core::EntityRef::Name("lamp0".into())).unwrap();
    let t = w.get::<velay_core::Transform>(e).unwrap();
    w.insert(e, velay_core::Transform { translation: Vec3::new(-9.0, 0.3, -7.5), ..t });
    let img = r.capture(&gpu, &w, &above(), 600, 400).unwrap();
    assert!(at(&img, -9.5, -7.0) < at(&img, -9.0, -7.5), "it went along");
}

fn shoot(gpu: &velay_render::Gpu, ops: &[Value], view: &View) -> image::RgbaImage {
    Renderer::new(gpu).capture(gpu, &world(ops), view, 320, 200).unwrap()
}

/// What a display value says of the light behind it (the tone curve takes 0.04 off what is not dark).
fn linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    (if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }) + 0.04
}

/// Fog hides what is behind it by how much air is between: even fog to a wall 10 m off, and a box of it.
#[test]
fn fog_hides_by_how_much_of_it_there_is() {
    let Some(gpu) = gpu() else { return };
    let wall = spawn(
        "wall",
        json!({"Transform": {"translation": [0, 0, -10.5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [40, 40, 1]},
            "material": {"base_color": [0.5, 0.5, 0.5, 1.0], "unlit": true}}}),
    );
    let view = View::look_at(Vec3::ZERO, Vec3::NEG_Z, 40.0);
    let mid = |img: &image::RgbaImage| linear(img.get_pixel(160, 100)[1]);
    let clear = shoot(&gpu, &[dark(json!({})), wall.clone()], &view);
    // Fog of no density is none.
    let none = shoot(&gpu, &[dark(json!({"lit_fog": {"density": 0.0}})), wall.clone()], &view);
    assert_eq!(clear, none);
    let even = shoot(&gpu, &[dark(json!({"lit_fog": {"density": 0.1}})), wall.clone()], &view);
    let left = mid(&even) / mid(&clear);
    assert!((left - (-1.0f32).exp()).abs() < 0.02, "ten metres at 0.1 leave {left}");
    // A box four metres deep, on its own, with a clean edge.
    let volume = |density: f32, more: Value| {
        let mut v = json!({"size": [2, 4, 4], "density": density, "soft": 0.0});
        v.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        spawn("cloud", json!({"Transform": {"translation": [0, 0, -5]}, "FogVolume": v}))
    };
    let cloud = shoot(&gpu, &[dark(json!({})), wall.clone(), volume(0.25, json!({}))], &view);
    let left = mid(&cloud) / mid(&clear);
    assert!((left - (-1.0f32).exp()).abs() < 0.04, "four metres at 0.25 leave {left}");
    assert_eq!(cloud.get_pixel(10, 100), clear.get_pixel(10, 100), "nothing beside it");
    // And one that thins the fog that is there.
    let ops = [dark(json!({"lit_fog": {"density": 0.1}})), wall.clone(), volume(-0.1, json!({}))];
    let left = mid(&shoot(&gpu, &ops, &view)) / mid(&clear);
    assert!((left - (-0.6f32).exp()).abs() < 0.04, "four of ten metres cleared leave {left}");
    // One much thinner than the cells are deep, wherever it stands among them.
    for k in 0..6 {
        let z = -30.0 - k as f32 * 0.4;
        let thin = spawn(
            "cloud",
            json!({"Transform": {"translation": [0, 0, z]}, "FogVolume": {"size": [20, 20, 0.5], "density": 2.0, "soft": 0.0}}),
        );
        let mut far = wall.clone();
        far["components"]["Transform"]["translation"] = json!([0, 0, -60]);
        far["components"]["MeshRenderer"]["mesh"]["size"] = json!([90, 90, 1]);
        let left = mid(&shoot(&gpu, &[dark(json!({})), far, thin], &view)) / mid(&clear);
        assert!((left - (-1.0f32).exp()).abs() < 0.04, "half a metre at 2 leaves {left} at {z}");
    }
    // One that glows shows in the dark.
    let glow = shoot(&gpu, &[dark(json!({})), volume(0.5, json!({"glow": [0.0, 1.0, 0.2]}))], &view);
    let p = glow.get_pixel(160, 100);
    assert!(p[1] > 100 && p[0] < p[1] / 2, "{p:?}");
}

/// Light falls through fog past what stands in its way: the sun through a gap, a spot's cone down to a
/// table, and a lamp among a crowd.
#[test]
fn light_shines_in_fog_past_what_blocks_it() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 2.0, 0.0), 40.0);
    let fog = json!({"lit_fog": {"density": 0.05, "ambient": 0.0, "reach": 30}});
    let slab = |name: &str, x: f32| {
        spawn(
            name,
            json!({"Transform": {"translation": [x, 5.0, 0.0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [6, 0.2, 60]}}}),
        )
    };
    // A roof with a gap a metre wide, and the sun overhead.
    let sun = spawn(
        "sun",
        json!({"Transform": {"rotation": [-0.70710677, 0.0, 0.0, 0.70710677]}, "Light": {"kind": "directional", "intensity": 8.0}}),
    );
    let img = shoot(&gpu, &[dark(fog.clone()), sun, slab("left", -3.5), slab("right", 3.5)], &view);
    let (in_gap, beside) = (img.get_pixel(160, 100)[1], img.get_pixel(100, 100)[1]);
    assert!(in_gap > beside.saturating_mul(2).max(25), "the shaft {in_gap} beside {beside}");

    let spot = |shadows: bool| {
        lamp(
            "spot",
            [0.0, 4.5, 0.0],
            json!({"kind": "spot", "spot_angle_deg": 20.0, "range": 8.0, "intensity": 40.0, "color": [1.0, 0.2, 0.1], "cast_shadows": shadows}),
        )
    };
    let turned = |mut l: Value| {
        l["components"]["Transform"]["rotation"] = json!([-0.70710677, 0.0, 0.0, 0.70710677]);
        l
    };
    let table = spawn(
        "table",
        json!({"Transform": {"translation": [0, 3, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [3, 0.1, 3]}}}),
    );
    let at = |img: &image::RgbaImage, x: f32, y: f32| {
        let q = view.project(320, 200, Vec3::new(x, y, 0.0)).unwrap();
        *img.get_pixel(q.x as u32, q.y as u32)
    };
    let open = shoot(&gpu, &[dark(fog.clone()), turned(spot(true))], &view);
    let cone = at(&open, 0.0, 2.0);
    assert!(cone[0] > 30 && cone[0] > cone[2] * 2, "the cone is red: {cone:?}");
    assert!(at(&open, 1.8, 3.6)[0] < 10, "and only a cone");
    let shut = shoot(&gpu, &[dark(fog.clone()), turned(spot(true)), table], &view);
    assert!(at(&shut, 0.0, 2.0)[0] * 3 < cone[0], "the table stops it: {:?}", at(&shut, 0.0, 2.0));

    // Among more lamps than a frame's uniforms hold, one shines in the air as it does alone.
    let own = lamp("own", [0.0, 2.0, 0.0], json!({}));
    let mut crowd = vec![dark(fog.clone()), own.clone()];
    for i in 0..60 {
        crowd.push(lamp(&format!("far{i}"), [i as f32 - 30.0, 2.0, 40.0], json!({"intensity": 1e5})));
    }
    let (alone, among) = (shoot(&gpu, &[dark(fog), own], &view), shoot(&gpu, &crowd, &view));
    assert!(alone.get_pixel(160, 100)[1] > 60, "a glow round the lamp");
    assert!(worst(&alone, &among) <= 1, "differs by {}", worst(&alone, &among));
}

/// Patches drift with the world's clock, and only then is a frame another.
#[test]
fn patches_of_fog_drift() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 1.0, 0.0), 60.0);
    let look = |patches: f32, seconds: f64| {
        let mut w = world(&[
            dark(json!({"ambient_color": [0.8, 0.2, 0.1], "ambient_intensity": 1.0,
                "lit_fog": {"density": 0.1, "patches": patches, "breadth": 3.0, "drift": [1.0, 0.0]}})),
            floor(),
        ]);
        w.insert_resource(velay_core::Time { elapsed: seconds, ..Default::default() });
        Renderer::new(&gpu).capture(&gpu, &w, &view, 200, 120).unwrap()
    };
    assert_eq!(look(0.0, 0.0), look(0.0, 5.0));
    assert_eq!(look(1.0, 5.0), look(1.0, 5.0));
    assert!(worst(&look(1.0, 0.0), &look(1.0, 5.0)) > 8);
}

/// The mirrored view finds the lamps of a crowd as the camera does.
#[test]
fn a_crowd_of_lamps_shines_in_a_planar_mirror() {
    let Some(gpu) = gpu() else { return };
    let view = View::look_at(Vec3::new(0.0, 1.0, 5.0), Vec3::new(0.0, 0.0, -1.0), 50.0);
    let look = |crowd: usize| {
        let mut ops = vec![
            dark(json!({})),
            spawn(
                "pool",
                json!({"MeshRenderer": {"mesh": {"shape": "plane", "size": [8, 8]}, "material": {"base_color": [0.02, 0.02, 0.02, 1.0]}},
                    "Reflection": {"strength": 1.0, "ripple": 0.0}}),
            ),
            spawn(
                "wall",
                json!({"Transform": {"translation": [0, 2, -5]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [8, 4, 1]}}}),
            ),
            lamp("own", [0.0, 1.5, -3.5], json!({})),
        ];
        for i in 0..crowd {
            ops.push(lamp(&format!("far{i}"), [i as f32 - 20.0, 1.0, 60.0], json!({"intensity": 1e6})));
        }
        shoot(&gpu, &ops, &view)
    };
    let (alone, crowd) = (look(0), look(50));
    let below = |img: &image::RgbaImage| (0..320).map(|x| img.get_pixel(x, 120)[0]).max().unwrap();
    assert!(below(&alone) > 40, "the pool shows the lit wall: {}", below(&alone));
    assert!(worst(&alone, &crowd) <= 1, "differs by {}", worst(&alone, &crowd));
}

/// Fog takes the baked light where there is some.
#[test]
fn baked_light_fills_fog() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("velay_fog_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bulb = spawn(
        "bulb",
        json!({"Transform": {"translation": [0, 3, 0]}, "Light": {"kind": "point", "intensity": 30.0, "range": 20.0, "color": [1.0, 0.1, 0.1]}}),
    );
    let probes = spawn(
        "probes",
        json!({"Transform": {"translation": [0, 2, 0]}, "LightProbes": {"size": [8, 4, 8], "spacing": 2.0}}),
    );
    let mut w = world(&[dark(json!({"lit_fog": {"density": 0.1, "lamps": 0.0}})), floor(), bulb, probes]);
    let e = w.find("probes").unwrap();
    let baked = {
        let p = w.get::<velay_core::LightProbes>(e).unwrap();
        let at = Vec3::new(0.0, 2.0, 0.0);
        velay_render::bake_probes(&w, None, &p, at, velay_render::BakeSettings::default(), &|_| false).unwrap()
    };
    std::fs::write(dir.join("fog.probes"), baked.to_bytes()).unwrap();
    let view = View::look_at(Vec3::new(0.0, 2.0, 4.0), Vec3::new(0.0, 2.0, 0.0), 40.0);
    let look = |w: &World| {
        let mut r = Renderer::new(&gpu);
        r.set_asset_root(dir.clone());
        let img = r.capture(&gpu, w, &view, 160, 100).unwrap();
        assert!(r.asset_errors().is_empty(), "{:?}", r.asset_errors());
        *img.get_pixel(80, 20)
    };
    let without = look(&w);
    let p = w.get::<velay_core::LightProbes>(e).unwrap();
    w.insert(e, velay_core::LightProbes { asset: "fog.probes".into(), ..p });
    let with = look(&w);
    std::fs::remove_dir_all(&dir).ok();
    assert!(with[0] > without[0] + 10 && with[0] > with[2] * 2, "{without:?} then {with:?}");
}

/// Where the sun's shadows are traced, so are its shafts.
#[test]
fn traced_shadows_cut_the_sun_out_of_fog() {
    let Some(gpu) = gpu() else { return };
    if !gpu.ray_tracing() {
        return;
    }
    let view = View::look_at(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 2.0, 0.0), 40.0);
    let sun = spawn(
        "sun",
        json!({"Transform": {"rotation": [-0.70710677, 0.0, 0.0, 0.70710677]}, "Light": {"kind": "directional", "intensity": 8.0}}),
    );
    let roof = spawn(
        "roof",
        json!({"Transform": {"translation": [0, 5, 0]}, "MeshRenderer": {"mesh": {"shape": "cube", "size": [60, 0.2, 60]}}}),
    );
    let env =
        dark(json!({"ray_tracing": {"shadows": true}, "lit_fog": {"density": 0.05, "ambient": 0.0, "reach": 25}}));
    let open = shoot(&gpu, &[env.clone(), sun.clone()], &view).get_pixel(160, 100)[1];
    let shut = shoot(&gpu, &[env, sun, roof], &view).get_pixel(160, 100)[1];
    assert!(open > 60 && shut < 5, "{open} in the open, {shut} under a roof");
}

/// A lamp brighter than a half float holds whites its fog out; it doesn't leave black squares in it.
#[test]
fn fog_bears_any_brightness() {
    let Some(gpu) = gpu() else { return };
    let ops = [
        dark(json!({"lit_fog": {"density": 0.5, "ambient": 0.0}})),
        lamp("sun", [0.0, 2.0, 0.0], json!({"intensity": 1e9, "range": 30.0})),
        spawn(
            "portal",
            json!({"FogVolume": {"glow": [1e30, 1e30, 1e30], "density": 1e30}, "Transform": {"translation": [3.0, 1.0, 0.0]}}),
        ),
    ];
    let shot = shoot(&gpu, &ops, &above());
    let darkest = shot.pixels().map(|p| p.0[0].min(p.0[1]).min(p.0[2])).min().unwrap();
    assert!(darkest > 200, "{darkest}");
}
