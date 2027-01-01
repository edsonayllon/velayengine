//! Soft shadows and dim corners by distance fields (`RayTracing::fields`), held against the same by rays.

mod common;
use common::*;
use image::RgbaImage;
use serde_json::{Value, json};
use velay_core::World;
use velay_core::ops::apply_batch;
use velay_render::{Gpu, Renderer, View};

fn world(ray_tracing: Value, things: &Value) -> World {
    let mut w = World::new();
    let mut ops: Vec<velay_core::Op> = serde_json::from_value(json!([
        {"op": "spawn", "components": {"Environment": {"ray_tracing": ray_tracing, "exposure": 0.8}}},
        {"op": "spawn", "components": {"Transform": {"rotation": [-0.36, 0.42, 0.18, 0.81]},
            "Light": {"kind": "directional", "intensity": 3, "cast_shadows": true}}},
        {"op": "spawn", "components": {"Transform": {},
            "MeshRenderer": {"mesh": {"shape": "plane", "size": [30, 30]}, "material": {"base_color": [0.8, 0.8, 0.8, 1]}}}}
    ]))
    .unwrap();
    ops.extend(serde_json::from_value::<Vec<velay_core::Op>>(things.clone()).unwrap());
    apply_batch(&mut w, &ops).unwrap();
    w
}

fn thing(mesh: Value, at: [f32; 3], more: Value) -> Value {
    let mut t = json!({"translation": at});
    t.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    json!({"op": "spawn", "components": {"Transform": t,
        "MeshRenderer": {"mesh": mesh, "material": {"base_color": [0.8, 0.75, 0.7, 1]}}}})
}

fn things() -> Value {
    json!([
        thing(json!({"shape": "cube", "size": [1, 2, 1]}), [-2.5, 1.0, 0.0], json!({"rotation": [0, 0.3, 0, 0.954]})),
        thing(json!({"shape": "sphere", "radius": 0.6}), [-0.7, 0.9, 0.3], json!({})),
        thing(json!({"shape": "cylinder", "radius": 0.4, "height": 1.6}), [1.0, 0.8, -0.4], json!({})),
        thing(
            json!({"shape": "torus", "radius": 0.6, "tube": 0.15}),
            [2.4, 1.0, 0.6],
            json!({"rotation": [0.6, 0, 0, 0.8]})
        ),
        thing(json!({"shape": "cone", "radius": 0.5, "height": 1.4}), [0.4, 0.7, 1.6], json!({})),
        // A table: a thin top on thin legs, stretched.
        thing(
            json!({"shape": "cylinder", "radius": 0.5, "height": 0.05}),
            [-1.4, 0.7, 2.0],
            json!({"scale": [1.3, 1, 1]})
        ),
        thing(json!({"shape": "cylinder", "radius": 0.04, "height": 0.7}), [-1.4, 0.35, 2.0], json!({}))
    ])
}

fn shot(g: &Gpu, r: &mut Renderer, w: &World, name: &str) -> RgbaImage {
    let view = View::look_at(glam::Vec3::new(2.5, 4.0, 7.5), glam::Vec3::new(-0.2, 0.5, 0.4), 42.0);
    let img = r.capture(g, w, &view, 480, 300).unwrap();
    img.save(out_dir().join(format!("fields_{name}.png"))).unwrap();
    img
}

fn apart(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let d: u64 = a.pixels().zip(b.pixels()).map(|(a, b)| a.0[1].abs_diff(b.0[1]) as u64).sum();
    d as f64 / (a.width() * a.height()) as f64
}

#[test]
fn soft_shadows_are_those_that_rays_find() {
    let Some(g) = gpu() else { return };
    let mut r = Renderer::new(&g);
    let soft = |fields: &str| json!({"shadows": true, "sun_size_deg": 5, "shadow_rays": if fields == "never" { 16 } else { 4 }, "resolution": 1, "fields": fields});
    let maps = shot(&g, &mut r, &world(json!({}), &things()), "sun_maps");
    let fields = shot(&g, &mut r, &world(soft("always"), &things()), "sun_fields");
    assert_eq!(r.stats.field_instances, 8);
    if !g.ray_tracing() {
        return;
    }
    let rays = shot(&g, &mut r, &world(soft("never"), &things()), "sun_rays");
    let (by_fields, by_maps) = (apart(&fields, &rays), apart(&maps, &rays));
    println!("from the rays' picture: fields {by_fields:.2}, shadow maps {by_maps:.2}");
    assert!(by_fields < by_maps * 0.65, "{by_fields} against {by_maps}");
}

#[test]
fn corners_are_as_dim_as_rays_find_them() {
    let Some(g) = gpu() else { return };
    let mut r = Renderer::new(&g);
    let dim =
        |fields: &str, ao: f32| json!({"ao": ao, "ao_radius": 1.0, "ao_rays": 8, "resolution": 1, "fields": fields});
    let none = shot(&g, &mut r, &world(json!({}), &things()), "dim_none");
    let fields = shot(&g, &mut r, &world(dim("always", 1.0), &things()), "dim_fields");
    if !g.ray_tracing() {
        return;
    }
    let rays = shot(&g, &mut r, &world(dim("never", 1.0), &things()), "dim_rays");
    let (by_fields, by_none) = (apart(&fields, &rays), apart(&none, &rays));
    println!("from the rays' picture: fields {by_fields:.2}, none {by_none:.2}");
    assert!(by_fields < by_none * 0.5, "{by_fields} against {by_none}");
}

/// What the rays still do is done beside it, and a catcher, a fog and a lake read the same shadow.
#[test]
fn fields_go_with_all_that_reads_the_suns_light() {
    let Some(g) = gpu() else { return };
    let mut r = Renderer::new(&g);
    let with = |fields: &str| {
        let mut more = things();
        more.as_array_mut().unwrap().extend([
            json!({"op": "spawn", "components": {"Transform": {"translation": [5, 0.05, 2]},
                "WaterBody": {"size": [3, 3]}}}),
            json!({"op": "spawn", "components": {"Transform": {"translation": [0, 0.02, 5]},
                "MeshRenderer": {"mesh": {"shape": "plane", "size": [4, 2]}, "material": {"shadow_catcher": 0.6}}}}),
        ]);
        let mut w = world(
            json!({"shadows": true, "ao": 0.8, "reflections": 1, "bounce": 1, "lamps": true, "fields": fields}),
            &more,
        );
        let e = w.view::<velay_core::Environment>().iter().next().unwrap().0;
        let mut env = w.get::<velay_core::Environment>(e).unwrap();
        env.lit_fog = Some(Default::default());
        w.insert(e, env);
        w
    };
    let fields = shot(&g, &mut r, &with("always"), "all");
    assert!(r.stats.field_instances >= 8);
    let other = shot(&g, &mut r, &with("never"), "all_rays");
    let d = apart(&fields, &other);
    assert!(d < 4.0, "{d}");
}
