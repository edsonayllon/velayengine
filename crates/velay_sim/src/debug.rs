//! `physics.debug`: what the physics world thinks about one entity, as JSON an agent can read.
//! Its body and collider, every collider near it with the distance and contact normal between
//! them, and for characters the controller settings, the last state and what the ground probe
//! sees under the feet. Built for questions like "why won't the player move here?".

use crate::character::{CharacterController, CharacterState, ground_ray};
use crate::physics::{BodyKind, PhysicsState};
use crate::util::{gq, gv, rv};
use glam::Vec3;
use rapier3d::prelude::{ColliderHandle, QueryFilter};
use serde_json::{Value, json};
use velay_core::{EntityId, World};

fn r3(v: Vec3) -> [f32; 3] {
    let r = |x: f32| (x * 1e4).round() / 1e4;
    [r(v.x), r(v.y), r(v.z)]
}

fn shape_name(c: &rapier3d::geometry::Collider) -> String {
    format!("{:?}", c.shape().shape_type()).to_lowercase()
}

/// Reports the physics state around `e`: its body, its collider(s), colliders whose bounds come
/// within `radius` meters (nearest first, at most `limit`), contacts with them, and for a
/// character the controller, state and ground under it.
///
/// Uses the world's live [`PhysicsState`] (a play session's); a world that has never stepped
/// gets one built from its components on a copy, so trunk and branch worlds work too.
pub fn debug_report(world: &World, e: EntityId, radius: f32, limit: usize) -> Value {
    let built;
    let (w, st): (&World, &PhysicsState) = match world.resource::<PhysicsState>() {
        Some(st) => (world, st),
        None => {
            let mut copy = world.clone();
            crate::physics::physics_sync(&mut copy);
            built = copy;
            (&built, built.resource::<PhysicsState>().expect("physics_sync inserts the state"))
        }
    };
    let name = |e: EntityId| w.name(e).map(String::from);
    let mine: Vec<ColliderHandle> = st
        .rapier
        .colliders
        .iter()
        .filter(|(_, c)| c.user_data as u64 == e.0 || st.body_handle(e).is_some_and(|b| c.parent() == Some(b)))
        .map(|(h, _)| h)
        .collect();

    let mut out = json!({
        "entity": e,
        "name": name(e),
        "live": world.resource::<PhysicsState>().is_some(),
    });
    if let Some(b) = st.bodies.get(&e) {
        let body = st.rapier.bodies.get(b.handle);
        out["body"] = json!({
            "kind": match b.kind { BodyKind::Dynamic => "dynamic", BodyKind::Fixed => "fixed", BodyKind::Kinematic => "kinematic" },
            "position": body.map(|x| r3(gv(x.translation()))),
            "rotation": body.map(|x| gq(*x.rotation()).to_array()),
            "linvel": body.map(|x| r3(gv(x.linvel()))),
            "sleeping": body.map(|x| x.is_sleeping()),
        });
    }
    out["colliders"] = json!(
        mine.iter()
            .filter_map(|h| st.rapier.colliders.get(*h))
            .map(|c| {
                let a = c.compute_aabb();
                json!({"shape": shape_name(c), "sensor": c.is_sensor(), "aabb_min": r3(gv(a.mins)), "aabb_max": r3(gv(a.maxs)),
                       "position": r3(gv(c.position().translation))})
            })
            .collect::<Vec<_>>()
    );
    if mine.is_empty() {
        out["note"] = json!(
            "no collider: add Collider, RigidBody or CharacterController (physics.debug lists nearby colliders anyway)"
        );
    }

    // Nearby colliders: anything whose bounds come within `radius` of this entity's bounds (or of
    // its transform when it has no collider), with the exact shape-to-shape distance when known.
    let own = mine.first().and_then(|h| st.rapier.colliders.get(*h));
    let center = match own {
        Some(c) => gv(c.compute_aabb().center()),
        None => w.get::<velay_core::Transform>(e).map(|t| t.translation).unwrap_or_default(),
    };
    let mut near: Vec<(f32, Value)> = Vec::new();
    for (h, c) in st.rapier.colliders.iter() {
        if mine.contains(&h) {
            continue;
        }
        let a = c.compute_aabb();
        let (lo, hi) = (gv(a.mins), gv(a.maxs));
        let reach = match own {
            Some(o) => {
                let oa = o.compute_aabb();
                let gap = (lo - gv(oa.maxs)).max(gv(oa.mins) - hi).max(Vec3::ZERO);
                gap.length()
            }
            None => (center.clamp(lo, hi) - center).length(),
        };
        if reach > radius {
            continue;
        }
        let other = EntityId(c.user_data as u64);
        let mut row = json!({
            "entity": other, "name": name(other), "shape": shape_name(c), "sensor": c.is_sensor(),
            "aabb_min": r3(lo), "aabb_max": r3(hi), "bounds_gap": (reach * 1e4).round() / 1e4,
        });
        let mut key = reach;
        if let Some(o) = own {
            match rapier3d::parry::query::contact(o.position(), o.shape(), c.position(), c.shape(), radius) {
                Ok(Some(ct)) => {
                    key = ct.dist;
                    row["distance"] = json!((ct.dist * 1e5).round() / 1e5);
                    row["normal"] = json!(r3(-gv(ct.normal1)));
                    row["point"] = json!(r3(gv(ct.point2)));
                    row["touching"] = json!(ct.dist <= 0.03);
                    row["penetrating"] = json!(ct.dist < 0.0);
                }
                Ok(None) => row["distance"] = json!(format!("> {radius}")),
                Err(_) => row["distance"] = json!("unsupported shape pair (bounds_gap is the bounding-box gap)"),
            }
        }
        near.push((key, row));
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total = near.len();
    out["nearby"] = json!(near.into_iter().take(limit).map(|(_, r)| r).collect::<Vec<_>>());
    out["nearby_total"] = json!(total);

    if let Some(cc) = w.get::<CharacterController>(e) {
        out["controller"] = serde_json::to_value(&cc).unwrap_or_default();
        out["state"] = serde_json::to_value(w.get::<CharacterState>(e).unwrap_or_default()).unwrap_or_default();
        if let Some(o) = own {
            let mut filter = QueryFilter::new().exclude_sensors();
            if let Some(b) = st.body_handle(e) {
                filter = filter.exclude_rigid_body(b);
            }
            let qp = st.rapier.query_pipeline_with_filter(filter);
            let ground = ground_ray(&qp, o.shape(), o.position());
            let bottom = gv(o.compute_aabb().mins).y;
            let ray = rapier3d::prelude::Ray::new(rv(center), rv(Vec3::NEG_Y));
            let under = qp.cast_ray(&ray, 100.0, true).and_then(|(h, t)| Some((st.collider_entity(h)?, t)));
            out["ground"] = json!({
                "probe": ground.map(|(dy, n)| json!({
                    "correction": (dy * 1e5).round() / 1e5,
                    "normal": r3(n),
                    "slope_deg": (n.y.clamp(-1.0, 1.0).acos().to_degrees() * 10.0).round() / 10.0,
                    "walkable": n.y >= cc.max_slope_deg.to_radians().cos(),
                })),
                "feet_y": (bottom * 1e5).round() / 1e5,
                "below": under.map(|(g, t)| json!({"entity": g, "name": name(g), "distance_from_center": (t * 1e4).round() / 1e4})),
                "note": "correction: meters the controller moves the feet to sit one 2 cm skin above the ground (negative = ground below)",
            });
            if cc.disabled {
                out["warnings"] = json!(["CharacterController.disabled is true: input is ignored"]);
            }
        }
    }
    out
}
