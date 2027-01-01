//! `ai.map`: what an agent asks to see where characters can go, and whether there is a way.

use crate::nav::{NavMap, Path, Profile};
use crate::space::{Space, Through, Traveller};
use crate::{NavAgent, find, place};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use glam::{Vec2, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use velay_core::{ExtContext, Extension, ToolDef, World};

/// The `ai.*` engine methods.
#[derive(Default)]
pub struct Ai;

/// A name or a place.
#[derive(Deserialize)]
#[serde(untagged)]
enum Spot {
    At([f32; 3]),
    Of(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
struct MapParams {
    from: Option<Spot>,
    to: Option<Spot>,
    agent: Option<String>,
    radius: Option<f32>,
    height: Option<f32>,
    center: Option<[f32; 2]>,
    size: f32,
    image: bool,
}

impl Default for MapParams {
    fn default() -> Self {
        MapParams {
            from: None,
            to: None,
            agent: None,
            radius: None,
            height: None,
            center: None,
            size: 60.0,
            image: true,
        }
    }
}

const ABOUT: &str = "See where characters can walk on the trunk world, and whether there is a way from one place to \
another. Returns a map from above ([x, z], +x right, +z down; grey is walkable, lighter is higher, red can't be reached from \
`from`, orange costs more, blue is the way) with {way: {complete, length, points}, walkable_m2, reachable_m2}. Nothing has to be \
baked: characters walk on whatever has a Collider or RigidBody and stays put.\n\
Components for characters that act by themselves (world_schema has every field):\n\
NavAgent {target:name or goal:[x,y,z], speed, stop_distance, radius, height, step_height, max_slope_deg, face:name, avoid, priority} walks there \
around walls and other agents; put it with a CharacterController for gravity and collisions, or alone for cheap crowds. through:\"air\" flies and \"water\" swims, \
round what is solid in every direction (alone, without a CharacterController). State in NavState; \
events nav_arrived, nav_blocked, nav_stuck. NavArea {size, cost, blocked} on mud, fire or a shut door. NavLink {to:[dx,dy,dz], two_way} is a jump or a drop.\n\
Senses {notices:[names or tags], sight, fov_deg, hearing, memory_seconds} sees and hears; state in Awareness; events spotted, lost, heard; \
emit an event `noise` {at, radius} to be heard.\n\
Brain {tree, like:name (share another's tree), memory} is a behavior tree. Nodes: {sequence:[..]}, {selector:[..]}, {parallel:[..]}, {race:[..]}, {random:[..]}, \
{not:n}, {always:n}, {repeat:{times, do}}, {cooldown:{seconds, do}}, {limit:{seconds, do}}, {named:{name, do}}; conditions \"sees\", \"knows\", \
{hears:{within_seconds}}, {near:{to, within}}, {event:{kind, about}}, {check:{entity, component, field, is:eq|ne|lt|le|gt|ge|exists|missing, value}}, {chance:0..1}; \
actions {move_to:{to, within, speed, face}}, {flee:{from, distance}}, {wander:{radius, around}}, {patrol:{points, wait}}, {circle:{around, distance}}, \
{face:place}, {wait:{seconds, up_to}}, \"stop\", {emit:{event, data}}, {set:{entity, component, value}} (patches), {add:{entity, component, field, amount, min, max}}, \
{remember:{key:value}}, {forget:key}, {despawn:name}. Places: [x,y,z], a name, $target, $last_seen, $noise, $home, $key. What it is doing is in BrainState.doing. Example guard: \
{\"selector\":[{\"sequence\":[\"sees\",{\"move_to\":{\"to\":\"$target\",\"within\":1.5}},{\"cooldown\":{\"seconds\":1,\"do\":{\"add\":{\"entity\":\"$target\",\"component\":\"Health\",\"field\":\"hp\",\"amount\":-10}}}}]},\
{\"sequence\":[\"knows\",{\"move_to\":{\"to\":\"$last_seen\"}},{\"wait\":{\"seconds\":2}}]},{\"patrol\":{\"points\":[[0,0,0],[8,0,0]],\"wait\":1}}]}";

impl Extension for Ai {
    fn namespace(&self) -> &str {
        "ai"
    }

    fn tools(&self) -> Vec<ToolDef> {
        let spot = |what: &str| json!({"description": what});
        vec![ToolDef::new(
            "ai.map",
            ABOUT,
            json!({"type": "object", "properties": {
                "from": spot("Where the way starts: an entity's name or [x, y, z]"),
                "to": spot("Where it should lead: an entity's name or [x, y, z]"),
                "agent": {"type": "string", "description": "Map for the size of this entity's NavAgent (default: `from`'s, or a person's)"},
                "radius": {"type": "number", "description": "Map for a walker this wide instead (half its width, metres)"},
                "height": {"type": "number", "description": "and this tall"},
                "center": {"type": "array", "items": {"type": "number"}, "description": "[x, z] the map is centred on (default: the way, or the ground's middle)"},
                "size": {"type": "number", "description": "Width of the map in metres, at most 200, or less for a small walker (default 60)"},
                "image": {"type": "boolean", "description": "false leaves the picture out"}
            }, "additionalProperties": false}),
        )]
    }

    fn call(&mut self, ctx: ExtContext<'_>, method: &str, params: Value) -> Result<Value> {
        match method {
            "ai.map" => {
                let p: MapParams = serde_json::from_value(params).context("bad params for ai.map")?;
                map(&mut ctx.trunk.world.clone(), p)
            }
            _ => bail!("unknown method {method:?}; the ai namespace has ai.map"),
        }
    }
}

fn map(world: &mut World, p: MapParams) -> Result<Value> {
    velay_sim::physics::physics_sync(world);
    let mut nav = NavMap::default();
    nav.update(world);
    let spot = |s: &Option<Spot>| -> Result<Option<Vec3>> {
        Ok(match s {
            None => None,
            Some(Spot::At(v)) => Some(Vec3::from_array(*v)),
            Some(Spot::Of(n)) => Some(place(world, find(world, n).with_context(|| format!("no entity {n:?}"))?).2),
        })
    };
    let (from, to) = (spot(&p.from)?, spot(&p.to)?);
    let who = match (&p.agent, &p.from) {
        (Some(n), _) => {
            let e = find(world, n).with_context(|| format!("no entity {n:?}"))?;
            Some(world.get::<NavAgent>(e).with_context(|| format!("{n:?} has no NavAgent"))?)
        }
        (None, Some(Spot::Of(n))) => find(world, n).and_then(|e| world.get::<NavAgent>(e)),
        _ => None,
    };
    let mut agent = who.unwrap_or_default();
    agent.radius = p.radius.unwrap_or(agent.radius);
    agent.height = p.height.unwrap_or(agent.height);
    let profile: Profile = agent.profile();
    let Some((lo, hi)) = nav.extent() else {
        bail!(
            "nothing to walk on: give the ground a Collider {{}} (or a fixed RigidBody); characters walk on what is solid and stays put"
        );
    };

    // (Whole centimetres: a float's last digits are only noise to read.)
    let round = |v: f32| (v as f64 * 100.0).round() / 100.0;
    let mut out = json!({"radius": round(agent.radius), "height": round(agent.height)});
    let mut line: Vec<Vec3> = Vec::new();
    if let (Some(a), Some(b)) = (from, to) {
        let found = if agent.through == Through::Ground {
            nav.path(profile, a, b)
        } else {
            // (The map itself is of the ground, whoever asks.)
            let who = Traveller { through: agent.through, radius: agent.radius, layers: 1, collides_with: u32::MAX };
            let way = Space::new(world).seen_by(world, who).and_then(|s| s.way(a, b));
            way.map(|w| Path { points: w.points, complete: w.complete, length: w.length })
        };
        out["way"] = match found {
            Some(w) => {
                line.push(a);
                line.extend(w.points.iter().map(|q| Vec3::from_array(q.at)));
                let points: Vec<Value> = w
                    .points
                    .iter()
                    .map(|q| match q.leap {
                        true => json!({"at": q.at.map(round), "leap": true}),
                        false => json!({"at": q.at.map(round)}),
                    })
                    .collect();
                json!({"complete": w.complete, "length": round(w.length), "points": points})
            }
            None if agent.through != Through::Ground => {
                json!({"complete": false, "why": "there is no room for it at `from` (one that swims needs a WaterBody there)"})
            }
            None => json!({"complete": false, "why": match nav.nearest(profile, a, 2.5) {
                None => "there is no ground to stand on at `from`",
                Some(_) => "there is no ground to stand on at `to`",
            }}),
        };
    }

    let cell = profile.cell();
    // (A small walker's cells are small: no more of them than a person's widest map has.)
    let size = p.size.clamp(2.0, (2000.0 * cell).min(200.0));
    let middle = match (p.center, line.first().zip(line.last()), from) {
        (Some(c), ..) => Vec2::from_array(c).clamp(Vec2::splat(-1e6), Vec2::splat(1e6)),
        (_, Some((a, b)), _) => (Vec2::new(a.x, a.z) + Vec2::new(b.x, b.z)) * 0.5,
        (_, _, Some(a)) => Vec2::new(a.x, a.z),
        // (Endless ground has no useful middle: the world's origin, then.)
        _ if (hi - lo).max_element() > 2000.0 => Vec2::ZERO,
        _ => (lo + hi) * 0.5,
    };
    let (min, max) = (middle - size * 0.5, middle + size * 0.5);
    let (mut walkable, mut reachable) = (0u64, 0u64);
    let mut floors: Vec<(f32, f32, f32, f32, bool)> = Vec::new();
    nav.survey(profile, min, max, from, &mut |x, z, y, cost, joined| {
        if x >= min.x && x < max.x && z >= min.y && z < max.y {
            walkable += 1;
            reachable += joined as u64;
            floors.push((x, z, y, cost, joined));
        }
    });
    let area = |n: u64| round(n as f32 * cell * cell);
    out["walkable_m2"] = json!(area(walkable));
    if from.is_some() {
        out["reachable_m2"] = json!(area(reachable));
    }
    out["shows"] = json!({"min": min.to_array(), "max": max.to_array()});
    if !p.image {
        return Ok(out);
    }

    const SIDE: u32 = 720;
    let scale = SIDE as f32 / size;
    let mut img = image::RgbImage::from_pixel(SIDE, SIDE, image::Rgb([24, 26, 30]));
    let (low, high) = floors.iter().fold((f32::MAX, f32::MIN), |(l, h), f| (l.min(f.2), h.max(f.2)));
    // Lowest first, so that the upper storey is drawn over the lower.
    floors.sort_by(|a, b| a.2.total_cmp(&b.2));
    let at = |x: f32, z: f32| ((x - min.x) * scale, (z - min.y) * scale);
    let dot = |img: &mut image::RgbImage, x: f32, y: f32, r: f32, c: [u8; 3]| {
        for v in (y - r).floor() as i64..(y + r).ceil() as i64 {
            for u in (x - r).floor() as i64..(x + r).ceil() as i64 {
                if u >= 0 && v >= 0 && u < SIDE as i64 && v < SIDE as i64 {
                    img.put_pixel(u as u32, v as u32, image::Rgb(c));
                }
            }
        }
    };
    for &(x, z, y, cost, joined) in &floors {
        let up = if high - low > 0.05 { (y - low) / (high - low) } else { 0.5 };
        let light = 95.0 + 105.0 * up;
        let tint = match (joined, cost > 1.0) {
            (false, _) => [1.0, 0.38, 0.36],
            (_, true) => [1.0, 0.68, 0.3],
            _ => [0.95, 1.0, 0.97],
        };
        let (u, v) = at(x, z);
        dot(&mut img, u, v, (cell * scale * 0.5).max(0.5), tint.map(|t: f32| (t * light) as u8));
    }
    for w in line.windows(2) {
        let n = (w[0].distance(w[1]) * scale).ceil().max(1.0) as u32;
        for i in 0..=n {
            let q = w[0].lerp(w[1], i as f32 / n as f32);
            let (u, v) = at(q.x, q.z);
            dot(&mut img, u, v, 1.5, [70, 150, 255]);
        }
    }
    for (q, c) in [(from, [80, 230, 120]), (to, [255, 220, 70])] {
        if let Some(q) = q {
            let (u, v) = at(q.x, q.z);
            dot(&mut img, u, v, 5.0, c);
        }
    }
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png)?;
    let text = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    out["images"] = json!([{"png_base64": text, "name": "map"}]);
    out["width"] = json!(SIDE);
    out["height_px"] = json!(SIDE);
    Ok(out)
}
