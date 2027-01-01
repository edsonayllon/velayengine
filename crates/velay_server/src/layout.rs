//! `layout.make`: carries out the rules of a `Layout`.

use crate::engine::{Engine, Target};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use velay_core::{EntityId, EntityRef, FromLayout, Layout, Parent, World};

/// What a layout made that is still there and still its own, and all that hangs on it, those that hang on others
/// first.
fn made_before(world: &World, e: EntityId) -> Vec<EntityId> {
    let parents = world.view::<Parent>();
    let mut all: Vec<EntityId> = (world.view::<FromLayout>().entities().iter().copied())
        .filter(|m| parents.get(*m).is_some_and(|p| p.entity == e))
        .collect();
    all.sort_unstable();
    let mut known: BTreeSet<EntityId> = all.iter().copied().collect();
    let mut from = 0;
    while from < all.len() {
        let above: BTreeSet<EntityId> = all[from..].iter().copied().collect();
        from = all.len();
        let mut next: Vec<EntityId> =
            parents.iter().filter(|(c, p)| above.contains(&p.entity) && !known.contains(c)).map(|(c, _)| c).collect();
        next.sort_unstable();
        known.extend(&next);
        all.extend(next);
    }
    all.reverse();
    all
}

/// Sets a field of one of `components`, which begins empty if it isn't there.
fn fill(components: &mut Map<String, Value>, name: &str, field: &str, value: Value) -> Result<()> {
    let of = components.entry(name).or_insert_with(|| json!({}));
    let Some(of) = of.as_object_mut() else { bail!("{name} is an object of its fields, not {of}") };
    of.insert(field.into(), value);
    Ok(())
}

impl Engine {
    /// `layout.make {entity, seed?, steps?, dry_run?, branch?}`.
    pub(crate) fn layout_make(&self, p: Value) -> Result<Value> {
        let t: Target = serde_json::from_value(p.clone())?;
        if t.session.is_some() {
            bail!("a layout is made in the world itself or a branch of it, not in a play session");
        }
        let world = self.clone_world(&t)?;
        let which = p.get("entity").context("entity: which one has the Layout, or is to have it?")?;
        let r: EntityRef = serde_json::from_value(which.clone()).context("entity is a name or an id")?;
        let e = world.resolve(&r)?;
        let name = world.name(e).map_or_else(|| e.to_string(), String::from);
        let mut layout = world.get::<Layout>(e).unwrap_or_default();
        if let Some(s) = p.get("steps") {
            layout.steps = serde_json::from_value(s.clone()).context("steps")?;
        }
        if let Some(s) = p.get("seed") {
            layout.seed = serde_json::from_value(s.clone()).context("seed is a whole number")?;
        }
        if layout.steps.is_empty() {
            bail!("{name} has no Layout with steps: give steps, each {{id, places, put}}");
        }
        for s in &layout.steps {
            for file in s.put.iter().flat_map(|p| [&p.level, &p.mesh]).filter(|f| !f.is_empty()) {
                let root = self.project.as_ref().map(|p| p.root.as_path());
                if velay_assets::file_stamp(&velay_assets::resolve(root, file)).is_none() {
                    bail!("step {:?} puts down {file}, which isn't there", s.id);
                }
            }
        }
        let places = velay_core::layout::plan(&world, e, &layout).map_err(|why| anyhow::anyhow!("{name}: {why}"))?;
        let mut count: BTreeMap<&str, [usize; 2]> = BTreeMap::new();
        for s in &layout.steps {
            count.insert(&s.id, [0, 0]);
        }
        let old = made_before(&world, e);
        let gone: BTreeSet<EntityId> = old.iter().copied().collect();
        let at = |step: &str| format!("step {step:?}");
        let mut ops: Vec<Value> = old.iter().map(|e| json!({"op": "despawn", "entity": e})).collect();
        ops.push(json!({"op": "set", "entity": e, "component": "Layout", "value": layout}));
        for place in &places {
            let step = &layout.steps[place.step];
            let n = count.entry(&step.id).or_default();
            n[0] += 1;
            let Some(put) = place.put.map(|i| &step.put[i]) else { continue };
            n[1] += 1;
            let mut components: Map<String, Value> = put.components.clone();
            if !put.level.is_empty() {
                fill(&mut components, "LevelInstance", "level", json!(put.level)).with_context(|| at(&step.id))?;
            }
            if !put.mesh.is_empty() {
                fill(&mut components, "MeshRenderer", "mesh", json!({"asset": put.mesh}))
                    .with_context(|| at(&step.id))?;
            }
            components.insert("Transform".into(), serde_json::to_value(place.transform)?);
            components.insert("Parent".into(), json!({"entity": e}));
            components.insert("FromLayout".into(), json!({"step": step.id}));
            // (One kept from before, changed by hand, keeps its name.)
            let mut called = format!("{name}/{}_{}", step.id, place.nth + 1);
            while world.find(&called).is_some_and(|o| !gone.contains(&o)) {
                called.push('b');
            }
            ops.push(json!({"op": "spawn", "name": called, "components": components}));
        }
        let steps: Vec<Value> = layout
            .steps
            .iter()
            .map(|s| json!({"id": s.id, "places": count[s.id.as_str()][0], "made": count[s.id.as_str()][1]}))
            .collect();
        let mut out = json!({"entity": name, "steps": steps, "replaced": old.len()});
        if p.get("dry_run").and_then(Value::as_bool) == Some(true) {
            let at: Vec<Value> = places
                .iter()
                .map(|p| json!({"step": layout.steps[p.step].id, "at": p.transform.translation.to_array()}))
                .take(200)
                .collect();
            out["places"] = json!(at);
            return Ok(out);
        }
        let mut batch = json!({"ops": ops});
        for k in ["branch", "author", "override"] {
            if let Some(v) = p.get(k) {
                batch[k] = v.clone();
            }
        }
        let applied = self.call("world.apply_ops", batch)?;
        out["ops"] = applied["applied"].clone();
        Ok(out)
    }
}
