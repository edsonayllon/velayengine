//! `level.save` and `level.partition`: parts of the world into files that `LevelInstance`s put back.

use crate::engine::{CameraSpec, Engine, Target};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::PathBuf;
use velay_core::glam::Vec3;
use velay_core::{EntityId, EntityRef, World, place_of};
use velay_sim::levels::{Level, cut_up, id_in, instance_of, names_in};

impl Engine {
    /// The target's world as someone looking through `specs` (its own camera, for none) finds it: a world that
    /// isn't running has no system to bring in its levels, so they are brought in here.
    pub(crate) fn scene(&self, t: &Target, specs: &[CameraSpec]) -> Result<World> {
        self.with_levels(t, |w| Self::views(w, specs).map_or(Vec::new(), |v| v.iter().map(|v| v.eye).collect()))
    }

    /// The target's world with every level that may be in it, however far off: for what is worked out of the
    /// whole of it, as a bake is.
    pub(crate) fn whole_scene(&self, t: &Target) -> Result<World> {
        self.with_levels(t, |_| Vec::new())
    }

    /// For a bake, which writes to the world what it finds: that `e` is in the world itself, and not only while
    /// its level is.
    pub(crate) fn not_from_level(t: &Target, world: &World, e: EntityId) -> Result<()> {
        // (In a running game what a level brought is as real as the rest.)
        match world.get::<velay_sim::FromLevel>(e).filter(|_| t.session.is_none()) {
            Some(f) => bail!(
                "{} comes from the level of {} and can't be baked there: put it in the world itself, or bake it before level.save",
                world.name(e).map_or_else(|| e.to_string(), String::from),
                world.name(f.instance).map_or_else(|| f.instance.to_string(), String::from),
            ),
            None => Ok(()),
        }
    }

    fn with_levels(&self, t: &Target, eyes: impl Fn(&World) -> Vec<Vec3>) -> Result<World> {
        let mut world = self.clone_world(t)?;
        // (A game without the simulation doesn't know them yet.)
        world.register::<velay_sim::LevelInstance>();
        world.register::<velay_sim::FromLevel>();
        if t.session.is_none() && !world.view::<velay_sim::LevelInstance>().is_empty() {
            if let Some(p) = &self.project {
                world.insert_resource(velay_core::AssetRoot(p.root.clone()));
            }
            let eyes = eyes(&world);
            velay_sim::bring_in_levels(&mut world, &eyes);
        }
        Ok(world)
    }

    fn refs(world: &World, v: Option<&Value>) -> Result<Vec<EntityId>> {
        let refs: Vec<EntityRef> = match v {
            Some(v) => serde_json::from_value(v.clone()).context("entities are a list of names or ids")?,
            None => Vec::new(),
        };
        Ok(refs.iter().map(|r| world.resolve(r)).collect::<Result<_, _>>()?)
    }

    /// A project path a level may be written to: one that goes with an exported game, and where no file is unless
    /// `p` says `overwrite`.
    fn level_path(&self, p: &Value, path: &str) -> Result<PathBuf> {
        let project = self.project.as_ref().context("levels are files of a project; there is none here")?;
        // (An export leaves out what begins with a dot.)
        let plain = |c: &str| !c.is_empty() && !c.starts_with('.') && !c.contains(['\\', ':']);
        if !path.starts_with("assets/") || !path.split('/').all(plain) || !path.ends_with(".json") {
            bail!("a level is kept in the project's assets, at a path like assets/levels/house.json, not at {path:?}");
        }
        let file = project.root.join(path);
        if file.exists() && p.get("overwrite").and_then(Value::as_bool) != Some(true) {
            bail!(
                "{path} is there already, and undo doesn't bring a file back: choose another path or name, or say \
                 overwrite: true if nothing needs what it holds"
            );
        }
        Ok(file)
    }

    /// Commits `ops` as `world.apply_ops` would, after writing `files`; if they are refused the
    /// files are as they were.
    fn swap_in(&self, p: &Value, files: &[(PathBuf, String)], ops: Vec<Value>) -> Result<Value> {
        let before: Vec<Option<Vec<u8>>> = files.iter().map(|(f, _)| std::fs::read(f).ok()).collect();
        let write = || -> Result<Value> {
            for (f, text) in files {
                if let Some(dir) = f.parent() {
                    std::fs::create_dir_all(dir).with_context(|| format!("can't make {}", dir.display()))?;
                }
                std::fs::write(f, text).with_context(|| format!("can't write {}", f.display()))?;
            }
            if ops.is_empty() {
                return Ok(json!({}));
            }
            let mut batch = json!({"ops": ops});
            for k in ["branch", "author", "override"] {
                if let Some(v) = p.get(k) {
                    batch[k] = v.clone();
                }
            }
            self.call("world.apply_ops", batch)
        };
        write().inspect_err(|_| {
            for ((f, _), was) in files.iter().zip(before) {
                // Only what this call wrote is put back.
                let _ = match was {
                    Some(bytes) => std::fs::write(f, bytes),
                    None => std::fs::remove_file(f),
                };
            }
        })
    }

    /// What a branch's files are told from the trunk's by: the trunk goes on reading its own.
    fn of_branch(t: &Target) -> String {
        let plain = |b: &String| b.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
        t.branch.as_ref().map(plain).map_or(String::new(), |b: String| format!("-{b}"))
    }

    fn no_session(p: &Value) -> Result<Target> {
        let t: Target = serde_json::from_value(p.clone())?;
        if t.session.is_some() {
            bail!("levels are made from the world itself or a branch of it, not from a play session");
        }
        Ok(t)
    }

    /// `level.save {entities, path?, name?, origin?, near?, replace?, overwrite?, branch?}`.
    pub(crate) fn level_save(&self, p: Value) -> Result<Value> {
        let t = Self::no_session(&p)?;
        let world = self.clone_world(&t)?;
        let chosen = Self::refs(&world, p.get("entities"))?;
        let first = *chosen.first().context("entities: which ones make the level?")?;
        let text = |k: &str| p.get(k).and_then(Value::as_str).map(String::from);
        let name = text("name").or_else(|| world.name(first).map(String::from)).unwrap_or_else(|| "level".into());
        let file: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
        let path = text("path").unwrap_or_else(|| format!("assets/levels/{file}{}.json", Self::of_branch(&t)));
        let at = self.level_path(&p, &path)?;
        let origin: Vec3 = match p.get("origin") {
            Some(o) => Vec3::from_array(serde_json::from_value(o.clone()).context("origin is [x, y, z]")?),
            None => place_of(&world, first).w_axis.truncate(),
        };
        let level = Level::of(&world, &chosen, origin);
        let holds = |c: &std::collections::BTreeMap<String, Value>| {
            c.get("LevelInstance").is_some_and(|l| l["level"] == path.as_str())
        };
        if level.entities.iter().any(|e| holds(&e.components)) {
            bail!(
                "one of these is an instance of {path} itself, which would then hold itself: keep it at another path"
            );
        }
        let inside: BTreeSet<EntityId> = level.made_of.iter().copied().collect();
        let named: BTreeSet<&str> = inside.iter().filter_map(|e| world.name(*e)).collect();
        let still: Vec<Value> = world
            .entities()
            .filter(|e| !inside.contains(e))
            .flat_map(|e| {
                let who = world.name(e).map_or_else(|| json!(e), |n| json!(n));
                let own = world.components_json(e);
                let mut names: BTreeSet<String> = own.iter().flat_map(|(c, v)| names_in(c, v)).collect();
                let held = own.iter().filter_map(|(c, v)| id_in(c, v)).filter(|o| inside.contains(o));
                names.extend(held.filter_map(|o| world.name(o).map(String::from)));
                names.into_iter().filter(|n| named.contains(n.as_str())).map(move |n| json!({"by": who, "names": n}))
            })
            .collect();
        let mut ops = Vec::new();
        if p.get("replace").and_then(Value::as_bool).unwrap_or(true) {
            // What hangs on another goes before it.
            ops.extend(level.made_of.iter().rev().map(|e| json!({"op": "despawn", "entity": e})));
            let near = p.get("near").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
            ops.push(json!({"op": "spawn", "name": name, "components": {
                "Transform": {"translation": origin.to_array()},
                "LevelInstance": {"level": path, "near": near},
            }}));
        }
        let applied = self.swap_in(&p, &[(at, serde_json::to_string_pretty(&level)?)], ops)?;
        Ok(json!({
            "path": path, "entities": level.entities.len(), "origin": origin.to_array(),
            "instance": applied["spawned"].get(0), "ops": applied["applied"], "still_named": still,
        }))
    }

    /// `level.partition {cell?, near?, dir?, keep?, overwrite?, branch?}`.
    pub(crate) fn level_partition(&self, p: Value) -> Result<Value> {
        let t = Self::no_session(&p)?;
        let world = self.clone_world(&t)?;
        let number = |k: &str, or: f64| p.get(k).and_then(Value::as_f64).unwrap_or(or) as f32;
        let size = number("cell", 64.0);
        if !(1.0..=100_000.0).contains(&size) {
            bail!("cell is the metres to a side of a square, 1 or more, not {size}");
        }
        let near = number("near", size as f64 * 1.5).max(0.1);
        let usual = format!("assets/levels/world{}", Self::of_branch(&t));
        let dir = p.get("dir").and_then(Value::as_str).unwrap_or(&usual).trim_end_matches('/');
        let keep: BTreeSet<EntityId> = Self::refs(&world, p.get("keep"))?.into_iter().collect();
        let (cells, stay) = cut_up(&world, size, &keep);
        let (mut files, mut ops, mut told) = (Vec::new(), Vec::new(), Vec::new());
        for c in &cells {
            let path = format!("{dir}/{}.json", c.name);
            files.push((self.level_path(&p, &path)?, serde_json::to_string_pretty(&c.level)?));
            ops.extend(c.level.made_of.iter().rev().map(|e| json!({"op": "despawn", "entity": e})));
            ops.push(json!({"op": "spawn", "name": c.name, "components": instance_of(c, &path, size, near)}));
            told.push(json!({"name": c.name, "path": path, "entities": c.level.entities.len()}));
        }
        if cells.is_empty() {
            bail!("nothing here stands in one place: all {} entities belong to the whole world", stay.len());
        }
        let applied = self.swap_in(&p, &files, ops)?;
        let stay: Vec<Value> = stay.iter().map(|e| world.name(*e).map_or_else(|| json!(e), |n| json!(n))).collect();
        Ok(json!({"cells": told, "cell": size, "near": near, "stayed": stay, "ops": applied["applied"]}))
    }
}
