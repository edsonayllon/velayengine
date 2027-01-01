//! `picture.cut`: cuts a picture too large to hold whole into squares that a game reads as it sees them.

use crate::engine::Engine;
use crate::play::project_path;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::time::Instant;
use velay_render::{MOSAIC, Sheets};

impl Engine {
    /// `picture.cut {from, to?}`: see the module.
    pub(crate) fn picture_cut(&self, p: Value) -> Result<Value> {
        let t0 = Instant::now();
        let root = self.project.as_ref().map(|p| p.root.clone()).context("picture.cut needs a project")?;
        let text = |k: &str| match p.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_str().map(Some).with_context(|| format!("{k} is a project path, not {v}")),
        };
        let from = text("from")?.context("picture.cut needs {from: \"art/island.png\"}")?;
        let sheets = project_path(&root, from)?;
        let to = match text("to")? {
            Some(to) => to.to_string(),
            None => {
                let stem =
                    sheets.file_stem().unwrap_or_default().to_string_lossy().replace("{x}", "").replace("{y}", "");
                let stem = stem.trim_matches(['_', '-', '.', ' ']);
                ensure!(
                    !stem.is_empty(),
                    "{from} has no name to call it by: give `to`, such as assets/pictures/island.{MOSAIC}"
                );
                format!("assets/pictures/{stem}.{MOSAIC}")
            }
        };
        let out = project_path(&root, &to)?;
        let made = velay_render::cut_picture(&Sheets::find(&sheets)?, &out)?;
        let [w, h] = made.size;
        let mut r = json!({
            "texture": to, "width": w, "height": h, "levels": made.levels, "ms": t0.elapsed().as_millis() as u64,
            "note": "name `texture` in Material.texture; laid once over what it covers it is at its best",
        });
        if sheets.starts_with(root.join("assets")) {
            r["warning"] = json!(format!("{from} is under assets/, so exports carry it as well: keep it elsewhere"));
        }
        Ok(r)
    }
}
