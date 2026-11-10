//! Plans and the splash, from the project's `velay.json`:
//!
//! ```json
//! { "name": "my_game", "license": { "plan": "free", "splash": true } }
//! ```
//!
//! The free plan always shows the "Made with Velay" splash in `play` and exported builds; paid
//! plans (`indie`, `studio`) may turn it off with `"splash": false`. The plan here is what the
//! project declares; `platform.plan_status` also reports whether a signed-in account backs it.
//! (The engine is MIT, so this is an honor-system default, not DRM.)

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A Velay plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Plan {
    /// Engine, BYOK generation and local builds, free. Splash on.
    #[default]
    Free,
    /// Solo developers: monthly credits, splash removable, cloud builds.
    Indie,
    /// Teams: more credits, hosted swarms, priority cloud builds, splash removable.
    Studio,
}

impl Plan {
    pub fn id(self) -> &'static str {
        match self {
            Plan::Free => "free",
            Plan::Indie => "indie",
            Plan::Studio => "studio",
        }
    }

    /// Whether this plan may turn the splash off.
    pub fn may_remove_splash(self) -> bool {
        self != Plan::Free
    }
}

/// `velay.json` `license`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct License {
    pub plan: Plan,
    /// Show the splash. Ignored (always on) on the free plan.
    pub splash: bool,
}

impl Default for License {
    fn default() -> Self {
        License { plan: Plan::Free, splash: true }
    }
}

impl License {
    /// Reads `license` from `<project_root>/velay.json`. A project without one is on the free plan.
    pub fn read(project_root: &Path) -> Result<License> {
        let path = project_root.join("velay.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        License::from_config(&text).with_context(|| format!("{} has an invalid \"license\"", path.display()))
    }

    /// Parses `license` out of the text of a `velay.json`.
    pub fn from_config(text: &str) -> Result<License> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        match v.get("license") {
            None | Some(serde_json::Value::Null) => Ok(License::default()),
            Some(l) => Ok(serde_json::from_value(l.clone())
                .context(r#"expected {"plan": "free"|"indie"|"studio", "splash": true|false}"#)?),
        }
    }

    /// The license for a runtime: from the project if there is one, else (or on any error) the
    /// free plan, so a broken or missing config can never remove the splash.
    pub fn for_runtime(project_root: Option<&Path>) -> License {
        match project_root.map(License::read) {
            Some(Ok(l)) => l,
            Some(Err(e)) => {
                log::warn!("{e:#}; using the free plan");
                License::default()
            }
            None => License::default(),
        }
    }

    /// Whether `play` and exported builds show the splash.
    pub fn splash_required(&self) -> bool {
        !self.plan.may_remove_splash() || self.splash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_forces_splash() {
        let l = License::from_config(r#"{"name":"g"}"#).unwrap();
        assert_eq!(l, License::default());
        assert!(l.splash_required());
        let l = License::from_config(r#"{"license":{"plan":"free","splash":false}}"#).unwrap();
        assert!(l.splash_required(), "free plan can't turn the splash off");
        let l = License::from_config(r#"{"license":{"plan":"indie","splash":false}}"#).unwrap();
        assert!(!l.splash_required());
        let l = License::from_config(r#"{"license":{"plan":"studio"}}"#).unwrap();
        assert!(l.splash_required(), "splash defaults to on");
        assert!(License::from_config(r#"{"license":{"plan":"gold"}}"#).is_err());
    }

    #[test]
    fn runtime_falls_back_to_free() {
        let dir = crate::test_home("license");
        assert!(License::for_runtime(Some(&dir)).splash_required(), "missing velay.json");
        std::fs::write(dir.join("velay.json"), r#"{"name":"g","license":{"plan":"platinum","splash":false}}"#).unwrap();
        assert!(License::for_runtime(Some(&dir)).splash_required(), "invalid license");
        std::fs::write(dir.join("velay.json"), r#"{"name":"g","license":{"plan":"indie","splash":false}}"#).unwrap();
        assert!(!License::for_runtime(Some(&dir)).splash_required());
    }
}
