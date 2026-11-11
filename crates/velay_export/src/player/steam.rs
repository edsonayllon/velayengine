//! Steamworks (feature `steam`): client init, the overlay, achievements, and sign-in (a session
//! ticket for the game's server).
//!
//! The game keeps running without Steam (no client running, no `steam_app_id`): Steam is an
//! extra, never a crash. Callbacks are pumped on a background thread so the overlay and stats
//! work without the game loop knowing about Steam.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A live Steam client for this process.
pub struct Steam {
    client: steamworks::Client,
    stop: Arc<AtomicBool>,
}

impl Steam {
    /// Initialises Steam for the App ID in the bundled `velay.json` (`export.steam_app_id`).
    /// In release builds started outside Steam, asks Steam to relaunch the game and exits.
    /// Returns `None` (and logs why) when Steam isn't available.
    pub fn init_from_bundle(dir: &Path) -> Option<Steam> {
        let cfg = std::fs::read_to_string(dir.join("velay.json")).ok()?;
        let app_id = crate::ExportConfig::from_project_json(&cfg).ok()?.steam_app_id?;
        if !cfg!(debug_assertions) && steamworks::restart_app_if_necessary(steamworks::AppId(app_id)) {
            std::process::exit(0);
        }
        Self::init(app_id)
    }

    /// Initialises Steam for `app_id`.
    pub fn init(app_id: u32) -> Option<Steam> {
        match steamworks::Client::init_app(app_id) {
            Ok(client) => {
                let stop = Arc::new(AtomicBool::new(false));
                let (c, s) = (client.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !s.load(Ordering::Relaxed) {
                        c.run_callbacks();
                        std::thread::sleep(std::time::Duration::from_millis(33));
                    }
                });
                log::info!("Steam ready (app {app_id}), overlay {}", client.utils().is_overlay_enabled());
                Some(Steam { client, stop })
            }
            Err(e) => {
                log::warn!("Steam not available ({e}); running without it");
                None
            }
        }
    }

    /// True when the Steam overlay is injected and enabled.
    pub fn overlay_enabled(&self) -> bool {
        self.client.utils().is_overlay_enabled()
    }

    /// Opens the overlay on a dialog (`"friends"`, `"achievements"`, ...).
    pub fn open_overlay(&self, dialog: &str) {
        self.client.friends().activate_game_overlay(dialog);
    }

    /// Unlocks an achievement by its API name (as set up in Steamworks) and uploads stats.
    pub fn unlock(&self, achievement: &str) -> Result<(), String> {
        let stats = self.client.user_stats();
        stats.achievement(achievement).set().map_err(|_| format!("unknown achievement {achievement:?}"))?;
        stats.store_stats().map_err(|_| "could not store stats".to_string())
    }
}

impl Steam {
    /// Sign-in with this Steam client, for the session (`velay_core::Auth`, provider `steam`).
    pub fn auth(&self) -> SteamAuth {
        SteamAuth { client: self.client.clone(), results: Vec::new() }
    }
}

/// Steam sign-in: an auth session ticket, hex-encoded (what Nakama's `authenticate/steam` and
/// Steam's `ISteamUserAuth/AuthenticateUserTicket` take).
pub struct SteamAuth {
    client: steamworks::Client,
    results: Vec<super::auth::AuthResult>,
}

impl super::auth::AuthHost for SteamAuth {
    fn providers(&self) -> Vec<String> {
        vec!["steam".into()]
    }

    fn sign_in(&mut self, provider: &str) {
        let result = if provider != "steam" {
            super::auth::AuthResult {
                provider: provider.into(),
                ok: false,
                credential: serde_json::Value::Null,
                error: format!("{provider} sign-in isn't available under Steam"),
            }
        } else {
            let identity = steamworks::networking_types::NetworkingIdentity::new();
            let (_ticket, bytes) = self.client.user().authentication_session_ticket(identity);
            let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            super::auth::AuthResult {
                provider: "steam".into(),
                ok: !hex.is_empty(),
                credential: serde_json::json!({"token": hex, "steam_id": self.client.user().steam_id().raw()}),
                error: if hex.is_empty() { "Steam gave no ticket (is Steam signed in?)".into() } else { String::new() },
            }
        };
        self.results.push(result);
    }

    fn poll(&mut self) -> Vec<super::auth::AuthResult> {
        std::mem::take(&mut self.results)
    }
}

impl Drop for Steam {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}
