//! Steamworks (feature `steam`): client init, the overlay, achievements, purchases, invites to
//! friends, and sign-in (a web API ticket for the game's server).
//!
//! The game keeps running without Steam (no client running, no `steam_app_id`): Steam is an
//! extra, never a crash. Callbacks are pumped on a background thread so the overlay and stats
//! work without the game loop knowing about Steam.

use super::store::{StoreHost, StoreResult};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use velay_core::StoreRequest;

/// The running client, for what the window's loop asks of Steam ([`open_url`], [`invite`]).
static CLIENT: OnceLock<steamworks::Client> = OnceLock::new();

/// The name a web API ticket is issued for; the server passes the same one to Steam's
/// `ISteamUserAuth/AuthenticateUserTicket` (Nakama's is `nakama`).
const TICKET_IDENTITY: &str = "nakama";

/// Opens `url` in the overlay's browser. False when there is no overlay to open it in, and the
/// caller uses the system's browser.
pub fn open_url(url: &str) -> bool {
    let Some(c) = CLIENT.get().filter(|c| velay_core::is_web_url(url) && c.utils().is_overlay_enabled()) else {
        return false;
    };
    c.friends().activate_game_overlay_to_web_page(url);
    true
}

/// Opens the overlay's list of friends to invite with `connect`, and lets friends join from the
/// friends list with it (rich presence). A friend who accepts gets `connect` as an `open_link`
/// event. False when Steam or its overlay isn't there, and the caller shares a link instead.
pub fn invite(connect: &str) -> bool {
    // Steam takes it as a C string, and as a command line of up to 255 characters.
    if connect.contains('\0') || connect.len() > 255 {
        return false;
    }
    let Some(c) = CLIENT.get().filter(|c| c.utils().is_overlay_enabled()) else { return false };
    c.friends().set_rich_presence("connect", Some(connect));
    c.friends().activate_invite_dialog_connect_string(connect);
    true
}

/// A live Steam client for this process.
pub struct Steam {
    client: steamworks::Client,
    stop: Arc<AtomicBool>,
    /// A friend's invite accepted while the game runs, for as long as this lives.
    _join: steamworks::CallbackHandle,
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
                let join = client.register_callback(|j: steamworks::GameRichPresenceJoinRequested| {
                    super::links::push(j.connect);
                });
                let _ = CLIENT.set(client.clone());
                let (c, s) = (client.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !s.load(Ordering::Relaxed) {
                        c.run_callbacks();
                        std::thread::sleep(std::time::Duration::from_millis(33));
                    }
                });
                log::info!("Steam ready (app {app_id}), overlay {}", client.utils().is_overlay_enabled());
                Some(Steam { client, stop, _join: join })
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
        let results = Arc::new(Mutex::new(Vec::new()));
        let out = results.clone();
        let steam_id = self.client.user().steam_id().raw();
        let answer = self.client.register_callback(move |t: steamworks::TicketForWebApiResponse| {
            // The buffer is always its full size; the ticket is its first `ticket_len` bytes.
            let len = usize::try_from(t.ticket_len).unwrap_or(0).min(t.ticket.len());
            let hex = if t.result.is_ok() { hex(&t.ticket[..len]) } else { String::new() };
            out.lock().unwrap_or_else(|e| e.into_inner()).push(super::auth::AuthResult {
                provider: "steam".into(),
                ok: !hex.is_empty(),
                error: if hex.is_empty() { "Steam gave no ticket (is Steam signed in?)".into() } else { String::new() },
                credential: serde_json::json!({"token": hex, "steam_id": steam_id}),
            });
        });
        SteamAuth { client: self.client.clone(), results, _answer: answer }
    }

    /// Steam's purchases and achievements, for the session ([`velay_core::Store`]).
    pub fn store(&self) -> SteamStore {
        let answers = Arc::new(Mutex::new(Vec::new()));
        let out = answers.clone();
        let answer = self.client.register_callback(move |t: steamworks::MicroTxnAuthorizationResponse| {
            out.lock().unwrap_or_else(|e| e.into_inner()).push((t.order_id.to_string(), t.authorized));
        });
        SteamStore {
            client: self.client.clone(),
            orders: Orders::default(),
            ready: Vec::new(),
            answers,
            _answer: answer,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Orders waiting for the player's answer, apart from Steam so the matching can be tested. The
/// answer can come before the game has said which product the order is for, so either waits for
/// the other.
#[derive(Debug, Default)]
struct Orders {
    /// Order and product, as the game gave them.
    open: Vec<(String, String)>,
    /// Orders answered before the game named them, and whether the player said yes.
    early: Vec<(String, bool)>,
}

impl Orders {
    fn opened(&mut self, order: &str, product: &str) -> Option<StoreResult> {
        if let Some(i) = self.early.iter().position(|(o, _)| o == order) {
            let (_, yes) = self.early.remove(i);
            return Some(Self::result(order, product, yes));
        }
        self.open.push((order.into(), product.into()));
        None
    }

    fn answered(&mut self, order: &str, yes: bool) -> Option<StoreResult> {
        match self.open.iter().position(|(o, _)| o == order) {
            Some(i) => {
                let (_, product) = self.open.remove(i);
                Some(Self::result(order, &product, yes))
            }
            None => {
                self.early.push((order.into(), yes));
                None
            }
        }
    }

    fn result(order: &str, product: &str, yes: bool) -> StoreResult {
        StoreResult::Purchase {
            product: product.into(),
            result: if yes { "purchased" } else { "cancelled" }.into(),
            reason: None,
            transaction: Some(order.into()),
            receipt: yes.then(|| order.into()),
            store: "steam".into(),
        }
    }
}

/// Steam as a store. A purchase starts at the game's server, which opens an order with Steam
/// (`ISteamMicroTxn/InitTxn`, with the publisher key no game may hold): Steam's overlay then asks
/// the player, and the game says which product the order is for ([`StoreRequest::Order`]).
pub struct SteamStore {
    client: steamworks::Client,
    orders: Orders,
    /// Results there were at once, for the next poll.
    ready: Vec<StoreResult>,
    answers: Arc<Mutex<Vec<(String, bool)>>>,
    _answer: steamworks::CallbackHandle,
}

impl SteamStore {
    fn unlock(&self, id: &str) -> Result<(), String> {
        let stats = self.client.user_stats();
        stats.achievement(id).set().map_err(|_| format!("Steam has no achievement {id:?}"))?;
        stats.store_stats().map_err(|_| "Steam could not store the stats".to_string())
    }
}

impl StoreHost for SteamStore {
    fn submit(&mut self, request: &StoreRequest, _products: &[String]) {
        match request {
            StoreRequest::Order { product, order } => self.ready.extend(self.orders.opened(order, product)),
            StoreRequest::Purchase(id) => {
                log::warn!("Steam: {id} needs an order from the game's server first (StoreRequest::Order)");
                self.ready.push(StoreResult::Purchase {
                    product: id.clone(),
                    result: "failed".into(),
                    reason: Some("the game's server opens a Steam purchase (StoreRequest::Order)".into()),
                    transaction: None,
                    receipt: None,
                    store: "steam".into(),
                });
            }
            // The server finalizes an order, sets its price and knows what was bought.
            StoreRequest::Finish(_) | StoreRequest::Restore | StoreRequest::Products => {}
        }
    }

    fn poll(&mut self) -> Vec<StoreResult> {
        let answers = std::mem::take(&mut *self.answers.lock().unwrap_or_else(|e| e.into_inner()));
        let mut out = std::mem::take(&mut self.ready);
        out.extend(answers.into_iter().filter_map(|(order, yes)| self.orders.answered(&order, yes)));
        out
    }

    fn platform(&self) -> &'static str {
        "steam"
    }

    fn user(&self) -> String {
        self.client.user().steam_id().raw().to_string()
    }

    fn achievement(&mut self, id: &str) {
        if let Err(e) = self.unlock(id) {
            log::warn!("{e}");
        }
    }
}

/// Steam sign-in: a web API ticket, hex-encoded (what Nakama's `authenticate/steam` and Steam's
/// `ISteamUserAuth/AuthenticateUserTicket` take). Steam issues it on a callback.
pub struct SteamAuth {
    client: steamworks::Client,
    results: Arc<Mutex<Vec<super::auth::AuthResult>>>,
    _answer: steamworks::CallbackHandle,
}

impl super::auth::AuthHost for SteamAuth {
    fn providers(&self) -> Vec<String> {
        vec!["steam".into()]
    }

    fn sign_in(&mut self, provider: &str) {
        if provider == "steam" {
            self.client.user().authentication_session_ticket_for_webapi(TICKET_IDENTITY);
            return;
        }
        self.results.lock().unwrap_or_else(|e| e.into_inner()).push(super::auth::AuthResult {
            provider: provider.into(),
            ok: false,
            credential: serde_json::Value::Null,
            error: format!("{provider} sign-in isn't available under Steam"),
        });
    }

    fn poll(&mut self) -> Vec<super::auth::AuthResult> {
        std::mem::take(&mut *self.results.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for Steam {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(r: Option<StoreResult>) -> (String, String, Option<String>) {
        match r {
            Some(StoreResult::Purchase { product, result, transaction, .. }) => (product, result, transaction),
            other => panic!("no purchase: {other:?}"),
        }
    }

    #[test]
    fn an_order_and_its_answer_meet_whichever_comes_first() {
        let mut o = Orders::default();
        assert_eq!(o.opened("17", "gems_100"), None);
        assert_eq!(read(o.answered("17", true)), ("gems_100".into(), "purchased".into(), Some("17".into())));
        assert_eq!(o.answered("18", false), None, "not named yet");
        assert_eq!(read(o.opened("18", "gems_500")), ("gems_500".into(), "cancelled".into(), Some("18".into())));
        assert!(o.open.is_empty() && o.early.is_empty());
    }

    #[test]
    fn a_ticket_is_lowercase_hex() {
        assert_eq!(hex(&[0, 0x1f, 0xff]), "001fff");
    }
}
