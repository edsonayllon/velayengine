//! Sign in with Apple and with Google in the browser (`velay_core::Auth`, providers `apple` and
//! `google`), through each one's own page script (`web_sign_in.js`).

use super::auth::{AuthHost, AuthResult};
use std::sync::Mutex;
use wasm_bindgen::prelude::*;

/// What the page's script answered since the last poll.
static RESULTS: Mutex<Vec<AuthResult>> = Mutex::new(Vec::new());

/// Starts a sign-in by provider, once the page's script has run. Kept here, not in [`WebAuth`]:
/// a `JsValue` belongs to the page's one thread, and the host has to be `Send`.
mod script {
    use std::cell::RefCell;
    thread_local! {
        pub static START: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
    }
}

/// The browser's sign-in, for the providers this export has ids for.
pub struct WebAuth {
    providers: Vec<String>,
}

fn push(r: AuthResult) {
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push(r);
}

impl WebAuth {
    /// The host for `cfg`, its scripts loading, or `None` when it names no provider with an id.
    pub fn new(cfg: &crate::ExportConfig) -> Option<WebAuth> {
        let id = |provider: &str, id: &Option<String>| {
            id.clone().filter(|i| !i.is_empty() && cfg.sign_in.iter().any(|p| p == provider)).unwrap_or_default()
        };
        let apple = id("apple", &cfg.apple_services_id);
        let google = id("google", &cfg.google_client_id);
        let providers: Vec<String> = [("apple", &apple), ("google", &google)]
            .into_iter()
            .filter(|(_, id)| !id.is_empty())
            .map(|(p, _)| p.to_string())
            .collect();
        if providers.is_empty() {
            return None;
        }
        let done = Closure::<dyn Fn(String)>::new(|json: String| {
            let v: serde_json::Value = serde_json::from_str(&json).unwrap_or_default();
            push(AuthResult {
                provider: v["provider"].as_str().unwrap_or_default().into(),
                ok: v["ok"] == true,
                credential: v["credential"].clone(),
                error: v["error"].as_str().unwrap_or_default().into(),
            });
        });
        let run = js_sys::Function::new_with_args("apple, google, done", include_str!("web_sign_in.js"));
        let start = run.call3(&JsValue::NULL, &apple.into(), &google.into(), done.as_ref());
        // The page keeps it for as long as it lives.
        done.forget();
        match start.and_then(|f| f.dyn_into::<js_sys::Function>()) {
            Ok(f) => script::START.with(|s| *s.borrow_mut() = Some(f)),
            Err(e) => {
                log::warn!("sign-in: the page's script failed ({e:?})");
                return None;
            }
        }
        Some(WebAuth { providers })
    }
}

impl AuthHost for WebAuth {
    fn providers(&self) -> Vec<String> {
        self.providers.clone()
    }

    fn sign_in(&mut self, provider: &str) {
        let started = self.providers.iter().any(|p| p == provider)
            && script::START
                .with(|s| s.borrow().as_ref().is_some_and(|f| f.call1(&JsValue::NULL, &provider.into()).is_ok()));
        if !started {
            push(AuthResult {
                provider: provider.into(),
                ok: false,
                credential: serde_json::Value::Null,
                error: format!("{provider} sign-in isn't set up for this page"),
            });
        }
    }

    fn poll(&mut self) -> Vec<AuthResult> {
        std::mem::take(&mut *RESULTS.lock().unwrap_or_else(|e| e.into_inner()))
    }
}
