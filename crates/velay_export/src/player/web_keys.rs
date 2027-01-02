//! The on-screen keyboard in a phone's browser: a field of the page's own over each of the game's
//! ([`super::typing`], `web_keys.js`); and the page's sleep, which stops with the game.

use super::typing::{self, Field};
use wasm_bindgen::prelude::*;

/// The page's fields.
#[derive(Default)]
pub struct Keys {
    /// Takes the fields on show. `None` where there are keys to type on.
    lay: Option<js_sys::Function>,
    laid: Vec<(Field, [f32; 4])>,
}

impl Keys {
    /// Starts the page's side, on a touch screen.
    pub fn start() -> Keys {
        let done = Closure::<dyn FnMut(String)>::new(|json: String| {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&json) else { return };
            let text = |k: &str| v[k].as_str().unwrap_or_default();
            if let Some(e) = typing::edit(v["id"].as_u64().unwrap_or_default(), text("step"), text("value")) {
                typing::push(e);
            }
        });
        let run = js_sys::Function::new_with_args("done", include_str!("web_keys.js"));
        let lay = run.call1(&JsValue::NULL, done.as_ref()).ok().and_then(|f| f.dyn_into().ok());
        // The page keeps it for as long as it lives.
        done.forget();
        Keys { lay, laid: Vec::new() }
    }

    /// Whether the page lays fields over the game's.
    pub fn wanted(&self) -> bool {
        self.lay.is_some()
    }

    /// Lays the page's fields where the game's are now.
    pub fn place(&mut self, shown: Vec<(Field, [f32; 4])>) {
        if let Some(lay) = self.lay.as_ref().filter(|_| shown != self.laid) {
            let json = serde_json::to_string(&shown).unwrap_or_else(|_| "[]".into());
            if let Err(e) = lay.call1(&JsValue::NULL, &json.into()) {
                log::warn!("the page's text fields: {e:?}");
            }
            self.laid = shown;
        }
    }
}

/// Keeps the screen on while the page is looked at (`export.keep_awake`). The browser lets go each
/// time the page is hidden, and may want the player to have touched the page first.
pub fn keep_awake() {
    let run = js_sys::Function::new_no_args(
        "const ask = () => { if (document.visibilityState === 'visible') navigator.wakeLock?.request('screen').catch(() => {}); };
        for (const e of ['visibilitychange', 'pointerup']) document.addEventListener(e, ask);
        ask();",
    );
    let _ = run.call0(&JsValue::NULL);
}

/// Calls `f` with whether the page is out of sight, each time that changes.
pub fn on_hidden(f: impl FnMut(bool) + 'static) {
    let f = Closure::<dyn FnMut(bool)>::new(f);
    let run = js_sys::Function::new_with_args(
        "f",
        "document.addEventListener('visibilitychange', () => f(document.visibilityState === 'hidden'));",
    );
    let _ = run.call1(&JsValue::NULL, f.as_ref());
    f.forget();
}
