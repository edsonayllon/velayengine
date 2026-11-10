//! Browser glue: fetching the project over HTTP, console logging, and showing fatal errors
//! in the page (a blank canvas helps nobody).

use super::Bundle;
use anyhow::{Result, anyhow};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

/// GETs `url` as text; `None` on 404.
async fn fetch_text(url: &str) -> Result<Option<String>> {
    let window = web_sys::window().ok_or_else(|| anyhow!("no window"))?;
    let resp = JsFuture::from(window.fetch_with_str(url)).await.map_err(|e| anyhow!("fetch {url}: {e:?}"))?;
    let resp: web_sys::Response = resp.dyn_into().map_err(|_| anyhow!("fetch {url}: not a Response"))?;
    if resp.status() == 404 {
        return Ok(None);
    }
    if !resp.ok() {
        return Err(anyhow!("fetch {url}: HTTP {}", resp.status()));
    }
    let text = JsFuture::from(resp.text().map_err(|e| anyhow!("{e:?}"))?).await.map_err(|e| anyhow!("{e:?}"))?;
    Ok(text.as_string())
}

/// Loads `velay.json` and `world.json` from `base` (e.g. `"project/"`).
pub async fn fetch_bundle(base: &str) -> Result<Bundle> {
    let cfg = fetch_text(&format!("{base}velay.json"))
        .await?
        .ok_or_else(|| anyhow!("{base}velay.json is missing; serve the exported folder, not the project"))?;
    let world = fetch_text(&format!("{base}world.json")).await?;
    Bundle::from_json(&cfg, world.as_deref(), None)
}

/// Shows a fatal error over the page and logs it.
pub fn show_error(msg: &str) {
    web_sys::console::error_1(&msg.into());
    if let Some(doc) = web_sys::window().and_then(|w| w.document())
        && let Ok(div) = doc.create_element("div")
    {
        div.set_class_name("velay-error");
        div.set_text_content(Some(msg));
        if let Some(body) = doc.body() {
            let _ = body.append_child(&div);
        }
    }
}

/// Routes `log` to the browser console.
pub fn init_logging() {
    struct Console;
    impl log::Log for Console {
        fn enabled(&self, m: &log::Metadata) -> bool {
            m.level() <= log::Level::Info
        }
        fn log(&self, r: &log::Record) {
            if !self.enabled(r.metadata()) {
                return;
            }
            let s = format!("[{}] {}", r.target(), r.args());
            match r.level() {
                log::Level::Error => web_sys::console::error_1(&s.into()),
                log::Level::Warn => web_sys::console::warn_1(&s.into()),
                _ => web_sys::console::log_1(&s.into()),
            }
        }
        fn flush(&self) {}
    }
    static LOGGER: Console = Console;
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
}
