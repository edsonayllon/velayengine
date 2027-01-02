//! Browser glue: fetching the project over HTTP, console logging, and showing fatal errors
//! in the page (a blank canvas helps nobody).

use super::Bundle;
use anyhow::{Result, anyhow};
use velay_render::wgpu;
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

/// GETs `url` as bytes; `None` when it isn't there.
async fn fetch_bytes(url: &str) -> Option<Vec<u8>> {
    let window = web_sys::window()?;
    let resp: web_sys::Response = JsFuture::from(window.fetch_with_str(url)).await.ok()?.dyn_into().ok()?;
    if !resp.ok() {
        return None;
    }
    let buf = JsFuture::from(resp.array_buffer().ok()?).await.ok()?;
    Some(js_sys::Uint8Array::new(&buf).to_vec())
}

/// Streams the project's files: a loader that misses a file (`velay_assets::read`) has it
/// fetched from `base` and put in memory, and picks it up on its next check.
fn stream_assets(base: &str) {
    let base = base.to_string();
    velay_assets::set_fetcher(move |path| {
        let key = path.to_string_lossy().trim_start_matches("./").to_string();
        let url = format!("{base}{key}");
        let path = path.to_path_buf();
        wasm_bindgen_futures::spawn_local(async move {
            match fetch_bytes(&url).await {
                Some(bytes) => velay_assets::put(path, bytes),
                None => {
                    log::warn!("{url} couldn't be fetched");
                    velay_assets::lost(path);
                }
            }
        });
    });
}

/// Loads `velay.json` and `world.json` from `base` (e.g. `"project/"`), and streams the rest of
/// the project's files from there as they're needed.
pub async fn fetch_bundle(base: &str) -> Result<Bundle> {
    stream_assets(base);
    // (Its files are named from the project's folder, as every other kind's are here.)
    velay_sim::enable_audio_output(None);
    // The export's list of files, so games can list folders (there's no disk to read).
    if let Ok(Some(text)) = fetch_text(&format!("{base}{}", crate::bundle::MANIFEST)).await
        && let Ok(m) = serde_json::from_str::<serde_json::Value>(&text)
    {
        let files = m["files"].as_array().map(|a| a.iter().filter_map(|f| f.as_str().map(String::from)).collect());
        velay_assets::set_listing(files.unwrap_or_default());
    }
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

/// Whether the page asked for the free camera: `window.velayLook = true` (a preview page's
/// Look switch). Read every frame, so the page can turn it on and off while the game runs.
pub fn look_requested() -> bool {
    js_sys::Reflect::get(&js_sys::global(), &"velayLook".into()).ok().and_then(|v| v.as_bool()).unwrap_or(false)
}

/// Whether the page is the one being used. A browser keeps giving a page its pads while another
/// window is in front, as long as the page can be seen. A game embedded in another page can't
/// tell (it has the focus only once clicked), so there the browser's word stands.
pub fn in_front() -> bool {
    let Some(window) = web_sys::window() else { return true };
    let embedded = window.parent().ok().flatten().is_some_and(|p| p != window);
    embedded || window.document().is_none_or(|d| d.has_focus().unwrap_or(true))
}

/// Shows the first problem that happens after the game has started (a panic, a GPU error) over
/// the page. A phone has no console to read, and a frozen or half-drawn canvas says nothing.
/// Later problems are only logged: they are usually consequences of the first.
fn show_first_problem(msg: &str) {
    static SHOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SHOWN.swap(true, std::sync::atomic::Ordering::SeqCst) {
        web_sys::console::error_1(&msg.into());
    } else {
        show_error(msg);
    }
}

/// Panics go to the console (with the stack) and onto the page.
pub fn init_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        show_first_problem(&format!("The game stopped: {info}"));
    }));
}

/// Shows GPU errors nothing else catches (a shader this browser rejects, an invalid pipeline)
/// on the page: the frame is drawn without whatever failed, which otherwise looks like a
/// missing object with no reason given.
pub fn show_gpu_errors(device: &wgpu::Device) {
    device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
        show_first_problem(&format!("The GPU refused part of the frame: {e}"));
    }));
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
