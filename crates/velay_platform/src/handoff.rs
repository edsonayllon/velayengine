//! What a game hands to the player's system: a page to open in their browser, text to copy, an
//! invite to share. Used by every host that has no way of its own (the play window, exported
//! desktop players and the web); an iOS app does the same in its Swift host.

/// Opens `url` in the player's browser (a new tab on the web). Anything but a web address
/// ([`velay_core::is_web_url`]) is ignored and logged.
pub fn open_url(url: &str) {
    if !velay_core::is_web_url(url) {
        log::warn!("open_url ignored: {url:?} is not an http or https address");
        return;
    }
    system::open(url);
}

/// Puts `text` on the player's clipboard.
pub fn copy_text(text: &str) {
    system::copy(text);
}

/// Offers `text` and `url` to whatever the player shares with: the browser's share sheet where it
/// has one. A desktop has none, so both go on the clipboard, ready to paste into a message.
pub fn share(text: &str, url: &str) {
    system::share(text, url);
}

/// `text` and `url` as one message, whichever are given.
pub fn message(text: &str, url: &str) -> String {
    [text, url].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

#[cfg(target_arch = "wasm32")]
mod system {
    use js_sys::{Array, Function, Object, Reflect};
    use wasm_bindgen::{JsCast, JsValue};

    /// Calls `object.name(args)`; `None` when the page has no such function or it throws.
    fn call(object: &JsValue, name: &str, args: &[JsValue]) -> Option<JsValue> {
        let f: Function = Reflect::get(object, &name.into()).ok()?.dyn_into().ok()?;
        f.apply(object, &args.iter().cloned().collect::<Array>()).ok()
    }

    fn navigator() -> JsValue {
        Reflect::get(&js_sys::global(), &"navigator".into()).unwrap_or(JsValue::UNDEFINED)
    }

    /// A refused promise (the player closed the sheet, the page isn't focused) is no error of the
    /// game's: it's taken here, so the page doesn't report it.
    fn settle(promise: Option<JsValue>) -> bool {
        let Some(p) = promise else { return false };
        call(&p, "catch", &[Function::new_no_args("").into()]);
        true
    }

    pub fn open(url: &str) {
        call(&js_sys::global(), "open", &[url.into(), "_blank".into(), "noopener".into()]);
    }

    pub fn copy(text: &str) {
        let clipboard = Reflect::get(&navigator(), &"clipboard".into()).unwrap_or(JsValue::UNDEFINED);
        if clipboard.is_undefined() || !settle(call(&clipboard, "writeText", &[text.into()])) {
            log::warn!("copy_text: this page has no clipboard (it needs https)");
        }
    }

    pub fn share(text: &str, url: &str) {
        let what = Object::new();
        for (key, value) in [("text", text), ("url", url)] {
            if !value.is_empty() {
                let _ = Reflect::set(&what, &key.into(), &value.into());
            }
        }
        if !settle(call(&navigator(), "share", &[what.into()])) {
            copy(&super::message(text, url));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod system {
    pub fn open(url: &str) {
        // The address is one argument to the system's opener, never a shell's command line.
        #[cfg(target_os = "macos")]
        let opener = Some(("open", vec![url]));
        #[cfg(target_os = "windows")]
        let opener = Some(("rundll32", vec!["url.dll,FileProtocolHandler", url]));
        #[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
        let opener = Some(("xdg-open", vec![url]));
        #[cfg(any(
            all(target_vendor = "apple", not(target_os = "macos")),
            target_os = "android",
            not(any(unix, target_os = "windows"))
        ))]
        let opener: Option<(&str, Vec<&str>)> = None;
        let Some((program, args)) = opener else {
            log::warn!("open_url: this platform has no browser to open {url:?} in");
            return;
        };
        use std::process::{Command, Stdio};
        match Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()
        {
            // Waited for off the window's thread, so the opener never lingers as a zombie.
            Ok(mut child) => drop(std::thread::spawn(move || child.wait())),
            Err(e) => log::warn!("open_url: couldn't run {program}: {e}"),
        }
    }

    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    pub fn copy(text: &str) {
        use std::sync::Mutex;
        // Kept open once used: on Linux what was copied is gone with the clipboard that holds it.
        static KEPT: Mutex<Option<arboard::Clipboard>> = Mutex::new(None);
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if kept.is_none() {
            match arboard::Clipboard::new() {
                Ok(c) => *kept = Some(c),
                Err(e) => return log::warn!("copy_text: opening the system clipboard: {e}"),
            }
        }
        if let Some(Err(e)) = kept.as_mut().map(|c| c.set_text(text)) {
            log::warn!("copy_text: {e}");
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    pub fn copy(_: &str) {
        log::warn!("copy_text: this host has no clipboard");
    }

    pub fn share(text: &str, url: &str) {
        copy(&super::message(text, url));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_message_is_the_words_then_the_address() {
        assert_eq!(super::message("Join me:", "https://example.com/a"), "Join me: https://example.com/a");
        assert_eq!(super::message("", "https://example.com/a"), "https://example.com/a");
        assert_eq!(super::message("Join me", ""), "Join me");
    }
}
