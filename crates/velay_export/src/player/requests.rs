//! What a game asks of its host ([`velay_core::HostRequest`]), answered the same way by every
//! player that has no host code of its own: the window on desktop, Android and the web, and the
//! headset. (An Apple device's Swift host answers them itself.)

use velay_core::HostRequest;

/// Does what the game asked, as far as this platform can. Returns the request when it is the
/// caller's own to answer (the window's fullscreen, a headset's rumble, quitting).
pub(crate) fn answer(request: HostRequest) -> Option<HostRequest> {
    use velay_platform::handoff;
    match request {
        HostRequest::OpenUrl(url) => {
            #[cfg(feature = "steam")]
            if super::steam::open_url(&url) {
                return None;
            }
            handoff::open_url(&url);
        }
        HostRequest::CopyText(text) => handoff::copy_text(&text),
        HostRequest::Share { text, url } => handoff::share(&text, &url),
        HostRequest::Invite { text, url, connect, destination } => {
            let _ = (&connect, &destination);
            #[cfg(feature = "steam")]
            if super::steam::invite(&connect) {
                return None;
            }
            #[cfg(target_os = "android")]
            if super::meta::invite(&connect, &destination) {
                return None;
            }
            handoff::share(&text, &url);
        }
        HostRequest::PageCall { function, args } => {
            let _ = (&function, &args);
            #[cfg(target_arch = "wasm32")]
            super::web::page_call(&function, &args);
        }
        own => return Some(own),
    }
    None
}
