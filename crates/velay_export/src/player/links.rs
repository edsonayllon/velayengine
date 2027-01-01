//! Links the player came by: an invite a friend sent, a web address the game's export claims
//! (`export.links`), a Steam or Quest invite accepted. Whatever part of the host hears of one
//! [`push`]es it, on any thread; the session hands each to the game as an `open_link {url}` event
//! ([`velay_core::HostState`] lists the events).

use std::sync::Mutex;

/// The longest link kept: an address longer than this is no invite.
const LONGEST: usize = 2048;

static WAITING: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Queues a link for the game. An empty or overlong one is dropped.
pub fn push(link: impl Into<String>) {
    let link = link.into().trim().to_string();
    if !link.is_empty() && link.len() <= LONGEST {
        WAITING.lock().unwrap_or_else(|e| e.into_inner()).push(link);
    }
}

/// The links queued since the last call, oldest first.
pub(crate) fn take() -> Vec<String> {
    std::mem::take(&mut *WAITING.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The link a desktop game was started with, if any: a web address, or a `+word value` pair, which
/// is how Steam passes on an accepted invite (`+join ABCD`).
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(crate) fn from_args(args: &[String]) -> Option<String> {
    let args = args.get(1..)?;
    if let Some(url) = args.iter().find(|a| velay_core::is_web_url(a)) {
        return Some(url.clone());
    }
    let i = args.iter().position(|a| {
        a.strip_prefix('+').is_some_and(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
    })?;
    Some(format!("{} {}", args[i], args.get(i + 1)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_game_started_by_an_invite_finds_it_in_its_arguments() {
        assert_eq!(from_args(&args(&["game", "+join", "ABCD"])).as_deref(), Some("+join ABCD"));
        assert_eq!(
            from_args(&args(&["game", "--x", "https://example.com/join/A"])).as_deref(),
            Some("https://example.com/join/A")
        );
        for none in [&["game"][..], &["game", "+join"], &["game", "--project", "/a"], &["game", "+", "b"], &[]] {
            assert_eq!(from_args(&args(none)), None, "{none:?}");
        }
    }
}
