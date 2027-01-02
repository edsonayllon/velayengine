//! Velay's platform layer: the parts of the business model that live in the engine.
//!
//! - [`keys`]: generation-provider API keys (env vars or `~/.velay/keys.json`, mode 0600). Keys
//!   never leave this crate except to the provider call itself; every report shows them masked.
//! - [`router`]: per generation request, picks the user's own key (BYOK, free), else Velay
//!   credits (signed in with a balance), else an error that says exactly what to do.
//! - [`ledger`]: the local, append-only, hash-chained credits ledger, the price table and the
//!   [`Meter`] trait providers call around async jobs (reserve → commit or refund).
//! - [`agent`]: the credits path's agent proxy (`/v1/agent/messages`): reserve, forward to
//!   the Claude API, commit at reported usage.
//! - [`account`]: the [`CloudAccount`] trait, the offline implementation, and the stub for the
//!   future Velay cloud service.
//! - [`license`]: the plan in `velay.json` and whether the splash must show.
//! - [`splash`]: the "Made with Velay" title card, built as a tiny world for the renderer.
//! - [`handoff`]: a page opened, text copied or shared in the player's system, for a game.
//! - [`ext`]: the `platform.*` engine methods.
//!
//! Everything under the Velay home folder honors `VELAY_HOME` (default `~/.velay`), so tests and
//! CI never touch a person's real keys or ledger.

pub mod account;
pub mod agent;
#[cfg(not(target_arch = "wasm32"))]
pub mod awake;
pub mod ext;
pub mod handoff;
#[cfg(target_os = "android")]
pub mod java;
pub mod keys;
pub mod ledger;
pub mod license;
pub mod router;
pub mod splash;

pub use account::{AccountInfo, CloudAccount, HttpAccount, LocalAccount};
pub use ext::Platform;
pub use keys::{KeyStore, Provider, Secret};
pub use ledger::{Ledger, LedgerMeter, Meter, NoopMeter, PriceTable, Reservation};
pub use license::{License, Plan};
pub use router::{Route, Router};

use std::path::PathBuf;

/// The language the player's device is set to, for `HostState::language`: asked of the system
/// once, since changing it restarts an app or waits for the next start.
pub fn device_language() -> velay_core::LanguageTag {
    static SAID: std::sync::OnceLock<velay_core::LanguageTag> = std::sync::OnceLock::new();
    *SAID.get_or_init(|| velay_core::LanguageTag::new(&sys_locale::get_locale().unwrap_or_default()))
}

/// The Velay home folder: `$VELAY_HOME` if set, else `~/.velay`.
pub fn velay_home() -> PathBuf {
    if let Some(h) = std::env::var_os("VELAY_HOME").filter(|h| !h.is_empty()) {
        return PathBuf::from(h);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into());
    PathBuf::from(home).join(".velay")
}

/// Writes `text` to `path` atomically (temp file + rename), creating parent folders. On Unix the
/// file is created with `mode` before any content lands in it, so a secret is never world-readable,
/// not even briefly.
pub(crate) fn write_private(path: &std::path::Path, text: &str, mode: u32) -> anyhow::Result<()> {
    use anyhow::Context;
    use std::io::Write;
    let dir = path.parent().context("path has no parent folder")?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = dir.join(format!(".{name}.{}.{n}.tmp", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;
    let mut f = opts.open(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    drop(f);
    #[cfg(unix)]
    {
        // `mode` is filtered by the umask on create; set it exactly.
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode))?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_home(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("velay-platform-test-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
