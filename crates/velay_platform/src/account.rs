//! Velay accounts: who is signed in, their plan, and where their credits live.
//!
//! [`CloudAccount`] is the seam. [`LocalAccount`] is the offline implementation used today: the
//! sign-in is `<velay home>/account.json` and the credits are the local [`Ledger`]. [`HttpAccount`]
//! is the stub for the real service; its endpoints are listed in
//! [`HttpAccount::ENDPOINTS`]. Every method on it fails with an actionable error until the
//! service exists.

use crate::keys::Secret;
use crate::ledger::{Balance, Entry, Ledger, Meter, Reservation};
use crate::license::Plan;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A signed-in account.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountInfo {
    pub email: String,
    #[serde(default)]
    pub plan: Plan,
    /// True when this sign-in was never verified by the cloud service.
    #[serde(default)]
    pub offline: bool,
}

/// An account backend: sign-in, plan and credits.
pub trait CloudAccount: Send + Sync {
    /// The signed-in account, or `None`.
    fn whoami(&self) -> Result<Option<AccountInfo>>;
    /// Credits totals.
    fn balance(&self) -> Result<Balance>;
    /// The last `limit` ledger entries, newest last.
    fn history(&self, limit: usize) -> Result<Vec<Entry>>;
    /// The meter that spends this account's credits.
    fn meter(&self) -> Arc<dyn Meter>;
}

/// `account.json` (mode 0600). `token` is the cloud session token once the service exists.
#[derive(Serialize, Deserialize)]
struct AccountFile {
    email: String,
    #[serde(default)]
    plan: Plan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    token: Option<String>,
}

/// The offline account: `account.json` + the local ledger.
pub struct LocalAccount {
    home: PathBuf,
    ledger: Arc<Ledger>,
}

impl LocalAccount {
    pub fn open(home: &Path) -> LocalAccount {
        LocalAccount { home: home.to_path_buf(), ledger: Arc::new(Ledger::open(home)) }
    }

    /// The local ledger.
    pub fn ledger(&self) -> &Arc<Ledger> {
        &self.ledger
    }

    fn path(&self) -> PathBuf {
        self.home.join("account.json")
    }

    /// Records an offline sign-in (development and tests; the real flow is `velay login`
    /// against the cloud, which writes the same file with a token).
    pub fn sign_in_offline(&self, email: &str, plan: Plan) -> Result<()> {
        if !email.contains('@') {
            bail!("{email:?} is not an email address");
        }
        crate::keys::make_private_dir(&self.home)?;
        let f = AccountFile { email: email.to_string(), plan, token: None };
        crate::write_private(&self.path(), &serde_json::to_string_pretty(&f)?, 0o600)
    }

    /// Removes the sign-in. The ledger stays.
    pub fn sign_out(&self) -> Result<()> {
        match std::fs::remove_file(self.path()) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
}

impl CloudAccount for LocalAccount {
    fn whoami(&self) -> Result<Option<AccountInfo>> {
        let text = match std::fs::read_to_string(self.path()) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("reading {}", self.path().display())),
        };
        let f: AccountFile = serde_json::from_str(&text).map_err(|e| {
            anyhow::anyhow!("{} is not valid (line {}); sign in again", self.path().display(), e.line())
        })?;
        Ok(Some(AccountInfo { email: f.email, plan: f.plan, offline: f.token.is_none() }))
    }

    fn balance(&self) -> Result<Balance> {
        self.ledger.balance()
    }

    fn history(&self, limit: usize) -> Result<Vec<Entry>> {
        self.ledger.history(limit)
    }

    fn meter(&self) -> Arc<dyn Meter> {
        self.ledger.clone()
    }
}

/// The future Velay cloud account service. A stub: it holds the base URL and session token and
/// documents the API, and every call fails until the service is live.
pub struct HttpAccount {
    pub base_url: String,
    pub token: Option<Secret>,
}

impl HttpAccount {
    /// The default service URL.
    pub const DEFAULT_URL: &'static str = "https://api.velay.dev";

    /// `(method, path, purpose)` for every endpoint the client will call.
    pub const ENDPOINTS: &'static [(&'static str, &'static str, &'static str)] = &[
        ("POST", "/v1/auth/device", "start a device-code sign-in (velay login)"),
        ("POST", "/v1/auth/token", "exchange the device code for a session token"),
        ("GET", "/v1/account", "email, plan, entitlements"),
        ("GET", "/v1/credits", "balance, held, available"),
        ("GET", "/v1/credits/history", "ledger entries, newest last"),
        ("POST", "/v1/credits/reservations", "reserve credits for an operation"),
        ("POST", "/v1/credits/reservations/{id}/commit", "charge the actual cost"),
        ("POST", "/v1/credits/reservations/{id}/refund", "release the hold"),
        ("POST", "/v1/generate/{provider}/{operation}", "run a generation with Velay's provider key"),
        ("GET", "/v1/jobs/{id}", "poll a generation job"),
        ("GET", "/v1/prices", "the current price table"),
        ("POST", "/v1/builds", "queue a cloud build (iOS, visionOS, Quest, Steam)"),
    ];

    pub fn new(base_url: impl Into<String>, token: Option<Secret>) -> HttpAccount {
        HttpAccount { base_url: base_url.into(), token }
    }

    fn unavailable(&self) -> anyhow::Error {
        anyhow::anyhow!(
            "Velay cloud accounts at {} are not live yet. Use your own provider keys \
             (platform.set_key, free) or the offline account",
            self.base_url
        )
    }
}

struct HttpMeter(String);

impl Meter for HttpMeter {
    fn reserve(&self, _op: &str, _est_cents: u32) -> Result<Reservation> {
        bail!("Velay cloud credits at {} are not live yet; bring your own key with platform.set_key", self.0)
    }
    fn commit(&self, _r: &Reservation, _actual_cents: u32) -> Result<()> {
        bail!("Velay cloud credits at {} are not live yet", self.0)
    }
    fn refund(&self, _r: &Reservation) -> Result<()> {
        bail!("Velay cloud credits at {} are not live yet", self.0)
    }
}

impl CloudAccount for HttpAccount {
    fn whoami(&self) -> Result<Option<AccountInfo>> {
        Err(self.unavailable())
    }
    fn balance(&self) -> Result<Balance> {
        Err(self.unavailable())
    }
    fn history(&self, _limit: usize) -> Result<Vec<Entry>> {
        Err(self.unavailable())
    }
    fn meter(&self) -> Arc<dyn Meter> {
        Arc::new(HttpMeter(self.base_url.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_sign_in() {
        let a = LocalAccount::open(&crate::test_home("account"));
        assert!(a.whoami().unwrap().is_none());
        a.sign_in_offline("dev@example.com", Plan::Indie).unwrap();
        let info = a.whoami().unwrap().unwrap();
        assert_eq!((info.email.as_str(), info.plan, info.offline), ("dev@example.com", Plan::Indie, true));
        a.sign_out().unwrap();
        assert!(a.whoami().unwrap().is_none());
        let h = HttpAccount::new(HttpAccount::DEFAULT_URL, None);
        assert!(h.whoami().unwrap_err().to_string().contains("platform.set_key"));
        assert!(h.meter().reserve("meshy.rig", 10).is_err());
    }
}
