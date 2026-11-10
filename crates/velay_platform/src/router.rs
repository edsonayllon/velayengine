//! Decides how each generation request is paid for:
//!
//! 1. **BYOK** — the user has a key for the provider (env var or keys.json): call the provider
//!    directly with it. Free; nothing is metered.
//! 2. **Credits** — no key, but the user is signed in with enough available credits: the request
//!    goes through Velay (the cloud proxy, `POST /v1/generate/...`) and is metered.
//! 3. Otherwise an error that names both fixes, with the provider's key URL and the price.

use crate::account::CloudAccount;
use crate::keys::{KeySource, KeyStore, Provider, Secret};
use crate::ledger::{Meter, NoopMeter, PriceTable, dollars};
use anyhow::{Result, bail};
use std::sync::Arc;

/// How a request is paid for.
#[derive(Debug)]
pub enum Route {
    /// Call the provider with the user's own key.
    Byok { provider: Provider, key: Secret, source: KeySource },
    /// Call through Velay and spend credits.
    Credits { provider: Provider },
}

/// A routing decision for one request.
pub struct Routed {
    pub route: Route,
    /// The operation id, e.g. `meshy.text_to_3d_preview`.
    pub op: String,
    /// The price-table estimate for the request, in cents (what credits would cost; also shown
    /// for BYOK so agents can tell the user what the provider will roughly bill).
    pub est_cents: u32,
    /// The meter to wrap the job in: a no-op for BYOK, the account's credits otherwise.
    pub meter: Arc<dyn Meter>,
}

impl std::fmt::Debug for Routed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Routed")
            .field("route", &self.route)
            .field("op", &self.op)
            .field("est_cents", &self.est_cents)
            .finish()
    }
}

/// Routes generation requests.
pub struct Router {
    pub keys: KeyStore,
    pub prices: PriceTable,
    pub account: Arc<dyn CloudAccount>,
}

impl Router {
    pub fn new(keys: KeyStore, prices: PriceTable, account: Arc<dyn CloudAccount>) -> Router {
        Router { keys, prices, account }
    }

    /// Routes `units` of `op` (`<provider>.<operation>`).
    pub fn route(&self, op: &str, units: u32) -> Result<Routed> {
        let provider = Provider::parse(PriceTable::provider_of(op))?;
        let est_cents = self.prices.estimate(op, units)?;
        if let Some((key, source)) = self.keys.get(provider)? {
            return Ok(Routed {
                route: Route::Byok { provider, key, source },
                op: op.to_string(),
                est_cents,
                meter: Arc::new(NoopMeter),
            });
        }
        let byok_hint = format!(
            "bring your own {provider} key (free): get one at {} and call platform.set_key \
             {{\"provider\":\"{provider}\",\"key\":\"...\"}} or export {}",
            provider.signup_url(),
            provider.env_var()
        );
        let signed_in = match self.account.whoami() {
            Ok(a) => a,
            Err(e) => {
                log::warn!("account check failed: {e:#}");
                None
            }
        };
        if signed_in.is_none() {
            bail!(
                "{op} needs a {provider} API key or Velay credits. Either {byok_hint}; or sign in to \
                 Velay and use credits (about {} for this request)",
                dollars(est_cents as i64)
            );
        }
        let bal = self.account.balance()?;
        if bal.available_cents < est_cents as i64 {
            bail!(
                "not enough Velay credits for {op}: it needs about {}, and {} is available. Buy \
                 credits, or {byok_hint}",
                dollars(est_cents as i64),
                dollars(bal.available_cents)
            );
        }
        Ok(Routed { route: Route::Credits { provider }, op: op.to_string(), est_cents, meter: self.account.meter() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::LocalAccount;
    use crate::license::Plan;

    #[test]
    fn byok_then_credits_then_error() {
        let home = crate::test_home("router");
        let account = Arc::new(LocalAccount::open(&home));
        let keys = KeyStore::with_env(&home, |_| None);
        let r = Router::new(keys.clone(), PriceTable::default(), account.clone());

        let e = r.route("meshy.text_to_3d_preview", 1).unwrap_err().to_string();
        assert!(e.contains("MESHY_API_KEY") && e.contains("platform.set_key") && e.contains("$0.20"), "{e}");

        account.sign_in_offline("a@b.co", Plan::Free).unwrap();
        let e = r.route("meshy.text_to_3d_preview", 1).unwrap_err().to_string();
        assert!(e.contains("not enough Velay credits"), "{e}");

        account.ledger().grant(100, "test").unwrap();
        let routed = r.route("meshy.text_to_3d_preview", 1).unwrap();
        assert!(matches!(routed.route, Route::Credits { provider: Provider::Meshy }));
        let res = routed.meter.reserve(&routed.op, routed.est_cents).unwrap();
        routed.meter.commit(&res, 20).unwrap();
        assert_eq!(account.balance().unwrap().balance_cents, 80);

        keys.set(Provider::Meshy, "msy_userkey_123456").unwrap();
        let routed = r.route("meshy.text_to_3d_preview", 1).unwrap();
        assert!(matches!(routed.route, Route::Byok { provider: Provider::Meshy, .. }));
        let res = routed.meter.reserve(&routed.op, routed.est_cents).unwrap();
        assert!(!res.metered);
        routed.meter.commit(&res, 20).unwrap();
        assert_eq!(account.balance().unwrap().balance_cents, 80, "BYOK spends no credits");
        assert!(!format!("{routed:?}").contains("userkey"), "Debug must not print keys");

        assert!(r.route("bogus.op", 1).unwrap_err().to_string().contains("unknown provider"));
    }
}
