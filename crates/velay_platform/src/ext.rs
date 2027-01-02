//! The `platform.*` engine methods (and so the `platform_*` MCP tools).
//!
//! Params are strict: unknown fields are rejected before anything touches the disk. No method
//! ever returns a raw key; key reports carry only the masked form.

use crate::account::{CloudAccount, LocalAccount};
use crate::keys::{KeyStore, Provider, WORKERS};
use crate::ledger::{PriceTable, dollars};
use crate::license::License;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use velay_core::{ExtContext, Extension, ToolDef};

/// The platform extension. Reads keys, ledger and account from the Velay home on every call, so
/// changes made by the CLI or another process show up immediately.
pub struct Platform {
    home: PathBuf,
    keys: KeyStore,
    account: Arc<dyn CloudAccount>,
}

impl Default for Platform {
    fn default() -> Self {
        Platform::with_home(crate::velay_home())
    }
}

impl Platform {
    /// A platform extension on a specific Velay home (tests point this at a temp folder).
    pub fn with_home(home: PathBuf) -> Platform {
        let keys = KeyStore::open(&home);
        let account = Arc::new(LocalAccount::open(&home));
        Platform { home, keys, account }
    }

    /// The same, with a custom key store (hermetic env) and account backend.
    pub fn with_parts(home: PathBuf, keys: KeyStore, account: Arc<dyn CloudAccount>) -> Platform {
        Platform { home, keys, account }
    }
}

fn parse<T: DeserializeOwned>(method: &str, params: Value) -> Result<T> {
    serde_json::from_value(params).with_context(|| format!("bad params for {method}"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoParams {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetKey {
    provider: String,
    key: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RemoveKey {
    provider: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetWorker {
    worker: String,
    url: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    20
}

fn provider_enum() -> Value {
    json!(Provider::ALL.iter().map(|p| p.id()).collect::<Vec<_>>())
}

impl Extension for Platform {
    fn namespace(&self) -> &str {
        "platform"
    }

    fn tools(&self) -> Vec<ToolDef> {
        let empty = json!({"type": "object", "properties": {}, "additionalProperties": false});
        vec![
            ToolDef::new(
                "platform.keys_status",
                "Which generation providers have an API key (bring-your-own-key, free), where each \
                 key comes from (env var or ~/.velay/keys.json) and the key masked like sk-…abcd. \
                 Raw keys are never returned. Returns {keys: [{provider, env_var, source, masked, \
                 signup_url}], keys_file, workers: [{worker, env_var, source}]}. uses_key_of names the \
                 provider whose key is sent when one has none of its own. workers are the person's own \
                 GPU generators: source null means this machine hasn't been given the address, not \
                 that the worker is down. One that is asleep wakes on the next request.",
                empty.clone(),
            ),
            ToolDef::new(
                "platform.set_key",
                "Stores a provider API key in ~/.velay/keys.json (mode 0600) so generation uses the \
                 user's own account for free. Only call with a key the user gave you. Returns \
                 {provider, masked, shadowed_by_env}. The key is never echoed back.",
                json!({
                    "type": "object",
                    "properties": {
                        "provider": {"type": "string", "enum": provider_enum()},
                        "key": {"type": "string", "minLength": 8, "description": "the API key"}
                    },
                    "required": ["provider", "key"],
                    "additionalProperties": false
                }),
            ),
            ToolDef::new(
                "platform.remove_key",
                "Removes a provider key from ~/.velay/keys.json. Returns {provider, removed, \
                 still_set_by_env}.",
                json!({
                    "type": "object",
                    "properties": {"provider": {"type": "string", "enum": provider_enum()}},
                    "required": ["provider"],
                    "additionalProperties": false
                }),
            ),
            ToolDef::new(
                "platform.set_worker",
                "Saves the address of one of the person's own GPU workers (world, trellis or image) in \
                 ~/.velay/workers.json, so every Velay on this machine finds it, whichever shell \
                 started it. Only call with an address the user gave you: the worker's key is sent \
                 there. An empty url forgets it. Returns {worker, set, shadowed_by_env}. The address \
                 is private: keep it out of projects and repositories.",
                json!({
                    "type": "object",
                    "properties": {
                        "worker": {"type": "string", "enum": WORKERS.map(|w| w.id())},
                        "url": {"type": "string", "description": "https://...modal.run, or empty to forget it"}
                    },
                    "required": ["worker", "url"],
                    "additionalProperties": false
                }),
            ),
            ToolDef::new(
                "platform.credits_balance",
                "Velay credits (used for generation when there is no own key): {signed_in, account, \
                 balance_cents, held_cents, available_cents, available, prices: {op: {cents, unit, \
                 description}}}. Amounts are US cents.",
                empty.clone(),
            ),
            ToolDef::new(
                "platform.credits_history",
                "Recent credits ledger entries, newest last: [{seq, ts, kind: \
                 grant|reserve|commit|refund, op, reservation, cents, note}]. The ledger is \
                 hash-chained; a tampered ledger returns an error.",
                json!({
                    "type": "object",
                    "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 20}},
                    "additionalProperties": false
                }),
            ),
            ToolDef::new(
                "platform.plan_status",
                "The project's plan and splash: {plan: free|indie|studio, splash_setting, \
                 splash_shown (in play and exported builds; always true on free), verified \
                 (a signed-in account has this plan), account}. Set the plan in velay.json \
                 {\"license\": {\"plan\": \"indie\", \"splash\": false}}.",
                empty,
            ),
        ]
    }

    fn call(&mut self, ctx: ExtContext<'_>, method: &str, params: Value) -> Result<Value> {
        let params = if params.is_null() { json!({}) } else { params };
        match method {
            "platform.keys_status" => {
                let _: NoParams = parse(method, params)?;
                Ok(json!({"keys": self.keys.status()?, "keys_file": self.keys.path(), "workers": self.keys.workers()?}))
            }
            "platform.set_worker" => {
                let p: SetWorker = parse(method, params)?;
                let worker = Provider::parse(&p.worker)?;
                self.keys.set_worker(worker, &p.url)?;
                Ok(json!({
                    "worker": worker,
                    "set": !p.url.trim().is_empty(),
                    "shadowed_by_env": self.keys.env_url_var(worker),
                }))
            }
            "platform.set_key" => {
                let p: SetKey = parse(method, params)?;
                let provider = Provider::parse(&p.provider)?;
                let masked = self.keys.set(provider, &p.key)?;
                log::info!("stored a {provider} key ({masked})");
                Ok(json!({
                    "provider": provider,
                    "masked": masked,
                    "shadowed_by_env": self.keys.has_env_key(provider).then_some(provider.env_var()),
                }))
            }
            "platform.remove_key" => {
                let p: RemoveKey = parse(method, params)?;
                let provider = Provider::parse(&p.provider)?;
                let removed = self.keys.remove(provider)?;
                Ok(json!({
                    "provider": provider,
                    "removed": removed,
                    "still_set_by_env": self.keys.has_env_key(provider).then_some(provider.env_var()),
                }))
            }
            "platform.credits_balance" => {
                let _: NoParams = parse(method, params)?;
                let account = self.account.whoami()?;
                let b = self.account.balance()?;
                Ok(json!({
                    "signed_in": account.is_some(),
                    "account": account,
                    "balance_cents": b.balance_cents,
                    "held_cents": b.held_cents,
                    "available_cents": b.available_cents,
                    "available": dollars(b.available_cents),
                    "prices": PriceTable::load(&self.home)?.ops,
                }))
            }
            "platform.credits_history" => {
                let p: History = parse(method, params)?;
                if p.limit == 0 || p.limit > 1000 {
                    bail!("limit must be 1..=1000, got {}", p.limit);
                }
                Ok(json!(self.account.history(p.limit)?))
            }
            "platform.plan_status" => {
                let _: NoParams = parse(method, params)?;
                let license = match ctx.project_root {
                    Some(root) => License::read(root)?,
                    None => License::default(),
                };
                let account = self.account.whoami()?;
                let verified = account.as_ref().is_some_and(|a| a.plan >= license.plan);
                Ok(json!({
                    "plan": license.plan,
                    "splash_setting": license.splash,
                    "splash_shown": license.splash_required(),
                    "may_remove_splash": license.plan.may_remove_splash(),
                    "verified": verified,
                    "account": account,
                }))
            }
            _ => bail!("unknown platform method {method:?}; engine_tools lists every method"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::license::Plan;
    use velay_core::{OpLog, World};

    fn call(p: &mut Platform, root: Option<&std::path::Path>, m: &str, params: Value) -> Result<Value> {
        let mut log = OpLog::new(World::new());
        p.call(ExtContext { project_root: root, trunk: &mut log }, m, params)
    }

    #[test]
    fn methods_round_trip_without_leaking_keys() {
        let home = crate::test_home("ext");
        let account = Arc::new(LocalAccount::open(&home));
        let mut p = Platform::with_parts(home.clone(), KeyStore::with_env(&home, |_| None), account.clone());
        assert_eq!(p.tools().len(), 7);

        let r = call(&mut p, None, "platform.set_key", json!({"provider": "meshy", "key": "msy_SECRETSECRET9876"}))
            .unwrap();
        assert_eq!(r["masked"], "msy_…9876");
        let s = call(&mut p, None, "platform.keys_status", json!({})).unwrap();
        let text = s.to_string();
        assert!(!text.contains("SECRET"), "{text}");
        assert_eq!(s["keys"].as_array().unwrap().iter().find(|k| k["provider"] == "meshy").unwrap()["source"], "file");
        let url = "https://private.modal.run";
        let r = call(&mut p, None, "platform.set_worker", json!({"worker": "image", "url": url})).unwrap();
        assert_eq!((&r["worker"], &r["set"]), (&json!("image"), &json!(true)));
        let s = call(&mut p, None, "platform.keys_status", json!({})).unwrap();
        let image = s["workers"].as_array().unwrap().iter().find(|w| w["worker"] == "image").unwrap();
        assert_eq!(image["source"], "file");
        assert!(!s.to_string().contains("private.modal.run"), "{s}");
        let r = call(&mut p, None, "platform.remove_key", json!({"provider": "meshy"})).unwrap();
        assert_eq!(r["removed"], true);

        let b = call(&mut p, None, "platform.credits_balance", Value::Null).unwrap();
        assert_eq!((b["signed_in"].as_bool(), b["available_cents"].as_i64()), (Some(false), Some(0)));
        assert_eq!(b["prices"]["worldlabs.world_draft"]["cents"], 15);
        account.ledger().grant(500, "test").unwrap();
        let h = call(&mut p, None, "platform.credits_history", json!({"limit": 5})).unwrap();
        assert_eq!(h[0]["kind"], "grant");

        let root = crate::test_home("ext-project");
        std::fs::write(root.join("velay.json"), r#"{"name":"g","license":{"plan":"indie","splash":false}}"#).unwrap();
        let s = call(&mut p, Some(&root), "platform.plan_status", json!({})).unwrap();
        assert_eq!(
            (s["plan"].as_str(), s["splash_shown"].as_bool(), s["verified"].as_bool()),
            (Some("indie"), Some(false), Some(false))
        );
        account.sign_in_offline("a@b.co", Plan::Studio).unwrap();
        let s = call(&mut p, Some(&root), "platform.plan_status", json!({})).unwrap();
        assert_eq!(s["verified"], true);

        // Strict params: probes and typos fail before any IO.
        let e = call(&mut p, None, "platform.keys_status", json!({"__probe": true})).unwrap_err();
        assert!(format!("{e:#}").contains("unknown field"), "{e:#}");
        assert!(call(&mut p, None, "platform.set_key", json!({"provider": "nope", "key": "12345678910"})).is_err());
    }
}
