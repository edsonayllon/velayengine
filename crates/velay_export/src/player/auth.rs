//! Platform sign-in for exported games, behind one interface (the `Auth` component's host).
//!
//! The game appends a provider to `Auth.requests`; [`pump`] hands it to the platform's
//! [`AuthHost`] and turns what comes back into a `signed_in` event (the credential travels only
//! in the event) and an `Auth.status` op. Hosts: the Swift app on Apple devices (Sign in with
//! Apple, Game Center) through the store channel, Steam's session ticket (feature `steam`).
//! Without a host, a request fails with a reason the game can show.

use serde_json::{Value, json};
use std::sync::Mutex;
use velay_core::{Auth, EntityId, Op, World};

/// What a sign-in returned.
#[derive(Clone, Debug, PartialEq)]
pub struct AuthResult {
    pub provider: String,
    pub ok: bool,
    /// What the game's server checks (see `velay_core::Auth`).
    pub credential: Value,
    pub error: String,
}

/// A platform's sign-in.
pub trait AuthHost {
    /// What this device can sign in with.
    fn providers(&self) -> Vec<String>;
    /// The game asked to sign in with `provider`.
    fn sign_in(&mut self, provider: &str);
    /// What came back since the last call.
    fn poll(&mut self) -> Vec<AuthResult>;
}

static PROVIDED: Mutex<Option<Box<dyn AuthHost + Send>>> = Mutex::new(None);

/// Hands a sign-in host to the next session (Steam sets it up in `main`, before the window).
pub fn provide(host: Box<dyn AuthHost + Send>) {
    *PROVIDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(host);
}

/// The host [`provide`]d, if any (a session takes it once).
pub fn take() -> Option<Box<dyn AuthHost + Send>> {
    PROVIDED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// An event to emit: kind, entity and data.
pub type AuthEvent = (String, Option<EntityId>, Value);

/// Hands the game's sign-in requests to `host` and turns results into ops and `signed_in`
/// events. Test `Auth`s are left to the simulation.
pub fn pump(world: &mut World, host: Option<&mut dyn AuthHost>) -> (Vec<Op>, Vec<AuthEvent>) {
    let Some((e, a)) = world.view::<Auth>().iter().find(|(_, a)| !a.test).map(|(e, a)| (e, a.clone())) else {
        return (Vec::new(), Vec::new());
    };
    let mut events = Vec::new();
    let mut status = a.status.clone();
    let mut results = Vec::new();
    let providers = match host {
        Some(h) => {
            for p in &a.requests {
                h.sign_in(p);
            }
            results = h.poll();
            h.providers()
        }
        None => {
            for p in &a.requests {
                results.push(AuthResult {
                    provider: p.clone(),
                    ok: false,
                    credential: Value::Null,
                    error: format!("{p} sign-in isn't available on this platform"),
                });
            }
            Vec::new()
        }
    };
    for r in results {
        status = if r.ok { format!("signed_in {}", r.provider) } else { format!("failed {}: {}", r.provider, r.error) };
        events.push((
            "signed_in".to_string(),
            Some(e),
            json!({"provider": r.provider, "ok": r.ok, "credential": r.credential, "error": r.error}),
        ));
    }
    let mut ops = Vec::new();
    if !a.requests.is_empty() || status != a.status || providers != a.providers {
        ops.push(Op::Patch {
            entity: e.into(),
            component: "Auth".into(),
            value: json!({"requests": [], "status": status, "providers": providers}),
        });
    }
    if !ops.is_empty()
        && let Err(err) = velay_core::ops::apply_batch(world, &ops)
    {
        log::warn!("sign-in results couldn't be applied: {err}");
        return (Vec::new(), events);
    }
    (ops, events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::store::ChannelHost;

    #[test]
    fn the_channel_carries_sign_ins_both_ways() {
        let mut w = World::new();
        let e = w.spawn();
        w.set_json(e, "Auth", json!({"requests": ["apple"]})).unwrap();
        let mut host = ChannelHost::default();
        host.push_json(r#"{"type":"providers","providers":["apple","game_center"]}"#);
        pump(&mut w, Some(&mut host));
        let out: Value = serde_json::from_str(&host.take_requests()).unwrap();
        assert_eq!(out[0], json!({"type": "sign_in", "provider": "apple"}));
        let a = w.get::<Auth>(e).unwrap();
        assert_eq!(a.providers, vec!["apple", "game_center"]);
        assert!(a.requests.is_empty());
        // The Swift host answers with Apple's identity token.
        host.push_json(r#"{"type":"signed_in","provider":"apple","ok":true,"credential":{"token":"eyJ.id.token"}}"#);
        let (_, events) = pump(&mut w, Some(&mut host));
        assert_eq!(events[0].0, "signed_in");
        assert_eq!(events[0].2["credential"]["token"], "eyJ.id.token");
        assert_eq!(w.get::<Auth>(e).unwrap().status, "signed_in apple");
    }

    #[test]
    fn without_a_host_a_sign_in_says_why() {
        let mut w = World::new();
        let e = w.spawn();
        w.set_json(e, "Auth", json!({"requests": ["steam"]})).unwrap();
        let (_, events) = pump(&mut w, None);
        assert_eq!(events[0].2["ok"], false);
        assert!(events[0].2["error"].as_str().unwrap().contains("isn't available"));
        assert!(w.get::<Auth>(e).unwrap().requests.is_empty());
    }
}
