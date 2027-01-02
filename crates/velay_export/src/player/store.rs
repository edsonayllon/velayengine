//! Platform services for exported games: in-app purchases and
//! cloud save through the platform's own store, behind one interface.
//!
//! The game only touches data: it appends to [`Store::requests`] and reads [`Store::owned`];
//! it writes [`CloudSave::values`] and reads them back. Each frame, [`pump`] hands requests from a
//! non-test `Store` to the platform's [`StoreHost`] and applies what came back as ops, the way
//! input arrives from outside the simulation. Dev builds record those ops, so a session with a
//! purchase replays exactly.
//!
//! Hosts: [`ChannelHost`] for platforms whose store lives in host code (StoreKit 2 and iCloud in
//! the generated Swift app, which calls the `velay_embed_store_*` entry points), and the Meta
//! Platform SDK on Quest ([`super::meta`]).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Mutex;
use velay_core::{CloudSave, EntityId, Op, Store, StoreProduct, StoreRequest, World};

/// What a platform store reports back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoreResult {
    /// The product list with localized titles and prices.
    Products { products: Vec<StoreProduct> },
    /// A purchase finished: `purchased`, `pending` (Ask to Buy), `cancelled` or `failed`. A
    /// purchased one carries its `transaction` and `receipt` (StoreKit 2's JWS); a consumable
    /// stays unfinished (`Store.pending`) until the game finishes it. The host also reports
    /// unfinished purchases from earlier runs this way.
    Purchase {
        product: String,
        result: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transaction: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        receipt: Option<String>,
        /// Which store answered (`app_store`, `meta`, `google_play`, `steam`).
        #[serde(default, skip_serializing_if = "String::is_empty")]
        store: String,
    },
    /// Everything the player owns (after a restore, at launch, or when a transaction updates).
    /// `cached`: the device's own record, read because the store couldn't be reached (a Quest
    /// offline). It stands in for the store's list without counting as one (`Store.listed` stays
    /// as it was), and once the store has listed this run, its list wins.
    Owned {
        owned: Vec<String>,
        restored: bool,
        #[serde(default)]
        cached: bool,
        /// Why a restore didn't reach the store: `cancelled` (the player backed out of signing
        /// in) or `failed`. `Store.status` then reads `"cancelled restore"` or `"failed restore"`
        /// and not `"restored 0"`, which says there was nothing to find. Whatever the device knows
        /// is owned stays in `owned`, so a game with one product need say nothing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        problem: Option<String>,
    },
    /// The store's verdict on whether this player may run the app (Quest requires the check).
    /// `limited`: no verdict for now (no answer in time, a network error, an SDK that didn't
    /// start), so the game goes on without the store; a later try may still settle it. Neither
    /// entitled nor limited is a refusal. `reason` is `not_entitled`, `timeout`,
    /// `network_error` or `init_failed`.
    Entitlement {
        entitled: bool,
        #[serde(default)]
        limited: bool,
        reason: Option<String>,
    },
}

/// A platform's store.
pub trait StoreHost {
    /// The game asked for something; `products` are the ids the game sells.
    fn submit(&mut self, request: &StoreRequest, products: &[String]);
    /// The game's list, before its products are asked about: a store that treats an unlock and a
    /// consumable differently learns here which is which.
    fn selling(&mut self, _products: &[StoreProduct]) {}
    /// What came back since the last call.
    fn poll(&mut self) -> Vec<StoreResult>;
    /// Whose store this is ([`Store::platform`]): `meta`, `app_store`,
    /// `google_play`, `steam`, or empty.
    fn platform(&self) -> &'static str {
        ""
    }
    /// The player's id in this store, scoped to the app ([`Store::user`]): empty until the
    /// store has said who is playing, and where it never does.
    fn user(&self) -> String {
        String::new()
    }
    /// The game earned an achievement (its `achievement {id}` event): `id` is its name in the
    /// platform's own list. A host without achievements ignores it; one with them unlocks it,
    /// now or once it can (an unlocked one again is harmless).
    fn achievement(&mut self, _id: &str) {}
    /// Cloud save values changed in the game (push them out).
    fn cloud_push(&mut self, _values: &BTreeMap<String, Value>) {}
    /// Whether values from elsewhere are waiting to be pulled in.
    fn cloud_waiting(&self) -> bool {
        false
    }
    /// Cloud save values changed elsewhere (pull them in), if any.
    fn cloud_pull(&mut self) -> Option<BTreeMap<String, Value>> {
        None
    }
}

static PROVIDED: Mutex<Option<Box<dyn StoreHost + Send>>> = Mutex::new(None);

/// Hands a store to the next session, for one set up before there is a session (Steam's in
/// `main`, Google Play's as the activity starts).
pub fn provide(host: Box<dyn StoreHost + Send>) {
    *PROVIDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(host);
}

/// The store [`provide`]d, if any (a session takes it once).
pub(crate) fn take() -> Option<Box<dyn StoreHost>> {
    PROVIDED.lock().unwrap_or_else(|e| e.into_inner()).take().map(|h| h as Box<dyn StoreHost>)
}

/// A store whose other end is host code (Swift on Apple). The host takes requests as JSON with
/// [`ChannelHost::take_requests`] and pushes [`StoreResult`]s as JSON with
/// [`ChannelHost::push_json`].
#[derive(Default)]
pub struct ChannelHost {
    out: Vec<Value>,
    /// Sign-in through the same channel (`velay_core::Auth`).
    providers: Vec<String>,
    signed_in: Vec<super::auth::AuthResult>,
    results: Vec<StoreResult>,
    cloud_out: Option<BTreeMap<String, Value>>,
    cloud_in: Option<BTreeMap<String, Value>>,
}

impl ChannelHost {
    /// Queues a request for the host that isn't about the store (e.g. `{type: "haptic"}`).
    pub fn push_host(&mut self, request: Value) {
        self.out.push(request);
    }

    /// Requests since the last call, as a JSON array of
    /// `{type: "purchase", product} | {type: "restore"} | {type: "products", ids} |
    /// {type: "finish", transaction}` plus `{type: "cloud", values}` when cloud save changed.
    pub fn take_requests(&mut self) -> String {
        let mut out = std::mem::take(&mut self.out);
        if let Some(v) = self.cloud_out.take() {
            out.push(json!({"type": "cloud", "values": v}));
        }
        Value::Array(out).to_string()
    }

    /// One result (or a JSON array of them) from the host; `{type: "cloud", values}` delivers
    /// remote cloud save values, `{type: "link", url}` a link the player came by. Malformed JSON is logged and ignored.
    pub fn push_json(&mut self, json: &str) {
        let v: Value = match serde_json::from_str(json) {
            Ok(v) => v,
            Err(e) => {
                log::warn!("store result isn't JSON ({e}): {json}");
                return;
            }
        };
        let items = match v {
            Value::Array(a) => a,
            other => vec![other],
        };
        for item in items {
            if item["type"] == "providers" {
                self.providers = item["providers"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.as_str().map(String::from))
                    .collect();
                continue;
            }
            if item["type"] == "signed_in" {
                self.signed_in.push(super::auth::AuthResult {
                    provider: item["provider"].as_str().unwrap_or("").to_string(),
                    ok: item["ok"] == true,
                    credential: item["credential"].clone(),
                    error: item["error"].as_str().unwrap_or("").to_string(),
                });
                continue;
            }
            if item["type"] == "text_edit" {
                let text = |k: &str| item[k].as_str().unwrap_or_default();
                let id = item["id"].as_u64().unwrap_or_default();
                if let Some(e) = super::typing::edit(id, text("step"), text("value")) {
                    super::typing::push(e);
                }
                continue;
            }
            if item["type"] == "link" {
                super::links::push(item["url"].as_str().unwrap_or_default());
                continue;
            }
            if item["type"] == "cloud" {
                if let Ok(values) = serde_json::from_value(item["values"].clone()) {
                    self.cloud_in = Some(values);
                }
                continue;
            }
            match serde_json::from_value::<StoreResult>(item.clone()) {
                Ok(r) => self.results.push(r),
                Err(e) => log::warn!("unknown store result ({e}): {item}"),
            }
        }
    }
}

impl StoreHost for ChannelHost {
    fn submit(&mut self, request: &StoreRequest, products: &[String]) {
        let request = match request {
            StoreRequest::Purchase(id) => json!({"type": "purchase", "product": id}),
            StoreRequest::Restore => json!({"type": "restore", "ids": products}),
            StoreRequest::Products => json!({"type": "products", "ids": products}),
            StoreRequest::Finish(t) => json!({"type": "finish", "transaction": t}),
            // Steam's alone: no store in host code has orders.
            StoreRequest::Order { .. } => return,
        };
        self.out.push(request);
    }
    fn poll(&mut self) -> Vec<StoreResult> {
        std::mem::take(&mut self.results)
    }
    fn cloud_push(&mut self, values: &BTreeMap<String, Value>) {
        self.cloud_out = Some(values.clone());
    }
    fn cloud_waiting(&self) -> bool {
        self.cloud_in.is_some()
    }
    fn cloud_pull(&mut self) -> Option<BTreeMap<String, Value>> {
        self.cloud_in.take()
    }
}

impl super::auth::AuthHost for ChannelHost {
    fn providers(&self) -> Vec<String> {
        self.providers.clone()
    }
    fn sign_in(&mut self, provider: &str) {
        self.out.push(json!({"type": "sign_in", "provider": provider}));
    }
    fn poll(&mut self) -> Vec<super::auth::AuthResult> {
        std::mem::take(&mut self.signed_in)
    }
}

/// An event to emit: kind, entity and data.
pub type StoreEvent = (String, Option<EntityId>, Value);

/// Hands the game's cloud save to the host if it has changed, without a tick to follow. Not over
/// values from elsewhere the game hasn't seen: it joins those with its own first.
pub fn push_cloud(world: &World, host: &mut dyn StoreHost, st: &mut Services) {
    let Some(values) = world.view::<CloudSave>().iter().next().map(|(_, c)| c.values.clone()) else { return };
    if !host.cloud_waiting() && st.cloud_seen.as_ref() != Some(&values) {
        host.cloud_push(&values);
        st.cloud_seen = Some(values);
    }
}

/// Per-session state for [`pump`]: what cloud values were last synced.
#[derive(Default)]
pub struct Services {
    cloud_seen: Option<BTreeMap<String, Value>>,
    /// The product ids last asked about (asked again when the game's list changes, e.g. after
    /// its server's catalog arrives).
    asked_products: Option<Vec<String>>,
    /// The ticks whose `achievement` events have gone to the host (all before this one).
    achievements_to: u64,
}

/// The `Store.status` and the `entitlement {entitled, state, reason}` event of an entitlement
/// answer; `state` is `entitled`, `limited` or `refused`.
fn entitlement(e: EntityId, entitled: bool, limited: bool, reason: Option<String>) -> (String, StoreEvent) {
    let state = if entitled {
        "entitled"
    } else if limited {
        "limited"
    } else {
        "refused"
    };
    let status = match &reason {
        Some(r) if !entitled => format!("{state}: {r}"),
        _ => state.into(),
    };
    (status, ("entitlement".into(), Some(e), json!({"entitled": entitled, "state": state, "reason": reason})))
}

/// Hands the game's store requests to `host` and turns what came back into ops on `world`.
/// Returns the ops it applied (dev builds record them) and the events to emit.
pub fn pump(world: &mut World, host: &mut dyn StoreHost, st: &mut Services) -> (Vec<Op>, Vec<StoreEvent>) {
    let mut ops = Vec::new();
    let mut events = Vec::new();
    // The achievements the game earned since the last pump (`achievement {id}` events).
    if let Some(log) = world.resource::<velay_sim::Events>() {
        let from = st.achievements_to;
        // One already stamped for the coming tick (`emit_next`) waits for it: others may still be
        // earned on that tick.
        let now = world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
        for e in log.events.iter().filter(|e| (from..=now).contains(&e.tick) && e.kind == "achievement") {
            if let Some(id) = e.data["id"].as_str() {
                host.achievement(id);
            }
        }
        st.achievements_to = from.max(now + 1);
    }
    let store = world.view::<Store>().iter().find(|(_, s)| !s.test).map(|(e, s)| (e, s.clone()));
    if let Some((e, s)) = &store {
        let ids: Vec<String> = s.products.iter().map(|p| p.id.clone()).collect();
        // Localized prices come from the store: at start, and whenever the game's list changes.
        if st.asked_products.as_ref() != Some(&ids) {
            st.asked_products = Some(ids.clone());
            host.selling(&s.products);
            host.submit(&StoreRequest::Products, &ids);
        }
        if !s.requests.is_empty() {
            for r in &s.requests {
                host.submit(r, &ids);
            }
            ops.push(Op::Patch { entity: (*e).into(), component: "Store".into(), value: json!({"requests": []}) });
        }
    }
    let results = host.poll();
    if let Some((e, s)) = store {
        let mut owned = s.owned.clone();
        let mut products = s.products.clone();
        let mut status = s.status.clone();
        let mut pending = s.pending.clone();
        let mut listed = s.listed;
        // Finished ones leave the list as they go out.
        for r in &s.requests {
            if let StoreRequest::Finish(t) = r {
                pending.retain(|p| &p.transaction != t);
            }
        }
        for r in results {
            match r {
                StoreResult::Products { products: p } => {
                    // Keep the game's product order and kinds; take titles and prices from the store.
                    for got in p {
                        match products.iter_mut().find(|x| x.id == got.id) {
                            Some(x) => {
                                x.title = got.title;
                                x.price = got.price;
                            }
                            None => products.push(got),
                        }
                    }
                }
                StoreResult::Purchase { product, result, reason, transaction, receipt, store } => {
                    let consumable = products.iter().any(|p| p.id == product && p.kind == "consumable");
                    if result == "purchased" && !consumable && !owned.contains(&product) {
                        owned.push(product.clone());
                    }
                    if result == "purchased"
                        && consumable
                        && let Some(t) = &transaction
                        && !pending.iter().any(|p| &p.transaction == t)
                    {
                        pending.push(velay_core::StorePending {
                            transaction: t.clone(),
                            product: product.clone(),
                            receipt: receipt.clone().unwrap_or_default(),
                            store: store.clone(),
                        });
                    }
                    status = format!("{result} {product}");
                    events.push((
                        "purchase".into(),
                        Some(e),
                        json!({"product": product, "result": result, "reason": reason, "transaction": transaction,
                               "receipt": receipt, "store": store}),
                    ));
                }
                StoreResult::Owned { owned: o, restored, cached, problem } => {
                    if !cached {
                        owned = o;
                        listed = true;
                    } else if !listed {
                        owned = o;
                    }
                    if restored {
                        status = match &problem {
                            Some(why) => format!("{why} restore"),
                            None => format!("restored {}", owned.len()),
                        };
                        events.push(("restored".into(), Some(e), json!({"owned": owned, "problem": problem})));
                    }
                }
                StoreResult::Entitlement { entitled, limited, reason } => {
                    let (said, event) = entitlement(e, entitled, limited, reason);
                    status = said;
                    events.push(event);
                }
            }
        }
        let platform = host.platform();
        let user = host.user();
        if owned != s.owned
            || products != s.products
            || status != s.status
            || pending != s.pending
            || listed != s.listed
            || platform != s.platform
            || user != s.user
        {
            ops.push(Op::Patch {
                entity: e.into(),
                component: "Store".into(),
                value: json!({"owned": owned, "products": products, "status": status, "pending": pending, "listed": listed,
                              "platform": platform, "user": user}),
            });
        }
    } else if let Some((e, s)) = world.view::<Store>().iter().next().map(|(e, s)| (e, s.clone())) {
        // A test store answers purchases inside the simulation, but the platform's word on the
        // entitlement, and whose store it is, still reach the game.
        for r in results {
            if let StoreResult::Entitlement { entitled, limited, reason } = r {
                events.push(entitlement(e, entitled, limited, reason).1);
            }
        }
        let user = host.user();
        if s.platform != host.platform() || s.user != user {
            ops.push(Op::Patch {
                entity: e.into(),
                component: "Store".into(),
                value: json!({"platform": host.platform(), "user": user}),
            });
        }
    }
    // Cloud save: remote values in, local changes out.
    let cloud = world.view::<CloudSave>().iter().next().map(|(e, c)| (e, c.values.clone()));
    if let Some((e, values)) = cloud {
        if let Some(remote) = host.cloud_pull()
            && remote != values
        {
            ops.push(Op::Set { entity: e.into(), component: "CloudSave".into(), value: json!({"values": remote}) });
            st.cloud_seen = Some(remote);
        } else if st.cloud_seen.as_ref() != Some(&values) {
            host.cloud_push(&values);
            st.cloud_seen = Some(values);
        }
    }
    if !ops.is_empty()
        && let Err(err) = velay_core::ops::apply_batch(world, &ops)
    {
        log::warn!("store results couldn't be applied: {err}");
        return (Vec::new(), events);
    }
    (ops, events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> (World, EntityId) {
        let mut w = World::new();
        let e = w.spawn();
        w.set_json(e, "Store", json!({"products": [{"id": "unlock", "price": "$2.99", "kind": "non_consumable"}]}))
            .unwrap();
        w.set_json(e, "CloudSave", json!({"values": {"level": 3}})).unwrap();
        (w, e)
    }

    /// A host that records what it was given and answers with `results`.
    #[derive(Default)]
    struct Recorder {
        achievements: Vec<String>,
        results: Vec<StoreResult>,
    }

    impl StoreHost for Recorder {
        fn submit(&mut self, _request: &StoreRequest, _products: &[String]) {}
        fn poll(&mut self) -> Vec<StoreResult> {
            std::mem::take(&mut self.results)
        }
        fn achievement(&mut self, id: &str) {
            self.achievements.push(id.into());
        }
    }

    #[test]
    fn each_achievement_the_game_earns_goes_to_the_host_once() {
        let (mut w, _) = world();
        let (mut host, mut st) = (Recorder::default(), Services::default());
        let earn = |w: &mut World, tick: u64, id: &str| {
            w.resource_or_default::<velay_sim::Events>().events.push_back(velay_sim::Event {
                tick,
                kind: "achievement".into(),
                entity: None,
                name: None,
                data: json!({"id": id}),
            });
        };
        let at = |w: &mut World, tick| w.insert_resource(velay_core::Time { tick, ..Default::default() });
        at(&mut w, 3);
        earn(&mut w, 3, "RUNG_10");
        earn(&mut w, 3, "RUNG_EASY");
        pump(&mut w, &mut host, &mut st);
        pump(&mut w, &mut host, &mut st);
        assert_eq!(host.achievements, ["RUNG_10", "RUNG_EASY"]);
        // Something stamped for the next tick doesn't take the scan past it.
        earn(&mut w, 4, "RUNG_50");
        pump(&mut w, &mut host, &mut st);
        assert_eq!(host.achievements.len(), 2, "not yet");
        at(&mut w, 4);
        earn(&mut w, 4, "RUNG_100");
        pump(&mut w, &mut host, &mut st);
        assert_eq!(host.achievements, ["RUNG_10", "RUNG_EASY", "RUNG_50", "RUNG_100"]);
    }

    #[test]
    fn a_test_store_still_hears_the_entitlement_and_the_platform() {
        let (mut w, e) = world();
        let mut s = w.get::<Store>(e).unwrap();
        s.test = true;
        w.insert(e, s);
        struct Meta(Vec<StoreResult>);
        impl StoreHost for Meta {
            fn submit(&mut self, _: &StoreRequest, _: &[String]) {}
            fn poll(&mut self) -> Vec<StoreResult> {
                std::mem::take(&mut self.0)
            }
            fn platform(&self) -> &'static str {
                "meta"
            }
        }
        let mut host = Meta(vec![StoreResult::Entitlement {
            entitled: false,
            limited: false,
            reason: Some("not_entitled".into()),
        }]);
        let (_, events) = pump(&mut w, &mut host, &mut Services::default());
        assert_eq!(events[0].2["state"], "refused");
        assert_eq!(w.get::<Store>(e).unwrap().platform, "meta");
    }

    #[test]
    fn the_store_says_who_is_playing_once_it_knows() {
        struct Meta(String);
        impl StoreHost for Meta {
            fn submit(&mut self, _: &StoreRequest, _: &[String]) {}
            fn poll(&mut self) -> Vec<StoreResult> {
                Vec::new()
            }
            fn platform(&self) -> &'static str {
                "meta"
            }
            fn user(&self) -> String {
                self.0.clone()
            }
        }
        for test in [false, true] {
            let (mut w, e) = world();
            let mut s = w.get::<Store>(e).unwrap();
            s.test = test;
            w.insert(e, s);
            let mut host = Meta(String::new());
            let mut st = Services::default();
            pump(&mut w, &mut host, &mut st);
            assert_eq!(w.get::<Store>(e).unwrap().user, "", "not known yet");
            host.0 = "7351920468213579".into();
            pump(&mut w, &mut host, &mut st);
            assert_eq!(w.get::<Store>(e).unwrap().user, "7351920468213579", "test store: {test}");
        }
    }

    #[test]
    fn the_entitlement_lands_as_an_event_with_its_state() {
        let (mut w, e) = world();
        let (mut host, mut st) = (Recorder::default(), Services::default());
        for (result, state) in [
            (StoreResult::Entitlement { entitled: false, limited: true, reason: Some("timeout".into()) }, "limited"),
            (
                StoreResult::Entitlement { entitled: false, limited: false, reason: Some("not_entitled".into()) },
                "refused",
            ),
            (StoreResult::Entitlement { entitled: true, limited: false, reason: None }, "entitled"),
        ] {
            host.results.push(result);
            let (_, events) = pump(&mut w, &mut host, &mut st);
            assert_eq!(events[0].0, "entitlement");
            assert_eq!(events[0].2["state"], state);
            assert!(w.get::<Store>(e).unwrap().status.starts_with(state));
        }
    }

    /// Until the platform has listed what is owned, an empty list means "not known"; once it
    /// has, the game can tell a product that isn't owned from one it hasn't heard about.
    #[test]
    fn the_store_says_when_it_has_listed_what_is_owned() {
        let (mut w, e) = world();
        let (mut host, mut st) = (ChannelHost::default(), Services::default());
        pump(&mut w, &mut host, &mut st);
        assert!(!w.get::<Store>(e).unwrap().listed);
        host.push_json(r#"{"type":"owned","owned":[],"restored":false}"#);
        pump(&mut w, &mut host, &mut st);
        let s = w.get::<Store>(e).unwrap();
        assert!(s.listed && s.owned.is_empty());
    }

    /// The device's own record (a Quest offline) fills `owned` without listing it, so a game
    /// keeps what it remembers; once the store itself has listed, a late record from the device
    /// doesn't overwrite it.
    #[test]
    fn the_devices_record_stands_in_until_the_store_lists() {
        let (mut w, e) = world();
        let (mut host, mut st) = (ChannelHost::default(), Services::default());
        host.push_json(r#"{"type":"owned","owned":["unlock"],"restored":false,"cached":true}"#);
        pump(&mut w, &mut host, &mut st);
        let s = w.get::<Store>(e).unwrap();
        assert!(!s.listed && s.owned == ["unlock"]);
        host.push_json(r#"{"type":"owned","owned":["unlock","skin"],"restored":false}"#);
        pump(&mut w, &mut host, &mut st);
        host.push_json(r#"{"type":"owned","owned":[],"restored":true,"cached":true}"#);
        let (_, events) = pump(&mut w, &mut host, &mut st);
        let s = w.get::<Store>(e).unwrap();
        assert!(s.listed && s.owned == ["unlock", "skin"], "{:?}", s.owned);
        assert_eq!(events[0].0, "restored", "a restore still hears its answer");
    }

    /// StoreKit's consumable: the receipt lands in `pending`, `finish` goes back to the host and
    /// takes it off the list.
    #[test]
    fn consumables_carry_receipts_until_the_game_finishes_them() {
        let mut w = World::new();
        let e = w.spawn();
        w.set_json(e, "Store", json!({"products": [{"id": "gems", "price": "$4.99", "kind": "consumable"}]})).unwrap();
        let (mut host, mut st) = (ChannelHost::default(), Services::default());
        host.push_json(
            r#"{"type":"purchase","product":"gems","result":"purchased","transaction":"2000001","receipt":"eyJ.jws.sig","store":"app_store"}"#,
        );
        let (_, events) = pump(&mut w, &mut host, &mut st);
        assert_eq!(events[0].2["receipt"], "eyJ.jws.sig");
        let s = w.get::<Store>(e).unwrap();
        assert!(s.owned.is_empty(), "consumables aren't owned");
        assert_eq!(s.pending[0].transaction, "2000001");
        assert_eq!(s.pending[0].store, "app_store");
        // Reported again (unfinished at the next launch): still one.
        host.push_json(r#"{"type":"purchase","product":"gems","result":"purchased","transaction":"2000001","receipt":"eyJ.jws.sig"}"#);
        pump(&mut w, &mut host, &mut st);
        assert_eq!(w.get::<Store>(e).unwrap().pending.len(), 1);
        host.take_requests();
        let mut s = w.get::<Store>(e).unwrap();
        s.requests.push(StoreRequest::Finish("2000001".into()));
        w.insert(e, s);
        pump(&mut w, &mut host, &mut st);
        let out: Value = serde_json::from_str(&host.take_requests()).unwrap();
        assert_eq!(out[0], json!({"type": "finish", "transaction": "2000001"}));
        assert!(w.get::<Store>(e).unwrap().pending.is_empty());
    }

    #[test]
    fn requests_go_out_and_results_land_as_ops() {
        let (mut w, e) = world();
        let mut host = ChannelHost::default();
        let mut st = Services::default();
        let mut s = w.get::<Store>(e).unwrap();
        s.requests.push(StoreRequest::Purchase("unlock".into()));
        w.insert(e, s);
        let (ops, _) = pump(&mut w, &mut host, &mut st);
        assert_eq!(ops.len(), 1, "requests cleared");
        let out: Value = serde_json::from_str(&host.take_requests()).unwrap();
        assert_eq!(out[0]["type"], "products");
        assert_eq!(out[1], json!({"type": "purchase", "product": "unlock"}));
        assert_eq!(out[2], json!({"type": "cloud", "values": {"level": 3}}), "cloud save pushed once");
        // The host (StoreKit) answers: a localized price, then the purchase.
        host.push_json(
            r#"[{"type":"products","products":[{"id":"unlock","title":"Every puzzle","price":"2,99 €","kind":""}]},
                          {"type":"purchase","product":"unlock","result":"purchased"}]"#,
        );
        let (ops, events) = pump(&mut w, &mut host, &mut st);
        assert_eq!(ops.len(), 1);
        let s = w.get::<Store>(e).unwrap();
        assert!(s.owns("unlock"));
        assert_eq!(s.products[0].price, "2,99 €");
        assert_eq!(s.products[0].kind, "non_consumable", "the game's kind is kept");
        assert_eq!(events[0].0, "purchase");
        // Restore on a new device; and remote cloud values arrive.
        host.push_json(r#"{"type":"owned","owned":["unlock"],"restored":true}"#);
        host.push_json(r#"{"type":"cloud","values":{"level":9}}"#);
        let (_, events) = pump(&mut w, &mut host, &mut st);
        assert_eq!(events[0].0, "restored");
        assert_eq!(w.get::<CloudSave>(e).unwrap().values["level"], 9);
        // A restore that never reached the store says so, and takes nothing away.
        host.push_json(r#"{"type":"owned","owned":["unlock"],"restored":true,"problem":"failed"}"#);
        pump(&mut w, &mut host, &mut st);
        assert_eq!(w.get::<Store>(e).unwrap().status, "failed restore");
        assert!(w.get::<Store>(e).unwrap().owns("unlock"));
        host.push_json(r#"{"type":"owned","owned":[],"restored":true,"cached":true,"problem":"failed"}"#);
        let (_, events) = pump(&mut w, &mut host, &mut st);
        assert_eq!(w.get::<Store>(e).unwrap().status, "failed restore");
        assert_eq!(events[0].2["problem"], "failed");
        assert!(w.get::<Store>(e).unwrap().owns("unlock"), "the store's list stands");
        // Nothing new: nothing pushed, no ops.
        let (ops, _) = pump(&mut w, &mut host, &mut st);
        assert!(ops.is_empty());
        assert_eq!(host.take_requests(), "[]");
    }

    #[test]
    fn leaving_hands_over_the_cloud_save_without_another_tick() {
        let (mut w, e) = world();
        let (mut host, mut st) = (ChannelHost::default(), Services::default());
        pump(&mut w, &mut host, &mut st);
        host.take_requests();
        let set = |w: &mut World, n: i32| {
            let mut c = w.get::<CloudSave>(e).unwrap();
            c.values.insert("level".into(), json!(n));
            w.insert(e, c);
        };
        set(&mut w, 4);
        push_cloud(&w, &mut host, &mut st);
        assert!(host.take_requests().contains(r#""level":4"#));
        push_cloud(&w, &mut host, &mut st);
        assert_eq!(host.take_requests(), "[]", "once");
        // Another device's values are here and the game hasn't joined them: they aren't written over.
        host.push_json(r#"{"type":"cloud","values":{"level":9}}"#);
        set(&mut w, 5);
        push_cloud(&w, &mut host, &mut st);
        assert_eq!(host.take_requests(), "[]");
    }

    #[test]
    fn test_stores_are_left_to_the_simulation() {
        let (mut w, e) = world();
        let mut s = w.get::<Store>(e).unwrap();
        s.test = true;
        s.requests.push(StoreRequest::Restore);
        w.insert(e, s);
        let mut host = ChannelHost::default();
        pump(&mut w, &mut host, &mut Services::default());
        assert_eq!(w.get::<Store>(e).unwrap().requests.len(), 1);
    }
}
