//! In-app purchases with the test store: the $2.99 unlock buys,
//! a backed-out purchase is cancelled, and restore reports what's owned, deterministically.

use serde_json::json;
use velay_core::{EntityRef, Input, Store, StoreRequest, Time, World};
use velay_sim::drain_events;

#[test]
fn the_unlock_buys_cancels_and_restores() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    let mut s = velay_sim::schedule();
    let e = w.spawn();
    w.set_name(e, Some("store".into())).unwrap();
    w.set_json(
        e,
        "Store",
        json!({"test": true, "products": [{"id": "unlock", "title": "Every puzzle", "price": "$2.99", "kind": "non_consumable"}]}),
    )
    .unwrap();
    let request = |w: &mut World, r: StoreRequest| {
        let mut st = w.get::<Store>(e).unwrap();
        st.requests.push(r);
        w.insert(e, st);
    };

    // The player backs out of the first purchase sheet.
    let mut st = w.get::<Store>(e).unwrap();
    st.test_cancel = vec!["unlock".into()];
    w.insert(e, st);
    request(&mut w, StoreRequest::Purchase("unlock".into()));
    s.run_ticks(&mut w, 1);
    let ev = drain_events(&mut w);
    assert_eq!(ev[0].data["result"], "cancelled");
    assert!(!w.get::<Store>(e).unwrap().owns("unlock"));

    // Then buys it.
    let mut st = w.get::<Store>(e).unwrap();
    st.test_cancel.clear();
    w.insert(e, st);
    request(&mut w, StoreRequest::Purchase("unlock".into()));
    request(&mut w, StoreRequest::Purchase("nope".into()));
    s.run_ticks(&mut w, 1);
    let ev = drain_events(&mut w);
    assert_eq!((ev[0].kind.as_str(), ev[0].data["result"].as_str()), ("purchase", Some("purchased")));
    assert_eq!(ev[1].data["result"], "failed", "unknown products fail with a reason: {:?}", ev[1].data);
    let st = w.get::<Store>(e).unwrap();
    assert!(st.owns("unlock") && st.requests.is_empty());

    // A new device: restore reports the unlock.
    request(&mut w, StoreRequest::Restore);
    s.run_ticks(&mut w, 1);
    let ev = drain_events(&mut w);
    assert_eq!(ev[0].kind, "restored");
    assert_eq!(ev[0].data["owned"], json!(["unlock"]));
    assert_eq!(w.resolve(&EntityRef::Name("store".into())).unwrap(), e);
}

/// A consumable (Gems): the purchase carries a transaction and a receipt for the game's
/// server, and waits in `Store.pending` until the game finishes it.
#[test]
fn a_consumable_waits_with_its_receipt_until_finished() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    let mut s = velay_sim::schedule();
    let e = w.spawn();
    w.set_json(
        e,
        "Store",
        json!({"test": true, "products": [{"id": "gems_500", "price": "$4.99", "kind": "consumable"}]}),
    )
    .unwrap();
    let mut st = w.get::<Store>(e).unwrap();
    st.requests.push(StoreRequest::Purchase("gems_500".into()));
    w.insert(e, st);
    s.step(&mut w);
    let bought = drain_events(&mut w).into_iter().find(|ev| ev.kind == "purchase").expect("a purchase event");
    assert_eq!(bought.data["transaction"], "test-1");
    assert_eq!(bought.data["receipt"], "test:gems_500:test-1");
    let st = w.get::<Store>(e).unwrap();
    assert!(!st.owns("gems_500"), "a consumable isn't owned, it's granted");
    assert_eq!(st.pending.len(), 1);
    assert_eq!(st.pending[0].receipt, "test:gems_500:test-1");
    // The server granted it: finish.
    let mut st = w.get::<Store>(e).unwrap();
    st.requests.push(StoreRequest::Finish("test-1".into()));
    w.insert(e, st);
    s.step(&mut w);
    assert!(w.get::<Store>(e).unwrap().pending.is_empty());
}

/// The test sign-in answers at once, with a credential named for the provider.
#[test]
fn the_test_provider_signs_in() {
    let mut w = World::new();
    velay_sim::setup(&mut w);
    w.insert_resource(Time::default());
    w.insert_resource(Input::default());
    let mut s = velay_sim::schedule();
    let e = w.spawn();
    w.set_json(e, "Auth", json!({"test": true, "providers": ["apple"], "requests": ["apple"]})).unwrap();
    s.step(&mut w);
    let ev = drain_events(&mut w).into_iter().find(|ev| ev.kind == "signed_in").expect("signed in");
    assert_eq!(ev.data["credential"]["token"], "test:apple");
    let a = w.get::<velay_core::Auth>(e).unwrap();
    assert!(a.requests.is_empty());
    assert_eq!(a.status, "signed_in apple");
}

/// A Steam purchase is the game's server's order, which the player answers: yes leaves it waiting
/// for the server, no leaves nothing.
#[test]
fn an_order_is_answered_as_steam_answers_it() {
    let mut w = World::new();
    let e = w.spawn();
    w.set_json(
        e,
        "Store",
        json!({"test": true, "test_cancel": ["big"], "products": [{"id": "small", "kind": "consumable"}],
               "requests": [{"order": {"product": "small", "order": "17"}}, {"order": {"product": "big", "order": "18"}}]}),
    )
    .unwrap();
    velay_sim::store::test_store(&mut w);
    let s = w.get::<Store>(e).unwrap();
    assert_eq!(s.pending.len(), 1);
    assert_eq!((s.pending[0].receipt.as_str(), s.pending[0].store.as_str()), ("17", "steam"));
    let results: Vec<_> = velay_sim::drain_events(&mut w).into_iter().map(|e| e.data["result"].clone()).collect();
    assert_eq!(results, ["purchased", "cancelled"]);
}
