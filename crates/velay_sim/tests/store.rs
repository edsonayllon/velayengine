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
