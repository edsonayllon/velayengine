//! The test store: answers `Store.requests` inside the simulation when `Store.test` is set, so
//! playtests buy, cancel and restore exactly as players do, deterministically and for free. Real
//! stores (StoreKit 2, the Meta Platform SDK) answer the same requests from the host instead; see
//! `velay_export::player::store`.

use crate::events::emit;
use serde_json::json;
use velay_core::{Store, StoreRequest, World};

/// System: answers the test store's requests. Purchases of listed products are owned at once
/// (or cancelled when listed in `test_cancel`); unknown products fail with a reason.
pub fn test_store(world: &mut World) {
    let stores: Vec<_> =
        world.view::<Store>().iter().filter(|(_, s)| s.test && !s.requests.is_empty()).map(|(e, _)| e).collect();
    for e in stores {
        let Some(mut s) = world.get::<Store>(e) else { continue };
        let requests = std::mem::take(&mut s.requests);
        let mut events = Vec::new();
        for r in requests {
            match r {
                StoreRequest::Purchase(id) => {
                    let result = if !s.products.iter().any(|p| p.id == id) {
                        "failed"
                    } else if s.test_cancel.contains(&id) {
                        "cancelled"
                    } else {
                        if !s.owns(&id) {
                            s.owned.push(id.clone());
                        }
                        "purchased"
                    };
                    s.status = format!("{result} {id}");
                    let mut data = json!({"product": id, "result": result, "store": "test"});
                    if result == "failed" {
                        data["reason"] = json!("no such product in Store.products");
                    }
                    events.push(("purchase", data));
                }
                StoreRequest::Restore => {
                    s.status = format!("restored {}", s.owned.len());
                    events.push(("restored", json!({"owned": s.owned, "store": "test"})));
                }
                StoreRequest::Products => events.push(("products", json!({"products": s.products, "store": "test"}))),
            }
        }
        world.insert(e, s);
        for (kind, data) in events {
            emit(world, kind, Some(e), data);
        }
    }
}
