//! The test store: answers `Store.requests` inside the simulation when `Store.test` is set, so
//! playtests buy, cancel and restore exactly as players do, deterministically and for free. Real
//! stores (StoreKit 2, the Meta Platform SDK) answer the same requests from the host instead; see
//! `velay_export::player::store`.

use crate::events::emit;
use serde_json::json;
use velay_core::{Auth, Store, StoreRequest, World};

/// System: the test sign-in. Every request signs in at once with `{token: "test:<provider>"}`,
/// so playtests cover signing in without an account.
pub fn test_auth(world: &mut World) {
    let auths: Vec<_> =
        world.view::<Auth>().iter().filter(|(_, a)| a.test && !a.requests.is_empty()).map(|(e, _)| e).collect();
    for e in auths {
        let Some(mut a) = world.get::<Auth>(e) else { continue };
        let requests = std::mem::take(&mut a.requests);
        for p in &requests {
            a.status = format!("signed_in {p}");
        }
        world.insert(e, a);
        for p in requests {
            let data = json!({"provider": p, "ok": true, "credential": {"token": format!("test:{p}")}, "error": ""});
            emit(world, "signed_in", Some(e), data);
        }
    }
}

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
                StoreRequest::Finish(t) => {
                    s.pending.retain(|p| p.transaction != t);
                    s.status = format!("finished {t}");
                }
                // As Steam: the player answers an order the game's server opened.
                StoreRequest::Order { product, order } => {
                    let yes = !s.test_cancel.contains(&product);
                    let result = if yes { "purchased" } else { "cancelled" };
                    s.status = format!("{result} {product}");
                    let mut data =
                        json!({"product": product, "result": result, "store": "steam", "transaction": order});
                    if yes {
                        data["receipt"] = json!(order);
                        s.pending.push(velay_core::StorePending {
                            transaction: order.clone(),
                            product,
                            receipt: order,
                            store: "steam".into(),
                        });
                    }
                    events.push(("purchase", data));
                }
                StoreRequest::Purchase(id) => {
                    let result = if !s.products.iter().any(|p| p.id == id) {
                        "failed"
                    } else if s.test_cancel.contains(&id) {
                        "cancelled"
                    } else {
                        // A consumable is granted (by the game's server), never owned.
                        let consumable = s.products.iter().any(|p| p.id == id && p.kind == "consumable");
                        if !consumable && !s.owns(&id) {
                            s.owned.push(id.clone());
                        }
                        "purchased"
                    };
                    s.status = format!("{result} {id}");
                    let mut data = json!({"product": id, "result": result, "store": "test"});
                    if result == "failed" {
                        data["reason"] = json!("no such product in Store.products");
                    }
                    // Every purchase has a transaction and a receipt, as real stores give; a
                    // consumable waits for `Finish` like StoreKit's.
                    if result == "purchased" {
                        s.test_bought += 1;
                        let transaction = format!("test-{}", s.test_bought);
                        let receipt = format!("test:{id}:{transaction}");
                        data["transaction"] = json!(transaction);
                        data["receipt"] = json!(receipt);
                        if s.products.iter().any(|p| p.id == id && p.kind == "consumable") {
                            s.pending.push(velay_core::StorePending {
                                transaction,
                                product: id.clone(),
                                receipt,
                                store: "test".into(),
                            });
                        }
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
