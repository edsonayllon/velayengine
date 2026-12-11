//! The browser's network: HTTP through `fetch`, sockets through `WebSocket`. Both call back on
//! the page's event loop, which queues replies for [`LiveNet::poll`], so a frame never waits.
//!
//! Downloads to files (`save_to`) have no folder to land in on the web yet; they reply with an
//! error saying so, and a game keeps drawing its built-in art.

use crate::NetHost;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use velay_core::{NetReply, NetRequest};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use wasm_bindgen_futures::JsFuture;

type Inbox = Rc<RefCell<Vec<NetReply>>>;

/// One open socket and the callbacks the browser holds for it (dropped with it).
struct Socket {
    ws: web_sys::WebSocket,
    _on: [Closure<dyn FnMut(web_sys::Event)>; 4],
}

/// The real network, in the browser.
#[derive(Default)]
pub struct LiveNet {
    inbox: Inbox,
    sockets: BTreeMap<String, Socket>,
}

impl Drop for LiveNet {
    fn drop(&mut self) {
        for s in self.sockets.values() {
            let _ = s.ws.close();
        }
    }
}

impl NetHost for LiveNet {
    fn submit(&mut self, request: NetRequest) {
        match request {
            NetRequest::Http { id, method, url, headers, body, save_to, .. } => {
                let inbox = self.inbox.clone();
                if !save_to.is_empty() {
                    inbox.borrow_mut().push(NetReply::Http {
                        id,
                        status: 0,
                        body: String::new(),
                        error: "downloads to files aren't supported on the web yet".into(),
                        saved: String::new(),
                    });
                    return;
                }
                wasm_bindgen_futures::spawn_local(async move {
                    let reply = match fetch(&method, &url, &headers, body).await {
                        Ok((status, body)) => {
                            NetReply::Http { id, status, body, error: String::new(), saved: String::new() }
                        }
                        Err(error) => {
                            NetReply::Http { id, status: 0, body: String::new(), error, saved: String::new() }
                        }
                    };
                    inbox.borrow_mut().push(reply);
                });
            }
            NetRequest::Open { id, url } => {
                if let Some(old) = self.sockets.remove(&id) {
                    let _ = old.ws.close();
                }
                match open(&id, &url, &self.inbox) {
                    Ok(s) => {
                        self.sockets.insert(id, s);
                    }
                    Err(reason) => self.inbox.borrow_mut().push(NetReply::Closed { id, code: 0, reason }),
                }
            }
            NetRequest::Send { id, text } => {
                let sent = self.sockets.get(&id).is_some_and(|s| s.ws.send_with_str(&text).is_ok());
                if !sent {
                    self.inbox.borrow_mut().push(NetReply::Closed { id, code: 0, reason: "not open".into() });
                }
            }
            NetRequest::Close { id } => {
                if let Some(s) = self.sockets.remove(&id) {
                    // Detach first: a close the game asked for isn't reported back.
                    s.ws.set_onclose(None);
                    let _ = s.ws.close();
                }
            }
        }
    }

    fn poll(&mut self) -> Vec<NetReply> {
        let out = std::mem::take(&mut *self.inbox.borrow_mut());
        for r in &out {
            if let NetReply::Closed { id, .. } = r {
                self.sockets.remove(id);
            }
        }
        out
    }
}

/// One `fetch`: the status and the body as text, or why it failed.
async fn fetch(
    method: &str,
    url: &str,
    headers: &BTreeMap<String, String>,
    body: String,
) -> Result<(u16, String), String> {
    let err =
        |e: wasm_bindgen::JsValue| format!("{method} {url}: {}", e.as_string().unwrap_or_else(|| format!("{e:?}")));
    let init = web_sys::RequestInit::new();
    init.set_method(&method.to_ascii_uppercase());
    if !body.is_empty() {
        init.set_body(&body.into());
    }
    let h = web_sys::Headers::new().map_err(err)?;
    for (k, v) in headers {
        h.set(k, v).map_err(err)?;
    }
    init.set_headers(&h);
    let req = web_sys::Request::new_with_str_and_init(url, &init).map_err(err)?;
    let window = web_sys::window().ok_or("no window")?;
    let resp: web_sys::Response = JsFuture::from(window.fetch_with_request(&req)).await.map_err(err)?.unchecked_into();
    let text = JsFuture::from(resp.text().map_err(err)?).await.map_err(err)?;
    Ok((resp.status(), text.as_string().unwrap_or_default()))
}

/// Opens a socket whose events land in `inbox`.
fn open(id: &str, url: &str, inbox: &Inbox) -> Result<Socket, String> {
    let ws = web_sys::WebSocket::new(url).map_err(|e| format!("can't open {url}: {e:?}"))?;
    let on = |f: Box<dyn FnMut(web_sys::Event)>| Closure::wrap(f);
    let (i1, i2, i3) = (inbox.clone(), inbox.clone(), inbox.clone());
    let (d1, d2, d3, d4) = (id.to_string(), id.to_string(), id.to_string(), id.to_string());
    let opened = on(Box::new(move |_| i1.borrow_mut().push(NetReply::Opened { id: d1.clone() })));
    let message = on(Box::new(move |e| {
        let e: web_sys::MessageEvent = e.unchecked_into();
        if let Some(text) = e.data().as_string() {
            i2.borrow_mut().push(NetReply::Message { id: d2.clone(), text });
        }
    }));
    let closed = on(Box::new(move |e| {
        let e: web_sys::CloseEvent = e.unchecked_into();
        i3.borrow_mut().push(NetReply::Closed { id: d3.clone(), code: e.code(), reason: e.reason() });
    }));
    // The browser reports an error and then a close; the close carries the code.
    let errored = on(Box::new(move |_| log::warn!("socket {d4} errored")));
    ws.set_onopen(Some(opened.as_ref().unchecked_ref()));
    ws.set_onmessage(Some(message.as_ref().unchecked_ref()));
    ws.set_onclose(Some(closed.as_ref().unchecked_ref()));
    ws.set_onerror(Some(errored.as_ref().unchecked_ref()));
    Ok(Socket { ws, _on: [opened, message, closed, errored] })
}
