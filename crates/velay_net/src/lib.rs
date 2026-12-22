//! The network host for a world's [`Net`] component.
//!
//! A game never does I/O inside the simulation: it appends [`NetRequest`]s to `Net.requests`
//! and reads [`NetReply`]s from `Net.inbox`. Whoever runs the world (the window, an exported
//! player, the dev server's `sim.step`) calls [`pump`] between ticks with a [`NetHost`]: the
//! host takes the requests, and what came back lands in the inbox as one `Patch` op, which dev
//! builds record, so a session with network traffic replays tick for tick without a network.
//!
//! The same hosts keep [`velay_core::LocalSave`] on disk through [`SaveFile`].
//!
//! Hosts: [`LiveNet`] does the real I/O: natively on background threads (HTTP through `ureq`,
//! WebSockets through `tungstenite`, TLS through rustls), in the browser through `fetch` and
//! `WebSocket`. [`ScriptedNet`] answers from a function, for tests that play a networked game
//! without a server.

use serde_json::json;
use std::collections::VecDeque;
use velay_core::{Net, NetReply, NetRequest, Op, World};

#[cfg(not(target_arch = "wasm32"))]
mod live;
mod preferences;
mod save;
#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(not(target_arch = "wasm32"))]
pub use live::LiveNet;
pub use save::{SaveFile, set_data_dir};
/// On the web, the real network is the browser's `fetch` and `WebSocket`.
#[cfg(target_arch = "wasm32")]
pub use web::LiveNet;

/// Something that answers network requests.
pub trait NetHost {
    /// The game asked for something.
    fn submit(&mut self, request: NetRequest);
    /// What came back since the last call, in arrival order.
    fn poll(&mut self) -> Vec<NetReply>;
}

/// Hands the world's network requests to `host` and appends its replies to the inbox. Returns
/// the ops it applied (empty when nothing changed), for recording. Worlds without a `Net`
/// component are left alone.
pub fn pump(world: &mut World, host: &mut dyn NetHost) -> Vec<Op> {
    let Some((e, net)) = world.view::<Net>().iter().next().map(|(e, n)| (e, n.clone())) else {
        return Vec::new();
    };
    for r in &net.requests {
        host.submit(r.clone());
    }
    let replies = host.poll();
    if net.requests.is_empty() && replies.is_empty() {
        return Vec::new();
    }
    let mut inbox = net.inbox.clone();
    let mut open = net.open.clone();
    for r in replies {
        match &r {
            NetReply::Opened { id } if !open.contains(id) => open.push(id.clone()),
            NetReply::Closed { id, .. } => open.retain(|o| o != id),
            _ => {}
        }
        inbox.push(r);
    }
    let ops = vec![Op::Patch {
        entity: e.into(),
        component: "Net".into(),
        value: json!({"requests": [], "inbox": inbox, "open": open}),
    }];
    match velay_core::ops::apply_batch(world, &ops) {
        Ok(_) => ops,
        Err(err) => {
            log::warn!("network replies couldn't be applied: {err}");
            Vec::new()
        }
    }
}

/// How a [`ScriptedNet`] answers one request.
pub type Answer = Box<dyn FnMut(&NetRequest) -> Vec<NetReply> + Send>;

/// A host that answers from a function: for tests and offline play. The function sees each
/// request and returns the replies it causes, delivered on the next [`NetHost::poll`]; replies
/// can also be pushed at any time with [`ScriptedNet::push`] (a server event arriving unasked).
pub struct ScriptedNet {
    answer: Answer,
    pending: VecDeque<NetReply>,
    /// Every request seen, in order, for assertions.
    pub seen: Vec<NetRequest>,
}

impl ScriptedNet {
    /// A host whose replies come from `answer`.
    pub fn new(answer: impl FnMut(&NetRequest) -> Vec<NetReply> + Send + 'static) -> ScriptedNet {
        ScriptedNet { answer: Box::new(answer), pending: VecDeque::new(), seen: Vec::new() }
    }

    /// Delivers `reply` on the next poll.
    pub fn push(&mut self, reply: NetReply) {
        self.pending.push_back(reply);
    }
}

impl NetHost for ScriptedNet {
    fn submit(&mut self, request: NetRequest) {
        let replies = (self.answer)(&request);
        self.seen.push(request);
        self.pending.extend(replies);
    }

    fn poll(&mut self) -> Vec<NetReply> {
        self.pending.drain(..).collect()
    }
}
