//! The person's side knows when an agent is working through the server (the person's own
//! Claude in a terminal, MCP): working calls count, watching and playing don't.

use serde_json::json;
use std::time::Duration;
use velay_core::Game;
use velay_server::{Client, Engine};

#[test]
fn working_calls_through_the_server_show_an_agent_at_work() {
    let engine = Engine::new(Game::empty(), None).unwrap().shared();
    let server = velay_server::spawn_server(engine.clone(), "127.0.0.1:0").unwrap();
    let mut c = Client::connect(&server.addr).unwrap();
    let recent = Duration::from_secs(5);
    assert!(!engine.agent_active(recent));
    // Playing the session the agent builds isn't the agent working.
    c.call("sim.reset", json!({"session": "play"})).unwrap();
    let engine2 = Engine::new(Game::empty(), None).unwrap().shared();
    let server2 = velay_server::spawn_server(engine2.clone(), "127.0.0.1:0").unwrap();
    let mut watcher = Client::connect(&server2.addr).unwrap();
    watcher.call("engine.status", json!({})).unwrap();
    assert!(!engine2.agent_active(recent), "watching isn't working");
    // An agent's call is.
    assert!(engine.agent_active(recent), "sim.reset through the server is an agent at work");
    // The engine's own calls (the studio's) aren't counted here.
    engine2.call("world.query", json!({})).unwrap();
    assert!(!engine2.agent_active(recent));
    // The focus follows the agent into its session, for the studio to show.
    c.call("sim.step", json!({"session": "menus", "ticks": 1})).unwrap();
    assert_eq!(engine.focus(), "session:menus");
}
