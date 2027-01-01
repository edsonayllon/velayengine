//! Velay's dev server. One process holds a project's worlds; agents (through MCP), viewers and
//! tools connect to it over local TCP. The server is the source of truth, as in agent-scale
//! source control: clients are thin, commits are cheap, and nothing takes a global lock for
//! longer than one call.

// (The list of tools is one long `json!`.)
#![recursion_limit = "256"]

pub mod engine;
pub mod feed;
mod fuzz;
mod gpu;
mod history;
mod hot;
mod impostors;
pub use hot::load_project_game;
mod inspect;
mod layout;
mod levels;
mod lookdev;
pub mod net;
mod persist;
mod pictures;
mod play;
pub mod project;
pub mod stats;
pub mod tidy;
pub use hot::{engine_libraries_dir, engine_target_dir};
mod lang;
pub mod tools;
pub mod ui;
pub mod visual;

pub use engine::{Engine, LiveLink};
pub use feed::Update;
pub use net::{Client, ServerHandle, serve, spawn_server};
pub use project::Project;
pub use stats::{FramePace, FrameSample, SlowTick};
