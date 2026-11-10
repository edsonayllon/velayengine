//! The stock `velay` binary: the engine with no game code, for projects that live entirely in
//! world data. It runs the standard sim (physics, characters, cameras, behaviours, audio), so
//! components agents attach through ops behave in `sim.step`, `velay play` and the viewer.
//! Games with Rust systems build their own binary that calls `velay::run`.

fn main() {
    velay::run(velay::standard_game());
}
