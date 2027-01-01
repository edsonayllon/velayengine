# Velay

An AI-first game engine, written in Rust. Velay is built for AI agents first and people second:
it treats a game as data an agent can change, inspect and render in milliseconds, and as native
code that runs fast on desktop, mobile and VR.

```text
agents (Claude via MCP, many at once) ──ops──▶ dev server ──▶ trunk world + op log
                                                   │            branches · play sessions
                         view.capture / record ◀───┤──▶ live viewer (velay view)
                         playtest.run, sim.step ◀──┤──▶ headless, deterministic, ~200–4000× real time
                         forge.* (models, characters, textures, generation) ──▶ assets/forge/*.glb
                         velay export <target> ──▶ macOS · Windows · Linux · Steam · web
                                                   iOS · visionOS · Android · Quest
```

## Why an AI-first engine

- **Ops, not files.** Every change is a typed, atomic, undoable op (`spawn`, `set`, `patch`, ...)
  appended to an op log. Worlds can be replayed, hashed, branched and merged.
- **Agents see what ships.** `view.capture` renders the same frames as the game, offscreen;
  `view.record` turns motion into one contact sheet; `view.compare` diffs against goldens.
- **Many agents at once.** Each agent works on a branch and merges. Collisions come back as
  conflicts to resolve, never as locks. Over 26,000 commits/s over local TCP.
- **No compile for most changes.** World data and gameplay components (physics, character
  controller, follow camera, triggers, behaviours, audio, animation) are attached through ops.
  Rust game code hot-reloads in about a second (`code.reload`) and keeps the running world.
- **Assets made in the engine.** `forge.model` (SDF sculpting, lathe, loft, sweep),
  `forge.texture` (painterly materials), `forge.humanoid` (rigged, clothed characters with
  walk/run/gesture clips), and `forge.generate` (Meshy, Tripo, World Labs splat worlds,
  ElevenLabs audio, and pictures from an open model on your own GPU) — no Blender.
- **Tests are playthroughs.** `playtest.run` replays scripted input from a fresh session and
  checks assertions; the same seed always gives the same world hash.

## Quick start

```sh
cargo build -p velay
./target/debug/velay new mygame        # writes mygame/.mcp.json for Claude Code
cd mygame && claude                    # the velay MCP tools are now available
../target/debug/velay view             # watch the world change live
../target/debug/velay play             # play it
../target/debug/velay hub ..           # browse your projects; Play or View any of them
../target/debug/velay app              # (macOS) Velay.app in ~/Applications: the hub from the Dock
../target/debug/velay export macos     # ship it (see docs/export.md)
```

### Shortcuts

Cargo aliases, defined in `.cargo/config.toml` (Rust's version of `package.json` scripts). Run
them from anywhere in this repo; each rebuilds the engine first if it changed.

```sh
cargo hub                              # browse your worlds
cargo studio --project ~/Velay/World   # open one world in the studio
cargo app                              # rebuild and reinstall ~/Applications/Velay.app
```

Or drive it by hand:

```sh
velay call world.apply_ops '{"ops":[{"op":"spawn","name":"sun","components":{"Light":{}}},
  {"op":"spawn","name":"ball","components":{"MeshRenderer":{"mesh":{"shape":"sphere"}}}}]}'
velay capture --out frame.png
```

## Proving games

Velay is developed against real games, kept in their own repositories and built against this
one by path. They're made entirely through engine methods: forged characters and scenery, story
systems in Rust on top of the standard game, and recorded playtests. Whatever was hard in them
becomes engine work.

The [feature list](docs/features.md) says which rendering, animation, audio and world-building
techniques the engine supports, and which it does not yet.

## Layout

| Crate | What it does |
|---|---|
| `velay_core` | World, components, ops, op log, branches, schedule |
| `velay_render` | wgpu renderer: PBR, cascaded shadows, ray-traced shadows and occlusion (on GPUs with ray queries), skinning, glTF, splats, bloom, painterly post |
| `velay_sim` | Physics (rapier), character controller, cameras, behaviours, triggers, audio |
| `velay_netplay` | Multiplayer: matches over the network with input prediction and rollback |
| `velay_forge` | Procedural modeling, textures, humanoids, motion, generation providers |
| `velay_ai` | Characters that act by themselves: navigation meshes, pathfinding, crowds, senses, behavior trees |
| `velay_std` | The standard game every project runs (sim + AI + animation + locomotion) |
| `velay_server` | Engine methods, project files, TCP server, hot reload, playtests |
| `velay_mcp` | MCP adapter (tools generated from engine methods) |
| `velay_export` / `velay_xr` | Packaging for every platform, the exported player, OpenXR |
| `velay_platform` | Keys, credits ledger, plans, splash |
| `velay` | CLI, viewer and player |

See `CLAUDE.md` for contracts, `docs/ai.md` for enemies and other characters, `docs/multiplayer.md`
for matches between players, `docs/export.md` for shipping, and `bench/RESULTS.md` for numbers.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
