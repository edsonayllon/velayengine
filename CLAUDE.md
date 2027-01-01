# Velay engine — working notes for agents

Velay is an AI-first game engine in Rust. Agents build games through ops and MCP tools; people
watch and play. The maintainer's private notes (roadmap, design, platform, proving games) are in
`CLAUDE.local.md`, which git ignores; read it when it exists.

## Commands

- `cargo build -p velay --features voice` builds the CLI at `target/debug/velay`. Always build it
  with `--features voice` on this Mac: the hub, the studio and Claude Code's hooks run that binary,
  and one built without the feature has no voice of its own, so the studio speaks in the system's
  robot voice (`say`).
- `velay agent-hook` is set up per project (`velay agent-hook --install`, run in the project, writes
  the repository's `.claude/settings.local.json`). Never put it in user-wide settings
  (`~/.claude/settings.json`) or any other agent's global settings: there it runs in every repository,
  including ones that don't use Velay.
- `cargo test --workspace` runs every test. GPU tests skip themselves when no adapter exists.
  Testing `velay` rebuilds `target/debug/velay` without the voice: run
  `cargo build -p velay --features voice` afterwards.
- `cargo clippy --workspace --all-targets` must stay warning-free.
- Games checked out beside this repo that depend on these crates by path are proving games; after
  an engine change, run `cargo test` in each. `velay verify` finds them on its own.
- Never name a proving game, its characters or its setting in this repo: not in code, tests, docs or
  commit messages. Say "the proving game" and use neutral fixture names (`hero`, `mira`).
- This repo is public, and so are its issues, PRs, release notes and images. `.githooks/` refuses
  commits and pushes that contain a term from `.private-terms` (gitignored, kept by the maintainer).
  Turn it on once per clone with `git config core.hooksPath .githooks`. When it blocks, reword;
  never bypass it with `--no-verify`.
- Try the loop by hand: `velay new /tmp/p && cd /tmp/p && velay call world.apply_ops '{"ops":[...]}' && velay capture --out a.png`.
- `velay web` exports for the web and serves it live (port 8080): the page reloads as the world
  changes. In a cloud session, run it and report the port so the person sees the game in the
  Claude app; there, `apt-get install -y mesa-vulkan-drivers` gives `velay capture` a CPU GPU.
- `velay view` opens a live window on the project's server. `velay play` runs the game.
- `velay studio` is the person's side (the game, the sphere, voice or chat, history on Tab); it runs
  the engine itself and launches the person's own `claude` as the agent. `velay studio --capture f.png`
  draws one frame headless.
- `cargo hub`, `cargo studio --project DIR` and `cargo app` are aliases in `.cargo/config.toml`: they build
  with `--features voice` and run the hub, the studio, or reinstall `~/Applications/Velay.app`.
- `velay doctor` prints, as JSON, the toolchains, attached devices and simulators, blockers and
  recorded proofs. Run it first in a session instead of assuming what's plugged in.
- `velay verify` runs every package's tests and records the results; `velay proofs` prints the
  status table from those records.
- `velay export <target> --dev` embeds the engine server in the game (port 7878): agents use
  `session: "device"` to query, inspect, tune and record the running game.
- `cargo test -p velay_export --features dev --test dev` is the dev-build endpoint test.

## Architecture (crate = owner boundary)

| Crate | Owns |
|---|---|
| `velay_core` | `World`, components (typed + dynamic JSON), `Op`, `OpLog`, branches/merge, `Schedule`, `Time`, `Input`, `Game`, CPU `MeshData` |
| `velay_render` | wgpu renderer. `Renderer::render` (window), `Renderer::capture` (offscreen → image) and `capture_ids` (the ID buffer) |
| `velay_ui` | screen-space UI layout without a GPU, hit testing and the layout checks (shared by render, sim and inspect) |
| `velay_lang` | a game's words in every language: files, plurals and numbers, the translating system, the translation check |
| `velay_voice` | speech to text on the device: endpointer, Whisper (candle), pinned model download, microphone (feature `mic`) |
| `velay_sim` | physics, character controller, animation, audio, UI systems (registered through `Game`) |
| `velay_netplay` | multiplayer: prediction and rollback, the UDP session, `velay netplay` trials (`docs/multiplayer.md`) |
| `velay_forge` | asset creation: procedural modeling, humanoid, provider adapters, content cache |
| `velay_assets` | GLB → `MeshData` loading without a GPU (mesh colliders, tools) |
| `velay_ai` | character AI: navigation mesh and paths, crowds, senses, behavior trees, `ai.map` |
| `velay_std` | the standard game (sim + AI + forge animation + locomotion) used by `velay` and exported players |
| `velay_server` | `Engine` (JSON methods), project files, TCP server and `Client` |
| `velay_mcp` | MCP stdio adapter: tool list → `Engine` methods |
| `velay_pad` | gamepads (gilrs) into a tick's `Input`, and rumble; shared by `velay` and exported players |
| `velay_xr` | OpenXR / visionOS |
| `velay_export` | packaging per platform |
| `velay_platform` | credits, keys, splash |
| `velay` | CLI, windowed viewer/player, `velay::run(Game)` |

## Contracts — don't change these without the spine owner

- **Ops** (`velay_core::Op`): `spawn | despawn | set | patch | remove | rename`. Atomic batches,
  reversible, resolved to ids in the log. New behaviour goes into components, not new op kinds.
- **Components**: `impl Component` with a stable `NAME`, `serde(default)` on every field, and
  `schemars::JsonSchema`. Unknown names are stored as dynamic JSON. Never rename a `NAME`.
- **Engine methods** are `namespace.verb` and take and return JSON (`Engine::call`). Each one is
  listed in `Engine::methods()` and exposed in `velay_mcp` as `namespace_verb`. Images are returned
  as `images: [{png_base64, ...}]`.
- **Determinism**: simulation runs only in `Schedule::step` on a fixed `Time::dt`. No wall-clock
  reads, no unordered-map iteration that affects results, no thread-order dependence.
  `World::hash()` must match across runs, and across machines in a match: use `velay_core::exact` for
  sines and powers, and `World::keep_on_rollback` for a resource that carries state between ticks.
- **Rendering**: `Renderer::render(gpu, world, view, target, format, w, h)` and `capture(...)`.
  The renderer reads components; it never mutates the world.

## Conventions

- Comment the why and the contract, not the obvious. Doc comments on every public item.
- Errors carry context the agent can act on ("no entity \"hero\"", not "not found").
- Defaults should look good: an agent that sets only a mesh and a color gets a lit, shadowed result.
- Velay's own screens (the hub, the studio) follow one design: four principles (Quality,
  Intelligence, Service, Speed) and one look, plain and exact, for professionals. Every colour,
  type size, radius and duration comes from `crates/velay/src/look.rs`; a screen never defines
  its own. Render each state (`velay hub --capture`, `velay studio --capture`) and look at it
  before calling a screen done.
- Commit to `main`; no feature branches. Use semantic commit messages (`feat(render): ...`).
- Nothing runs on GitHub by itself. The export builds run only by hand (`workflow_dispatch`).

## GitHub Actions, tests and releases

- GitHub Actions minutes are kept for semantic release and the deploy that ships with it. Never add or start a
  workflow that tests, lints, checks or takes screenshots, on any branch.
- Before any push or pull request, check what it would start: read `on:` in `.github/workflows` on the branch being
  pushed and on the pull request's base. If it would start anything but a release Edson asked for, don't.
- Tests run on our own machines, never on GitHub. Everything: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo test -p velay_export --features dev`.
- While reviewing or fixing, run only the tests that cover the code that changed. Run the full suite once, after the
  last review's fixes.
