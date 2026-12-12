# Benchmark results

Each stream records its numbers under its own heading.

## Simulation

`cargo run -p velay_sim --release --example sim_bench` on an Apple M1 Pro (8 cores), 2026-11-06,
rapier3d 0.36 with `enhanced-determinism` (single-threaded, no SIMD). Other builds were running
on the machine at the same time, so treat the numbers as upper bounds.

| Benchmark | Result | Target |
|---|---|---|
| 10k active dynamic bodies at 60 Hz (spheres rolling and colliding on a walled floor; ≥9,993 awake throughout) | **14–15 ms/tick** avg, p95 16–18 ms (rapier step ≈11 ms, Velay ECS sync ≈2 ms) | fits the 16.7 ms budget |
| Worst case: 10k boxes/balls collapsing into one dense pile (one huge island, all awake) | 31 ms/tick avg, p95 53 ms (rapier ≈45 ms of a settling step, sync ≈1.3 ms) | over budget |
| Small scene headless (60 entities: floor, walls, 30 props, stairs, character under a follow camera, 11 triggers, 4 kinematic patrols, timers), 10 simulated minutes | **1.3 s wall = ~450× real time** (0.036 ms/tick) | ≥100× (a 10-minute playthrough in < 6 s): met |
| Creating 10k rapier bodies from components (first tick) | 12–25 ms | — |

Notes:
- The dense pile is bound by rapier's contact solver on one island. Levers, in order: fewer
  `PhysicsSettings.solver_iterations` (default 4), letting piles sleep, or rapier's `parallel`
  feature once its determinism with a fixed thread count is verified (islands solve independently,
  but a single pile is one island, so it would not help this case).
- Determinism: `tests/sim.rs::determinism_200_bodies_and_character` runs 200 bodies + a character
  under a follow camera with scripted input for 600 ticks, twice, and compares `World::hash()`.

## AI interface

Apple M1 Pro (8 cores), 2026-11-06, dev profile (our crates `opt-level=1`, dependencies `opt-level=3`),
other agents compiling on the machine at the same time. Numbers from
`cargo test -p velay_server --test swarm -- --nocapture`, `--test hot -- --nocapture` and
`--test bench -- --ignored --nocapture`.

| Benchmark | Result | Target |
|---|---|---|
| Op → viewer latency: `world.apply_ops` on one TCP client until a `subscribe`d client has the delta (500-entity world, 200 samples) | **p50 0.11 ms, p99 0.29 ms**; the delta-fed mirror hashes equal to the trunk | < 20 ms (plan: < 100 ms) |
| `apply_ops` throughput over TCP, 4 clients, one small patch per commit, sustained 3 s, every op appended to `ops.jsonl` | **26,400 commits/s** (≥ 24,500 in every second); p50 0.075 ms, p99 0.27 ms per call | ≥ 1,000/s sustained |
| `apply_ops` throughput in process, one thread | 147,000 commits/s | — |
| Commit latency while another agent captures non-stop (438 captures in 1.5 s) | p50 0.011 ms, p99 0.05 ms | captures don't block commits |
| Swarm: 5 TCP agents × 40 commits on their own branches + a capture each + merge, while a 6th reads the trunk | 4 expected conflicts reported, all 200 props landed; reader **p50 0.04 ms, p99 0.32 ms**, max 1.5 ms (1,439 reads) | reads stay responsive |
| `view.capture` 960×540, 203-entity scene (clone + GPU render + readback + PNG + base64) | **3.7 ms p50** (GPU 2.4 ms, PNG/base64 1.1 ms); the first capture adds ~0.6–1 s GPU start-up | — |
| `playtest.run` overhead: 120 one-tick steps × 3 assertions, 203-entity world | 2.9 ms beyond simulation = **0.024 ms per step** (includes fresh session + final hash) | — |
| Game-code hot reload, edit → reloaded (`code.reload`: rustc + link + load + migrate worlds and sessions) | **0.46 s** (game crate on `velay_core`), **0.64 s** through `velay call` with a `velay_sim` dependency; first build 0.52 s | ~1–2 s |

Notes:
- Hot reload compiles the game crate with `rustc` against the exact `velay_core` (and other engine)
  rlibs the server binary was linked from, then `dlopen`s a generated shim. A separate `cargo build`
  of the game produced different `TypeId`s for `velay_core` types (its own feature resolution and
  profile), which `World` depends on, so it can't share worlds with the server; `subsecond` needs the
  `dx` CLI driving the build. Most of the reload time is linking the shim dylib.
- Viewer feeds wake on every change (no polling). Trunk/branch deltas come from the op log (cost of
  the change); session deltas from per-entity fingerprints (cost of the world).

## Renderer

`cargo run -p velay_render --release --example render_bench` — N lit, shadowed cubes (each with its own
transform and color) on a ground plane, offscreen at 1920x1080, MSAA 4x, sun with 4 shadow
cascades (2048² each), every cube inside the camera's view. Apple M1 Pro (Metal), 2026-11-06.

| instances | cpu ms | frame ms | latency ms |
|---:|---:|---:|---:|
| 1,000 | 0.32 | 3.18 | 3.46 |
| 10,000 | 0.86 | 2.95 | 6.25 |
| 100,000 | 4.03–4.72 | 4.06–4.60 | 7.7–11.0 |

(Ranges are across runs; other builds were sharing the machine. Bloom at its default strength
is included from the 100k re-runs on.)

- **cpu**: time inside `Renderer::render` (gather, cull for camera + 4 cascades, upload, encode, submit).
- **frame**: throughput with CPU and GPU overlapped (frames submitted back to back, as a windowed
  app with one frame in flight runs). 100k instances → ~217 fps, above the 120 fps target.
- **latency**: one frame from start to GPU finish with nothing overlapped.

What made 100k fast: one draw per (mesh, part, texture) with a shared instance buffer and per-pass
culled index lists; a dense-order cursor instead of a hash lookup per transform (gather went
from ~8 ms to ~3 ms); and reused staging chunks (`StagingBelt`) instead of `Queue::write_buffer`,
which allocated a fresh 10 MB staging buffer per frame (upload went from ~2 ms to ~0.4 ms).

### Gaussian splats

Same bench, then a random 1M-splat `.ply` ball with the camera orbiting so every frame re-sorts:

| splats | cpu ms | frame ms |
|---:|---:|---:|
| 1,000,000 | 10.4 | 32.8 |

- The sort is a single 16-bit counting sort over quantized view depth (was 17.5 ms as a 32-bit
  LSD radix sort). Clouds only re-sort when their view-model matrix changes.
- GPU time is fill-bound here: the test ball is ~60x overdraw at 1080p, blended into the
  4x MSAA HDR target. Real captures are sparser; a 1x splat target with a resolved depth copy
  would cut blend bandwidth by ~4x if needed.


## AI end to end (2026-11-07)

A fresh headless Claude Code session (`claude -p`, tools restricted to `mcp__velay__*`, no other
context) got one prompt: *build a small sunlit stone courtyard (walls, a fountain, a few trees)
with a forged human character who walks across it when the game runs; check and fix your work.*

| Measure | Result |
|---|---|
| Wall time | 88 s |
| Turns | 25 |
| Cost | $0.70 |
| Result | 22 entities, 42 ops, a forged walking character, no asset errors |
| Self-corrections | washed-out exposure, near wall blocking the view, a tree hiding the character, walls/floor same colour |

Frames: `docs/images/e2e_courtyard.png`, `docs/images/e2e_courtyard_walk.png`.
