# Multiplayer

Up to eight players on different machines play one match with input prediction and rollback, the
way fighting games do it. A player's own moves answer at once whatever the network is like, and
everyone sees the same game.

```sh
velay netplay                              # try your game: pretend players, a pretend bad network
velay play --host                          # wait for a second player on UDP port 7777
velay play --join 192.168.1.20             # play on that machine's match
```

## Make a game for several players

1. Give each player's character a `PlayerSlot`: `{"index": 0}` for the host, `1` for the next
   player, and so on. `CharacterController` then moves for that player only.
2. Point one `FollowCamera` at any of the characters. On each machine it follows that machine's
   player. For a camera of your own per player, give each camera a `PlayerSlot`. Interface with a
   `PlayerSlot` is shown to that player only.
3. In your own systems, ask `velay_sim::player_input(world, index)` instead of reading the `Input`
   resource.
4. Run `velay netplay`. It plays a match between pretend players over a pretend network and prints
   whether they stayed in step, the first component they differed in, and what a tick costs. Try
   worse networks:
   `velay netplay '{"network": {"latency_ms": 100, "jitter_ms": 20, "loss": 10}}'` (latency is one
   way, loss is in percent).

`velay play --host --players 4` waits for four. `--delay` holds a player's own input back a few
ticks (2 unless you say): more delay means fewer corrections, and 3 or 4 suits far-away players.

## Lobbies

A game starts matches itself with events (`velay_sim::emit`), and hears back through events.

| The game emits | |
|---|---|
| `netplay_host {players, port, delay}` | Waits for `players` (2) in all on `port` (7777) |
| `netplay_join {address, delay}` | Joins the host at `address`, with or without a port |
| `netplay_start {}` | The host starts with whoever is there |
| `netplay_leave {}` | Leaves the lobby or the match |
| `netplay_finish {...}` | In a match: it is over for everyone, with this result |

| The game hears | |
|---|---|
| `netplay_waiting {joined, players}` | Someone came or went in the lobby |
| `player_left {player}` | In a match, on the same tick on every machine |
| `netplay_ended {reason, message, result}` | Back in the lobby. `reason` is `finished`, `left`, `host_left`, `refused`, `no_answer`, `out_of_sync` or `failed` |

A match runs in a world of its own that starts as a copy of the host's. Afterwards each player gets
back the world they came from, so record a win when `netplay_ended` arrives. `LocalSave`,
`CloudSave`, `Auth`, `Store`, `Net` and `Controls` belong to one machine: they are never sent, and
don't exist in a match. Each player's own buttons still work there, as they were set in the lobby;
they can't be changed during a match, and a `ControlLabel` doesn't show them.

## What keeps players in step

Machines send each other only what is pressed, so the same input has to give the same game
everywhere, and going back has to restore everything a tick depends on.

- Keep state in components. When a system carries something from tick to tick in a resource, call
  `world.keep_on_rollback::<MyResource>()` in `Game::setup`. State kept in a system's own closure
  or in a `static` can't be put back.
- Read no clock, file, random device or unordered map in a system. Seed random numbers from a
  component.
- For sines, powers and the like, use `velay_core::exact` rather than `f32::sin`: the standard
  library's differ in the last digit between systems, and that is enough for two games to drift
  apart. Plain arithmetic, square roots and `glam` are the same everywhere.

The machines compare their worlds six times a second. If they differ, the host's world is sent again
and the match goes on; after five of those in a minute it ends as `out_of_sync`.

A match plays at 60 ticks a second on every machine, whatever rate its screen draws at.

## Limits

- Between different systems, a loose body whose collider is the triangles of a generated mesh
  (from the forge) may still differ in the last digit. Give such bodies a box, sphere or capsule.
- Players have to be able to reach the host: the same local network, or a UDP port forwarded on the
  host's router. There is no relay server and no matchmaking.
- Browsers can't open UDP connections, so web exports can't host or join.
- Phone, Quest and Mac App Store builds don't ask for the network permissions a match needs yet.
- Everyone starts together. Nobody can join a running match or come back to one, and when the host
  leaves, the match ends.
- Buttons, sticks and where a player points in the world travel. Touches on the interface,
  headset and hand poses don't.
- Traffic isn't encrypted, and each machine knows the whole game, so a player who inspects their own
  machine's memory can see what is hidden from them.
