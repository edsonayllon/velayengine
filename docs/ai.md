# Enemies and other characters

Characters that find their way, notice things and decide what to do. All of it is components set
through ops; there is nothing to bake and no Rust to write.

## Walking somewhere

Put a `NavAgent` on an entity and name a `target` (an entity, followed wherever it goes) or a `goal`
(a place):

```json
{"op": "spawn", "name": "guard", "components": {
  "Transform": {"translation": [6, 0, 2]},
  "CharacterController": {},
  "NavAgent": {"target": "player", "speed": 3.5}}}
```

It takes very nearly the shortest way over the ground, around walls and other walkers, and stops beside the
target. With an `Animator` it walks and runs by itself.

- **What is ground.** Whatever is solid and stays put: a `Collider` with no body, or a `fixed` one.
  Boxes, models and height fields all count, and what a character can't walk through or up, the path
  goes around. Crates and doors that move don't shape it.
- **What moves it.** With a `CharacterController`, gravity, steps and collisions apply. The agent
  sets the controller's `disabled` and `external_velocity`, so the player's keys don't move it. With
  a dynamic `RigidBody` its velocity is set. With neither it is slid over the ground, which costs
  least.
- **Its size.** `radius`, `height`, `step_height` and `max_slope_deg` decide which doors, stairs and
  slopes it takes. Each different size has a mesh of its own, so give a crowd one size.
- **How it's doing.** `NavState.status` is `idle`, `moving`, `arrived` or `blocked` (as near as it
  can get). Events: `nav_arrived`, `nav_blocked`, `nav_stuck`.

`NavArea {size, cost, blocked}` marks a box of ground to avoid (mud, fire) or that is shut. On a door,
set `blocked` with it and paths change at once. `NavLink {to}` is a leap: over a gap, down from a
ledge.

## Noticing

`Senses {notices: ["player"], sight, fov_deg, hearing, memory_seconds}` gives an entity eyes and ears.
Walls hide, turning its back hides, and creeping is quiet. `Awareness` holds whom it has spotted and
where they last were. Events: `spotted`, `lost`, `heard`.

To make a noise it can hear, emit an event `noise` with `{at, radius}`.

## Deciding

`Brain {tree}` is a behavior tree in JSON:

```json
{"selector": [
  {"named": {"name": "attack", "do": {"sequence": ["sees", {"near": {"within": 1.6}},
    {"cooldown": {"seconds": 1, "do": {"add": {"entity": "$target", "component": "Health", "field": "hp", "amount": -10}}}}]}}},
  {"named": {"name": "chase", "do": {"sequence": ["sees", {"move_to": {"within": 1.2, "speed": 4.5}}]}}},
  {"named": {"name": "search", "do": {"sequence": ["knows", {"move_to": {"to": "$last_seen"}}, {"wait": {"seconds": 2}}]}}},
  {"patrol": {"points": [[-6, 0, 6], [6, 0, 6]], "wait": 0.5}}]}
```

A selector tries its branches from the top every tick, so a more urgent one takes over from a less
urgent one that is under way. A sequence checks its conditions again while a later step is under way.

| Kind | Nodes |
|---|---|
| Choosing | `sequence`, `selector`, `parallel`, `race`, `random` |
| Around another | `not`, `always`, `repeat`, `cooldown`, `limit`, `named` |
| Conditions | `sees`, `knows`, `hears`, `near`, `event`, `check`, `chance` |
| Actions | `move_to`, `flee`, `wander`, `patrol`, `circle`, `face`, `wait`, `stop`, `emit`, `set`, `add`, `remember`, `forget`, `despawn` |

Places are `[x, y, z]`, an entity's name, `$target`, `$last_seen`, `$noise`, `$home`, or `$key` for
something remembered. `set` patches any component, so it can play a clip or open a door; `add`
changes a number in one, such as health. A misspelt field is refused when the tree is written.

`{"like": "guard"}` in place of a tree shares another entity's: write one, and a whole squad uses it.
`BrainState.doing` says what a character is at, such as `["chase", "move_to"]`.

## Flying and swimming

`NavAgent {through: "air"}` is a bird, a drone or a ghost: it goes straight to `goal` or `target` where nothing
solid is in its way, and round it, over it or under it where something is. `through: "water"` is a fish: the
same, and it stays inside the `WaterBody` it is in. Nothing is baked for them. They need no
`CharacterController`; `radius` and `height` are the room they take, and `Brain` and its places work for them as
for walkers. A way through a maze longer than they can work out in a tick is reported as incomplete in
`NavState`, and they go as near as they found.

## Looking at it

`ai.map` (`ai_map` over MCP) draws the walkable ground from above, and says whether there is a way
from one place to another:

```
velay call ai.map '{"from": "guard", "to": "player"}'
```

Red ground can't be reached from `from`.

## Cost

Measured on a 4-core cloud Linux machine, release build, on 200 x 200 m of ground with 666 walls:

- 200 agents crossing it: 1 to 2 ms a tick on average, 15 to 30 ms at worst.
- A 280 m path over ground no path has crossed yet: 0.13 s, as its mesh is made then. Again: 8 ms.
- 200 agents all setting off at once on new ground: 0.7 to 0.9 s, once. Put it behind a loading screen.

## Not here yet

- Changing `velay_sim`'s own behaviours (`Waypoints`, `Follow`) to use paths. They still go straight.
- Riding moving platforms. The mesh is only what stays put.
