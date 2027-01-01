# Controls players can change

By default the engine's actions sit on fixed keys (WASD moves, Space jumps; see
[export.md](export.md#input)). Add a `Controls` component and the player can move each one to the
key, button or stick they like. A world without one works as before.

## The quick way

```json
[
  {"op": "spawn", "name": "controls", "components": {"Controls": {}, "LocalSave": {}}},
  {"op": "spawn", "name": "controls_menu", "components": {
    "UiPanel": {"size": [860, 480], "color": [0.09, 0.09, 0.11, 0.96], "corner_radius": 16},
    "ControlsMenu": {}
  }}
]
```

`Controls {}` covers moving, `jump`, `interact` and `run`. `LocalSave {}` keeps the player's
changes on their device; without one they last until the game closes. A game that has a
`LocalSave` already needs no second one.

`ControlsMenu {}` fills its panel with a row for each action, a button for each device and a
reset button. The rows are made as the menu is shown, and go when it is despawned. It works by
mouse, touch, keyboard and pad. Show and hide it with `UiPanel.visible`. Its texts, colours, font
and sizes are fields, and `devices: ["keys", "pad", "xr"]` chooses the columns.

## The game's own actions

```json
{"Controls": {"actions": [
  {"name": "move_x-", "label": "Steer left"},
  {"name": "move_x+", "label": "Steer right"},
  {"name": "jump"},
  {"name": "dash", "label": "Dash", "bind": ["key_f", "mouse_right", "pad_b"]},
  {"name": "map", "label": "Map", "bind": ["key_m", "pad_back"], "group": "menus"}
]}}
```

- The game reads `dash` in `Input.held`, as it reads `jump`.
- A name ending in `+` or `-` is half of an axis in `Input.axes`, so each direction is bound on
  its own. A stick or trigger bound to it stays analog.
- Escape leaves an exported game, and so does Android's Back button, unless an action is bound
  to `key_escape`: then both are that action's, on every press. Bind one
  (`{"name": "back", "bind": ["key_escape", "pad_b"]}`) to close a menu or open the pause screen,
  and emit `quit {}` where there is nothing left to go back from.
- The engine's own actions need no `bind` or `label`.
- Only listed actions change. The rest, such as the `ui_*` ones that move around menus, keep
  their fixed keys, so a player can't lock themselves out of the settings screen.
- Two actions of one `group` can't share a binding: taking another's key swaps the two. Actions
  in different groups can share.
- Code that reads a key by name (`key_e`) hears that key whatever the player chose. Read actions.

## What can be bound

| Device | Names |
|---|---|
| Keyboard | `key_a`, `key_1`, `key_space`, `key_shift`, `key_up`, `key_f1`, `key_comma`, `key_kp_4`... |
| Mouse | `mouse_left`, `mouse_right`, `mouse_middle`, `mouse_back`, `mouse_forward`, `mouse_wheel_up`, `mouse_wheel_down` |
| Gamepad | `pad_a`, `pad_b`, `pad_x`, `pad_y`, `pad_lb`, `pad_rb`, `pad_lt`, `pad_rt`, `pad_ls`, `pad_rs`, `pad_back`, `pad_start`, `pad_dpad_up`..., `pad_left_x-` (left), `pad_left_y-` (up)... |
| Touch controllers | `xr_right_primary` (A), `xr_right_secondary` (B), `xr_left_trigger`, `xr_left_grip`, `xr_left_menu`, `xr_left_stick`, `xr_left_stick_y+` (forward)... |

Keys go by where they are on a US keyboard, and are named that way on other layouts too. Touch
controls on a phone's screen aren't bindings and stay as they are.

## A screen of your own

Any `UiButton` can drive it, by its `action`:

| Action | Does |
|---|---|
| `rebind:jump` | waits for the next press on any device and gives it to `jump` |
| `rebind:jump:pad`, `rebind:jump:keys:1` | takes only that device's press; replaces its second binding |
| `rebind_clear:jump:keys` | leaves `jump` with no key |
| `rebind_reset:jump`, `rebind_reset` | puts back one action's defaults, or everything's |

While it waits, the game hears no input at all. Escape, Start on a pad, a touch or ten seconds
(`wait_seconds`) cancel it. It emits `rebind_listening`, then `rebound {action, binding, label,
swapped_with, saved}` or `rebind_cancelled`. `reserved: ["key_m"]` keeps keys out of reach.

A `ControlLabel` writes a binding into the `UiText` beside it and keeps it current, for prompts
too: `{"UiText": {}, "ControlLabel": {"action": "interact", "text": "Press {} to open"}}` reads
"Press E to open", and "Press Square to open" once the player picks up a PlayStation pad.

From Rust, `velay_sim::Controls` has the same as methods: `bind`, `clear`, `reset`, `listen`,
`bindings`, and `map`, which applies a player's bindings to an `Input`. A networked game maps
each player's input before sending it, so the others don't need that player's bindings.
