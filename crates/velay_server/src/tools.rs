//! Descriptions and input schemas of the built-in engine methods. MCP tools are generated from
//! these, so a method and its tool can't drift apart.

use serde_json::{Value, json};
use velay_core::ToolDef;

/// The built-in methods as tool definitions.
pub fn builtin_tools() -> Vec<ToolDef> {
    // Two lists: one `json!` literal this size hits the macro recursion limit.
    let (core, history, testing, person) = (builtin_json(), history_json(), testing_json(), person_json());
    core.as_array()
        .unwrap()
        .iter()
        .chain(history.as_array().unwrap())
        .chain(testing.as_array().unwrap())
        .chain(person.as_array().unwrap())
        .map(|t| ToolDef {
            name: t["name"].as_str().unwrap().to_string(),
            description: t["description"].as_str().unwrap().to_string(),
            input_schema: t["inputSchema"].clone(),
        })
        .collect()
}

fn builtin_json() -> Value {
    let target = json!({
        "branch": {"type": "string", "description": "Branch name (default: trunk)"},
        "session": {"type": "string", "description": "Play session name, e.g. 'play'"}
    });
    let with_target = |mut props: Value| {
        props.as_object_mut().unwrap().extend(target.as_object().unwrap().clone());
        props
    };
    let cameras = json!({"type": "array", "items": {"type": "object"},
        "description": "List of {entity: name} or {eye:[x,y,z], target:[x,y,z], fov}; default: the world's active camera or an auto-framed view"});
    let input = json!({"type": "object", "description": "Input held: {held: ['jump', ...], axes: {move_x: -1..1, ...}}",
    "properties": {
        "held": {"type": "array", "items": {"type": "string"}},
        "axes": {"type": "object", "additionalProperties": {"type": "number"}}
    }});
    json!([
        {
            "name": "world.apply_ops",
            "description": "Apply a list of ops atomically (all or none). Ops: \
    {op:'spawn', name, components:{Name:{...}}} | {op:'set', entity, component, value} (replace) | \
    {op:'patch', entity, component, value} (merge fields) | {op:'remove', entity, component} | \
    {op:'despawn', entity} | {op:'rename', entity, name}. Returns spawned ids and the new head; pass hash:true for the world hash. \
    Approved values: an entity's Approved component {locks: [{component, path (JSON pointer, '' = whole component; component '@name' locks the name), \
    by, at, evidence, reason}]} locks values a person confirmed. A batch that changes a locked value, despawns its entity, or removes or edits \
    an existing lock is refused with who approved it and why, unless it passes override: {reason}, which is recorded in world_log. \
    Adding locks needs no override; at and by default to the server clock and the author.",
            "inputSchema": {"type": "object", "required": ["ops"], "properties": {
                "ops": {"type": "array", "items": {"type": "object"}},
                "branch": {"type": "string", "description": "Apply to this branch instead of the trunk"},
                "session": {"type": "string", "description": "Patch this running play session's world instead (debugging: \
    change a component mid-run, then sim_step again). Not logged or saved; sim_reset discards it. Approved locks are not enforced \
    here, because a session patch never reaches the trunk."},
                "author": {"type": "string", "description": "Who is making the change (shown in world_log)"},
                "hash": {"type": "boolean", "description": "Also return the world hash (costs a pass over the world)"},
                "override": {"type": "object", "required": ["reason"], "properties": {"reason": {"type": "string"}},
                    "description": "Change approved values anyway; the reason (required) is recorded on each op that broke a lock"}
            }}
        },
        {
            "name": "world.query",
            "description": "Read entities. Filter by names/ids (entities), by components they all have (with), or by tag. \
    Limit which components are returned with components, or get just ids and names with names_only. Default limit 100.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "entities": {"type": "array", "items": {}},
                "with": {"type": "array", "items": {"type": "string"}},
                "tag": {"type": "string"},
                "components": {"type": "array", "items": {"type": "string"}},
                "names_only": {"type": "boolean"},
                "limit": {"type": "integer"},
                "hash": {"type": "boolean", "description": "Also return the world's content hash"}
            }))}
        },
        {
            "name": "sim.run",
            "description": "Run a play session in real time on the server (the network pumped between ticks), so it plays on \
    while you change it: a person watching it with `velay view --session <name>` sees every op land in the running game. \
    running:false stops it. sim.step still works on it meanwhile.",
            "inputSchema": {"type": "object", "properties": {
                "session": {"type": "string", "description": "Default play"},
                "running": {"type": "boolean", "description": "Default true"}
            }}
        },
        {
            "name": "sim.input",
            "description": "A person's device input for a running session (a live view forwards its clicks and keys here), \
    delivered a tick at a time. session:\"focus\" is the session the agent is working in. events: [{type: move|down|up|scroll|leave, \
    x, y, dx?, dy?}] in pixels on screen; held: the actions held now; text: typed this frame.",
            "inputSchema": {"type": "object", "properties": {
                "session": {"type": "string"},
                "events": {"type": "array", "items": {"type": "object"}},
                "held": {"type": "array", "items": {"type": "string"}},
                "text": {"type": "string"},
                "screen": {"type": "array", "items": {"type": "number"}}
            }}
        },
        {
            "name": "assets.info",
            "description": "What a project asset is before you place it: a mesh's bounds (min, max, size in metres at scale 1), \
    vertex and triangle counts, and the scale that gives it a height you want; an image's pixel size. Imported and generated \
    models arrive at any scale (a 5 m cloud, a 2.7 m rose), so measure first.",
            "inputSchema": {"type": "object", "required": ["path"], "properties": {
                "path": {"type": "string", "description": "Project path, e.g. assets/clouds/cumulus_a.glb or assets/cards/As.png"},
                "height": {"type": "number", "description": "Optional: the height in metres you want; the reply says the uniform scale for it"}
            }}
        },
        {
            "name": "level.save",
            "description": "Keep entities (and all that hangs on them) as a level: a JSON file in the project that a LevelInstance {level} \
    puts into the world, as often as you like and only while someone is near if you give it near. With replace (the default) one \
    LevelInstance takes their place in the world (undo with world.undo {n: the ops returned}; the file stays). Names of entities become <instance>/<name>; anything outside that names one of \
    them is listed as still_named.",
            "inputSchema": {"type": "object", "required": ["entities"], "properties": with_target(json!({
                "entities": {"type": "array", "items": {}, "description": "Names or ids"},
                "path": {"type": "string", "description": "Where to keep it, under assets/ (default assets/levels/<name>.json)"},
                "name": {"type": "string", "description": "What to call the instance (default: the first entity's name)"},
                "origin": {"type": "array", "items": {"type": "number"}, "description": "The level's middle (default: where the first entity is)"},
                "near": {"type": "number", "description": "LevelInstance.near for the instance: metres at which it comes in (default 0, always there)"},
                "replace": {"type": "boolean", "description": "Put an instance in their place (default true); false only writes the file"},
                "overwrite": {"type": "boolean", "description": "Write over a file that is there already (undo doesn't bring it back)"},
                "author": {"type": "string"},
                "override": {"type": "object", "description": "As in world.apply_ops, where a value of theirs is approved"}
            }))}
        },
        {
            "name": "level.partition",
            "description": "Cut a wide world into square levels that come in as the camera or player nears and go again behind them, so only \
    what is near is simulated and drawn. What belongs to the whole world stays (cameras, sun, sky, terrain, roads, scatters, player, UI), and so does \
    whatever another entity names; tell it what else must stay with keep. ground: true cuts the ground too: worked out at its full spacing however wide it is \
    (up to 8192 heights a side, where a Terrain alone stops at 1024), in squares with the grass and trees scattered on them, with a coarse one behind them to be seen from afar. \
    layers puts what is tagged with one of those names into squares that are only there while a Layers {active: [names]} says so. The level files are written to dir; undo with world.undo {n: the ops returned}.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "cell": {"type": "number", "description": "Metres to a side of a square (default 64)"},
                "near": {"type": "number", "description": "Metres from its edge at which a square comes in (default 1.5 cells)"},
                "dir": {"type": "string", "description": "Where the files go (default assets/levels/world)"},
                "keep": {"type": "array", "items": {}, "description": "Entities that must always be there, by name or id"},
                "layers": {"type": "array", "items": {"type": "string"}, "description": "Tags whose entities go into layers of their own, turned on and off while the game runs"},
                "ground": {"description": "true, or the name of a Terrain: cut its ground up too. Roads on it keep their way and become part of it"},
                "ground_cell": {"type": "number", "description": "Metres to a side of a square of ground (default 256)"},
                "ground_near": {"type": "number", "description": "Metres from its edge at which a square of ground comes in (default its side, and no less than near)"},
                "overwrite": {"type": "boolean", "description": "Write over files that are there already (undo doesn't bring them back)"},
                "author": {"type": "string"},
                "override": {"type": "object", "description": "As in world.apply_ops"}
            }))}
        },
        {
            "name": "layout.make",
            "description": "Lay out a village, a camp, an orchard, a ruin by rules that build on each other, as entities you can then move and change one by one. \
    steps run in order, each {id, from, places, offset, face, turn_deg, scale, only, put}. places finds them: {along: {line: a road or spline, every, beside, both_sides, stray}}, \
    {grid: {area, cell, stray}}, {anywhere: {area, count, spacing}}, {ring: {radius, count}}, {around: {size, every}} (the sides of a yard) or same; from: an earlier step's id does it again at each of that one's places, turned as it is. \
    only drops places: slope_deg, height, off_road, near: [{to: step or entity, metres: [from, to]}], inside: a closed spline, patches, chance, most. \
    put is one of [{weight, level | mesh | components}] by chance; none only finds places for later steps. Example: houses {along road, every 18, beside 12, both_sides} put a house level; fence {from houses, around {size:[14,16], every 2}} put a fence mesh; \
    trees {from houses, anywhere {area:[12,8], count 3}, offset [0,0,12], only near houses [5,0]}. The rules stay on the entity as Layout: call again with another seed or changed steps and what it made before is replaced \
    (remove FromLayout from one you changed by hand to keep it). For thousands of one thing use Scatter.",
            "inputSchema": {"type": "object", "required": ["entity"], "properties": with_target(json!({
                "entity": {"description": "The entity whose place it starts from, by name or id; spawn one with a Transform first"},
                "steps": {"type": "array", "items": {"type": "object"}, "description": "The rules (default: those its Layout has); world.schema has LayoutStep under Layout"},
                "seed": {"type": "integer", "description": "Another seed, another order (default: its Layout's)"},
                "dry_run": {"type": "boolean", "description": "Only say where things would go (the first 200)"},
                "author": {"type": "string"},
                "override": {"type": "object", "description": "As in world.apply_ops"}
            }))}
        },
        {
            "name": "light.bake",
            "description": "Work out the bounce light of a LightProbes volume from the scene as it stands (sun, lamps, sky, glowing \
    surfaces, and the colours they pick up off walls and ground), write it to assets/probes/ and point the volume at it; and the light of every LightMap {texels: a metre}, \
    a fine picture of it on one mesh that stands still (floors, walls, furniture; returned as maps). Needs no GPU; \
    seconds for most scenes. Spawn {Transform, LightProbes: {size, spacing}} first (size [0,0,0] = the whole scene). What moves is left out \
    on its own (dynamic bodies, characters, animated things) and listed as left_out; tag anything else that will move no_bake. Put a LightPortal {size: [w, h]} in each window of a room the sky lights, or the light is blotched. Bake again \
    after changing the scene, the sun or the sky.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "entity": {"description": "The LightProbes or LightMap entity, by name or id (not given: the one LightProbes and every LightMap)"},
                "rays": {"type": "integer", "description": "Rays from each probe and texel (default 512; 2048 for a final bake)"},
                "bounces": {"type": "integer", "description": "Surfaces light may bounce off on its way (default 3)"}
            }))}
        },
        {
            "name": "reflection.bake",
            "description": "Give a room its own reflections: looks around from a ReflectionProbe, writes what it sees to \
    assets/reflections/ and points the probe at it. Polished floors, metal, glass and wet things in its box then mirror the room \
    in place of the open sky. Spawn {Transform (the middle of the room, about eye height), ReflectionProbe: {size: [width, height, \
    depth]}} first. What moves is left out (as light.bake does) and listed as left_out. Bake again after changing the room or its light; \
    bake light first, reflections after.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "entity": {"description": "The ReflectionProbe entity, by name or id (default: every one in the world)"}
            }))}
        },
        {
            "name": "impostor.bake",
            "description": "Give a thing a stand-in for far away: takes pictures of it, and of all that is under it, from all round, writes \
    them as cards to assets/impostors/ and spawns <name>_far beside it, which takes over from the distance where the difference stops showing \
    (DrawDistance on both). A tree, or a whole house of a hundred parts, then costs one card there, lit and shadowed as it would be. Works on \
    a mesh, a parent of many, and a Scatter (every tree of a wood). Not for ground, nor for what must be seen to move far off. Bake again after \
    changing the thing; the stand-in and its distances stay.",
            "inputSchema": {"type": "object", "required": ["entity"], "properties": with_target(json!({
                "entity": {"description": "The thing, by name or id"},
                "from": {"type": "number", "description": "Metres from which the stand-in is shown (default: where a texel of it is a pixel of a 1080p screen, about 9 times the thing's size)"},
                "size": {"type": "integer", "description": "Pixels a picture is wide and high (default 128; 256 to have it take over at half the distance)"},
                "around": {"type": "integer", "description": "Pictures round it (default 12)"},
                "above": {"type": "integer", "description": "Heights it is taken from, level upward (default 4: level, 11, 32 and 58 degrees; 1 for what is only seen from the ground)"},
                "grid": {"type": "integer", "description": "Instead of around and above: this many pictures each way in a square, spread evenly over every way it can be seen from, straight above too (8 makes 64; for what a high camera goes over). An octahedral impostor"},
                "below": {"type": "boolean", "description": "With grid: from underneath as well, for what flies"}
            }))}
        },
        {
            "name": "picture.cut",
            "description": "For a picture too large to hold whole (past 8192 pixels a side, up to 65536; say an island seen from above laid once \
    over its ground): cuts it into squares at every size, so that a game reads and holds only those it sees, as finely as it sees them, in about \
    70 MB for all such pictures together. Put the .mosaic file it writes in Material.texture (the base colour) like any picture. Cut again after changing the \
    picture. Needs free disk of about 5.4 bytes a pixel while it works. Exports need only the .mosaic file and the .parts folder beside \
    it: keep the picture itself outside assets/.",
            "inputSchema": {"type": "object", "required": ["from"], "properties": {
                "from": {"type": "string", "description": "Project path of the picture (PNG or JPG), or of sheets of one size that lie side by side, with {x} and {y} where their column and row are: art/island_{x}_{y}.png, counted from 0 or 1, rightward and down. Sheets keep memory low: one row of them is open at a time"},
                "to": {"type": "string", "description": "Project path of the file to write, ending in .mosaic (default assets/pictures/<name>.mosaic)"}
            }}
        },
        {
            "name": "world.schema",
            "description": "List component types (built-in and game-defined); pass component to get one component's JSON schema, op_schema:true for the op schema.",
            "inputSchema": {"type": "object", "properties": {"component": {"type": "string"}, "op_schema": {"type": "boolean"}}}
        },
        {
            "name": "world.undo",
            "description": "Undo the last n ops (recorded as new ops, so it can itself be undone). Undoing into an approved value needs override: {reason}.",
            "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}, "branch": {"type": "string"},
                "override": {"type": "object", "required": ["reason"], "properties": {"reason": {"type": "string"}}}}}
        },
        {
            "name": "world.log",
            "description": "Read the op history (who changed what). Default: the last 50 entries. Ops that overrode approved values carry override: {reason, broke}.",
            "inputSchema": {"type": "object", "properties": {"since": {"type": "integer"}, "limit": {"type": "integer"}, "branch": {"type": "string"}}}
        },
        {
            "name": "world.branch",
            "description": "Fork the trunk into a named branch for isolated or parallel work. Each agent should use its own branch.",
            "inputSchema": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}
        },
        {
            "name": "world.merge",
            "description": "Merge a branch into the trunk. Non-conflicting ops land; ops that touch an entity/component the trunk changed since the fork, \
    or that would break an approved value on the trunk, are returned as conflicts to resolve with new ops. keep:true continues the branch from the merged trunk. \
    override: {reason} lets the branch's ops change approved values (recorded in world_log).",
            "inputSchema": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}, "keep": {"type": "boolean"},
                "override": {"type": "object", "required": ["reason"], "properties": {"reason": {"type": "string"}}}}}
        },
        {
            "name": "world.branches",
            "description": "List open branches.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "lang.check",
            "description": "Check a game's translations. For each language file (assets/lang/<tag>.json): missing and extra keys, messages that \
    can't be read or drop a {value} or a plural the language needs, characters no font has (and which font to add), and screen: the layout \
    problems the world's UI has in that language and not in the source's (text out of its button, overlaps). Also the screen with words a \
    third longer, keys no file has, and texts with no UiTranslate. Languages are set by a Language entity and shown by UiTranslate {key}. \
    Check a session to see the screen it is on.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "languages": {"type": "array", "items": {"type": "string"}, "description": "Only these tags (default all)"},
                "width": {"type": "integer"}, "height": {"type": "integer", "description": "Default 1280x720: use the device's"}
            }))}
        },
        {
            "name": "world.snapshot",
            "description": "The whole world as JSON (large; prefer world_query).",
            "inputSchema": {"type": "object", "properties": with_target(json!({}))}
        },
        {
            "name": "sim.reset",
            "description": "Start (or restart) a play session: a running copy of the trunk or a branch with the game's systems. \
    scenario names a starting state the game's setup code knows (it reads the velay_core::Scenario resource): a late level, the result screen.",
            "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}, "branch": {"type": "string"},
                "scenario": {"type": "string", "description": "A named starting state for the game's setup (default: a normal start)"}}}
        },
        {
            "name": "sim.step",
            "description": "Advance a play session by fixed ticks, headless and deterministic (starts session 'play' from the trunk if needed). Optional input is held from now on.",
            "inputSchema": {"type": "object", "properties": {
                "session": {"type": "string"},
                "ticks": {"type": "integer"},
                "input": input.clone(),
                "hash": {"type": "boolean"}
            }}
        },
        {
            "name": "view.capture",
            "description": "Render the world to images (default 960x540) and return them. Each image carries gpu_ms (the frame's \
    GPU time) and gpu_stages ([{stage, ms, passes}]: shadow, mirror, main, ssao, shafts, bloom, tonemap, painterly, ui, panels; the GPU time each \
    adds) when the GPU has timestamp queries. That is the capture machine's GPU, and a first capture at a size pays one-off costs: for a \
    device's frame budget read perf_stats frames from the running dev build.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "cameras": cameras.clone(),
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "ui": {"type": "boolean", "description": "Draw the screen UI (default true); false shows the scene alone"}
            }))}
        },
        {
            "name": "view.trace",
            "description": "A slow, true picture of the scene, worked out path by path on the CPU: light bounces off everything, mirrors and \
    glass show what is really there, lamps with a size and a sun with a width throw soft shadows. Use it to judge the game's own lighting \
    (both pictures come back, each with its brightness 0..1, and differs_by 0..1), to see what baked or live light should add up to, or for a still \
    to keep. The game itself never draws this way. The sky, particles, splats, water, weather, panels, the UI and the lens are the game's own. simplified lists \
    things whose material has parts that aren't traced (all of surface but glass, veins, a painted look), and the weather where it has wet or snowed on the ground; decals and bending plants aren't either. \
    About 10 s at the default size in a simple scene; the time goes with width x height x samples.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "cameras": cameras.clone(),
                "width": {"type": "integer", "description": "Default 640"},
                "height": {"type": "integer", "description": "Default 360"},
                "samples": {"type": "integer", "description": "Paths a pixel, 1 to 4096 (default 64; four times as many halves the grain)"},
                "bounces": {"type": "integer", "description": "Surfaces light may bounce off (default 6)"},
                "clean": {"type": "boolean", "description": "Clean away the grain that is left (default true)"},
                "seconds": {"type": "number", "description": "Stop after so long with the paths it has (default 45; 0 for no limit)"},
                "beside": {"type": "boolean", "description": "Also return the picture the game draws (default true)"},
                "ui": {"type": "boolean", "description": "Draw the screen UI (default true)"}
            }))}
        },
        {
            "name": "view.inspect",
            "description": "What is on screen, as facts instead of a picture. For each entity: state (on_screen, partly_off_screen, \
    off_screen, behind_camera, not_drawn), pixels, pixels_alone (drawn with nothing in front), occluded_fraction and occluded_by, \
    bbox, origin_px, and ui_over (UI covering it). For each point [x, y]: the entity, world point, depth and triangle under it, and \
    the UI element and the topmost sprite there. For UI entities: rect, text_rect, glyph_px, contrast, shown_fraction, scroll extent. \
    For Sprite entities: state, center_px, size_px, turn_deg, bbox, shown_fraction, layer and covered_at_center_by (sprites drawn over its middle). issues lists every \
    layout problem on screen (off_screen, clipped_by_screen, overflows_parent, overflows_width, small_glyphs, text_overlap, \
    focus_ring_clipped, low_contrast). No image unless image: 'full' or 'crop' (cropped to the entities asked about). \
    Default size 1280x720 (UI is laid out at this size, so use the device's).",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "camera": {"type": "object", "description": "{entity: name} or {eye, target, fov}; default the world's camera"},
                "width": {"type": "integer"}, "height": {"type": "integer"},
                "entities": {"type": "array", "items": {}, "description": "Names or ids: meshes, sprites or UI elements"},
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Pixels [x, y] from the top-left"},
                "ui": {"type": "boolean", "description": "Run the UI layout checks (default true)"},
                "min_glyph_px": {"type": "number", "description": "Default 9"},
                "min_contrast": {"type": "number", "description": "Default 3 (:1)"},
                "image": {"type": "string", "enum": ["full", "crop"]}
            }))}
        },
        {
            "name": "forge.preview",
            "description": "Lookdev any mesh asset in the project: ONE contact-sheet PNG with front, side, back and three-quarter views under a \
    fixed studio rig (warm key, cool fill, rim, shadow on the floor), a metric grid and part names, then the silhouette and the base colour, \
    normal, roughness, AO and curvature channels; plus measures (bounds per part, height, height in heads for figures, triangles, \
    texel density per material) and lint warnings. forge.model, forge.humanoid and forge.rig return the same by default. \
    Example: {\"name\":\"urn\"} or {\"path\":\"assets/models/tree.glb\"}",
            "inputSchema": {"type": "object", "properties": {
                "name": {"type": "string", "description": "A forge asset name (assets/forge/<name>.glb)"},
                "path": {"type": "string", "description": "Any project .glb path (wins over name)"},
                "width": {"type": "integer", "description": "Sheet width in pixels (default 1200, 480..2400)"}
            }}
        },
        {
            "name": "view.record",
            "description": "Step a play session for `ticks` ticks, capturing every `every` ticks, and return ONE contact-sheet PNG \
    (frames in a grid, each labelled t=<tick>) so you can see motion in a single image. The session keeps running from where it ends.",
            "inputSchema": {"type": "object", "properties": {
                "session": {"type": "string", "description": "Session to step (default 'play'; started if missing)"},
                "branch": {"type": "string", "description": "Branch to start the session from if it doesn't exist"},
                "ticks": {"type": "integer", "description": "Total ticks to step (default 120)"},
                "every": {"type": "integer", "description": "Capture every k ticks (default ticks/8); at most 64 frames"},
                "input": input.clone(),
                "cameras": {"type": "array", "items": {"type": "object"}, "description": "One camera (first is used)"},
                "width": {"type": "integer", "description": "Frame width (default 320)"},
                "height": {"type": "integer", "description": "Frame height (default 180)"},
                "columns": {"type": "integer"}
            }}
        },
        {
            "name": "view.compare",
            "description": "Capture the world and compare it with a golden PNG under the project's tests/golden/. Returns similarity (0..1), \
    changed_fraction, pass (similarity >= min_similarity, default 0.99) and a diff image (changed pixels red). update:true writes the golden instead.",
            "inputSchema": {"type": "object", "required": ["golden"], "properties": with_target(json!({
                "golden": {"type": "string", "description": "Golden name or relative path, e.g. 'courtyard' -> tests/golden/courtyard.png"},
                "update": {"type": "boolean"},
                "threshold": {"type": "integer", "description": "Per-channel difference (0-255) that counts as changed (default 16)"},
                "min_similarity": {"type": "number"},
                "cameras": cameras,
                "width": {"type": "integer"},
                "height": {"type": "integer"}
            }))}
        },
        {
            "name": "physics.debug",
            "description": "Explain the physics around one entity (usually in a session): its body and collider, every collider within \
    radius meters (nearest first) with the exact distance, contact normal and whether it touches or penetrates, and for a \
    CharacterController its settings, state (grounded, velocity) and the ground under its feet (slope, walkable, the \
    correction the controller applies). Use it when something won't move, falls through, or floats.",
            "inputSchema": {"type": "object", "required": ["entity"], "properties": with_target(json!({
                "entity": {"description": "Name or id"},
                "radius": {"type": "number", "description": "How far to look for nearby colliders, meters (default 3)"},
                "limit": {"type": "integer", "description": "Most nearby colliders to list (default 20)"}
            }))}
        },
        {
            "name": "code.build",
            "description": "Compile the project's Rust game crate (game/ : Cargo.toml + src/lib.rs exporting `pub const GAME: velay_core::Game`). \
    Returns ok, or compiler errors as [{file, line, column, message, code, rendered}]. Does not swap the running code; code_reload does. \
    reused:true means nothing it was built from has changed and the library kept from the last build was loaded instead of compiling. \
    engine_changed:true means the engine was rebuilt after this server started, so nothing can be built here until the server (the studio) is restarted.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "code.reload",
            "description": "Build (unless build:false) and hot-swap the game code while the server runs. Worlds and play sessions keep their \
    entities, tick and input; sessions get the new systems. Returns compiler errors like code_build if the build fails. \
    unchanged:true means the code that is running is already this build, so nothing was swapped.",
            "inputSchema": {"type": "object", "properties": {"build": {"type": "boolean"}}}
        },
        {
            "name": "engine.status",
            "description": "Engine, project, game code build, GPU, last capture time, asset errors, branches and play sessions.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "perf.stats",
            "description": "Per-method latency percentiles (p50/p90/p99/max ms), session sim speed, capture and build times. \
    last_code: whether the game code was last 'built' or 'reused' from a kept build (last_build_ms is then the load). open: ms from the engine \
    starting to the studio's first frame (window_ms) and to the first frame of the game with its code running (live_ms). \
    frames: for a running dev build (session 'device'), its last ~600 frames as drawn on the device: fps, interval_ms (frame to frame, \
    what the player sees), cpu_ms, gpu_ms and gpu_stages (each {p50, p95, max}); budget: a frame's ms at the display's fastest rate and the share of frames whose cpu or gpu work ran over it \
    (read it while something moves: a resting device slows its clocks); gpu_timing false means the GPU can't time passes.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "perf.frames",
            "description": "What a frame costs the GPU, measured properly: draws the target (a session, branch or the trunk) `frames` times \
    back to back without reading pixels back, sets the first fifth aside while the GPU warms, and returns gpu_ms and each stage in gpu_stages \
    as {min, p50, p95}. One capture of an idle GPU can read several times too high; use this to budget a frame, to compare two versions of \
    a scene, or to find the stage a cost is in. Give it the size the player's screen really is (a phone is about 1200x2600). channel draws an \
    unlit view instead (base_color, normal, ...): if that is as slow as lit, the cost is in geometry and overdraw, not lighting. \
    On a running dev build (session 'device') it measures the game as it draws on the device instead: it forgets the frames kept, waits \
    for `frames` new ones (default 240) and returns what perf.stats frames does (fps, interval_ms, cpu_ms, gpu_ms, gpu_stages), so a reading \
    taken right after changing the world holds nothing from before the change.",
            "inputSchema": {"type": "object", "properties": with_target(json!({
                "width": {"type": "integer"}, "height": {"type": "integer"},
                "frames": {"type": "integer", "description": "How many frames to draw (default 120)"},
                "cameras": {"type": "array", "items": {"type": "object"}, "description": "One camera (default: the world's active camera)"},
                "ui": {"type": "boolean", "description": "false leaves the screen UI out"},
                "channel": {"type": "string", "description": "lit (default), base_color, normal, roughness, occlusion, silhouette or metallic"}
            }))}
        },
        {
            "name": "logs.tail",
            "description": "Recent engine log lines (errors, merges, builds, GPU info). contains filters lines.",
            "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}, "contains": {"type": "string"}}}
        }
    ])
}

/// History steps and regression search: `history.*` and `world.bisect`.
fn history_json() -> Value {
    json!([
        {
            "name": "world.bisect",
            "description": "Find the op that broke a playtest. Takes the same steps as playtest_run; the playtest must fail on the trunk now. \
    Rebuilds the trunk as it was after earlier ops (from the inverses in the op log, on scratch copies: the trunk is never touched), \
    runs the playtest on each, and binary-searches for the first op after which it fails. Without good, it searches back from the head \
    (1, 2, 4, ... ops) for a passing world, so it finds the most recent regression. Returns {first_bad: {seq, author, op, step?}, last_good, tested, results}; \
    step is the history step holding that op, with code_changed when that step also changed the game code. Captures in the steps are skipped. \
    Reports nothing_to_bisect when the playtest passes at the head and fails_at_earliest when no rebuilt world passes.",
            "inputSchema": {"type": "object", "required": ["steps"], "properties": {
                "steps": {"type": "array", "items": {"type": "object"}, "description": "playtest_run steps"},
                "good": {"type": "integer", "description": "An op seq after which the playtest is known to pass (default: search back from the head)"}
            }}
        },
        {
            "name": "history.step",
            "description": "Close a step in the history: every op since the previous step, under the request that caused it and one line \
    saying what changed. Call it once when a request is done (like a commit). Records the world hash, the code (git commit of the project \
    and the hot-reload build) and optional capture hash and cost. Returns the step with its op range.",
            "inputSchema": {"type": "object", "required": ["summary"], "properties": {
                "summary": {"type": "string", "description": "One line: what changed"},
                "request": {"type": "string", "description": "The person's words, or omit for 'on its own'"},
                "author": {"type": "string"},
                "capture_hash": {"type": "string", "description": "Hash or name of a capture of the result"},
                "cost": {"type": "string", "description": "What it cost, e.g. '12 credits'"},
                "branch": {"type": "string", "description": "Record on this branch instead of the trunk (branch steps are not saved)"}
            }}
        },
        {
            "name": "history.list",
            "description": "List history steps (compact): id, op range, request, summary, author, hash, code, cost, changed (false when it left the world and the code as they were); and at, the step the world stands at \
    (the newest, or the one last gone back to). since: a step id (pass the returned next to get only new steps). Default: the last 20.",
            "inputSchema": {"type": "object", "properties": {"since": {"type": "integer"}, "limit": {"type": "integer"}, "branch": {"type": "string"}}}
        },
        {
            "name": "history.goto",
            "description": "Move the trunk (or a branch) to the world right after a step: rebuilt from the inverses in the op log and committed as \
    ordinary ops, so it is itself in the history (go to a later step, or world_undo, to come back). Returns hash_matches (the world hash equals the \
    one recorded with the step), code_matches, and a note when the code running now differs from the step's. Going back past an approval needs override: {reason}.",
            "inputSchema": {"type": "object", "required": ["step"], "properties": {
                "step": {"type": "integer"},
                "branch": {"type": "string"},
                "override": {"type": "object", "required": ["reason"], "properties": {"reason": {"type": "string"}}}
            }}
        }
    ])
}

/// The testing tools: scripted playtests and fuzzing.
fn testing_json() -> Value {
    let input = json!({"type": "object", "description": "Input held: {held: ['jump', ...], axes: {move_x: -1..1, ...}, \
pointers: [{id, kind: mouse|touch|pen|xr_aim, phase: hover|down|held|up, pos: [x, y], ray?: {origin, dir}, scroll?}], screen: [w, h]}"});
    let expect = json!({"type": "array", "items": {"type": "object", "required": ["entity", "component", "op"]},
        "description": "[{entity, component, path (JSON pointer like /translation/0, '' for the whole component), op: < <= > >= == != exists absent, value, tolerance?, when?: end|any|always}]"});
    json!([
        {
            "name": "playtest.run",
            "description": "Test the game: start a fresh session (from the trunk or a branch), run scripted steps, and check assertions. \
    Each step runs, in order: tap? (down then up, two ticks), walk_to?, then its ticks with input held (absent = nothing held). Checks: \
    expect (component values at the end of the step; when: 'any' = held at some tick of the step, 'always' = at every tick), \
    events (what the step produced: [{kind, name?, data?: {field or /pointer: value}, count?, absent?}], e.g. {kind: 'tap', data: {face: '+z'}} \
    or {kind: 'ui_click', data: {action: 'play'}}), and the UI layout checks after every step (off_screen, clipped_by_screen, overflows_parent, \
    overflows_width, small_glyphs, missing_glyph, text_overlap, panel_overlap, focus_ring_clipped), which are on by default: turning them off needs layout_reason. \
    tap: {at: [x, y]} | {ui: element} | {entity: name}. walk_to: {to: [x, z] | [x, y, z] | entity, entity?, arrive? (0.5 m), max_ticks? (3600), run?} \
    steers the character in world space each tick (counts as an assertion). capture?: {cameras?, width?, height?}. \
    file: 'tests/playtests/<name>.json' runs a saved playtest (playtest_fuzz writes them). \
    net: the server, scripted as data, for a networked game (a `Net` component) playtested offline and deterministically: \
    [{http: 'url part', status?, body?} | {send: 'text part', reply: [message, ...]} ($cid in a reply becomes the message's cid) | {open: false}]. Returns pass/fail per assertion with actual values, \
    event counts, the final tick and hash (same script => same hash), timing and captures.",
            "inputSchema": {"type": "object", "properties": {
                "session": {"type": "string", "description": "Session name (default 'playtest'); it is reset first and left running after"},
                "branch": {"type": "string"},
                "scenario": {"type": "string", "description": "A named starting state for the game's setup (as sim_reset takes)"},
                "file": {"type": "string", "description": "A saved playtest in the project; other params given here override its own"},
                "screen": {"type": "array", "items": {"type": "number"}, "description": "[w, h] pixels for layout and pointers (default 1280x720)"},
                "layout": {"type": "boolean", "description": "Layout checks after every step (default true)"},
                "layout_reason": {"type": "string", "description": "Required with layout: false"},
                "min_glyph_px": {"type": "number", "description": "Default 9"},
                "net": {"type": "array", "items": {"type": "object"}, "description": "Scripted server replies (see above)"},
                "steps": {"type": "array", "items": {"type": "object", "properties": {
                    "ticks": {"type": "integer"},
                    "input": input.clone(),
                    "tap": {"type": "object"},
                    "expect": expect.clone(),
                    "events": {"type": "array", "items": {"type": "object", "required": ["kind"]}},
                    "capture": {"type": "object"},
                    "walk_to": {"type": "object", "required": ["to"]}
                }}}
            }}
        },
        {
            "name": "device.recording",
            "description": "On a dev build (velay export --dev): everything the running game did since it started, every tick's input \
    (pointers, held actions, axes, XR head pose) and every live op, as playtest_run params that replay it exactly on another machine. \
    Returns {start: {tick, hash}, end: {tick, hash}, ticks, replay: {method, params}}. Replay on the project's trunk (same start \
    hash) and add expect/events to turn a bug the person hit on the device into a test that fails on the Mac.",
            "inputSchema": {"type": "object", "properties": {"session": {"type": "string", "description": "Default 'device'"}}}
        },
        {
            "name": "playtest.fuzz",
            "description": "Search for bugs with generated input: run many seeded random traces (held actions, axes, taps on buttons and \
    anywhere) on fresh copies of the world, checking invariants and forbidden events every tick and the layout checks every layout_every \
    ticks. The first failing trace is shrunk to its shortest form (fewer segments and ticks, less input) and saved as \
    tests/playtests/<name>.json, which playtest_run {file} replays until the bug is fixed. Deterministic: same params, same result. \
    Bounded by budget_s (default 60 s).",
            "inputSchema": {"type": "object", "properties": {
                "branch": {"type": "string"},
                "traces": {"type": "integer", "description": "Default 100"},
                "length": {"type": "integer", "description": "Ticks per trace (default 600)"},
                "seed": {"type": "integer"},
                "actions": {"type": "array", "items": {"type": "string"}, "description": "Default: ui_up/down/left/right, ui_confirm"},
                "axes": {"type": "array", "items": {"type": "string"}},
                "taps": {"type": "boolean", "description": "Default true"},
                "screen": {"type": "array", "items": {"type": "number"}},
                "invariants": expect,
                "forbid_events": {"type": "array", "items": {"type": "string"}},
                "layout": {"type": "boolean"},
                "layout_every": {"type": "integer"},
                "min_glyph_px": {"type": "number"},
                "budget_s": {"type": "number"},
                "save": {"type": "boolean"},
                "name": {"type": "string"}
            }}
        }
    ])
}

/// The person's side: the only ways an agent addresses the person.
fn person_json() -> Value {
    let when = "Use ONLY for: (1) a question only the person can answer (taste, a choice of direction); (2) something costly or \
hard to undo (spending credits, publishing, deleting); (3) a finished request ready to look at; (4) a problem you can't get past. \
Everything else you write goes to the history silently.";
    json!([
        {
            "name": "ui.say",
            "description": format!("Speak one short line to the person (spoken aloud, with a fading subtitle). {when}"),
            "inputSchema": {"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}}
        },
        {
            "name": "ui.ask",
            "description": format!("Ask the person a question. For taste, show, don't tell: build two or three variants on branches \
    (world_branch, then apply_ops with branch) and pass them as variants; the person sees them side by side and picks one. The chosen branch \
    is merged into the trunk, and its locks become approved values later sessions can't silently undo. Returns at once with the question id \
    (ui_feed shows the answer), or waits up to wait_s seconds. {when}"),
            "inputSchema": {"type": "object", "required": ["question"], "properties": {
                "question": {"type": "string"},
                "choices": {"type": "array", "items": {"type": "string"}},
                "variants": {"type": "array", "items": {"type": "object", "required": ["label", "branch"], "properties": {
                    "label": {"type": "string"}, "branch": {"type": "string"}, "camera": {"type": "object"},
                    "locks": {"type": "array", "items": {"type": "object", "required": ["entity", "component"],
                        "properties": {"entity": {"type": "string"}, "component": {"type": "string"}, "path": {"type": "string"}}}}
                }}},
                "wait_s": {"type": "number", "description": "Wait for the answer up to this many seconds (max 600; default 0)"}
            }}
        },
        {
            "name": "ui.answer",
            "description": "The person's answer to a ui_ask question (the app calls this): choice is a label or an index.",
            "inputSchema": {"type": "object", "required": ["question", "choice"], "properties": {
                "question": {"type": "integer"}, "choice": {}
            }}
        },
        {
            "name": "ui.tell",
            "description": "What the person said (the app calls this), with what they pointed at: pointing [{entity, name, point}].",
            "inputSchema": {"type": "object", "required": ["text"], "properties": {"text": {"type": "string"}, "pointing": {}}}
        },
        {
            "name": "ui.status",
            "description": "Set or read the sphere's state (idle, listening, thinking, working, needs_you) and a quiet progress note for \
    long jobs (\"The statue's face, about 10 minutes\"; empty clears it). speech: false sends spoken lines to the history as text instead.",
            "inputSchema": {"type": "object", "properties": {
                "state": {"type": "string", "enum": ["idle", "listening", "thinking", "working", "needs_you"]},
                "note": {"type": "string"}, "speech": {"type": "boolean"}
            }}
        },
        {
            "name": "ui.agent",
            "description": "An agent outside the studio (Claude Code in a terminal, through `velay agent-hook`) says it's working (a turn \
    began, a tool ran) or idle (the turn ended), so the person's sphere shows it thinking for the whole turn. doing says what it is \
    working on in a few plain words (\"Changing the game's code: garden\"); the studio shows it under the sphere until the next one, \
    so the person watching is never in the dark.",
            "inputSchema": {"type": "object", "required": ["state"], "properties": {
                "state": {"type": "string", "enum": ["working", "idle"]},
                "doing": {"type": "string", "description": "What the agent is doing now, for the person (at most 120 characters)"}
            }}
        },
        {
            "name": "ui.feed",
            "description": "What was said, asked and answered since a cursor (pass back next as since), plus open questions, the sphere state \
    and pending demonstrations. Agents use it to read the person's answers and words.",
            "inputSchema": {"type": "object", "properties": {"since": {"type": "integer"}}}
        },
        {
            "name": "ui.demo",
            "description": "Answer with a demonstration: the person's app plays these playtest steps in its preview, in real time (\"Watch.\"). \
    Use it for behaviour a still frame can't show, e.g. the door opening after the key is picked up.",
            "inputSchema": {"type": "object", "required": ["steps"], "properties": {
                "steps": {"type": "array", "items": {"type": "object"}, "description": "playtest_run steps"},
                "title": {"type": "string"}, "branch": {"type": "string"}
            }}
        },
        {
            "name": "history.timelapse",
            "description": "Show how the game got here: the last steps' worlds rebuilt from the op log and rendered as one contact sheet, \
    each frame labelled with its step.",
            "inputSchema": {"type": "object", "properties": {
                "last": {"type": "integer", "description": "How many recent steps (default 24, max 64)"},
                "width": {"type": "integer"}, "height": {"type": "integer"}, "columns": {"type": "integer"}
            }}
        }
    ])
}
