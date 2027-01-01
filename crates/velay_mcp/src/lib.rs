//! MCP over stdio. Each tool forwards to a Velay engine method, so any MCP client (Claude Code,
//! Claude Desktop, other agents) can build and inspect games. Captures come back as images.

use anyhow::Result;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

/// Where tool calls go: a running server ([`velay_server::Client`]) or an in-process engine.
pub trait Backend {
    /// Calls an engine method with JSON params.
    fn call(&mut self, method: &str, params: Value) -> Result<Value>;
}

impl Backend for velay_server::Client {
    fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        velay_server::Client::call(self, method, params)
    }
}

impl Backend for velay_server::Engine {
    fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        velay_server::Engine::call(self, method, params)
    }
}

impl Backend for std::sync::Arc<velay_server::Engine> {
    fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        velay_server::Engine::call(self, method, params)
    }
}

/// Server instructions sent to the client at `initialize`.
pub const INSTRUCTIONS: &str = "\
Velay is an AI-first game engine. A game is a world of entities with components, changed only \
through ops. Workflow: engine_status -> world_apply_ops to build -> view_capture to look at it -> \
iterate. Every op batch is atomic and undoable (world_undo). Address entities by unique name. \
Built-in components: Transform {translation:[x,y,z], rotation:[pitch,yaw,roll] degrees or quat, \
scale}, MeshRenderer {mesh:{shape:cube|sphere|plane|capsule|cylinder|cone|torus,...} or \
{asset:path}, material:{base_color:[r,g,b,a], metallic, roughness, emissive:[r,g,b], unlit, tint (on an asset, tint and emissive alone keep its own part materials and textures, multiplying by tint and adding emissive; any other field replaces them), \
surface:{coat, coat_roughness (lacquer), sheen:[r,g,b] (cloth), anisotropy, grain_deg (brushed metal), film, film_nm (soap, oil), translucent:[r,g,b] (leaves, paper lit from behind), glass:{clear 0..1, bend (1.5 glass, 1.33 water), thickness (m of it to look through; 0.01 a pane, a solid ball its own size), frost 0..1, rainbow} (clear glass, ice, bottles: base_color tints it), eye:{color, iris, pupil 0.2..0.8, slit, red} (a ball that looks along its +Z: turn it to look about), micro_shadow 0..1 (sun and reflections kept out of fine hollows), into_ground metres (a stone, root or wall takes on the terrain's colour where it meets it; 0.3), corners_place true (the mesh's vertex colours say where cover (red), wear (green) and wet (blue) go, not its colour), \
wet, puddles, cover:{amount, color, slope, breadth, hollows (1 fills those of the relief map first)} (snow by default; moss, dust), wear:{amount, color, metallic} (rubbed edges; needs rounded ones), grime, \
relief:{map, tiles, bump, depth} (height map: detail bumps, parallax), triplanar (metres a repeat), untile} (all off by default; on an asset it is laid over its own materials)}}, \
Light {kind:directional|point|spot|rect (a glowing panel of size:[w,h] m), color, kelvin (e.g. 2700 warm, 6500 white; 0 off), intensity, unit:scene|lux|lumen|candela|nit, range, spot_angle_deg, disc (sun disc size, 0 hides), \
profile (.ies path), cookie (picture the light shines through), cookie_size, cookie_drift:[x,z] (cloud shadows)}, \
TimeOfDay {hour 0..24, hours_per_second, latitude_deg, day} (on the sun's entity: places and colours it, and the moon at night; best with atmosphere), \
FigureLight {} on a character (a painter's warm key and rim that light only that figure; key, rim, fill 0..1 ambient share), Camera {fov_y_deg, ortho_height (above 0: orthographic, the screen's height in world units), \
depth_of_field {blur (0 off; 0.02 gentle to 0.05 strong), distance (m to the subject), depth (m behind it kept sharp)}: the background behind \
the subject goes soft and its lights spread into discs (bokeh), the subject and all in front of it stay sharp; \
particles back there become discs too, so a few small bright additive ones far behind the subject give bokeh where there are no lamps, \
cine {focal_mm, sensor_mm, aperture, shutter, iso, focus, expose} (a real camera's settings: they set the angle, the blur and, with expose, the exposure)}, \
Environment {sky_zenith, sky_horizon, ground, ambient_intensity, fog_color, fog_density, \
exposure, painterly 0..1, bloom, bloom_radius 0..1, bloom_threshold, vignette, ambient_color (else ambient is the sky), \
ambient_sky_mix, sky_band (a third sky colour), sky_band_height, lod_pixels (how far distant models may simplify, default 0.6 of a pixel; 0 = never), hide_covered (true in towns and interiors: what stands behind walls and hills isn't drawn; same picture), fine_models (true where models from files have hundreds of thousands of triangles or more: each patch of them is drawn only as finely as it shows), sharp_shadows (true for shadows of a still sun as sharp as the picture, near and far; takes memory and some time, best where little moves), texture_memory_mb (for large worlds: the most GPU memory pictures of materials may take; each is held only as fine as it is seen), fog_falloff (metres the fog thins over going up from fog_base: ground mist; 0 = even fog), light_shafts 0..1 (the sun in the air: 0.2 to 0.4), mist {density, base (its height), depth, patches 0..1, breadth, drift:[x,z], color, clear:[x,z,from,full]} (drifting banks of ground mist), lamp_shadows (how many point and spot lights cast shadows, default 4), wind {strength, heading_deg, speed}, \
atmosphere {haze, air, altitude, aerial, stars} (a physical sky from the sun's angle, in place of the sky colours; {} is a clear day), hdri {asset (.hdr), turn_deg, intensity} (a photographed sky that also lights the scene), \
temporal {keep} (smooth, steady edges from laying frames over each other; set edge_samples 1 with it, and render_scale 0.6 to 0.8 to draw less and still finish at full size), sharp_scale 0.5 (with render_scale below 1 and no temporal: scaled up along edges and sharpened), frame_ms (13 holds 60 a second: the scene is drawn smaller while frames take longer than that), motion_blur 0..1 (0.5 is a film's), screen_reflections 0..1 (polished floors, metal and puddles mirror what is on the screen, moving things too), scattered_reflections true (with it: rough floors show what stands on them, drawn out and sharp where it touches; best with temporal), \
fine_edges true (with edge_samples 1: long slanting edges come out straight), skin_scatter 0.012 (metres light goes under skin: shadows on a face end in red), figure_shade {} (walkers darken the ground at their feet where no lamp throws a shadow), \
film {tone:neutral|aces|agx|filmic|linear, lut (.cube), lut_amount, auto_exposure {min, max, speed, key}, local_exposure (0.3 to 0.5: a dark room keeps its corners and the street outside isn't burnt out), grain, sharpen, fringe, distortion, flare, streak}}, \
LightProbes {size, spacing} (baked bounce light; then call light_bake), LightMap {texels} (the same laid finely onto one still mesh: the dark under shelves and in corners; then light_bake), LightPortal {size:[w,h]} (in a window or doorway: light_bake looks for the sky there), ReflectionProbe {size} (a room's own reflections, from its middle; then call reflection_bake), Sway {amount, flutter, branches} (the wind moves this plant; branches: 1 lets each branch and leaf swing by itself), Treads {radius, recover} (on a walker: plants with a Sway bend away from it and rise again), Weather {now:{clouds, rain, snow, fog, gusts, lightning (a minute), heat; 0..1}, next:{..} with seconds (turns into it), cloud_base, cloud_depth, cloud_breadth, wet, lying (snow)} (one entity; wets, whitens and shades all that is outdoors, roofs keep it off; emits lightning, thunder and weather_turned; best with Environment.atmosphere), WaterBody {size:[x,z] ([0,0] = to the horizon), waves:{height, length, heading_deg, choppy, sea (thousands of waves: open sea)}, color, clarity (m), depth (only if the camera can go under its bottom), speed, ripples, foam, shore (a beach's rolling foam), caustics, flow:[x,z], flow_map} (a pool, lake, river or sea level at its origin; needs no mesh, only a floor under it), Parent {entity:name}, Tags [..], Splat {asset: .ply/.spz \
gaussian splat}, Pose, Reflection {strength, ripple, resolution} (on a plane/flat mesh: a mirror or still water). ParticleEmitter {max, lifetime, intensity 0..1 (animate this one), burst, shape:point|disc|ring, radius, inner_radius, velocity:cone|radial, direction, spread_deg, speed:[min,max], lift:[min,max], gravity, drag, wind, size:[start,end], color, color_end, soft, lit, blend:alpha|additive, picture {texture, across, down, frames_per_second, any_frame} (a sheet that plays), over_life:[{at 0..1, size, color}], swirl {speed, size, change} (eddies), pulls:[{at, strength, whirl, reach}] (attract, repel, vortex), floor {height, bounce, grip}, split {at, into, speed, keep, size} (fireworks), surface_of (born on that entity's mesh), solid (copies of this entity's own mesh, lit and shadowed: chips, coins, leaves), spin_deg} (soft particles: dust, smoke, spray, sparks; they keep no state, so the cloud moves with its emitter). Trail {width:[here,end], seconds, color, color_end, edge (offset of a blade's tip: a swipe), glows, lit, on} (the ribbon a moving thing leaves). Screen UI, drawn over the frame (units are 1/720 of screen height, +y down, sRGB \
colours; a UI child of a panel via Parent sits inside it): UiText {text, font:serif|sans|inter|inter-light|inter-medium|path.ttf, font_size, \
color, align, anchor:top_left|top|..|center|..|bottom_right, offset, max_width (wraps), opacity (fade), \
shadow, z}, UiPanel {anchor, offset, size ([0,0] fills), color, corner_radius, border_width, border_color, \
opacity, z}, UiImage {texture, anchor, offset, size, tint, corner_radius, opacity, z}. Several languages: words go in assets/lang/<tag>.json \
({\"menu\":{\"play\":\"Play\"},\"keys\":\"{count, plural, one {# key} other {# keys}}\"}), UiTranslate {key:menu.play, values:{count:3}} beside a UiText shows them, one \
Language {current:tag (empty = the player's device), source:en, fonts:{ja:[path.ttf]}} picks, a button with action language:fr switches; then call lang_check. 2D games: a camera at \
{Transform:{translation:[0,0,100]}, Camera:{ortho_height:720}} makes one world unit one pixel at 720p, x right and y up from the camera, \
which scrolls by moving and zooms by a smaller ortho_height; Sprite {texture (PNG path; empty = a plain rectangle), rect:[x,y,w,h] \
(texels of a sheet or tileset; default the whole picture), size (world units; [0,0] = a unit per texel), pivot ([0.5,0.5] middle, [0.5,0] feet), \
flip:[x,y], tint, layer (higher on top), visible, smooth} draws a picture at its Transform (rotation z turns it, scale stretches it) in exact \
colours over the 3D scene and under the UI, and takes taps (tap events carry sprite:true and where on the picture); \
SpriteAnimation {frames:[[x,y,w,h],..], fps, looping, playing} plays a sheet's frames (sprite_animation_end when a one-shot stops). \
2D physics: RigidBody {flat:true} keeps a body in the XY plane (turning only about z); give sprite bodies an explicit Collider \
{shape:{type:box, half_extents:[w/2,h/2,16]}} (auto fits meshes, not sprites) and set PhysicsSettings {gravity:[0,-1500,0]} or so at a unit per pixel. \
Outdoors: Terrain {size:[x,z], hills:[{height, breadth, rough, ridged}], erosion 0..1, strokes:[{tool:raise|flatten|smooth|roughen|paint, at:[x,z], to, radius, height}], \
paint:[{color or texture, slope_deg, height, patches}]} (ground that draws and paints itself, no mesh needed; add Collider {} to stand on it), \
Spline {points:[[x,y,z],..], closed, straight} (a path), Road {width, shoulder, level, lines:{}, color or texture} on a Spline's entity (laid over the ground and cut into it), \
Scatter {area:[x,z], count, spacing, slope_deg, height, on_paint:[places in the terrain's paint] (flowers only where the meadow is), near:[{scatter, metres:[from,to]}] (by or away from another scatter's things), clumps, off_road, keep_out, along (a spline), every, reach} on an entity with a MeshRenderer (sets that mesh out all over the ground: woods, stones, lamps along a road; add Collider {} to make them solid), \
FollowSpline {spline, speed, mode:loop|pingpong|once, beside} (carts, trains, camera moves). \
Light close up: Environment {near_light:{}} (corners darken, colours bounce from one surface to the next, small things cast shadows where they stand). \
Bounced light with nothing baked, that follows whatever moves: Environment {live_light:{reach 16, spacing 2, intensity, center}} (metres from the camera; put 1 for small rooms, 4 for phones and open ground; no LightProbes needed), \
Rays as the game runs, where the GPU traces them (elsewhere nothing changes): Environment {ray_tracing:{bounce 0..1 (a red wall reddens the floor, glowing things light a room, closed rooms are dark), \
lamps true (every lamp casts shadows, not only 24; soft ones from a rect light), reflections 0..1 (mirrors show what is off the picture too; with screen_reflections, figures as well), shadows, ao, resolution 0.25..1 (1 for sharp lamp shadows), \
fields:without_rays|always (shadows and ao on any GPU, by distance fields)}}, \
Light {width_deg:0.5 to 5} on the sun (shadows soften the further they fall), \
Decal {size:[x,z], depth, material, shape:rect|round, soft 0..1, on (an entity's name), order} (a stain, crack, poster or road mark thrown along its -Y onto what it touches; turn it 90 degrees about X for a wall that faces +Z). \
Fog that light shines in (shafts of sun, cones of spots, the glow round lamps): Environment {lit_fog:{density, color, base, falloff, ambient, patches, drift, reach}} everywhere, \
FogVolume {size:[x,y,z], shape:box|round, density (below 0 clears fog), soft, color, glow} in one place. Up to 1024 point, spot and rect lights shine at once (24 may cast shadows): light a street lamp by lamp. Trim {strips:[[from,to] down the picture], size:[metres the picture covers]} on a MeshRenderer lays a trim sheet: each flat face takes the strip of its width along its long side (beams, frames, steps from plain cubes). Displace {map, height, level, tiles, detail, round} on a MeshRenderer moves its surface by a height map for real (cobbles, rock, thatch seen near by), and round 1 rounds off a mesh of few triangles. DrawDistance {from, to, fade} (metres from the camera; also for all under it and for each thing of a Scatter; give a detailed, a plain and a far version each its own range and they melt into each other; impostor_bake {entity} makes the far one of a tree, a wood or a whole house: pictures of it on cards; grid 8 where the camera looks down on it, and below true for what flies), picture_cut {from} for a texture past 8192 pixels a side (its .mosaic file goes in Material.texture), Billboard {upright} (its mesh turns its +Z to the camera; stand a plane up with rotation [90,0,0]). LevelInstance {level (a file), near (metres; 0 always there)} brings a file of entities into the world at its Transform and takes it out again; \
level_save turns entities into such a file, level_partition cuts a wide world into squares that come and go around the camera (ground: true cuts a land of many kilometres at full detail, layers: [tags] makes parts a Layers {active:[names]} turns on and off; for large levels LevelInstance.a_tick 20..100 and Environment.model_memory_mb). \
layout_make lays out a village, camp or orchard by rules: houses along a road, a fence round each, trees behind. \
Input a game reads: Input.held has key_a..key_z, key_0..key_9, key_space, key_enter, key_escape, key_up/down/left/right, key_shift... \
and mouse_right, mouse_middle; the left button and touches are Input.pointers. Players change their controls with \
Controls {actions:[{name, label, bind:[key_f, pad_b], group}]} ({} = moving, jump, interact, run; read actions as Input.held names, axis halves as move_x-; add LocalSave {} beside it to keep changes), \
ControlsMenu {} on a UiPanel (the whole settings screen) and ControlLabel {action, text:'Press {} to open'} on a UiText (prompts). Gameplay components (no code needed): RigidBody {kind:dynamic|fixed|kinematic}, \
Collider {shape:auto|box|sphere|capsule|cylinder|mesh_from_renderer, sensor}, Velocity, \
Cloth {size:[across, down], pinned:none|top|corners|left|all_corners, weight, stiff, wind} (a flag, a curtain, a cape on a Parent; needs no mesh), SoftBody {mass, softness} (jelly, cushions; in place of a RigidBody), \
Vehicle {player or throttle, turn, brake, or along (a Road) and pace; wheels:[{at, radius, steers, shown}], top_speed, grip} (on a dynamic RigidBody with a mass; its front is -z), \
Smoke {size, fire:0..2, color, thickness, rise, swirl, cools, fades, wind, sources:[{at, radius, smoke, heat, push, flicker}], on} (gas that rises, curls and parts round colliders: a camp fire is {\"fire\":1} beside a flickering Light, steam is white and fades fast; a few at a time), \
Liquid {size, fill, detail, pours:[{at, radius, push}], walls, thick:0 water..1 honey} (drops that pour, splash and settle in a box, drawn with the entity's MeshRenderer material, for water clear glass that bends 1.33; a lake is a WaterBody), \
Breakable {strength, pieces, inside} (goes to pieces when hit), Impact {above, particles, sound, shake, hold} (what a hit looks and sounds like; emits impact events), \
NavAgent {target (an entity) or goal:[x,y,z], speed} (finds its way round walls and others, nothing to bake; through:\"air\" flies, \"water\" swims; look with ai_map {from, to}), NavArea {size, cost, blocked}, NavLink {to}, \
Senses {notices:[player], sight, fov_deg, hearing} (sees and hears; emits spotted, lost, heard), \
Brain {tree:{selector:[{sequence:[sees, {move_to:{within:1.2, speed:4.5}}]}, {patrol:{points:[[x,y,z],..]}}]}} (a behavior tree: enemies that patrol, chase, search and strike; world_schema lists the nodes), \
PhysicsSettings, Trigger (emits enter/exit events), CharacterController (WASD/move_x,move_y + jump), \
FollowCamera {target, distance, height, look_ahead (seconds), dead_zone:[across,up] (m)}, Tween {translation, rotation, scale, seconds, ease, event}, Squash {amount, kick} (squash and stretch; on the drawn child of the body that moves), Spin, Bob, Follow, LookAt, Waypoints, Timer, Lifetime, \
AudioSource {asset or synth (a sound made from numbers: {wave, hz, to_hz, seconds, noise, lowpass, notes:[semitones], ..}, no file needed), volume, looping, spatial, \
play_on_event, bus, occlusion (0..1, walls muffle it), doppler (0..1), ambisonic (a WAV recorded from every side)}, AudioListener {headphones}, AudioSpace {size, seconds, damping, wet, impulse} (a room that echoes while the listener is in it), \
AudioMix {volume, buses:{music:{volume, duck_for:voice}}}, MusicScore {layers:[{asset, from, to}], intensity} (layers in step; set intensity as the game goes), \
Ambience {sounds or synths, every, distance} (birds, drips scattered around), Footsteps {stride, surfaces:{wood:[files]}} (steps sound by themselves and emit footstep events; Underfoot {surface} on the ground names it), CameraShake {trauma} (on the camera; patch trauma to 0.3 a knock, 0.6 a hit, and it dies away), HitStop {seconds} (holds the world still an instant when a blow lands: 0.05 to 0.1), \
Animator {clip, blend_to, blend_time, mix, mix_weight, clips (another .glb whose clips it plays, any humanoid skeleton)} (walk and run blend by ground speed on their own), \
AnimationStates {state, states:{name:{clip, then}}, transitions:[{from, to, when:[{param, above, below}], event, after}]} (a graph that picks the clips; speed, grounded and rising are filled in), \
AnimationLayers {layers:[{clip, bones:[spine], additive, weight}]} (clips over the one playing), BlendSpace {clips:[{clip, at:[x,y]}], at}, MotionMatch {clips, go:[x,y,z], lead} (picks the best-fitting moment of recorded clips by how the entity moves; wants many clips), BoneControls {controls:[{bone, turn_deg, move, aim:{target|point, axis|along, max_deg}, follow, share, weight}]} (single bones worked by hand), RootMotion {warp:{point, by}} (the clip moves the entity), \
FootPlant {} (feet find uneven ground), Reach {limbs:{hand_r:{target or point}}, lean, crouch} (crouch 1: the knees help too), BoneSprings {chains:[{from}]} (tails, braids), Worn {} on a skinned mesh hung from a figure (clothes, forge_strands hair: moves with its bones), Ragdoll {limp, push, push_at, hold} (hold 0.5 to 0.9: it takes blows and stays up), HeadLook {target or point, weight, max_yaw_deg} (turns a character's head and neck to look at something; LookAt turns the whole entity), Expression {weights:{smile|wonder|sorrow|blink|speak_a|speak_o|look_down: 0..1}, talking} (forged faces; written to MorphWeights, blend shape weights the renderer applies); sim_step returns the events they emit. Assets: forge_* tools model \
meshes, textures, characters and animations into assets/forge/*.glb; forge_model and forge_humanoid return a lookdev \
sheet (turntable views, silhouette, channel strips) and exact measures, and forge_preview shows any .glb the same way. \
Fine surface form goes in sdf `detail` nodes and material `layers`/`preset`s (baked into maps); reusable parts are forge_def / \
{use}; forge_fit fits chosen numbers to the silhouette in the user's own reference image. Any other component name is stored \
as free-form JSON game data (world_schema lists them). Cameras and lights point along their -Z \
axis. Y is up, meters. \
Many agents can work at once: each takes its own branch (world_branch), applies ops there \
(world_apply_ops {branch}), checks it (view_capture {branch}), then world_merge; conflicts come \
back as ops to redo. Running the game: sim_reset/sim_step run it headless (deterministic, much \
faster than real time); view_capture {session:'play'} shows it; view_trace shows how the light would really fall, beside the game's own picture; view_record shows motion as one \
contact sheet. Testing: playtest_run runs scripted input with assertions from a fresh session and \
returns pass/fail with actual values; view_compare checks a capture against a golden image in \
tests/golden/. Game logic in Rust lives in the project's game/ crate: edit it, then code_reload \
(compiles and hot-swaps in about a second, keeping worlds and sessions; compiler errors come back \
as file/line/message). perf_stats and logs_tail help when something is slow or failing; on a dev \
build, perf_stats frames gives the device's frame rate and GPU time by render stage. \
Agent hooks: `velay agent-hook` (it shows the person's studio that you are working) is set up per project, in \
the agent settings of the repository that holds the Velay project (Claude Code: .claude/settings.local.json, \
written by `velay agent-hook --install` run in the project). Never add it to user-wide or global agent \
settings, in any agent: there it runs in every repository the person opens, including ones that have nothing \
to do with Velay. If you find it in global settings, tell the person and offer to move it into the project.";

/// Tool results longer than this are cut, with a note on how to narrow the request.
const MAX_TEXT: usize = 60_000;

/// MCP tool names can't contain dots: `world.apply_ops` becomes `world_apply_ops`.
fn tool_name(method: &str) -> String {
    method.replacen('.', "_", 1)
}

fn method_name(tool: &str) -> String {
    tool.replacen('_', ".", 1)
}

fn tools(backend: &mut dyn Backend) -> Result<Value, Value> {
    let defs =
        backend.call("engine.tools", json!({})).map_err(|e| json!({"code": -32603, "message": format!("{e:#}")}))?;
    let tools: Vec<Value> = defs
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|t| {
            json!({
                "name": tool_name(t["name"].as_str().unwrap_or_default()),
                "description": t["description"],
                "inputSchema": t["inputSchema"],
            })
        })
        .collect();
    Ok(json!({"tools": tools}))
}

/// Handles one JSON-RPC message; returns the reply, or `None` for notifications.
pub fn handle(backend: &mut dyn Backend, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or(json!({}));
    let id = id?; // notifications get no reply
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params.get("protocolVersion").cloned().unwrap_or(json!("2025-06-18")),
            "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": "velay", "version": env!("CARGO_PKG_VERSION")},
            "instructions": INSTRUCTIONS,
        })),
        "ping" => Ok(json!({})),
        "tools/list" => tools(backend),
        "tools/call" => Ok(call_tool(backend, &params)),
        _ => Err(json!({"code": -32601, "message": format!("method not found: {method}")})),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e}),
    })
}

/// Cuts text that would flood the agent's context, keeping the start.
fn compact(mut text: String) -> String {
    if text.len() > MAX_TEXT {
        let mut end = MAX_TEXT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let total = text.len();
        text.truncate(end);
        text.push_str(&format!(
            "… [cut: {total} chars; narrow the request, e.g. world_query with limit, components or names_only]"
        ));
    }
    text
}

fn call_tool(backend: &mut dyn Backend, params: &Value) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    match backend.call(&method_name(name), args) {
        Ok(mut v) => {
            let mut content = Vec::new();
            if let Some(images) = v.get_mut("images").and_then(Value::as_array_mut) {
                for img in images.iter_mut() {
                    if let Some(Value::String(b64)) = img.as_object_mut().and_then(|o| o.remove("png_base64")) {
                        content.push(json!({"type": "image", "data": b64, "mimeType": "image/png"}));
                    }
                }
            }
            content.insert(0, json!({"type": "text", "text": compact(serde_json::to_string(&v).unwrap_or_default())}));
            json!({"content": content})
        }
        Err(e) => {
            let mut text = format!("{e:#}");
            if text.contains("unknown method") {
                text.push_str(&format!(" (tool {name:?})"));
            }
            json!({"isError": true, "content": [{"type": "text", "text": text}]})
        }
    }
}

/// Runs the MCP server on stdin/stdout until stdin closes.
pub fn run_stdio(backend: &mut dyn Backend) -> Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => handle(backend, &msg),
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = reply {
            writeln!(stdout, "{}", serde_json::to_string(&r)?)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake;
    impl Backend for Fake {
        fn call(&mut self, method: &str, _params: Value) -> Result<Value> {
            match method {
                "engine.tools" => {
                    Ok(json!([{"name": "world.apply_ops", "description": "d", "inputSchema": {"type": "object"}}]))
                }
                "view.capture" => Ok(json!({"images": [{"png_base64": "AAAA", "render_ms": 1.0}], "width": 4})),
                "world.query" => Ok(json!({"big": "x".repeat(MAX_TEXT * 2)})),
                _ => anyhow::bail!("unknown method {method:?}"),
            }
        }
    }

    fn call(name: &str) -> Value {
        handle(
            &mut Fake,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}}}),
        )
        .unwrap()["result"]
            .clone()
    }

    #[test]
    fn tools_list_uses_underscored_names() {
        let r = handle(&mut Fake, &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).unwrap();
        assert_eq!(r["result"]["tools"][0]["name"], "world_apply_ops");
    }

    #[test]
    fn images_become_image_content_and_text_stays_compact() {
        let r = call("view_capture");
        assert_eq!(r["content"][1]["type"], "image");
        assert!(!r["content"][0]["text"].as_str().unwrap().contains("AAAA"));
        let big = call("world_query");
        assert!(big["content"][0]["text"].as_str().unwrap().len() < MAX_TEXT + 200);
        let err = call("nope_tool");
        assert_eq!(err["isError"], true);
    }
}
