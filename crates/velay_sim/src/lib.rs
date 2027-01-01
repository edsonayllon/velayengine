//! Velay's simulation library: physics, character movement, cameras, behaviours, events and
//! audio, all driven by data-only components that agents attach through ops.
//!
//! A game opts in with two calls: [`setup`] in `Game::setup` and [`add_systems`] in
//! `Game::schedule` (the stock `velay` binary's `standard_game` does both).
//!
//! | Component | Purpose |
//! |---|---|
//! | [`RigidBody`] | physics body: dynamic, fixed or kinematic |
//! | [`Collider`] | collision shape and surface (auto-fits the mesh by default) |
//! | [`Velocity`] | linear/angular velocity, written for dynamic bodies, settable |
//! | [`PhysicsSettings`] | gravity, solver iterations, pause |
//! | [`Vehicle`] | cars and carts: wheels that spring, grip and steer |
//! | `Cloth` (in `velay_core`), [`SoftBody`] | flags, capes, curtains / jelly, cushions, tyres |
//! | `Smoke`, `Liquid` (in `velay_core`) | gas that rises, curls and burns / water that pours and splashes |
//! | [`Breakable`], [`Impact`] | goes to pieces when hit / sparks, sound and shake where it is hit |
//! | [`Trigger`] | sensor that emits enter/exit events |
//! | [`CharacterController`] | input-driven walk/run/jump with slopes and steps |
//! | [`CharacterState`] | grounded flag and velocity, written by the controller |
//! | [`Controls`], [`ControlLabel`], [`ControlsMenu`] | the player's own keys and buttons for each action |
//! | [`FollowCamera`] | third-person orbit camera with wall collision |
//! | [`Spin`], [`Bob`], [`Waypoints`] | transform animation (spinning, floating, patrols) |
//! | [`Tween`], [`Squash`] | eased moves / squash and stretch |
//! | [`Follow`], [`LookAt`] | track another entity's position / face it |
//! | [`Timer`], [`Lifetime`] | timed events / timed despawn |
//! | `Sprite` (in `velay_core`), [`SpriteAnimation`] | 2D pictures in the world, and their frame animation |
//! | `ParticleEmitter` (in `velay_core`) | soft particles: dust, smoke, sparks; [`particles`] runs each one's clock |
//! | [`AudioSource`], [`AudioListener`] | sound (windowed play only) |
//! | [`PlayerSlot`] | which player an entity belongs to, in a game for several |
//!
//! Pointers (touch, mouse, Pencil, XR aim) pick the world and drive `UiButton` and `UiScroll`;
//! see [`pointer`] and [`pick`].
//!
//! Everything is deterministic: systems run on the fixed `Time::dt`, visit entities in id order,
//! and rapier is built with `enhanced-determinism`.

pub mod audio;
pub mod behaviours;
pub mod breaks;
pub mod camera;
pub mod character;
pub mod controls;
pub mod debug;
pub mod events;
mod feel;
pub mod levels;
mod liquid;
pub mod particles;
pub mod path;
pub mod physics;
pub mod pick;
pub mod players;
pub mod pointer;
mod sky;
mod smoke;
pub mod soft;
pub mod steps;
pub mod store;
mod util;
pub mod vehicle;
pub mod weather;

pub use audio::{
    Ambience, AudioBus, AudioEnabled, AudioListener, AudioMix, AudioSource, AudioSpace, MusicLayer, MusicScore, Synth,
    Wave, allow_audio, audio_output, enable_audio_output, pause_audio,
};
pub use behaviours::{
    Bob, Ease, Follow, Lifetime, LookAt, PathMode, Spin, SpriteAnimation, Timer, Tween, TweenStart, Waypoints,
};
pub use breaks::{Breakable, Impact};
pub use camera::FollowCamera;
pub use character::{CharacterController, CharacterState, MOVE_WORLD_X, MOVE_WORLD_Z};
pub use controls::{ControlAction, ControlDevice, ControlLabel, Controls, ControlsMenu};
pub use debug::debug_report;
pub use events::{Event, Events, drain_events, emit, emit_next};
pub use feel::Squash;
pub use levels::{Arriving, FromLevel, Layers, LevelInstance, bring_in_levels};
pub use path::FollowSpline;
pub use physics::{
    BodyKind, Collider, ColliderShape, PhysicsSettings, PhysicsState, RigidBody, Trigger, Velocity, touch_push,
    touch_ray,
};
pub use pick::{
    Hit, PanelHit, Ray, camera_ray, pick_screen, raycast, raycast_panels, screen_ray, screen_ray_ortho, sprite_at,
};
pub use players::{PlayerInputs, PlayerSlot, camera_yaw, player_input};
pub use pointer::{FocusRequest, PointerTarget, Pointers, request_focus, ui_layout};
pub use rapier3d;
pub use soft::{SoftBody, SoftState};
pub use steps::{Footsteps, Underfoot};
pub use vehicle::{Vehicle, Wheel};

use velay_core::{Schedule, World};

/// Registers every sim component and inserts the sim's resources. Safe to call more than once.
pub fn setup(world: &mut World) {
    velay_assets::read_heights_for_terrains();
    players::setup(world);
    world.register::<RigidBody>();
    world.register::<Collider>();
    world.register::<Velocity>();
    world.register::<PhysicsSettings>();
    world.register::<Trigger>();
    world.register::<SoftBody>();
    world.register::<SoftState>();
    world.register::<Vehicle>();
    world.register::<Breakable>();
    world.register::<Impact>();
    world.register::<CharacterController>();
    world.register::<CharacterState>();
    world.register::<Controls>();
    world.register::<ControlLabel>();
    world.register::<ControlsMenu>();
    world.register::<controls::ControlsRow>();
    world.register::<FollowCamera>();
    world.register::<Spin>();
    world.register::<Tween>();
    world.register::<Squash>();
    world.register::<Bob>();
    world.register::<Follow>();
    world.register::<LookAt>();
    world.register::<Lifetime>();
    world.register::<SpriteAnimation>();
    world.register::<Timer>();
    world.register::<Waypoints>();
    world.register::<FollowSpline>();
    world.register::<LevelInstance>();
    world.register::<levels::Layers>();
    world.register::<levels::Arriving>();
    world.register::<FromLevel>();
    world.register::<AudioSource>();
    world.register::<AudioListener>();
    world.register::<AudioSpace>();
    world.register::<AudioMix>();
    world.register::<MusicScore>();
    world.register::<Ambience>();
    world.register::<Footsteps>();
    world.register::<Underfoot>();
    world.resource_or_default::<Events>();
    if world.resource::<AudioEnabled>().is_none()
        && let Some(a) = audio::process_audio()
    {
        world.insert_resource(a);
    }
}

/// Adds the sim systems in tick order:
///
/// `controls.map` runs ahead of them all and puts the player's own bindings into `Input`;
/// `controls.restore`, last of all, puts the device's input back. `controls.rebind`,
/// `controls.menus` and `controls.labels` (the settings screen) follow `ui.text_fields`.
///
/// 1. `events.prune` — drop old events (then `sim.hit_stop` counts down each `HitStop`; while one
///    holds, 3 to 9 stand still)
/// 2. `sim.levels` brings each `LevelInstance` in and out, then `ui.pointers` — taps, picks, buttons, focus and scrolling from `Input::pointers`
///    (then `store.test` answers the test store's purchase requests)
/// 3. `sim.timers` — `Timer` events, `Lifetime` despawns
///    (then `sim.particles` advances each `ParticleEmitter`'s clock and `sim.sprites` shows
///    each `SpriteAnimation`'s frame; `sim.wind` and `sim.water` run the wind's and the water's clocks, `sim.weather` the
///    `Weather` and `sim.sky` the day, `TimeOfDay`)
/// 4. `sim.animate` — `Spin`, `Bob`, `Waypoints` move transforms (kinematic bodies follow), and
///    `sim.paths`, `FollowSpline`
/// 5. `physics.sync` — create/update/remove rapier bodies from components
///    (then `physics.soft` does the same for `Cloth` and `SoftBody`)
/// 6. `physics.characters` — `CharacterController` movement from `Input`
///    (then `physics.vehicles` drives each `Vehicle`)
/// 7. `physics.step` — rapier step, write-back, trigger events (then `physics.soft_write` the soft things and
///    `sim.impacts` breaks each `Breakable` and shows each `Impact`; `sim.smoke` and `sim.liquid` move each `Smoke`
///    and `Liquid` round where things are now)
/// 8. `sim.follow` — `Follow`, `LookAt` track where things ended up
///    (then `sim.squash` springs each `Squash` and `sim.footsteps` counts strides,
///    `sim.treads` keeps the track of each `Treads`, and `sim.trails` of each `Trail`)
/// 9. `sim.cameras` — `FollowCamera`, then `sim.shake` — `CameraShake`
/// 10. `audio` — start and position sounds (no-op headless); runs after the game's own systems
pub fn add_systems(schedule: &mut Schedule) {
    schedule
        .add("controls.map", controls::map_controls)
        .add("events.prune", events::prune_events)
        .add("sim.hit_stop", feel::hit_stop)
        .add("sim.levels", feel::unless_held(levels::levels))
        .add("ui.pointers", pointer::ui_pointers)
        .add("ui.text_fields", pointer::ui_text_fields)
        .add("controls.rebind", controls::rebind_clicks)
        .add("controls.menus", controls::controls_menus)
        .add("controls.labels", controls::control_labels)
        .add("store.test", store::test_store)
        .add("auth.test", store::test_auth)
        .add("sim.timers", feel::unless_held(behaviours::timers))
        .add("sim.particles", feel::unless_held(particles::particles))
        .add("sim.wind", feel::unless_held(feel::wind))
        .add("sim.water", feel::unless_held(feel::water))
        .add("sim.weather", feel::unless_held(weather::weather))
        .add("sim.sky", feel::unless_held(sky::time_of_day))
        .add("sim.sprites", feel::unless_held(behaviours::sprite_animations))
        .add("sim.animate", feel::unless_held(behaviours::animate))
        .add("sim.paths", feel::unless_held(path::follow_splines))
        .add("physics.sync", feel::unless_held(physics::physics_sync))
        .add("physics.soft", feel::unless_held(soft::soft_sync))
        .add("physics.characters", character::character_move)
        .add("physics.vehicles", feel::unless_held(vehicle::vehicles))
        .add("physics.step", feel::unless_held(physics::physics_step))
        .add("physics.soft_write", feel::unless_held(soft::soft_write))
        .add("sim.impacts", feel::unless_held(breaks::impacts))
        .add("sim.smoke", feel::unless_held(smoke::smoke))
        .add("sim.liquid", feel::unless_held(liquid::liquid))
        .add("sim.follow", feel::unless_held(behaviours::follow))
        .add("sim.squash", feel::unless_held(feel::squash))
        .add("sim.footsteps", feel::unless_held(steps::footsteps))
        .add("sim.treads", feel::unless_held(steps::treads))
        .add("sim.cameras", feel::unless_held(camera::follow_cameras))
        .add("sim.shake", feel::camera_shake)
        // Last of all, after whatever the game adds: a sound asked for by an event this tick
        // starts this tick. Run earlier, it would hear the event a tick late, and never at all
        // where events are taken between ticks (a session stepped one tick at a time, as the
        // studio plays a game).
        // (Where the game's own systems have left it.)
        .add_last("sim.trails", feel::unless_held(particles::trails))
        .add_last("audio", audio::audio)
        .add_last("controls.restore", controls::restore_input);
}

/// A schedule with only the sim systems, for `Game::schedule`.
pub fn schedule() -> Schedule {
    let mut s = Schedule::new();
    add_systems(&mut s);
    s
}
