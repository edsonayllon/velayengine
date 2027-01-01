//! Player-style movement with rapier's kinematic character controller, driven by the `Input`
//! resource: `move_x`/`move_y` axes (camera-relative by default), `move_world_x`/`move_world_z`
//! axes (world space, for scripts), `jump` and `run` actions.

use crate::physics::with_state;
use crate::util::{active_camera, gv, rpose, rv, set_world_tr, smooth_factor, sorted, world_pose};
use glam::{Quat, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::prelude::QueryFilter;
use serde::{Deserialize, Serialize};
use velay_core::{Component, Input, Parent, Time, Transform, World};

/// Walks, runs and jumps this entity from player input, colliding with the world: slides along
/// walls, climbs steps up to `step_height` and slopes up to `max_slope_deg`, and snaps to the
/// ground going down stairs. Uses the entity's `Collider` (default: a capsule 0.3 m radius, 1.8 m
/// tall, standing on the entity's origin, so the origin is at the feet). Pushes dynamic bodies; triggers see it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct CharacterController {
    /// Walking speed in m/s.
    pub speed: f32,
    /// Speed while the `run` action is held, in m/s.
    pub run_speed: f32,
    /// Upward speed at the start of a jump, in m/s (7 ≈ a 1.2 m jump with the default gravity).
    pub jump_speed: f32,
    /// How long after walking off an edge a jump still counts, in seconds: people press a moment
    /// late and see themselves still on the ledge. 0 turns it off.
    pub coyote_time: f32,
    /// How long before landing a jump may be pressed and still happen on touching down, in
    /// seconds. 0 turns it off.
    pub jump_buffer: f32,
    /// Downward acceleration in m/s² (characters usually fall harder than real gravity).
    pub gravity: f32,
    /// Steepest slope the character can walk up, in degrees.
    pub max_slope_deg: f32,
    /// Tallest step (stair, curb) climbed automatically, in meters.
    pub step_height: f32,
    /// Move relative to the active camera's yaw (W walks away from the camera). Otherwise
    /// `move_y` is world -Z and `move_x` is world +X.
    pub camera_relative: bool,
    /// Turn to face the direction of movement.
    pub face_movement: bool,
    /// How quickly the character turns toward its movement (higher = snappier, 0 = instantly).
    pub turn_smoothing: f32,
    /// Ignore input (cutscenes, dialogue). Gravity still applies.
    pub disabled: bool,
    /// Mass in kg used when walking into dynamic bodies to push them (0 = don't push), and how hard it
    /// hits a `Breakable` or `Impact` it runs into.
    pub push_mass: f32,
    /// A velocity the world lays on the character, in m/s, added to its own walking: wind, a
    /// current, a conveyor, a blast. It collides like any other movement, applies while `disabled`
    /// too, and never turns the character to face it. The game sets it (each tick if it changes)
    /// and zeroes it when the push ends.
    pub external_velocity: [f32; 3],
}
impl Component for CharacterController {
    const NAME: &'static str = "CharacterController";
}

impl Default for CharacterController {
    fn default() -> Self {
        CharacterController {
            speed: 4.0,
            run_speed: 7.0,
            jump_speed: 7.0,
            coyote_time: 0.1,
            jump_buffer: 0.12,
            gravity: 20.0,
            max_slope_deg: 45.0,
            step_height: 0.35,
            camera_relative: true,
            face_movement: true,
            turn_smoothing: 12.0,
            disabled: false,
            push_mass: 80.0,
            external_velocity: [0.0; 3],
        }
    }
}

/// What the character controller computed last tick. Written by the sim; read it to check
/// whether the character is on the ground or how fast it is moving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
pub struct CharacterState {
    pub grounded: bool,
    /// Actual velocity in m/s after collisions.
    pub velocity: [f32; 3],
    /// Vertical speed carried between ticks (jumping and falling).
    pub vertical_speed: f32,
    /// Whether `jump` was held last tick, so holding it doesn't bunny-hop.
    pub jump_held: bool,
    /// Seconds left in which a jump still counts though the ground is gone (`coyote_time`).
    pub coyote: f32,
    /// Seconds left in which a jump already pressed still waits for the ground (`jump_buffer`).
    pub jump_wait: f32,
    /// A velocity laid on the character for its next move only, in m/s: what its clip travels
    /// (`RootMotion`). It collides as walking does. Upward, it lifts the character off the ground and
    /// holds it against gravity for as long as it is given.
    #[serde(skip_serializing_if = "is_still")]
    pub carried: [f32; 3],
}

fn is_still(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

impl Component for CharacterState {
    const NAME: &'static str = "CharacterState";
}

/// The yaw-only rotation of the active camera, or identity when there is none.
pub fn camera_yaw(world: &World) -> Quat {
    let Some(cam) = active_camera(world) else { return Quat::IDENTITY };
    let transforms = world.view::<Transform>();
    let parents = world.view::<Parent>();
    let f = world_pose(&transforms, &parents, cam).rotation * Vec3::NEG_Z;
    let flat = Vec3::new(f.x, 0.0, f.z);
    if flat.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let flat = flat.normalize();
    Quat::from_rotation_y(velay_core::exact::atan2(-flat.x, -flat.z))
}

/// Input axis that walks characters along world +X (-1..1), whatever the camera does. With
/// [`MOVE_WORLD_Z`] it steers in world space: scripts and playtests need no camera maths. When
/// either is non-zero, `move_x`/`move_y` are ignored.
pub const MOVE_WORLD_X: &str = "move_world_x";
/// Input axis that walks characters along world +Z (-1..1). See [`MOVE_WORLD_X`].
pub const MOVE_WORLD_Z: &str = "move_world_z";

/// The gap the controller keeps between the character and everything else, in meters.
const SKIN: f32 = 0.02;
/// How far below its feet a grounded character looks for ground to stick to (stairs down, slopes).
const SNAP: f32 = 0.3;
/// How far above the character the ground probe starts (clear of the skin).
const PROBE_LIFT: f32 = 0.1;
/// The most the ground probe lifts a character that has sunk into its skin; deeper overlaps are
/// left to the controller's depenetration.
const MAX_LIFT: f32 = 0.05;

/// Walkable ground straight under the centre of a character shape at `pose`, by ray: the vertical
/// correction that puts the shape exactly [`SKIN`] above it (positive = sunk into the skin,
/// negative = the ground is below) and the ground normal.
///
/// Rays against boxes, meshes and heightfields are exact. Shape casts that start inside the skin
/// (as rapier's own `snap_to_ground` and every grounded move do) are not: against a large box
/// they report time-0 hits with noisy normals or miss outright, which let characters sink into
/// the skin a little at a time until they stuck. The base is treated
/// as round (capsule, ball) or flat (anything else), and the ground under its centre as a plane.
pub(crate) fn ground_ray(
    qp: &rapier3d::pipeline::QueryPipeline,
    shape: &dyn rapier3d::geometry::Shape,
    pose: &rapier3d::math::Pose,
) -> Option<(f32, Vec3)> {
    let aabb = shape.compute_aabb(pose);
    let r = match (shape.as_capsule(), shape.as_ball()) {
        (Some(c), _) => c.radius,
        (_, Some(b)) => b.radius,
        _ => 0.0,
    };
    let (lo, hi) = (gv(aabb.mins), gv(aabb.maxs));
    let origin = Vec3::new((lo.x + hi.x) * 0.5, lo.y + r + PROBE_LIFT, (lo.z + hi.z) * 0.5);
    let ray = rapier3d::prelude::Ray::new(rv(origin), rv(Vec3::NEG_Y));
    let (_, hit) = qp.cast_ray_and_get_normal(&ray, r + PROBE_LIFT + SNAP + SKIN, true)?;
    let n = gv(hit.normal);
    if hit.time_of_impact <= 0.0 || n.y <= 1e-3 {
        return None; // the ray starts inside something, or grazes a wall
    }
    let ground = origin.y - hit.time_of_impact;
    // A sphere of radius r + skin resting on a plane with normal n has its centre (r + skin) / n.y
    // above the plane point straight below it.
    let want_bottom = ground + (r + SKIN) / n.y - r;
    Some((want_bottom - lo.y, n))
}

/// How far a character shape at `pose` can drop (at most `reach`) before it rests one skin above
/// something it can stand on, by a shape cast that starts [`PROBE_LIFT`] up, clear of the skin.
/// Unlike [`ground_ray`] it sees edges and corners off-centre (a capsule half over a stair).
fn ground_cast(
    qp: &rapier3d::pipeline::QueryPipeline,
    shape: &dyn rapier3d::geometry::Shape,
    pose: &rapier3d::math::Pose,
    reach: f32,
) -> Option<f32> {
    let lifted = rapier3d::math::Pose::from_translation(rv(Vec3::Y * PROBE_LIFT)) * *pose;
    let opts = rapier3d::parry::query::ShapeCastOptions {
        target_distance: SKIN,
        stop_at_penetration: false,
        max_time_of_impact: PROBE_LIFT + reach,
        compute_impact_geometry_on_penetration: true,
    };
    let (_, hit) = qp.cast_shape(&lifted, rv(Vec3::NEG_Y), shape, opts)?;
    if hit.status != rapier3d::parry::query::ShapeCastStatus::Converged || hit.normal1.y <= 1e-3 {
        return None;
    }
    Some((hit.time_of_impact - PROBE_LIFT).max(0.0))
}

/// The vertical correction that keeps a character on the ground: lifts it out of the skin when it
/// has sunk (`ground_ray`), and, when `snap`, drops it onto ground up to [`SNAP`] below (stairs
/// down, slopes, edges). `None` = no ground to stick to.
fn ground_snap(
    qp: &rapier3d::pipeline::QueryPipeline,
    shape: &dyn rapier3d::geometry::Shape,
    pose: &rapier3d::math::Pose,
    walkable: f32,
    snap: bool,
) -> Option<f32> {
    let ray = ground_ray(qp, shape, pose).filter(|(dy, n)| n.y >= walkable && *dy >= -SNAP);
    match ray {
        Some((dy, _)) if dy > 0.0 => (dy <= MAX_LIFT).then_some(dy),
        _ if !snap => None,
        Some((dy, _)) => {
            // Ground below the centre; an edge or corner may hold the shape up sooner.
            Some(-ground_cast(qp, shape, pose, -dy).map_or(-dy, |d| d.min(-dy)))
        }
        None => ground_cast(qp, shape, pose, SNAP).map(|d| -d),
    }
}

/// Carried upward faster than this (m/s) a character leaves the ground; slower is the ground itself
/// rising under a walk.
const LIFTS: f32 = 0.05;

/// While the world is held still ([`velay_core::HitStop`]) nothing moves, but a jump pressed then is
/// kept for when it goes on.
fn remember_jumps(world: &mut World) {
    let shared = world.resource::<Input>().cloned().unwrap_or_default();
    let ccs = world.view::<CharacterController>();
    let mut states = world.view_mut::<CharacterState>();
    for e in sorted(&ccs) {
        let cc = ccs.get(e).unwrap();
        let Some(state) = states.get(e).copied() else { continue };
        let jump = !cc.disabled && crate::players::input_of(world, e, &shared).held("jump");
        let wait = if jump && !state.jump_held { cc.jump_buffer.max(0.0) } else { state.jump_wait };
        states.insert(e, CharacterState { jump_held: jump, jump_wait: wait, ..state });
    }
}

/// System: moves every character for this tick. Runs after `physics_sync`, before `physics_step`.
pub fn character_move(world: &mut World) {
    if world.view::<CharacterController>().is_empty() {
        return;
    }
    if velay_core::held_still(world) {
        return remember_jumps(world);
    }
    let dt = world.resource::<Time>().map(|t| t.dt).unwrap_or(1.0 / 60.0);
    let input = world.resource::<Input>().cloned().unwrap_or_default();
    let yaw = camera_yaw(world);
    with_state(world, |world, st| {
        st.knocks.clear();
        let ccs = world.view::<CharacterController>();
        let parents = world.view::<Parent>();
        let mut transforms = world.view_mut::<Transform>();
        let mut states = world.view_mut::<CharacterState>();
        for e in sorted(&ccs) {
            let cc = ccs.get(e).unwrap();
            let input = crate::players::input_of(world, e, &input);
            let Some(entry) = st.bodies.get_mut(&e) else { continue };
            let Some(col) = st.rapier.colliders.get(entry.collider) else { continue };
            let shape = col.shared_shape().clone();
            let local = col.position_wrt_parent().copied().unwrap_or_default();
            let mut state = states.get(e).copied().unwrap_or_default();

            // Desired horizontal motion from input.
            let (pos, rot) = entry.last_pose;
            let counts = |_, c: &rapier3d::prelude::Collider| crate::physics::solid(c);
            let filter = QueryFilter::new().exclude_rigid_body(entry.handle).exclude_sensors().predicate(&counts);
            let walkable = cc.max_slope_deg.to_radians().cos().max(1e-3);
            // Standing: on the ground last tick, or within a whisker of walkable ground now (the
            // first tick, or after a teleport), and not on the way up.
            let standing = state.vertical_speed <= 0.0
                && (state.grounded || {
                    let qp = st.rapier.query_pipeline_with_filter(filter);
                    ground_ray(&qp, shape.as_ref(), &(rpose(pos, rot) * local))
                        .is_some_and(|(dy, n)| n.y >= walkable && dy > -0.05)
                });
            // World-space axes (scripts, playtest `walk_to`) win over the camera-relative ones.
            let world_axes = Vec3::new(input.axis(MOVE_WORLD_X), 0.0, input.axis(MOVE_WORLD_Z));
            let world_steer = world_axes != Vec3::ZERO;
            let mut wish = if cc.disabled {
                Vec3::ZERO
            } else if world_steer {
                world_axes
            } else {
                Vec3::new(input.axis("move_x"), 0.0, -input.axis("move_y"))
            };
            if wish.length_squared() > 1.0 {
                wish = wish.normalize();
            }
            if cc.camera_relative && !world_steer {
                wish = yaw * wish;
            }
            let running = !cc.disabled && input.held("run");
            let horizontal = wish * if running { cc.run_speed } else { cc.speed };

            // Vertical: jump on the press edge while grounded, otherwise fall.
            let jump = !cc.disabled && input.held("jump");
            let pressed = jump && !state.jump_held;
            if pressed {
                state.jump_wait = cc.jump_buffer.max(0.0);
            }
            if cc.disabled {
                state.jump_wait = 0.0;
            }
            // (Falling only: a jump on the way up doesn't get a second one from the same ledge.)
            let late = !standing && state.coyote > 0.0 && state.vertical_speed <= 0.0;
            if (pressed && (standing || late)) || (standing && state.jump_wait > 0.0) {
                state.vertical_speed = cc.jump_speed;
                (state.coyote, state.jump_wait) = (0.0, 0.0);
            } else if standing {
                // Standing on ground: walk level and let the ground probe follow the floor.
                // Feeding gravity into a grounded move makes every tick's cast start inside the
                // controller's skin and hit the floor at time 0, and rapier's slope handling then
                // projects the walk onto `normal × up`, a direction that is pure float noise on
                // flat ground: the walk along one axis was thrown away and the character stuck
                // dead. Level moves never take that branch.
                state.vertical_speed = 0.0;
            } else {
                state.vertical_speed -= cc.gravity * dt;
            }
            state.jump_held = jump;
            state.coyote = if standing && state.vertical_speed <= 0.0 {
                cc.coyote_time.max(0.0)
            } else {
                (state.coyote - dt).max(0.0)
            };
            if !pressed {
                state.jump_wait = (state.jump_wait - dt).max(0.0);
            }

            // What the world lays on top (wind, a current): it moves the character like its own
            // walking does, and collides the same way.
            let carried = Vec3::from_array(std::mem::take(&mut state.carried));
            let lifted = carried.y > LIFTS;
            if lifted {
                state.vertical_speed = 0.0;
            }
            let pushed = Vec3::from_array(cc.external_velocity) + carried;
            let desired = (horizontal + pushed + Vec3::Y * state.vertical_speed) * dt;
            let controller = KinematicCharacterController {
                offset: CharacterLength::Absolute(SKIN),
                slide: true,
                autostep: Some(CharacterAutostep {
                    max_height: CharacterLength::Absolute(cc.step_height.max(0.0)),
                    min_width: CharacterLength::Absolute(0.1),
                    include_dynamic_bodies: false,
                }),
                max_slope_climb_angle: cc.max_slope_deg.to_radians(),
                min_slope_slide_angle: cc.max_slope_deg.to_radians(),
                // rapier's snap casts down from inside the skin, where casts against a large
                // box are unreliable: it dragged characters into the floor. `ground_snap` snaps.
                snap_to_ground: None,
                ..Default::default()
            };
            let qp = st.rapier.query_pipeline_with_filter(filter);
            // The collider sits at `local` relative to the body; the controller moves the shape.
            let shape_pose = rpose(pos, rot) * local;
            // rapier only pushes a character out of geometry when it isn't trying to move, and
            // a penetrating character can't move. Agents often place characters slightly inside
            // the floor, so resolve overlaps first with a zero-length move.
            let fix =
                gv(controller.move_shape(dt, &qp, shape.as_ref(), &shape_pose, rv(Vec3::ZERO), |_| {}).translation);
            let shape_pose = rpose(pos + fix, rot) * local;
            let mut hits = Vec::new();
            let mv = controller.move_shape(dt, &qp, shape.as_ref(), &shape_pose, rv(desired), |c| hits.push(c));
            let moved = fix + gv(mv.translation);
            if cc.push_mass > 0.0 && !hits.is_empty() {
                // The controller only stops at dynamic bodies; push them so crates and balls react.
                let rw = &mut st.rapier;
                let mut qpm = rw.broad_phase.as_query_pipeline_mut(
                    rw.narrow_phase.query_dispatcher(),
                    &mut rw.bodies,
                    &mut rw.colliders,
                    filter,
                );
                controller.solve_character_collision_impulses(dt, &mut qpm, shape.as_ref(), cc.push_mass, &hits);
            }
            // What it had speed toward and is stopped by, it has run into. (By the speed it had: one
            // that goes on pushing at a wall doesn't hit it again.)
            let had = Vec3::from_array(state.velocity);
            for c in hits.iter().filter(|_| cc.push_mass > 0.0 && had != Vec3::ZERO) {
                let n = gv(c.hit.normal1);
                let faces = if n.dot(had) > 0.0 { -n } else { n };
                let speed = -had.dot(faces);
                if speed > 0.5
                    && let Some(on) =
                        st.rapier.colliders.get(c.handle).map(|c| velay_core::EntityId(c.user_data as u64))
                {
                    let at = pos + moved - faces * shape.compute_local_aabb().half_extents().x;
                    st.knocks.push(crate::physics::Knock { who: e, on, force: cc.push_mass * speed, at, faces });
                }
            }
            let mut moved = moved;
            state.grounded = mv.grounded;
            // Keep a grounded (or landing) character exactly one skin above walkable ground:
            // snaps down steps and slopes, and lifts it back out when it has sunk into the skin.
            let qp = st.rapier.query_pipeline_with_filter(filter);
            if lifted {
                state.grounded = false;
            } else if state.vertical_speed <= 0.0
                && let Some(dy) = ground_snap(
                    &qp,
                    shape.as_ref(),
                    &(rpose(pos + moved, rot) * local),
                    walkable,
                    standing || mv.grounded,
                )
            {
                moved.y += dy;
                state.grounded = true;
            }
            let new_pos = pos + moved;
            if state.grounded && state.vertical_speed < 0.0 {
                state.vertical_speed = 0.0;
            }
            // Bumped a ceiling: stop rising.
            if state.vertical_speed > 0.0 && desired.y > 1e-6 && moved.y < desired.y * 0.5 {
                state.vertical_speed = 0.0;
            }
            state.velocity = (moved / dt).to_array();

            let mut new_rot = rot;
            if cc.face_movement && horizontal.length_squared() > 1e-4 {
                let dir = horizontal.normalize();
                let target = Quat::from_rotation_y(velay_core::exact::atan2(-dir.x, -dir.z));
                new_rot = rot.slerp(target, smooth_factor(cc.turn_smoothing, dt)).normalize();
            }

            if let Some(body) = st.rapier.bodies.get_mut(entry.handle) {
                body.set_next_kinematic_position(rpose(new_pos, new_rot));
            }
            entry.last_pose = (new_pos, new_rot);
            set_world_tr(&mut transforms, &parents, e, new_pos, new_rot);
            states.insert(e, state);
        }
    });
}
