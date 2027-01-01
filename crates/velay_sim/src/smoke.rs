//! [`Smoke`]: gas in a grid of cells ("Stable Fluids", Stam 1999, on a staggered grid, with MacCormack's
//! sharper carrying for what is seen). All that is kept is [`SmokeState`], whole numbers in the world, and a tick
//! is worked out from it alone: a world that is saved and loaded goes on as it would have.

use crate::physics::{PhysicsState, settings, solid, with_state};
use crate::util::{gv, rv, sorted, world_pose};
use glam::{IVec3, Mat3, Vec3};
use rapier3d::prelude::{Collider, ColliderHandle};
use std::collections::BTreeMap;
use std::sync::Arc;
use velay_core::flow::{Packed, Smoke, SmokeSource, SmokeState};
use velay_core::noise::noise;
use velay_core::{EntityId, Environment, Parent, Time, Transform, Weather, World, exact};

/// Metres in a tick past which a box was put elsewhere, and not moved there through the air.
const JUMP: f32 = 2.0;
/// A step of a speed, in metres a second.
const SPEED: f32 = 1e-3;
/// How hard the hottest gas is lifted, in metres a second, every second.
const LIFT: f32 = 14.0;
/// How much hot gas swells as it is let out: how many times its room, in a second.
const SWELL: f32 = 5.0;
/// Rounds of finding the pressure.
const ROUNDS: usize = 16;

/// What stands in a grid's cells, kept from tick to tick while nothing about it changes.
#[derive(Debug, Default)]
pub(crate) struct InTheWay {
    known: BTreeMap<EntityId, (Vec<[u32; 7]>, Vec<u8>)>,
}

/// A grid that stands in the world: `turn` and `at` take a place in it to the world's.
#[derive(Clone, Copy)]
pub(crate) struct Stand {
    pub at: Vec3,
    pub turn: glam::Quat,
}

/// The colliders that reach into the box round `middle`, `half` metres each way, in one order in every run.
pub(crate) fn near(
    st: &PhysicsState,
    stand: Stand,
    middle: Vec3,
    half: Vec3,
    own: EntityId,
) -> Vec<(ColliderHandle, &Collider)> {
    let reach = Mat3::from_quat(stand.turn).abs() * half;
    let at = stand.at + stand.turn * middle;
    let (lo, hi) = (at - reach, at + reach);
    let mut all: Vec<(ColliderHandle, &Collider)> = st
        .rapier
        .colliders
        .iter()
        .filter(|(_, c)| c.is_enabled() && !c.is_sensor() && solid(c) && c.user_data as u64 != own.0)
        .filter(|(_, c)| {
            let b = c.compute_aabb();
            gv(b.mins).cmple(hi).all() && gv(b.maxs).cmpge(lo).all()
        })
        .collect();
    all.sort_by_key(|(h, c)| (c.user_data, h.into_raw_parts()));
    all
}

/// Which way a collider's place `at` moves, in the world.
pub(crate) fn speed_at(st: &PhysicsState, c: &Collider, at: Vec3) -> Vec3 {
    let body = c.parent().and_then(|b| st.rapier.bodies.get(b));
    body.filter(|b| !b.is_fixed()).map_or(Vec3::ZERO, |b| gv(b.velocity_at_point(rv(at))))
}

/// The cells of a grid and what is in them, being worked on.
struct Air {
    n: IVec3,
    /// How large a cell is each way, in metres.
    cell: Vec3,
    smoke: Vec<f32>,
    heat: Vec<f32>,
    /// How much each cell's gas swells, as a share of it in a second: what is let out hot makes room for itself.
    swells: Vec<f32>,
    /// The speed through each cell's low side along each axis.
    going: [Vec<f32>; 3],
    /// What stands in each cell: 0 nothing, else which collider, from 1.
    way: Vec<u8>,
}

impl Air {
    fn i(&self, x: i32, y: i32, z: i32) -> usize {
        (x + self.n.x * (y + self.n.y * z)) as usize
    }

    /// Calls `f` with every cell, in their order.
    #[inline(always)]
    fn each(n: IVec3, mut f: impl FnMut(usize, IVec3)) {
        let mut i = 0;
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    f(i, IVec3::new(x, y, z));
                    i += 1;
                }
            }
        }
    }

    /// `f` at `p`, in cells, where a cell's own value is at its whole numbers.
    fn read(&self, f: &[f32], p: Vec3) -> f32 {
        let (k, share) = self.corners(p);
        let step = [1, self.n.x as usize, (self.n.x * self.n.y) as usize];
        let along = |k: usize| f[k] + (f[k + step[0]] - f[k]) * share.x;
        let up = |k: usize| {
            let (a, b) = (along(k), along(k + step[1]));
            a + (b - a) * share.y
        };
        let (a, b) = (up(k), up(k + step[2]));
        a + (b - a) * share.z
    }

    /// The first of the eight cells round `p`, and how far `p` is from it to the last.
    fn corners(&self, p: Vec3) -> (usize, Vec3) {
        // (Not `clamp`, which keeps a NaN: a speed that went wrong must not take the grid with it.)
        let p = p.max(Vec3::ZERO).min(self.n.as_vec3() - 1.0);
        let k = p.floor().as_ivec3().min(self.n - 2);
        (self.i(k.x, k.y, k.z), p - k.as_vec3())
    }

    /// How fast the gas goes in the middle of cell `i`.
    fn within(&self, i: usize, k: IVec3) -> Vec3 {
        let step = [1, self.n.x as usize, (self.n.x * self.n.y) as usize];
        Vec3::from_array([0, 1, 2].map(|a| {
            let g = &self.going[a];
            (g[i] + g[if k[a] + 1 < self.n[a] { i + step[a] } else { i }]) * 0.5
        }))
    }

    /// Whether `p`, in cells, is past the sides.
    fn out(&self, p: Vec3) -> bool {
        p.cmplt(Vec3::splat(-0.5)).any() || p.cmpgt(self.n.as_vec3() - 0.5).any()
    }

    /// Carries everything along for `dt` seconds. The box itself goes at `own`.
    fn carry(&mut self, own: Vec3, dt: f32) {
        let step = dt / self.cell;
        let n = self.n;
        let many = self.smoke.len();
        let mut middle = vec![Vec3::ZERO; many];
        Self::each(n, |i, k| middle[i] = self.within(i, k));
        let wide = [1, n.x as usize, (n.x * n.y) as usize];
        let next = [0, 1, 2].map(|axis| {
            let mut next = vec![0.0; many];
            Self::each(n, |i, k| {
                // At a cell's side: half of what goes in it and half of what goes in the one before.
                let there = if k[axis] > 0 { (middle[i] + middle[i - wide[axis]]) * 0.5 } else { middle[i] };
                next[i] = self.read(&self.going[axis], k.as_vec3() - (there - own) * step);
            });
            next
        });
        // Smoke and heat go there and back again, and what that lost is put back: they keep their edges.
        for of_heat in [false, true] {
            let old = std::mem::take(if of_heat { &mut self.heat } else { &mut self.smoke });
            let read = |f: &[f32], p: Vec3| if self.out(p) { 0.0 } else { self.read(f, p) };
            let mut there = vec![0.0; many];
            Self::each(n, |i, k| there[i] = read(&old, k.as_vec3() - (middle[i] - own) * step));
            let mut new = vec![0.0; many];
            Self::each(n, |i, k| {
                let went = (middle[i] - own) * step;
                let p = k.as_vec3() - went;
                if there[i] <= 0.0 && old[i] <= 0.0 || self.out(p) {
                    new[i] = there[i];
                    return;
                }
                let again = read(&there, k.as_vec3() + went);
                let (c, _) = self.corners(p);
                let (nx, nxy) = (wide[1], wide[2]);
                let round = [0, 1, nx, nx + 1, nxy, nxy + 1, nxy + nx, nxy + nx + 1].map(|d| old[c + d]);
                let (lo, hi) = round.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
                new[i] = (there[i] + (old[i] - again) * 0.5).max(lo).min(hi);
            });
            *(if of_heat { &mut self.heat } else { &mut self.smoke }) = new;
        }
        self.going = next;
    }

    /// What the sources give.
    fn feed(&mut self, sources: &[SmokeSource], scale: Vec3, ticks: u32, dt: f32) {
        let clock = (ticks as f64 * dt as f64) as f32;
        let floor = Vec3::new(self.n.x as f32 * 0.5, 0.0, self.n.z as f32 * 0.5);
        let widest = self.cell.max_element();
        for (nth, s) in sources.iter().enumerate() {
            let at = Vec3::from_array(s.at) * scale;
            let r = (s.radius * scale.element_sum() / 3.0).max(widest * 0.75);
            let push = Vec3::from_array(s.push);
            if !(at.is_finite() && r.is_finite() && push.is_finite()) {
                continue;
            }
            let seed = 900 + nth as u32 * 3;
            let lick = s.flicker.clamp(0.0, 1.0);
            let whole = 1.0 - lick * 0.35 * (0.5 + 0.5 * noise(seed, clock * 5.0, 0.5));
            // Only the cells round it.
            let first = ((at - r) / self.cell + floor - 0.5).max(Vec3::ZERO).as_ivec3();
            let last = ((at + r) / self.cell + floor - 0.5).ceil().min(self.n.as_vec3() - 1.0).as_ivec3();
            Self::each((last - first + 1).max(IVec3::ZERO), |_, k| {
                let k = k + first;
                let i = self.i(k.x, k.y, k.z);
                let p = (k.as_vec3() + 0.5 - floor) * self.cell;
                let away = p.distance(at) / r;
                if away >= 1.0 || self.way[i] > 0 {
                    return;
                }
                let tongue = noise(seed + 1, p.x / r * 1.7 + clock * 3.0, p.z / r * 1.7 - clock * 4.0);
                // (Full well out from the middle: what comes from a few cells would be thin right away.)
                let full = ((1.0 - away * away) * 2.0).min(1.0);
                let give = whole * (1.0 - lick * 0.6 * (0.5 + 0.5 * tongue)) * full;
                self.smoke[i] = self.smoke[i].max(s.smoke.clamp(0.0, 1.0) * give);
                self.heat[i] = self.heat[i].max(s.heat.clamp(0.0, 1.0) * give);
                self.swells[i] = SWELL * give * s.heat.clamp(0.0, 1.0).max(s.smoke.clamp(0.0, 1.0) * 0.5);
                if push != Vec3::ZERO {
                    for (axis, g) in self.going.iter_mut().enumerate() {
                        g[i] = push[axis];
                    }
                }
            });
        }
    }

    /// Lifts what is hot, curls it and lets the wind at it.
    fn drive(&mut self, s: &Smoke, up: Vec3, wind: Vec3, dt: f32) {
        let n = self.n;
        let rise = up * LIFT * s.rise.clamp(-10.0, 10.0) * dt;
        let step = [1, n.x as usize, (n.x * n.y) as usize];
        // How it turns at each cell, and how strongly.
        let swirl = s.swirl.clamp(0.0, 1.0);
        let mut turns = Vec::new();
        if swirl > 0.0 {
            let mut middle = vec![Vec3::ZERO; self.smoke.len()];
            Self::each(n, |i, k| middle[i] = self.within(i, k));
            turns = vec![(Vec3::ZERO, 0.0); self.smoke.len()];
            Self::each(n, |i, k| {
                if k.cmpgt(IVec3::ZERO).all() && k.cmplt(n - 1).all() {
                    let d = |axis: usize| (middle[i + step[axis]] - middle[i - step[axis]]) / (2.0 * self.cell[axis]);
                    let (dx, dy, dz) = (d(0), d(1), d(2));
                    let w = Vec3::new(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
                    turns[i] = (w, w.length());
                }
            });
        }
        let calm = (dt * 0.8).min(1.0);
        Self::each(n, |i, k| {
            // Only where there is something to be seen; the rest is air that nobody misses.
            let stuff = (self.smoke[i] * 2.0 + self.heat[i] * 2.0).min(1.0);
            let mut push = Vec3::ZERO;
            if !turns.is_empty() && stuff > 0.0 && k.cmpgt(IVec3::ONE).all() && k.cmplt(n - 2).all() {
                let d = |axis: usize| (turns[i + step[axis]].1 - turns[i - step[axis]].1) / (2.0 * self.cell[axis]);
                let to = Vec3::new(d(0), d(1), d(2)).normalize_or_zero();
                push = to.cross(turns[i].0) * self.cell.max_element() * swirl * 9.0 * stuff * dt;
                push = push.clamp_length_max(1.0);
            }
            for axis in 0..3 {
                let low = if k[axis] > 0 { self.heat[i - step[axis]] } else { self.heat[i] };
                let g = &mut self.going[axis][i];
                *g += rise[axis] * (low + self.heat[i]) * 0.5 + push[axis] + (wind[axis] - *g) * calm;
            }
        });
    }

    /// Makes what flows into every cell flow out of it, round what is in the way. `still(which, cell)` is
    /// how fast collider `which`, from 0, moves in a cell.
    fn balance(&mut self, wind: Vec3, own: Vec3, still: impl Fn(usize, IVec3) -> Vec3) {
        let n = self.n;
        let step = [1, n.x as usize, (n.x * n.y) as usize];
        // Past the sides and the top is open air, that no pressure builds up in. The floor is shut.
        let open = |k: IVec3| k.x == 0 || k.z == 0 || k.x == n.x - 1 || k.z == n.z - 1 || k.y == n.y - 1;
        Self::each(n, |i, k| {
            for axis in 0..3 {
                let own_way = self.way[i];
                let before = if k[axis] > 0 { self.way[i - step[axis]] } else { 0 };
                let by = if own_way > 0 { own_way } else { before };
                if by > 0 {
                    self.going[axis][i] = still(by as usize - 1, k)[axis];
                } else if axis == 1 && k.y == 0 {
                    self.going[1][i] = own.y;
                } else if k[axis] == 0 {
                    self.going[axis][i] = wind[axis];
                }
            }
        });
        // (Cells needn't be cubes: each way counts by how near the next one is.)
        let per = 1.0 / (self.cell * self.cell);
        struct Cell {
            i: u32,
            /// Which neighbours take pressure, a bit each: low x, high x, low y ...
            by: u8,
            gone: f32,
            sum: f32,
        }
        let mut reds: [Vec<Cell>; 2] = [Vec::new(), Vec::new()];
        Self::each(n, |i, k| {
            if open(k) || self.way[i] > 0 {
                return;
            }
            let (mut gone, mut sum, mut by) = (-self.swells[i], 0.0, 0u8);
            for axis in 0..3 {
                gone += (self.going[axis][i + step[axis]] - self.going[axis][i]) / self.cell[axis];
                let shut = axis == 1 && k.y == 0;
                if !shut && self.way[i - step[axis]] == 0 {
                    by |= 1 << (axis * 2);
                    sum += per[axis];
                }
                if self.way[i + step[axis]] == 0 {
                    by |= 2 << (axis * 2);
                    sum += per[axis];
                }
            }
            if sum > 0.0 {
                reds[((k.x + k.y + k.z) & 1) as usize].push(Cell { i: i as u32, by, gone, sum });
            }
        });
        let mut press = vec![0.0f32; self.smoke.len()];
        for _ in 0..ROUNDS {
            for half in &reds {
                for c in half {
                    let i = c.i as usize;
                    let mut round = -c.gone;
                    for axis in 0..3 {
                        if c.by & (1 << (axis * 2)) != 0 {
                            round += press[i - step[axis]] * per[axis];
                        }
                        if c.by & (2 << (axis * 2)) != 0 {
                            round += press[i + step[axis]] * per[axis];
                        }
                    }
                    press[i] += (round / c.sum - press[i]) * 1.7;
                }
            }
        }
        Self::each(n, |i, k| {
            for axis in 0..3 {
                if k[axis] > 0 && self.way[i] == 0 && self.way[i - step[axis]] == 0 {
                    self.going[axis][i] -= (press[i] - press[i - step[axis]]) / self.cell[axis];
                }
            }
        });
    }
}

/// How fast the wind blows, in the world, in metres a second: at its ordinary strength a light breeze.
fn wind(world: &World) -> Vec3 {
    let air = world.view::<Environment>().values().first().map(|v| v.wind.clone()).unwrap_or_default();
    let gusts = world.view::<Weather>().values().first().map_or(0.0, |w| w.now.gusts.max(0.0));
    let heading = air.heading_deg.to_radians();
    let blows = Vec3::new(exact::cos(heading), 0.0, exact::sin(heading)) * air.strength.max(0.0) * (1.0 + gusts) * 0.3;
    if blows.is_finite() { blows } else { Vec3::ZERO }
}

/// System: moves the smoke in every [`Smoke`].
pub fn smoke(world: &mut World) {
    let all = sorted(&world.view::<Smoke>());
    let left = sorted(&world.view::<SmokeState>());
    for e in left.into_iter().filter(|e| all.binary_search(e).is_err()) {
        world.remove::<SmokeState>(e);
    }
    if all.is_empty() || !settings(world).enabled {
        return;
    }
    let mut ways = world.take_resource::<InTheWay>().unwrap_or_default();
    ways.known.retain(|e, _| all.binary_search(e).is_ok());
    with_state(world, |world, st| {
        let blows = wind(world);
        for e in all {
            if let Some(s) = world.get::<Smoke>(e) {
                tick(world, st, &mut ways, blows, e, &s);
            }
        }
    });
    world.insert_resource(ways);
}

fn tick(world: &mut World, st: &PhysicsState, ways: &mut InTheWay, blows: Vec3, e: EntityId, s: &Smoke) {
    let dt = world.resource::<Time>().map_or(1.0 / 60.0, |t| t.dt);
    let pose = world_pose(&world.view::<Transform>(), &world.view::<Parent>(), e);
    let cells = s.cells();
    let n = IVec3::from_array(cells.map(|n| n as i32));
    let size = Vec3::from_array(s.size.map(|s| if s.is_finite() { s.clamp(0.01, 1000.0) } else { 1.0 }));
    let cell = size * pose.scale.abs().max(Vec3::splat(1e-3)) / n.as_vec3();
    if !(dt > 0.0 && cell.is_finite() && pose.translation.is_finite()) {
        return;
    }
    let kept = world.get::<SmokeState>(e).filter(|k| k.cells == cells && k.is_whole());
    if !s.on && kept.as_ref().is_none_or(|k| k.air.0.as_chunks::<5>().0.iter().all(|c| c[0] < 64 && c[1] < 2000)) {
        // Clear air: nothing to move until something is let out.
        if world.has::<SmokeState>(e) {
            world.remove::<SmokeState>(e);
        }
        return;
    }
    let many = (n.x * n.y * n.z) as usize;
    let fresh = || SmokeState {
        cells,
        air: Packed(Arc::new([0, 0, 32768, 32768, 32768].repeat(many))),
        placed: pose.translation.to_array(),
        ticks: 0,
    };
    let was = kept.unwrap_or_else(fresh);
    let back = pose.rotation.inverse();
    let moved = pose.translation - Vec3::from_array(was.placed);
    let own = if moved.length() < JUMP { back * moved / dt } else { Vec3::ZERO };

    let stand = Stand { at: pose.translation, turn: pose.rotation };
    let of = |f: &dyn Fn(&[u16; 5]) -> f32| was.air.0.as_chunks::<5>().0.iter().map(f).collect::<Vec<f32>>();
    let mut air = Air {
        n,
        cell,
        smoke: of(&|c| c[0] as f32 / 65535.0),
        heat: of(&|c| c[1] as f32 / 65535.0),
        swells: vec![0.0; many],
        going: [2, 3, 4].map(|k| of(&move |c| (c[k] as f32 - 32768.0) * SPEED)),
        way: Vec::new(),
    };
    let half = cell * n.as_vec3() * 0.5;
    let in_way = near(st, stand, Vec3::Y * half.y, half, e);
    let in_way = &in_way[..in_way.len().min(255)];
    air.way = {
        let key = way_key(stand, cell, in_way);
        let known = ways.known.entry(e).or_default();
        if known.0 != key || known.1.len() != many {
            *known = (key, fill(&air, stand, in_way));
        }
        known.1.clone()
    };
    let floor = Vec3::new(n.x as f32 * 0.5, 0.0, n.z as f32 * 0.5);
    let still = |which: usize, k: IVec3| {
        let at = stand.at + stand.turn * ((k.as_vec3() + 0.5 - floor) * cell);
        back * speed_at(st, in_way[which].1, at)
    };

    air.carry(own, dt);
    // (No powers or exponentials: they differ in their last digit from one machine to the next.)
    let (cools, fades) = (s.cools.max(0.0) * dt, s.fades.max(0.0) * dt);
    for (i, h) in air.heat.iter_mut().enumerate() {
        let hot = *h * *h;
        // What is hottest glows its heat away soonest.
        *h /= 1.0 + cools * (1.0 + 3.0 * hot * hot);
        air.smoke[i] /= 1.0 + fades;
        if air.way[i] > 0 {
            (*h, air.smoke[i]) = (0.0, 0.0);
        }
    }
    if s.on {
        let one = [SmokeSource::default()];
        air.feed(if s.sources.is_empty() { &one } else { &s.sources }, pose.scale.abs(), was.ticks, dt);
    }
    let wind = back * blows * s.wind.clamp(0.0, 10.0);
    air.drive(s, back * Vec3::Y, wind, dt);
    air.balance(wind, own, still);

    let speed = |v: f32| ((v / SPEED).round() + 32768.0).clamp(0.0, 65535.0) as u16;
    let share = |v: f32| (v * 65535.0).round().clamp(0.0, 65535.0) as u16;
    let mut packed = Vec::with_capacity(many * 5);
    for i in 0..many {
        packed.extend([share(air.smoke[i]), share(air.heat[i])]);
        packed.extend([0, 1, 2].map(|a| speed(air.going[a][i])));
    }
    let new = SmokeState {
        cells,
        air: Packed(Arc::new(packed)),
        placed: pose.translation.to_array(),
        ticks: was.ticks.wrapping_add(1),
    };
    world.insert(e, new);
}

/// What the cells taken up depend on.
pub(crate) fn way_key(stand: Stand, cell: Vec3, all: &[(ColliderHandle, &Collider)]) -> Vec<[u32; 7]> {
    let mut key = Vec::with_capacity(all.len() * 2 + 2);
    let (a, t) = (stand.at.to_array().map(f32::to_bits), stand.turn.to_array().map(f32::to_bits));
    key.push([a[0], a[1], a[2], t[0], t[1], t[2], t[3]]);
    let c = cell.to_array().map(f32::to_bits);
    key.push([c[0], c[1], c[2], all.len() as u32, 0, 0, 0]);
    for (h, c) in all {
        let p = c.position();
        let (at, turn) = (gv(p.translation), crate::util::gq(p.rotation));
        let (index, generation) = h.into_raw_parts();
        let t = (at.to_array().map(f32::to_bits), turn.to_array().map(f32::to_bits));
        key.push([
            index,
            generation,
            t.0[0],
            t.0[1],
            t.0[2],
            t.1[0] ^ t.1[1].rotate_left(11),
            t.1[2] ^ t.1[3].rotate_left(11),
        ]);
        // (A match that goes back a few ticks may put another shape in the same place under the same handle.)
        let b = c.compute_aabb();
        let (lo, hi) = (gv(b.mins).to_array().map(f32::to_bits), gv(b.maxs).to_array().map(f32::to_bits));
        key.push([c.shape().shape_type() as u32, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);
    }
    key
}

/// Which collider, from 1, stands in each cell.
fn fill(air: &Air, stand: Stand, all: &[(ColliderHandle, &Collider)]) -> Vec<u8> {
    let mut way = vec![0; (air.n.x * air.n.y * air.n.z) as usize];
    let floor = Vec3::new(air.n.x as f32 * 0.5, 0.0, air.n.z as f32 * 0.5);
    let back = stand.turn.inverse();
    let turn = Mat3::from_quat(back).abs();
    // A wall thinner than a cell still takes up one.
    let thin = air.cell.min_element() * 0.45;
    for (nth, (_, c)) in all.iter().enumerate() {
        let b = c.compute_aabb();
        let (lo, hi) = (gv(b.mins), gv(b.maxs));
        let middle = back * ((lo + hi) * 0.5 - stand.at);
        let half = turn * ((hi - lo) * 0.5) + thin;
        let to_cell = |p: Vec3| p / air.cell + floor - 0.5;
        let from = to_cell(middle - half).max(Vec3::ZERO).ceil().as_ivec3();
        let to = to_cell(middle + half).min(air.n.as_vec3() - 1.0).floor().as_ivec3();
        for z in from.z..=to.z {
            for y in from.y..=to.y {
                for x in from.x..=to.x {
                    let i = air.i(x, y, z);
                    if way[i] > 0 {
                        continue;
                    }
                    let p = (IVec3::new(x, y, z).as_vec3() + 0.5 - floor) * air.cell;
                    if c.shape().distance_to_point(c.position(), rv(stand.at + stand.turn * p), true) < thin {
                        way[i] = nth as u8 + 1;
                    }
                }
            }
        }
    }
    way
}
