//! Prediction and rollback: running the game on time with inputs that haven't arrived yet.
//!
//! Every machine runs the whole game. A tick runs when it is due, with the other players' inputs
//! guessed (they go on doing what they did) where the real ones are still on their way. When a real
//! one arrives and the guess was wrong, the world goes back to before that tick and runs again up to
//! now, within the same frame. Nobody waits for the network, and everyone ends up with the same
//! world, because the simulation is deterministic.
//!
//! Nothing here knows about networks or clocks: `session` feeds it.

use crate::pressed::Pressed;
use crate::wire::NEVER;
use std::collections::VecDeque;
use velay_core::{Component, EntityId, Input, MorphWeights, Pose, Schedule, Time, Transform, World};
use velay_sim::{AudioEnabled, Event, Events, PlayerInputs, emit_next};

/// Systems that only show the world, and must do so once for each moment that passes: a tick that is
/// run again to correct it isn't heard again.
const SHOWS: &[&str] = &["audio"];

/// The inputs of one player, in tick order from `first`.
#[derive(Default)]
struct Seat {
    first: u32,
    known: VecDeque<Pressed>,
    /// The tick they left at.
    left: u32,
    /// The game knows already that they have left.
    told: bool,
}

impl Seat {
    /// The first tick whose input isn't known.
    fn next(&self) -> u32 {
        self.first + self.known.len() as u32
    }

    /// The input for tick `t` (known or guessed), or `None` once they have left.
    fn at(&self, t: u32) -> Option<Pressed> {
        if t >= self.left {
            return None;
        }
        let known = t.checked_sub(self.first).and_then(|i| self.known.get(i as usize));
        Some(known.cloned().unwrap_or_else(|| self.known.back().map(Pressed::carried_on).unwrap_or_default()))
    }
}

/// The furthest past this machine's own tick an input is taken. Nobody who plays fair can be that far
/// ahead, and what is taken is kept until its tick comes.
const MOST_EARLY: u32 = 600;

/// A hash of where everything is, and of all there is to know about a part of the entities: the
/// part moves on with every check, so a difference anywhere is found within [`PARTS`] of them.
/// (All of a large world at once takes longer than a tick.)
fn gist(world: &World, check: u32) -> u64 {
    // FNV-1a, a word at a time.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |v: u64| h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
    add(world.next_id().0);
    let places = world.view::<Transform>();
    for e in world.entities() {
        add(e.0);
        if let Some(t) = places.get(e) {
            let numbers = t.translation.to_array().into_iter().chain(t.rotation.to_array()).chain(t.scale.to_array());
            numbers.for_each(|v| add(v.to_bits() as u64));
        }
        if e.0 % PARTS != check as u64 % PARTS {
            continue;
        }
        let mut text = |s: &str| {
            for word in s.as_bytes().chunks(8) {
                let mut bytes = [0; 8];
                bytes[..word.len()].copy_from_slice(word);
                add(u64::from_le_bytes(bytes));
            }
        };
        text(world.name(e).unwrap_or_default());
        for (name, value) in world.components_json(e) {
            // Worked out from the rest for the eye alone, and large.
            if name != Pose::NAME && name != MorphWeights::NAME {
                text(&name);
                text(&value.to_string());
            }
        }
    }
    h
}

const PARTS: u64 = 12;

/// The sounds one tick asked for: what each is, and the entity it plays from.
type Told = Vec<(String, Option<EntityId>)>;

/// What rollback has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct RollbackStats {
    /// Ticks shown to the player.
    pub ticks: u64,
    /// How many times the world went back, and how many ticks were run again in all.
    pub rollbacks: u64,
    pub rerun_ticks: u64,
    /// The furthest it went back at once.
    pub deepest: u32,
}

/// One tick that has run on a guess, and can be run again.
struct Saved {
    tick: u32,
    before: World,
    used: Vec<Option<Pressed>>,
}

/// The state of one player's machine in a match. Ticks count from 0 at the start of the match.
pub struct Rollback {
    seats: Vec<Seat>,
    local: usize,
    /// How many ticks of the others' input may be guessed before the game waits.
    max_ahead: u32,
    dt: f32,
    /// The tick that runs next.
    tick: u32,
    /// The ticks that ran before every input was known, oldest first, up to the last one run.
    saved: VecDeque<Saved>,
    /// The earliest tick that ran on a wrong guess.
    wrong: Option<u32>,
    /// `Time::tick` before tick 0.
    clock: u64,
    /// Every how many ticks the world is hashed, once its inputs are known.
    check_every: u32,
    next_check: u32,
    /// The hashes taken, newest last.
    checks: VecDeque<(u32, u64)>,
    /// The world at the last check, for tools that compare two of them.
    pub(crate) keep_checked: Option<Option<(u32, World)>>,
    /// The events of recent ticks that have been shown.
    told: VecDeque<(u32, Told)>,
    pub stats: RollbackStats,
}

impl Rollback {
    /// A match of `players` starting from the world as it is, seen by player `local`. `delay` holds
    /// this player's own input back by that many ticks, which gives it time to arrive: fewer
    /// corrections, for a slightly later answer to every press.
    pub fn new(world: &World, players: usize, local: usize, delay: u32, max_ahead: u32, dt: f32) -> Rollback {
        let mut seats: Vec<Seat> = (0..players).map(|_| Seat { left: NEVER, ..Default::default() }).collect();
        seats[local].known = (0..delay).map(|_| Pressed::default()).collect();
        Rollback {
            seats,
            local,
            max_ahead: max_ahead.max(1),
            dt,
            tick: 0,
            saved: VecDeque::new(),
            wrong: None,
            clock: world.resource::<Time>().map_or(0, |t| t.tick),
            check_every: 10,
            next_check: 0,
            checks: VecDeque::new(),
            keep_checked: None,
            told: VecDeque::new(),
            stats: Default::default(),
        }
    }

    /// Hashes the world every `ticks` ticks (10 unless set). Set it before the first tick.
    pub fn check_every(&mut self, ticks: u32) {
        self.check_every = ticks.max(1);
    }

    /// How many players the match started with.
    pub fn players(&self) -> usize {
        self.seats.len()
    }

    /// The tick that runs next.
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// The first tick for which some input isn't known.
    pub fn confirmed(&self) -> u32 {
        self.seats.iter().filter(|s| s.next() < s.left).map(Seat::next).min().unwrap_or(NEVER)
    }

    /// The first tick for which player `seat`'s input isn't known here.
    pub fn have(&self, seat: usize) -> u32 {
        self.seats[seat].next()
    }

    /// The tick player `seat` left at ([`NEVER`] while they play).
    pub fn left(&self, seat: usize) -> u32 {
        self.seats[seat].left
    }

    /// The hashes taken lately: the tick, and the hash of the world before it. Two machines that
    /// have the same tick and different hashes have lost each other.
    pub fn checks(&self) -> impl DoubleEndedIterator<Item = (u32, u64)> + '_ {
        self.checks.iter().copied()
    }

    /// Player `seat`'s inputs from tick `from` on, as many as are known (at most `most`).
    pub fn known_from(&self, seat: usize, from: u32, most: usize) -> (u32, Vec<Pressed>) {
        let s = &self.seats[seat];
        let start = from.max(s.first);
        (start, s.known.iter().skip((start - s.first) as usize).take(most).cloned().collect())
    }

    /// Whether the next tick may run, or has to wait for the others.
    pub fn ready(&self) -> bool {
        self.tick < self.confirmed().saturating_add(self.max_ahead)
    }

    /// This player's input, for the next tick that has none.
    pub fn press(&mut self, input: Pressed) {
        let seat = &mut self.seats[self.local];
        // One input goes with each tick run; a tick that waited doesn't pile them up.
        seat.known.push_back(input);
    }

    /// Player `seat`'s inputs, as they arrived, from tick `start` on. Those already known are passed
    /// over, and so is a run that leaves a gap.
    pub fn arrived(&mut self, seat: usize, start: u32, inputs: Vec<Pressed>) {
        if seat == self.local || seat >= self.seats.len() || start > self.seats[seat].next() {
            return;
        }
        let known = (self.seats[seat].next() - start) as usize;
        for input in inputs.into_iter().skip(known) {
            let t = self.seats[seat].next();
            if t > self.tick + MOST_EARLY {
                break;
            }
            self.seats[seat].known.push_back(input);
            self.compare(seat, t);
        }
    }

    /// Player `seat` leaves the game at tick `at`: nothing is pressed for them from then on.
    pub fn leaves(&mut self, seat: usize, at: u32) {
        if at < self.seats[seat].left {
            self.seats[seat].left = at;
            for t in at..self.tick {
                self.compare(seat, t);
            }
        }
    }

    /// Player `seat` had left before this start: they are missing from the first tick, and nobody is
    /// told again.
    pub(crate) fn was_gone(&mut self, seat: usize) {
        self.seats[seat].left = 0;
        self.seats[seat].told = true;
    }

    /// Notes tick `t` as wrong if it ran with another input for `seat` than is now known.
    fn compare(&mut self, seat: usize, t: u32) {
        let ran = self.saved.iter().find(|s| s.tick == t);
        if ran.is_some_and(|s| s.used[seat] != self.seats[seat].at(t)) {
            self.wrong = Some(self.wrong.map_or(t, |w| w.min(t)));
        }
    }

    /// Runs the next tick, after correcting the ones that ran on a wrong guess. Call it only when
    /// [`Rollback::ready`].
    pub fn advance(&mut self, world: &mut World, schedule: &mut Schedule) {
        self.correct(world, schedule);
        self.run(world, schedule);
        self.stats.ticks += 1;
        self.show(world, schedule);
    }

    /// Runs the ticks that ran on a wrong guess again, and lets go of what is settled.
    pub fn correct(&mut self, world: &mut World, schedule: &mut Schedule) {
        if let Some(wrong) = self.wrong.take() {
            let at = self.saved.iter().position(|s| s.tick == wrong).expect("a tick that can be wrong is kept");
            let now = self.tick;
            world.restore_state(&self.saved[at].before);
            self.saved.truncate(at);
            self.tick = wrong;
            while self.tick < now {
                self.run(world, schedule);
            }
            let again = now - wrong;
            self.stats.rollbacks += 1;
            self.stats.rerun_ticks += again as u64;
            self.stats.deepest = self.stats.deepest.max(again);
        }
        self.settle(world);
    }

    /// One tick, with every input that is known and a guess at the rest.
    fn run(&mut self, world: &mut World, schedule: &mut Schedule) {
        let t = self.tick;
        let used: Vec<Option<Pressed>> = self.seats.iter().map(|s| s.at(t)).collect();
        if self.confirmed() <= t || t.is_multiple_of(self.check_every) {
            self.saved.push_back(Saved { tick: t, before: world.save_state(), used: used.clone() });
        }
        for (seat, s) in self.seats.iter().enumerate() {
            if s.left == t && !s.told {
                emit_next(world, "player_left", None, serde_json::json!({ "player": seat }));
            }
        }
        world.resource_or_default::<Time>().dt = self.dt;
        world.insert_resource(Input::default());
        world.insert_resource(PlayerInputs {
            present: used.iter().map(Option::is_some).collect(),
            inputs: used.into_iter().map(|p| p.unwrap_or_default().to_input()).collect(),
        });
        schedule.step_without(world, SHOWS);
        self.tick += 1;
    }

    /// Hashes the worlds whose inputs are all known now, and forgets what can't go wrong any more.
    fn settle(&mut self, world: &World) {
        let settled = self.confirmed().min(self.tick);
        while self.next_check <= settled {
            let t = self.next_check;
            self.next_check += self.check_every;
            let now = (t == self.tick).then_some(world);
            let Some(w) = now.or_else(|| self.saved.iter().find(|s| s.tick == t).map(|s| &s.before)) else { continue };
            let hash = gist(w, t / self.check_every);
            if let Some(kept) = &mut self.keep_checked {
                *kept = Some((t, w.save_state()));
            }
            self.checks.push_back((t, hash));
            if self.checks.len() > 16 {
                self.checks.pop_front();
            }
        }
        while self.saved.front().is_some_and(|s| s.tick < settled) {
            self.saved.pop_front();
        }
        while self.told.front().is_some_and(|(t, _)| *t < settled) {
            self.told.pop_front();
        }
    }

    /// The world at the last tick that every input is known for, and that tick: the same on every
    /// machine. Call it after [`Rollback::correct`].
    pub fn settled<'a>(&'a self, world: &'a World) -> (u32, &'a World) {
        let t = self.confirmed().min(self.tick);
        match self.saved.iter().find(|s| s.tick == t) {
            Some(s) => (t, &s.before),
            None => (self.tick, world),
        }
    }

    /// The first event of `kind` from a tick that can't change any more. Call it after
    /// [`Rollback::correct`].
    pub fn settled_event(&self, world: &World, kind: &str) -> Option<Event> {
        let until = self.clock + self.confirmed().min(self.tick) as u64;
        let events = world.resource::<Events>()?;
        events.events.iter().find(|e| e.kind == kind && e.tick > self.clock && e.tick <= until).cloned()
    }

    /// Forgets the inputs before tick `t`, which nobody will ask for again.
    pub fn forget_inputs(&mut self, seat: usize, t: u32) {
        let keep_from = t.min(self.tick).min(self.confirmed());
        let s = &mut self.seats[seat];
        // The last one stays: the next guess is made from it.
        while s.first < keep_from && s.known.len() > 1 {
            s.known.pop_front();
            s.first += 1;
        }
    }

    /// Shows what has happened since it was last shown: this tick, and whatever a correction has
    /// brought out in the ticks before it (the other player's shot, heard a moment late).
    fn show(&mut self, world: &mut World, schedule: &mut Schedule) {
        if world.resource::<AudioEnabled>().is_none() {
            return;
        }
        let now = self.tick - 1;
        let first = self.told.front().map_or(now, |(t, _)| *t);
        let mut late = Vec::new();
        if let Some(events) = world.resource::<Events>() {
            for t in first..=now {
                let stamp = self.clock + t as u64 + 1;
                let mut before = match self.told.iter().position(|(told, _)| *told == t) {
                    Some(i) => std::mem::take(&mut self.told[i].1),
                    None => Vec::new(),
                };
                let mut all = before.clone();
                for e in events.events.iter().filter(|e| e.tick == stamp) {
                    let what = (e.kind.clone(), e.entity);
                    match before.iter().position(|b| *b == what) {
                        Some(i) => drop(before.swap_remove(i)),
                        None => {
                            all.push(what);
                            if t < now {
                                late.push(Event { tick: self.clock + now as u64 + 1, ..e.clone() });
                            }
                        }
                    }
                }
                match self.told.iter_mut().find(|(told, _)| *told == t) {
                    Some((_, told)) => *told = all,
                    None => self.told.push_back((t, all)),
                }
            }
        }
        // What only this machine hears must leave no mark on the world everyone shares.
        let events = world.resource::<Events>().cloned().unwrap_or_default();
        world.resource_or_default::<Events>().events.extend(late);
        schedule.run_only(world, SHOWS);
        world.insert_resource(events);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_player_cannot_fill_the_memory_with_a_far_future() {
        let mut r = Rollback::new(&World::new(), 2, 0, 2, 8, 1.0 / 60.0);
        for n in 0..100 {
            r.arrived(1, n * 100, vec![Pressed::default(); 100]);
        }
        assert_eq!(r.have(1), MOST_EARLY + 1);
    }
}
