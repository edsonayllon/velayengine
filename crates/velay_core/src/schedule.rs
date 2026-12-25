use crate::time::Time;
use crate::world::World;

thread_local! {
    /// Steps timed inside the system running now ([`span`]), gathered by [`Schedule::step`].
    static SPANS: std::cell::RefCell<Vec<(&'static str, f32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Times a step of a system until the guard is dropped: `let _t = velay_core::span("update_ui");`.
/// The schedule keeps each tick's steps by system ([`Schedule::slowest_spans`]), so a slow tick
/// can say which part of a big system took the time, not only which system. A game made of
/// one system (all its logic in one tick function) is otherwise a single name. Steps are
/// collected on the thread that runs the schedule, from code linked into the same program (a
/// game loaded as a library for hot reload has its own copy, and its steps aren't seen).
pub fn span(name: &'static str) -> Span {
    Span { name, started: web_time::Instant::now() }
}

/// See [`span`].
pub struct Span {
    name: &'static str,
    started: web_time::Instant,
}

impl Drop for Span {
    fn drop(&mut self) {
        let ms = self.started.elapsed().as_secs_f32() * 1000.0;
        SPANS.with(|s| s.borrow_mut().push((self.name, ms)));
    }
}

/// One named piece of per-tick game logic.
pub struct System {
    pub name: String,
    pub run: Box<dyn FnMut(&mut World) + Send + Sync>,
}

/// An ordered list of systems run once per fixed tick.
#[derive(Default)]
pub struct Schedule {
    systems: Vec<System>,
    /// Systems that run after every other, whenever they were added ([`Schedule::add_last`]).
    last: Vec<System>,
    /// How long each system took on the last tick, in milliseconds, in the order they ran
    /// ([`Schedule::last_times`]).
    times: Vec<f32>,
    /// The steps timed inside systems on the last tick ([`span`]): the system's place in the
    /// order run, the step, its milliseconds.
    spans: Vec<(usize, &'static str, f32)>,
}

impl Schedule {
    pub const fn new() -> Self {
        Schedule { systems: Vec::new(), last: Vec::new(), times: Vec::new(), spans: Vec::new() }
    }

    /// Adds a system to the end of the schedule. Systems run in the order they were added.
    pub fn add(&mut self, name: impl Into<String>, f: impl FnMut(&mut World) + Send + Sync + 'static) -> &mut Self {
        self.systems.push(System { name: name.into(), run: Box::new(f) });
        self
    }

    /// Adds a system that runs after all the ordinary ones each tick, however many a game adds
    /// later: for what reacts to the whole tick (sound that answers this tick's events). Among
    /// themselves, these run in the order they were added.
    pub fn add_last(
        &mut self,
        name: impl Into<String>,
        f: impl FnMut(&mut World) + Send + Sync + 'static,
    ) -> &mut Self {
        self.last.push(System { name: name.into(), run: Box::new(f) });
        self
    }

    /// Inserts a system just before the one named `before` (or at the end if there is none), so
    /// a game can run its logic ahead of standard systems, e.g. choosing inputs before physics.
    pub fn add_before(
        &mut self,
        before: &str,
        name: impl Into<String>,
        f: impl FnMut(&mut World) + Send + Sync + 'static,
    ) -> &mut Self {
        let at = self.systems.iter().position(|s| s.name == before).unwrap_or(self.systems.len());
        self.systems.insert(at, System { name: name.into(), run: Box::new(f) });
        self
    }

    /// Inserts a system just after the one named `after` (or at the end if there is none).
    pub fn add_after(
        &mut self,
        after: &str,
        name: impl Into<String>,
        f: impl FnMut(&mut World) + Send + Sync + 'static,
    ) -> &mut Self {
        let at = self.systems.iter().position(|s| s.name == after).map_or(self.systems.len(), |i| i + 1);
        self.systems.insert(at, System { name: name.into(), run: Box::new(f) });
        self
    }

    /// Removes the named system; returns whether it was there. Lets a game replace a standard one.
    pub fn remove(&mut self, name: &str) -> bool {
        let n = self.systems.len() + self.last.len();
        self.systems.retain(|s| s.name != name);
        self.last.retain(|s| s.name != name);
        self.systems.len() + self.last.len() != n
    }

    pub fn names(&self) -> Vec<&str> {
        self.systems.iter().chain(&self.last).map(|s| s.name.as_str()).collect()
    }

    /// Advances time by one fixed tick and runs every system.
    pub fn step(&mut self, world: &mut World) {
        self.step_without(world, &[]);
    }

    /// [`Schedule::step`] without the systems named in `skip`. A tick that is run again to
    /// correct it (rollback) must not be heard again, so it leaves out the sound.
    pub fn step_without(&mut self, world: &mut World, skip: &[&str]) {
        let t = world.resource_or_default::<Time>();
        t.tick += 1;
        t.elapsed += t.dt as f64;
        self.times.clear();
        self.spans.clear();
        for (i, s) in self.systems.iter_mut().chain(&mut self.last).enumerate() {
            if skip.contains(&s.name.as_str()) {
                self.times.push(0.0);
                continue;
            }
            SPANS.with(|sp| sp.borrow_mut().clear());
            let started = web_time::Instant::now();
            (s.run)(world);
            self.times.push(started.elapsed().as_secs_f32() * 1000.0);
            SPANS.with(|sp| self.spans.extend(sp.borrow_mut().drain(..).map(|(n, ms)| (i, n, ms))));
        }
        world.bump_version();
    }

    /// Runs only the systems named, once, without moving time on: what [`Schedule::step_without`]
    /// left out.
    pub fn run_only(&mut self, world: &mut World, names: &[&str]) {
        for s in self.systems.iter_mut().chain(&mut self.last).filter(|s| names.contains(&s.name.as_str())) {
            (s.run)(world);
        }
    }

    /// The last tick's slowest systems, slowest first: name and milliseconds. For a host's
    /// slow-frame log, so a tick that runs long says which system took the time.
    pub fn slowest(&self, n: usize) -> Vec<(&str, f32)> {
        let mut all: Vec<(&str, f32)> =
            self.systems.iter().chain(&self.last).map(|s| s.name.as_str()).zip(self.times.iter().copied()).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(n);
        all
    }

    /// The last tick's slowest steps timed inside systems ([`span`]), slowest first, each named
    /// `system/step`; a step timed more than once in the tick is added up.
    pub fn slowest_spans(&self, n: usize) -> Vec<(String, f32)> {
        let names: Vec<&str> = self.systems.iter().chain(&self.last).map(|s| s.name.as_str()).collect();
        let mut all: Vec<(String, f32)> = Vec::new();
        for &(i, step, ms) in &self.spans {
            let name = format!("{}/{step}", names.get(i).copied().unwrap_or("?"));
            match all.iter_mut().find(|(n, _)| *n == name) {
                Some((_, t)) => *t += ms,
                None => all.push((name, ms)),
            }
        }
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(n);
        all
    }

    pub fn run_ticks(&mut self, world: &mut World, ticks: u64) {
        for _ in 0..ticks {
            self.step(world);
        }
    }
}

#[cfg(test)]
mod span_tests {
    use super::*;

    #[test]
    fn a_slow_tick_says_which_step_of_a_system_took_the_time() {
        let mut sched = Schedule::new();
        sched.add("quick", |_| {});
        sched.add("game", |_| {
            {
                let _t = span("layout");
                std::thread::sleep(std::time::Duration::from_millis(6));
            }
            for _ in 0..2 {
                let _t = span("input");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
        let mut w = World::new();
        sched.step(&mut w);
        let steps = sched.slowest_spans(5);
        assert_eq!(steps[0].0, "game/layout");
        assert!(steps[0].1 >= 6.0, "{steps:?}");
        assert_eq!(steps[1].0, "game/input");
        assert!(steps[1].1 >= 2.0, "a step timed twice is added up: {steps:?}");
        assert_eq!(sched.slowest(1)[0].0, "game");
        // The next tick starts afresh.
        sched.remove("game");
        sched.step(&mut w);
        assert!(sched.slowest_spans(5).is_empty());
    }
}
