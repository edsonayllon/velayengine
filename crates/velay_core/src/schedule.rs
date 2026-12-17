use crate::time::Time;
use crate::world::World;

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
}

impl Schedule {
    pub const fn new() -> Self {
        Schedule { systems: Vec::new(), last: Vec::new(), times: Vec::new() }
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
        let t = world.resource_or_default::<Time>();
        t.tick += 1;
        t.elapsed += t.dt as f64;
        self.times.clear();
        for s in self.systems.iter_mut().chain(&mut self.last) {
            let started = web_time::Instant::now();
            (s.run)(world);
            self.times.push(started.elapsed().as_secs_f32() * 1000.0);
        }
        world.bump_version();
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

    pub fn run_ticks(&mut self, world: &mut World, ticks: u64) {
        for _ in 0..ticks {
            self.step(world);
        }
    }
}
