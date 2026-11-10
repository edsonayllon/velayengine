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
}

impl Schedule {
    pub const fn new() -> Self {
        Schedule { systems: Vec::new() }
    }

    /// Adds a system to the end of the schedule. Systems run in the order they were added.
    pub fn add(&mut self, name: impl Into<String>, f: impl FnMut(&mut World) + Send + Sync + 'static) -> &mut Self {
        self.systems.push(System { name: name.into(), run: Box::new(f) });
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
        let n = self.systems.len();
        self.systems.retain(|s| s.name != name);
        self.systems.len() != n
    }

    pub fn names(&self) -> Vec<&str> {
        self.systems.iter().map(|s| s.name.as_str()).collect()
    }

    /// Advances time by one fixed tick and runs every system.
    pub fn step(&mut self, world: &mut World) {
        let t = world.resource_or_default::<Time>();
        t.tick += 1;
        t.elapsed += t.dt as f64;
        for s in &mut self.systems {
            (s.run)(world);
        }
        world.bump_version();
    }

    pub fn run_ticks(&mut self, world: &mut World, ticks: u64) {
        for _ in 0..ticks {
            self.step(world);
        }
    }
}
