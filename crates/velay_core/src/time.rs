/// Simulation time. The clock is fixed-step: every `step` advances by exactly `dt`, so the same
/// inputs always produce the same world, at any speed and on any machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Time {
    pub tick: u64,
    pub dt: f32,
    pub elapsed: f64,
}

impl Default for Time {
    fn default() -> Self {
        Time { tick: 0, dt: 1.0 / 60.0, elapsed: 0.0 }
    }
}

impl Time {
    pub fn with_hz(hz: f32) -> Self {
        Time { dt: 1.0 / hz, ..Default::default() }
    }
}
