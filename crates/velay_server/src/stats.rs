//! Per-method latency statistics, reported by `perf.stats` and `engine.status`.
//!
//! Each method keeps its call count, error count and a ring of the most recent latencies, so
//! percentiles describe current behaviour rather than the whole uptime.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

/// How many recent samples each method keeps for percentiles.
const WINDOW: usize = 4096;
/// Upper bound on tracked method names, so garbage method names can't grow the map forever.
const MAX_METHODS: usize = 256;

#[derive(Default)]
struct Series {
    count: u64,
    errors: u64,
    /// Recent latencies in microseconds, used as a ring once full.
    ring: Vec<u32>,
    next: usize,
}

impl Series {
    fn push(&mut self, us: u32) {
        if self.ring.len() < WINDOW {
            self.ring.push(us);
        } else {
            self.ring[self.next] = us;
            self.next = (self.next + 1) % WINDOW;
        }
    }

    fn summary(&self) -> Value {
        let mut v = self.ring.clone();
        v.sort_unstable();
        let pct = |q: f64| -> f64 {
            if v.is_empty() {
                return 0.0;
            }
            let i = ((v.len() - 1) as f64 * q).floor() as usize;
            round3(v[i] as f64 / 1000.0)
        };
        json!({
            "count": self.count,
            "errors": self.errors,
            "p50_ms": pct(0.5),
            "p90_ms": pct(0.9),
            "p99_ms": pct(0.99),
            "max_ms": pct(1.0),
        })
    }
}

/// Latency statistics for every engine method called so far.
#[derive(Default)]
pub struct Stats {
    methods: Mutex<BTreeMap<String, Series>>,
}

impl Stats {
    /// Records one call of `method` that took `elapsed` and succeeded (`ok`) or failed.
    pub fn record(&self, method: &str, elapsed: Duration, ok: bool) {
        let us = elapsed.as_micros().min(u32::MAX as u128) as u32;
        let mut m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        if !m.contains_key(method) && m.len() >= MAX_METHODS {
            return;
        }
        let s = m.entry(method.to_string()).or_default();
        s.count += 1;
        if !ok {
            s.errors += 1;
        }
        s.push(us);
    }

    /// `{method: {count, errors, p50_ms, p90_ms, p99_ms, max_ms}}` for every method called.
    pub fn report(&self) -> Value {
        let m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        Value::Object(m.iter().map(|(k, s)| (k.clone(), s.summary())).collect())
    }

    /// The `q` quantile (0..1) of `method`'s recent latencies in milliseconds.
    pub fn quantile_ms(&self, method: &str, q: f64) -> Option<f64> {
        let m = self.methods.lock().unwrap_or_else(|e| e.into_inner());
        let s = m.get(method)?;
        let mut v = s.ring.clone();
        if v.is_empty() {
            return None;
        }
        v.sort_unstable();
        Some(v[((v.len() - 1) as f64 * q).floor() as usize] as f64 / 1000.0)
    }
}

/// Rounds to three decimals, which keeps reports short.
pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
