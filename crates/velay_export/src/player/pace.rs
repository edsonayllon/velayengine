//! Holding a frame rate above 60 only while the device holds it.
//!
//! A game that asks for 120 frames a second (`export.max_fps`) gets them on a cool phone and
//! not on a warm one, which slows its GPU by up to half. Frames that come at 85 or 100 a second
//! land unevenly on a 120 Hz screen, and look worse than a steady 60. So the player watches how
//! the frames are coming and, when the fast rate isn't held, falls back to 60: it ticks the game
//! 60 times a second and asks the host to show 60. Whether the fast rate *would* hold can't be
//! told from 60 (a device with time to spare slows itself down to match), so it is tried again
//! after a while, and the wait doubles each time the try fails.
//!
//! [`Pacer`] is that decision and nothing else: it is given each frame's interval and the time,
//! and says when the rate changes. The host says the most the device can show now
//! ([`Pacer::set_cap`]: the screen's rate, less in Low Power Mode or when the device is hot).

/// The rate fallen back to, and the rate of a host that never asked for more.
pub const BASE_HZ: f32 = 60.0;
/// Frames are judged a second at a time.
const WINDOW_S: f32 = 1.0;
/// A frame that took over this many of its periods missed a refresh.
const LATE_PERIODS: f32 = 1.5;
/// A second holds the rate if no more than this share of its frames were late and it showed at
/// least this share of the frames asked for. Measured on an iPhone 17 Pro asked for 120: where
/// the rate held, at most 2% of frames were late and 118 or more were shown; where it didn't,
/// either 4 to 20% were late (frames mostly on time, with stutters) or under 105 were shown
/// (every frame a little long, few of them "late"). Both ways have to be caught.
const MAX_LATE: f32 = 0.04;
const MIN_SHOWN: f32 = 0.96;
/// Seconds in a row that must fail before the rate is given up: a statue loading or a shader
/// built on first use makes one bad second, not two.
const BAD_SECONDS: u32 = 2;
/// Not judged: the first seconds after starting or coming back from the background, and the
/// first after a change of rate, while the display settles.
const SETTLE_START_S: f64 = 3.0;
const SETTLE_CHANGE_S: f64 = 1.0;
/// A gap this long is the app held up or away, not a frame.
const GAP_S: f32 = 0.25;
/// How long after falling back the fast rate is tried again: this long at first, and twice as
/// long, up to the most, each time a try is given up before it has held for `HELD_S` (a phone on
/// the edge holds a try for ten seconds, warms up and loses it: without the longer wait that
/// would come round every half minute). A try that holds that long starts the count over.
const RETRY_FIRST_S: f64 = 30.0;
const RETRY_MOST_S: f64 = 600.0;
const HELD_S: f32 = 60.0;

/// Decides the frame rate from how the frames are coming. Times are seconds on any steady clock.
#[derive(Clone, Debug)]
pub struct Pacer {
    /// The most the device can show now, as the host says.
    cap: f32,
    /// The rate asked for now: `cap`, or `BASE_HZ` after falling back.
    rate: f32,
    /// Held at `cap` whatever the frames do (for measuring).
    pinned: bool,
    /// Frames aren't judged before this time.
    settle_until: f64,
    /// This second so far: its length, its frames, and how many were late.
    window: (f32, u32, u32),
    /// Seconds in a row that failed, and seconds held since the rate last went up.
    bad: u32,
    held: f32,
    /// The rate was just tried again: one bad second ends the try.
    trial: bool,
    /// The rate now held was taken up as a try after falling back (not at the start, on coming
    /// back from the background, or when the host raised its cap).
    retried: bool,
    /// When to try the fast rate again, and how long the wait is now.
    retry_at: f64,
    wait: f64,
    /// Times the rate has been given up.
    falls: u32,
}

impl Default for Pacer {
    fn default() -> Self {
        Pacer {
            cap: BASE_HZ,
            rate: BASE_HZ,
            pinned: false,
            settle_until: 0.0,
            window: (0.0, 0, 0),
            bad: 0,
            held: 0.0,
            trial: false,
            retried: false,
            retry_at: 0.0,
            wait: RETRY_FIRST_S,
            falls: 0,
        }
    }
}

impl Pacer {
    /// The rate to tick the game and show frames at now.
    pub fn rate(&self) -> f32 {
        self.rate
    }

    /// The most the host said the device can show.
    pub fn cap(&self) -> f32 {
        self.cap
    }

    /// How many times the fast rate has been given up.
    pub fn falls(&self) -> u32 {
        self.falls
    }

    /// Holds the rate at the cap whatever the frames do, so a device can be measured at it.
    pub fn pin(&mut self, pinned: bool) {
        self.pinned = pinned;
        if pinned {
            self.rate = self.cap;
        }
    }

    /// The host says the most the device can show from now on: its screen's rate, or 60 while
    /// it is in Low Power Mode or hot. Returns the new rate if that changes it. A cap that
    /// rises is taken up at once: what held the device back has gone.
    pub fn set_cap(&mut self, hz: f32, now: f64) -> Option<f32> {
        let cap = if hz.is_finite() { hz.clamp(BASE_HZ, 240.0) } else { BASE_HZ };
        if cap == self.cap {
            return None;
        }
        let rose = cap > self.cap;
        self.cap = cap;
        if cap <= BASE_HZ || rose || self.rate > cap || self.pinned {
            return self.go(cap, now, SETTLE_START_S, false);
        }
        None
    }

    /// The app came back from the background: the fast rate is given a fresh try (time away is
    /// time to cool), with its first seconds left unjudged.
    pub fn resumed(&mut self, now: f64) -> Option<f32> {
        self.wait = RETRY_FIRST_S;
        let changed = self.go(self.cap, now, SETTLE_START_S, false);
        self.settle_until = now + SETTLE_START_S;
        self.window = (0.0, 0, 0);
        self.bad = 0;
        changed
    }

    /// A frame was shown `interval` seconds after the one before. Returns the new rate when
    /// this frame changes it.
    pub fn frame(&mut self, interval: f32, now: f64) -> Option<f32> {
        if self.cap <= BASE_HZ || self.pinned {
            return None;
        }
        if self.rate <= BASE_HZ {
            // Fallen back: nothing at 60 says whether more would hold, so try when the wait is up.
            if now < self.retry_at {
                return None;
            }
            let up = self.go(self.cap, now, SETTLE_CHANGE_S, true);
            self.retried = true;
            return up;
        }
        if now < self.settle_until {
            return None;
        }
        if !(interval > 0.0 && interval < GAP_S) {
            self.window = (0.0, 0, 0);
            return None;
        }
        let period = 1.0 / self.rate;
        self.window.0 += interval;
        self.window.1 += 1;
        self.window.2 += (interval > period * LATE_PERIODS) as u32;
        if self.window.0 < WINDOW_S {
            return None;
        }
        let (seconds, frames, late) = std::mem::take(&mut self.window);
        let shown = frames as f32 / seconds / self.rate;
        if shown >= MIN_SHOWN && late as f32 <= frames as f32 * MAX_LATE {
            self.bad = 0;
            self.trial = false;
            self.held += seconds;
            return None;
        }
        self.bad += 1;
        if self.bad < if self.trial { 1 } else { BAD_SECONDS } {
            return None;
        }
        // Given up. A try that didn't last waits twice as long for the next.
        self.wait =
            if self.retried && self.held < HELD_S { (self.wait * 2.0).min(RETRY_MOST_S) } else { RETRY_FIRST_S };
        self.retry_at = now + self.wait;
        self.falls += 1;
        self.go(BASE_HZ, now, SETTLE_CHANGE_S, false)
    }

    fn go(&mut self, rate: f32, now: f64, settle: f64, trial: bool) -> Option<f32> {
        self.window = (0.0, 0, 0);
        self.bad = 0;
        self.held = 0.0;
        self.trial = trial;
        self.retried = false;
        self.settle_until = now + settle;
        if rate == self.rate {
            return None;
        }
        self.rate = rate;
        Some(rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `seconds` of frames `interval` apart, every `late_every`th one taking two periods
    /// (0: none), and returns the rate changes with their times.
    fn run(p: &mut Pacer, now: &mut f64, seconds: f64, interval: f32, late_every: u32) -> Vec<(f64, f32)> {
        let (end, mut n, mut out) = (*now + seconds, 0u32, Vec::new());
        while *now < end {
            n += 1;
            let dt = if late_every > 0 && n % late_every == 0 { interval * 2.0 } else { interval };
            *now += dt as f64;
            if let Some(rate) = p.frame(dt, *now) {
                out.push((*now, rate));
            }
        }
        out
    }

    const FAST: f32 = 1.0 / 120.0;

    fn fast() -> (Pacer, f64) {
        let mut p = Pacer::default();
        assert_eq!(p.set_cap(120.0, 0.0), Some(120.0));
        (p, 0.0)
    }

    #[test]
    fn a_host_that_asks_for_sixty_is_left_alone() {
        let (mut p, mut now) = (Pacer::default(), 0.0);
        assert_eq!(p.rate(), 60.0);
        // However the frames come.
        assert!(run(&mut p, &mut now, 20.0, 1.0 / 40.0, 3).is_empty());
        assert_eq!((p.rate(), p.falls()), (60.0, 0));
    }

    #[test]
    fn a_rate_that_holds_is_kept() {
        let (mut p, mut now) = fast();
        // On time, with the odd late frame (1 in 100) a holding phone still shows.
        assert!(run(&mut p, &mut now, 120.0, FAST, 100).is_empty());
        assert_eq!((p.rate(), p.falls()), (120.0, 0));
    }

    #[test]
    fn stutters_at_the_right_pace_give_the_rate_up() {
        // Most frames on time and one in eight late: 104 a second with 12% late, as a warm
        // phone showed.
        let (mut p, mut now) = fast();
        let changes = run(&mut p, &mut now, 10.0, FAST, 8);
        assert_eq!(changes.len(), 1, "{changes:?}");
        assert!(
            changes[0].1 == 60.0 && changes[0].0 > 3.0 && changes[0].0 < 6.5,
            "after settling and two bad seconds: {changes:?}"
        );
        assert_eq!(p.falls(), 1);
    }

    #[test]
    fn frames_that_are_all_a_little_long_give_the_rate_up() {
        // Every frame 12 ms: 83 a second and not one of them "late".
        let (mut p, mut now) = fast();
        let changes = run(&mut p, &mut now, 10.0, 0.012, 0);
        assert_eq!(changes.iter().map(|c| c.1).collect::<Vec<_>>(), [60.0], "{changes:?}");
    }

    #[test]
    fn one_bad_second_is_a_hitch_not_a_verdict() {
        let (mut p, mut now) = fast();
        assert!(run(&mut p, &mut now, 5.0, FAST, 0).is_empty());
        // A statue loads: a second of long frames, and a stall that isn't a frame at all.
        assert!(run(&mut p, &mut now, 0.9, 0.03, 0).is_empty());
        now += 0.6;
        assert_eq!(p.frame(0.6, now), None);
        assert!(run(&mut p, &mut now, 20.0, FAST, 0).is_empty());
        assert_eq!((p.rate(), p.falls()), (120.0, 0));
    }

    #[test]
    fn the_first_seconds_are_not_judged() {
        let (mut p, mut now) = fast();
        // Shaders compiling: nothing on time for two and a half seconds, then fine.
        assert!(run(&mut p, &mut now, 2.5, 0.04, 0).is_empty());
        assert!(run(&mut p, &mut now, 10.0, FAST, 0).is_empty());
        assert_eq!(p.rate(), 120.0);
    }

    #[test]
    fn it_tries_again_and_waits_longer_each_time_the_try_fails() {
        let (mut p, mut now) = fast();
        let fell = run(&mut p, &mut now, 10.0, 0.012, 0)[0].0;
        // At 60 nothing changes until the wait is up; then 120 is tried, fails within a couple
        // of seconds, and the next wait is twice as long.
        let mut ups = Vec::new();
        let mut downs = vec![fell];
        for _ in 0..3 {
            // At 60 the frames come at 60 until the try...
            loop {
                now += 1.0 / 60.0;
                if let Some(rate) = p.frame(1.0 / 60.0, now) {
                    assert_eq!(rate, 120.0);
                    ups.push(now);
                    break;
                }
            }
            // ...which the device still can't hold.
            let back = run(&mut p, &mut now, 10.0, 0.012, 0);
            assert_eq!(back[0].1, 60.0);
            assert!(back[0].0 - ups.last().unwrap() < 2.6, "a failed try is over in about two seconds: {back:?}");
            downs.push(back[0].0);
        }
        let waits: Vec<f64> = ups.iter().zip(&downs).map(|(up, down)| up - down).collect();
        assert!(
            (waits[0] - 30.0).abs() < 0.1 && (waits[1] - 60.0).abs() < 0.1 && (waits[2] - 120.0).abs() < 0.1,
            "{waits:?}"
        );
        assert_eq!(p.falls(), 4);

        // A try that holds is kept, and after a minute of holding the failures are forgotten.
        loop {
            now += 1.0 / 60.0;
            if p.frame(1.0 / 60.0, now).is_some() {
                break;
            }
        }
        assert!(run(&mut p, &mut now, 90.0, FAST, 0).is_empty());
        assert_eq!(p.rate(), 120.0);
        let down = run(&mut p, &mut now, 10.0, 0.012, 0)[0].0;
        loop {
            now += 1.0 / 60.0;
            if p.frame(1.0 / 60.0, now).is_some() {
                break;
            }
        }
        assert!((now - down - 30.0).abs() < 0.1, "back to the first wait: {}", now - down);
    }

    #[test]
    fn a_try_that_holds_a_while_and_then_fails_still_waits_longer() {
        // A phone on the edge: each try holds for ten seconds, then the heat of it tells.
        let (mut p, mut now) = fast();
        let mut down = run(&mut p, &mut now, 10.0, 0.012, 0)[0].0;
        let mut waits = Vec::new();
        for _ in 0..3 {
            loop {
                now += 1.0 / 60.0;
                if p.frame(1.0 / 60.0, now).is_some() {
                    break;
                }
            }
            waits.push(now - down);
            assert!(run(&mut p, &mut now, 10.0, FAST, 0).is_empty());
            down = run(&mut p, &mut now, 10.0, 0.012, 0)[0].0;
        }
        assert!(
            (waits[0] - 30.0).abs() < 0.1 && (waits[1] - 60.0).abs() < 0.1 && (waits[2] - 120.0).abs() < 0.1,
            "{waits:?}"
        );
    }

    #[test]
    fn the_wait_has_a_most() {
        let (mut p, mut now) = fast();
        run(&mut p, &mut now, 10.0, 0.012, 0);
        let mut last_wait = 0.0;
        for _ in 0..8 {
            let down = now;
            loop {
                now += 1.0 / 60.0;
                if p.frame(1.0 / 60.0, now).is_some() {
                    break;
                }
            }
            last_wait = now - down;
            run(&mut p, &mut now, 3.0, 0.012, 0);
        }
        assert!(last_wait <= 600.5 && last_wait > 590.0, "{last_wait}");
    }

    #[test]
    fn the_host_caps_the_rate_and_lifting_the_cap_takes_it_up_at_once() {
        let (mut p, mut now) = fast();
        assert!(run(&mut p, &mut now, 5.0, FAST, 0).is_empty());
        // Low Power Mode: the screen shows 60, so the game is ticked 60 and nothing is retried.
        assert_eq!(p.set_cap(60.0, now), Some(60.0));
        assert!(run(&mut p, &mut now, 900.0, 1.0 / 60.0, 0).is_empty());
        assert_eq!((p.rate(), p.falls()), (60.0, 0));
        // Switched off again.
        assert_eq!(p.set_cap(120.0, now), Some(120.0));
        assert!(run(&mut p, &mut now, 5.0, FAST, 0).is_empty());
        // The same after falling back: a cap that drops and rises starts afresh.
        run(&mut p, &mut now, 10.0, 0.012, 0);
        assert_eq!(p.rate(), 60.0);
        assert_eq!(p.set_cap(60.0, now), None);
        assert_eq!(p.set_cap(120.0, now), Some(120.0));
        // Nonsense from a host counts as 60.
        assert_eq!(p.set_cap(f32::NAN, now), Some(60.0));
    }

    #[test]
    fn coming_back_from_the_background_tries_the_fast_rate() {
        let (mut p, mut now) = fast();
        run(&mut p, &mut now, 10.0, 0.012, 0);
        assert_eq!(p.rate(), 60.0);
        now += 5.0;
        assert_eq!(p.resumed(now), Some(120.0));
        // Its first seconds back aren't judged, and it holds.
        assert!(run(&mut p, &mut now, 2.5, 0.03, 0).is_empty());
        assert!(run(&mut p, &mut now, 10.0, FAST, 0).is_empty());
        // Resuming at the fast rate changes nothing.
        assert_eq!(p.resumed(now), None);
    }

    #[test]
    fn pinned_it_stays_at_the_cap() {
        let (mut p, mut now) = fast();
        p.pin(true);
        assert!(run(&mut p, &mut now, 30.0, 0.012, 0).is_empty());
        assert_eq!((p.rate(), p.falls()), (120.0, 0));
    }
}
