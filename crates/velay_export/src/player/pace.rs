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
//!
//! It also rests. A game left open and untouched, whose scene isn't moving (a puzzle being
//! thought about, a menu), shows the same picture frame after frame; drawing it 60 times a second
//! is what warms a phone on a desk. So while the player says the game is at rest
//! ([`Pacer::set_rest`]) the rate is lower, and a touch brings the full rate straight back:
//! [`Rest::Untouched`] while the picture moves by itself (a view turning, an animation playing
//! out), [`Rest::Moving`] while only slow things move (water, drifting particles), [`Rest::Still`]
//! while the picture doesn't change at all, or only ticks (a clock's seconds: [`TICK_APART_S`]). A fast rate is for what moves under the player's
//! hand: untouched, a turning view at 60 is as smooth to the eye, keeps the device cooler, and
//! is never a try at 120 that fails in front of the player.

/// How the game is resting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rest {
    /// Untouched, and the scene moving: [`BASE_HZ`] (or less, where the device can show no
    /// more).
    Untouched,
    /// Untouched, the scene settled, but water or particles still move: film's 24 a second
    /// where the screen's rate is a multiple of it (120 Hz), else 30 (a 60 Hz screen would
    /// show 24 unevenly).
    Moving,
    /// Untouched and the picture the same frame after frame: [`STILL_HZ`].
    Still,
}

/// The rate while nothing on screen changes: the frames only keep the game ticking and ready.
pub const STILL_HZ: f32 = 10.0;

/// Untouched this long the game rests: at [`BASE_HZ`], and lower once the scene has been settled
/// as long.
pub const REST_AFTER_S: f64 = 2.0;

/// UI changes at least this far apart, over a scene that doesn't change, are a tick (a clock's
/// seconds) and leave the picture still. Closer together the UI is animating.
pub const TICK_APART_S: f64 = 0.5;

/// Decides when a game is at rest, for any host: from when the player last did something and
/// what the renderer said of each frame (`FrameStats::settled`, `unchanged`). Times are seconds
/// on any steady clock.
#[derive(Clone, Debug, Default)]
pub struct RestWatch {
    last_input: f64,
    settled_since: Option<f64>,
    unchanged_since: Option<f64>,
    /// When the UI over an unchanged scene last changed.
    ticked: Option<f64>,
}

impl RestWatch {
    /// The player did something (a touch, a key, the pointer moved): not at rest until
    /// [`REST_AFTER_S`] have passed.
    pub fn input(&mut self, now: f64) {
        self.last_input = now;
    }

    /// A frame was drawn: whether its scene was settled and its whole picture unchanged.
    /// Returns how the game rests now (`None`: at its full rate).
    ///
    /// `scene_unchanged` is the same of the picture under the screen UI
    /// (`FrameStats::scene_unchanged`).
    pub fn frame(&mut self, settled: bool, unchanged: bool, scene_unchanged: bool, now: f64) -> Option<Rest> {
        let ticks = scene_unchanged && !unchanged;
        let apart = !ticks || self.ticked.replace(now).is_none_or(|t| now - t >= TICK_APART_S);
        // A UI that animates is something moving by itself, not a slow thing over a settled scene.
        let settled = settled && apart;
        let unchanged = unchanged || (ticks && apart);
        for (on, since) in [(settled, &mut self.settled_since), (unchanged, &mut self.unchanged_since)] {
            if on {
                since.get_or_insert(now);
            } else {
                *since = None;
            }
        }
        let long = |since: Option<f64>| since.is_some_and(|t| now - t >= REST_AFTER_S);
        if now - self.last_input < REST_AFTER_S {
            None
        } else if long(self.unchanged_since) {
            Some(Rest::Still)
        } else if long(self.settled_since) {
            Some(Rest::Moving)
        } else {
            Some(Rest::Untouched)
        }
    }
}

impl Rest {
    /// Frames a second while resting so, on a device that can show `cap`.
    pub fn hz(self, cap: f32) -> f32 {
        match self {
            Rest::Untouched => BASE_HZ.min(cap),
            Rest::Still => STILL_HZ,
            Rest::Moving if (cap.round() as u32).is_multiple_of(24) => 24.0,
            Rest::Moving => 30.0,
        }
    }
}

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
    /// At rest: the rate is the rest's, and frames aren't judged.
    rest: Option<Rest>,
    /// Frames left unjudged in this window because the game's own work held them up
    /// ([`Pacer::frame_with_work`]); never more than the frames judged.
    excused: u32,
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
            rest: None,
            excused: 0,
        }
    }
}

impl Pacer {
    /// The rate to tick the game and show frames at now.
    pub fn rate(&self) -> f32 {
        match self.rest {
            // Pinned for measuring, rest doesn't lower it either: an untouched device can be
            // soaked at its fast rate.
            Some(r) if !self.pinned => r.hz(self.cap).min(self.rate),
            _ => self.rate,
        }
    }

    /// Whether the game is at rest ([`Pacer::set_rest`]).
    pub fn resting(&self) -> bool {
        self.rest.is_some()
    }

    /// The game is at rest (nothing touched, and the scene settled or the whole picture the
    /// same) or no longer is (`None`). Returns the new rate if that changes it. Coming out of
    /// rest, the first second isn't judged, as after any change of rate.
    pub fn set_rest(&mut self, rest: Option<Rest>, now: f64) -> Option<f32> {
        if rest == self.rest {
            return None;
        }
        let before = self.rate();
        self.rest = rest;
        if rest.is_none() {
            self.window = (0.0, 0, 0);
            self.excused = 0;
            self.bad = 0;
            self.settle_until = self.settle_until.max(now + SETTLE_CHANGE_S);
        }
        let after = self.rate();
        (after != before).then_some(after)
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
        // Compared with the rate before the cap moved: a rest's rate follows the cap too.
        let before = self.rate();
        self.cap = cap;
        if cap <= BASE_HZ || rose || self.rate > cap || self.pinned {
            self.go(cap, now, SETTLE_START_S, false);
        }
        let after = self.rate();
        (after != before).then_some(after)
    }

    /// The app came back from the background: the fast rate is given a fresh try (time away is
    /// time to cool), with its first seconds left unjudged.
    pub fn resumed(&mut self, now: f64) -> Option<f32> {
        self.wait = RETRY_FIRST_S;
        let changed = self.go(self.cap, now, SETTLE_START_S, false);
        self.settle_until = now + SETTLE_START_S;
        self.window = (0.0, 0, 0);
        self.excused = 0;
        self.bad = 0;
        changed
    }

    /// A frame was shown `interval` seconds after the one before. Returns the new rate when
    /// this frame changes it.
    pub fn frame(&mut self, interval: f32, now: f64) -> Option<f32> {
        self.frame_with_work(interval, 0.0, now)
    }

    /// [`Pacer::frame`], told how much of this frame the CPU was busy with work of the game's
    /// own (its ticks and drawing; seconds). A frame late because that ran longer than a frame
    /// (the game building a statue and its garden, 25 to 40 ms on an iPhone) isn't the device
    /// failing to keep the rate: the same stall drops frames at 60 too, and falling back only
    /// cost the fast rate for half a minute and more after (seen 2026-12-21: browsing statues,
    /// one every tenth of a second, gave it up, and the carving after ran at 60). So such frames
    /// aren't judged, however many, as long as they are the fewer: a second most of whose
    /// frames are held up so is a game that can't keep the rate (every frame's work too long)
    /// and counts against it.
    pub fn frame_with_work(&mut self, interval: f32, work: f32, now: f64) -> Option<f32> {
        let period = 1.0 / self.rate.max(1.0);
        if work > period && self.rate > BASE_HZ && self.excused <= self.window.1 {
            self.excused += 1;
            return None;
        }
        self.judge(interval, now)
    }

    fn judge(&mut self, interval: f32, now: f64) -> Option<f32> {
        if self.cap <= BASE_HZ || self.pinned || self.rest.is_some() {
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
            self.excused = 0;
            return None;
        }
        let period = 1.0 / self.rate;
        self.window.0 += interval;
        self.window.1 += 1;
        self.window.2 += (interval > period * LATE_PERIODS) as u32;
        if self.window.0 < WINDOW_S {
            return None;
        }
        self.excused = 0;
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
        self.excused = 0;
        self.bad = 0;
        self.held = 0.0;
        self.trial = trial;
        self.retried = false;
        self.settle_until = now + settle;
        if rate == self.rate {
            return None;
        }
        let before = self.rate();
        self.rate = rate;
        // At rest the rate shown stays the rest's: the new one is taken up on waking.
        (self.rate() != before).then_some(self.rate())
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

    /// A puzzle being thought about, its clock running: the seconds don't wake it, an animation does.
    #[test]
    fn a_clock_ticking_over_a_still_scene_rests_as_still_and_an_animation_wakes_it() {
        let mut w = RestWatch::default();
        w.input(0.0);
        let mut rest = None;
        let mut second = 0;
        for i in 0..100 {
            let now = 0.1 * i as f64;
            let ticked = now as u32 != second;
            second = now as u32;
            rest = w.frame(true, !ticked, true, now);
        }
        assert_eq!(rest, Some(Rest::Still));
        // A panel sliding in changes the UI every frame: awake by its second frame.
        w.frame(true, false, true, 10.2);
        assert_eq!(w.frame(true, false, true, 10.3), Some(Rest::Untouched));
    }

    #[test]
    fn a_stall_of_the_games_own_doesnt_give_up_the_fast_rate() {
        let (mut p, mut now) = fast();
        now += SETTLE_START_S + 0.01;
        // Two seconds running, each with two frames held up 37 ms by a tick that long (a statue's
        // block built): without the excuse, each second shows fewer than 96% of its frames.
        for _ in 0..2 {
            for n in 0..118 {
                let (dt, work) = if n % 59 == 0 { (0.037, 0.036) } else { (FAST, 0.0005) };
                now += dt as f64;
                assert_eq!(p.frame_with_work(dt, work, now), None, "fell back over the game's own stall");
            }
        }
        assert_eq!(p.falls(), 0);
        // The same frames with no word on the work: two bad seconds, and it falls back.
        let mut fell = false;
        for _ in 0..3 {
            for n in 0..118 {
                let dt = if n % 59 == 0 { 0.037 } else { FAST };
                now += dt as f64;
                fell |= p.frame(dt, now) == Some(BASE_HZ);
            }
        }
        assert!(fell, "a stall it isn't told about counts");
    }

    #[test]
    fn browsing_statues_a_tenth_of_a_second_apart_keeps_the_fast_rate() {
        let (mut p, mut now) = fast();
        now += SETTLE_START_S + 0.01;
        // Five seconds of a 30 ms stall (a statue and its garden built) every tenth frame, the
        // frames between on time: an iPhone on 2026-12-21 gave 120 up over this.
        for n in 0..600u32 {
            let (dt, work) = if n % 10 == 0 { (0.031, 0.030) } else { (FAST, 0.003) };
            now += dt as f64;
            assert_eq!(p.frame_with_work(dt, work, now), None, "fell back while browsing, frame {n}");
        }
        assert_eq!(p.falls(), 0);
    }

    #[test]
    fn a_game_whose_ticks_never_fit_the_fast_rate_still_falls_back() {
        let (mut p, mut now) = fast();
        now += SETTLE_START_S + 0.01;
        let mut fell = false;
        // Every tick 12 ms: each frame late, far more than the few a second that are excused.
        for _ in 0..400 {
            now += 0.0125;
            fell |= p.frame_with_work(0.0125, 0.012, now) == Some(BASE_HZ);
        }
        assert!(fell);
    }

    fn fast() -> (Pacer, f64) {
        let mut p = Pacer::default();
        assert_eq!(p.set_cap(120.0, 0.0), Some(120.0));
        (p, 0.0)
    }

    #[test]
    fn rest_comes_after_two_quiet_seconds_and_goes_at_once() {
        let mut w = RestWatch::default();
        w.input(0.0);
        // Settled, but touched too recently.
        assert_eq!(w.frame(true, false, false, 1.0), None);
        assert_eq!(w.frame(true, false, false, 2.5), Some(Rest::Untouched), "settled since 1.0: not yet two seconds");
        assert_eq!(w.frame(true, false, false, 3.1), Some(Rest::Moving));
        assert_eq!(w.frame(true, true, true, 3.2), Some(Rest::Moving), "unchanged only since 3.2");
        assert_eq!(w.frame(true, true, true, 5.3), Some(Rest::Still));
        // Something moves: back up to 60 on that frame, not to the fast rate, since nobody is
        // touching it.
        assert_eq!(w.frame(false, false, false, 5.4), Some(Rest::Untouched));
        assert_eq!(w.frame(true, true, true, 6.0), Some(Rest::Untouched));
        // A touch, with everything still.
        assert_eq!(w.frame(true, true, true, 8.1), Some(Rest::Still));
        w.input(8.2);
        assert_eq!(w.frame(true, true, true, 8.3), None);
        assert_eq!(w.frame(true, true, true, 10.3), Some(Rest::Still));
        // A view that turns by itself, untouched: never settled, held at 60.
        w.input(20.0);
        assert_eq!(w.frame(false, false, false, 21.0), None);
        assert_eq!(w.frame(false, false, false, 22.1), Some(Rest::Untouched));
        assert_eq!(w.frame(false, false, false, 60.0), Some(Rest::Untouched));
    }

    #[test]
    fn untouched_a_fast_rate_shows_sixty_and_never_tries_again() {
        let (mut p, mut now) = fast();
        assert!(run(&mut p, &mut now, 5.0, FAST, 0).is_empty());
        assert_eq!(p.set_rest(Some(Rest::Untouched), now), Some(60.0));
        // A minute of a view turning by itself: no try at 120, nothing given up.
        assert!(run(&mut p, &mut now, 60.0, 1.0 / 60.0, 0).is_empty());
        assert_eq!(p.falls(), 0);
        // A touch: the fast rate at once.
        assert_eq!(p.set_rest(None, now), Some(120.0));
        // A device that can show only 30 rests no higher than that.
        assert_eq!(Rest::Untouched.hz(30.0), 30.0);
    }

    #[test]
    fn rest_lowers_the_rate_and_a_touch_brings_it_back() {
        let (mut p, mut now) = (Pacer::default(), 0.0);
        // A 60 Hz screen rests at 30, not an uneven 24.
        assert_eq!(p.set_rest(Some(Rest::Moving), now), Some(30.0));
        assert_eq!(p.set_rest(Some(Rest::Moving), now), None);
        // Frames at the resting rate are not judged as late ones.
        assert!(run(&mut p, &mut now, 10.0, 1.0 / 30.0, 0).is_empty());
        assert_eq!(p.set_rest(Some(Rest::Still), now), Some(STILL_HZ));
        assert!(run(&mut p, &mut now, 10.0, 1.0 / STILL_HZ, 0).is_empty());
        assert_eq!(p.set_rest(None, now), Some(60.0));
        assert_eq!((p.rate(), p.falls()), (60.0, 0));
    }

    #[test]
    fn a_fast_rate_rests_and_wakes_to_where_it_was() {
        let (mut p, mut now) = fast();
        assert!(run(&mut p, &mut now, 5.0, FAST, 0).is_empty());
        // A 120 Hz screen shows 24 evenly.
        assert_eq!(p.set_rest(Some(Rest::Moving), now), Some(24.0));
        // Long at rest: neither given up nor tried again.
        assert!(run(&mut p, &mut now, 120.0, 1.0 / 24.0, 0).is_empty());
        // The cap falling while at rest is kept for waking (and the rest's rate follows it).
        assert_eq!(p.set_cap(60.0, now), Some(30.0));
        assert_eq!(p.rate(), 30.0);
        assert_eq!(p.set_rest(None, now), Some(60.0));
        assert_eq!(p.set_cap(120.0, now), Some(120.0));
        // Waking isn't judged on its first second, a slow one doesn't count.
        assert!(run(&mut p, &mut now, 0.5, 1.0 / 30.0, 0).is_empty());
        assert_eq!((p.rate(), p.falls()), (120.0, 0));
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
        // Nor does rest lower it: a pinned device is soaked at the cap untouched.
        p.set_rest(Some(Rest::Untouched), now);
        assert_eq!(p.rate(), 120.0);
        p.set_rest(Some(Rest::Still), now);
        assert_eq!(p.rate(), 120.0);
    }
}
