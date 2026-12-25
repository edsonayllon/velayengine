//! A match between pretend players over a pretend network, faster than real time and the same every
//! run: whether a game stays in step, and what rollback costs it, without a second machine.

use crate::link::{PretendNet, Weather};
use crate::session::{Netplay, Rules, Status};
use crate::wire::MAX_SEATS;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::time::Duration;
use velay_core::history::diff_ops;
use velay_core::{AssetRoot, Game, Input, Op, Schedule, World};

/// What to try.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Trial {
    pub players: u8,
    /// How long the match lasts, in ticks (60 a second).
    pub ticks: u32,
    /// Ticks each player's input is held back.
    pub delay: u32,
    pub network: Weather,
    /// Picks what the players press.
    pub seed: u64,
}

impl Default for Trial {
    fn default() -> Self {
        Trial { players: 2, ticks: 1200, delay: 2, network: Weather::default(), seed: 1 }
    }
}

/// How it went.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    /// Every machine had the same world at every check.
    pub in_sync: bool,
    /// How many times the machines' worlds were compared.
    pub checks: u32,
    /// The first difference found: the tick, and up to twenty components that differ, as
    /// `entity.Component`. Look at the systems that write them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_difference: Option<Difference>,
    /// How the match stopped before its time, if it did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<String>,
    /// Each player's view of the match.
    pub players: Vec<Status>,
    /// Kilobytes a second each player sends, on average, with the world sent at the start.
    pub sent_kb_per_s: f32,
    /// What a tick costs one machine in milliseconds, corrections included. Over 16.7 the game
    /// can't keep up.
    pub tick_ms_average: f32,
    pub tick_ms_worst: f32,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Difference {
    pub tick: u32,
    pub components: Vec<String>,
}

struct Player {
    net: Netplay,
    world: World,
    schedule: Schedule,
}

/// Plays `trial` with `game` from `world` (set up, before its first tick). `press` gives each
/// player's input for each frame; [`wander`] plays without a plan.
pub fn run(
    game: Game,
    world: &World,
    trial: &Trial,
    mut press: impl FnMut(u8, u32) -> Input,
) -> Result<Report, String> {
    if !(2..=MAX_SEATS as u8).contains(&trial.players) || trial.ticks > 1_000_000 || trial.delay > 60 {
        return Err(format!("a trial takes 2 to {MAX_SEATS} players, up to 1000000 ticks and a delay of up to 60"));
    }
    let address = |p: u8| SocketAddr::from(([10, 0, 0, p + 1], crate::PORT));
    let air = PretendNet::new(trial.network, trial.seed);
    let rules = Rules { seats: trial.players, delay: trial.delay, check_every: 10, ..Default::default() };
    let mut players = Vec::new();
    for p in 0..trial.players {
        // (A copy leaves the world's resources behind, and models and words are found by this one.)
        let root = world.resource::<AssetRoot>().cloned();
        let mut world = world.save_state();
        if let Some(root) = root {
            world.insert_resource(root);
        }
        let mut net = Netplay::new(game.name, &world);
        net.keep_checked = true;
        let link = Box::new(air.link(address(p)));
        match p {
            0 => net.host_on(link, rules.clone())?,
            _ => net.join_on(link, address(0), rules.clone())?,
        }
        players.push(Player { net, world, schedule: (game.schedule)() });
    }

    let mut report = Report { in_sync: true, ..Default::default() };
    let (mut frame, mut worst, mut spent, mut ran) = (0u32, 0.0f32, 0.0f64, 0u64);
    let mut compared = 0;
    // The worlds of the last few checks, by player.
    let mut kept: Vec<Vec<(u32, World)>> = (0..trial.players).map(|_| Vec::new()).collect();
    // Half as long again, and a while to meet, is ample unless the match has stopped.
    let most = trial.ticks + trial.ticks / 2 + 1800;
    let done = |p: &Player| p.net.status().rollback.ticks >= trial.ticks as u64;
    while frame < most && !players.iter().all(done) {
        frame += 1;
        air.set_time(Duration::from_secs_f64(frame as f64 / 60.0));
        for (i, p) in players.iter_mut().enumerate() {
            // Not all at the same moment, as no two machines are.
            let now = Duration::from_secs_f64((frame as f64 + i as f64 / trial.players as f64) / 60.0);
            let input = press(i as u8, frame);
            let started = web_time::Instant::now();
            let was = p.net.in_match();
            let ran_now = p.net.tick_at(now, &mut p.world, &mut p.schedule, input);
            if was && !p.net.in_match() {
                report.stopped = Some(why_ended(&p.world));
            } else if was && ran_now > 0 {
                let ms = started.elapsed().as_secs_f32() * 1000.0;
                (worst, spent, ran) = (worst.max(ms), spent + ms as f64, ran + ran_now as u64);
            }
            if let Some((t, w)) = p.net.rollback().and_then(|r| r.keep_checked.as_ref()?.as_ref())
                && kept[i].last().is_none_or(|(last, _)| last != t)
            {
                kept[i].push((*t, w.save_state()));
            }
        }
        if report.stopped.is_some() {
            break;
        }
        // Compare every check that all of them have reached.
        while let Some(t) = kept[0].iter().map(|(t, _)| *t).find(|t| *t >= compared)
            && kept.iter().all(|k| k.last().is_some_and(|(last, _)| *last >= t))
        {
            compared = t + 1;
            let at: Vec<&World> = kept.iter().filter_map(|k| k.iter().find(|(x, _)| *x == t).map(|(_, w)| w)).collect();
            report.checks += (at.len() == kept.len()) as u32;
            if let Some(other) = at.iter().skip(1).find(|w| w.hash() != at[0].hash()) {
                report.in_sync = false;
                report.first_difference = Some(Difference { tick: t, components: differing(at[0], other) });
            }
            kept.iter_mut().for_each(|k| k.retain(|(x, _)| *x > t));
            if !report.in_sync {
                break;
            }
        }
        if !report.in_sync {
            break;
        }
    }
    report.players = players.iter().map(|p| p.net.status()).collect();
    if report.in_sync && report.stopped.is_none() && !players.iter().all(done) {
        report.stopped = Some("the match fell far behind: too much is lost on the way".into());
    }
    let seconds = frame as f32 / 60.0;
    report.sent_kb_per_s = air.sent().1 as f32 / 1024.0 / seconds.max(0.1) / trial.players as f32;
    report.tick_ms_average = (spent / ran.max(1) as f64) as f32;
    report.tick_ms_worst = worst;
    Ok(report)
}

fn why_ended(world: &World) -> String {
    let events = world.resource::<velay_sim::Events>();
    let last = events.and_then(|e| e.events.iter().rev().find(|e| e.kind == "netplay_ended"));
    last.map_or_else(|| "it ended".into(), |e| format!("{}: {}", e.data["reason"], e.data["message"]))
}

/// What differs between two worlds, by name.
fn differing(a: &World, b: &World) -> Vec<String> {
    let name = |e: &velay_core::EntityRef| {
        let id = a.resolve(e).ok().or_else(|| b.resolve(e).ok());
        id.and_then(|id| a.name(id).or_else(|| b.name(id))).map_or_else(|| e.to_string(), String::from)
    };
    let mut out: Vec<String> = diff_ops(a, b)
        .iter()
        .map(|op| match op {
            Op::Spawn { id, name: n, .. } => match (n, id) {
                (Some(n), _) => format!("{n} exists on one machine only"),
                (None, Some(id)) => format!("{id} exists on one machine only"),
                (None, None) => "an entity exists on one machine only".into(),
            },
            Op::Despawn { entity } => format!("{} exists on one machine only", name(entity)),
            Op::Set { entity, component, .. }
            | Op::Patch { entity, component, .. }
            | Op::Remove { entity, component } => format!("{}.{component}", name(entity)),
            Op::Rename { entity, .. } => format!("{}'s name", name(entity)),
        })
        .collect();
    out.truncate(20);
    out
}

/// Someone who runs about, turns, jumps and tries the buttons, differently for each player and
/// seed, and changes their mind often enough to make every guess wrong before long.
pub fn wander(seed: u64) -> impl FnMut(u8, u32) -> Input {
    move |player, frame| {
        let roll = |what: u64, hold: u32| {
            let mut z = seed ^ (player as u64) << 48 ^ what << 40 ^ (frame / hold) as u64;
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) % 1000) as f32 / 1000.0
        };
        let mut i = Input::default();
        i.axes.insert("move_x".into(), roll(1, 25) * 2.0 - 1.0);
        i.axes.insert("move_y".into(), roll(2, 35) * 2.0 - 1.0);
        i.axes.insert("look_x".into(), if roll(3, 50) > 0.7 { roll(4, 50) * 2.0 - 1.0 } else { 0.0 });
        for (n, (action, hold)) in
            [("jump", 11), ("run", 70), ("interact", 13), ("attack", 9), ("mouse_left", 17)].into_iter().enumerate()
        {
            if roll(5 + n as u64, hold) > 0.8 {
                i.held.insert(action.into());
            }
        }
        i
    }
}
