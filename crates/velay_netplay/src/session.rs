//! A match from start to end: finding each other, starting from the same world, keeping in step,
//! and what happens when someone goes.
//!
//! One player hosts and the others connect to them, so only the host has to be reachable. The host
//! passes everyone's inputs on and settles what must be settled one way: who sits where, when the
//! match starts, the tick a lost player left at. Nobody's world is the true one: all run the same
//! simulation from the same inputs. Should two come apart all the same, the host's stands and is
//! sent again.

use crate::link::Link;
use crate::pressed::Pressed;
use crate::rollback::{Rollback, RollbackStats};
use crate::stage::{Eyes, Start, seat_players};
use crate::wire::{CHUNK, MAX_SEATS, NEVER, Packet, Play, Run, VERSION};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::Duration;
use velay_core::{Input, Schedule, World};
use velay_sim::controls::controls_entity;
use velay_sim::{Controls, emit_next};

/// The port a match is hosted on when none is named.
pub const PORT: u16 = 7777;

/// How a match is played. The host's `seats` and `hz` stand for everyone; the rest is each
/// machine's own.
#[derive(Clone, Debug)]
pub struct Rules {
    /// How many play, the host included. The match starts when all are there.
    pub seats: u8,
    /// Ticks a player's own input is held back, so that it reaches the others in time more often. 0
    /// answers at once and corrects more; 2 (a thirtieth of a second) is hard to feel; 3 or 4 suit
    /// far-away players.
    pub delay: u32,
    /// How many ticks the game may run ahead of what it knows before it waits.
    pub max_ahead: u32,
    /// Ticks a second.
    pub hz: f32,
    /// How long someone may be silent before they count as gone.
    pub patience: Duration,
    /// How many ticks lie between two comparisons of the players' worlds.
    pub check_every: u32,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { seats: 2, delay: 2, max_ahead: 8, hz: 60.0, patience: Duration::from_secs(5), check_every: 10 }
    }
}

/// The most ticks one call runs to catch up with the clock.
const MOST_AT_ONCE: u32 = 4;
/// How often a waiting machine says it is there.
const NUDGE: Duration = Duration::from_millis(200);
/// How long to go on asking a host that doesn't answer.
const ASK_FOR: Duration = Duration::from_secs(10);
/// Pieces of the world on their way at once.
const WINDOW: u32 = 48;
/// The largest world sent, in pieces.
const MOST_CHUNKS: u32 = 64 * 1024;
/// The most ticks of one player's input in a packet.
const MOST_TICKS: usize = 120;
/// This many repairs within [`REPAIR_SPAN`] and the match is given up: the game isn't deterministic.
const MOST_REPAIRS: usize = 5;
const REPAIR_SPAN: Duration = Duration::from_secs(60);

/// How this machine hears one other.
struct Line {
    at: SocketAddr,
    token: u64,
    heard: Duration,
    /// Their clock when last heard, for them to measure the round trip with.
    stamp: Option<u16>,
    /// The round trip in seconds, smoothed.
    rtt: f32,
    /// How many ticks this machine is ahead of them, smoothed.
    ahead: f32,
    /// Which inputs they have, by player.
    have: Vec<u32>,
    /// Which pieces of the world they have.
    got: (u32, u64),
    sent: BTreeMap<u32, Duration>,
    /// They have the world of this start.
    loaded: bool,
    /// The hashes they sent, for ticks this machine hasn't compared yet.
    checks: BTreeMap<u32, u64>,
}

impl Line {
    fn new(at: SocketAddr, token: u64, now: Duration) -> Line {
        Line {
            at,
            token,
            heard: now,
            stamp: None,
            rtt: 0.0,
            ahead: 0.0,
            have: Vec::new(),
            got: (0, 0),
            sent: BTreeMap::new(),
            loaded: false,
            checks: BTreeMap::new(),
        }
    }

    fn start_over(&mut self, seats: usize, now: Duration) {
        self.have = vec![0; seats];
        self.got = (0, 0);
        self.sent.clear();
        self.checks.clear();
        self.loaded = false;
        self.ahead = 0.0;
        self.heard = now;
    }

    /// Takes in the clocks and progress of a packet that just came.
    fn hear(&mut self, p: &Play, my_tick: u32, hz: f32, now: Duration) {
        self.stamp = Some(p.stamp);
        // `held` is u16::MAX until they have heard this machine at all.
        if p.held != u16::MAX {
            let trip = millis(now).wrapping_sub(p.echo).wrapping_sub(p.held);
            // More than half a minute is a clock that wrapped, not a round trip.
            if trip < 30_000 {
                let trip = trip as f32 / 1000.0;
                self.rtt = if self.rtt == 0.0 { trip } else { self.rtt + (trip - self.rtt) * 0.1 };
            }
        }
        let theirs = p.tick as f32 + self.rtt * 0.5 * hz;
        self.ahead += (my_tick as f32 - theirs - self.ahead) * 0.1;
    }
}

fn millis(t: Duration) -> u16 {
    t.as_millis() as u16
}

/// Pieces of a world as they come in.
struct Loading {
    epoch: u32,
    seat: u8,
    pieces: Vec<Option<Vec<u8>>>,
    /// All before this have come.
    next: u32,
}

/// What a match is doing.
enum Stage {
    /// A guest asks the host to play.
    Asking {
        /// When it first asked.
        since: Option<Duration>,
    },
    /// Waiting for everyone to be there.
    Gathering {
        joined: u8,
        seats: u8,
    },
    /// The world is on its way.
    Loading(Loading),
    /// The host has loaded and waits for the guests to.
    Sharing(Box<Rollback>),
    Playing(Box<Rollback>),
}

struct Table {
    link: Box<dyn Link>,
    rules: Rules,
    /// This machine's player. 0 hosts.
    seat: u8,
    /// The others this machine talks to, by player: every guest for the host, the host for a guest.
    lines: BTreeMap<u8, Line>,
    stage: Stage,
    /// Which start this is.
    epoch: u32,
    /// The packed world of this start (host).
    packed: Vec<u8>,
    nudged: Option<Duration>,
    /// When the next tick is due. `None` until the first of this start.
    due: Option<Duration>,
    /// What was pressed since the last tick ran.
    pending: Option<Pressed>,
    /// Ticks to go before the clock may be held back again.
    settle: u32,
    /// Once a match has started, the world of the lobby, which is put back at the end.
    lobby: Option<World>,
    repairs: Vec<Duration>,
    /// Statistics of the starts before this one.
    before: RollbackStats,
    waited: u64,
    eyes: Eyes,
    /// What the game finished with, as far as this guest knows.
    over: Option<Value>,
}

/// How a match is going, for a network indicator, a title bar or a test.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Status {
    /// `off`, `asking`, `gathering`, `loading` or `playing`.
    pub stage: &'static str,
    /// This machine's player.
    pub seat: u8,
    /// The slowest round trip to someone else, in milliseconds.
    pub ping_ms: f32,
    /// How far this machine runs ahead of the others, in ticks.
    pub ahead: f32,
    /// How many times the game had nothing to go on and waited a tick.
    pub waited: u64,
    /// How many times the worlds had come apart and the host's was sent again.
    pub repairs: usize,
    pub rollback: RollbackStats,
}

/// Runs a game alone or in a match. Whoever runs a game calls [`Netplay::tick`] in place of
/// `Schedule::step`.
///
/// The game asks for a match with events and hears back through events, as it does with its other
/// requests to the host:
///
/// | The game emits | |
/// |---|---|
/// | `netplay_host {players, port, delay}` | waits for `players` (2) in all on `port` (7777) |
/// | `netplay_join {address, delay}` | joins the host at `address` (`192.168.1.20` or `play.example.com:7777`) |
/// | `netplay_start {}` | the host starts with whoever is there |
/// | `netplay_leave {}` | leaves, in the lobby or in a match |
/// | `netplay_finish {...}` | during a match: it is over, for everyone, with this result (up to 1000 bytes of JSON) |
///
/// | The game hears | |
/// |---|---|
/// | `netplay_waiting {joined, players}` | in the lobby, when someone comes or goes |
/// | `player_left {player}` | in the match, on the same tick for everyone |
/// | `netplay_ended {reason, message, result}` | back in the lobby. `reason`: `finished`, `left`, `host_left`, `refused`, `no_answer`, `out_of_sync` or `failed` |
///
/// The match runs in a world of its own that starts as a copy of the host's, and the world each
/// player came from is put back at the end, with their saves untouched.
pub struct Netplay {
    game: String,
    /// The game's world before its first tick.
    fresh: World,
    table: Option<Table>,
    clock: web_time::Instant,
    /// The time by that clock (or a test's) when it last ticked.
    now: Duration,
    /// For tests and tools: keep the world of each check.
    pub(crate) keep_checked: bool,
}

type Ended = (&'static str, String, Value);

impl Netplay {
    /// `game` names the game: only players of the same one can meet. `world` is its world as set up,
    /// before the first tick.
    pub fn new(game: &str, world: &World) -> Netplay {
        let game = game.chars().take(60).collect();
        let fresh = world.save_state();
        Netplay { game, fresh, table: None, clock: web_time::Instant::now(), now: Duration::ZERO, keep_checked: false }
    }

    /// Whether a match runs or its world is on its way. What the host of a game does to its world
    /// between ticks (web replies, saves, purchases) has to wait: it would happen on one machine
    /// only.
    pub fn in_match(&self) -> bool {
        self.table.as_ref().is_some_and(|t| t.lobby.is_some())
    }

    /// Waits for players on `rules.seats` seats.
    pub fn host(&mut self, port: u16, rules: Rules) -> Result<(), String> {
        let link = crate::link::UdpLink::open(port).map_err(|e| format!("can't host on port {port}: {e}"))?;
        log::info!("netplay: hosting for {} on port {}", rules.seats, link.port());
        self.host_on(Box::new(link), rules)
    }

    /// Joins the match hosted at `address`: a name or an IP address, with a port or without.
    pub fn join(&mut self, address: &str, rules: Rules) -> Result<(), String> {
        let host = resolve(address)?;
        let link = crate::link::UdpLink::toward(host).map_err(|e| format!("can't reach {address}: {e}"))?;
        self.join_on(Box::new(link), host, rules)
    }

    /// [`Netplay::host`] over a link of your own.
    pub fn host_on(&mut self, link: Box<dyn Link>, rules: Rules) -> Result<(), String> {
        if !(2..=MAX_SEATS as u8).contains(&rules.seats) {
            return Err(format!("a match is for 2 to {MAX_SEATS} players, not {}", rules.seats));
        }
        let stage = Stage::Gathering { joined: 0, seats: rules.seats };
        self.sit(link, rules, 0, stage)
    }

    /// [`Netplay::join`] over a link of your own.
    pub fn join_on(&mut self, link: Box<dyn Link>, host: SocketAddr, rules: Rules) -> Result<(), String> {
        let now = self.now;
        self.sit(link, rules, 1, Stage::Asking { since: None })?;
        if let Some(t) = &mut self.table {
            t.lines.insert(0, Line::new(host, 0, now));
        }
        Ok(())
    }

    fn sit(&mut self, link: Box<dyn Link>, rules: Rules, seat: u8, stage: Stage) -> Result<(), String> {
        if self.table.is_some() {
            return Err("there is a match already; leave it first".into());
        }
        self.table = Some(Table {
            link,
            rules,
            seat,
            lines: BTreeMap::new(),
            stage,
            epoch: 0,
            packed: Vec::new(),
            nudged: None,
            due: None,
            pending: None,
            settle: 0,
            lobby: None,
            repairs: Vec::new(),
            before: Default::default(),
            waited: 0,
            eyes: Eyes::default(),
            over: None,
        });
        Ok(())
    }

    /// Leaves the match or the lobby.
    pub fn leave(&mut self, world: &mut World) {
        self.end(world, ("left", String::new(), Value::Null));
    }

    pub fn status(&self) -> Status {
        let Some(t) = &self.table else { return Status { stage: "off", ..Default::default() } };
        let (stage, rollback) = match &t.stage {
            Stage::Asking { .. } => ("asking", None),
            Stage::Gathering { .. } => ("gathering", None),
            Stage::Loading(_) => ("loading", None),
            Stage::Sharing(r) => ("loading", Some(r)),
            Stage::Playing(r) => ("playing", Some(r)),
        };
        Status {
            stage,
            seat: t.seat,
            ping_ms: t.lines.values().map(|l| l.rtt * 1000.0).fold(0.0, f32::max),
            ahead: t.ahead(),
            waited: t.waited,
            repairs: t.repairs.len(),
            rollback: rollback.map_or(t.before, |r| add(t.before, r.stats)),
        }
    }

    pub(crate) fn rollback(&self) -> Option<&Rollback> {
        match &self.table.as_ref()?.stage {
            Stage::Playing(r) | Stage::Sharing(r) => Some(r),
            _ => None,
        }
    }

    /// Runs the game's next tick with this machine's input, and returns how many ticks ran. Alone
    /// that is one. A match keeps its own time, the same on every machine however often each draws:
    /// a call may be too early for a tick, or late enough for several, and now and then the game
    /// waits for the others. What is pressed meanwhile counts for the next tick.
    pub fn tick(&mut self, world: &mut World, schedule: &mut Schedule, input: Input) -> u32 {
        self.tick_at(self.clock.elapsed(), world, schedule, input)
    }

    /// [`Netplay::tick`] by a clock of your own (time since any fixed moment), for tests.
    pub fn tick_at(&mut self, now: Duration, world: &mut World, schedule: &mut Schedule, input: Input) -> u32 {
        self.now = now;
        let ended = self.table.as_mut().and_then(|t| t.listen(&self.game, now, world, &self.fresh).err());
        if let Some(why) = ended {
            self.end(world, why);
        }
        let Some(table) = self.table.as_mut().filter(|t| t.lobby.is_some()) else {
            world.insert_resource(input);
            schedule.step(world);
            self.requests(world, now);
            return 1;
        };
        if self.keep_checked
            && let Stage::Playing(r) | Stage::Sharing(r) = &mut table.stage
        {
            r.keep_checked.get_or_insert_default();
        }
        match table.play(now, world, schedule, &input, &self.fresh) {
            Ok(ran) => ran,
            Err(why) => {
                self.end(world, why);
                0
            }
        }
    }

    /// Does what the game asked for in the tick that just ran, outside a match.
    fn requests(&mut self, world: &mut World, now: Duration) {
        let tick = world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
        let asked: Vec<(String, Value)> = world
            .resource::<velay_sim::Events>()
            .map(|e| {
                let new = e.events.iter().filter(|e| e.tick == tick && e.kind.starts_with("netplay_"));
                new.map(|e| (e.kind.clone(), e.data.clone())).collect()
            })
            .unwrap_or_default();
        for (kind, data) in asked {
            let mut rules = Rules::default();
            if let Some(d) = data["delay"].as_u64() {
                rules.delay = d.min(10) as u32;
            }
            let done = match kind.as_str() {
                "netplay_host" => {
                    rules.seats = data["players"].as_u64().unwrap_or(2).min(255) as u8;
                    match data["port"].as_u64().map_or(Ok(PORT), u16::try_from) {
                        Ok(port) => self.host(port, rules),
                        Err(_) => Err(format!("{} is not a port", data["port"])),
                    }
                }
                "netplay_join" => match data["address"].as_str() {
                    Some(address) => self.join(address, rules),
                    None => Err("netplay_join needs an `address`".into()),
                },
                "netplay_start" => {
                    let begun = self.table.as_mut().map(|t| t.begin(now, world, &self.fresh));
                    begun.unwrap_or_else(|| Err("there is nobody to start with; host first".into()))
                }
                "netplay_leave" => {
                    if self.table.is_some() {
                        self.leave(world);
                    }
                    Ok(())
                }
                _ => Ok(()),
            };
            if let Err(message) = done {
                log::warn!("netplay: {message}");
                match &self.table {
                    // The lobby is still open, and the game should go on showing it.
                    Some(t) => t.tell_waiting(world),
                    None => emit_next(world, "netplay_ended", None, ended(("failed", message, Value::Null))),
                }
            }
            if self.in_match() {
                return;
            }
        }
    }

    fn end(&mut self, world: &mut World, why: Ended) {
        let Some(mut t) = self.table.take() else { return };
        for line in t.lines.values().filter(|l| l.token != 0) {
            let bye = Packet::Bye { token: line.token, reason: why.0.into(), result: why.2.clone() }.encode();
            // It isn't answered, so it goes out a few times; if all are lost, patience runs out.
            for _ in 0..3 {
                t.link.send(line.at, &bye);
            }
        }
        if let Some(lobby) = &t.lobby {
            world.restore_state(lobby);
            // Its clock has gone back, and what it asked before the match has been done.
            let tick = world.resource::<velay_core::Time>().map_or(0, |t| t.tick);
            if let Some(events) = world.resource_mut::<velay_sim::Events>() {
                events.events.retain(|e| e.tick > tick);
            }
            world.take_resource::<velay_sim::PlayerInputs>();
        }
        log::info!("netplay: ended ({}) {}", why.0, why.1);
        emit_next(world, "netplay_ended", None, ended(why));
    }
}

fn ended((reason, message, result): Ended) -> Value {
    json!({"reason": reason, "message": message, "result": result})
}

fn add(a: RollbackStats, b: RollbackStats) -> RollbackStats {
    RollbackStats {
        ticks: a.ticks + b.ticks,
        rollbacks: a.rollbacks + b.rollbacks,
        rerun_ticks: a.rerun_ticks + b.rerun_ticks,
        deepest: a.deepest.max(b.deepest),
    }
}

/// The address of `name`, with the usual port when it has none.
fn resolve(name: &str) -> Result<SocketAddr, String> {
    use std::net::{IpAddr, ToSocketAddrs};
    let name = name.trim();
    if let Ok(ip) = name.trim_matches(['[', ']']).parse::<IpAddr>() {
        return Ok((ip, PORT).into());
    }
    let found = if name.contains(':') { name.to_socket_addrs() } else { (name, PORT).to_socket_addrs() };
    let all: Vec<SocketAddr> = found.map_err(|e| format!("can't find {name:?}: {e}"))?.collect();
    // The host listens on IPv4 unless there is none.
    let best = all.iter().find(|a| a.is_ipv4()).or(all.first());
    best.copied().ok_or_else(|| format!("can't find {name:?}"))
}

/// A number nobody else can guess, so nobody can speak for another player.
fn secret() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new().build_hasher().finish().max(1)
}

impl Table {
    fn hosts(&self) -> bool {
        self.seat == 0
    }

    fn ahead(&self) -> f32 {
        self.lines.values().map(|l| l.ahead).fold(f32::MIN, f32::max).max(-99.0)
    }

    fn rollback(&mut self) -> Option<&mut Rollback> {
        match &mut self.stage {
            Stage::Playing(r) | Stage::Sharing(r) => Some(r),
            _ => None,
        }
    }

    /// Takes in what has come and, between ticks, keeps the lobby and the loading going.
    fn listen(&mut self, game: &str, now: Duration, world: &mut World, fresh: &World) -> Result<(), Ended> {
        // A flood must not hold the frame: what is left waits for the next one.
        for _ in 0..512 {
            let Some((from, bytes)) = self.link.recv() else { break };
            match Packet::decode(&bytes) {
                Ok(p) => self.take(game, from, p, now, world, fresh)?,
                Err(Some(v))
                    if matches!(self.stage, Stage::Asking { .. })
                        && self.lines.get(&0).is_some_and(|l| l.at == from) =>
                {
                    return Err(("refused", format!("the host speaks version {v}, this game {VERSION}"), Value::Null));
                }
                // Only what looks like a question gets an answer, and a smaller one.
                Err(Some(_)) if self.hosts() && bytes.get(3) == Some(&0) => {
                    self.refuse(from, "the two games are of different versions");
                }
                Err(_) => {}
            }
        }
        self.miss(now, world)?;
        if self.nudged.is_none_or(|t| now >= t + NUDGE) {
            self.nudged = Some(now);
            self.nudge(game);
        }
        if let Stage::Gathering { joined, seats } = self.stage
            && self.hosts()
            && joined + 1 >= seats
        {
            self.begin(now, world, fresh).map_err(|e| ("failed", e, Value::Null))?;
        }
        self.share(now);
        Ok(())
    }

    fn refuse(&mut self, to: SocketAddr, reason: &str) {
        self.link.send(to, &Packet::Refuse { reason: reason.into() }.encode());
    }

    /// The player who sent a packet, if it is who it says.
    fn known(&mut self, from: SocketAddr, token: u64, now: Duration) -> Option<u8> {
        let (seat, line) = self.lines.iter_mut().find(|(_, l)| l.at == from && l.token == token && token != 0)?;
        line.heard = now;
        Some(*seat)
    }

    fn take(
        &mut self,
        game: &str,
        from: SocketAddr,
        packet: Packet,
        now: Duration,
        world: &mut World,
        fresh: &World,
    ) -> Result<(), Ended> {
        match packet {
            Packet::Join { game: theirs } if self.hosts() => {
                if let Some(line) = self.lines.values().find(|l| l.at == from) {
                    // Asked again: the answer was lost.
                    if let Stage::Gathering { joined, seats } = self.stage {
                        self.link.send(from, &Packet::Wait { token: line.token, joined: joined + 1, seats }.encode());
                    }
                    return Ok(());
                }
                let Stage::Gathering { joined, seats } = &mut self.stage else {
                    self.refuse(from, "the match has started");
                    return Ok(());
                };
                if theirs != game {
                    self.refuse(from, "the host plays another game");
                } else if *joined + 1 >= *seats {
                    self.refuse(from, "the match is full");
                } else {
                    let free = (1..*seats).find(|s| !self.lines.contains_key(s)).expect("a seat is free");
                    let line = Line::new(from, secret(), now);
                    *joined += 1;
                    let wait = Packet::Wait { token: line.token, joined: *joined + 1, seats: *seats };
                    self.lines.insert(free, line);
                    self.link.send(from, &wait.encode());
                    self.tell_waiting(world);
                }
            }
            Packet::Refuse { reason } if !self.hosts() => {
                if matches!(self.stage, Stage::Asking { .. }) && self.lines[&0].at == from {
                    return Err(("refused", reason, Value::Null));
                }
            }
            Packet::Wait { token, joined, seats } if !self.hosts() => {
                let line = self.lines.get_mut(&0).expect("a guest has a host");
                if line.at != from {
                    return Ok(());
                }
                let before = match self.stage {
                    Stage::Asking { .. } if token != 0 => {
                        line.token = token;
                        None
                    }
                    Stage::Gathering { joined, seats } if token == line.token => Some((joined, seats)),
                    _ => return Ok(()),
                };
                line.heard = now;
                self.stage = Stage::Gathering { joined, seats };
                if before != Some((joined, seats)) {
                    self.tell_waiting(world);
                }
            }
            Packet::Here { token } => {
                self.known(from, token, now);
            }
            Packet::Chunk { token, epoch, seat, index, total, bytes } if !self.hosts() => {
                if self.known(from, token, now).is_some() {
                    self.chunk(epoch, seat, index, total, bytes, now, world, fresh)?;
                }
            }
            Packet::Got { token, epoch, next, bits } if self.hosts() => {
                if let Some(seat) = self.known(from, token, now)
                    && epoch == self.epoch
                {
                    let total = self.packed.len().div_ceil(CHUNK) as u32;
                    let line = self.lines.get_mut(&seat).expect("a known player");
                    if next > line.got.0 || (next == line.got.0 && bits != line.got.1) {
                        line.got = (next.min(total), bits);
                        line.sent.retain(|i, _| *i >= next);
                    }
                    line.loaded |= next >= total;
                }
            }
            Packet::Play { token, play } => {
                if let Some(seat) = self.known(from, token, now) {
                    self.heard_play(seat, play, now);
                }
            }
            Packet::Bye { token, reason, result } => {
                if let Some(seat) = self.known(from, token, now) {
                    if !self.hosts() {
                        return Err(match reason.as_str() {
                            "finished" => ("finished", String::new(), result),
                            "out_of_sync" => ("out_of_sync", String::new(), Value::Null),
                            _ => ("host_left", String::new(), Value::Null),
                        });
                    }
                    self.lose(seat, world);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn tell_waiting(&self, world: &mut World) {
        if let Stage::Gathering { joined, seats } = self.stage {
            let joined = if self.hosts() { joined + 1 } else { joined };
            emit_next(world, "netplay_waiting", None, json!({"joined": joined, "players": seats}));
        }
    }

    /// Player `seat` is gone (host).
    fn lose(&mut self, seat: u8, world: &mut World) {
        self.lines.remove(&seat);
        match &mut self.stage {
            Stage::Gathering { joined, .. } => {
                *joined -= 1;
                self.tell_waiting(world);
            }
            Stage::Sharing(r) | Stage::Playing(r) => {
                // From the first tick nobody has heard from them for: the others know their inputs
                // only from this machine, so none can have more.
                let at = r.have(seat as usize);
                log::info!("netplay: player {seat} left at tick {at}");
                r.leaves(seat as usize, at);
            }
            _ => {}
        }
    }

    /// Gives up on whoever has been silent too long.
    fn miss(&mut self, now: Duration, world: &mut World) -> Result<(), Ended> {
        let silent = |l: &Line| now.saturating_sub(l.heard);
        let patience = match &mut self.stage {
            Stage::Asking { since } => {
                if now.saturating_sub(*since.get_or_insert(now)) > ASK_FOR {
                    let at = self.lines[&0].at;
                    return Err(("no_answer", format!("nobody answers at {at}"), Value::Null));
                }
                return Ok(());
            }
            // Loading a large world can hold a machine up for a while.
            Stage::Loading(_) | Stage::Sharing(_) => self.rules.patience * 3,
            _ => self.rules.patience,
        };
        let gone: Vec<u8> = self.lines.iter().filter(|(_, l)| silent(l) > patience).map(|(s, _)| *s).collect();
        for seat in gone {
            if !self.hosts() {
                // The match may have been over, and the host's word of it lost.
                if let Some(over) = self.over.take() {
                    return Err(("finished", String::new(), over));
                }
                return Err(("host_left", "the host doesn't answer any more".into(), Value::Null));
            }
            self.lose(seat, world);
        }
        Ok(())
    }

    /// Says what has to be said again and again while no ticks run.
    fn nudge(&mut self, game: &str) {
        match &self.stage {
            Stage::Asking { .. } => {
                self.link.send(self.lines[&0].at, &Packet::Join { game: game.into() }.encode());
            }
            Stage::Gathering { joined, seats } => {
                for line in self.lines.values() {
                    let p = if self.seat == 0 {
                        Packet::Wait { token: line.token, joined: joined + 1, seats: *seats }
                    } else {
                        Packet::Here { token: line.token }
                    };
                    self.link.send(line.at, &p.encode());
                }
            }
            Stage::Loading(_) => self.got(),
            _ => {}
        }
    }

    /// Starts the match with whoever is there (host).
    fn begin(&mut self, now: Duration, world: &mut World, fresh: &World) -> Result<(), String> {
        if !self.hosts() {
            return Err("only the host starts the match".into());
        }
        if !matches!(self.stage, Stage::Gathering { .. }) {
            return Ok(());
        }
        if self.lines.is_empty() {
            return Err("nobody has joined yet".into());
        }
        // Close up the seats of those who came and went.
        let lines = std::mem::take(&mut self.lines);
        self.lines = lines.into_values().enumerate().map(|(i, l)| (i as u8 + 1, l)).collect();
        self.rules.seats = self.lines.len() as u8 + 1;
        let lobby = world.save_state();
        let mut stage = world.clone();
        if let Some(t) = world.resource::<velay_core::Time>() {
            stage.insert_resource(*t);
        }
        seat_players(&mut stage, self.rules.seats);
        let gone = vec![false; self.rules.seats as usize];
        self.deal(&stage, &gone, now, world, fresh)?;
        self.lobby = Some(lobby);
        Ok(())
    }

    /// Sends everyone the world `from` and starts over from it (host).
    fn deal(
        &mut self,
        from: &World,
        gone: &[bool],
        now: Duration,
        world: &mut World,
        fresh: &World,
    ) -> Result<(), String> {
        let start = Start::of(from, gone, self.rules.hz);
        let packed = start.pack();
        if packed.len().div_ceil(CHUNK) as u32 > MOST_CHUNKS {
            return Err(format!("the world is too large to send ({} MB)", packed.len() >> 20));
        }
        start.load(world, fresh)?;
        self.packed = packed;
        self.epoch += 1;
        for line in self.lines.values_mut() {
            line.start_over(gone.len(), now);
        }
        let r = self.fresh_rollback(world, &start);
        self.stage = Stage::Sharing(Box::new(r));
        log::info!("netplay: start {} for {} ({} KB)", self.epoch, gone.len(), self.packed.len() / 1024);
        Ok(())
    }

    fn fresh_rollback(&mut self, world: &World, start: &Start) -> Rollback {
        if let Some(r) = self.rollback() {
            let stats = r.stats;
            self.before = add(self.before, stats);
        }
        self.settle = 0;
        self.due = None;
        self.pending = None;
        let Rules { delay, max_ahead, check_every, .. } = self.rules;
        let players = start.players as usize;
        let mut r = Rollback::new(world, players, self.seat as usize, delay, max_ahead, 1.0 / start.hz);
        r.check_every(check_every);
        for seat in start.gone.iter().enumerate().filter(|(_, gone)| **gone).map(|(s, _)| s) {
            r.was_gone(seat);
        }
        r
    }

    /// Sends the pieces of the world that are missing (host).
    fn share(&mut self, now: Duration) {
        if !matches!(self.stage, Stage::Sharing(_) | Stage::Playing(_)) || !self.hosts() {
            return;
        }
        let total = self.packed.len().div_ceil(CHUNK) as u32;
        for (seat, line) in self.lines.iter_mut().filter(|(_, l)| !l.loaded) {
            let (next, bits) = line.got;
            let again = Duration::from_secs_f32((line.rtt * 1.5).clamp(0.1, 1.0));
            // The first pieces go out alone until the guest has answered with their secret: nobody
            // can have a large world sent to someone else.
            let window = if (next, bits) == (0, 0) { 4 } else { WINDOW };
            for index in next..(next + window).min(total) {
                let there = index > next && bits >> (index - next - 1).min(63) & 1 == 1;
                if there || line.sent.get(&index).is_some_and(|t| now < *t + again) {
                    continue;
                }
                line.sent.insert(index, now);
                let from = index as usize * CHUNK;
                let bytes = self.packed[from..self.packed.len().min(from + CHUNK)].to_vec();
                let p = Packet::Chunk { token: line.token, epoch: self.epoch, seat: *seat, index, total, bytes };
                self.link.send(line.at, &p.encode());
            }
        }
        if self.lines.values().all(|l| l.loaded)
            && let Stage::Sharing(_) = self.stage
            && let Stage::Sharing(r) = std::mem::replace(&mut self.stage, Stage::Asking { since: None })
        {
            self.stage = Stage::Playing(r);
        }
    }

    /// Tells the host which pieces have come (guest).
    fn got(&mut self) {
        let line = &self.lines[&0];
        let (epoch, next, bits) = match &self.stage {
            Stage::Loading(l) => {
                let after = l.pieces.iter().skip(l.next as usize + 1).take(64).enumerate();
                (l.epoch, l.next, after.fold(0, |b, (i, p)| b | (p.is_some() as u64) << i))
            }
            _ => (self.epoch, u32::MAX, 0),
        };
        self.link.send(line.at, &Packet::Got { token: line.token, epoch, next, bits }.encode());
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk(
        &mut self,
        epoch: u32,
        seat: u8,
        index: u32,
        total: u32,
        bytes: Vec<u8>,
        now: Duration,
        world: &mut World,
        fresh: &World,
    ) -> Result<(), Ended> {
        if epoch < self.epoch || (epoch == self.epoch && !matches!(self.stage, Stage::Loading(_))) {
            // Sent again because the answer was lost.
            self.got();
            return Ok(());
        }
        if total == 0 || total > MOST_CHUNKS || index >= total || bytes.len() > CHUNK || seat as usize >= MAX_SEATS {
            return Ok(());
        }
        let current = matches!(&self.stage, Stage::Loading(l) if l.epoch == epoch && l.pieces.len() == total as usize);
        if !current {
            if let Some(r) = self.rollback() {
                let stats = r.stats;
                self.before = add(self.before, stats);
                // Not the first start: the worlds had come apart.
                self.repairs.push(now);
            }
            self.stage = Stage::Loading(Loading { epoch, seat, pieces: vec![None; total as usize], next: 0 });
        }
        let Stage::Loading(l) = &mut self.stage else { return Ok(()) };
        l.pieces[index as usize].get_or_insert(bytes);
        while l.pieces.get(l.next as usize).is_some_and(Option::is_some) {
            l.next += 1;
        }
        if l.next < total {
            self.got();
            return Ok(());
        }
        let packed: Vec<u8> = std::mem::take(&mut l.pieces).into_iter().flatten().flatten().collect();
        let seat = l.seat;
        let failed = |e: String| ("failed", format!("the host's world can't be used: {e}"), Value::Null);
        let start = Start::unpack(&packed).map_err(failed)?;
        if seat == 0 || seat >= start.players {
            return Err(failed("there is no seat for this player".into()));
        }
        if self.lobby.is_none() {
            self.lobby = Some(world.save_state());
        }
        self.eyes.take_off(world);
        start.load(world, fresh).map_err(failed)?;
        self.seat = seat;
        self.epoch = epoch;
        self.rules.hz = start.hz;
        self.lines.get_mut(&0).expect("a guest has a host").start_over(start.players as usize, now);
        let r = self.fresh_rollback(world, &start);
        self.stage = Stage::Playing(Box::new(r));
        self.eyes.put_on(world, seat);
        self.got();
        Ok(())
    }

    fn heard_play(&mut self, seat: u8, p: Play, now: Duration) {
        let hosts = self.hosts();
        if p.epoch != self.epoch {
            return;
        }
        let hz = self.rules.hz;
        let line = self.lines.get_mut(&seat).expect("a known player");
        let (Stage::Playing(r) | Stage::Sharing(r)) = &mut self.stage else { return };
        if p.have.len() != line.have.len() {
            return;
        }
        line.loaded = true;
        line.hear(&p, r.tick(), hz, now);
        for (mine, theirs) in line.have.iter_mut().zip(&p.have) {
            *mine = (*mine).max(*theirs);
        }
        for run in p.runs {
            // A guest speaks for themselves only.
            if !hosts || run.seat == seat {
                r.arrived(run.seat as usize, run.start, run.inputs);
            }
        }
        if !hosts {
            for (s, at) in p.left.iter().enumerate().filter(|(_, at)| **at != NEVER) {
                r.leaves(s, *at);
            }
        }
        // Only the host compares: it is the one who can put things right.
        if let Some((tick, theirs)) = p.check.filter(|_| hosts) {
            line.checks.insert(tick, theirs);
            if line.checks.len() > 16 {
                line.checks.pop_first();
            }
        }
    }

    /// Whether some guest's world has come apart from the host's.
    fn apart(&mut self) -> bool {
        let Stage::Playing(r) = &self.stage else { return false };
        let mut apart = false;
        for (seat, line) in &mut self.lines {
            for (tick, mine) in r.checks() {
                if let Some(theirs) = line.checks.remove(&tick).filter(|h| *h != mine) {
                    log::warn!(
                        "netplay: player {seat}'s world differs before tick {tick} ({theirs:016x}, {mine:016x})"
                    );
                    apart = true;
                }
            }
        }
        apart
    }

    /// The ticks of the match that are due. Returns how many ran.
    fn play(
        &mut self,
        now: Duration,
        world: &mut World,
        schedule: &mut Schedule,
        input: &Input,
        fresh: &World,
    ) -> Result<u32, Ended> {
        let seat = self.seat;
        if !matches!(self.stage, Stage::Playing(_)) {
            return Ok(0);
        }
        // Read while this player's own camera is still the one in use.
        // Their own buttons stay in the lobby, so the others get what is meant and not the keys.
        let mut input = input.clone();
        if let Some(lobby) = &self.lobby
            && let Some(controls) = controls_entity(lobby).and_then(|e| lobby.get::<Controls>(e))
        {
            controls.map(&mut input);
        }
        let pressed = Pressed::read(&input, world, seat);
        let mut pressed = match self.pending.take() {
            Some(before) => pressed.after(before),
            None => pressed,
        };
        let tick = Duration::from_secs_f32(1.0 / self.rules.hz);
        let mut due = self.due.unwrap_or(now);
        // Frames don't come on the dot: one a little early is the one the tick belongs to.
        let until = now + tick.mul_f32(0.3);
        if until < due {
            self.pending = Some(pressed);
            return Ok(0);
        }
        self.eyes.take_off(world);
        let Stage::Playing(r) = &mut self.stage else { return Ok(0) };
        r.correct(world, schedule);
        // The host ends the match and says so, so that nobody who still lacks an input is left out.
        // (Before any repair: a new start would not see it.)
        if let Some(over) = r.settled_event(world, "netplay_finish") {
            if seat == 0 {
                return Err(("finished", String::new(), over.data));
            }
            self.over = Some(over.data);
        }
        if self.apart() {
            self.repair(now, world, fresh)?;
            self.eyes.put_on(world, seat);
            return Ok(0);
        }
        let (mut slots, mut ran) = (0, 0);
        while due <= until && slots < MOST_AT_ONCE {
            slots += 1;
            due += tick;
            // Whoever runs ahead waits a tick now and then, so that everyone guesses equally little.
            let early = self.settle == 0 && self.ahead() > 0.75;
            self.settle = if early { 8 } else { self.settle.saturating_sub(1) };
            let Stage::Playing(r) = &mut self.stage else { break };
            if !early && r.ready() {
                let next = pressed.carried_on();
                r.press(std::mem::replace(&mut pressed, next));
                r.advance(world, schedule);
                ran += 1;
            } else {
                self.waited += 1;
            }
            if early {
                for l in self.lines.values_mut() {
                    l.ahead -= 1.0;
                }
            }
        }
        if ran == 0 {
            self.pending = Some(pressed);
        }
        // After a long stop the game goes on from here; the others wait for it.
        self.due = Some(if now > due + tick * 8 { now } else { due });
        self.eyes.put_on(world, seat);
        self.send(now);
        Ok(ran)
    }

    /// The worlds have come apart: everyone starts over from the host's.
    fn repair(&mut self, now: Duration, world: &mut World, fresh: &World) -> Result<(), Ended> {
        self.repairs.push(now);
        if self.repairs.iter().filter(|t| now.saturating_sub(**t) < REPAIR_SPAN).count() > MOST_REPAIRS {
            let why = "the players' worlds keep coming apart: some system of the game isn't deterministic \
                       (`velay netplay` finds which component)";
            return Err(("out_of_sync", why.into(), Value::Null));
        }
        let r = self.rollback().expect("a match runs");
        let (settled_at, settled) = r.settled(world);
        let from = settled.save_state();
        let left: Vec<u32> = (0..r.players()).map(|s| r.left(s)).collect();
        let gone: Vec<bool> = left.iter().map(|at| *at < settled_at).collect();
        self.deal(&from, &gone, now, world, fresh).map_err(|e| ("failed", e, Value::Null))?;
        // Whoever left after that tick is still in this world, and leaves it as it starts.
        let r = self.rollback().expect("just dealt");
        for seat in (0..left.len()).filter(|s| left[*s] != NEVER && !gone[*s]) {
            r.leaves(seat, 0);
        }
        Ok(())
    }

    /// Sends everyone what they lack.
    fn send(&mut self, now: Duration) {
        let hosts = self.hosts();
        let (me, epoch) = (self.seat, self.epoch);
        let Stage::Playing(r) = &mut self.stage else { return };
        let seats = r.players();
        let check = r.checks().next_back();
        for (them, line) in &self.lines {
            let runs = (0..seats)
                // A different one first each time, so that a full packet cuts nobody off for long.
                .map(|i| (i + r.tick() as usize) % seats)
                .filter(|s| if hosts { *s != *them as usize } else { *s == me as usize })
                .filter_map(|s| {
                    let (start, inputs) = r.known_from(s, line.have[s], MOST_TICKS);
                    (!inputs.is_empty()).then_some(Run { seat: s as u8, start, inputs })
                })
                .collect();
            let play = Play {
                epoch,
                stamp: millis(now),
                echo: line.stamp.unwrap_or(0),
                held: line.stamp.map_or(u16::MAX, |_| now.saturating_sub(line.heard).as_millis().min(65_000) as u16),
                tick: r.tick(),
                have: (0..seats).map(|s| r.have(s)).collect(),
                left: (0..seats).map(|s| r.left(s)).collect(),
                check,
                runs,
            };
            self.link.send(line.at, &Packet::Play { token: line.token, play }.encode());
        }
        // An input everyone has is needed no more.
        for s in 0..seats {
            let all = self.lines.iter().filter(|(them, _)| **them as usize != s).map(|(_, l)| l.have[s]).min();
            // A guest passes nothing on, so only its own inputs are ever asked of it.
            let all = if hosts || s == me as usize { all.unwrap_or(NEVER) } else { NEVER };
            r.forget_inputs(s, all);
        }
    }
}
