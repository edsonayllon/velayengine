//! The messages of a match, as bytes. Every packet fits one datagram; whatever arrives is checked
//! before it is believed, and anything malformed is dropped.

use crate::pressed::Pressed;

/// Changed whenever the format does: players on different versions are told so instead of
/// misreading each other.
pub const VERSION: u8 = 1;
const MAGIC: [u8; 2] = *b"VP";
/// The largest packet sent: under the smallest path a home connection usually has, so packets
/// aren't split on the way.
pub const MAX_PACKET: usize = 1200;
/// The most players in one match.
pub const MAX_SEATS: usize = 8;
/// How much of the world one packet carries.
pub const CHUNK: usize = 1000;
/// The longest result a match can end with, as JSON.
const MOST_RESULT: usize = 1000;
/// A tick that never comes (a player who hasn't left).
pub const NEVER: u32 = u32::MAX;

#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend(v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
    /// Up to 255 bytes of text (the callers keep it shorter).
    pub fn text(&mut self, s: &str) {
        let mut n = s.len().min(255);
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        self.u8(n as u8);
        self.0.extend(&s.as_bytes()[..n]);
    }
}

pub struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Reader(bytes)
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    pub fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    pub fn text(&mut self, most: usize) -> Option<String> {
        let n = self.u8()? as usize;
        if n > most {
            return None;
        }
        String::from_utf8(self.take(n)?.to_vec()).ok()
    }
}

/// One player's inputs from `start` on, one for each tick.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Run {
    pub seat: u8,
    pub start: u32,
    pub inputs: Vec<Pressed>,
}

/// What players send each other every tick of a match.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Play {
    /// Which start of the match this belongs to: it goes up when the world is sent again.
    pub epoch: u32,
    /// The sender's clock in milliseconds, the last one it heard, and how long ago that was: a
    /// round trip is measured without the clocks agreeing.
    pub stamp: u16,
    pub echo: u16,
    pub held: u16,
    /// The tick the sender runs next.
    pub tick: u32,
    /// For each player, the first tick whose input the sender doesn't have.
    pub have: Vec<u32>,
    /// For each player, the tick they left at ([`NEVER`] while they play). The host decides it.
    pub left: Vec<u32>,
    /// A tick whose every input is known, and the hash of the world before it.
    pub check: Option<(u32, u64)>,
    pub runs: Vec<Run>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Packet {
    /// A guest asks to play.
    Join {
        game: String,
    },
    /// The host can't have them.
    Refuse {
        reason: String,
    },
    /// The host lets them in, and tells them again while it waits for the others.
    Wait {
        token: u64,
        joined: u8,
        seats: u8,
    },
    /// The guest is still there.
    Here {
        token: u64,
    },
    /// A piece of the world to start from.
    Chunk {
        token: u64,
        epoch: u32,
        seat: u8,
        index: u32,
        total: u32,
        bytes: Vec<u8>,
    },
    /// Which pieces have come: all before `next`, and those after it whose bit is set.
    Got {
        token: u64,
        epoch: u32,
        next: u32,
        bits: u64,
    },
    Play {
        token: u64,
        play: Play,
    },
    /// The sender is off. From the host it ends the match, with what the game finished with.
    Bye {
        token: u64,
        reason: String,
        result: serde_json::Value,
    },
}

/// What a run of inputs takes besides the inputs: whose, from when, how many pieces.
const RUN_HEAD: usize = 6;

impl Packet {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer(MAGIC.to_vec());
        w.u8(VERSION);
        match self {
            Packet::Join { game } => {
                w.u8(0);
                w.text(game);
            }
            Packet::Refuse { reason } => {
                w.u8(1);
                w.text(reason);
            }
            Packet::Wait { token, joined, seats } => {
                w.u8(2);
                w.u64(*token);
                w.u8(*joined);
                w.u8(*seats);
            }
            Packet::Here { token } => {
                w.u8(3);
                w.u64(*token);
            }
            Packet::Chunk { token, epoch, seat, index, total, bytes } => {
                w.u8(4);
                w.u64(*token);
                w.u32(*epoch);
                w.u8(*seat);
                w.u32(*index);
                w.u32(*total);
                w.0.extend(bytes);
            }
            Packet::Got { token, epoch, next, bits } => {
                w.u8(5);
                w.u64(*token);
                w.u32(*epoch);
                w.u32(*next);
                w.u64(*bits);
            }
            Packet::Play { token, play } => {
                w.u8(6);
                w.u64(*token);
                play.write(&mut w);
            }
            Packet::Bye { token, reason, result } => {
                w.u8(7);
                w.u64(*token);
                w.text(reason);
                let json = result.to_string();
                if json.len() <= MOST_RESULT {
                    w.0.extend(json.as_bytes());
                } else {
                    log::warn!("netplay: a result of {} bytes is too long to send (at most {MOST_RESULT})", json.len());
                }
            }
        }
        w.0
    }

    /// Reads a packet, or says why it can't: another version, or (`None`) not one of ours.
    pub fn decode(bytes: &[u8]) -> Result<Packet, Option<u8>> {
        let mut r = Reader::new(bytes);
        if r.take(2) != Some(&MAGIC) {
            return Err(None);
        }
        match r.u8() {
            Some(VERSION) => {}
            other => return Err(other),
        }
        Packet::read(&mut r).ok_or(None)
    }

    fn read(r: &mut Reader) -> Option<Packet> {
        Some(match r.u8()? {
            0 => Packet::Join { game: r.text(255)? },
            1 => Packet::Refuse { reason: r.text(255)? },
            2 => Packet::Wait { token: r.u64()?, joined: r.u8()?, seats: r.u8()? },
            3 => Packet::Here { token: r.u64()? },
            4 => {
                let (token, epoch, seat, index, total) = (r.u64()?, r.u32()?, r.u8()?, r.u32()?, r.u32()?);
                Packet::Chunk { token, epoch, seat, index, total, bytes: r.take(r.0.len())?.to_vec() }
            }
            5 => Packet::Got { token: r.u64()?, epoch: r.u32()?, next: r.u32()?, bits: r.u64()? },
            6 => Packet::Play { token: r.u64()?, play: Play::read(r)? },
            7 => {
                let (token, reason) = (r.u64()?, r.text(255)?);
                let result = serde_json::from_slice(r.take(r.0.len())?).unwrap_or_default();
                Packet::Bye { token, reason, result }
            }
            _ => return None,
        })
    }
}

impl Play {
    /// Writes as many of the inputs as one packet takes. The runs are cut short from the end, so
    /// what is sent always follows on from what the other side has.
    fn write(&self, w: &mut Writer) {
        w.u32(self.epoch);
        w.u16(self.stamp);
        w.u16(self.echo);
        w.u16(self.held);
        w.u32(self.tick);
        w.u8(self.have.len() as u8);
        for (have, left) in self.have.iter().zip(&self.left) {
            w.u32(*have);
            w.u32(*left);
        }
        let (tick, hash) = self.check.unwrap_or((NEVER, 0));
        w.u32(tick);
        w.u64(hash);
        for run in &self.runs {
            if w.0.len() + RUN_HEAD + 1 + crate::pressed::MAX_BYTES > MAX_PACKET {
                break;
            }
            w.u8(run.seat);
            w.u32(run.start);
            let count_at = w.0.len();
            w.u8(0);
            let mut i = 0;
            while i < run.inputs.len() && w.0[count_at] < u8::MAX {
                let same = run.inputs[i..].iter().take(255).take_while(|x| **x == run.inputs[i]).count();
                let before = w.0.len();
                w.u8(same as u8);
                run.inputs[i].write(w);
                if w.0.len() > MAX_PACKET {
                    w.0.truncate(before);
                    break;
                }
                w.0[count_at] += 1;
                i += same;
            }
        }
    }

    fn read(r: &mut Reader) -> Option<Play> {
        let mut p = Play {
            epoch: r.u32()?,
            stamp: r.u16()?,
            echo: r.u16()?,
            held: r.u16()?,
            tick: r.u32()?,
            ..Default::default()
        };
        let seats = r.u8()? as usize;
        if seats > MAX_SEATS {
            return None;
        }
        for _ in 0..seats {
            p.have.push(r.u32()?);
            p.left.push(r.u32()?);
        }
        let check = (r.u32()?, r.u64()?);
        p.check = (check.0 != NEVER).then_some(check);
        while !r.0.is_empty() {
            if p.runs.len() == MAX_SEATS {
                return None;
            }
            let mut run = Run { seat: r.u8()?, start: r.u32()?, inputs: Vec::new() };
            for _ in 0..r.u8()? {
                let n = r.u8()? as usize;
                let input = Pressed::read_from(r)?;
                // A few bytes must not become a heap of memory.
                if run.inputs.len() + n > 1024 {
                    return None;
                }
                run.inputs.extend(std::iter::repeat_n(input, n));
            }
            p.runs.push(run);
        }
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use velay_core::Input;

    fn press(n: usize) -> Pressed {
        let mut i = Input::default();
        i.held.insert("jump".into());
        i.axes.insert("move_x".into(), (n % 50) as f32 / 50.0);
        i.axes.insert("a_name_of_its_own".into(), 1.0);
        Pressed::from_input(&i)
    }

    fn play(seats: u8, ticks: usize) -> Play {
        Play {
            epoch: 2,
            stamp: 9,
            echo: 8,
            held: 7,
            tick: 600,
            have: vec![5; seats as usize],
            left: vec![NEVER; seats as usize],
            check: Some((60, 77)),
            runs: (0..seats)
                .map(|seat| Run { seat, start: 5, inputs: (0..ticks).map(|n| press(n / 3)).collect() })
                .collect(),
        }
    }

    #[test]
    fn every_packet_survives_the_wire() {
        for p in [
            Packet::Join { game: "duel".into() },
            Packet::Refuse { reason: "full".into() },
            Packet::Wait { token: 1, joined: 2, seats: 3 },
            Packet::Here { token: 4 },
            Packet::Chunk { token: 1, epoch: 2, seat: 1, index: 3, total: 4, bytes: vec![1, 2, 3] },
            Packet::Got { token: 1, epoch: 2, next: 3, bits: 4 },
            Packet::Play { token: 1, play: play(2, 9) },
            Packet::Bye { token: 1, reason: "finished".into(), result: serde_json::json!({"winner": 1}) },
        ] {
            assert_eq!(Packet::decode(&p.encode()), Ok(p));
        }
    }

    #[test]
    fn a_packet_too_full_drops_the_latest_ticks() {
        let sent = play(8, 300);
        let bytes = Packet::Play { token: 1, play: sent.clone() }.encode();
        assert!(bytes.len() <= MAX_PACKET, "{}", bytes.len());
        let Ok(Packet::Play { play: got, .. }) = Packet::decode(&bytes) else { panic!() };
        assert!(!got.runs.is_empty() && !got.runs[0].inputs.is_empty());
        for (g, s) in got.runs.iter().zip(&sent.runs) {
            assert_eq!((g.seat, g.start), (s.seat, s.start));
            assert_eq!(g.inputs[..], s.inputs[..g.inputs.len()]);
        }
    }

    #[test]
    fn rubbish_is_refused_and_never_panics() {
        assert_eq!(Packet::decode(b"GET / HTTP/1.1"), Err(None));
        assert_eq!(Packet::decode(&[b'V', b'P', 99, 0]), Err(Some(99)));
        let good = Packet::Play { token: 1, play: play(4, 40) }.encode();
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for _ in 0..20_000 {
            let mut bad = good.clone();
            for _ in 0..1 + next() % 4 {
                let at = 3 + next() % (bad.len() - 3);
                bad[at] = next() as u8;
            }
            bad.truncate(3 + next() % bad.len());
            let _ = Packet::decode(&bad);
        }
    }
}
