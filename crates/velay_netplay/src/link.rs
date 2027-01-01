//! How packets get from one machine to another.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::rc::Rc;
use std::time::Duration;

/// Sends and receives packets that may be lost, repeated or arrive out of order. The match makes up
/// for all of that itself.
pub trait Link {
    fn send(&mut self, to: SocketAddr, packet: &[u8]);
    /// The next packet that has come, and where from.
    fn recv(&mut self) -> Option<(SocketAddr, Vec<u8>)>;
}

/// UDP: what a match uses on a real network. A browser has none, so opening one fails there.
pub struct UdpLink {
    socket: std::net::UdpSocket,
}

impl UdpLink {
    /// Listens on `port` of every network this machine is on (0 picks a free one).
    pub fn open(port: u16) -> std::io::Result<UdpLink> {
        let any6 = SocketAddr::from((std::net::Ipv6Addr::UNSPECIFIED, port));
        let any4 = SocketAddr::from((std::net::Ipv4Addr::UNSPECIFIED, port));
        // Which of the two an address needs is up to it, and most home networks are IPv4.
        UdpLink::bind(any4).or_else(|_| UdpLink::bind(any6))
    }

    /// A socket that can reach `to`.
    pub fn toward(to: SocketAddr) -> std::io::Result<UdpLink> {
        match to {
            SocketAddr::V4(_) => UdpLink::bind(SocketAddr::from((std::net::Ipv4Addr::UNSPECIFIED, 0))),
            SocketAddr::V6(_) => UdpLink::bind(SocketAddr::from((std::net::Ipv6Addr::UNSPECIFIED, 0))),
        }
    }

    fn bind(at: SocketAddr) -> std::io::Result<UdpLink> {
        let socket = std::net::UdpSocket::bind(at)?;
        socket.set_nonblocking(true)?;
        Ok(UdpLink { socket })
    }

    /// The port it listens on.
    pub fn port(&self) -> u16 {
        self.socket.local_addr().map_or(0, |a| a.port())
    }
}

impl Link for UdpLink {
    fn send(&mut self, to: SocketAddr, packet: &[u8]) {
        // A packet that couldn't be sent is a lost one.
        if let Err(e) = self.socket.send_to(packet, to) {
            log::debug!("netplay: a packet to {to} wasn't sent: {e}");
        }
    }

    fn recv(&mut self) -> Option<(SocketAddr, Vec<u8>)> {
        let mut buf = [0; 2048];
        // Some systems report that an earlier packet found nobody (a guest who closed the game) as
        // an error here: there may be others behind it.
        for _ in 0..64 {
            match self.socket.recv_from(&mut buf) {
                Ok((n, from)) => return Some((from, buf[..n].to_vec())),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return None,
                Err(_) => {}
            }
        }
        None
    }
}

/// How bad a pretend network is.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weather {
    /// How long a packet takes one way, in milliseconds. A ping is twice this.
    pub latency_ms: f32,
    /// How much longer some take, at most: packets overtake each other.
    pub jitter_ms: f32,
    /// How many of a hundred packets are lost.
    pub loss: f32,
    /// How many of a hundred arrive twice.
    pub twice: f32,
}

impl Default for Weather {
    /// A fair connection between two homes in one country.
    fn default() -> Self {
        Weather { latency_ms: 40.0, jitter_ms: 10.0, loss: 2.0, twice: 0.5 }
    }
}

struct Air {
    now: Duration,
    weather: Weather,
    seed: u64,
    /// On its way: when it lands, in the order sent, from, to, what.
    flying: BTreeMap<(Duration, u64), (SocketAddr, SocketAddr, Vec<u8>)>,
    sent: u64,
    bytes: u64,
    /// Machines whose cable has been pulled.
    cut: Vec<SocketAddr>,
}

impl Air {
    /// 0 to 1, the same sequence every time.
    fn chance(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A pretend network inside one program, as slow and lossy as asked and the same every time, for
/// tests. Its clock moves when told to.
#[derive(Clone)]
pub struct PretendNet(Rc<RefCell<Air>>);

impl PretendNet {
    pub fn new(weather: Weather, seed: u64) -> PretendNet {
        let (now, flying, cut) = (Duration::ZERO, BTreeMap::new(), Vec::new());
        PretendNet(Rc::new(RefCell::new(Air { now, weather, seed, flying, sent: 0, bytes: 0, cut })))
    }

    /// A machine on this network.
    pub fn link(&self, address: SocketAddr) -> PretendLink {
        PretendLink { net: self.clone(), address }
    }

    pub fn set_time(&self, now: Duration) {
        self.0.borrow_mut().now = now;
    }

    pub fn set_weather(&self, weather: Weather) {
        self.0.borrow_mut().weather = weather;
    }

    /// Pulls a machine's cable: nothing more goes to it or comes from it.
    pub fn cut(&self, address: SocketAddr) {
        self.0.borrow_mut().cut.push(address);
    }

    /// Packets and bytes sent so far.
    pub fn sent(&self) -> (u64, u64) {
        let a = self.0.borrow();
        (a.sent, a.bytes)
    }
}

/// One machine's end of a [`PretendNet`].
pub struct PretendLink {
    net: PretendNet,
    address: SocketAddr,
}

impl Link for PretendLink {
    fn send(&mut self, to: SocketAddr, packet: &[u8]) {
        let mut a = self.net.0.borrow_mut();
        a.sent += 1;
        a.bytes += packet.len() as u64;
        if a.cut.contains(&to) || a.cut.contains(&self.address) || a.chance() * 100.0 < a.weather.loss {
            return;
        }
        let copies = if a.chance() * 100.0 < a.weather.twice { 2 } else { 1 };
        for copy in 0..copies {
            let ms = a.weather.latency_ms + a.chance() * a.weather.jitter_ms;
            let lands = a.now + Duration::from_secs_f32(ms.max(0.0) / 1000.0);
            let order = a.sent * 2 + copy;
            a.flying.insert((lands, order), (self.address, to, packet.to_vec()));
        }
    }

    fn recv(&mut self) -> Option<(SocketAddr, Vec<u8>)> {
        let mut a = self.net.0.borrow_mut();
        let now = a.now;
        let key =
            a.flying.iter().take_while(|(k, _)| k.0 <= now).find(|(_, p)| p.1 == self.address).map(|(k, _)| *k)?;
        a.flying.remove(&key).map(|(from, _, bytes)| (from, bytes))
    }
}
