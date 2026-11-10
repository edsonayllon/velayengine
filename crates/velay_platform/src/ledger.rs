//! Velay credits: the price table, the local ledger, and the [`Meter`] trait.
//!
//! **Ledger.** `<velay home>/ledger.jsonl` is append-only. Each line is an [`Entry`] whose `hash`
//! is BLAKE3 over the entry (with `hash` empty) and whose `prev` is the previous entry's hash, so
//! editing or removing any line breaks the chain. `ledger.head` records the last entry's seq and
//! hash, so cutting lines off the end is caught too. Every read verifies the whole chain and
//! refuses to spend from a broken one. (A local chain can't stop someone who rewrites every line
//! and the head; the cloud service is the authority for paid credits and anchors the head.
//! Locally the chain catches corruption, bugs and casual edits.)
//!
//! **Flow.** Async generation jobs run reserve → commit (charge the actual cost, released hold)
//! or reserve → refund (the job failed). Balance = grants − commits; available = balance − holds.
//!
//! Wall-clock timestamps here are bookkeeping only; nothing in the simulation reads them.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ----- prices -----

/// One priced provider operation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Price {
    /// US cents per unit.
    pub cents: u32,
    /// What one unit is: `world`, `model`, `clip`, `100 characters`…
    pub unit: String,
    #[serde(default)]
    pub description: String,
}

/// Prices per operation id (`<provider>.<operation>`, e.g. `meshy.text_to_3d_preview`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PriceTable {
    pub currency: String,
    pub ops: BTreeMap<String, Price>,
}

const DEFAULT_PRICES: &str = include_str!("prices.json");

impl Default for PriceTable {
    fn default() -> Self {
        serde_json::from_str(DEFAULT_PRICES).expect("built-in prices.json is valid")
    }
}

impl PriceTable {
    /// The built-in prices, with entries from `<home>/prices.json` (same format) added or
    /// replacing them.
    pub fn load(home: &Path) -> Result<PriceTable> {
        let mut table = PriceTable::default();
        let path = home.join("prices.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let custom: PriceTable = serde_json::from_str(&text)
                    .with_context(|| format!("{} is not a valid price table", path.display()))?;
                table.ops.extend(custom.ops);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        }
        Ok(table)
    }

    /// The cost of `units` of `op`, in cents.
    pub fn estimate(&self, op: &str, units: u32) -> Result<u32> {
        let p = self.ops.get(op).with_context(|| {
            format!(
                "no price for operation {op:?}; priced operations: {}",
                self.ops.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        })?;
        Ok(p.cents.saturating_mul(units.max(1)))
    }

    /// The provider id an operation belongs to (the part before the first `.`).
    pub fn provider_of(op: &str) -> &str {
        op.split('.').next().unwrap_or(op)
    }
}

/// `$1.25` for 125 cents.
pub fn dollars(cents: i64) -> String {
    let sign = if cents < 0 { "-" } else { "" };
    format!("{sign}${}.{:02}", cents.abs() / 100, cents.abs() % 100)
}

// ----- the metering trait -----

/// Money held for one in-flight generation job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reservation {
    /// Unique id; pass it back to commit or refund.
    pub id: String,
    /// The operation id, e.g. `meshy.text_to_3d_preview`.
    pub op: String,
    /// Cents held. Commit never charges more than this.
    pub cents: u32,
    /// False for BYOK jobs (nothing is held or charged).
    pub metered: bool,
}

/// Meters a paid generation job. Providers call it around every request that spends credits:
///
/// ```ignore
/// let r = meter.reserve("meshy.text_to_3d_preview", prices.estimate("meshy.text_to_3d_preview", 1)?)?;
/// match run_job() {
///     Ok(out) => { meter.commit(&r, out.actual_cents.unwrap_or(r.cents))?; Ok(out) }
///     Err(e) => { meter.refund(&r)?; Err(e) }
/// }
/// ```
///
/// A reservation must end in exactly one commit or refund; ending it twice is an error.
pub trait Meter: Send + Sync {
    /// Holds `est_cents` for `op`, or fails with an actionable error when the balance is short.
    fn reserve(&self, op: &str, est_cents: u32) -> Result<Reservation>;
    /// Charges `actual_cents` (capped at the reserved amount) and releases the hold.
    fn commit(&self, r: &Reservation, actual_cents: u32) -> Result<()>;
    /// Releases the hold without charging (the job failed or was cancelled).
    fn refund(&self, r: &Reservation) -> Result<()>;
}

/// The meter for BYOK requests: the user pays the provider directly, so nothing is held.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopMeter;

impl Meter for NoopMeter {
    fn reserve(&self, op: &str, _est_cents: u32) -> Result<Reservation> {
        Ok(Reservation { id: format!("byok-{}", new_id()), op: op.to_string(), cents: 0, metered: false })
    }
    fn commit(&self, _r: &Reservation, _actual_cents: u32) -> Result<()> {
        Ok(())
    }
    fn refund(&self, _r: &Reservation) -> Result<()> {
        Ok(())
    }
}

// ----- the ledger -----

/// What a ledger line records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Credits added (purchase, plan allowance, promo). `cents` > 0.
    Grant,
    /// Credits held for a job. `cents` = amount held.
    Reserve,
    /// A job finished: `cents` charged, the reservation's hold released.
    Commit,
    /// A job failed: the reservation's hold released, nothing charged.
    Refund,
}

/// One ledger line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub seq: u64,
    /// Unix seconds.
    pub ts: u64,
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reservation: Option<String>,
    pub cents: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The previous entry's hash (64 zeros for the first entry).
    pub prev: String,
    /// BLAKE3 of this entry serialized with `hash` empty.
    pub hash: String,
}

impl Entry {
    fn compute_hash(&self) -> String {
        let mut c = self.clone();
        c.hash.clear();
        blake3::hash(&serde_json::to_vec(&c).expect("entries serialize")).to_hex().to_string()
    }
}

const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Serialize, Deserialize)]
struct Head {
    seq: u64,
    hash: String,
}

/// Totals replayed from a verified ledger.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Balance {
    /// Grants minus commits.
    pub balance_cents: i64,
    /// Held by open reservations.
    pub held_cents: i64,
    /// What can be reserved now: balance − held.
    pub available_cents: i64,
    /// Open reservations (id → cents).
    #[serde(skip)]
    pub open: BTreeMap<String, i64>,
    pub entries: u64,
}

/// The local credits ledger. Safe to share between threads; appends from several processes are
/// serialized by a lock file.
pub struct Ledger {
    home: PathBuf,
    guard: Mutex<()>,
}

impl Ledger {
    pub fn open(home: &Path) -> Ledger {
        Ledger { home: home.to_path_buf(), guard: Mutex::new(()) }
    }

    /// `<home>/ledger.jsonl`.
    pub fn path(&self) -> PathBuf {
        self.home.join("ledger.jsonl")
    }

    fn head_path(&self) -> PathBuf {
        self.home.join("ledger.head")
    }

    /// Reads and verifies every entry. Errors name the first bad line.
    pub fn entries(&self) -> Result<Vec<Entry>> {
        let path = self.path();
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let mut out: Vec<Entry> = Vec::new();
        let mut prev = GENESIS.to_string();
        for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let n = i + 1;
            let e: Entry = serde_json::from_str(line)
                .with_context(|| format!("{} line {n} is not a ledger entry; the ledger is corrupt", path.display()))?;
            if e.prev != prev || e.compute_hash() != e.hash || e.seq != out.len() as u64 + 1 {
                bail!(
                    "{} line {n} fails its hash chain check: the ledger was edited or corrupted. \
                     Restore it from a backup, or contact support with the file",
                    path.display()
                );
            }
            prev = e.hash.clone();
            out.push(e);
        }
        match std::fs::read_to_string(self.head_path()) {
            Ok(h) => {
                let head: Head = serde_json::from_str(&h).context("ledger.head is not valid JSON")?;
                let last = out.last().map(|e| (e.seq, e.hash.as_str())).unwrap_or((0, GENESIS));
                if (head.seq, head.hash.as_str()) != last {
                    bail!(
                        "{} ends at entry {} but ledger.head records entry {}: entries were removed. \
                         Restore it from a backup",
                        path.display(),
                        last.0,
                        head.seq
                    );
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && out.is_empty() => {}
            Err(_) => bail!("ledger.head is missing next to {}; the ledger can't be verified", path.display()),
        }
        Ok(out)
    }

    /// Current totals.
    pub fn balance(&self) -> Result<Balance> {
        Ok(replay(&self.entries()?))
    }

    /// The last `limit` entries, newest last.
    pub fn history(&self, limit: usize) -> Result<Vec<Entry>> {
        let e = self.entries()?;
        Ok(e[e.len().saturating_sub(limit)..].to_vec())
    }

    /// Adds credits (a purchase or allowance synced from the account). Not exposed to agents.
    pub fn grant(&self, cents: u32, note: &str) -> Result<Entry> {
        if cents == 0 {
            bail!("a grant must be more than 0 cents");
        }
        self.append(|_| Ok((Kind::Grant, None, None, cents as i64, Some(note.to_string()))))
    }

    /// Runs `make` against the verified state and appends the entry it returns, under the
    /// in-process mutex and the cross-process lock file.
    fn append(
        &self,
        make: impl FnOnce(&Balance) -> Result<(Kind, Option<String>, Option<String>, i64, Option<String>)>,
    ) -> Result<Entry> {
        let _g = self.guard.lock().unwrap_or_else(|p| p.into_inner());
        crate::keys::make_private_dir(&self.home)?;
        let _lock = FileLock::acquire(&self.home.join("ledger.lock"))?;
        let entries = self.entries()?;
        let state = replay(&entries);
        let (kind, op, reservation, cents, note) = make(&state)?;
        let mut e = Entry {
            seq: entries.len() as u64 + 1,
            ts: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            kind,
            op,
            reservation,
            cents,
            note,
            prev: entries.last().map(|e| e.hash.clone()).unwrap_or_else(|| GENESIS.to_string()),
            hash: String::new(),
        };
        e.hash = e.compute_hash();
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(self.path()).with_context(|| format!("opening {}", self.path().display()))?;
        writeln!(f, "{}", serde_json::to_string(&e)?)?;
        f.sync_all()?;
        crate::write_private(
            &self.head_path(),
            &serde_json::to_string(&Head { seq: e.seq, hash: e.hash.clone() })?,
            0o600,
        )?;
        Ok(e)
    }
}

fn replay(entries: &[Entry]) -> Balance {
    let mut b = Balance { entries: entries.len() as u64, ..Default::default() };
    for e in entries {
        match e.kind {
            Kind::Grant => b.balance_cents += e.cents,
            Kind::Reserve => {
                if let Some(r) = &e.reservation {
                    b.open.insert(r.clone(), e.cents);
                }
            }
            Kind::Commit => {
                b.balance_cents -= e.cents;
                if let Some(r) = &e.reservation {
                    b.open.remove(r);
                }
            }
            Kind::Refund => {
                if let Some(r) = &e.reservation {
                    b.open.remove(r);
                }
            }
        }
    }
    b.held_cents = b.open.values().sum();
    b.available_cents = b.balance_cents - b.held_cents;
    b
}

impl Meter for Ledger {
    fn reserve(&self, op: &str, est_cents: u32) -> Result<Reservation> {
        let id = new_id();
        let e = self.append(|s| {
            if (est_cents as i64) > s.available_cents {
                bail!(
                    "not enough Velay credits for {op}: it needs about {}, and {} is available. \
                     Buy credits, or bring your own key for the provider with platform.set_key \
                     (BYOK requests are free)",
                    dollars(est_cents as i64),
                    dollars(s.available_cents)
                );
            }
            Ok((Kind::Reserve, Some(op.to_string()), Some(id.clone()), est_cents as i64, None))
        })?;
        Ok(Reservation { id: e.reservation.unwrap_or(id), op: op.to_string(), cents: est_cents, metered: true })
    }

    fn commit(&self, r: &Reservation, actual_cents: u32) -> Result<()> {
        self.append(|s| {
            let held = *s
                .open
                .get(&r.id)
                .with_context(|| format!("reservation {} is not open (already committed or refunded?)", r.id))?;
            let charged = (actual_cents as i64).min(held);
            let note = (actual_cents as i64 > held)
                .then(|| format!("actual {} capped at the reserved amount", dollars(actual_cents as i64)));
            Ok((Kind::Commit, Some(r.op.clone()), Some(r.id.clone()), charged, note))
        })?;
        Ok(())
    }

    fn refund(&self, r: &Reservation) -> Result<()> {
        self.append(|s| {
            let held = *s
                .open
                .get(&r.id)
                .with_context(|| format!("reservation {} is not open (already committed or refunded?)", r.id))?;
            Ok((Kind::Refund, Some(r.op.clone()), Some(r.id.clone()), held, None))
        })?;
        Ok(())
    }
}

/// An alias kept for readers looking for "the ledger's meter": [`Ledger`] implements [`Meter`].
pub type LedgerMeter = Ledger;

/// A unique-enough id: time, process and a counter, hashed.
pub(crate) fn new_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let h = blake3::hash(format!("{t}:{}:{n}", std::process::id()).as_bytes()).to_hex();
    format!("r_{}", &h[..16])
}

/// A lock file held while appending; stale locks (a crashed process) expire after 10 s.
struct FileLock(PathBuf);

impl FileLock {
    fn acquire(path: &Path) -> Result<FileLock> {
        let t0 = Instant::now();
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => return Ok(FileLock(path.to_path_buf())),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|m| m.elapsed().ok())
                        .is_some_and(|age| age > Duration::from_secs(10));
                    if stale {
                        let _ = std::fs::remove_file(path);
                        continue;
                    }
                    if t0.elapsed() > Duration::from_secs(5) {
                        bail!("the credits ledger is locked by another process ({}); try again", path.display());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(e).with_context(|| format!("locking {}", path.display())),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_seeded_and_overridable() {
        let home = crate::test_home("prices");
        let t = PriceTable::load(&home).unwrap();
        assert_eq!(t.estimate("worldlabs.world_draft", 1).unwrap(), 15);
        assert_eq!(t.estimate("elevenlabs.sfx", 3).unwrap(), 6);
        assert!(t.estimate("nope.op", 1).unwrap_err().to_string().contains("meshy.text_to_3d_preview"));
        std::fs::write(
            home.join("prices.json"),
            r#"{"currency":"usd","ops":{"elevenlabs.sfx":{"cents":5,"unit":"clip"}}}"#,
        )
        .unwrap();
        let t = PriceTable::load(&home).unwrap();
        assert_eq!(t.estimate("elevenlabs.sfx", 1).unwrap(), 5);
        assert_eq!(t.estimate("meshy.text_to_3d_preview", 1).unwrap(), 20);
        assert_eq!(dollars(15), "$0.15");
        assert_eq!(dollars(-250), "-$2.50");
    }

    #[test]
    fn reserve_commit_refund() {
        let l = Ledger::open(&crate::test_home("ledger"));
        assert_eq!(l.balance().unwrap().available_cents, 0);
        let e = l.reserve("meshy.text_to_3d_preview", 20).unwrap_err().to_string();
        assert!(e.contains("platform.set_key") && e.contains("$0.20"), "{e}");
        l.grant(100, "test top-up").unwrap();
        let a = l.reserve("meshy.text_to_3d_preview", 20).unwrap();
        let b = l.reserve("worldlabs.world_draft", 15).unwrap();
        let s = l.balance().unwrap();
        assert_eq!((s.balance_cents, s.held_cents, s.available_cents), (100, 35, 65));
        l.commit(&a, 18).unwrap();
        l.refund(&b).unwrap();
        let s = l.balance().unwrap();
        assert_eq!((s.balance_cents, s.held_cents, s.available_cents), (82, 0, 82));
        assert!(l.commit(&a, 18).is_err(), "double commit");
        assert!(l.refund(&b).is_err(), "double refund");
        // Commit is capped at the reservation.
        let c = l.reserve("elevenlabs.sfx", 2).unwrap();
        l.commit(&c, 50).unwrap();
        assert_eq!(l.balance().unwrap().balance_cents, 80);
        assert_eq!(l.history(2).unwrap().len(), 2);
        assert!(l.reserve("worldlabs.world_hq", 250).is_err());
    }

    #[test]
    fn tampering_is_detected() {
        let home = crate::test_home("tamper");
        let l = Ledger::open(&home);
        l.grant(50, "a").unwrap();
        let r = l.reserve("elevenlabs.sfx", 2).unwrap();
        l.commit(&r, 2).unwrap();
        let text = std::fs::read_to_string(l.path()).unwrap();
        // Edit an amount.
        std::fs::write(l.path(), text.replacen("\"cents\":50", "\"cents\":5000", 1)).unwrap();
        let e = l.balance().unwrap_err().to_string();
        assert!(e.contains("line 1") && e.contains("hash chain"), "{e}");
        assert!(l.reserve("elevenlabs.sfx", 2).is_err(), "no spending from a broken chain");
        // Drop the last line (the commit): caught by the head.
        let lines: Vec<&str> = text.lines().collect();
        std::fs::write(l.path(), format!("{}\n", lines[..2].join("\n"))).unwrap();
        let e = l.balance().unwrap_err().to_string();
        assert!(e.contains("removed"), "{e}");
        std::fs::write(l.path(), text).unwrap();
        assert_eq!(l.balance().unwrap().balance_cents, 48);
    }

    #[test]
    fn concurrent_appends_keep_the_chain() {
        let l = std::sync::Arc::new(Ledger::open(&crate::test_home("concurrent")));
        l.grant(1000, "a").unwrap();
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let l = l.clone();
                std::thread::spawn(move || {
                    for _ in 0..5 {
                        let r = l.reserve("elevenlabs.sfx", 2).unwrap();
                        l.commit(&r, 2).unwrap();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let s = l.balance().unwrap();
        assert_eq!((s.balance_cents, s.entries), (960, 41));
    }
}
