//! Keeps build folders from growing without end. Cargo never deletes a compiled library: every
//! change to a game or the engine leaves the old version beside the new one in `target/*/deps`,
//! and a week of building (hot reloads included) reaches tens of GB and hundreds of thousands
//! of files, which also slows every hot build that lists the folder. `tidy` removes what no
//! build can use again.
//!
//! What stays: the newest few builds of every library (several can be current at once, built
//! with different features), anything a hot build links to (`.velay/hot/libs`), and anything
//! touched in the last minutes (a build in progress). What goes: older builds of each library,
//! and incremental caches nobody has used for a week.
//!
//! A project's own hot builds (`.velay/hot/b_*`) are kept the same way by [`prune_hot`]: the
//! newest few finished game libraries stay, because an unchanged game loads one instead of
//! compiling, and the rest go.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Builds of each library kept.
pub const KEEP: usize = 4;
/// Anything newer is left alone: a build may be writing it.
const FRESH: Duration = Duration::from_secs(600);
/// Incremental caches unused this long are dropped.
const STALE: Duration = Duration::from_secs(7 * 24 * 3600);

/// Finished game libraries kept in a project's hot folder: the one in use, and the ones before
/// it (going back to code as it was, or opening the project with another build of the engine,
/// loads one of those without compiling).
pub const KEEP_HOT: usize = 3;

/// What a tidy removed (or would remove, dry).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Report {
    pub files: usize,
    pub bytes: u64,
}

impl std::ops::AddAssign for Report {
    fn add_assign(&mut self, o: Report) {
        self.files += o.files;
        self.bytes += o.bytes;
    }
}

/// The libraries hot builds in `projects` link to (their `.velay/hot/libs` links), never removed.
pub fn hot_links(projects: &[PathBuf]) -> HashSet<PathBuf> {
    let mut keep = HashSet::new();
    for p in projects {
        let libs = p.join(".velay/hot/libs");
        for e in std::fs::read_dir(&libs).into_iter().flatten().flatten() {
            if let Ok(target) = std::fs::canonicalize(e.path()) {
                keep.insert(target);
            }
        }
    }
    keep
}

/// Tidies a cargo `target` folder: every profile in it (`debug`, `release`, and each target
/// triple's). `dry` only counts.
pub fn tidy_target(target: &Path, protect: &HashSet<PathBuf>, dry: bool) -> Report {
    let mut report = Report::default();
    let mut profiles = Vec::new();
    for e in std::fs::read_dir(target).into_iter().flatten().flatten() {
        let p = e.path();
        if p.join("deps").is_dir() {
            profiles.push(p);
        } else if p.is_dir() {
            // A target triple's folder holds its own profiles.
            for f in std::fs::read_dir(&p).into_iter().flatten().flatten() {
                if f.path().join("deps").is_dir() {
                    profiles.push(f.path());
                }
            }
        }
    }
    for profile in profiles {
        report += prune_deps(&profile.join("deps"), KEEP, protect, dry);
        report += prune_incremental(&profile.join("incremental"), dry);
    }
    report
}

/// Keeps a project's hot-build folder (`.velay/hot`) from growing. The newest `keep` finished
/// builds stay, newest by when each was last loaded (a finished build has a record, which every
/// load rewrites), and `using` always does. Older ones go; so does a folder with no record that
/// nobody has touched for minutes (a build that failed or was cut off, or one from before builds
/// were kept). A library that is still loaded somewhere stays mapped after its file is gone.
pub fn prune_hot(hot: &Path, keep: usize, using: Option<&Path>) -> Report {
    let now = SystemTime::now();
    let age = |p: &Path| p.metadata().and_then(|m| m.modified()).ok().and_then(|t| now.duration_since(t).ok());
    let mut finished = Vec::new();
    let mut report = Report::default();
    let mut remove = |dir: &Path| {
        let r = folder_size(dir);
        if std::fs::remove_dir_all(dir).is_ok() {
            report += r;
        }
    };
    for e in std::fs::read_dir(hot).into_iter().flatten().flatten() {
        let dir = e.path();
        let build = dir.is_dir() && e.file_name().to_string_lossy().starts_with('b');
        if !build || using == Some(dir.as_path()) {
            continue;
        }
        match age(&dir.join(crate::hot::RECORD)) {
            Some(used) => finished.push((used, dir)),
            None if age(&dir).is_none_or(|a| a >= FRESH) => remove(&dir),
            None => {}
        }
    }
    finished.sort();
    for (_, dir) in finished.into_iter().skip(keep.saturating_sub(using.is_some() as usize)) {
        remove(&dir);
    }
    report
}

/// One build of a library: when it was last written, and its files with their sizes.
type Build = (SystemTime, Vec<(PathBuf, u64)>);

/// Keeps the newest `keep` builds (by hash) of each library in a `deps` folder.
pub fn prune_deps(deps: &Path, keep: usize, protect: &HashSet<PathBuf>, dry: bool) -> Report {
    let now = SystemTime::now();
    // name -> hash -> (newest mtime, files)
    let mut libs: BTreeMap<String, BTreeMap<String, Build>> = BTreeMap::new();
    for e in std::fs::read_dir(deps).into_iter().flatten().flatten() {
        let file = e.file_name().to_string_lossy().into_owned();
        let Some((name, hash)) = split_hash(&file) else { continue };
        let Ok(meta) = e.path().symlink_metadata() else { continue };
        let t = meta.modified().unwrap_or(now);
        let slot = libs.entry(name.to_string()).or_default().entry(hash.to_string()).or_insert((SystemTime::UNIX_EPOCH, Vec::new()));
        slot.0 = slot.0.max(t);
        slot.1.push((e.path(), meta.len()));
    }
    let mut report = Report::default();
    for builds in libs.values() {
        let mut order: Vec<_> = builds.values().collect();
        order.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (t, files) in order.into_iter().skip(keep) {
            let recent = now.duration_since(*t).unwrap_or_default() < FRESH;
            let linked = files.iter().any(|(p, _)| std::fs::canonicalize(p).is_ok_and(|c| protect.contains(&c)));
            if recent || linked {
                continue;
            }
            for (p, size) in files {
                if dry || std::fs::remove_file(p).is_ok() {
                    report.files += 1;
                    report.bytes += size;
                }
            }
        }
    }
    report
}

/// `libvelay_core-0123456789abcdef.rlib` → (`velay_core`, `0123456789abcdef`).
fn split_hash(file: &str) -> Option<(&str, &str)> {
    let stem = file.split_once('.').map_or(file, |(s, _)| s);
    let (name, hash) = stem.rsplit_once('-')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((name.strip_prefix("lib").unwrap_or(name), hash))
}

/// Drops incremental caches nobody has used for a week.
fn prune_incremental(dir: &Path, dry: bool) -> Report {
    let mut report = Report::default();
    let now = SystemTime::now();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let used = e.metadata().and_then(|m| m.modified()).unwrap_or(now);
        if now.duration_since(used).unwrap_or_default() < STALE {
            continue;
        }
        let r = folder_size(&e.path());
        if dry || std::fs::remove_dir_all(e.path()).is_ok() {
            report += r;
        }
    }
    report
}

fn folder_size(dir: &Path) -> Report {
    let mut r = Report::default();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        match e.file_type() {
            Ok(t) if t.is_dir() => r += folder_size(&e.path()),
            Ok(_) => {
                r.files += 1;
                r.bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
            Err(_) => {}
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_builds_go_and_current_or_linked_ones_stay() {
        let dir = std::env::temp_dir().join(format!("velay_tidy_{}", std::process::id()));
        let deps = dir.join("debug/deps");
        std::fs::create_dir_all(&deps).unwrap();
        let old = SystemTime::now() - Duration::from_secs(3600);
        let mut made = Vec::new();
        for i in 0..7u64 {
            let p = deps.join(format!("libvelay_core-{:016x}.rlib", i + 1));
            std::fs::write(&p, vec![0u8; 100]).unwrap();
            // Older hashes are older files.
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(old - Duration::from_secs(60 * (7 - i))).unwrap();
            made.push(p);
        }
        // The oldest is what a hot build links to.
        let protect: HashSet<PathBuf> = [std::fs::canonicalize(&made[0]).unwrap()].into();
        assert_eq!(split_hash("libvelay_core-0000000000000001.rlib"), Some(("velay_core", "0000000000000001")));
        let dry = tidy_target(&dir, &protect, true);
        assert_eq!(dry.files, 2, "seven builds, the newest four kept and one linked");
        assert!(made.iter().all(|p| p.exists()), "a dry run removes nothing");
        let r = tidy_target(&dir, &protect, false);
        assert_eq!(r, Report { files: 2, bytes: 200 });
        assert!(made[0].exists() && !made[1].exists() && !made[2].exists() && made[6].exists());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_project_keeps_its_newest_few_game_libraries() {
        let hot = std::env::temp_dir().join(format!("velay_tidy_hot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&hot);
        let now = SystemTime::now();
        let aged = |p: &Path, secs: u64| {
            // A folder can't be opened for writing; setting its time needs only that it's ours.
            let f = std::fs::File::options().read(true).write(!p.is_dir()).open(p).unwrap();
            f.set_modified(now - Duration::from_secs(secs)).unwrap()
        };
        // Five finished builds, b_0 loaded longest ago.
        for i in 0..5u64 {
            let dir = hot.join(format!("b_{i}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("lib.dylib"), vec![0u8; 100]).unwrap();
            std::fs::write(dir.join(crate::hot::RECORD), b"{}").unwrap();
            aged(&dir.join(crate::hot::RECORD), 3600 * (5 - i));
        }
        // A build cut off long ago, one from before builds were kept, and one under way now.
        for (name, secs) in [("b_cut", 3600), ("b123_1", 3600), ("b_now", 0)] {
            std::fs::create_dir_all(hot.join(name)).unwrap();
            aged(&hot.join(name), secs);
        }
        // What isn't a build is never touched.
        std::fs::create_dir_all(hot.join("incr")).unwrap();
        std::fs::create_dir_all(hot.join("libs")).unwrap();
        aged(&hot.join("libs"), 3600);

        let r = prune_hot(&hot, 3, Some(&hot.join("b_1")));
        let left = |name: &str| hot.join(name).exists();
        assert!(left("b_1"), "the build in use stays, however old");
        assert!(left("b_4") && left("b_3") && !left("b_2") && !left("b_0"), "then the newest, three in all");
        assert!(!left("b_cut") && !left("b123_1") && left("b_now"), "unfinished ones go once they're stale");
        assert!(left("incr") && left("libs"));
        assert_eq!(r.files, 4, "two builds of a library and a record each");
        std::fs::remove_dir_all(hot).ok();
    }
}
