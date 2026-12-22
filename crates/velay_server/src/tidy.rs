//! Keeps build folders from growing without end. Cargo never deletes a compiled library: every
//! change to a game or the engine leaves the old version beside the new one in `target/*/deps`,
//! and a week of building (hot reloads included) reaches tens of GB and hundreds of thousands
//! of files, which also slows every hot build that lists the folder. `tidy` removes what no
//! build can use again.
//!
//! What stays: the newest few builds of every library (several can be current at once, built
//! with different features), anything a hot build links to (`.velay/hot/libs`), and anything
//! written in the last day (a build in progress, and everything a fresh build made). What goes: older builds of each library,
//! with the build-script output and fingerprints that went with them, and incremental caches
//! nobody has used for two days.
//!
//! Cargo lays a profile's folder out in one of two ways, and both are tidied. Up to 1.99 every
//! library is a file in `deps/` named `lib<crate>-<hash>.*`, beside `build/<crate>-<hash>/`
//! and `.fingerprint/<crate>-<hash>/` folders. From 1.100 each build of a crate is one folder,
//! `build/<crate>/<hash>/`, holding its libraries, build-script output and fingerprint.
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
/// A build of a library (its files in `deps`, its folders in `build` and `.fingerprint`) is only
/// removed once it has gone unwritten this long. One crate can have many builds current at
/// once: for the host and the target, in two versions, with and without a feature, its build
/// script and that script's output. Counting alone took some of those from a build folder made
/// minutes before; ones a day old that are also past the newest few are the leftovers.
const SETTLED: Duration = Duration::from_secs(24 * 3600);
/// Incremental caches unused this long are dropped. They only make the next compile of a crate
/// faster, and a week of them reached 43 GB.
const STALE: Duration = Duration::from_secs(2 * 24 * 3600);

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
    // A profile's folder has `deps` (the older layout) or `build` (either layout).
    let is_profile = |p: &Path| p.join("deps").is_dir() || p.join("build").is_dir();
    for e in std::fs::read_dir(target).into_iter().flatten().flatten() {
        let p = e.path();
        if is_profile(&p) {
            profiles.push(p);
        } else if p.is_dir() {
            // A target triple's folder holds its own profiles.
            for f in std::fs::read_dir(&p).into_iter().flatten().flatten() {
                if is_profile(&f.path()) {
                    profiles.push(f.path());
                }
            }
        }
    }
    for profile in profiles {
        report += prune_deps(&profile.join("deps"), KEEP, protect, dry);
        report += prune_build_folders(&profile.join("build"), KEEP, protect, dry);
        report += prune_build_folders(&profile.join(".fingerprint"), KEEP, protect, dry);
        report += prune_incremental(&profile.join("incremental"), dry);
    }
    report
}

/// When a build's folder was last written: the newest of the folder, what is in it, and what
/// is in those (its `out`, its fingerprint). Cargo rewrites a fingerprint when it reuses a
/// build, so this is when the build was last made or last found current.
fn last_written(dir: &Path) -> SystemTime {
    let of = |p: &Path| p.symlink_metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    let mut newest = of(dir);
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        newest = newest.max(of(&e.path()));
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            for f in std::fs::read_dir(e.path()).into_iter().flatten().flatten() {
                newest = newest.max(of(&f.path()));
            }
        }
    }
    newest
}

/// Keeps the newest `keep` builds of each crate among the folders of a profile's `build` or
/// `.fingerprint`: `<crate>-<hash>/` folders (the older layout: build-script output, and
/// fingerprints), or `<crate>/<hash>/` folders (the newer one: each is a whole build of the
/// crate, libraries included). A build with a library a hot build links to stays, and so does
/// any written in the last day ([`SETTLED`]).
pub fn prune_build_folders(dir: &Path, keep: usize, protect: &HashSet<PathBuf>, dry: bool) -> Report {
    let now = SystemTime::now();
    // crate -> its builds' folders
    let mut builds: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        match split_hash(&name) {
            Some((krate, _)) => builds.entry(krate.to_string()).or_default().push(e.path()),
            // The newer layout: a crate's folder, with a folder for each build of it.
            None => {
                let inner = std::fs::read_dir(e.path()).into_iter().flatten().flatten();
                let hashes = inner.filter(|h| h.file_type().is_ok_and(|t| t.is_dir())).map(|h| h.path());
                builds.entry(name).or_default().extend(hashes);
            }
        }
    }
    let protected: Vec<&PathBuf> = protect.iter().collect();
    let mut report = Report::default();
    for folders in builds.values() {
        let mut order: Vec<(SystemTime, &PathBuf)> = folders.iter().map(|f| (last_written(f), f)).collect();
        order.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (t, folder) in order.into_iter().skip(keep) {
            let recent = now.duration_since(t).unwrap_or_default() < SETTLED;
            let linked = std::fs::canonicalize(folder).is_ok_and(|c| protected.iter().any(|p| p.starts_with(&c)));
            if recent || linked {
                continue;
            }
            let size = folder_size(folder);
            if dry || std::fs::remove_dir_all(folder).is_ok() {
                report += size;
            }
        }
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

/// Keeps the newest `keep` builds (by hash) of each library in a `deps` folder, and any written
/// in the last day ([`SETTLED`]): a crate built for the host and the target, or in two versions,
/// has more than a few current at once.
pub fn prune_deps(deps: &Path, keep: usize, protect: &HashSet<PathBuf>, dry: bool) -> Report {
    let now = SystemTime::now();
    // name -> hash -> (newest mtime, files)
    let mut libs: BTreeMap<String, BTreeMap<String, Build>> = BTreeMap::new();
    for e in std::fs::read_dir(deps).into_iter().flatten().flatten() {
        let file = e.file_name().to_string_lossy().into_owned();
        let Some((name, hash)) = split_hash(&file) else { continue };
        let Ok(meta) = e.path().symlink_metadata() else { continue };
        let t = meta.modified().unwrap_or(now);
        let slot = libs
            .entry(name.to_string())
            .or_default()
            .entry(hash.to_string())
            .or_insert((SystemTime::UNIX_EPOCH, Vec::new()));
        slot.0 = slot.0.max(t);
        // A build's debug symbols can be a folder (`<name>-<hash>.dSYM` on macOS): it counts
        // as everything in it.
        let size = if meta.is_dir() { folder_size(&e.path()).bytes } else { meta.len() };
        slot.1.push((e.path(), size));
    }
    let mut report = Report::default();
    for builds in libs.values() {
        let mut order: Vec<_> = builds.values().collect();
        order.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (t, files) in order.into_iter().skip(keep) {
            let recent = now.duration_since(*t).unwrap_or_default() < SETTLED;
            let linked = files.iter().any(|(p, _)| std::fs::canonicalize(p).is_ok_and(|c| protect.contains(&c)));
            if recent || linked {
                continue;
            }
            for (p, size) in files {
                let gone = dry
                    || if p.is_dir() { std::fs::remove_dir_all(p).is_ok() } else { std::fs::remove_file(p).is_ok() };
                if gone {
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

/// Drops incremental caches nobody has used for two days ([`STALE`]).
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
        let old = SystemTime::now() - Duration::from_secs(48 * 3600);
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

    /// Sets when a file or folder was last written.
    fn aged(p: &Path, at: SystemTime) {
        let f = std::fs::File::options().read(true).write(!p.is_dir()).open(p).unwrap();
        f.set_modified(at).unwrap();
    }

    /// The older layout's other folders: each old library's build-script output and
    /// fingerprint go with it, and a debug-symbols folder in `deps` goes like a file.
    #[test]
    fn build_script_output_fingerprints_and_symbol_folders_go_with_old_builds() {
        let dir = std::env::temp_dir().join(format!("velay_tidy_scripts_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let profile = dir.join("debug");
        let old = SystemTime::now() - Duration::from_secs(48 * 3600);
        let mut made = Vec::new();
        for i in 0..6u64 {
            let at = old - Duration::from_secs(60 * (6 - i));
            let name = format!("wgpu-{:016x}", i + 1);
            for (sub, file) in [("build", "out/shaders.bin"), (".fingerprint", "invoked.timestamp")] {
                let f = profile.join(sub).join(&name).join(file);
                std::fs::create_dir_all(f.parent().unwrap()).unwrap();
                std::fs::write(&f, vec![0u8; 50]).unwrap();
                for p in [f.as_path(), f.parent().unwrap(), &profile.join(sub).join(&name)] {
                    aged(p, at);
                }
            }
            let sym = profile.join("deps").join(format!("game-{:016x}.dSYM", i + 1));
            std::fs::create_dir_all(sym.join("Contents")).unwrap();
            std::fs::write(sym.join("Contents/info"), vec![0u8; 30]).unwrap();
            aged(&sym, at);
            made.push((profile.join("build").join(&name), profile.join(".fingerprint").join(&name), sym));
        }
        let r = tidy_target(&dir, &HashSet::new(), false);
        // The two oldest of six go, in all three places: 2 x (50 + 50 + 30) bytes.
        assert_eq!(r.bytes, 260, "{r:?}");
        for (i, (build, print, sym)) in made.iter().enumerate() {
            assert_eq!([build.exists(), print.exists(), sym.exists()], [i >= 2; 3], "build {i}");
        }
        std::fs::remove_dir_all(dir).ok();
    }

    /// Cargo 1.100's layout: each build of a crate is a folder, `build/<crate>/<hash>/`. The
    /// newest few stay, a build whose library a hot build links to stays, the rest go whole.
    #[test]
    fn the_newer_layouts_old_builds_go_whole() {
        let dir = std::env::temp_dir().join(format!("velay_tidy_nested_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let krate = dir.join("debug/build/velay_core");
        let old = SystemTime::now() - Duration::from_secs(48 * 3600);
        let mut made = Vec::new();
        for i in 0..7u64 {
            let build = krate.join(format!("{:016x}", i + 1));
            let lib = build.join("out").join(format!("libvelay_core-{:016x}.rlib", i + 1));
            std::fs::create_dir_all(lib.parent().unwrap()).unwrap();
            std::fs::create_dir_all(build.join("fingerprint")).unwrap();
            std::fs::write(&lib, vec![0u8; 100]).unwrap();
            std::fs::write(build.join("fingerprint/lib"), vec![0u8; 10]).unwrap();
            let at = old - Duration::from_secs(60 * (7 - i));
            for p in
                [lib.as_path(), &build.join("fingerprint/lib"), &build.join("out"), &build.join("fingerprint"), &build]
            {
                aged(p, at);
            }
            made.push((build, lib));
        }
        // The oldest build's library is what a hot build links to.
        let protect: HashSet<PathBuf> = [std::fs::canonicalize(&made[0].1).unwrap()].into();
        let dry = tidy_target(&dir, &protect, true);
        assert_eq!(dry, Report { files: 4, bytes: 220 }, "seven builds: four kept, one linked, two to go");
        assert!(made.iter().all(|(b, _)| b.exists()), "a dry run removes nothing");
        assert_eq!(tidy_target(&dir, &protect, false), dry);
        let left: Vec<bool> = made.iter().map(|(b, _)| b.exists()).collect();
        assert_eq!(left, [true, false, false, true, true, true, true]);
        // Builds made in the last day are never touched, however many there are: they are the
        // newest, so the older ones give way to them, all but the linked one.
        for i in 10..20u64 {
            std::fs::create_dir_all(krate.join(format!("{i:016x}/out"))).unwrap();
        }
        tidy_target(&dir, &protect, false);
        assert!((10..20u64).all(|i| krate.join(format!("{i:016x}")).exists()));
        let left: Vec<bool> = made.iter().map(|(b, _)| b.exists()).collect();
        assert_eq!(left, [true, false, false, false, false, false, false]);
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

    #[test]
    fn incremental_caches_go_after_two_days() {
        let dir = std::env::temp_dir().join(format!("velay_tidy_incremental_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (name, hours) in [("game-old", 49), ("game-recent", 47)] {
            let cache = dir.join(name);
            std::fs::create_dir_all(&cache).unwrap();
            std::fs::write(cache.join("query-cache.bin"), vec![0u8; 100]).unwrap();
            aged(&cache, SystemTime::now() - Duration::from_secs(hours * 3600));
        }
        let dry = prune_incremental(&dir, true);
        assert!(dir.join("game-old").exists(), "a dry run only counts");
        assert_eq!(dry, Report { files: 1, bytes: 100 });
        assert_eq!(prune_incremental(&dir, false), dry);
        assert!(!dir.join("game-old").exists() && dir.join("game-recent").exists());
        std::fs::remove_dir_all(dir).ok();
    }
}
