//! Recorded proofs (plan: move 8): each real run on a target writes what it proved and at which
//! level, so the status of a feature is read from records instead of written by hand.
//!
//! Records are JSON lines in `<engine>/target/velay-proofs.jsonl` (`VELAY_PROOFS` overrides it).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;

/// How strongly something was proved, weakest first (plan: "Proof levels").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    TypeChecks,
    Host,
    Simulator,
    Device,
    Confirmed,
}

/// One recorded run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proof {
    /// What was proved, e.g. `export.smoke`.
    pub item: String,
    pub level: Level,
    /// The export target or device it ran on.
    pub target: String,
    pub detail: String,
    /// Seconds since the Unix epoch.
    pub at: u64,
    /// False when the run failed: the item is then not proved at any level.
    #[serde(default = "yes")]
    pub passed: bool,
}

fn yes() -> bool {
    true
}

/// Where proofs are kept.
pub fn path() -> PathBuf {
    std::env::var_os("VELAY_PROOFS")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::engine_dir().join("target/velay-proofs.jsonl"))
}

/// Appends a proof. Failing to write is reported, never fatal to the run that earned it.
pub fn record(item: &str, level: Level, target: &str, detail: &str) {
    record_result(item, level, target, detail, true);
}

/// Appends the result of a run, passed or failed.
pub fn record_result(item: &str, level: Level, target: &str, detail: &str, passed: bool) {
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let proof = Proof { item: item.into(), level, target: target.into(), detail: detail.into(), at, passed };
    let path = path();
    let written = path
        .parent()
        .map(std::fs::create_dir_all)
        .transpose()
        .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(&path))
        .and_then(|mut f| writeln!(f, "{}", serde_json::to_string(&proof).unwrap_or_default()));
    if let Err(e) = written {
        eprintln!("  couldn't record the proof in {}: {e}", path.display());
    }
}

/// Every proof on record, oldest first. Unreadable lines are skipped.
pub fn all() -> Vec<Proof> {
    std::fs::read_to_string(path()).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// The latest proof of each item on each target, for `velay doctor`.
pub fn summary() -> Value {
    let mut latest = std::collections::BTreeMap::new();
    for p in all() {
        latest.insert((p.item.clone(), p.target.clone()), p);
    }
    Value::Array(
        latest
            .into_values()
            .map(|p| json!({"item": p.item, "target": p.target, "level": p.level, "detail": p.detail, "at": p.at, "passed": p.passed}))
            .collect(),
    )
}

/// The level a simulator or device target proves when its smoke run passes.
pub fn smoke_level(target: &str) -> Level {
    if target.ends_with("-sim") { Level::Simulator } else { Level::Host }
}

/// One test binary's result, from `cargo test` output.
#[derive(Clone, Debug, PartialEq)]
pub struct TestRun {
    /// `lib`, or the integration test's name.
    pub name: String,
    pub passed: u32,
    pub failed: u32,
}

/// Reads `cargo test` output (stdout and stderr together) into one result per test binary.
/// Doc-test sections and binaries with no tests are left out.
pub fn parse_cargo_test(text: &str) -> Vec<TestRun> {
    let mut out = Vec::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Running ") {
            // `unittests src/lib.rs (target/...)` or `tests/app.rs (target/...)`
            let file = rest.trim_start_matches("unittests ").split(' ').next().unwrap_or("");
            current = std::path::Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned());
        } else if line.starts_with("Doc-tests ") {
            current = None;
        } else if let Some(rest) = line.strip_prefix("test result: ") {
            let rest = rest.trim_start_matches("ok. ").trim_start_matches("FAILED. ");
            let count = |word: &str| {
                rest.split(';')
                    .find_map(|part| part.trim().strip_suffix(word))
                    .and_then(|n| n.trim().parse::<u32>().ok())
                    .unwrap_or(0)
            };
            let (passed, failed) = (count(" passed"), count(" failed"));
            if let Some(name) = current.take()
                && passed + failed > 0
            {
                out.push(TestRun { name, passed, failed });
            }
        }
    }
    out
}

/// The command that tests `package`. The engine's `velay` is tested with its voice on macOS:
/// testing it rebuilds `target/debug/velay`, the binary the hub, the studio and Claude Code's
/// hooks run, and a build without the voice would leave the studio speaking in the system's.
fn test_command(package: &str, in_engine: bool) -> String {
    if in_engine && package == "velay" && cfg!(target_os = "macos") {
        "cargo test -p velay --features voice".into()
    } else {
        format!("cargo test -p {package}")
    }
}

/// Runs every workspace package's tests on this machine and records a host-level result for each
/// test binary. Returns `{passed, failed, binaries, failures: [..]}`.
pub fn verify_host() -> anyhow::Result<Value> {
    use anyhow::Context;
    use std::process::Command;
    let engine = crate::engine_dir();
    let (mut passed, mut failed, mut binaries) = (0u32, 0u32, 0u32);
    let mut failures = Vec::new();
    // The engine, then the proving games checked out beside it (they build against it by path).
    let mut workspaces = vec![engine.clone()];
    workspaces.extend(sibling_games(&engine));
    let mut runs: Vec<(std::path::PathBuf, String, String)> = Vec::new();
    for dir in workspaces {
        let meta = crate::util::output(
            Command::new("cargo").args(["metadata", "--no-deps", "--format-version", "1"]).current_dir(&dir),
            crate::util::mins(2),
        )?;
        let meta: Value = serde_json::from_str(&meta).context("cargo metadata isn't JSON")?;
        for package in meta["packages"].as_array().into_iter().flatten().filter_map(|p| p["name"].as_str()) {
            runs.push((dir.clone(), package.to_string(), test_command(package, dir == engine)));
        }
    }
    // The dev-build endpoint test only exists with the player's dev feature.
    runs.push((engine, "velay_export".into(), "cargo test -p velay_export --features dev --test dev".into()));
    for (dir, package, command) in runs {
        eprintln!("  {command}");
        // Both streams, in order: `Running` lines are on stderr and results on stdout. A failing
        // test makes cargo exit non-zero, which is a result here, not an error.
        let script = format!("{command} 2>&1 || true");
        let text =
            crate::util::output(Command::new("sh").arg("-c").arg(&script).current_dir(&dir), crate::util::mins(30))?;
        let runs = parse_cargo_test(&text);
        if runs.is_empty() && text.contains("error: could not compile") {
            failures.push(format!("{package}: didn't build"));
            record_result(&format!("{package}::build"), Level::Host, "host", "didn't build", false);
            failed += 1;
        }
        for run in runs {
            let item = format!("{package}::{}", run.name);
            let ok = run.failed == 0;
            record_result(&item, Level::Host, "host", &format!("{} passed, {} failed", run.passed, run.failed), ok);
            passed += run.passed;
            failed += run.failed;
            binaries += 1;
            if !ok {
                failures.push(item);
            }
        }
    }
    Ok(json!({"passed": passed, "failed": failed, "binaries": binaries, "failures": failures}))
}

/// Cargo workspaces checked out beside the engine that build against it by path: their
/// `Cargo.toml` names `../<engine folder>/`. Sorted, so `verify` runs them in a stable order.
fn sibling_games(engine: &std::path::Path) -> Vec<std::path::PathBuf> {
    let (Some(parent), Some(name)) = (engine.parent(), engine.file_name().and_then(|n| n.to_str())) else {
        return Vec::new();
    };
    let needle = format!("../{name}/");
    let mut out: Vec<_> = std::fs::read_dir(parent)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|d| d != engine)
        .filter(|d| std::fs::read_to_string(d.join("Cargo.toml")).is_ok_and(|t| t.contains(&needle)))
        .collect();
    out.sort();
    out
}

/// Where the plan and `features.json` live: `$VELAY_DOCS` if set, else the engine's own `docs/`
/// if it has `features.json`, else a `velay-docs` checkout beside the engine.
fn docs_dir() -> anyhow::Result<std::path::PathBuf> {
    if let Some(d) = std::env::var_os("VELAY_DOCS") {
        return Ok(d.into());
    }
    let engine = crate::engine_dir();
    let own = engine.join("docs");
    if own.join("features.json").exists() {
        return Ok(own);
    }
    let beside = engine.parent().map(|p| p.join("velay-docs")).filter(|d| d.join("features.json").exists());
    beside.ok_or_else(|| {
        anyhow::anyhow!(
            "no features.json in {} or a velay-docs folder beside the engine; set VELAY_DOCS to the folder that has it",
            own.display()
        )
    })
}

/// A plan item and the recorded proofs it rests on (`features.json` in the docs folder).
#[derive(Clone, Debug, Deserialize)]
pub struct Feature {
    pub item: String,
    /// Test binaries that must pass on the host.
    #[serde(default)]
    pub proofs: Vec<String>,
    /// Runs on a simulator or device that take the item beyond host level.
    #[serde(default)]
    pub on_target: Vec<String>,
}

fn level_name(level: Level) -> String {
    serde_json::to_value(level).ok().and_then(|v| v.as_str().map(|s| s.replace('_', "-"))).unwrap_or_default()
}

/// The plan's status table: each feature at the level of its weakest proof, where a proof's
/// level is the best it passed at on any target, as of its latest run there. A proof never run,
/// or whose latest run failed, leaves the feature unproved, and the table says which.
pub fn feature_table(features: &[Feature], proofs: &[Proof]) -> String {
    let mut latest = std::collections::BTreeMap::new();
    for p in proofs {
        latest.insert((p.item.as_str(), p.target.as_str()), p);
    }
    let best = |item: &str| latest.values().filter(|p| p.item == item && p.passed).map(|p| p.level).max();
    let mut out = String::from("| Item | Level | Rests on |\n|---|---|---|\n");
    for f in features {
        let host: Vec<Option<Level>> = f.proofs.iter().map(|p| best(p)).collect();
        let target: Vec<Option<Level>> = f.on_target.iter().map(|p| best(p)).collect();
        let missing: Vec<&str> = f
            .proofs
            .iter()
            .zip(&host)
            .chain(f.on_target.iter().zip(&target))
            .filter(|(_, l)| l.is_none())
            .map(|(p, _)| p.as_str())
            .collect();
        let host_ok = host.iter().all(Option::is_some);
        let target_ok = !target.is_empty() && target.iter().all(Option::is_some);
        // Its target runs lift it past host, but only on top of passing host tests.
        let reached = match (host_ok, target_ok) {
            (true, true) => target.iter().flatten().min().copied(),
            (true, false) if !host.is_empty() => host.iter().flatten().min().copied(),
            _ => None,
        };
        let level = match (reached, missing.is_empty()) {
            (Some(l), true) => level_name(l),
            (Some(l), false) => format!("{}; not proved: `{}`", level_name(l), missing.join("`, `")),
            (None, _) => "not proved".to_string(),
        };
        let rests: Vec<String> = f.proofs.iter().chain(&f.on_target).map(|p| format!("`{p}`")).collect();
        out.push_str(&format!("| {} | {} | {} |\n", f.item, level, rests.join(", ")));
    }
    out
}

const BEGIN: &str = "<!-- proofs:begin (generated by `velay proofs --plan`; don't edit by hand) -->";
const END: &str = "<!-- proofs:end -->";

/// Rewrites the generated table in the docs folder's `plan.md` (see [`docs_dir`]) from its
/// `features.json` and the records. Returns the table.
pub fn write_plan() -> anyhow::Result<String> {
    use anyhow::Context;
    let docs = docs_dir()?;
    let features_path = docs.join("features.json");
    let features: Vec<Feature> = serde_json::from_str(&std::fs::read_to_string(&features_path)?)
        .with_context(|| format!("{} is unreadable", features_path.display()))?;
    let table = feature_table(&features, &all());
    let plan_path = docs.join("plan.md");
    let plan = std::fs::read_to_string(&plan_path).with_context(|| format!("no {}", plan_path.display()))?;
    let (a, b) = (
        plan.find(BEGIN).with_context(|| format!("{} has no proofs:begin marker", plan_path.display()))?,
        plan.find(END).with_context(|| format!("{} has no proofs:end marker", plan_path.display()))?,
    );
    anyhow::ensure!(a < b, "the proofs markers in {} are out of order", plan_path.display());
    let new = format!("{}{BEGIN}\n{table}{}", &plan[..a], &plan[b..]);
    crate::util::write_if_changed(&plan_path, &new)?;
    Ok(table)
}

/// The status table, from the records: the latest result of each item on each target.
pub fn table() -> String {
    let mut latest = std::collections::BTreeMap::new();
    for p in all() {
        latest.insert((p.item.clone(), p.target.clone()), p);
    }
    let mut out = String::from("| Item | Target | Level | Result |\n|---|---|---|---|\n");
    for p in latest.into_values() {
        let level = serde_json::to_value(p.level)
            .ok()
            .and_then(|v| v.as_str().map(|s| s.replace('_', "-")))
            .unwrap_or_default();
        let level = if p.passed { level } else { "none (failed)".into() };
        out.push_str(&format!("| `{}` | {} | {} | {} |\n", p.item, p.target, level, p.detail));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proofs_are_appended_and_the_latest_per_target_is_summarised() {
        let file = std::env::temp_dir().join(format!("velay_proofs_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&file);
        // SAFETY: this test is the only one in the crate that reads or sets VELAY_PROOFS.
        unsafe { std::env::set_var("VELAY_PROOFS", &file) };
        record("export.smoke", Level::Host, "macos", "first");
        record("export.smoke", Level::Simulator, "ios-sim", "launched");
        record("export.smoke", Level::Host, "macos", "second");
        std::fs::OpenOptions::new().append(true).open(&file).unwrap().write_all(b"garbage\n").unwrap();
        assert_eq!(all().len(), 3);
        let s = summary();
        let s = s.as_array().unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!((s[0]["target"].as_str(), s[0]["level"].as_str()), (Some("ios-sim"), Some("simulator")));
        assert_eq!(s[1]["detail"], "second");
        assert!(Level::Device > Level::Simulator && Level::Simulator > Level::Host && Level::Host > Level::TypeChecks);
        assert_eq!(smoke_level("visionos-sim"), Level::Simulator);
        // A feature is as proved as its weakest proof, and says what's missing.
        let features = vec![
            Feature { item: "Smoke".into(), proofs: vec![], on_target: vec!["export.smoke".into()] },
            Feature {
                item: "Headset".into(),
                proofs: vec!["export.smoke".into()],
                on_target: vec!["quest.frame".into()],
            },
            Feature { item: "Nothing".into(), proofs: vec!["never.run".into()], on_target: vec![] },
        ];
        let t = feature_table(&features, &all());
        assert!(t.contains("| Smoke | simulator | `export.smoke` |"), "{t}");
        // A target run that never happened leaves it at what the host proved, and says so.
        assert!(t.contains("| Headset | simulator; not proved: `quest.frame` |"), "{t}");
        assert!(t.contains("| Nothing | not proved |"), "{t}");
        // A later failure replaces the pass: the item is no longer proved.
        record_result("export.smoke", Level::Simulator, "ios-sim", "crashed", false);
        let t = table();
        assert!(t.contains("| `export.smoke` | ios-sim | none (failed) | crashed |"), "{t}");
        assert!(t.contains("| `export.smoke` | macos | host | second |"), "{t}");
        unsafe { std::env::remove_var("VELAY_PROOFS") };
        let _ = std::fs::remove_file(&file);
    }
}

#[cfg(test)]
mod parse_tests {
    use super::*;

    #[test]
    fn testing_the_engine_keeps_the_studio_voice() {
        let velay =
            if cfg!(target_os = "macos") { "cargo test -p velay --features voice" } else { "cargo test -p velay" };
        assert_eq!(test_command("velay", true), velay);
        // A game's own package named `velay` isn't the engine's, and other packages have no voice.
        assert_eq!(test_command("velay", false), "cargo test -p velay");
        assert_eq!(test_command("velay_core", true), "cargo test -p velay_core");
    }

    #[test]
    fn cargo_test_output_becomes_one_result_per_binary() {
        let text = "\
   Compiling x v0.1.0
     Running unittests src/lib.rs (target/debug/deps/my_game-0a1b)

running 2 tests
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

     Running unittests src/main.rs (target/debug/deps/my_game-ffff)

running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

     Running tests/app.rs (target/debug/deps/app-4b09)
test result: FAILED. 6 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.5s

   Doc-tests my_game
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.2s
";
        assert_eq!(
            parse_cargo_test(text),
            [
                TestRun { name: "lib".into(), passed: 2, failed: 0 },
                TestRun { name: "app".into(), passed: 6, failed: 1 }
            ]
        );
    }
}
