//! The browser has no `std::time::Instant`: `Instant::now()` panics in wasm32-unknown-unknown,
//! and a web game shows a black canvas. Crates a web player runs must use `web_time::Instant`
//! (the same type natively). This test reads their sources, so the mistake fails here and not
//! in a browser.

use std::path::Path;

/// Crates compiled into the web player (the native-only ones, like the server, may use std).
const WEB_PATH: [&str; 8] = [
    "velay_core",
    "velay_sim",
    "velay_ui",
    "velay_render",
    "velay_assets",
    "velay_forge",
    "velay_std",
    "velay_export/src/player",
];

fn scan(dir: &Path, found: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            scan(&p, found);
        } else if p.extension().is_some_and(|x| x == "rs") {
            let text = std::fs::read_to_string(&p).unwrap();
            for (i, line) in text.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                let std_instant = code.contains("std::time::Instant")
                    || (code.contains("use std::time::") && code.contains("Instant"));
                if std_instant {
                    found.push(format!("{}:{}: {}", p.display(), i + 1, line.trim()));
                }
            }
        }
    }
}

#[test]
fn crates_on_the_web_path_use_a_clock_the_browser_has() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut found = Vec::new();
    for c in WEB_PATH {
        let dir = if c.contains('/') { crates.join(c) } else { crates.join(c).join("src") };
        scan(&dir, &mut found);
    }
    assert!(found.is_empty(), "use web_time::Instant (std's panics in the browser):\n{}", found.join("\n"));
}
