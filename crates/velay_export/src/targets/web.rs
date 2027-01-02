//! Web: wasm32 + WebGPU. The runner binary is compiled to wasm, `wasm-bindgen` writes the JS
//! glue, and the project is served next to it as plain files the player fetches.
//!
//! ```text
//! dist/web/
//!   index.html            full-page canvas, loader, WebGPU check
//!   velay_game.js         wasm-bindgen glue (ES module)
//!   velay_game_bg.wasm
//!   project/              velay.json, world.json, assets/
//! ```

use crate::bundle::{self, PROJECT_DIR};
use crate::runner::{self, Build, CRATE, Kind};
use crate::util::{self, mins, xml_escape};
use crate::{Ctx, ExportReport};
use anyhow::{Context, Result, bail};
use std::process::Command;

/// Builds `dist/web/`.
pub fn build(ctx: &Ctx) -> Result<ExportReport> {
    let dir = runner::generate(ctx, &[])?;
    util::remove(&ctx.out)?;
    bundle::stage_project(&ctx.project, &ctx.out.join(PROJECT_DIR))?;
    bundle::write_icon(&ctx.project, &ctx.cfg, 192, &ctx.out.join("icon.png"))?;
    util::write(&ctx.out.join("index.html"), index_html(ctx))?;
    let notes = vec![format!(
        "Serve the folder over HTTP (file:// can't fetch), e.g. `python3 -m http.server -d {} 8080`, \
         and open it in a browser with WebGPU (Chrome/Edge 113+, Safari 26+, Firefox 141+ on Windows).",
        ctx.out.display()
    )];
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: ctx.out.join("index.html"), notes });
    }
    let bindgen = check_wasm_bindgen(ctx)?;
    let wasm = Build::new(ctx, &dir, Kind::Bin).run(ctx.target)?;
    util::run(
        Command::new(bindgen)
            .args(["--target", "web", "--no-typescript", "--out-name", CRATE, "--out-dir"])
            .arg(&ctx.out)
            .arg(&wasm),
        mins(5),
    )?;
    if ctx.opts.release && util::has_tool("wasm-opt") {
        let out = ctx.out.join(format!("{CRATE}_bg.wasm"));
        util::run(Command::new("wasm-opt").args(["-O2", "--enable-bulk-memory", "-o"]).arg(&out).arg(&out), mins(10))?;
    }
    Ok(ExportReport { target: ctx.target, artifact: ctx.out.join("index.html"), notes })
}

/// `wasm-bindgen` must match the `wasm-bindgen` crate version exactly; say how to get it.
fn check_wasm_bindgen(ctx: &Ctx) -> Result<String> {
    let lock = std::fs::read_to_string(ctx.engine.join("Cargo.lock")).unwrap_or_default();
    let want = lock
        .split("[[package]]")
        .find(|p| p.contains("name = \"wasm-bindgen\"\n"))
        .and_then(|p| p.lines().find_map(|l| l.strip_prefix("version = \"")))
        .map(|v| v.trim_end_matches('"').to_string())
        .context("wasm-bindgen is not in the engine's Cargo.lock")?;
    let install = format!("cargo install wasm-bindgen-cli --version {want} --locked");
    let have = util::output(Command::new("wasm-bindgen").arg("--version"), mins(1))
        .with_context(|| format!("wasm-bindgen is not installed; run `{install}`"))?;
    if !have.contains(&want) {
        bail!("wasm-bindgen {} doesn't match the crate ({want}); run `{install}`", have.trim());
    }
    Ok("wasm-bindgen".into())
}

fn index_html(ctx: &Ctx) -> String {
    let title = xml_escape(&ctx.cfg.display_name);
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>{title}</title>
<link rel="icon" href="icon.png">
<style>
  html, body {{ margin: 0; height: 100%; background: #111; overflow: hidden; }}
  canvas {{ display: block; width: 100vw; height: 100vh; outline: none; touch-action: none; }}
  #status, .velay-error {{ position: fixed; inset: auto 0 45% 0; text-align: center;
    font: 15px/1.5 system-ui, sans-serif; color: #ddd; padding: 0 16px; }}
  .velay-error {{ color: #ff8a80; white-space: pre-wrap; }}
</style>
</head>
<body>
<div id="status">Loading {title}…</div>
<script>
  // A browser keeps a page silent until it is pressed, so the first press wakes the game's sound
  // (and any later one, after a phone call took it away).
  if (window.AudioContext) {{
    const made = [], Plain = window.AudioContext;
    window.AudioContext = class extends Plain {{
      constructor(...given) {{ super(...given); made.push(this); }}
    }};
    const wake = () => made.forEach((c) => {{
      if (c.state !== "running" && c.state !== "closed") c.resume().catch(() => {{}});
    }});
    for (const e of ["pointerdown", "pointerup", "touchend", "click", "keydown"])
      addEventListener(e, wake, {{ capture: true, passive: true }});
  }}
</script>
<script type="module">
  const status = document.getElementById("status");
  if (!navigator.gpu) {{
    status.className = "velay-error";
    status.textContent = "This game needs WebGPU. Try a recent Chrome, Edge or Safari.";
  }} else {{
    const {{ default: init }} = await import("./{CRATE}.js");
    try {{
      await init();
    }} catch (e) {{
      // winit hands control to the browser by throwing; that one isn't an error.
      if (!String(e).includes("Using exceptions for control flow")) {{
        status.className = "velay-error";
        status.textContent = String(e);
        throw e;
      }}
    }}
    const hide = () => document.querySelector("canvas") ? status.remove() : requestAnimationFrame(hide);
    hide();
  }}
</script>
</body>
</html>
"#
    )
}
