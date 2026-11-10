//! Windows and Linux folder builds, and the Steam depot layout.
//!
//! ```text
//! dist/windows/<Name>/<slug>.exe + project/
//! dist/linux/<Name>/<slug>       + project/
//! dist/steam/
//!   content/<Name>.app | <Name>/   the host desktop build with Steamworks (+ libsteam_api, steam_appid.txt)
//!   scripts/app_build_<app>.vdf    for steamcmd +run_app_build
//!   scripts/depot_build_<depot>.vdf
//! ```
//!
//! Building for another OS needs a cross linker: `cargo-xwin` (Windows MSVC, downloads the
//! MSVC CRT/SDK on first use) or `cargo-zigbuild` (Linux glibc, needs `zig`). On a matching host
//! the build runs directly.

use crate::bundle::{self, PROJECT_DIR};
use crate::runner::{self, Build, Kind};
use crate::util::{self, mins};
use crate::{Ctx, ExportReport, Target, host_triple};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Windows or Linux: the executable and `project/` in one folder (zip it to ship).
pub fn build(ctx: &Ctx) -> Result<ExportReport> {
    let dir = runner::generate(ctx, &[])?;
    let folder = ctx.out.join(&ctx.cfg.display_name);
    util::remove(&folder)?;
    bundle::stage_project(&ctx.project, &folder.join(PROJECT_DIR))?;
    bundle::write_icon(&ctx.project, &ctx.cfg, 256, &folder.join("icon.png"))?;
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: folder, notes: vec![] });
    }
    let exe = cross_build(ctx, &dir)?;
    let name = exe_name(ctx, ctx.target.triple());
    std::fs::copy(&exe, folder.join(&name))?;
    let notes = vec![format!("Zip {} to distribute; it runs with no install.", folder.display())];
    Ok(ExportReport { target: ctx.target, artifact: folder, notes })
}

fn exe_name(ctx: &Ctx, triple: &str) -> String {
    if triple.contains("windows") { format!("{}.exe", ctx.cfg.slug()) } else { ctx.cfg.slug() }
}

/// Builds the runner binary for `ctx.target`: natively on a matching host, else through
/// cargo-xwin (Windows) or cargo-zigbuild (Linux).
fn cross_build(ctx: &Ctx, dir: &Path) -> Result<PathBuf> {
    let triple = ctx.target.triple();
    if triple == host_triple() {
        return Build::new(ctx, dir, Kind::Bin).run(ctx.target);
    }
    let (tool, sub, install) = match ctx.target {
        Target::Windows => ("cargo-xwin", "xwin", "cargo install cargo-xwin --locked"),
        _ => ("cargo-zigbuild", "zigbuild", "brew install zig && cargo install cargo-zigbuild --locked"),
    };
    if !util::has_tool(tool) {
        bail!(
            "building for {triple} on {} needs {tool}: `{install}` (or export on a {} machine)",
            host_triple(),
            if ctx.target == Target::Windows { "Windows" } else { "Linux" }
        );
    }
    let mut b = Build::new(ctx, dir, Kind::Bin);
    // `cargo build ...` → `cargo xwin build ...` / `cargo zigbuild ...`.
    let args: Vec<_> = b.cmd.get_args().map(|a| a.to_owned()).collect();
    let mut cmd = Command::new(runner::cargo_program());
    cmd.arg(sub);
    if sub == "xwin" {
        cmd.arg("build");
    }
    cmd.args(args.iter().skip(1));
    for (k, v) in b.cmd.get_envs() {
        match v {
            Some(v) => cmd.env(k, v),
            None => cmd.env_remove(k),
        };
    }
    b.cmd = cmd;
    b.run(ctx.target)
}

/// Steam: the host desktop build with the `steam` feature, `steam_appid.txt` and the Steam
/// redistributable library beside the executable, plus SteamPipe build scripts.
pub fn steam(ctx: &Ctx) -> Result<ExportReport> {
    let app_id = ctx.cfg.steam_app_id.unwrap_or(480);
    let depot_id = app_id + 1;
    let dir = runner::generate(ctx, &["steam"])?;
    let content = ctx.out.join("content");
    util::remove(&content)?;
    let mac = host_triple().contains("apple");
    // Where the executable, project and Steam files go.
    let (bundle_root, exe_dir, project_dir) = if mac {
        let app = content.join(format!("{}.app", ctx.cfg.display_name));
        let c = app.join("Contents");
        (app, c.join("MacOS"), c.join("Resources").join(PROJECT_DIR))
    } else {
        let f = content.join(&ctx.cfg.display_name);
        (f.clone(), f.clone(), f.join(PROJECT_DIR))
    };
    bundle::stage_project(&ctx.project, &project_dir)?;
    std::fs::create_dir_all(&exe_dir)?;
    // Lets the game start outside the Steam client during development; Steam ignores it.
    util::write(&exe_dir.join("steam_appid.txt"), app_id.to_string())?;
    if mac {
        util::write(&bundle_root.join("Contents/Info.plist"), super::apple::macos_plist(ctx, &ctx.cfg.slug()))?;
        super::apple::icns(ctx, &bundle_root.join("Contents/Resources/AppIcon.icns"))?;
    }
    write_vdf(ctx, app_id, depot_id)?;
    let mut notes = vec![
        format!(
            "Upload with `steamcmd +login <builder> +run_app_build {}/scripts/app_build_{app_id}.vdf +quit`.",
            ctx.out.display()
        ),
        "Set export.steam_app_id in velay.json (480 is Valve's Spacewar test app); the depot is app id + 1 by default."
            .into(),
    ];
    if ctx.opts.generate_only {
        return Ok(ExportReport { target: ctx.target, artifact: ctx.out.clone(), notes });
    }
    let exe = Build::new(ctx, &dir, Kind::Bin).run(ctx.target)?;
    let exe_dest = exe_dir.join(exe_name(ctx, host_triple()));
    std::fs::copy(&exe, &exe_dest)?;
    let lib =
        steam_redist(&exe).context("libsteam_api was not found next to the build (steamworks-sys copies it there)")?;
    std::fs::copy(&lib, exe_dir.join(lib.file_name().unwrap()))?;
    if mac {
        // The executable looks for libsteam_api.dylib beside itself.
        let _ = util::run(
            Command::new("install_name_tool").args(["-add_rpath", "@executable_path"]).arg(&exe_dest),
            mins(1),
        );
        util::run(Command::new("codesign").args(["--force", "--deep", "--sign", "-"]).arg(&bundle_root), mins(2))?;
    }
    if ctx.opts.smoke {
        util::run(Command::new(&exe_dest).args(["--smoke", "10"]), mins(3)).context("smoke test failed")?;
    }
    notes.push(format!(
        "Built for {} only; build the other OS depots on those hosts (or by hand in CI).",
        host_triple()
    ));
    Ok(ExportReport { target: ctx.target, artifact: ctx.out.clone(), notes })
}

/// `libsteam_api.{dylib,so}` / `steam_api64.dll` near the built executable.
fn steam_redist(exe: &Path) -> Option<PathBuf> {
    let names = ["libsteam_api.dylib", "libsteam_api.so", "steam_api64.dll"];
    let dir = exe.parent()?;
    for d in [dir.to_path_buf(), dir.join("deps")] {
        for n in names {
            if d.join(n).exists() {
                return Some(d.join(n));
            }
        }
    }
    // steamworks-sys also leaves a copy in its build OUT_DIR.
    let build = dir.join("build");
    std::fs::read_dir(build)
        .ok()?
        .filter_map(|e| e.ok())
        .find_map(|e| names.iter().map(|n| e.path().join("out").join(n)).find(|p| p.exists()))
}

fn write_vdf(ctx: &Ctx, app_id: u32, depot_id: u32) -> Result<()> {
    let scripts = ctx.out.join("scripts");
    let app = format!(
        r#""AppBuild"
{{
	"AppID" "{app_id}"
	"Desc" "{name} {version} (build {build})"
	"ContentRoot" "../content/"
	"BuildOutput" "../output/"
	"Depots"
	{{
		"{depot_id}" "depot_build_{depot_id}.vdf"
	}}
}}
"#,
        name = ctx.cfg.display_name.replace('"', ""),
        version = ctx.cfg.version,
        build = ctx.cfg.build,
    );
    let depot = format!(
        r#""DepotBuild"
{{
	"DepotID" "{depot_id}"
	"FileMapping"
	{{
		"LocalPath" "*"
		"DepotPath" "."
		"Recursive" "1"
	}}
	"FileExclusion" "*.pdb"
}}
"#
    );
    util::write(&scripts.join(format!("app_build_{app_id}.vdf")), app)?;
    util::write(&scripts.join(format!("depot_build_{depot_id}.vdf")), depot)?;
    Ok(())
}
