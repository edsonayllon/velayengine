//! `velay app`: packages the running `velay` binary as `Velay.app`, a macOS app that opens the
//! hub from Finder or the Dock.
//!
//! The bundle holds a copy of this binary (so it doesn't change when the engine is rebuilt; run
//! `velay app` again to update it), a painted icon, and an ad-hoc signature
//! (runs on this Mac). Started with no arguments from inside a `.app`, the binary opens the hub
//! (see [`launched_as_app`]).

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The bundle id, also the name macOS keys the app's settings by.
const BUNDLE_ID: &str = "dev.velay.Velay";

/// True when this binary runs from inside a macOS app bundle (`*.app/Contents/MacOS/`).
pub fn launched_as_app() -> bool {
    std::env::current_exe().is_ok_and(|exe| {
        let mut parts = exe.ancestors().skip(1);
        let (macos, contents, app) = (parts.next(), parts.next(), parts.next());
        macos.and_then(|p| p.file_name()).is_some_and(|n| n == "MacOS")
            && contents.and_then(|p| p.file_name()).is_some_and(|n| n == "Contents")
            && app.and_then(|p| p.extension()).is_some_and(|x| x == "app")
    })
}

/// Builds `Velay.app` at `out` (default `~/Applications/Velay.app`), replacing an older one.
pub fn build(out: Option<&Path>) -> Result<PathBuf> {
    if !cfg!(target_os = "macos") {
        bail!("`velay app` makes a macOS app; on this system, run `velay hub` instead");
    }
    let app = match out {
        Some(p) => p.to_path_buf(),
        None => {
            let home = std::env::var_os("HOME").context("HOME is not set; pass --out <path>/Velay.app")?;
            PathBuf::from(home).join("Applications/Velay.app")
        }
    };
    if app.extension().is_none_or(|x| x != "app") {
        bail!("{} should end in .app", app.display());
    }
    if app.exists() {
        // Only ever replace something that is already a Velay.app.
        let plist = std::fs::read_to_string(app.join("Contents/Info.plist")).unwrap_or_default();
        if !plist.contains(BUNDLE_ID) {
            bail!("{} exists and isn't a Velay.app; choose another --out", app.display());
        }
        std::fs::remove_dir_all(&app).with_context(|| format!("removing the old {}", app.display()))?;
    }
    let contents = app.join("Contents");
    let macos = contents.join("MacOS");
    let resources = contents.join("Resources");
    std::fs::create_dir_all(&macos)?;
    std::fs::create_dir_all(&resources)?;

    let exe = std::env::current_exe().context("finding the velay binary")?;
    std::fs::copy(&exe, macos.join("Velay")).with_context(|| format!("copying {}", exe.display()))?;
    std::fs::write(contents.join("Info.plist"), info_plist(env!("CARGO_PKG_VERSION")))?;
    std::fs::write(contents.join("PkgInfo"), "APPL????")?;
    // The app is a copy of a development build, so game code is compiled against the libraries
    // that build left behind. Say where they are: nothing sits next to the copy.
    if let Some(deps) = exe.parent().map(|d| d.join("deps")).filter(|d| d.is_dir()) {
        std::fs::write(resources.join("deps-dir"), deps.display().to_string())?;
    }
    icns(&resources.join("AppIcon.icns"))?;

    // Signed with the person's own signing identity when they have one. macOS ties a permission
    // (microphone, Documents) to the app's signature: an ad-hoc signature is just the hash of
    // this build, so every rebuilt app would be a stranger and be asked all over again. With an
    // identity the app stays the same app across builds. Ad hoc is the fallback: it still runs.
    let sign =
        |identity: &str| Command::new("codesign").args(["--force", "--deep", "--sign", identity]).arg(&app).status();
    let signed = signing_identity().is_some_and(|id| sign(&id).is_ok_and(|s| s.success()));
    if !signed {
        run(Command::new("codesign").args(["--force", "--deep", "--sign", "-"]).arg(&app))?;
    }
    // Tell Launch Services about the new bundle so Finder and the Dock pick up its icon now.
    let lsregister =
        "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister";
    if Path::new(lsregister).exists() {
        let _ = Command::new(lsregister).arg("-f").arg(&app).status();
    }
    Ok(app)
}

/// The identity to sign the app with: `VELAY_SIGN_IDENTITY` (`-` for ad hoc), or the first valid
/// code-signing identity in the keychain. `None` means ad hoc.
fn signing_identity() -> Option<String> {
    if let Ok(id) = std::env::var("VELAY_SIGN_IDENTITY") {
        return (id != "-" && !id.is_empty()).then_some(id);
    }
    let out = Command::new("security").args(["find-identity", "-v", "-p", "codesigning"]).output().ok()?;
    // Lines look like `  1) <40 hex digits> "Apple Development: ..."`.
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1))
        .find(|h| h.len() == 40 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(String::from)
}

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd.status().with_context(|| format!("could not run {:?}", cmd.get_program()))?;
    if !status.success() {
        bail!("{:?} failed ({status})", cmd.get_program());
    }
    Ok(())
}

fn info_plist(version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>Velay</string>
	<key>CFBundleExecutable</key>
	<string>Velay</string>
	<key>CFBundleIconFile</key>
	<string>AppIcon</string>
	<key>CFBundleIdentifier</key>
	<string>{BUNDLE_ID}</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>Velay</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>{version}</string>
	<key>CFBundleVersion</key>
	<string>{version}</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.developer-tools</string>
	<key>LSMinimumSystemVersion</key>
	<string>11.0</string>
	<key>NSMicrophoneUsageDescription</key>
	<string>Velay listens while you talk to it, to hear what you'd like built. Speech is turned into text on this Mac and is never sent anywhere.</string>
	<key>NSDocumentsFolderUsageDescription</key>
	<string>Velay opens worlds you keep in Documents, and builds their game code with the engine's libraries there.</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSPrincipalClass</key>
	<string>NSApplication</string>
</dict>
</plist>
"#
    )
}

/// Paints the icon at 1024 px, in the family of Delecto's: on deep indigo in the macOS rounded
/// square (824 px on the 1024 canvas, per Apple's icon grid), an iridescent orb (a world, in
/// celadon, lavender and shell) circled by a fine blue-topaz orbit, Velay's colour. The orbit is Velay's
/// velocity and play: a moon at its head, a trail tapering behind it, passing behind the world
/// and back in front. Everything outside the rounded square is transparent.
pub fn render_icon() -> image::RgbaImage {
    use std::f32::consts::{PI, TAU};
    const CANVAS: u32 = 1024;
    const HALF: f32 = 412.0;
    const RADIUS: f32 = 185.0;
    const ORB: (f32, f32, f32) = (512.0, 520.0, 196.0);
    // The orbit: an ellipse around the orb, tilted, with the moon at its right end and a trail
    // sweeping back across the front of the world and away behind it.
    const ORBIT: (f32, f32) = (318.0, 104.0);
    const TILT: f32 = -0.30;
    // Radians along the ellipse from its right end; positive angles come toward the viewer.
    const HEAD: f32 = 0.12;
    const TRAIL: f32 = 1.45 * PI;
    const LINE: f32 = 11.0;
    const MOON: f32 = 24.0;
    fn hex(c: u32) -> [f32; 3] {
        [((c >> 16) & 0xFF) as f32 / 255.0, ((c >> 8) & 0xFF) as f32 / 255.0, (c & 0xFF) as f32 / 255.0]
    }
    fn lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
    }
    let (top, bottom, glow) = (hex(0x2C2864), hex(0x17153A), hex(0x3E3886));
    let (celadon, lavender, shell) = (hex(0xA6E3D3), hex(0xCFC0F0), hex(0xF5C4CC));
    // Topaz from deep at the trail's end to nearly clear at the moon.
    let (topaz_hi, topaz_lo) = (hex(0xCDEEFA), hex(0x3A93C4));
    let (sin, cos) = TILT.sin_cos();
    let (mx, my) = (
        ORB.0 + ORBIT.0 * HEAD.cos() * cos - ORBIT.1 * HEAD.sin() * sin,
        ORB.1 + ORBIT.0 * HEAD.cos() * sin + ORBIT.1 * HEAD.sin() * cos,
    );
    image::RgbaImage::from_fn(CANVAS, CANVAS, |x, y| {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let v = (py - (512.0 - HALF)) / (2.0 * HALF);
        let mut c = lerp(top, bottom, v.clamp(0.0, 1.0));
        let (dx, dy) = (px - ORB.0, py - ORB.1);
        let d = (dx * dx + dy * dy).sqrt();
        c = lerp(c, glow, (-(d / 330.0).powi(2)).exp() * 0.55);

        // The orbit, in the ellipse's own frame: distance to the curve (first-order), where along
        // it this point is, and how thick the trail is there (full at the head, nothing at its end).
        let (u, w) = (dx * cos + dy * sin, -dx * sin + dy * cos);
        let f = (u / ORBIT.0).powi(2) + (w / ORBIT.1).powi(2) - 1.0;
        let grad = 2.0 * ((u / ORBIT.0.powi(2)).powi(2) + (w / ORBIT.1.powi(2)).powi(2)).sqrt();
        let dist = f / grad.max(1e-4);
        let along = (w / ORBIT.1).atan2(u / ORBIT.0);
        // The moon travels toward the far side; its trail runs back across the front of the world.
        let behind = (along - HEAD).rem_euclid(TAU) / TRAIL;
        let taper = (1.0 - behind).clamp(0.0, 1.0);
        let stroke = LINE * taper.powf(0.8);
        let ring = (0.5 - (dist.abs() - stroke / 2.0)).clamp(0.0, 1.0) * taper.powf(0.6);
        let topaz = lerp(topaz_lo, topaz_hi, taper);
        let in_front = w > 0.0;

        if !in_front {
            c = lerp(c, topaz, ring);
        }
        // The orb: iridescent along the diagonal, lit from the upper left, a little darker at its
        // limb so it reads as a sphere.
        let cover = (0.5 - (d - ORB.2)).clamp(0.0, 1.0);
        if cover > 0.0 {
            let t = ((dx + dy) / (2.0 * ORB.2 * std::f32::consts::FRAC_1_SQRT_2)).clamp(-1.0, 1.0);
            let mut o = if t < 0.0 { lerp(celadon, lavender, t + 1.0) } else { lerp(lavender, shell, t) };
            let (lx, ly) = (dx + ORB.2 * 0.38, dy + ORB.2 * 0.42);
            o = lerp(o, [1.0; 3], (-(lx * lx + ly * ly) / (ORB.2 * ORB.2 * 0.35)).exp() * 0.45);
            o = lerp(o, lerp(o, bottom, 0.5), ((d / ORB.2).powi(6)) * 0.35);
            c = lerp(c, o, cover);
        }
        if in_front {
            c = lerp(c, topaz, ring);
        }
        // The moon at the head of the orbit, the brightest point in the icon.
        let md = ((px - mx).powi(2) + (py - my).powi(2)).sqrt();
        c = lerp(c, lerp(topaz_hi, [1.0; 3], 0.35), (0.5 - (md - MOON)).clamp(0.0, 1.0));

        let (qx, qy) = ((px - 512.0).abs() - HALF + RADIUS, (py - 512.0).abs() - HALF + RADIUS);
        let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - RADIUS;
        let a = (0.5 - outside).clamp(0.0, 1.0);
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        image::Rgba([to8(c[0]), to8(c[1]), to8(c[2]), to8(a)])
    })
}

/// Writes `AppIcon.icns` with `iconutil`, from an iconset of the rendered icon.
fn icns(dest: &Path) -> Result<()> {
    let icon = render_icon();
    let set = std::env::temp_dir().join(format!("velay_{}.iconset", std::process::id()));
    let _ = std::fs::remove_dir_all(&set);
    std::fs::create_dir_all(&set)?;
    for size in [16u32, 32, 128, 256, 512] {
        for (scale, suffix) in [(1, ""), (2, "@2x")] {
            let px = size * scale;
            image::imageops::resize(&icon, px, px, image::imageops::FilterType::Lanczos3)
                .save(set.join(format!("icon_{size}x{size}{suffix}.png")))?;
        }
    }
    let made = run(Command::new("iconutil").args(["-c", "icns", "-o"]).arg(dest).arg(&set));
    let _ = std::fs::remove_dir_all(&set);
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_names_the_binary_and_bundle() {
        let p = info_plist("1.2.3");
        assert!(p.contains("<string>Velay</string>") && p.contains(BUNDLE_ID) && p.contains("1.2.3"));
    }

    #[test]
    fn icon_is_a_rounded_square_on_clear() {
        let icon = render_icon();
        assert_eq!(icon.dimensions(), (1024, 1024));
        assert_eq!(icon.get_pixel(4, 4).0[3], 0, "outside the body is transparent");
        assert_eq!(icon.get_pixel(110, 110).0[3], 0, "the rounded corner is cut away");
        assert_eq!(icon.get_pixel(512, 150).0[3], 255, "the body is opaque");
        assert_eq!(icon.get_pixel(150, 512).0[3], 255);
    }

    #[test]
    fn a_cargo_build_is_not_an_app() {
        assert!(!launched_as_app(), "test binaries live in target/, not in a .app");
    }
}
