# Exporting a Velay game

`velay export <target>` packages a project for one platform. The exported game is the
`velay play` runtime (the **player** in `velay_export::player`): it loads the bundled
`world.json` + `assets/`, runs the game's schedule on its fixed tick, and draws with the same
renderer agents capture with. It starts in play mode with no arguments.

```sh
velay export macos            # → <project>/dist/macos/<Name>.app
velay export web --release    # → <project>/dist/web/index.html
velay export ios-sim --smoke  # build, then launch in a simulator and screenshot
velay export --help           # all targets and flags
```

Flags: `--release` (optimized), `--out DIR` (default `<project>/dist`), `--generate-only`
(write the Xcode project / manifest / runner without compiling), `--lib-only` (iOS and visionOS:
build the game's library and stage its files beside the Xcode project, and leave building the
app to Xcode), `--smoke` (run the result briefly where the host can), `--jobs N` (cargo `-j`,
default 3).

## Status

Verified on an M1 Pro, macOS, Xcode 27.2, Rust 1.99 (Nov 2026).

| Target | Status | How it was checked |
|---|---|---|
| `macos` | **verified** | `.app` built, `plutil -lint`, `codesign --verify --deep --strict`; `--smoke 30` renders offscreen (PNG checked); windowed launch runs |
| `web` | **builds** | wasm32 compiles, `wasm-bindgen` glue generated; not yet opened in a browser |
| `ios-sim` | **verified** | `xcodebuild` succeeds; `--smoke` installs and launches in the iOS simulator; screenshot shows the scene. With `--dev`, an agent on the Mac queried and changed the running game |
| `ios` | **builds** | device `.app` builds unsigned; needs a team to sign and a device |
| `visionos-sim` | **verified** (windowed) | nightly `-Zbuild-std` staticlib + `xcodebuild`; runs in a shared-space window in the Vision Pro simulator (screenshot checked). With `--dev`, an agent on the Mac queried and changed the running game. The immersive space hasn't been opened yet |
| `visionos` | **builds** | device `.app` builds unsigned; immersive mode is a spike (below) |
| `android` | **runs on an emulator** | Linked with NDK r27d, packaged and signed as an APK and a Play bundle (`bundletool build-apks` takes it; 16 KB pages checked). An x86-64 test build of a game started, drew, and took touches, links and typing on an Android 12 emulator, where Back put the text bar away; the bar didn't show in that emulator's screenshots, and turning, leaving and coming back are untried there. Not yet run on a phone; Google Play's purchases and sign-in have met no real account |
| `quest` | **runs on a Quest 3** | `velay export quest --dev` builds a signed APK that installs and runs on a Quest 3 (needs `ANDROID_HOME`, `ANDROID_NDK_HOME` and the Khronos loader, below): the session reaches FOCUSED, passthrough shows the room, world panels draw, each hand arrives whole (`Input::xr_hands`, haptics through `rumble {hand}`), and the runtime's controller models load (`XrHand::model`, textures decoded by the `ktx2` feature) |
| `windows` | **type-checks** | `cargo clippy --target x86_64-pc-windows-msvc` clean (player, Steam, XR). Linking needs a Windows host or `cargo-xwin` |
| `linux` | **untested here** | needs a Linux host (ALSA headers); the `export` workflow builds and smoke-tests it on ubuntu with lavapipe |
| `steam` | **verified** (macOS) | host build with Steamworks links `libsteam_api`, `--smoke` passes; SteamPipe scripts written. Overlay/achievements need the Steam client + a real App ID |

## How a build is put together

1. `velay export` writes a **runner crate** at `<engine>/target/velay-export/<game>/runner`:
   `main.rs` calls `velay_export::player::main(GAME)` (desktop, web) and `lib.rs` expands
   `velay_export::entry_points!(GAME)` (C entry points for iOS/visionOS, `android_main`).
   `GAME` is the stock game, or the project's own game crate:
   ```json
   "export": { "game": { "path": "../my_game", "package": "my_game", "expr": "my_game::GAME" } }
   ```
   It uses the engine's `Cargo.lock` and `target/` dir, so engine dependencies are reused.
   The engine source is found from where `velay` was built; set `VELAY_ENGINE_DIR` if it moved.
2. The project is copied as `project/` (`velay.json`, `world.json`, `assets/`, and a
   `manifest.json` file list); `.velay/` history and `dist/` never ship.
3. The platform packaging runs (below).

The player looks for the project at `$VELAY_BUNDLE`, `<exe>/../Resources/project` (macOS
`.app`), then `<exe>/project`. `--project DIR` overrides it, and `--smoke N [--smoke-out f.png]`
renders N frames offscreen and exits 0 (no window).

### Settings (`velay.json` → `"export"`)

| Key | Default | Used for |
|---|---|---|
| `app_id` | `com.velay.<name>` | bundle id / Android package |
| `display_name` | project `name` | title, home screen |
| `version`, `build` | `0.1.0`, `1` | marketing version, build number / versionCode |
| `icon` | generated | square PNG, 1024² recommended; opaque |
| `launch_image` | none | transparent PNG (3 pixels to a point) in the middle of the iOS launch screen, kept up until the game has drawn itself; its ground is the icon's corner colour |
| `orientation` | `landscape` | `landscape`, `portrait`, `any` (iOS, Android) |
| `tablet_orientation` | `orientation` | iPad: the same choices, where a tablet allows more than a phone (an upright game with a wide layout for a tablet on its side). A folding phone's inner display takes them too: with `any` the game fills it either way up, while the outer display and every other phone keep to `orientation`. Opening or shutting the phone resizes the running game (`Input::screen`, `HostState::safe_area`, whose left and right margins matter there) |
| `apple_icon` | `icon` | the icon of the `ios` and `visionos` apps, where it differs from `icon` |
| `team_id` | none | Apple developer Team ID: signs `ios` and `visionos` device builds |
| `cloud_save` | `false` | Apple: the iCloud key-value entitlement, so `CloudSave` syncs between the player's devices |
| `storekit` | none | Apple: a `.storekit` file in the project, set on the Xcode scheme so purchases can be tried without App Store Connect |
| `mac_catalyst` | `false` | Apple: the `ios` Xcode project also makes a Mac app for the Mac App Store (Mac Catalyst), see below |
| `max_fps` | `60` | iOS: `120` draws at 120 frames a second on a 120 Hz screen (ProMotion) and ticks the game that often there, so `Time::dt` is 1/120 on those devices and 1/60 on the rest: the game's code must take its steps from `Time`, never a constant. The rate is held only while the device holds it. When frames start to come late (a warm phone slows its GPU by up to half) the game is ticked and shown at a steady 60, and 120 is tried again after 30 seconds, then 60, then 120, up to ten minutes (a try that fails is about two seconds of uneven frames). Low Power Mode and a hot device are held at 60 without trying. The fast rate is for what moves under the player's hand: two seconds after the last touch the game is shown at 60 while anything moves by itself (a view turning, an animation), and lower once only water or particles move (24 on a 120 Hz screen, 30 on 60) or nothing does (10; a clock ticking on the screen, half a second or more between changes, counts as nothing); a touch brings the fast rate back at once, and no try at 120 is made while untouched. A dev build's `perf.stats` shows where it stands (`pace`), and launching with `VELAY_PIN_FPS=1` holds 120 for measuring |
| `keep_awake` | `false` | Keep the screen on while the game is open and seen, for a game that is watched or played with few touches: Android, iOS, macOS, Windows, Linux (through systemd) and a browser that can (a page may need one touch first). A dev build on iOS always does |
| `status_bar` | `hidden` | iOS: the clock and battery along the top of the screen: `hidden`, or shown over the game in `dark` marks (a light ground) or `light` ones. The strip it takes is in `Input.host.safe_area`. |
| `ray_tracing` | `false` | iOS, visionOS, Android, Quest: lets the game trace rays (`Environment.ray_tracing`) on a device that can. Off, it draws there with shadow maps, as on a device that can't. On, the driver keeps over 100 MB for it whether or not a ray is cast (measured on an iPhone 17 Pro). Desktop builds trace whenever a world asks. |
| `game` | stock game | game crate to build in |
| `steam_app_id` | none (480 in scripts) | Steam |
| `meta_app_id` | none | Quest: the Horizon Store app id, which turns on Meta's Platform SDK |
| `sign_in` | none | providers for `Auth`: `apple`, `game_center`, `google` (see "Sign-in, stores and links") |
| `google_client_id` | none | the game server's OAuth web client id, for Google on Android and the web |
| `apple_services_id` | none | the site's Services ID, for Apple on the web |
| `links` | none | web addresses (prefixes) that open the game: Associated Domains on Apple, app links on Android |
| `play_billing` | `false` | Android: sell through Google Play. Ships Google's Play Billing library (see "Android") |
| `network` | `false` | Android: ask for the network. Implied by `sign_in`, `links`, `play_billing` and a Quest build's `meta_app_id` |
| `leave_out` | none | files and folders under `assets/` that no export ships (sources, art the game keeps but doesn't show) |
| `web_head` | none | an HTML file whose text goes into the web page's `<head>` |
| `min_os` | macOS 11, iOS 15, visionOS 1, Android API 29 | deployment targets |

### Sign-in, stores and links

The game sees one shape everywhere; the host does the platform's part.

| | Sign-in (`Auth`) | Purchases (`Store.platform`) | `invite` | `share` |
|---|---|---|---|---|
| Apple | `apple`, `game_center` | `app_store` | share sheet | share sheet |
| Android | `google` | `google_play` | share sheet | share sheet |
| Quest | `meta` | `meta` | the headset's invite panel | share sheet |
| Steam | `steam` | `steam` | the overlay's friends list | clipboard |
| Web | `apple`, `google` | none | the browser's share sheet | the browser's share sheet |

- **A Steam purchase starts at the game's server**, which opens the order with Steam's
  `ISteamMicroTxn/InitTxn` (it needs the publisher key, which no game may hold). The game then
  appends `{"order": {"product", "order"}}` to `Store.requests`, Steam asks the player, and the
  answer is the usual `purchase` event with the order as its `receipt`, for the server to finalize.
- **A Google Play purchase** hands the game's server the purchase's JSON as its `receipt` and its
  token as the `transaction`. `{"finish": transaction}` uses it up so it can be bought again; until
  then Play delivers it again at every launch and each time the game comes back to the front. What
  isn't `consumable` is acknowledged at once and listed in `owned`. One paid in cash or waiting for
  a parent is `pending` first and arrives when it's paid. Products are one-time ones; there are no
  subscriptions.
- **Invites.** `invite {text, url, connect, destination}` opens the platform's own list of friends
  and falls back to sharing. A friend who accepts gets `connect` in an `open_link {url}` event;
  so does anyone who opens the game by one of `export.links`, and on the web by an address with a
  query. Treat it as anyone's words: take out of it only what the game checks.
- On a Quest, `destination` is the API name of a destination set up in the store's dashboard.
- `page_call {function, args}` calls a function the web page defines (from `web_head`); it does
  nothing on any other platform.

### Input

The same `Input` on every device: keyboard (WASD/arrows, Space jump, E interact, Shift run,
Enter confirm, R restart, Esc quit unless the game uses it, as Android's Back does), touch (left half is a virtual stick, right half
jumps), Quest Touch controllers (left stick moves, A jumps, trigger interacts, grip runs, B
confirms).
Those are the defaults: a game with a `Controls` component lets its players choose their own
([controls.md](controls.md)).

A `UiTextField` opens the on-screen keyboard where there is one. The game still draws the field;
the system's own stands over it unseen (a browser on a touch screen) or in a bar above the keyboard
(Android, iOS), and what is typed comes in as `Input::text_edits`, each the field's whole text, so
corrections, pasting and a moved caret work. `filter` also picks the keyboard's capitals, `max_len`
its limit, and a `submit_action` makes its Return say Go. The game needs no code for it.

An Android phone's activity (`VelayPhone`) fills the screen, bars hidden until swiped in, and puts
what the camera covers in `HostState::safe_area`. Leaving the game gives it one last tick with
`HostState::backgrounded`, writes its save and silences it, as on iOS.

A page whose root `UiPanel` has `safe_area: true` still covers the whole screen, and lays what stands
on it out clear of the camera, the corners and the home indicator. `HostState::screen_points` gives
the screen's size in points on iOS, on Android and in a browser on a touch screen: set
`UiSettings::ui_height` from it to keep the UI one size to the eye on a phone.

## Per target

### macOS
Prerequisites: Xcode command-line tools. Output: `dist/macos/<Name>.app` (Info.plist, `.icns`,
`Resources/project/`), ad-hoc signed so it runs on this Mac. To distribute: sign with a
Developer ID (`codesign --options runtime --timestamp --sign "Developer ID Application: …"`) and
notarize (`xcrun notarytool submit … --wait`, then `xcrun stapler staple`).

### Web
Prerequisites: `rustup target add wasm32-unknown-unknown` and `wasm-bindgen-cli` matching the
crate version in `Cargo.lock` (the export prints the exact `cargo install` line; currently
`cargo install wasm-bindgen-cli --version 0.2.130 --locked`). Optional: `wasm-opt` (binaryen)
for `--release`. Output: `index.html`, `velay_game.js`, `velay_game_bg.wasm`, `project/`.
Serve over HTTP (`python3 -m http.server -d dist/web`) and open in a WebGPU browser. Sound
files are not loaded on the web yet (no file system; needs fetch-based loading in `velay_sim`).

**Games with their own code.** A project whose Rust lives where hot reload looks for it
(`<project>/game`, exporting `pub const GAME`) is exported with that code without an
`export.game` entry, and its `velay_core = "*"` style dependencies are pointed at this engine.

**Live preview (`velay web`).** Exports for the web, then serves the build with the project's
`velay.json`, `world.json` and `assets/` read live from the project folder (never `.velay/` or
hidden files). The page polls `/__velay/version` once a second and reloads when the world, an
asset or the build changes, so it shows what agents build without re-exporting. The reload starts
the game again from the saved trunk world. Rust changes need `velay web` again, which rebuilds the
wasm (`--no-build` serves the last build). It listens on `127.0.0.1:8080` by default; `--addr
0.0.0.0:8080` serves phones on the same network. In a cloud Claude Code session, the agent runs
`velay web` and reports the port, so the Claude app can show the game in its preview.

A cloud container has no GPU. For `view.capture` (and the GPU tests) there, install Mesa's
software Vulkan driver, lavapipe (`apt-get install -y mesa-vulkan-drivers`). wgpu then finds a CPU adapter, and
a 640×360 capture takes about a second.

### iOS / iOS simulator
Prerequisites: Xcode with the iOS SDK, `rustup target add aarch64-apple-ios aarch64-apple-ios-sim`.
Output: `dist/ios*/<Product>.xcodeproj` with `Host/App.swift` (UIKit app, scene delegate, a
`CAMetalLayer` view driven by `CADisplayLink`), `lib/libvelay_game.a` (for the simulator
`lib/simulator/libvelay_game.a`; `velay export ios --simulator` builds both), `project/` (folder
reference), and the built `.app` under `build/`. For a device: set `export.team_id` to your
Apple developer Team ID and the build is signed for it (Xcode must be signed in to that
account), then `xcrun devicectl device install app --device <name> <the .app>`. Without a
team id, open the project in Xcode, choose a team under Signing & Capabilities, run.
Run works on a device or a simulator even when its library is missing: the project's first build phase
makes it with `lib/build.sh` (minutes the first time, and the reason in the build log if it fails).
It doesn't watch the game's code, so after changing that, export again (`--lib-only`).

**Keeping the project in a repository, for a CI service that archives it** (Xcode Cloud).
`velay export ios --generate-only --out .` writes `ios/<Product>.xcodeproj` and `ios/Host/` into
the project: commit them, and ignore `ios/lib/`, `ios/project/` and `ios/build/`. The project is
written the same every time (each file only when it differs), names no linker flags (they are in
`lib/Link.xcconfig`, made with the library), takes its versions into `Info.plist` from the
`MARKETING_VERSION` and `CURRENT_PROJECT_VERSION` build settings, and has one shared scheme. So a
CI step runs `velay export ios --release --lib-only --out .` to build the library, stamps the
version into the project file, and lets the service archive the scheme; `git diff --exit-code ios`
after the export catches an engine that has moved on from the committed project. `--xcode-in <the
repository's top folder>` puts only the `.xcodeproj` there, where people and Xcode Cloud look for it
(Xcode Cloud's `ci_scripts/` goes beside it); its sources stay in `ios/`. A `--dev` export
differs (its host keeps the screen awake), so keep those in `dist/`. The host includes a privacy
manifest (`Host/PrivacyInfo.xcprivacy`: no tracking, nothing collected, and the two reasons the
Rust standard library needs). **App Store screenshots must not show any
purchase UI** (store screens, prices, buy buttons); hide it with a screenshot-only switch.

**The Mac App Store, from the same project** (`"mac_catalyst": true`). `velay export macos` makes a
bare `.app` with no store and no iCloud; this makes the iOS target run on a Mac as well (Mac
Catalyst), with the same bundle id, so StoreKit and the iCloud save are the iPhone app's and a
purchase opens the game on both. `rustup target add aarch64-apple-ios-macabi`, then
`velay export ios --catalyst [--release]` builds `build/<config>-maccatalyst/<Product>.app`, and
`--lib-only --catalyst` only its library (`lib/catalyst/`), for a CI service that archives. Until the
key is set the scheme has no Mac destination, and Xcode Cloud offers no "Archive - macOS".
- Apple silicon only, macOS 12 up (iOS 15's equal), which is what the store asks of an app without
  Intel code.
- `Host/Mac.entitlements` is the app's entitlements, the sandbox and outgoing connections. A `--dev` build also may listen
  on the network, for its engine server.
- The icon gets the Mac's own sizes, on a rounded plate; from the iPhone's picture alone the Mac app
  has only an iPad's square icon. (`AppIcon.icns` stops at 256 pixels either way, as Apple's own apps'
  do: the larger sizes are in `Assets.car`.)
- A click arrives as a touch, a wheel, two fingers sliding and a pinch as the desktop window's
  (`Pointer::scroll`, `pan`, `pinch`), and the keyboard as its keys. The title bar is over the
  picture and in `HostState::safe_area`. Closing the window quits. The game plays while its window can
  be seen and rests, silent and its save written, when it can't (minimised, hidden, covered, quitting).

### visionOS
Prerequisites: Xcode with the visionOS SDK and simulator runtime;
`rustup toolchain install nightly --profile minimal --component rust-src` (the
`aarch64-apple-visionos(-sim)` targets are tier 3, so std is built with `-Zbuild-std`).
The same Xcode project as iOS (`SDKROOT=xros`, device family 7, a layered `solidimagestack`
icon); the game runs in a **window in the shared space**. winit has no visionOS backend, so the
player is driven from Swift through the `velay_embed_*` C API on every Apple mobile platform.

**Immersive (full space) path — built, not yet run on a Vision Pro.** The generated visionOS
host is a SwiftUI app: the game in a window, an "Enter" ornament that opens an `ImmersiveSpace`,
and a `CompositorLayer` render loop (ARKit head pose, `velay_embed_tick`, one
`velay_embed_render_eye` per view, then `encodePresent`). The Swift is type-checked against the
visionOS SDK by `cargo test -p velay_export --lib`, and the Rust side (wrapping the compositor's
`MTLTexture`, an exact off-axis eye frustum) renders identically to a capture on macOS Metal
(`tests/metal_eye.rs`). Still to do: run it on the device or simulator, compositor depth for
reprojection, and one stereo pass. The original design notes follow.

Add an `ImmersiveSpace` with a
`CompositorLayer` (CompositorServices) to the Swift host; on its render thread, per frame:
`layerRenderer.queryNextFrame()` → `predictTiming` → `queryDrawable()`; for each
`drawable.views[i]`, take `drawable.colorTextures[i]` (an `MTLTexture`) and the eye's
`transform`/`tangents` combined with `ARKit` `WorldTrackingProvider.queryDeviceAnchor`, pass them
to a new C entry `velay_embed_render_eye(handle, mtl_texture, eye_transform[16], tangents[4],
w, h)`, which wraps the texture with `wgpu::hal::metal::Device::texture_from_raw` +
`Device::create_texture_from_hal` and calls `Renderer::render` — the same pattern `velay_xr`
uses for OpenXR swapchain images. Then `drawable.encodePresent()`. Renderer changes it needs are
the same as XR's (off-axis projection, reverse-Z depth to match the compositor, and ideally a
layered/multiview target), listed below.

### Android
Prerequisites: Android SDK (build-tools, a platform, `cmdline-tools`) — found via `ANDROID_HOME`
or `~/Library/Android/sdk` — **and the NDK**:
```sh
~/Library/Android/sdk/cmdline-tools/latest/bin/sdkmanager "ndk;27.2.12479018"
rustup target add aarch64-linux-android
velay export android && adb install -r dist/android/<slug>.apk
```
A JDK (`keytool`) creates `~/.android/debug.keystore` if missing. Release signing:
`VELAY_ANDROID_KEYSTORE`, `VELAY_ANDROID_KEYSTORE_PASS`, `VELAY_ANDROID_KEY_ALIAS`.
`VELAY_ANDROID_LIB=/path/libvelay_game.so` packages a library built elsewhere (CI).
A release also writes `dist/<android|quest>/symbols/libvelay_game.so`, the same library with its line
tables; the APK's copy has only function names. Upload it with the build so the store's crash reports
name lines (the Horizon Store: `ovr-platform-util upload-quest-build --debug-symbols-dir`). The two share
a build ID, so symbols only fit the build they came from.
A phone's `--release` also writes `dist/android/<slug>.aab`, the same build as the app bundle Google
Play takes, signed with the same key (your upload key). It's made with Google's `bundletool`, fetched
for you; `VELAY_BUNDLETOOL=/path/bundletool.jar` uses your own. It needs a JDK.
The APK is a NativeActivity (`android:hasCode="false"`, unless `sign_in` has `google`, or there are
`links` or `play_billing`, which need a little Java and so a JDK); the project ships as APK assets and is
copied to internal storage on first launch of each build.

Google sign-in uses the system's Credential Manager on Android 14 and later, and Play services on an
older phone; `play_billing` uses Google's Play Billing library. The libraries those two need are
fetched from Google's and Maven Central's repositories, each checked against a pinned hash, and cached
under `target/velay-export/cache/google`. They add about 3 MB. With `min_os.android_api` at 34 or more,
sign-in brings none.

### Meta Quest
Everything Android needs. The Khronos OpenXR loader is fetched for you: a pinned release from
Maven Central, checked against its hash and cached under `target/velay-export/cache`. To build
offline, put `libopenxr_loader.so` (arm64-v8a) at `<project>/android/` or set
`VELAY_OPENXR_LOADER`. The SDK and NDK are found in the environment, Android Studio's folder or
Homebrew's; `velay doctor` shows what was found. Then `velay export quest` and, with the headset in developer mode,
`adb install -r dist/quest/<slug>.apk`. The game runs in an OpenXR session (`velay_xr`): the
runtime creates the Vulkan device (`XR_KHR_vulkan_enable2`), wgpu wraps it, each eye renders into
its layer of the stereo swapchain. The player stands at the world's active camera (yaw only).
To check on device: `adb logcat -s velay_export velay_xr RustStdoutStderr`.

The manifest's store-facing choices are the game's, under `"export": {"quest": {...}}`:
`devices` (`com.oculus.supportedDevices`, default `quest2`, `questpro`, `quest3`, `quest3s`),
`passthrough_required` (a mixed-reality game), `boundaryless` (no guardian to draw first) and
`splash` (a PNG Horizon OS shows over passthrough while the game loads). Every Quest build is
focus-aware (the system menu opens over the game, which gets `HostState::unfocused` and no hands
until it closes), backed up and kept out of the recent apps. `android_target_api` pins
`targetSdkVersion`; unset, it is the newest platform installed.

The Horizon Store: with `export.meta_app_id` the build ships Meta's Platform SDK loader (a pinned
Maven Central release, checked and cached like the OpenXR loader; offline, put
`libovrplatformloader.so` at `<project>/android/` or set `VELAY_META_PLATFORM_LOADER`) and asks
for the network. The player checks the entitlement at launch (VRC.Quest.Security.1): the game
gets `entitlement {state, reason}`, `state` being `entitled`, `refused` or `limited` (no answer in
10 s, a network error, which are tried again every 30 s, or an SDK that didn't start). What to do
with a refusal is the game's: `HostState::development` says whether it runs from a `--dev` build,
and a `quit {}` event ends the app. Purchases go through the game's `Store` (`Store.platform` is
`meta`, so a game can list Meta's SKUs), and an `achievement {id}` event unlocks the Dashboard's
achievement `id` once the player is entitled.

Store builds: `--release` without `--dev` (no engine server), signed with the game's key
(`VELAY_ANDROID_KEYSTORE`, `VELAY_ANDROID_KEY_ALIAS`, and the password in
`VELAY_ANDROID_KEYSTORE_PASS`, which goes to `apksigner` by name and is never printed). `--app-id`,
`--name`, `--version` and `--build` stand in for `velay.json`'s, so one project makes a dev build
beside the store's.

### Windows
On Windows: `velay export windows` (MSVC toolchain from Visual Studio Build Tools). From macOS
or Linux: `cargo install cargo-xwin --locked`; on first use cargo-xwin downloads the MSVC CRT and
Windows SDK, which requires accepting Microsoft's license. Output: `dist/windows/<Name>/` with
`<slug>.exe` and `project/` — zip it.

### Linux
On Linux (with `libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev`): `velay export
linux`. Cross from macOS: `brew install zig && cargo install cargo-zigbuild`, plus an ALSA
sysroot (not set up; building on Linux or in the `export` workflow is simpler).

### Steam
`velay export steam` builds the **host** desktop app with the `steam` feature (steamworks-rs):
Steam initialises from `export.steam_app_id` (the game runs on without Steam), callbacks are
pumped on a thread, an `achievement {id}` event unlocks the achievement of that API name, pages
open in the overlay, and sign-in, purchases and invites work as in "Sign-in, stores and links".
The sign-in ticket is a web API ticket for the identity `nakama`. Output:
```
dist/steam/content/<Name>.app (or <Name>/)   exe, project/, libsteam_api, steam_appid.txt
dist/steam/scripts/app_build_<app>.vdf, depot_build_<app+1>.vdf
```
Upload with `steamcmd +login <builder> +run_app_build dist/steam/scripts/app_build_<app>.vdf
+quit`. Build each OS depot on that OS.

## CI

`.github/workflows/export.yml` runs **only by hand** (`workflow_dispatch`, choose a target).
Every job and step has a timeout; runs of the same target cancel older ones. Estimated billed
minutes (warm cache): linux/web/android/quest ~10–12 each, windows ~30 (2×), apple ~250 (10×,
macOS + iOS sim + visionOS sim). Prefer single targets over `all` (~325).

## Renderer changes XR and visionOS want (for the renderer owner)

1. ~~**Off-axis projection**~~ done: `View::from_tangents` (a symmetric frustum plus a lens
   shift, exact when the eye texture's aspect matches its tangents); `velay_xr` and the visionOS
   immersive path use it.
2. **Stereo in one pass**: `Renderer::render_stereo` shares the shadow maps and world-space
   panels between the eyes, with cascades fitted to cover both, and the OpenXR path uses it.
   The visionOS host still renders each eye through its own call, so it doesn't share yet. True
   multiview (both eyes in one pass over a 2-layer target) remains open: its payoff is frame time
   on a headset, so measure there first.
3. ~~**Reusable depth/MSAA targets**~~ already so: targets are keyed by size and both eyes share
   one size, so alternating eyes doesn't reallocate.
4. Optional **reverse-Z** to match visionOS's compositor depth, and a depth output for
   OpenXR depth layers / CompositorServices depth textures.
5. Async-friendly `Gpu` construction (`Gpu::with_instance` blocks with pollster; the player
   builds its own `Gpu` from the public fields so the web works).
