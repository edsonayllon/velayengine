# kira 0.12.6, with one fix

kira (https://github.com/tesselode/kira) by Andrew Minnich and contributors, MIT OR Apache-2.0,
copied unchanged from crates.io version 0.12.6 except for `src/backend/cpal/desktop/stream_manager.rs`.
The workspace uses it through `[patch.crates-io]`; drop the copy once kira handles this itself.

**The fix.** When the audio device goes away or changes (on iOS: an interruption, a route change,
another app's sound), kira stops its stream and starts a new one, and unwrapped the result. iOS refuses
a start while the app's audio is still interrupted (`'!int'`, OSStatus 560557684), so the unwrap
panicked on kira's thread, and an exported game, which aborts on any panic so it is reported, closed.
Seen on an iPhone 17 Pro on 2026-12-21, mid-game. Now a failed start takes back the renderer the
dropped stream returns, leaves the manager idle, and the next check (every 500 ms) tries again, so the
sound comes back when the device allows it. Every change is marked `velay:` in the source.
