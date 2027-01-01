// Generated into Android exports that links open (`velay.json` `export.links`). The system's
// NativeActivity keeps the intent it was started with, so a link tapped while the game runs would
// never be seen: this one keeps the newest, which the player reads (`player/android.rs`).
package dev.velay;

import android.app.NativeActivity;
import android.content.Intent;

public final class VelayActivity extends NativeActivity {
    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
    }
}
