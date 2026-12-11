# Room blur: the passthrough room out of focus

Status (2026-12-11): shipped behind a game's own switch (a game sets `Environment.room_blur` while its
player has the blur turned on; the engine asks for the camera permission the first time, opens the
camera only while a world wants the blur, and closes it when it doesn't or the app is paused). Code:
`crates/velay_xr/src/room_blur.rs`, wired into `session.rs`. A Quest export that uses it sets
`export.quest.headset_camera`, which adds the two camera permissions to the manifest.

## Why it can't be a shader

On Quest the runtime composites passthrough *under* the app's layers (`XR_FB_passthrough`). The app never
gets those pixels, and the passthrough styles (colour maps, opacity, edges) have no blur. A blur has to be
drawn from the **Passthrough Camera API** (Android Camera2 on Quest 3/3S, Horizon OS 74+), as a layer of
its own between the room and the game.

## How the prototype works

1. A worker thread opens camera `50` through the NDK (`libcamera2ndk.so` and `libmediandk.so`, loaded with
   `dlopen`, so no link changes) at 1280×1280 YUV_420_888 at 30 fps. It polls `AImageReader_acquireLatestImage`.
2. Each frame is placed using the head's pose **when the frame was taken**: `xrLocateSpace(VIEW, LOCAL, t)`,
   where `t = xrNow - (CLOCK_MONOTONIC now - AImage timestamp)` (`XR_KHR_convert_timespec_time`).
3. The frame is projected into a 512×256 equirect panorama in the LOCAL space, centred on the head. Each texel
   is the camera's sample where its ray meets a 2 m sphere. The panorama accumulates frames, and a
   push-pull fill covers what the camera hasn't seen yet.
4. The panorama is blurred on the CPU (cascaded box passes, wider near the poles), then given alpha 0
   around the focus point, with an angular clear zone and a fade.
5. It goes to the compositor as an **`XR_KHR_composition_layer_equirect2`** layer (radius 2 m, its own
   256-wide RGBA8 sRGB swapchain), ordered `[passthrough, room blur, game projection]`. The runtime keeps it
   world-locked at display rate, so the 30 Hz feed and its latency only show as late updates, not swimming.
6. Tuning on the device, re-read every second: `/sdcard/Android/data/<package>/files/room_blur.json`, a flat
   object with `mode` ("wallpaper" | "gradient"), `blur_deg`, `margin_deg`, `fade_deg`, `soft_deg`,
   `strength`, `gain`, `saturation`, `fresh`, `camera`, `invert_pose`, `off`.

## Measured on a Quest 3 (Horizon OS v210)

- Cameras: `50` (left) and `51` (right). Formats are YUV_420_888 from 320×240 up to 1728×1728. The square
  sizes (1280², 1728²) keep the intrinsics simple: they're given for the 1728² sensor, so scale by
  size/1728. AE target fps 15, 30 or 60.
- Camera 50 (left): `lens.poseTranslation` (-0.032, -0.019, -0.062) m and `lens.poseRotation` (x, y, z, w)
  ≈ (-0.995, 0.0005, -0.0045, 0.096), which is about 180° about X with an 11° tilt. `poseReference`
  GYROSCOPE. Intrinsics fx = fy ≈ 1168, cx ≈ 874, cy ≈ 866 at 1728², so a field of view of about 73° by 73°.
- Using the rotation as **camera-to-head**, with the camera looking down its +Z and +Y down, the blurred room
  lined up with the real one in one half-opacity capture (no double edges). `invert_pose` flips it if a
  later check disagrees.
- Frame timestamps are CLOCK_MONOTONIC, and frames arrive **35–38 ms** after capture.
- Permissions: `android.permission.CAMERA` + `horizonos.permission.HEADSET_CAMERA`; for dev, use
  `adb shell pm grant`.
- CPU: the worker takes about 11% of a core at 256×128 and about 70% at 512×256 (stitching all texels and
  the blur). Move the blur to the GPU, or blur at a lower resolution, before shipping.
- Headset captures (`com.oculus.metacam` TAKE_SCREENSHOT) **include** passthrough and the blur layer, which
  is the easiest way to judge the look.

## What the headset showed

- An angular falloff (blur growing with the angle from the focus) doesn't read as a camera's bokeh:
  "it's not based on distance like a real bokeh". A crossfade from sharp to blurred reads as a sharp island.
- At startup the area the camera hadn't seen stayed sharp. The push-pull fill fixes that.

## Real bokeh: the plan (not built)

A camera's blur depends on **depth**. Each point's circle of confusion is about `aperture × |1/d − 1/d_focus|`
(radians, with the aperture in metres), so whatever is as far away as the focus stays sharp, nearer and farther
things blur, and the blur levels off toward infinity.

- Depth: **`XR_META_environment_depth`**, Quest 3 and 3S. openxr 0.22 has the bindings
  (`ExtensionSet::meta_environment_depth`, `raw::EnvironmentDepthMETA`). The runtime fills a 2-layer depth
  swapchain (about 320² per eye, D16, non-linear); `xrAcquireEnvironmentDepthImageMETA` gives
  `near_z`/`far_z` and each view's pose and fov. Linearise with `z = n / (1 − d)` when far is infinite.
  It needs the **spatial data permission** (`com.oculus.permission.USE_SCENE`), which is a second prompt
  for players.
- Reading it: wrap the depth images in wgpu (Depth16Unorm, COPY_SRC), copy each acquired one to a buffer, and
  map it (about 400 KB). Mind the layout wgpu assumes for an external image. The alternative is sampling it
  in a GPU blur pass, which avoids the readback.
- Per panorama texel: look up the depth along its ray. Use it both to place the camera sample (better parallax
  than the fixed 2 m sphere) and to choose the blur (pick between blur levels by CoC). Alpha rises with the
  CoC, so in-focus real things, such as hands at the cube, show the real passthrough.
- Expected problems: the depth map is coarse and noisy at edges, so there will be halos around hands and
  furniture; depth holes; and a foreground object's blur bleeding over a sharp background (gather blur).
  A disc kernel with boosted highlights gives the bokeh look once depth works.

## Before shipping any of it

- The permission prompt or prompts, and the store's data-use answers.
- Quest 3/3S only. Degrade to plain passthrough elsewhere: equirect2 and timespec conversion are checked.
- Close the camera on pause and reopen it on resume, and handle `onDisconnected`.
- Lower the worker's thread priority (it runs at nice -10, the render thread's).
- Frame time at the target refresh rate, from a non-dev build.
