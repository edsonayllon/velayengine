# Bare-hand interaction on Quest: what works

Learned porting a puzzle game whose board is a cube floating in front of the player (December 2026), from six
recordings of the owner playing on a Quest 3, each replayed through the game. Read this before designing hand
interaction for any game on this engine. That game's room code (its `xr` module: hands, cube and poke) and its own
XR notes hold the implementation and the record of each finding.

## The rule

**What looks like a physical object answers to the gestures you'd use on the real thing.** Players reach for a
virtual cube as if it were there. They grab it from the side and twist their wrist, push a side face to spin it, and
touch a face to tap it. The screen way (dragging a face toward you like glass) works too, but it isn't enough on its
own. When a gesture fights the player, they feel they are "walking on eggshells", and they stop playing. The test
that it works is that the player starts playing the game instead of testing the controls.

## Measure, don't guess

- A dev build (`velay export quest --dev`) records every tick's input, every hand joint included. Pull it with
  `velay call --addr 127.0.0.1:7878 device.recording '{"session":"device"}'` after `adb forward tcp:7878 tcp:7878`.
  It starts fresh each time the app restarts, and store builds don't record.
- Replay it through the game, logging what each hand did. That game's `tests/replay_hands.rs` is a worked example.
  **Replay at the headset's tick rate** (120 Hz on a Quest 3 at 120 Hz; `Time::dt` defaults to 1/60). At 60 every
  timed rule runs twice as fast, and the replay looks better than the headset felt.
- A recording has positions, not intent. A video, or the player saying what they meant ("I was flipping it from the
  side"), is what tells a tap from a drag. Don't ship a rule fitted to a guess about intent: a "rest 0.1 s, then it's
  a tap" rule built on a guess made every drag that began with a pause into a tap.
- Once a replay changes what happens (the cube turns where it didn't), everything after it is the player reacting to
  a different scene. Judge a change on the stretch before the first divergence.

## Poking (a fingertip pressing a surface)

Nothing stops a finger in the air. Every rule below follows from that.

- **Start only on crossing into a face from outside**, as a finger touches glass (within 5 mm: tracking puts a
  touching fingertip a few millimetres either side). A finger already inside the object (it came in through another
  face, or is still in after a grab) must start nothing. A poke that started deep inside turned the cube at once.
- **Only the slide along the face counts, never the push.** Fingers push 1 to 7 cm into the face. Measured: taps slid
  0.5 to 3 cm along the face, drags 10 to 29 cm. A single fixed slop of 3.5 cm separates them. Slops that grew with
  the push, or that ignored the line the finger came in along, held drags back 0.2 to 0.4 s, and drags felt dead.
- **Ending a poke**: when the fingertip pulls back 2 cm from where it touched (not from the object's surface: a
  turning object rotates to keep its face under the finger), when it has gone right through, or when it has moved
  past the object altogether (3 cm beyond the sphere it sweeps). Without that last rule, a drag followed a hand moved
  40 cm away. Letting go flicks the object on with the drag's speed.
- **Faces turned away from the eye are pushed, not tapped.** On a cube, a side seen edge-on turns the cube, following
  the finger, and never selects. Ignoring side faces stopped stray brushes but broke flipping the cube from its side,
  which is the most natural gesture.
- **A poke has time**: 1.5 s to count as a tap (a trigger click gets 0.7 s). Pushing into air and back out is slow.
- **Don't swallow a touch in an animation's tail.** A snap eases out, so the object looks still well before it ends.
  A press that stops the snap and swallows its tap then restarts it, and the next poke is swallowed too, so taps fail
  in streaks. Finish a snap that's within 15° of its end and take the tap.
- **Panels**: press them from the front only. The engine presses world panels from each hand's aim ray, so a game
  step before `ui.pointers` swaps a touching fingertip's ray for one from the fingertip into the panel, pressed
  (that game's `xr::poke`). A finger leaving the cube through a panel beside it pressed it from behind until this
  rule.
- **Reach**: a seated player reaches about 0.6 m. Anything meant to be poked (a number pad, buttons) stands at the
  object's own depth, keeping its angular size, and clears the sphere the object sweeps when it turns. Moving only the
  pad nearer put it between the player's lap and the buttons above it, blocking their beams.

## Grabbing

- **A grab is the whole hand closing.** The engine's `grab_strength` reads how far the fingers curl (the index has
  to curl too: a pointing hand isn't a grip). A pointing hand pulling its finger back after a tap also curls into a
  fist, though, and that took the cube 12 times in one session. The fix: grip only if the middle, ring and little
  fingers were open (curl ratio 0.55 or more) within the last 0.6 s. Before deliberate grabs they were 0.62 to 1.34;
  in the accidental ones they never opened past 0.45.
- **Fingertips touch first.** A hand reaching to grab touches the face with its fingertips 0.1 to 0.4 s before it
  closes. A hand that closes during a poke drops the poke (no tap) and grabs.
- **A carried object follows the palm** (the hand's grip pose), so it turns with the wrist. Meta's aim pose for a
  bare hand points from the shoulder and doesn't follow the wrist.
- **After letting go**, the fingertip is still inside. The crossing rule above keeps that from starting a poke as the
  hand pulls away. Before it, a dropped cube spun as the hand left.

## Camera access (passthrough)

Reading the headset's cameras (`Environment::room_blur`) needs `horizonos.permission.HEADSET_CAMERA` and
`android.permission.CAMERA`. Horizon's prompt lists both and leaves the headset camera **unticked by default**. A
player who accepts the prompt as it stands gets no camera, and one refusal is final: later requests close without
showing anything. Plan for that before shipping a camera feature: say why the feature is off, and offer the way to the
app's permissions page. Asking for the cameras also means updating Meta's Data Use Checkup first.
