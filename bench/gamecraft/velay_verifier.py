"""GameCraft-Bench's verifier, scoring a Velay project instead of a Godot one.

Run it exactly as the benchmark runs its own (same arguments, same outputs):

    python3 velay_verifier.py --project /workspace/game --rubric /tests/rubric.json --output /logs/verifier

The benchmark's package (`gamecraft_bench`, from a checkout of its repository) must be importable;
nothing in it is edited. Scoring, frame sampling, the judges, the rubric and every output file are
the benchmark's own code. Two steps are swapped, because they launch Godot:

* The build gate. The rubric's `godot --headless --path <project> --quit-after 5` becomes
  `velay replay` of an empty five-frame trace: the game's code must compile, its setup must run
  and it must tick without failing.
* The replay of each demo trace. Godot's is a window under Xvfb, fed by xdotool in real time and
  recorded with ffmpeg. Velay's is `velay replay`: the same events through the same key and
  pointer handling as its play window, a fixed tick at a time, with a frame saved every half
  second of game time (the rate the judge samples at). Tasks get one CPU and no GPU, where Velay
  draws a 1280x720 frame in about half a second, so it cannot be recorded in real time.

That second difference is not neutral and belongs beside any number this produces: a stepped
replay lands every event on an exact tick, while Godot's real-time replay can drop or delay
events when the machine is slow.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from gamecraft_bench.verifier import cli, replay, score
from gamecraft_bench.verifier.replay import ReplayError, ReplayResult

VELAY = os.environ.get("VELAY_BIN", "velay")
# Seconds of game time between saved frames: the judge's sampling interval.
FRAME_SECONDS = 0.5


def _velay(project_dir: Path, args: list[str], *, timeout: float, log: Path | None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [VELAY, *args, "--project", str(project_dir)],
        capture_output=True, text=True, timeout=timeout,
    )
    if log is not None:
        log.write_text((proc.stdout or "") + (proc.stderr or ""))
    return proc


def replay_trace(
    *,
    project_dir: Path,
    trace_path: Path,
    output_mp4: Path,
    viewport: tuple[int, int] = (1280, 720),
    record_size: tuple[int, int] | None = (854, 480),
    fps: int = 30,
    godot_bin: str | None = None,
    settle_seconds: float = 1.5,
    log_dir: Path | None = None,
    max_replay_seconds: float = 90.0,
) -> ReplayResult:
    """The benchmark's `replay_trace`, for a Velay project: same arguments, same result."""
    project_dir = Path(project_dir).resolve()
    trace_path = Path(trace_path).resolve()
    output_mp4 = Path(output_mp4).resolve()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if log_dir is not None:
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
    for tool in (VELAY, "ffmpeg"):
        if shutil.which(tool) is None:
            raise ReplayError(f"required tool not on PATH: {tool}")

    # The trace's length, by the benchmark's own rule: its duration or its last event.
    trace = json.loads(trace_path.read_text())
    events = list(trace.get("events", []))
    frames = max([int(trace.get("duration_frames", 0)), *(int(ev["frame"]) for ev in events)])
    if frames < 0:
        raise ReplayError(f"negative trace duration/frame in {trace_path}")
    seconds = frames / fps
    if seconds > max_replay_seconds:
        raise ReplayError(f"trace lasts {seconds:.2f}s, exceeding max_replay_seconds={max_replay_seconds}s")
    trace["duration_frames"] = frames
    work = output_mp4.parent / f"{output_mp4.stem}_velay"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (work / "trace.json").write_text(json.dumps(trace))

    w, h = viewport
    try:
        proc = _velay(
            project_dir,
            ["replay", str(work / "trace.json"), "--out", str(work / "frames"), "--fps", str(fps),
             "--every", str(FRAME_SECONDS), "--width", str(w), "--height", str(h)],
            # Half a second a frame on one CPU, two frames a second of game time, and room to build.
            timeout=max_replay_seconds * 6 + 600,
            log=log_dir / "velay.log" if log_dir else None,
        )
    except subprocess.TimeoutExpired as e:
        raise ReplayError(f"velay replay timed out after {e.timeout}s") from e
    if proc.returncode != 0:
        raise ReplayError(f"velay replay failed: {(proc.stderr or proc.stdout).strip()[-800:]}")

    # The saved frames as a video at their own rate, so the benchmark samples it as it would a
    # recording: one frame every FRAME_SECONDS.
    scale = [] if record_size is None else ["-vf", f"scale={record_size[0]}:{record_size[1]}:flags=lanczos"]
    ff = subprocess.run(
        ["ffmpeg", "-y", "-framerate", str(1 / FRAME_SECONDS), "-i", str(work / "frames" / "frame_%04d.png"),
         *scale, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps), str(output_mp4)],
        capture_output=True, text=True,
    )
    if log_dir is not None:
        (log_dir / "ffmpeg.log").write_text(ff.stderr or "")
    if ff.returncode != 0 or not output_mp4.exists():
        raise ReplayError(f"ffmpeg could not write {output_mp4}: {(ff.stderr or '').strip()[-400:]}")
    return ReplayResult(output_mp4=output_mp4, duration_seconds=seconds, godot_returncode=0)


def _run_build_check(spec: dict, output_dir: Path) -> tuple[bool, str]:
    """The benchmark's build gate, for a Velay project: it builds, starts and ticks, or fails."""
    project = Path(os.environ.get("GAME_PROJECT_PATH", "/workspace/game"))
    log_path = output_dir / "build.log"
    timeout = float(spec.get("timeout_seconds", 60)) + 600  # compiling the game's code counts here
    if not (project / "velay.json").exists():
        msg = f"{project} is not a Velay project (no velay.json)"
        log_path.write_text(msg)
        return False, msg
    empty = output_dir / "build_check_trace.json"
    empty.write_text(json.dumps({"duration_frames": 5, "events": []}))
    try:
        proc = _velay(project, ["replay", str(empty), "--out", str(output_dir / "build_check_frames")],
                      timeout=timeout, log=None)
    except subprocess.TimeoutExpired:
        msg = f"build_check timed out after {timeout}s"
        log_path.write_text(msg)
        return False, msg
    except OSError as e:
        msg = f"build_check could not run: {e}"
        log_path.write_text(msg)
        return False, msg
    out = (proc.stdout or "") + (proc.stderr or "")
    log_path.write_text(out)
    return proc.returncode == 0, out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--project" in argv:
        os.environ["GAME_PROJECT_PATH"] = argv[argv.index("--project") + 1]
    # `score` imported these by name, so they are replaced there; `replay` too, for anyone else.
    replay.replay_trace = replay_trace
    score.replay_trace = replay_trace
    score._run_build_check = _run_build_check
    return cli.main(argv)


if __name__ == "__main__":
    sys.exit(main())
