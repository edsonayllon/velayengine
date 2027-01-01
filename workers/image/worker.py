#!/usr/bin/env python3
"""The Velay image worker: words (and reference pictures) -> a PNG, over the small contract the
engine's `image` provider speaks (crates/velay_forge/src/provider.rs).

    POST /v1/text_to_image  {prompt, aspect_ratio?, width?, height?, seed?, steps?,
                             reference_images?: [{mime_type, data}]}  -> {job_id}
    GET  /v1/jobs/<id>      -> {status: pending|done|failed, progress, error?, seconds?}
    GET  /v1/jobs/<id>/image.png
    GET  /health            -> {ok, model, ready}   (no key needed)

`modal_app.py` runs it on a rented GPU. On your own (an NVIDIA card with 24 GB):

    pip install -r workers/image/requirements.txt
    hf download black-forest-labs/FLUX.2-klein-4B --local-dir models/klein
    python3 workers/image/worker.py --models models

The model allows commercial use, its parts included: check the makers' own pages before changing
it. The worker listens on 127.0.0.1 only, unless it has a key (VELAY_WORKER_KEY).
Jobs run one at a time. Pictures are kept in memory until KEEP newer ones have finished.
"""

import argparse
import base64
import binascii
import hmac
import io
import json
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# FLUX.2 [klein] 4B. Checked 2027-01-01 on the makers' pages: the weights are Apache-2.0 (the 9B
# ones are not), and so is the Qwen3-4B text encoder that comes with them.
MODEL = "klein"
REPO = "black-forest-labs/FLUX.2-klein-4B"
STEPS = 4  # it is distilled for four
REFERENCES = 4
# The model is trained around one megapixel; sides are multiples of 16.
AREA = 1024 * 1024
MIN_SIDE, MAX_SIDE, MAX_STEPS = 256, 2048, 50
MAX_BODY = 64 * 1024 * 1024
# With references the model needs more memory: a bigger picture than this doesn't fit beside four.
REFERENCE_AREA = 2 * AREA
KEEP = 32

JOBS = {}
LOCK = threading.Lock()  # guards JOBS
GPU = threading.Lock()  # one picture at a time
READY = threading.Event()
STATE = {"key": "", "generate": None, "error": None}


class BadRequest(ValueError):
    """A request the caller can fix; the message says how."""


def number(p, name, default, low, high):
    """An integer field of the request within its range."""
    value = p.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or not low <= value <= high:
        raise BadRequest(f"{name} must be a number from {low} to {high}, got {value!r}")
    return int(value)


def size(p):
    """(width, height): as asked, or about a megapixel in `aspect_ratio` (default 3:4)."""
    ratio = str(p.get("aspect_ratio") or "3:4")
    try:
        w, h = (float(x) for x in ratio.split(":"))
        if not (w > 0 and h > 0 and 1 / 4 <= w / h <= 4):
            raise ValueError
    except ValueError:
        raise BadRequest(f'aspect_ratio must look like "16:9" and be between 1:4 and 4:1, got {ratio!r}') from None
    width = number(p, "width", (AREA * w / h) ** 0.5, MIN_SIDE, MAX_SIDE)
    height = number(p, "height", (AREA * h / w) ** 0.5, MIN_SIDE, MAX_SIDE)
    return tuple(max(MIN_SIDE, round(side / 16) * 16) for side in (width, height))


def parse(p):
    """The request, checked before any GPU time is spent on it."""
    if not isinstance(p, dict):
        raise BadRequest("expected a JSON object")
    prompt = p.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise BadRequest("prompt is missing: say what to draw")
    refs = p.get("reference_images") or []
    if not isinstance(refs, list) or len(refs) > REFERENCES:
        raise BadRequest(f"reference_images must be a list of at most {REFERENCES}")
    try:
        images = [base64.b64decode(r["data"], validate=True) for r in refs]
    except (TypeError, KeyError, binascii.Error) as e:
        raise BadRequest(f"reference_images must be [{{mime_type, data: base64}}]: {e}") from None
    width, height = size(p)
    if images and width * height > REFERENCE_AREA:
        raise BadRequest(f"{width}x{height} is too big with reference_images: ask for at most 2 megapixels")
    return {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": number(p, "seed", 0, 0, 2**63 - 1),
        "steps": number(p, "steps", STEPS, 1, MAX_STEPS),
        "references": images,
    }


def load(folder):
    """Loads the model onto the GPU; returns generate(job) -> PNG bytes."""
    import diffusers  # imported here so the tests and --help need neither it nor torch
    import torch
    from PIL import Image, ImageOps

    pipe = diffusers.Flux2KleinPipeline.from_pretrained(
        os.path.join(folder, MODEL), torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.to("cuda")

    def generate(job):
        extra = {}
        if job["references"]:
            opened = (Image.open(io.BytesIO(data)) for data in job["references"])
            extra["image"] = [ImageOps.exif_transpose(image).convert("RGB") for image in opened]
        picture = pipe(
            prompt=job["prompt"],
            width=job["width"],
            height=job["height"],
            num_inference_steps=job["steps"],
            guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(job["seed"]),
            **extra,
        ).images[0]
        out = io.BytesIO()
        picture.save(out, "PNG")
        return out.getvalue()

    return generate


def start_loading(folder, loader=load):
    """Loads in the background, so the first request is answered while the model comes up."""

    def work():
        started = time.time()
        try:
            STATE["generate"] = loader(folder)
            print(f"image-worker: {MODEL} ready in {time.time() - started:.1f} s", flush=True)
        except Exception as e:  # every job reports it, instead of waiting for a model that won't come
            traceback.print_exc()
            STATE["error"] = f"the model did not load: {type(e).__name__}: {e}"
        READY.set()

    threading.Thread(target=work, daemon=True).start()


def update(job_id, **kw):
    with LOCK:
        JOBS[job_id].update(kw)


def run_job(job_id, job):
    try:
        READY.wait()
        if STATE["error"]:
            raise RuntimeError(STATE["error"])
        with GPU:
            started = time.time()
            update(job_id, progress=0.5)
            png = STATE["generate"](job)
        # Seconds of GPU work for this picture, without the start-up: what its price is made of.
        update(job_id, status="done", progress=1.0, png=png, seconds=round(time.time() - started, 2))
    except Exception as e:  # report it to the engine instead of dying with the thread
        traceback.print_exc()
        update(job_id, status="failed", error=f"{type(e).__name__}: {e}")
    with LOCK:
        finished = [k for k, j in JOBS.items() if j["status"] != "pending"]
        for old in finished[:-KEEP]:
            del JOBS[old]


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, value):
        self._send(code, json.dumps(value).encode(), "application/json")

    def _allowed(self):
        """Whether the caller sent the worker's key (when it has one)."""
        auth = self.headers.get("Authorization", "")
        sent = auth[7:] if auth.startswith("Bearer ") else ""
        if not STATE["key"] or hmac.compare_digest(sent.encode(), STATE["key"].encode()):
            return True
        self._json(401, {"error": "wrong or missing key: send the worker's key as a bearer token"})
        return False

    def _drain(self, length):
        """Reads and drops a refused body: closing on a client that is still sending hides the answer from it."""
        left = min(length, 4 * MAX_BODY)
        while left > 0 and (chunk := self.rfile.read(min(left, 1 << 16))):
            left -= len(chunk)

    def do_POST(self):
        if self.path != "/v1/text_to_image":
            return self._json(404, {"error": f"no route {self.path}"})
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._json(400, {"error": "Content-Length is not a number"})
        if not self._allowed():
            return self._drain(length)
        if not 0 <= length <= MAX_BODY:
            self._json(413, {"error": f"the request is over {MAX_BODY >> 20} MB"})
            return self._drain(length)
        try:
            job = parse(json.loads(self.rfile.read(length)))
        except ValueError as e:  # BadRequest and unreadable JSON
            return self._json(400, {"error": str(e)})
        job_id = uuid.uuid4().hex[:12]
        with LOCK:
            JOBS[job_id] = {"status": "pending", "progress": 0.0}
        threading.Thread(target=run_job, args=(job_id, job), daemon=True).start()
        return self._json(200, {"job_id": job_id})

    def do_GET(self):
        if self.path == "/health":
            ready = READY.is_set() and not STATE["error"]
            return self._json(200, {"ok": not STATE["error"], "model": MODEL, "ready": ready})
        parts = self.path.strip("/").split("/")
        if len(parts) not in (3, 4) or parts[:2] != ["v1", "jobs"] or parts[3:] not in ([], ["image.png"]):
            return self._json(404, {"error": f"no route {self.path}"})
        if not self._allowed():
            return None
        with LOCK:
            job = dict(JOBS.get(parts[2], {}))
        if not job:
            return self._json(404, {"error": f"no job {parts[2]} (the worker forgets its jobs when it stops)"})
        if len(parts) == 4:
            if job["status"] != "done":
                return self._json(409, {"error": "the picture is not ready"})
            return self._send(200, job["png"], "image/png")
        return self._json(200, {k: v for k, v in job.items() if k != "png"})

    def log_message(self, fmt, *args):
        sys.stderr.write("image-worker: " + fmt % args + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (a key is required beyond this machine)")
    ap.add_argument("--models", default="models", help=f"the folder that holds {MODEL}/")
    args = ap.parse_args()
    STATE["key"] = os.environ.get("VELAY_WORKER_KEY", "")
    if args.bind not in ("127.0.0.1", "localhost", "::1") and not STATE["key"]:
        sys.exit(f"refusing to listen on {args.bind} without a key: set VELAY_WORKER_KEY")
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    start_loading(args.models)
    print(f"image worker on http://{args.bind}:{args.port} (model: {MODEL})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
