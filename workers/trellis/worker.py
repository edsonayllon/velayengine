#!/usr/bin/env python3
"""The Velay TRELLIS worker: image -> textured 3D model, over the small contract the engine's
`trellis` provider speaks (crates/velay_forge/src/provider.rs).

    POST /v1/image_to_3d   {image_base64, ext, resolution?, seed?, decimation_target?, texture_size?}
                           -> {job_id}
    GET  /v1/jobs/<id>     -> {status: pending|done|failed, progress, error?}
    GET  /v1/jobs/<id>/model.glb

Today it runs TRELLIS.2 on Microsoft's demo (huggingface.co/spaces/microsoft/TRELLIS.2), with
the Hugging Face token the engine sends as its bearer key. That backend is for building and
testing: it is rate limited, and the demo depends on NVIDIA's nvdiffrast, whose licence is
non-commercial. A worker on our own GPU will implement the same three calls.

    python3 -m venv .venv && .venv/bin/pip install -r workers/trellis/requirements.txt
    .venv/bin/python workers/trellis/worker.py [--port 8765]

It listens on 127.0.0.1 only and keeps finished models in a temp folder until it exits.
"""

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPACE = "microsoft/TRELLIS.2"
JOBS = {}
LOCK = threading.Lock()
WORK = tempfile.mkdtemp(prefix="velay_trellis_")


def run_job(job_id, token, image_path, p):
    """One generation on the demo Space: prepare the image, generate, export a GLB."""
    from gradio_client import Client, handle_file  # imported here so --help works without it

    def update(**kw):
        with LOCK:
            JOBS[job_id].update(kw)

    try:
        client = Client(SPACE, token=token or None, verbose=False)
        client.predict(api_name="/start_session")
        update(progress=0.1)
        prepared = client.predict(handle_file(image_path), api_name="/preprocess_image")
        update(progress=0.2)
        client.predict(handle_file(prepared), int(p.get("seed", 0)), str(p.get("resolution", 1024)), api_name="/image_to_3d")
        update(progress=0.7)
        glb, download = client.predict(
            int(p.get("decimation_target", 300000)), int(p.get("texture_size", 2048)), api_name="/extract_glb"
        )
        out = os.path.join(WORK, f"{job_id}.glb")
        shutil.copy(download or glb, out)
        update(status="done", progress=1.0, path=out)
    except Exception as e:  # report it to the engine instead of dying with the thread
        traceback.print_exc()
        update(status="failed", error=f"{type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, value):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _token(self):
        auth = self.headers.get("Authorization", "")
        return auth[7:] if auth.startswith("Bearer ") else ""

    def do_POST(self):
        if self.path != "/v1/image_to_3d":
            return self._json(404, {"error": f"no route {self.path}"})
        try:
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            image = base64.b64decode(p["image_base64"])
        except (ValueError, KeyError) as e:
            return self._json(400, {"error": f"expected JSON with image_base64: {e}"})
        ext = p.get("ext", "png") if p.get("ext") in ("png", "jpg", "webp") else "png"
        job_id = uuid.uuid4().hex[:12]
        path = os.path.join(WORK, f"{job_id}.{ext}")
        with open(path, "wb") as f:
            f.write(image)
        with LOCK:
            JOBS[job_id] = {"status": "pending", "progress": 0.0, "started": time.time()}
        threading.Thread(target=run_job, args=(job_id, self._token(), path, p), daemon=True).start()
        self._json(200, {"job_id": job_id})

    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
            with LOCK:
                job = dict(JOBS.get(parts[2], {}))
            if not job:
                return self._json(404, {"error": f"no job {parts[2]}"})
            if len(parts) == 4 and parts[3] == "model.glb":
                if job.get("status") != "done":
                    return self._json(409, {"error": "the model is not ready"})
                with open(job["path"], "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
            return self._json(200, {k: job[k] for k in ("status", "progress", "error") if k in job})
        if self.path == "/health":
            return self._json(200, {"ok": True, "backend": SPACE})
        return self._json(404, {"error": f"no route {self.path}"})

    def log_message(self, fmt, *args):
        sys.stderr.write("trellis-worker: " + fmt % args + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"TRELLIS worker on http://127.0.0.1:{args.port} (backend: {SPACE}); models in {WORK}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
